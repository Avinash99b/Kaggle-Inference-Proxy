#!/usr/bin/env python3
"""
generate_kaggle_sessions_redis.py

Helper script (run locally on your workstation) that:
1. Connects to Redis via `--redis-url` (or REDIS_URL env var / orchestrator config).
2. Pulls account credentials from Redis key 'account_creds' (seeded automatically by orchestrator startup).
3. Logs into each Kaggle account using Playwright (locally, where CAPTCHA/bot protection passes).
4. Captures the authenticated storage_state and directly injects/updates the latest session cookies
   into Redis under 'kaggle-session-llama-cpp:<account_id>' with status='ok'.

The running orchestrator will instantly pick up these fresh sessions from Redis without needing a restart!

USAGE EXAMPLES:

  # Process all accounts from Redis:
  python3 generate_kaggle_sessions_redis.py --redis-url "rediss://default:secret@host:6379"

  # Or using a full redis-cli command (e.g. from cloud dashboards):
  python3 generate_kaggle_sessions_redis.py --redis-url "redis-cli -u rediss://default:secret@host:6379 --tls --sni host"

  # Process only a specific account (e.g. user3):
  python3 generate_kaggle_sessions_redis.py --redis-url "rediss://..." --account user3

  # Run in headed mode (visible browser window for manual CAPTCHA solving if needed):
  python3 generate_kaggle_sessions_redis.py --redis-url "rediss://..." --headed

"""

import argparse
import base64
import json
import os
import random
import shlex
import sys
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    from redis import Redis
except ImportError:
    print("ERROR: 'redis' package is required. Install with: pip install redis", file=sys.stderr)
    sys.exit(1)

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    print("ERROR: 'playwright' package is required. Install with: pip install playwright", file=sys.stderr)
    sys.exit(1)


KAGGLE_LOGIN_URL = "https://www.kaggle.com/account/login?phase=emailSignIn&returnUrl=%2F"
DEFAULT_KEY_SUFFIX = os.environ.get("REDIS_KEY_SUFFIX", "llama-cpp")
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def parse_redis_url(url_or_cmd: str) -> Tuple[str, Dict[str, Any]]:
    """
    Parses a Redis connection string, URL, or a full `redis-cli` command line into a tuple of
    (redis_url, extra_kwargs) suitable for `redis.Redis.from_url(...)`.

    Supports formats like:
      - "rediss://default:secret@host:6379"
      - "redis-cli -u rediss://default:secret@host:6379 --tls --sni host"
      - "redis-cli -h host -p 6379 -a secret --tls --sni host"
      - "redis-cli --url rediss://user:pass@host:6379 --insecure"
    """
    if not url_or_cmd:
        raise ValueError("Empty Redis URL or command string")

    cleaned = url_or_cmd.strip()
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1].strip()

    if (cleaned.startswith("redis://") or cleaned.startswith("rediss://") or cleaned.startswith("unix://")) and not any(c in cleaned for c in (" ", "\t", "\n")):
        return cleaned, {}

    try:
        tokens = shlex.split(cleaned)
    except Exception:
        tokens = cleaned.split()

    if tokens and tokens[0] == "redis-cli":
        tokens = tokens[1:]

    url = None
    host = None
    port = 6379
    user = None
    password = None
    tls = False
    sni = None
    db = 0
    insecure = False
    extra_kwargs = {}

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-u", "--url") and i + 1 < len(tokens):
            url = tokens[i + 1]
            i += 2
        elif tok.startswith("--url="):
            url = tok.split("=", 1)[1]
            i += 1
        elif tok in ("-h", "--host") and i + 1 < len(tokens):
            host = tokens[i + 1]
            i += 2
        elif tok.startswith("-h") and len(tok) > 2:
            host = tok[2:]
            i += 1
        elif tok in ("-p", "--port") and i + 1 < len(tokens):
            try:
                port = int(tokens[i + 1])
            except ValueError:
                pass
            i += 2
        elif tok.startswith("-p") and len(tok) > 2:
            try:
                port = int(tok[2:])
            except ValueError:
                pass
            i += 1
        elif tok in ("-a", "--askpass", "--pass", "--password") and i + 1 < len(tokens):
            password = tokens[i + 1]
            i += 2
        elif tok.startswith("-a") and len(tok) > 2:
            password = tok[2:]
            i += 1
        elif tok == "--user" and i + 1 < len(tokens):
            user = tokens[i + 1]
            i += 2
        elif tok == "--sni" and i + 1 < len(tokens):
            sni = tokens[i + 1]
            i += 2
        elif tok.startswith("--sni="):
            sni = tok.split("=", 1)[1]
            i += 1
        elif tok == "--tls":
            tls = True
            i += 1
        elif tok in ("--insecure", "--no-tls-verify"):
            insecure = True
            i += 1
        elif tok in ("-n", "--db") and i + 1 < len(tokens):
            try:
                db = int(tokens[i + 1])
            except ValueError:
                pass
            i += 2
        else:
            if tok.startswith(("redis://", "rediss://", "unix://")):
                url = tok
            i += 1

    if url:
        url = url.strip("'\"")

    if insecure:
        extra_kwargs["ssl_cert_reqs"] = "none"
        extra_kwargs["ssl_check_hostname"] = False

    if url:
        if tls and url.startswith("redis://"):
            url = "rediss://" + url[8:]
        return url, extra_kwargs

    if host:
        scheme = "rediss" if tls else "redis"
        auth = ""
        if user and password:
            auth = f"{urllib.parse.quote(user)}:{urllib.parse.quote(password)}@"
        elif password:
            auth = f":{urllib.parse.quote(password)}@"
        elif user:
            auth = f"{urllib.parse.quote(user)}@"

        constructed_url = f"{scheme}://{auth}{host}:{port}/{db}"
        return constructed_url, extra_kwargs

    return cleaned, extra_kwargs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fetch account credentials from Redis, log into Kaggle locally, and inject fresh storage_state into Redis."
    )
    parser.add_argument(
        "--redis-url",
        type=str,
        default=os.environ.get("REDIS_URL"),
        help="Redis URL or redis-cli command string (e.g. rediss://... or redis-cli -u rediss://... --tls --sni ...). Defaults to REDIS_URL env var.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Fallback JSON config file (e.g. orchestrator_config.json) if account_creds is not in Redis.",
    )
    parser.add_argument(
        "--config-env",
        type=str,
        default="ORCHESTRATOR_CONFIG",
        help="Fallback env var containing base64 JSON config (default: ORCHESTRATOR_CONFIG).",
    )
    parser.add_argument(
        "--account",
        type=str,
        default=None,
        help="Filter to run only a specific account_id (e.g. user3). Default: run all.",
    )
    parser.add_argument(
        "--key-suffix",
        type=str,
        default=DEFAULT_KEY_SUFFIX,
        help=f"Redis key suffix namespace (default: '{DEFAULT_KEY_SUFFIX}').",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run browser in visible (headed) mode for manual CAPTCHA solving if needed.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Max timeout in seconds to wait per account login (default: 60).",
    )
    return parser.parse_args()


def load_creds_from_redis(redis_client: Redis) -> List[dict]:
    """Reads 'account_creds' key from Redis."""
    try:
        raw = redis_client.get("account_creds")
        if raw:
            data = json.loads(raw)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return list(data.values())
    except Exception as e:
        print(f"Warning: Failed to read 'account_creds' from Redis: {e}", file=sys.stderr)
    return []


def load_creds_fallback(config_file: Optional[str], config_env: str) -> List[dict]:
    """Fallback to load account credentials from file or environment variable."""
    payload = None
    raw_env = os.environ.get(config_env)
    if raw_env:
        try:
            decoded = base64.b64decode(raw_env, validate=True).decode("utf-8")
            payload = json.loads(decoded)
        except Exception:
            pass

    if not payload and config_file and os.path.exists(config_file):
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            pass

    if not payload and os.path.exists("orchestrator_config.json"):
        try:
            with open("orchestrator_config.json", "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            pass

    if isinstance(payload, dict) and "accounts" in payload:
        accounts = payload["accounts"]
        result = []
        for acc in accounts:
            account_id = acc.get("kaggle_username") or acc.get("username")
            result.append({
                "account_id": account_id,
                "username": acc.get("username"),
                "password": acc.get("password"),
                "kaggle_username": account_id,
                "kaggle_api_token": acc.get("kaggle_api_token", ""),
            })
        return result
    return []


def login_account(playwright, account: dict, headed: bool, timeout_sec: int) -> dict:
    """Logs into Kaggle using Playwright and returns storage_state dict."""
    username = account.get("username")
    password = account.get("password")
    account_id = account.get("account_id") or account.get("kaggle_username")

    if not username or not password:
        raise ValueError(f"Missing username/password for account {account_id}")

    browser = playwright.chromium.launch(headless=not headed)
    context = None
    try:
        context = browser.new_context()
        page = context.new_page()

        print(f"[{account_id}] Navigating to Kaggle login page...")
        page.goto(KAGGLE_LOGIN_URL, wait_until="domcontentloaded", timeout=timeout_sec * 1000)

        print(f"[{account_id}] Filling email and password...")
        page.fill('input[name="email"]', username, timeout=15000)
        page.fill('input[name="password"]', password, timeout=15000)

        print(f"[{account_id}] Submitting login form...")
        page.click('button[type="submit"]', timeout=15000)

        print(f"[{account_id}] Waiting for post-login redirect...")
        try:
            page.wait_for_url(lambda url: "/account/login" not in url, timeout=timeout_sec * 1000)
        except Exception as e:
            if headed:
                print(f"[{account_id}] Automatic redirect timed out. Please complete any CAPTCHA in the browser window...")
                page.wait_for_url(lambda url: "/account/login" not in url, timeout=120000)
            else:
                raise e

        final_url = page.url or ""
        if "/account/login" in final_url:
            raise RuntimeError(f"Still on login page after submit for {account_id}")

        print(f"[{account_id}] Successfully authenticated! Navigated to: {final_url}")
        storage_state = context.storage_state()
        return storage_state
    finally:
        try:
            if context:
                context.close()
            browser.close()
        except Exception:
            pass


def main():
    args = parse_args()

    raw_redis_url = args.redis_url
    if not raw_redis_url and os.path.exists("orchestrator_config.json"):
        try:
            with open("orchestrator_config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
                raw_redis_url = cfg.get("redis_url")
        except Exception:
            pass

    if not raw_redis_url:
        print("ERROR: --redis-url is required (or set REDIS_URL env var / orchestrator_config.json).", file=sys.stderr)
        sys.exit(1)

    try:
        clean_redis_url, redis_kwargs = parse_redis_url(raw_redis_url)
    except Exception as e:
        print(f"ERROR parsing Redis URL/command: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Connecting to Redis at {clean_redis_url[:30]}...")
    try:
        r = Redis.from_url(clean_redis_url, decode_responses=True, **redis_kwargs)
        r.ping()
        print("Successfully connected to Redis.")
    except Exception as e:
        print(f"ERROR connecting to Redis: {e}", file=sys.stderr)
        sys.exit(1)

    creds_list = load_creds_from_redis(r)
    if creds_list:
        print(f"Loaded {len(creds_list)} account credential(s) from Redis key 'account_creds'.")
    else:
        print("Redis key 'account_creds' not found. Falling back to local config files/env...")
        creds_list = load_creds_fallback(args.config, args.config_env)

    if not creds_list:
        print("ERROR: Could not find account credentials in Redis or fallback config.", file=sys.stderr)
        sys.exit(1)

    if args.account:
        creds_list = [c for c in creds_list if (c.get("account_id") == args.account or c.get("kaggle_username") == args.account)]
        if not creds_list:
            print(f"ERROR: Specified account '{args.account}' not found in credentials list.", file=sys.stderr)
            sys.exit(1)

    print(f"\nProcessing {len(creds_list)} account(s)... Mode: {'Headed' if args.headed else 'Headless'}\n")

    session_key_prefix = f"kaggle-session-{args.key_suffix}"
    success_count = 0
    fail_count = 0

    with sync_playwright() as pw:
        for acc in creds_list:
            account_id = acc.get("account_id") or acc.get("kaggle_username")
            print(f"==================================================")
            print(f" Processing Account: {account_id}")
            print(f"==================================================")
            try:
                storage_state = login_account(pw, acc, args.headed, args.timeout)

                now_dt = datetime.now(timezone.utc)
                now_iso = now_dt.isoformat()
                reauth_days = random.uniform(2.0, 5.0)
                next_reauth_iso = (now_dt + timedelta(days=reauth_days)).isoformat()

                session_payload = {
                    "storage_state": storage_state,
                    "generated_at": now_iso,
                    "last_verified": now_iso,
                    "next_reauth_after": next_reauth_iso,
                    "last_auth_failure": None,
                    "status": "ok",
                }

                redis_key = f"{session_key_prefix}:{account_id}"
                r.set(redis_key, json.dumps(session_payload), ex=SESSION_TTL_SECONDS)
                print(f"SUCCESS: Injected updated session for {account_id} into Redis key '{redis_key}' (status=ok).")
                success_count += 1
            except Exception as e:
                print(f"FAILURE for {account_id}: {e}", file=sys.stderr)
                fail_count += 1

            print()

    print("==================================================")
    print(f"SUMMARY: {success_count} succeeded, {fail_count} failed.")
    print("==================================================")


if __name__ == "__main__":
    main()
