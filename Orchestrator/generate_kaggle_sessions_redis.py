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

  # Refresh accelerator quotas only for existing sessions in Redis (no login / passwords needed):
  python3 generate_kaggle_sessions_redis.py --redis-url "rediss://..." --quota-only

  # Refresh quota only for a specific account:
  python3 generate_kaggle_sessions_redis.py --redis-url "rediss://..." --quota-only --account user3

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
KAGGLE_HOMEPAGE_URL = "https://www.kaggle.com/"
KAGGLE_QUOTA_URL = "https://www.kaggle.com/api/i/kernels.KernelsService/GetAcceleratorQuotaStatistics"
DEFAULT_KEY_SUFFIX = os.environ.get("REDIS_KEY_SUFFIX", "llama-cpp")
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def extract_xsrf_token(storage_state_or_cookies: Any) -> str:
    """Extracts XSRF / CSRF token from cookies list or storage_state dict."""
    cookies = []
    if isinstance(storage_state_or_cookies, dict):
        cookies = storage_state_or_cookies.get("cookies", [])
    elif isinstance(storage_state_or_cookies, list):
        cookies = storage_state_or_cookies

    for target_name in ("XSRF-TOKEN", "__Host-XSRF-TOKEN", "CSRF-TOKEN"):
        for c in cookies:
            if isinstance(c, dict) and c.get("name") == target_name:
                val = c.get("value", "")
                if val:
                    return urllib.parse.unquote(val)
    return ""


def parse_quota_time(s: Any) -> int:
    """Parses Kaggle quota time strings (e.g. '108000s' or '30') into seconds."""
    if isinstance(s, str):
        stripped = s.strip()
        if stripped.endswith("s"):
            try:
                return int(float(stripped[:-1]))
            except ValueError:
                return 0
        try:
            return int(round(float(stripped) * 3600))
        except ValueError:
            return 0
    elif isinstance(s, (int, float)):
        return int(s)
    return 0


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
        "--quota-only",
        action="store_true",
        help="Only refresh accelerator quotas for existing sessions without re-authenticating.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Max timeout in seconds to wait per account login (default: 60).",
    )
    return parser.parse_args()


def load_creds_from_redis(redis_client: Redis, key_suffix: str = DEFAULT_KEY_SUFFIX) -> List[dict]:
    """
    Checks Redis key f"orchestrator-accounts-{key_suffix}" first, then legacy key "account_creds".
    Returns the parsed list of account dicts directly from Redis.
    """
    primary_key = f"orchestrator-accounts-{key_suffix}"
    for key in (primary_key, "account_creds"):
        try:
            raw = redis_client.get(key)
            if raw:
                data = json.loads(raw)
                accounts_list = []
                if isinstance(data, list):
                    accounts_list = data
                elif isinstance(data, dict):
                    accounts_list = list(data.values())
                if accounts_list:
                    print(f"Loaded {len(accounts_list)} account credential(s) from Redis key '{key}'.")
                    result = []
                    for acc in accounts_list:
                        if isinstance(acc, dict):
                            acc_id = acc.get("account_id") or acc.get("kaggle_username") or acc.get("username")
                            result.append({
                                "account_id": acc_id,
                                "username": acc.get("username"),
                                "password": acc.get("password"),
                                "kaggle_username": acc.get("kaggle_username") or acc_id,
                                "kaggle_api_token": acc.get("kaggle_api_token", ""),
                            })
                    return result
        except Exception as e:
            print(f"Warning: Failed to read '{key}' from Redis: {e}", file=sys.stderr)
    return []


def login_account(
    playwright,
    account: dict,
    headed: bool,
    timeout_sec: int,
    redis_client: Optional[Any] = None,
    key_suffix: str = DEFAULT_KEY_SUFFIX,
) -> dict:
    """Logs into Kaggle using Playwright and returns storage_state dict."""
    username = account.get("username")
    password = account.get("password")
    account_id = account.get("account_id") or account.get("kaggle_username")

    if not username or not password:
        raise ValueError(f"Missing username/password for account {account_id}")

    launch_args = [
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--disable-software-rasterizer",
        "--disable-extensions",
        "--disable-background-networking",
        "--mute-audio",
    ]
    if not headed:
        launch_args.insert(0, "--headless=new")

    browser = playwright.chromium.launch(headless=not headed, args=launch_args)
    context = None
    try:
        context = browser.new_context(
            viewport={"width": 1280, "height": 800},
            user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        )
        context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
            window.chrome = { runtime: {} };
        """)
        page = context.new_page()

        print(f"[{account_id}] Navigating to Kaggle login page...")
        page.goto(KAGGLE_LOGIN_URL, wait_until="domcontentloaded", timeout=timeout_sec * 1000)

        # Check for email input or need to click 'Sign in with Email'
        try:
            page.wait_for_selector('input[name="email"]', timeout=30000)
        except Exception:
            btn = page.query_selector('button:has-text("Sign in with Email"), a:has-text("Sign in with Email")')
            if btn:
                print(f"[{account_id}] Clicking 'Sign in with Email' button...")
                btn.click()
                page.wait_for_selector('input[name="email"]', timeout=30000)

        print(f"[{account_id}] Filling email and password...")
        page.fill('input[name="email"]', username, timeout=15000)
        page.fill('input[name="password"]', password, timeout=15000)

        print(f"[{account_id}] Submitting login form...")
        page.click('button[type="submit"]', timeout=15000)

        print(f"[{account_id}] Waiting for post-login redirect...")
        def _is_logged_in_url(u: str) -> bool:
            return ("kaggle.com" in u and "/account/login" not in u and "recaptcha" not in u and "challenge" not in u)

        try:
            page.wait_for_url(_is_logged_in_url, timeout=timeout_sec * 1000)
        except Exception as e:
            if headed:
                print(f"[{account_id}] Please solve any CAPTCHA/challenge in the visible browser window (waiting up to 120s)...")
                page.wait_for_url(_is_logged_in_url, timeout=120000)
            else:
                raise e

        final_url = page.url or ""
        if "/account/login" in final_url or "recaptcha" in final_url or "challenge" in final_url:
            raise RuntimeError(f"Still on login/challenge page after submit for {account_id} (url={final_url})")

        print(f"[{account_id}] Successfully authenticated! Navigated to: {final_url}")
        storage_state = context.storage_state()

        # Validate session by testing the quota endpoint before returning
        cookies = storage_state.get("cookies", [])
        xsrf = extract_xsrf_token(cookies)
        headers = {"content-type": "application/json"}
        if xsrf:
            headers["x-xsrf-token"] = xsrf

        test_res = context.request.post(
            KAGGLE_QUOTA_URL,
            data="{}",
            headers=headers,
            timeout=15000,
        )
        if test_res.status != 200:
            raise RuntimeError(f"Session validation failed immediately after login (HTTP {test_res.status}): {test_res.text()[:200]}")

        print(f"[{account_id}] Session verification PASSED (HTTP 200).")

        try:
            quota_json = test_res.json()
            gpu_quota = quota_json.get("gpuQuota", {})
            total_val = gpu_quota.get("totalTimeAllowed", "0s")
            used_val = gpu_quota.get("timeUsed", "0s")

            total_sec = parse_quota_time(total_val)
            used_sec = parse_quota_time(used_val)
            remaining_sec = max(0, total_sec - used_sec)
            refresh_time = quota_json.get("quotaRefreshTime", "") or ""

            quota_snapshot = {
                "gpu_quota_total_seconds": total_sec,
                "gpu_quota_used_seconds": used_sec,
                "gpu_quota_remaining_seconds": remaining_sec,
                "gpu_quota_refresh_time": refresh_time,
                "last_quota_update": time.time(),
            }
            if redis_client is not None:
                quota_redis_key = f"kaggle-quota-{key_suffix}:{account_id}"
                redis_client.set(quota_redis_key, json.dumps(quota_snapshot), ex=SESSION_TTL_SECONDS)
                print(f"[{account_id}] Saved quota snapshot to Redis key '{quota_redis_key}': {remaining_sec}s remaining.")
        except Exception as e:
            print(f"[{account_id}] Warning: Failed to parse/save quota snapshot to Redis: {e}", file=sys.stderr)

        return storage_state
    finally:
        try:
            if context:
                context.close()
            browser.close()
        except Exception:
            pass


def get_target_accounts_quota_only(
    redis_client: Redis,
    key_suffix: str = DEFAULT_KEY_SUFFIX,
    specified_account: Optional[str] = None,
) -> List[str]:
    """
    Determines list of target accounts for --quota-only mode.
    Discovers accounts from Redis credentials and existing session keys.
    """
    if specified_account:
        return [specified_account]

    accounts: List[str] = []
    # 1. Accounts from Redis credentials
    creds_list = load_creds_from_redis(redis_client, key_suffix)
    for acc in creds_list:
        acc_id = acc.get("account_id") or acc.get("kaggle_username") or acc.get("username")
        if acc_id and acc_id not in accounts:
            accounts.append(acc_id)

    # 2. Accounts from existing session keys in Redis
    session_prefix = f"kaggle-session-{key_suffix}:"
    try:
        keys = redis_client.keys(f"{session_prefix}*")
        for k in keys:
            if isinstance(k, bytes):
                k = k.decode("utf-8")
            if k.startswith(session_prefix):
                acc_id = k[len(session_prefix):]
                if acc_id and acc_id not in accounts:
                    accounts.append(acc_id)
    except Exception as e:
        print(f"Warning: Failed to list session keys from Redis: {e}", file=sys.stderr)

    return accounts


def refresh_account_quota(
    playwright,
    account_id: str,
    session_payload: dict,
    headed: bool,
    timeout_sec: int,
    redis_client: Optional[Any] = None,
    key_suffix: str = DEFAULT_KEY_SUFFIX,
) -> Tuple[dict, dict]:
    """
    Refreshes the quota snapshot for an account using its existing storage_state.
    Queries the Kaggle quota endpoint, handles challenges by navigating to Kaggle homepage,
    saves the quota snapshot to Redis, and updates the session in Redis with fresh cookies.
    """
    storage_state = session_payload.get("storage_state")
    if not storage_state or not isinstance(storage_state, dict):
        raise ValueError(f"Missing or invalid storage_state for account {account_id}")

    launch_args = [
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--disable-software-rasterizer",
        "--disable-extensions",
        "--disable-background-networking",
        "--mute-audio",
    ]
    if not headed:
        launch_args.insert(0, "--headless=new")

    browser = playwright.chromium.launch(headless=not headed, args=launch_args)
    context = None
    try:
        context = browser.new_context(
            storage_state=storage_state,
            viewport={"width": 1280, "height": 800},
            user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        )
        context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
            window.chrome = { runtime: {} };
        """)
        page = context.new_page()

        def _do_quota_request():
            cookies = context.storage_state().get("cookies", [])
            xsrf = extract_xsrf_token(cookies)
            headers = {"content-type": "application/json"}
            if xsrf:
                headers["x-xsrf-token"] = xsrf
            return context.request.post(
                KAGGLE_QUOTA_URL,
                data="{}",
                headers=headers,
                timeout=timeout_sec * 1000,
            )

        print(f"[{account_id}] Querying accelerator quota endpoint...")
        quota_res = None
        need_fallback = False
        try:
            quota_res = _do_quota_request()
            if quota_res.status != 200:
                print(f"[{account_id}] Initial quota request returned HTTP {quota_res.status}.")
                need_fallback = True
            else:
                body_text = quota_res.text()
                if not body_text or body_text.strip().startswith("<") or "recaptcha" in body_text.lower() or "challenge" in body_text.lower():
                    print(f"[{account_id}] Initial quota response contains HTML / bot challenge.")
                    need_fallback = True
        except Exception as req_err:
            print(f"[{account_id}] Initial quota request failed: {req_err}")
            need_fallback = True

        if need_fallback:
            print(f"[{account_id}] Navigating to Kaggle homepage to refresh session/cookies...")
            try:
                page.goto(KAGGLE_HOMEPAGE_URL, wait_until="domcontentloaded", timeout=timeout_sec * 1000)
            except Exception as nav_err:
                print(f"[{account_id}] Warning during homepage navigation: {nav_err}")

            if headed:
                current_url = page.url or ""
                current_html = ""
                try:
                    current_html = page.content() or ""
                except Exception:
                    pass
                if "challenge" in current_url.lower() or "recaptcha" in current_html.lower() or "just a moment" in current_html.lower():
                    print(f"[{account_id}] Challenge detected. Please solve any verification in the visible browser window (waiting up to 120s)...")
                    try:
                        page.wait_for_url(
                            lambda u: "kaggle.com" in u and "challenge" not in u and "recaptcha" not in u,
                            timeout=120000,
                        )
                    except Exception:
                        pass
                    time.sleep(2)
            else:
                time.sleep(2)

            print(f"[{account_id}] Retrying accelerator quota request after homepage navigation...")
            quota_res = _do_quota_request()

        if quota_res is None or quota_res.status != 200:
            status_code = quota_res.status if quota_res else "None"
            text_preview = quota_res.text()[:200] if quota_res else "No response"
            raise RuntimeError(f"Session validation / quota fetch failed (HTTP {status_code}): {text_preview}")

        quota_json = quota_res.json()
        if not isinstance(quota_json, dict):
            raise RuntimeError(f"Session validation failed: response is not valid JSON ({quota_res.text()[:200]})")

        print(f"[{account_id}] Quota fetch PASSED (HTTP 200).")

        gpu_quota = quota_json.get("gpuQuota", {})
        total_val = gpu_quota.get("totalTimeAllowed", "0s")
        used_val = gpu_quota.get("timeUsed", "0s")

        total_sec = parse_quota_time(total_val)
        used_sec = parse_quota_time(used_val)
        remaining_sec = max(0, total_sec - used_sec)
        refresh_time = quota_json.get("quotaRefreshTime", "") or ""

        now_ts = time.time()
        quota_snapshot = {
            "gpu_quota_total_seconds": total_sec,
            "gpu_quota_used_seconds": used_sec,
            "gpu_quota_remaining_seconds": remaining_sec,
            "gpu_quota_refresh_time": refresh_time,
            "last_quota_update": now_ts,
        }

        if redis_client is not None:
            quota_redis_key = f"kaggle-quota-{key_suffix}:{account_id}"
            redis_client.set(quota_redis_key, json.dumps(quota_snapshot), ex=SESSION_TTL_SECONDS)
            print(f"[{account_id}] Saved quota snapshot to Redis key '{quota_redis_key}': {remaining_sec}s remaining.")

        fresh_storage_state = context.storage_state()
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        session_payload["storage_state"] = fresh_storage_state
        session_payload["status"] = "ok"
        session_payload["last_verified"] = now_iso
        session_payload["last_auth_failure"] = None

        if redis_client is not None:
            session_redis_key = f"kaggle-session-{key_suffix}:{account_id}"
            redis_client.set(session_redis_key, json.dumps(session_payload), ex=SESSION_TTL_SECONDS)
            print(f"[{account_id}] Updated session in Redis key '{session_redis_key}' (status=ok, last_verified={now_iso}).")

        return quota_snapshot, fresh_storage_state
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

    if args.quota_only:
        target_accounts = get_target_accounts_quota_only(r, args.key_suffix, args.account)
        if not target_accounts:
            print("ERROR: No accounts found in Redis credentials or session keys.", file=sys.stderr)
            sys.exit(1)

        print(f"\n[QUOTA-ONLY] Processing {len(target_accounts)} account(s)... Mode: {'Headed' if args.headed else 'Headless'}\n")

        session_key_prefix = f"kaggle-session-{args.key_suffix}"
        success_count = 0
        fail_count = 0
        skipped_count = 0

        with sync_playwright() as pw:
            for account_id in target_accounts:
                print(f"==================================================")
                print(f" [QUOTA-ONLY] Processing Account: {account_id}")
                print(f"==================================================")
                session_key = f"{session_key_prefix}:{account_id}"
                raw_session = r.get(session_key)
                if not raw_session:
                    print(f"[{account_id}] WARNING: No existing session found in Redis under key '{session_key}'. Skipping.", file=sys.stderr)
                    skipped_count += 1
                    continue

                try:
                    session_payload = json.loads(raw_session)
                except Exception as e:
                    print(f"[{account_id}] WARNING: Failed to parse session JSON from Redis: {e}. Skipping.", file=sys.stderr)
                    skipped_count += 1
                    continue

                storage_state = session_payload.get("storage_state") if isinstance(session_payload, dict) else None
                if not storage_state or not isinstance(storage_state, dict):
                    print(f"[{account_id}] WARNING: Session in Redis key '{session_key}' has no valid 'storage_state'. Skipping.", file=sys.stderr)
                    skipped_count += 1
                    continue

                try:
                    refresh_account_quota(
                        pw,
                        account_id,
                        session_payload,
                        headed=args.headed,
                        timeout_sec=args.timeout,
                        redis_client=r,
                        key_suffix=args.key_suffix,
                    )
                    success_count += 1
                except Exception as e:
                    print(f"FAILURE refreshing quota for {account_id}: {e}", file=sys.stderr)
                    fail_count += 1

                print()

        print("==================================================")
        print(f"QUOTA-ONLY SUMMARY: {success_count} succeeded, {fail_count} failed, {skipped_count} skipped.")
        print("==================================================")

        r.set("accounts_seeded", "true")
        print("[ACCOUNTS_SEEDED] Successfully set Redis flag 'accounts_seeded=true' to notify orchestrator.")
        return

    creds_list = load_creds_from_redis(r, args.key_suffix)
    if not creds_list:
        primary_key = f"orchestrator-accounts-{args.key_suffix}"
        print(f"ERROR: No accounts found in Redis keys '{primary_key}' or 'account_creds'.", file=sys.stderr)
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
                storage_state = login_account(
                    pw,
                    acc,
                    args.headed,
                    args.timeout,
                    redis_client=r,
                    key_suffix=args.key_suffix,
                )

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

    r.set("accounts_seeded", "true")
    print("[ACCOUNTS_SEEDED] Successfully set Redis flag 'accounts_seeded=true' to notify orchestrator.")


if __name__ == "__main__":
    main()
