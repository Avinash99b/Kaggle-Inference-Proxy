#!/usr/bin/env python3
"""
test.py -- Kaggle IP-block diagnostic tool.

Run this INSIDE the Docker container (or on any host) to determine whether
quota-fetch failures are caused by:
  (a) the server's IP being blocked by Kaggle / Google Cloud Armor,
  (b) expired or invalid session cookies, or
  (c) something else (missing headers, TLS fingerprint, etc.).

Usage:
    # Inside container:
    python test.py

    # From host against remote Redis:
    python test.py --redis-url "rediss://default:PASSWORD@host:6379"

    # Test a specific account only:
    python test.py --account kranthi9958

Requires: requests, redis
"""

import argparse
import json
import os
import socket
import sys
import time
from urllib.parse import unquote

try:
    import requests
except ImportError:
    print("FATAL: 'requests' package not installed.", file=sys.stderr)
    sys.exit(1)

try:
    from redis import Redis
except ImportError:
    print("FATAL: 'redis' package not installed.", file=sys.stderr)
    sys.exit(1)


QUOTA_URL = "https://www.kaggle.com/api/i/kernels.KernelsService/GetAcceleratorQuotaStatistics"
KAGGLE_HOMEPAGE = "https://www.kaggle.com/"
KAGGLE_API_V1 = "https://www.kaggle.com/api/v1/kernels/list?page=1&pageSize=1"
SESSION_KEY_PREFIX = os.environ.get("REDIS_KEY_SUFFIX", "llama-cpp")


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def test_outbound_ip():
    """Determine the public IP of this machine."""
    section("TEST 1: Outbound IP detection")
    for svc in ["https://api.ipify.org", "https://ifconfig.me/ip", "https://icanhazip.com"]:
        try:
            r = requests.get(svc, timeout=5)
            ip = r.text.strip()
            print(f"  Public IP ({svc}): {ip}")
            return ip
        except Exception as e:
            print(f"  {svc}: FAILED ({e})")
    print("  Could not determine public IP.")
    return None


def test_dns_resolution():
    """Check DNS resolution for kaggle.com."""
    section("TEST 2: DNS resolution for www.kaggle.com")
    try:
        addrs = socket.getaddrinfo("www.kaggle.com", 443, socket.AF_UNSPEC, socket.SOCK_STREAM)
        ips = sorted(set(a[4][0] for a in addrs))
        print(f"  Resolved to: {', '.join(ips)}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_kaggle_homepage_no_cookies():
    """Hit kaggle.com with no cookies -- does it return HTML or a challenge?"""
    section("TEST 3: GET kaggle.com homepage (no cookies)")
    try:
        r = requests.get(
            KAGGLE_HOMEPAGE,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"},
            timeout=15,
            allow_redirects=True,
        )
        print(f"  HTTP status: {r.status_code}")
        print(f"  Final URL:   {r.url}")
        text = r.text[:500]
        is_challenge = "recaptcha" in text.lower() or "checking your browser" in text.lower()
        print(f"  Bot challenge detected: {is_challenge}")
        if is_challenge:
            print(f"  First 200 chars: {text[:200]}")
        else:
            # Extract title
            import re
            m = re.search(r"<title>(.*?)</title>", text, re.IGNORECASE)
            if m:
                print(f"  Page title: {m.group(1)}")
        return not is_challenge
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_kaggle_api_v1_no_auth():
    """Hit the official Kaggle API (public endpoint) without auth."""
    section("TEST 4: Official Kaggle API /api/v1 (no auth, public endpoint)")
    try:
        r = requests.get(
            "https://www.kaggle.com/api/v1/competitions/list?page=1&pageSize=1",
            headers={"User-Agent": "python-requests/kaggle-diag"},
            timeout=15,
        )
        print(f"  HTTP status: {r.status_code}")
        is_json = False
        try:
            data = r.json()
            is_json = True
            print(f"  Response is valid JSON: True (got {type(data).__name__})")
        except Exception:
            text = r.text[:200]
            is_challenge = "recaptcha" in text.lower() or "checking your browser" in text.lower()
            print(f"  Response is valid JSON: False")
            print(f"  Bot challenge in response: {is_challenge}")
            print(f"  First 200 chars: {text}")
        return is_json and r.status_code == 200
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_quota_no_cookies():
    """Hit the internal quota endpoint with no cookies at all."""
    section("TEST 5: Quota endpoint (no cookies)")
    try:
        r = requests.post(
            QUOTA_URL,
            json={},
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            },
            timeout=15,
        )
        print(f"  HTTP status: {r.status_code}")
        text = r.text[:300]
        is_challenge = "recaptcha" in text.lower() or "checking your browser" in text.lower()
        is_auth_error = r.status_code in (401, 403)
        print(f"  Bot challenge: {is_challenge}")
        print(f"  Auth error (401/403): {is_auth_error}")
        if is_challenge:
            print(f"  --> IP-level block: Kaggle's WAF intercepts BEFORE checking cookies")
        elif is_auth_error:
            print(f"  --> No IP block: endpoint reachable, just needs valid cookies")
        else:
            print(f"  --> Unexpected: status={r.status_code}, body={text[:150]}")
        return is_auth_error  # 401 means reachable, just unauthenticated
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_quota_with_session(account_id: str, cookies: list):
    """Hit the quota endpoint with a real session's cookies."""
    section(f"TEST 6: Quota endpoint with session cookies ({account_id})")

    # Extract XSRF token
    xsrf = ""
    for target_name in ("XSRF-TOKEN", "__Host-XSRF-TOKEN", "CSRF-TOKEN"):
        for c in cookies:
            if c.get("name") == target_name:
                xsrf = unquote(c.get("value", ""))
                break
        if xsrf:
            break

    cookie_dict = {c["name"]: c["value"] for c in cookies if "name" in c and "value" in c}
    kaggle_cookies = {c["name"]: c["value"] for c in cookies if "kaggle.com" in c.get("domain", "")}

    print(f"  Cookies in storage_state: {len(cookies)} total, {len(kaggle_cookies)} kaggle.com")
    print(f"  XSRF token found: {bool(xsrf)} (from {'XSRF-TOKEN' if xsrf else 'none'})")
    print(f"  Cookie names: {sorted(cookie_dict.keys())}")

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }
    if xsrf:
        headers["x-xsrf-token"] = xsrf

    # Test A: using requests cookie dict (what the orchestrator does)
    print(f"\n  --- Method A: requests.post with cookie dict ---")
    try:
        t0 = time.time()
        r = requests.post(QUOTA_URL, json={}, cookies=cookie_dict, headers=headers, timeout=15)
        elapsed = time.time() - t0
        print(f"  HTTP status: {r.status_code} ({elapsed:.2f}s)")
        text = r.text.strip()
        is_challenge = text.startswith("<!doctype") or text.startswith("<html") or "recaptcha" in text.lower()
        if is_challenge:
            print(f"  Result: BOT CHALLENGE (IP blocked)")
            print(f"  First 200 chars: {text[:200]}")
        elif r.status_code in (401, 403):
            print(f"  Result: AUTH REJECTED (cookies expired, NOT an IP block)")
        elif r.status_code == 200:
            try:
                data = r.json()
                gpu = data.get("gpuQuota", {})
                print(f"  Result: SUCCESS")
                print(f"  GPU Used: {gpu.get('timeUsed', '?')} / {gpu.get('totalTimeAllowed', '?')}")
            except Exception:
                print(f"  Result: HTTP 200 but not JSON: {text[:150]}")
        else:
            print(f"  Result: Unexpected HTTP {r.status_code}: {text[:150]}")
    except Exception as e:
        print(f"  FAILED: {e}")

    # Test B: using Cookie header (browser-style)
    print(f"\n  --- Method B: requests.post with Cookie header string ---")
    cookie_header = "; ".join(f"{c['name']}={c['value']}" for c in cookies if "kaggle.com" in c.get("domain", ""))
    headers_b = dict(headers)
    headers_b["Cookie"] = cookie_header
    try:
        t0 = time.time()
        r = requests.post(QUOTA_URL, headers=headers_b, data="{}", timeout=15)
        elapsed = time.time() - t0
        print(f"  HTTP status: {r.status_code} ({elapsed:.2f}s)")
        text = r.text.strip()
        is_challenge = text.startswith("<!doctype") or text.startswith("<html") or "recaptcha" in text.lower()
        if is_challenge:
            print(f"  Result: BOT CHALLENGE (IP blocked)")
        elif r.status_code in (401, 403):
            print(f"  Result: AUTH REJECTED (cookies expired)")
        elif r.status_code == 200:
            try:
                data = r.json()
                print(f"  Result: SUCCESS")
            except Exception:
                print(f"  Result: HTTP 200 but not JSON")
        else:
            print(f"  Result: Unexpected HTTP {r.status_code}")
    except Exception as e:
        print(f"  FAILED: {e}")


def test_quota_clearance_cookie_only(cookies: list):
    """Test if the recaptcha-ca-e clearance cookie alone bypasses the challenge."""
    section("TEST 6b: Quota endpoint with ONLY recaptcha clearance cookie")

    clearance = {c["name"]: c["value"] for c in cookies if c.get("name") == "recaptcha-ca-e"}
    if not clearance:
        print("  SKIP: no recaptcha-ca-e cookie in session")
        return

    print(f"  Sending ONLY recaptcha-ca-e cookie (no session cookies)")
    try:
        r = requests.post(
            QUOTA_URL,
            json={},
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            },
            cookies=clearance,
            timeout=15,
        )
        text = r.text.strip()
        is_challenge = text.startswith("<!doctype") or "recaptcha" in text.lower()
        print(f"  HTTP status: {r.status_code}")
        if r.status_code in (401, 403):
            print(f"  Result: AUTH REJECTED -- clearance cookie bypassed WAF, but no session")
            print(f"  --> The recaptcha-ca-e cookie IS the WAF bypass key")
        elif is_challenge:
            print(f"  Result: Still got bot challenge -- clearance cookie alone is not enough")
        else:
            print(f"  Result: Unexpected: {text[:150]}")
    except Exception as e:
        print(f"  FAILED: {e}")

    # Now test with session cookies but WITHOUT clearance cookie
    print(f"\n  Sending session cookies WITHOUT recaptcha-ca-e")
    session_only = {c["name"]: c["value"] for c in cookies
                    if "kaggle.com" in c.get("domain", "") and c.get("name") != "recaptcha-ca-e"}
    xsrf = ""
    for c in cookies:
        if c.get("name") == "XSRF-TOKEN":
            xsrf = unquote(c.get("value", ""))
            break
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }
    if xsrf:
        headers["x-xsrf-token"] = xsrf
    try:
        r = requests.post(QUOTA_URL, json={}, cookies=session_only, headers=headers, timeout=15)
        text = r.text.strip()
        is_challenge = text.startswith("<!doctype") or "recaptcha" in text.lower()
        print(f"  HTTP status: {r.status_code}")
        if is_challenge:
            print(f"  Result: BOT CHALLENGE -- valid session but no clearance cookie = blocked")
            print(f"  --> CONFIRMED: recaptcha-ca-e is REQUIRED for WAF bypass")
        elif r.status_code == 200:
            try:
                r.json()
                print(f"  Result: SUCCESS -- session cookies alone work without clearance cookie")
                print(f"  --> recaptcha-ca-e is NOT required when session is valid")
            except Exception:
                print(f"  Result: HTTP 200 but not JSON: {text[:150]}")
        elif r.status_code in (401, 403):
            print(f"  Result: AUTH REJECTED")
        else:
            print(f"  Result: Unexpected HTTP {r.status_code}: {text[:150]}")
    except Exception as e:
        print(f"  FAILED: {e}")


def _run_playwright_login_test(account: dict, headless: bool, label: str):
    """Attempt a Playwright login to Kaggle and report every step verbosely."""
    mode = "headless" if headless else "headed"
    section(f"TEST 8{label}: Playwright login ({mode})")

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  SKIP: playwright not installed")
        return

    username = account.get("username")
    password = account.get("password")
    account_id = account.get("account_id") or account.get("kaggle_username")

    if not username or not password:
        print(f"  SKIP: no username/password for {account_id}")
        return

    print(f"  Account: {account_id}")
    print(f"  Mode: {mode}")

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
    if headless:
        launch_args.insert(0, "--headless=new")

    with sync_playwright() as p:
        print(f"  Launching Chromium ({mode})...")
        browser = p.chromium.launch(headless=headless, args=launch_args)
        context = browser.new_context(
            viewport={"width": 1280, "height": 800},
            user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        )
        context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
            window.chrome = { runtime: {} };
        """)
        page = context.new_page()

        # Step 1: Navigate to login page
        login_url = "https://www.kaggle.com/account/login?phase=emailSignIn"
        print(f"  Step 1: Navigating to {login_url} ...")
        t0 = time.time()
        try:
            page.goto(login_url, wait_until="domcontentloaded", timeout=30000)
            elapsed = time.time() - t0
            print(f"    URL after goto: {page.url} ({elapsed:.1f}s)")
            title = page.title() or ""
            print(f"    Page title: {title}")
            is_challenge = "recaptcha" in title.lower() or "checking your browser" in title.lower()
            if is_challenge:
                print(f"    Initial reCAPTCHA challenge detected. Waiting for auto-clearance (up to 15s)...")
                try:
                    page.wait_for_function(
                        '() => !document.title.toLowerCase().includes("recaptcha") && !document.title.toLowerCase().includes("checking your browser")',
                        timeout=15000,
                    )
                    page.wait_for_load_state("domcontentloaded")
                    print(f"    Challenge auto-cleared! New title: {page.title()}")
                except Exception as e:
                    print(f"    Challenge did NOT auto-clear within 15s: {e}")
                    print(f"    --> WAF interstitial is blocking this IP from completing headless verification")
                    if headless:
                        browser.close()
                        return
                    else:
                        print(f"    In headed mode: waiting up to 60s for manual CAPTCHA solving...")
                        try:
                            page.wait_for_function(
                                '() => !document.title.toLowerCase().includes("recaptcha") && !document.title.toLowerCase().includes("checking your browser")',
                                timeout=60000,
                            )
                            print(f"    Cleared after manual solve! Title: {page.title()}")
                        except Exception:
                            print(f"    Still not cleared after 60s")
                            browser.close()
                            return
        except Exception as e:
            print(f"    FAILED: {e}")
            browser.close()
            return

        # Step 2: Wait for email input
        print(f"  Step 2: Waiting for email input field...")
        try:
            page.wait_for_selector('input[name="email"]', timeout=15000)
            print(f"    Found email input field")
        except Exception:
            print(f"    Email input NOT found after 15s")
            # Try clicking 'Sign in with Email' button
            btn = page.query_selector('button:has-text("Sign in with Email"), a:has-text("Sign in with Email")')
            if btn:
                print(f"    Found 'Sign in with Email' button, clicking...")
                btn.click()
                try:
                    page.wait_for_selector('input[name="email"]', timeout=15000)
                    print(f"    Found email input after clicking button")
                except Exception:
                    print(f"    Still no email input after clicking button")
                    print(f"    Page title: {page.title()}")
                    print(f"    Page URL: {page.url}")
                    body_text = page.inner_text("body")[:300]
                    print(f"    Body text: {body_text}")
                    browser.close()
                    return
            else:
                print(f"    No 'Sign in with Email' button found either")
                print(f"    Page title: {page.title()}")
                print(f"    Page URL: {page.url}")
                body_text = page.inner_text("body")[:300]
                print(f"    Body text: {body_text}")
                browser.close()
                return

        # Step 3: Fill credentials and submit
        print(f"  Step 3: Filling credentials and submitting...")
        try:
            page.fill('input[name="email"]', username, timeout=5000)
            page.fill('input[name="password"]', password, timeout=5000)
            page.click('button[type="submit"]', timeout=5000)
            print(f"    Form submitted")
        except Exception as e:
            print(f"    FAILED to fill/submit: {e}")
            browser.close()
            return

        # Step 4: Wait for redirect
        print(f"  Step 4: Waiting for post-login redirect (up to 30s)...")
        t0 = time.time()
        try:
            page.wait_for_url(
                lambda u: "kaggle.com" in u and "/account/login" not in u and "recaptcha" not in u and "challenge" not in u,
                timeout=30000,
            )
            elapsed = time.time() - t0
            final_url = page.url
            title = page.title()
            print(f"    Redirected to: {final_url} ({elapsed:.1f}s)")
            print(f"    Page title: {title}")

            is_challenge = "recaptcha" in title.lower() or "checking your browser" in title.lower()
            if is_challenge:
                print(f"    --> Post-login reCAPTCHA challenge detected!")
                print(f"    --> Login succeeded but clearance cookie not obtained")
            else:
                print(f"    --> Login appears SUCCESSFUL")
        except Exception as e:
            elapsed = time.time() - t0
            final_url = page.url
            title = page.title()
            print(f"    Timed out after {elapsed:.1f}s")
            print(f"    Current URL: {final_url}")
            print(f"    Page title: {title}")

            is_challenge = "recaptcha" in title.lower() or "checking your browser" in title.lower()
            is_still_login = "/account/login" in final_url
            if is_challenge:
                print(f"    --> Stuck on reCAPTCHA challenge page")
                print(f"    --> reCAPTCHA is blocking login completion from this IP")
            elif is_still_login:
                print(f"    --> Still on login page (wrong credentials or JS not loaded)")
            else:
                print(f"    --> Unknown state")

            browser.close()
            return

        # Step 5: Capture storage state and check cookies
        print(f"  Step 5: Checking captured cookies...")
        storage = context.storage_state()
        cookies = storage.get("cookies", [])
        cookie_names = sorted(c["name"] for c in cookies)
        print(f"    Total cookies: {len(cookies)}")
        print(f"    Cookie names: {cookie_names}")
        has_clearance = any(c["name"] == "recaptcha-ca-e" for c in cookies)
        has_session = any(c["name"] == "ka_sessionid" for c in cookies)
        has_xsrf = any(c["name"] == "XSRF-TOKEN" for c in cookies)
        print(f"    Has recaptcha-ca-e (clearance): {has_clearance}")
        print(f"    Has ka_sessionid: {has_session}")
        print(f"    Has XSRF-TOKEN: {has_xsrf}")

        # Step 6: Test quota fetch from this browser context
        print(f"  Step 6: Fetching quota from browser context (context.request.post)...")
        xsrf = ""
        for c in cookies:
            if c["name"] == "XSRF-TOKEN":
                xsrf = unquote(c.get("value", ""))
                break
        headers = {"content-type": "application/json"}
        if xsrf:
            headers["x-xsrf-token"] = xsrf
        try:
            res = context.request.post(QUOTA_URL, data="{}", headers=headers, timeout=15000)
            text = res.text()[:300]
            is_challenge = "recaptcha" in text.lower() or "<!doctype" in text.lower()
            print(f"    HTTP status: {res.status}")
            if res.status == 200 and not is_challenge:
                try:
                    data = res.json()
                    gpu = data.get("gpuQuota", {})
                    print(f"    Result: SUCCESS")
                    print(f"    GPU Used: {gpu.get('timeUsed', '?')} / {gpu.get('totalTimeAllowed', '?')}")
                except Exception:
                    print(f"    Result: HTTP 200 but not JSON")
            elif is_challenge:
                print(f"    Result: BOT CHALLENGE even from browser context!")
            elif res.status in (401, 403):
                print(f"    Result: AUTH REJECTED ({res.status})")
            else:
                print(f"    Result: HTTP {res.status}: {text[:100]}")
        except Exception as e:
            print(f"    FAILED: {e}")

        # Step 7: Test quota fetch using requests (same cookies, different HTTP stack)
        print(f"  Step 7: Fetching quota via Python requests (same cookies)...")
        cookie_dict = {c["name"]: c["value"] for c in cookies if "name" in c and "value" in c}
        req_headers = {
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        if xsrf:
            req_headers["x-xsrf-token"] = xsrf
        try:
            resp = requests.post(QUOTA_URL, json={}, cookies=cookie_dict, headers=req_headers, timeout=15)
            text = resp.text.strip()
            is_challenge = text.startswith("<!doctype") or "recaptcha" in text.lower()
            print(f"    HTTP status: {resp.status_code}")
            if resp.status_code == 200 and not is_challenge:
                try:
                    data = resp.json()
                    gpu = data.get("gpuQuota", {})
                    print(f"    Result: SUCCESS")
                    print(f"    GPU Used: {gpu.get('timeUsed', '?')} / {gpu.get('totalTimeAllowed', '?')}")
                except Exception:
                    print(f"    Result: HTTP 200 but not JSON")
            elif is_challenge:
                print(f"    Result: BOT CHALLENGE (clearance cookie IP-bound?)")
                print(f"    Has recaptcha-ca-e: {has_clearance}")
            elif resp.status_code in (401, 403):
                print(f"    Result: AUTH REJECTED ({resp.status_code})")
            else:
                print(f"    Result: HTTP {resp.status_code}")
        except Exception as e:
            print(f"    FAILED: {e}")

        browser.close()


def test_playwright_login(redis_conn, account_filter: str = None):
    """Run Playwright login tests in both headless and headed modes."""
    if not redis_conn:
        return

    # Load account credentials from Redis
    raw = redis_conn.get("orchestrator-accounts-llama-cpp") or redis_conn.get("account_creds")
    if not raw:
        section("TEST 8: Playwright login tests")
        print("  SKIP: no account credentials in Redis")
        return

    try:
        creds = json.loads(raw)
    except Exception:
        section("TEST 8: Playwright login tests")
        print("  SKIP: could not parse account credentials from Redis")
        return

    if not isinstance(creds, list) or not creds:
        section("TEST 8: Playwright login tests")
        print("  SKIP: empty credentials list")
        return

    # Pick first account or the filtered one
    target = None
    for acc in creds:
        acc_id = acc.get("account_id") or acc.get("kaggle_username")
        if account_filter and acc_id != account_filter:
            continue
        target = acc
        break

    if not target:
        section("TEST 8: Playwright login tests")
        print(f"  SKIP: account '{account_filter}' not found in credentials")
        return

    # Run headless test
    _run_playwright_login_test(target, headless=True, label="a")

    # Run headed test (will use Xvfb if no display)
    has_display = bool(os.environ.get("DISPLAY"))
    if has_display:
        _run_playwright_login_test(target, headless=False, label="b")
    else:
        section("TEST 8b: Playwright login (headed)")
        print(f"  SKIP: no DISPLAY environment variable set")
        print(f"  Run with 'xvfb-run python test.py ...' to test headed mode")


def test_tls_fingerprint():
    """Check if TLS/SSL details might matter."""
    section("TEST 7: TLS details")
    import ssl
    ctx = ssl.create_default_context()
    print(f"  OpenSSL version: {ssl.OPENSSL_VERSION}")
    print(f"  Default protocol: {ctx.protocol}")
    print(f"  Python version: {sys.version}")
    print(f"  requests version: {requests.__version__}")
    try:
        import urllib3
        print(f"  urllib3 version: {urllib3.__version__}")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Kaggle IP-block diagnostic tool")
    parser.add_argument("--redis-url", help="Redis connection URL")
    parser.add_argument("--account", help="Test a specific account only")
    parser.add_argument("--skip-playwright", action="store_true", help="Skip Playwright browser login tests")
    parser.add_argument("--playwright-only", action="store_true", help="Run only Playwright login tests")
    args = parser.parse_args()

    redis_url = args.redis_url or os.environ.get("REDIS_URL")

    print("Kaggle IP-Block Diagnostic Tool")
    print(f"Running at: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"Hostname: {socket.gethostname()}")

    # --- Tests that don't need Redis ---
    if not args.playwright_only:
        public_ip = test_outbound_ip()
        test_dns_resolution()
        homepage_ok = test_kaggle_homepage_no_cookies()
        api_v1_ok = test_kaggle_api_v1_no_auth()
        quota_no_cookies_ok = test_quota_no_cookies()
        test_tls_fingerprint()
    else:
        public_ip = None
        homepage_ok = True
        api_v1_ok = True
        quota_no_cookies_ok = True

    # --- Tests with session cookies from Redis ---
    if not redis_url:
        section("SKIPPED: Session-based tests (no --redis-url or REDIS_URL)")
        print("  Provide Redis URL to test with real session cookies.")
        r = None
    else:
        section("Connecting to Redis")
        try:
            r = Redis.from_url(redis_url, ssl_check_hostname=False, decode_responses=True)
            r.ping()
            print(f"  Connected successfully.")
        except Exception as e:
            print(f"  FAILED to connect: {e}")
            r = None

        if r and not args.playwright_only:
            prefix = f"kaggle-session-{SESSION_KEY_PREFIX}"
            keys = [k for k in r.keys(f"{prefix}:*")]
            print(f"  Found {len(keys)} session key(s) with prefix '{prefix}:'")

            for key in sorted(keys):
                acc_id = key.split(":")[-1]
                if args.account and acc_id != args.account:
                    continue

                try:
                    val = json.loads(r.get(key))
                except Exception:
                    print(f"  {acc_id}: could not parse session JSON")
                    continue

                status = val.get("status", "?")
                gen_at = val.get("generated_at", "?")
                storage = val.get("storage_state", {})
                cookies = storage.get("cookies", [])

                print(f"\n  Account: {acc_id}")
                print(f"    Redis status: {status}")
                print(f"    Generated at: {gen_at}")
                print(f"    Cookie count: {len(cookies)}")

                if not cookies:
                    print(f"    SKIP: no cookies in storage_state")
                    continue

                test_quota_with_session(acc_id, cookies)
                test_quota_clearance_cookie_only(cookies)

    # --- Playwright Browser Login Tests ---
    if not args.skip_playwright and r is not None:
        test_playwright_login(r, args.account)

    # --- Summary ---
    section("DIAGNOSIS SUMMARY")
    print(f"  Public IP:                  {public_ip or 'unknown'}")
    print(f"  Homepage (no cookies):      {'PASS' if homepage_ok else 'BLOCKED (bot challenge)'}")
    print(f"  Official API /api/v1:       {'PASS' if api_v1_ok else 'BLOCKED or ERROR'}")
    print(f"  Quota endpoint (no cookies):{'Reachable (401)' if quota_no_cookies_ok else 'BLOCKED (challenge HTML)'}")

    if not homepage_ok and not quota_no_cookies_ok:
        print()
        print("  All cookieless requests get bot-challenged on this IP.")
        print("  This does NOT necessarily mean the IP is permanently blocked.")
        print("  Kaggle challenges ALL cookieless requests (even residential IPs).")
        print("  The recaptcha-ca-e clearance cookie from a browser session is")
        print("  what bypasses the WAF. Check TEST 6b output above to confirm.")
        print()
        print("  If TEST 6 (with cookies) PASSED and TEST 6b shows clearance")
        print("  cookie is required: the session seeder must capture this cookie")
        print("  and it must be sent with every quota request.")
        print()
        print("  If TEST 6 (with cookies) FAILED: the clearance cookie may be")
        print("  IP-bound (issued to laptop IP, rejected from this IP).")
    elif quota_no_cookies_ok and homepage_ok:
        print()
        print("  CONCLUSION: This IP is NOT blocked by Kaggle.")
        print("  If quota checks still fail, the session cookies are expired.")
        print("  Re-generate sessions with generate_kaggle_sessions_redis.py.")
    elif not homepage_ok and quota_no_cookies_ok:
        print()
        print("  CONCLUSION: Homepage gets challenged but API endpoint is reachable.")
        print("  The internal API may have different WAF rules than the homepage.")
        print("  Session cookies should work if valid.")
    else:
        print()
        print("  CONCLUSION: Mixed results. Check individual test outputs above.")


if __name__ == "__main__":
    main()
