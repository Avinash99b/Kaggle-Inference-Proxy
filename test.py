#!/usr/bin/env python3
"""
test.py -- Kaggle network reachability diagnostic tool.

Run this INSIDE the Docker container (or on any host) to determine whether
Kaggle API / quota failures are caused by the server's IP being blocked by
Kaggle / Google Cloud Armor, or by something else (DNS, TLS, missing headers).

The orchestrator authenticates every account with its own `kaggle_api_token`
(via the Kaggle SDK/CLI); it does not use browser login sessions or session
cookies. This script therefore performs cookie-less reachability checks only.

Usage:
    # Inside container:
    python test.py

Requires: requests
"""

import socket
import sys
import time

try:
    import requests
except ImportError:
    print("FATAL: 'requests' package not installed.", file=sys.stderr)
    sys.exit(1)


QUOTA_URL = "https://www.kaggle.com/api/i/kernels.KernelsService/GetAcceleratorQuotaStatistics"
KAGGLE_HOMEPAGE = "https://www.kaggle.com/"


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
            r.json()
            is_json = True
            print("  Response is valid JSON: True")
        except Exception:
            text = r.text[:200]
            is_challenge = "recaptcha" in text.lower() or "checking your browser" in text.lower()
            print("  Response is valid JSON: False")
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
            print("  --> IP-level block: Kaggle's WAF intercepts BEFORE checking credentials")
        elif is_auth_error:
            print("  --> No IP block: endpoint reachable, just needs valid credentials")
        else:
            print(f"  --> Unexpected: status={r.status_code}, body={text[:150]}")
        return is_auth_error  # 401 means reachable, just unauthenticated
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_tls_fingerprint():
    """Check if TLS/SSL details might matter."""
    section("TEST 6: TLS details")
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
    print("Kaggle Network Reachability Diagnostic")
    print(f"Running at: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"Hostname: {socket.gethostname()}")

    public_ip = test_outbound_ip()
    test_dns_resolution()
    homepage_ok = test_kaggle_homepage_no_cookies()
    api_v1_ok = test_kaggle_api_v1_no_auth()
    quota_no_cookies_ok = test_quota_no_cookies()
    test_tls_fingerprint()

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
        print("  The orchestrator authenticates with per-account Kaggle API tokens,")
        print("  not browser session cookies; check the token and account quota.")
    elif quota_no_cookies_ok and homepage_ok:
        print()
        print("  CONCLUSION: This IP is NOT blocked by Kaggle.")
        print("  If quota checks still fail, verify the account's kaggle_api_token.")
    elif not homepage_ok and quota_no_cookies_ok:
        print()
        print("  CONCLUSION: Homepage gets challenged but API endpoint is reachable.")
        print("  The internal API may have different WAF rules than the homepage.")
    else:
        print()
        print("  CONCLUSION: Mixed results. Check individual test outputs above.")


if __name__ == "__main__":
    main()