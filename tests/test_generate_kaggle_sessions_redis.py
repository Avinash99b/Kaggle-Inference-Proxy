"""
tests/test_generate_kaggle_sessions_redis.py
================================================================================
Test suite for Orchestrator/generate_kaggle_sessions_redis.py covering:
1. --quota-only argument parsing
2. Quota time parsing and XSRF extraction helpers
3. Target account discovery from credentials and session keys
4. refresh_account_quota execution on HTTP 200 (quota parsing, redis saving, session update)
5. refresh_account_quota challenge page fallback and retry
6. Batch execution setting accounts_seeded='true' in Redis
7. Skipping accounts without existing session or storage_state
"""

import json
import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

# Ensure paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

import Orchestrator.generate_kaggle_sessions_redis as gen_redis


class FakeRedisClient:
    """In-memory Redis client simulator for testing."""

    def __init__(self):
        self.data = {}

    def ping(self):
        return True

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, **kwargs):
        self.data[key] = str(value)
        return True

    def delete(self, key):
        return self.data.pop(key, None) is not None

    def keys(self, pattern="*"):
        import fnmatch
        return [k for k in self.data.keys() if fnmatch.fnmatch(k, pattern)]

    def exists(self, key):
        return key in self.data

    def close(self):
        pass


class TestGenerateKaggleSessionsRedis(unittest.TestCase):
    """Test suite covering --quota-only functionality in generate_kaggle_sessions_redis.py."""

    def test_parse_args_quota_only_flag(self):
        """Test 1: parse_args parses --quota-only and default values."""
        with patch.object(sys, "argv", ["generate_kaggle_sessions_redis.py", "--redis-url", "redis://localhost:6379"]):
            args = gen_redis.parse_args()
            self.assertFalse(args.quota_only)
            self.assertFalse(args.headed)

        with patch.object(
            sys,
            "argv",
            [
                "generate_kaggle_sessions_redis.py",
                "--redis-url", "redis://localhost:6379",
                "--quota-only",
                "--headed",
                "--account", "test_user",
                "--key-suffix", "custom-suffix",
                "--timeout", "45",
            ],
        ):
            args = gen_redis.parse_args()
            self.assertTrue(args.quota_only)
            self.assertTrue(args.headed)
            self.assertEqual(args.account, "test_user")
            self.assertEqual(args.key_suffix, "custom-suffix")
            self.assertEqual(args.timeout, 45)

    def test_parse_quota_time(self):
        """Test 2: parse_quota_time handles 's' suffix, hour values, numerics, and fallbacks."""
        self.assertEqual(gen_redis.parse_quota_time("108000s"), 108000)
        self.assertEqual(gen_redis.parse_quota_time("  7200s  "), 7200)
        self.assertEqual(gen_redis.parse_quota_time("30"), 108000)
        self.assertEqual(gen_redis.parse_quota_time("1.5"), 5400)
        self.assertEqual(gen_redis.parse_quota_time(3600), 3600)
        self.assertEqual(gen_redis.parse_quota_time(7200.0), 7200)
        self.assertEqual(gen_redis.parse_quota_time("invalid"), 0)
        self.assertEqual(gen_redis.parse_quota_time(None), 0)

    def test_extract_xsrf_token(self):
        """Test 3: extract_xsrf_token extracts XSRF, __Host-XSRF, or CSRF token from cookies."""
        storage_state = {
            "cookies": [
                {"name": "session_id", "value": "xyz123"},
                {"name": "XSRF-TOKEN", "value": "test_xsrf_token%3D%3D"},
            ]
        }
        self.assertEqual(gen_redis.extract_xsrf_token(storage_state), "test_xsrf_token==")

        cookies_list = [
            {"name": "__Host-XSRF-TOKEN", "value": "host_token"},
        ]
        self.assertEqual(gen_redis.extract_xsrf_token(cookies_list), "host_token")

        no_token = {"cookies": [{"name": "other", "value": "123"}]}
        self.assertEqual(gen_redis.extract_xsrf_token(no_token), "")
        self.assertEqual(gen_redis.extract_xsrf_token({}), "")

    def test_get_target_accounts_quota_only(self):
        """Test 4: Discovers accounts from credentials and session keys, respecting filters."""
        fake_redis = FakeRedisClient()
        key_suffix = "test-suffix"

        # Add accounts via credentials
        fake_redis.set(
            f"orchestrator-accounts-{key_suffix}",
            json.dumps([{"account_id": "acc_cred1"}, {"account_id": "acc_cred2"}]),
        )

        # Add accounts via session keys
        fake_redis.set(f"kaggle-session-{key_suffix}:acc_cred2", json.dumps({"status": "ok"}))
        fake_redis.set(f"kaggle-session-{key_suffix}:acc_session_only", json.dumps({"status": "ok"}))

        # Should discover all 3 accounts deduplicated
        accounts = gen_redis.get_target_accounts_quota_only(fake_redis, key_suffix=key_suffix)
        self.assertEqual(accounts, ["acc_cred1", "acc_cred2", "acc_session_only"])

        # With specified account
        filtered = gen_redis.get_target_accounts_quota_only(
            fake_redis, key_suffix=key_suffix, specified_account="acc_session_only"
        )
        self.assertEqual(filtered, ["acc_session_only"])

    def test_refresh_account_quota_success(self):
        """Test 5: refresh_account_quota queries endpoint, parses quota, saves to Redis, and updates session."""
        fake_redis = FakeRedisClient()
        key_suffix = "llama-cpp"
        account_id = "test_user_1"

        initial_storage = {
            "cookies": [{"name": "XSRF-TOKEN", "value": "tok123"}],
            "origins": [],
        }
        fresh_storage = {
            "cookies": [{"name": "XSRF-TOKEN", "value": "tok123_refreshed"}],
            "origins": [],
        }

        session_payload = {
            "storage_state": initial_storage,
            "generated_at": "2026-09-20T00:00:00+00:00",
            "last_verified": "2026-09-20T00:00:00+00:00",
            "status": "SESSION_EXPIRED",
            "last_auth_failure": "expired previously",
        }

        # Mock Playwright
        mock_pw = MagicMock()
        mock_browser = MagicMock()
        mock_context = MagicMock()
        mock_page = MagicMock()

        mock_pw.chromium.launch.return_value = mock_browser
        mock_browser.new_context.return_value = mock_context
        mock_context.new_page.return_value = mock_page
        mock_context.storage_state.return_value = fresh_storage

        # Mock Quota response
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.text.return_value = '{"gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "18000s"}}'
        mock_response.json.return_value = {
            "gpuQuota": {
                "totalTimeAllowed": "108000s",
                "timeUsed": "18000s",
            },
            "quotaRefreshTime": "2026-09-30T00:00:00Z",
        }
        mock_context.request.post.return_value = mock_response

        quota_snap, returned_storage = gen_redis.refresh_account_quota(
            mock_pw,
            account_id,
            session_payload,
            headed=False,
            timeout_sec=30,
            redis_client=fake_redis,
            key_suffix=key_suffix,
        )

        # Verify quota parsed correctly
        self.assertEqual(quota_snap["gpu_quota_total_seconds"], 108000)
        self.assertEqual(quota_snap["gpu_quota_used_seconds"], 18000)
        self.assertEqual(quota_snap["gpu_quota_remaining_seconds"], 90000)
        self.assertEqual(quota_snap["gpu_quota_refresh_time"], "2026-09-30T00:00:00Z")

        # Verify saved to Redis quota key
        quota_key = f"kaggle-quota-{key_suffix}:{account_id}"
        self.assertTrue(fake_redis.exists(quota_key))
        saved_quota = json.loads(fake_redis.get(quota_key))
        self.assertEqual(saved_quota["gpu_quota_remaining_seconds"], 90000)

        # Verify session updated in Redis
        session_key = f"kaggle-session-{key_suffix}:{account_id}"
        self.assertTrue(fake_redis.exists(session_key))
        saved_session = json.loads(fake_redis.get(session_key))
        self.assertEqual(saved_session["status"], "ok")
        self.assertIsNone(saved_session["last_auth_failure"])
        self.assertEqual(saved_session["storage_state"], fresh_storage)
        self.assertNotEqual(saved_session["last_verified"], "2026-09-20T00:00:00+00:00")

        # Context and browser closed
        mock_context.close.assert_called_once()
        mock_browser.close.assert_called_once()

    def test_refresh_account_quota_challenge_fallback(self):
        """Test 6: Fallback to homepage navigation and retry when challenge or non-200 occurs."""
        fake_redis = FakeRedisClient()
        key_suffix = "llama-cpp"
        account_id = "test_user_challenge"

        storage_state = {"cookies": [], "origins": []}
        session_payload = {"storage_state": storage_state, "status": "ok"}

        mock_pw = MagicMock()
        mock_browser = MagicMock()
        mock_context = MagicMock()
        mock_page = MagicMock()

        mock_pw.chromium.launch.return_value = mock_browser
        mock_browser.new_context.return_value = mock_context
        mock_context.new_page.return_value = mock_page
        mock_context.storage_state.return_value = {"cookies": [{"name": "XSRF-TOKEN", "value": "refreshed"}]}

        # First request returns 403 or HTML challenge; second request returns 200 with valid quota
        res_fail = MagicMock()
        res_fail.status = 403
        res_fail.text.return_value = "<html><title>Just a moment...</title></html>"

        res_ok = MagicMock()
        res_ok.status = 200
        res_ok.text.return_value = '{"gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "0s"}}'
        res_ok.json.return_value = {
            "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "0s"},
            "quotaRefreshTime": "",
        }

        mock_context.request.post.side_effect = [res_fail, res_ok]

        quota_snap, _ = gen_redis.refresh_account_quota(
            mock_pw,
            account_id,
            session_payload,
            headed=False,
            timeout_sec=15,
            redis_client=fake_redis,
            key_suffix=key_suffix,
        )

        # Verified fallback page.goto was called
        mock_page.goto.assert_called_with(
            "https://www.kaggle.com/",
            wait_until="domcontentloaded",
            timeout=15000,
        )
        self.assertEqual(mock_context.request.post.call_count, 2)
        self.assertEqual(quota_snap["gpu_quota_remaining_seconds"], 108000)

    def test_refresh_account_quota_invalid_storage_raises(self):
        """Test 7: Raises ValueError when storage_state is missing or invalid."""
        mock_pw = MagicMock()
        with self.assertRaises(ValueError):
            gen_redis.refresh_account_quota(
                mock_pw, "user1", {}, headed=False, timeout_sec=10
            )

        with self.assertRaises(ValueError):
            gen_redis.refresh_account_quota(
                mock_pw, "user1", {"storage_state": "not_a_dict"}, headed=False, timeout_sec=10
            )

    def test_main_quota_only_batch_execution(self):
        """Test 8: main() with --quota-only processes accounts, skips missing/invalid sessions, and sets accounts_seeded=true."""
        fake_redis = FakeRedisClient()
        key_suffix = "llama-cpp"

        # Account 1: valid session
        fake_redis.set(
            f"kaggle-session-{key_suffix}:user_valid",
            json.dumps({"storage_state": {"cookies": []}, "status": "ok"}),
        )
        # Account 2: session has invalid storage_state
        fake_redis.set(
            f"kaggle-session-{key_suffix}:user_invalid_storage",
            json.dumps({"storage_state": None, "status": "ok"}),
        )
        # Account 3: creds exist in Redis but no session key
        fake_redis.set(
            f"orchestrator-accounts-{key_suffix}",
            json.dumps([
                {"account_id": "user_valid"},
                {"account_id": "user_invalid_storage"},
                {"account_id": "user_no_session"},
            ]),
        )

        test_args = [
            "generate_kaggle_sessions_redis.py",
            "--redis-url", "redis://localhost:6379",
            "--quota-only",
        ]

        with patch.object(sys, "argv", test_args), \
             patch.object(gen_redis.Redis, "from_url", return_value=fake_redis), \
             patch.object(gen_redis, "sync_playwright") as mock_pw_ctx, \
             patch.object(gen_redis, "refresh_account_quota") as mock_refresh:

            mock_refresh.return_value = ({"gpu_quota_remaining_seconds": 50000}, {})

            gen_redis.main()

            # user_valid should have been processed
            mock_refresh.assert_called_once()
            called_acc_id = mock_refresh.call_args[0][1]
            self.assertEqual(called_acc_id, "user_valid")

            # At the end of batch, accounts_seeded="true" flag must be set
            self.assertEqual(fake_redis.get("accounts_seeded"), "true")


if __name__ == "__main__":
    unittest.main()
