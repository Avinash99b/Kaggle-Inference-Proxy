"""
tests/test_kaggle_session_recovery.py
================================================================================
Comprehensive regression test suite for Kaggle session and quota recovery:
1. Valid session: storage_state valid -> quota succeeds -> quota persisted
2. Expired session with fresh Redis session: 401 -> reload Redis -> quota succeeds -> recovered
3. Expired session with fresh fallback file session: 401 -> reload fallback -> quota succeeds -> recovered
4. Expired session and no replacement session: 401 -> marks SESSION_EXPIRED without login attempts
5. Missing session: marks SESSION_EXPIRED without login attempts
6. Manual refresh of SESSION_EXPIRED account: recovery hierarchy recovers account without hang
7. Manual refresh failure: API returns explicit error / 502 (no false HTTP 200 success)
8. Healthy manual refresh: uses storage_state fast path without forcing login
9. Stale in-memory session: dynamically reloaded from persistent sources
10. State transition: SESSION_EXPIRED -> recovered -> ACTIVE/ok (no stale SESSION_EXPIRED in Redis)
11. Persistent single browser reuse
12. Expired session fails without login attempts
13. Redis accounts_seeded flag triggers session reload and quota refresh
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

# Add paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

# Set dummy env vars to allow importing orchestrator without full live config
os.environ.setdefault("PROXY_SHARED_SECRET", "dummy_secret")
os.environ.setdefault("ORCHESTRATOR_CONFIG", base64.b64encode(json.dumps({
    "proxy_url": "http://localhost:8000",
    "proxy_shared_secret": "dummy_secret",
    "orchestrator_port": 5000,
    "orchestrator_api_shared_secret": "test_shared_secret",
    "accounts": [
        {
            "username": "user1@example.com",
            "password": "pass1_password",
            "kaggle_username": "user1",
            "kaggle_api_token": "KGAT_test1"
        },
        {
            "username": "user2@example.com",
            "password": "pass2_password",
            "kaggle_username": "user3",
            "kaggle_api_token": "KGAT_test2"
        },
        {
            "username": "user3@example.com",
            "password": "pass3_password",
            "kaggle_username": "user2",
            "kaggle_api_token": "KGAT_test3"
        }
    ]
}).encode("utf-8")).decode("utf-8"))

from fastapi import HTTPException
from Orchestrator.orchestrator import (
    AccountState,
    KaggleService,
    KaggleSessionError,
    KaggleSessionManager,
    Orchestrator,
    refresh_account,
    orch,
)


class TestKaggleSessionRecovery(unittest.TestCase):
    """Regression test cases covering the entire Kaggle session and quota lifecycle."""

    def setUp(self):
        self.mgr = KaggleSessionManager()
        self.account_healthy = AccountState(
            account_id="user2",
            username="user3@example.com",
            password="pass3_password",
            kaggle_username="user2",
            kaggle_api_token="KGAT_test3",
            gpu_quota_total_seconds=108000,
            gpu_quota_used_seconds=0,
            gpu_quota_remaining_seconds=108000,
            gpu_quota_refresh_time="",
            last_quota_update=0,
        )
        self.account_expired = AccountState(
            account_id="user1",
            username="user1@example.com",
            password="pass1_password",
            kaggle_username="user1",
            kaggle_api_token="KGAT_test1",
            gpu_quota_total_seconds=0,
            gpu_quota_used_seconds=0,
            gpu_quota_remaining_seconds=0,
            gpu_quota_refresh_time="",
            last_quota_update=0,
        )

    def tearDown(self):
        self.mgr.close()

    def test_1_valid_session_fast_path(self):
        """Test 1: storage_state is valid -> quota succeeds on attempt 1 -> no reauth or reload."""
        valid_storage = {"cookies": [{"name": "ka_sessionid", "value": "valid_token"}]}
        self.mgr._sessions["user2"] = {
            "storage_state": valid_storage,
            "generated_at": "2026-09-18T00:00:00+00:00",
            "last_verified": None,
            "next_reauth_after": "2026-09-25T00:00:00+00:00",
            "last_auth_failure": None,
            "status": "ok",
        }
        mock_quota_response = {
            "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "1800s"},
            "quotaRefreshTime": "2026-09-20T00:00:00Z"
        }

        with patch.object(self.mgr, "_try_quota_with_storage_state", return_value=mock_quota_response) as mock_try, \
             patch.object(self.mgr, "reload_session_from_sources") as mock_reload:
            res = self.mgr._run_on_playwright_thread(self.mgr.get_quota, self.account_healthy)
            self.assertEqual(res, mock_quota_response)
            mock_try.assert_called_once_with(valid_storage)
            mock_reload.assert_not_called()
            snap = self.mgr.get_status_snapshot("user2")
            self.assertEqual(snap["status"], "ok")
            self.assertIsNotNone(snap["last_verified"])

    def test_2_expired_session_recovered_from_redis(self):
        """Test 2: in-memory session returns 401 -> reload from Redis succeeds -> account recovered."""
        old_storage = {"cookies": [{"name": "ka_sessionid", "value": "stale_token"}]}
        new_storage = {"cookies": [{"name": "ka_sessionid", "value": "fresh_redis_token"}]}
        self.mgr._sessions["user1"] = {
            "storage_state": old_storage,
            "generated_at": "2026-09-10T00:00:00+00:00",
            "last_verified": None,
            "next_reauth_after": "2026-09-25T00:00:00+00:00",
            "last_auth_failure": None,
            "status": "SESSION_EXPIRED",
        }

        # Mock Redis
        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_session.return_value = {
            "storage_state": new_storage,
            "generated_at": "2026-09-19T01:00:00+00:00",
            "status": "ok",
        }
        self.mgr.redis = mock_redis

        def side_effect_try(storage):
            if storage == old_storage:
                raise KaggleSessionError("HTTP 401: Unauthenticated")
            return {
                "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "0s"},
                "quotaRefreshTime": "2026-09-20T00:00:00Z"
            }

        with patch.object(self.mgr, "_try_quota_with_storage_state", side_effect=side_effect_try):
            res = self.mgr._run_on_playwright_thread(self.mgr.get_quota, self.account_expired, manual_refresh=True)
            self.assertIn("gpuQuota", res)
            snap = self.mgr.get_status_snapshot("user1")
            self.assertEqual(snap["status"], "ok")

    def test_3_expired_session_recovered_from_fallback_file(self):
        """Test 3: in-memory session returns 401 -> reload from fallback file -> quota succeeds."""
        old_storage = {"cookies": [{"name": "ka_sessionid", "value": "stale_token"}]}
        fresh_storage = {"cookies": [{"name": "ka_sessionid", "value": "fresh_file_token"}]}
        self.mgr._sessions["user3"] = {
            "storage_state": old_storage,
            "generated_at": "2026-09-10T00:00:00+00:00",
            "last_verified": None,
            "next_reauth_after": "2026-09-25T00:00:00+00:00",
            "last_auth_failure": None,
            "status": "SESSION_EXPIRED",
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
            json.dump({
                "version": 1,
                "accounts": {
                    "user3": {
                        "storage_state": fresh_storage,
                        "generated_at": "2026-09-19T02:00:00+00:00",
                    }
                }
            }, tf)
            fallback_path = tf.name

        try:
            with patch.dict(os.environ, {"KAGGLE_SESSIONS_PATH": fallback_path}):
                def side_effect_try(storage):
                    if storage == old_storage:
                        raise KaggleSessionError("HTTP 401: Unauthenticated")
                    return {
                        "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "100s"},
                        "quotaRefreshTime": "2026-09-20T00:00:00Z"
                    }

                with patch.object(self.mgr, "_try_quota_with_storage_state", side_effect=side_effect_try):
                    res = self.mgr._run_on_playwright_thread(self.mgr.get_quota, AccountState(
                        account_id="user3",
                        username="user2@example.com",
                        password="pass2_password",
                        kaggle_username="user3",
                        kaggle_api_token="KGAT_test2",
                        gpu_quota_total_seconds=0,
                        gpu_quota_used_seconds=0,
                        gpu_quota_remaining_seconds=0,
                        gpu_quota_refresh_time="",
                        last_quota_update=0,
                    ), manual_refresh=True)
                    self.assertIn("gpuQuota", res)
                    snap = self.mgr.get_status_snapshot("user3")
                    self.assertEqual(snap["status"], "ok")
        finally:
            if os.path.exists(fallback_path):
                os.remove(fallback_path)

    def test_4_expired_session_and_no_replacement_marks_session_expired(self):
        """Test 4: 401 -> no replacement session -> marks SESSION_EXPIRED without login attempts."""
        old_storage = {"cookies": [{"name": "ka_sessionid", "value": "stale_token"}]}
        self.mgr._sessions["user1"] = {
            "storage_state": old_storage,
            "generated_at": "2026-09-10T00:00:00+00:00",
            "last_verified": None,
            "next_reauth_after": "2026-09-11T00:00:00+00:00",  # window open
            "last_auth_failure": None,
            "status": "ok",
        }

        with patch.object(self.mgr, "_try_quota_with_storage_state", side_effect=KaggleSessionError("HTTP 401")), \
             patch.object(self.mgr, "reload_session_from_sources", return_value=False):
            with self.assertRaises(KaggleSessionError) as ctx:
                self.mgr._run_on_playwright_thread(self.mgr.get_quota, self.account_expired)
            self.assertIn("missing or expired; login is disabled in orchestrator", str(ctx.exception))
            snap = self.mgr.get_status_snapshot("user1")
            self.assertEqual(snap["status"], "SESSION_EXPIRED")
            self.assertIsNotNone(snap["last_auth_failure"])

    def test_5_missing_session_marks_session_expired_without_login(self):
        """Test 5: missing session -> marks SESSION_EXPIRED without login attempt -> raises KaggleSessionError."""
        acc = AccountState(
            account_id="nonexistent_acc",
            username="none@example.com",
            password="pass",
            kaggle_username="nonexistent_acc",
            kaggle_api_token="KGAT_nonexistent",
        )
        with patch.object(self.mgr, "reload_session_from_sources", return_value=False):
            with self.assertRaises(KaggleSessionError) as ctx:
                self.mgr._run_on_playwright_thread(self.mgr.get_quota, acc)
            self.assertIn("missing or expired; login is disabled in orchestrator", str(ctx.exception))
            snap = self.mgr.get_status_snapshot("nonexistent_acc")
            self.assertEqual(snap["status"], "SESSION_EXPIRED")
            self.assertIsNotNone(snap["last_auth_failure"])

    def test_6_manual_refresh_of_session_expired_account(self):
        """Test 6: manual refresh executes recovery hierarchy even if account is currently SESSION_EXPIRED."""
        self.mgr._sessions["user1"] = {
            "storage_state": {"cookies": []},
            "generated_at": "2026-09-10T00:00:00+00:00",
            "last_verified": None,
            "next_reauth_after": "2026-09-30T00:00:00+00:00",  # Window closed normally!
            "last_auth_failure": "2026-09-18T00:00:00+00:00",
            "status": "SESSION_EXPIRED",
        }
        fresh_storage = {"cookies": [{"name": "ka_sessionid", "value": "fresh_token"}]}

        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_session.return_value = {
            "storage_state": fresh_storage,
            "generated_at": "2026-09-19T03:00:00+00:00",
            "status": "ok",
        }
        self.mgr.redis = mock_redis

        quota_response = {
            "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "500s"},
            "quotaRefreshTime": "2026-09-20T00:00:00Z"
        }

        with patch.object(self.mgr, "_try_quota_with_storage_state", return_value=quota_response) as mock_try:
            # manual_refresh=True allows recovery even though next_reauth_after was in future
            res = self.mgr._run_on_playwright_thread(self.mgr.get_quota, self.account_expired, manual_refresh=True)
            self.assertEqual(res, quota_response)
            snap = self.mgr.get_status_snapshot("user1")
            self.assertEqual(snap["status"], "ok")

    def test_7_manual_refresh_failure_does_not_report_success(self):
        """Test 7: when quota refresh fails, refresh_account raises HTTPException(502), not false success."""
        orch.accounts["user1"] = self.account_expired
        orch.kaggle.refresh_quota = AsyncMock(return_value=None)

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(refresh_account("user1"))
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("Failed to refresh quota", ctx.exception.detail)

    def test_8_healthy_manual_refresh_no_forced_login(self):
        """Test 8: manual refresh on healthy account does not force login and uses storage_state."""
        valid_storage = {"cookies": [{"name": "ka_sessionid", "value": "valid_token"}]}
        self.mgr._sessions["user2"] = {
            "storage_state": valid_storage,
            "generated_at": "2026-09-18T00:00:00+00:00",
            "last_verified": None,
            "next_reauth_after": "2026-09-25T00:00:00+00:00",
            "last_auth_failure": None,
            "status": "ok",
        }
        quota_response = {
            "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "0s"},
            "quotaRefreshTime": "2026-09-20T00:00:00Z"
        }

        with patch.object(self.mgr, "_try_quota_with_storage_state", return_value=quota_response) as mock_try:
            res = self.mgr._run_on_playwright_thread(self.mgr.get_quota, self.account_healthy, manual_refresh=True)
            self.assertEqual(res, quota_response)
            mock_try.assert_called_once_with(valid_storage)

    def test_9_stale_in_memory_session_reloaded_from_redis(self):
        """Test 9: stale in-memory session is replaced when Redis has a newer session."""
        stale_storage = {"cookies": [{"name": "ka_sessionid", "value": "stale"}]}
        new_storage = {"cookies": [{"name": "ka_sessionid", "value": "new_from_redis"}]}
        self.mgr._sessions["user1"] = {
            "storage_state": stale_storage,
            "generated_at": "2026-09-10T00:00:00+00:00",
            "status": "ok",
        }

        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_session.return_value = {
            "storage_state": new_storage,
            "generated_at": "2026-09-19T00:00:00+00:00",
            "status": "ok",
        }
        self.mgr.redis = mock_redis

        self.mgr.reload_session_from_sources("user1")
        self.assertEqual(self.mgr._sessions["user1"]["storage_state"], new_storage)
        self.assertEqual(self.mgr._sessions["user1"]["generated_at"], "2026-09-19T00:00:00+00:00")

    def test_10_state_transition_session_expired_to_active(self):
        """Test 10: SESSION_EXPIRED cleanly transitions to ok and persists ok to Redis."""
        self.mgr._sessions["user1"] = {
            "storage_state": {"cookies": []},
            "generated_at": "2026-09-10T00:00:00+00:00",
            "last_verified": None,
            "next_reauth_after": "2026-09-25T00:00:00+00:00",
            "last_auth_failure": "2026-09-18T00:00:00+00:00",
            "status": "SESSION_EXPIRED",
        }
        mock_redis = MagicMock()
        mock_redis.available = True
        self.mgr.redis = mock_redis

        self.mgr._mark_verified("user1")
        snap = self.mgr.get_status_snapshot("user1")
        self.assertEqual(snap["status"], "ok")
        self.assertIsNone(snap["last_auth_failure"])
        self.assertIsNotNone(snap["last_verified"])

        # Verify Redis was updated with status="ok"
        mock_redis.save_session.assert_called_with("user1", self.mgr._sessions["user1"])
        self.assertEqual(self.mgr._sessions["user1"]["status"], "ok")

    def test_11_single_browser_instance_reuse(self):
        """Test 11: _get_browser launches Chromium only once and reuses the single instance."""
        mock_pw = MagicMock()
        mock_browser = MagicMock()
        mock_browser.is_connected.return_value = True
        mock_pw.chromium.launch.return_value = mock_browser

        with patch.object(self.mgr, "_ensure_playwright", return_value=mock_pw):
            b1 = self.mgr._get_browser()
            b2 = self.mgr._get_browser()
            self.assertIs(b1, b2)
            # Ensure chromium.launch was only called once
            mock_pw.chromium.launch.assert_called_once()

    def test_12_expired_session_fails_without_login_attempts(self):
        """Test 12: Invalid session fails immediately without login attempts and sets SESSION_EXPIRED."""
        acc = AccountState(
            account_id="user1",
            username="test@example.com",
            password="password",
            kaggle_username="user1",
            kaggle_api_token="KGAT_test",
        )
        self.mgr._sessions["user1"] = {
            "storage_state": {"cookies": []},
            "generated_at": "2026-09-10T00:00:00+00:00",
            "last_verified": "2026-09-20T00:00:00+00:00",
            "next_reauth_after": "2026-09-30T00:00:00+00:00",
            "status": "ok",
        }
        with patch.object(self.mgr, "_try_quota_with_storage_state") as mock_try, \
             patch.object(self.mgr, "reload_session_from_sources", return_value=False):

            mock_try.side_effect = KaggleSessionError("HTTP 401: Unauthenticated")

            with self.assertRaises(KaggleSessionError) as ctx:
                self.mgr._run_on_playwright_thread(self.mgr.get_quota, acc, force_login=False, manual_refresh=False)

            self.assertIn("missing or expired; login is disabled in orchestrator", str(ctx.exception))
            snap = self.mgr.get_status_snapshot("user1")
            self.assertEqual(snap["status"], "SESSION_EXPIRED")
            self.assertIsNotNone(snap["last_auth_failure"])

    def test_13_accounts_seeded_monitor_triggers_session_and_quota_reload(self):
        """Test 13: _accounts_seeded_monitor_loop detects flag, reloads sessions & quotas, and resets flag."""
        orch_instance = Orchestrator()
        orch_instance.accounts = {
            "user1": self.account_expired,
            "user2": self.account_healthy,
        }
        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.get.return_value = "true"
        orch_instance.sessions.redis = mock_redis

        with patch.object(orch_instance.sessions, "load_sessions_from_redis") as mock_load_sessions, \
             patch.object(orch_instance, "refresh_quotas", new_callable=AsyncMock) as mock_refresh_quotas, \
             patch.object(orch_instance.websocket, "broadcast", new_callable=AsyncMock) as mock_broadcast, \
             patch.object(orch_instance, "save_state"), \
             patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:

            # First sleep succeeds (run iteration), second sleep raises CancelledError to break loop
            mock_sleep.side_effect = [None, asyncio.CancelledError()]

            asyncio.run(orch_instance._accounts_seeded_monitor_loop())

            mock_load_sessions.assert_called_once_with({"user1", "user2"})
            mock_refresh_quotas.assert_called_once_with(manual_refresh=True)
            mock_redis.set.assert_called_with("accounts_seeded", "false")
            mock_broadcast.assert_called_once()

    def test_14_try_quota_with_storage_state_request_post_success(self):
        """Test 14: _try_quota_with_storage_state uses requests.post with XSRF token and parses JSON."""
        storage_state = {
            "cookies": [
                {"name": "CSRF-TOKEN", "value": "csrf_val"},
                {"name": "XSRF-TOKEN", "value": "xsrf%20token%20val"},
            ]
        }
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.ok = True
        mock_res.text = '{"gpuQuota": {"totalTimeAllowed": "108000s"}}'
        mock_res.json.return_value = {"gpuQuota": {"totalTimeAllowed": "108000s"}}

        with patch("requests.post", return_value=mock_res) as mock_post:
            result = self.mgr._try_quota_with_storage_state(storage_state)

        self.assertEqual(result, {"gpuQuota": {"totalTimeAllowed": "108000s"}})
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        self.assertIn("GetAcceleratorQuotaStatistics", args[0])
        self.assertEqual(kwargs["headers"]["x-xsrf-token"], "xsrf token val")
        self.assertEqual(kwargs["cookies"]["CSRF-TOKEN"], "csrf_val")

    def test_15_try_quota_with_storage_state_request_post_unauthenticated(self):
        """Test 15: _try_quota_with_storage_state raises KaggleSessionError on 401 response."""
        storage_state = {"cookies": []}
        mock_res = MagicMock()
        mock_res.status_code = 401
        mock_res.ok = False
        mock_res.text = '{"error": "unauthenticated"}'

        with patch("requests.post", return_value=mock_res):
            with self.assertRaises(KaggleSessionError) as ctx:
                self.mgr._try_quota_with_storage_state(storage_state)

        self.assertIn("session no longer authenticated (HTTP 401)", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
