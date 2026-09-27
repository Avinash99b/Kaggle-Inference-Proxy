"""
tests/test_kaggle_session_recovery.py
================================================================================
Regression test suite for Kaggle session management and Redis quota handling:
1. Quota is read from Redis snapshot (purely informational).
2. Quota falls back to defaults without network errors when Redis is absent.
3. Stale session is dynamically recovered from Redis.
4. Stale session is dynamically recovered from fallback file.
5. Session state transitions (_mark_expired, _mark_verified).
6. refresh_account loads from Redis and never raises 502.
7. refresh_all_accounts updates accounts and broadcasts.
8. create_deployment succeeds even with zero or insufficient quota.
9. _failover_idle_deployment does not exclude accounts with 0 quota.
10. scale_deployments does not filter out accounts with 0 quota.
11. Redis accounts_seeded flag triggers session reload and quota refresh.
12. KaggleSessionManager contains no Playwright or browser objects.
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
import time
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
    DeploymentState,
    KaggleService,
    KaggleSessionError,
    KaggleSessionManager,
    Orchestrator,
    refresh_account,
    refresh_all_accounts,
    scale_deployments,
    set_orchestrator,
    orch,
)


class TestKaggleSessionRecovery(unittest.TestCase):
    """Test suite covering session loading, Redis quota snapshots, and non-blocking quota behavior."""

    def setUp(self):
        set_orchestrator(orch)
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
        self.account_zero_quota = AccountState(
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

    def test_1_no_playwright_objects_in_session_manager(self):
        """Test 1: KaggleSessionManager contains no Playwright threads or browser objects."""
        self.assertFalse(hasattr(self.mgr, "_playwright"))
        self.assertFalse(hasattr(self.mgr, "_browser"))
        self.assertFalse(hasattr(self.mgr, "_browser_lock"))
        self.assertFalse(hasattr(self.mgr, "_pw_executor"))
        self.assertFalse(hasattr(self.mgr, "_ensure_playwright"))
        self.assertFalse(hasattr(self.mgr, "_run_on_playwright_thread"))
        self.assertFalse(hasattr(self.mgr, "_try_quota_with_storage_state"))

    def test_2_quota_read_from_redis_snapshot(self):
        """Test 2: KaggleService.refresh_quota reads quota directly from Redis snapshot."""
        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_quota.return_value = {
            "gpu_quota_total_seconds": 108000,
            "gpu_quota_used_seconds": 7200,
            "gpu_quota_remaining_seconds": 100800,
            "gpu_quota_refresh_time": "2026-09-30T00:00:00Z",
            "last_quota_update": time.time(),
        }
        self.mgr.redis = mock_redis
        service = KaggleService(session_manager=self.mgr)

        total, used, remaining, refresh_time = asyncio.run(service.refresh_quota(self.account_healthy))
        self.assertEqual(total, 108000)
        self.assertEqual(used, 7200)
        self.assertEqual(remaining, 100800)
        self.assertEqual(refresh_time, "2026-09-30T00:00:00Z")
        mock_redis.load_quota.assert_called_once_with("user2")

    def test_3_quota_falls_back_without_error_when_redis_unavailable(self):
        """Test 3: KaggleService.refresh_quota returns account values when Redis has no snapshot."""
        self.mgr.redis = None
        service = KaggleService(session_manager=self.mgr)

        total, used, remaining, refresh_time = asyncio.run(service.refresh_quota(self.account_healthy))
        self.assertEqual(total, 108000)
        self.assertEqual(used, 0)
        self.assertEqual(remaining, 108000)
        self.assertEqual(refresh_time, "")

    def test_4_expired_session_recovered_from_redis(self):
        """Test 4: In-memory session reloaded when Redis has fresh session."""
        old_storage = {"cookies": [{"name": "ka_sessionid", "value": "stale_token"}]}
        new_storage = {"cookies": [{"name": "ka_sessionid", "value": "fresh_redis_token"}]}
        self.mgr._sessions["user1"] = {
            "storage_state": old_storage,
            "generated_at": "2026-09-10T00:00:00+00:00",
            "status": "SESSION_EXPIRED",
        }

        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_session.return_value = {
            "storage_state": new_storage,
            "generated_at": "2026-09-19T01:00:00+00:00",
            "status": "ok",
        }
        self.mgr.redis = mock_redis

        reloaded = self.mgr.reload_session_from_sources("user1")
        self.assertTrue(reloaded)
        self.assertEqual(self.mgr._sessions["user1"]["storage_state"], new_storage)
        self.assertEqual(self.mgr._sessions["user1"]["status"], "ok")

    def test_5_expired_session_recovered_from_fallback_file(self):
        """Test 5: In-memory session reloaded from fallback file."""
        old_storage = {"cookies": [{"name": "ka_sessionid", "value": "stale_token"}]}
        fresh_storage = {"cookies": [{"name": "ka_sessionid", "value": "fresh_file_token"}]}
        self.mgr._sessions["user3"] = {
            "storage_state": old_storage,
            "generated_at": "2026-09-10T00:00:00+00:00",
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
                reloaded = self.mgr.reload_session_from_sources("user3")
                self.assertTrue(reloaded)
                self.assertEqual(self.mgr._sessions["user3"]["storage_state"], fresh_storage)
                self.assertEqual(self.mgr._sessions["user3"]["status"], "ok")
        finally:
            if os.path.exists(fallback_path):
                os.remove(fallback_path)

    def test_6_state_transitions(self):
        """Test 6: SESSION_EXPIRED cleanly transitions to ok via _mark_verified."""
        self.mgr._sessions["user1"] = {
            "storage_state": {"cookies": []},
            "generated_at": "2026-09-10T00:00:00+00:00",
            "status": "SESSION_EXPIRED",
        }
        mock_redis = MagicMock()
        mock_redis.available = True
        self.mgr.redis = mock_redis

        self.mgr._mark_verified("user1")
        snap = self.mgr.get_status_snapshot("user1")
        self.assertEqual(snap["status"], "ok")
        self.assertIsNotNone(snap["last_verified"])
        mock_redis.save_session.assert_called_with("user1", self.mgr._sessions["user1"])

        self.mgr._mark_expired("user1", "test error")
        snap = self.mgr.get_status_snapshot("user1")
        self.assertEqual(snap["status"], "SESSION_EXPIRED")
        self.assertIsNotNone(snap["last_auth_failure"])

    def test_7_refresh_account_never_raises_502(self):
        """Test 7: refresh_account loads quota from Redis, updates state, and never raises 502."""
        orch.accounts["user1"] = self.account_zero_quota
        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_quota.return_value = {
            "gpu_quota_total_seconds": 108000,
            "gpu_quota_used_seconds": 1000,
            "gpu_quota_remaining_seconds": 107000,
            "gpu_quota_refresh_time": "",
            "last_quota_update": time.time(),
        }
        orch.sessions.redis = mock_redis

        result = asyncio.run(refresh_account("user1"))
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["gpu_quota_remaining_seconds"], 107000)
        self.assertEqual(orch.accounts["user1"].gpu_quota_remaining_seconds, 107000)

    def test_8_refresh_all_accounts_succeeds_from_redis(self):
        """Test 8: refresh_all_accounts refreshes all accounts from Redis snapshots."""
        orch.accounts = {
            "user1": self.account_zero_quota,
            "user2": self.account_healthy,
        }
        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_quota.return_value = None
        orch.sessions.redis = mock_redis

        result = asyncio.run(refresh_all_accounts())
        self.assertEqual(result["status"], "completed")
        self.assertIn("user1", result["succeeded"])
        self.assertIn("user2", result["succeeded"])

    def test_9_create_deployment_succeeds_even_with_zero_quota(self):
        """Test 9: create_deployment succeeds even when account quota is 0 (quota never blocks)."""
        orch.accounts["user1"] = self.account_zero_quota
        self.account_zero_quota.gpu_quota_remaining_seconds = 0
        self.account_zero_quota.deployment = None

        mock_gen = MagicMock()
        mock_gen.generate.return_value = {"cells": [], "metadata": {}}

        with patch.object(orch, "generator", mock_gen), \
             patch.object(orch.kaggle, "upload_notebook", new_callable=AsyncMock) as mock_upload:
            mock_upload.return_value = ("test-notebook-id", "https://kaggle.com/test-nb")

            dep = asyncio.run(orch.create_deployment(
                account_id="user1",
                model_repo="test/repo",
                model_file="test.gguf",
                model_name="test-model",
                estimated_hours=3,
            ))

            self.assertIsNotNone(dep)
            self.assertEqual(dep.account_id, "user1")
            self.assertEqual(dep.quota_reserved_seconds, 3 * 3600)
            mock_upload.assert_called_once()

    def test_10_failover_candidate_accounts_not_blocked_by_quota(self):
        """Test 10: _failover_idle_deployment does not exclude candidate accounts with 0 quota."""
        old_dep = DeploymentState(
            deployment_id="dep-old",
            account_id="user_busy",
            model_name="test-model",
            model_repo="test/repo",
            model_file="test.gguf",
            notebook_id="nb-old",
            notebook_url="",
            notebook_status="idle",
            worker_id="user_busy",
            created_at=time.time() - 100,
            quota_reserved_seconds=7200,
        )

        orch.accounts = {
            "user1": self.account_zero_quota,
        }
        self.account_zero_quota.deployment = None
        self.account_zero_quota.gpu_quota_remaining_seconds = 0

        with patch.object(orch, "_reconcile_account_deployment", new_callable=AsyncMock) as mock_rec, \
             patch.object(orch, "create_deployment", new_callable=AsyncMock) as mock_create, \
             patch.object(orch, "delete_deployment", new_callable=AsyncMock):

            mock_rec.return_value = None
            mock_create.return_value = DeploymentState(
                deployment_id="dep-new",
                account_id="user1",
                model_name="test-model",
                model_repo="test/repo",
                model_file="test.gguf",
                notebook_id="nb-new",
                notebook_url="",
                notebook_status="creating",
                worker_id="user1",
                created_at=time.time(),
            )

            asyncio.run(orch._failover_idle_deployment(old_dep))
            # Even with 0 quota, user1 was considered and create_deployment called
            mock_create.assert_called_once()
            call_kwargs = mock_create.call_args.kwargs
            self.assertEqual(call_kwargs["account_id"], "user1")

    def test_11_scale_deployments_not_blocked_by_quota(self):
        """Test 11: scale_deployments includes available accounts even if remaining quota is 0."""
        orch.accounts = {
            "user1": self.account_zero_quota,
        }
        self.account_zero_quota.deployment = None
        self.account_zero_quota.gpu_quota_remaining_seconds = 0

        with patch.object(orch, "create_deployment", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = DeploymentState(
                deployment_id="dep-scale",
                account_id="user1",
                model_name="test-model",
                model_repo="test/repo",
                model_file="test.gguf",
                notebook_id="nb-scale",
                notebook_url="",
                notebook_status="creating",
                worker_id="user1",
                created_at=time.time(),
            )

            res = asyncio.run(scale_deployments(
                desired_count=1,
                model_repo="test/repo",
                model_file="test.gguf",
                model_name="test-model",
                estimated_hours=2,
            ))

            self.assertIn("dep-scale", res["created_deployments"])
            mock_create.assert_called_once()

    def test_12_accounts_seeded_monitor_triggers_session_and_quota_reload(self):
        """Test 12: _accounts_seeded_monitor_loop detects flag, reloads sessions & quotas, and resets flag."""
        orch_instance = Orchestrator()
        orch_instance.accounts = {
            "user1": self.account_zero_quota,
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


if __name__ == "__main__":
    unittest.main()
