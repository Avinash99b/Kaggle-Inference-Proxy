"""
tests/test_quota_and_deployment.py
================================================================================
Regression tests for Redis quota handling and non-blocking deployment behavior:
1. Quota is read from a Redis snapshot (purely informational).
2. Quota falls back to account values without network errors when Redis is absent.
3. refresh_account loads from Redis and never raises 502.
4. refresh_all_accounts updates accounts and broadcasts.
5. create_deployment succeeds even with zero or insufficient quota.
6. _failover_idle_deployment does not exclude accounts with 0 quota.
7. scale_deployments does not filter out accounts with 0 quota.
8. The Redis accounts_seeded monitor was removed with the deleted seeders.
"""

import asyncio
import base64
import json
import os
import sys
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

from Orchestrator.orchestrator import (
    AccountState,
    DeploymentState,
    KaggleService,
    Orchestrator,
    refresh_account,
    refresh_all_accounts,
    scale_deployments,
    set_orchestrator,
    orch,
)


class TestQuotaAndDeployment(unittest.TestCase):
    """Quota snapshots are informational and never gate deployment."""

    def setUp(self):
        set_orchestrator(orch)
        # Model deployments require a pinned llama-server SHA256.
        orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        if orch.config is not None:
            orch.config.llama_server_binary_sha256 = "a" * 64
        # Isolate from registry/quota state left behind by other tests in this
        # process: the account capacity check reads orch.deployments, so a
        # deployment created by an earlier test would otherwise make an account
        # look full and silently skip scaling/failover.
        orch.accounts = {}
        orch.deployments = {}
        orch._account_deployments = {}
        orch._pending_reservations = {}
        orch.redis = None
        self.account_healthy = AccountState(
            username="user2",
            kaggle_api_token="KGAT_test3",
            gpu_quota_total_seconds=108000,
            gpu_quota_used_seconds=0,
            gpu_quota_remaining_seconds=108000,
            gpu_quota_refresh_time="",
            last_quota_update=0,
        )
        self.account_zero_quota = AccountState(
            username="user1",
            kaggle_api_token="KGAT_test1",
            gpu_quota_total_seconds=0,
            gpu_quota_used_seconds=0,
            gpu_quota_remaining_seconds=0,
            gpu_quota_refresh_time="",
            last_quota_update=0,
        )

    def test_quota_read_from_redis_snapshot(self):
        """KaggleService.refresh_quota reads quota directly from a Redis snapshot."""
        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_quota.return_value = {
            "gpu_quota_total_seconds": 108000,
            "gpu_quota_used_seconds": 7200,
            "gpu_quota_remaining_seconds": 100800,
            "gpu_quota_refresh_time": "2026-09-30T00:00:00Z",
            "last_quota_update": time.time(),
        }
        service = KaggleService(redis_store=mock_redis)

        total, used, remaining, refresh_time = asyncio.run(service.refresh_quota(self.account_healthy))
        self.assertEqual(total, 108000)
        self.assertEqual(used, 7200)
        self.assertEqual(remaining, 100800)
        self.assertEqual(refresh_time, "2026-09-30T00:00:00Z")
        mock_redis.load_quota.assert_called_once_with("user2")

    def test_quota_falls_back_without_error_when_redis_unavailable(self):
        """KaggleService.refresh_quota returns account values when Redis has no snapshot."""
        service = KaggleService()

        total, used, remaining, refresh_time = asyncio.run(service.refresh_quota(self.account_healthy))
        self.assertEqual(total, 108000)
        self.assertEqual(used, 0)
        self.assertEqual(remaining, 108000)
        self.assertEqual(refresh_time, "")

    def test_refresh_account_never_raises_502(self):
        """refresh_account loads quota from Redis, updates state, and never raises 502."""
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
        orch.redis = mock_redis

        result = asyncio.run(refresh_account("user1"))
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["gpu_quota_remaining_seconds"], 107000)
        self.assertEqual(orch.accounts["user1"].gpu_quota_remaining_seconds, 107000)

    def test_refresh_all_accounts_succeeds_from_redis(self):
        """refresh_all_accounts refreshes all accounts from Redis snapshots."""
        orch.accounts = {
            "user1": self.account_zero_quota,
            "user2": self.account_healthy,
        }
        mock_redis = MagicMock()
        mock_redis.available = True
        mock_redis.load_quota.return_value = None
        orch.redis = mock_redis

        result = asyncio.run(refresh_all_accounts())
        self.assertEqual(result["status"], "completed")
        self.assertIn("user1", result["succeeded"])
        self.assertIn("user2", result["succeeded"])

    def test_create_deployment_succeeds_even_with_zero_quota(self):
        """create_deployment succeeds even when account quota is 0.

        Quota is never reserved or used as a gate: new records always carry
        quota_reserved_seconds == 0, and a zero-quota account is NOT blocked.
        """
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
            # Estimated usage was removed: no quota is reserved, ever.
            self.assertEqual(dep.quota_reserved_seconds, 0)
            # Low/zero remaining quota must never block a deployment.
            self.assertEqual(self.account_zero_quota.gpu_quota_remaining_seconds, 0)
            mock_upload.assert_called_once()

    def test_failover_candidate_accounts_not_blocked_by_quota(self):
        """_failover_idle_deployment does not exclude candidate accounts with 0 quota."""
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

    def test_scale_deployments_not_blocked_by_quota(self):
        """scale_deployments includes available accounts even if remaining quota is 0."""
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

    def test_accounts_seeded_monitor_removed(self):
        """The Redis accounts_seeded monitor is gone (seeder deleted).

        Background tasks must no longer include the accounts_seeded monitor,
        and the method must not exist on the Orchestrator.
        """
        self.assertFalse(hasattr(Orchestrator, "_accounts_seeded_monitor_loop"))

        orch_instance = Orchestrator()
        created = []

        def _fake_task(coro):
            created.append(coro)
            coro.close()
            return MagicMock()

        with patch("asyncio.create_task", side_effect=_fake_task):
            orch_instance.start_background_tasks()

        # quota refresh + status check + reconcile (+ detached lazy refresh)
        self.assertEqual(len(orch_instance.background_tasks), 3)
        self.assertEqual(len(created), 4)


if __name__ == "__main__":
    unittest.main()