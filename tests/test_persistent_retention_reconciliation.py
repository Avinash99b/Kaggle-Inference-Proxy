"""
tests/test_persistent_retention_reconciliation.py
================================================================================
Regression suite for three deployment-lifecycle guarantees:

1. Persistent deployments are protected from automatic cleanup (scheduled
   auto-kill, max-age cleanup, scale-down, idle failover) exactly like
   kill-locked deployments. Non-protected deployments are still cleaned up.

2. Deployment *records* are history whose lifetime is independent of the Kaggle
   notebook. A record is removed ONLY by explicit user deletion or by retention
   expiry — never because the notebook disappeared.

3. Reconciliation continuously rediscovers orchestrator notebooks across every
   configured account, reconstructing missing in-memory deployments, and is
   idempotent (no duplicates). Explicit user deletion removes the record and
   attempts the notebook delete; if the notebook survives, reconciliation
   rediscovers it.
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

os.environ.setdefault("PROXY_SHARED_SECRET", "dummy_secret")
os.environ.setdefault("ORCHESTRATOR_CONFIG", base64.b64encode(json.dumps({
    "proxy_url": "http://localhost:8000",
    "proxy_shared_secret": "dummy_secret",
    "orchestrator_port": 5000,
    "orchestrator_api_shared_secret": "test_shared_secret",
}).encode("utf-8")).decode("utf-8"))

from fastapi import HTTPException

from Orchestrator.config import (
    AccountState,
    DeploymentState,
    NOTEBOOK_SLUG_PREFIX,
    OrchestratorConfig,
    is_deployment_kill_protected,
)
from Orchestrator.state import StateManager
from Orchestrator.worker_pool import Orchestrator


IST = timezone(timedelta(hours=5, minutes=30))


class _BaseOrchTest(unittest.TestCase):
    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="sec",
            orchestrator_api_shared_secret="sec",
            inference_client_file="/tmp/dummy.py",
        )
        self.orch.runtime_settings.max_deployments_per_account = 5
        # A pinned llama-server SHA is required before any model deployment.
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.orch.config.llama_server_binary_sha256 = "a" * 64
        # Never touch the repo's real orchestrator_state.json.
        self._tmpdir = tempfile.TemporaryDirectory()
        self.orch.state = StateManager(os.path.join(self._tmpdir.name, "state.json"))
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": [], "metadata": {}}
        self.orch.kaggle.upload_notebook = AsyncMock(return_value=("slug", "https://kaggle.com/code/u/slug"))
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())
        self.orch.kaggle.stop_notebook = AsyncMock()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _account(self, username="acc-1", token="KGAT_tok"):
        acc = AccountState(username=username, kaggle_api_token=token, gpu_quota_remaining_seconds=72000)
        self.orch.accounts[username] = acc
        return acc

    def _deployment(self, dep_id, account_id="acc-1", status="running", **kwargs):
        dep = DeploymentState(
            deployment_id=dep_id,
            account_id=account_id,
            model_name="m",
            model_repo="r/r",
            model_file="m.gguf",
            notebook_id=f"{NOTEBOOK_SLUG_PREFIX}{dep_id}",
            notebook_url=f"https://kaggle.com/code/{account_id}/{NOTEBOOK_SLUG_PREFIX}{dep_id}",
            notebook_status=status,
            worker_id=account_id,
            created_at=kwargs.pop("created_at", time.time()),
            started_at=kwargs.pop("started_at", None),
            **kwargs,
        )
        self.orch.deployments[dep_id] = dep
        return dep


# --------------------------------------------------------------------------- #
# 1. Persistent deployment protection
# --------------------------------------------------------------------------- #

class TestPersistentProtection(_BaseOrchTest):
    def test_helper_treats_persistent_like_lock(self):
        normal = DeploymentState(deployment_id="n")
        locked = DeploymentState(deployment_id="l", kill_locked=True)
        persistent = DeploymentState(deployment_id="p", is_persistent=True)
        self.assertFalse(is_deployment_kill_protected(normal))
        self.assertTrue(is_deployment_kill_protected(locked))
        self.assertTrue(is_deployment_kill_protected(persistent))
        self.assertFalse(is_deployment_kill_protected(None))

    def test_scheduled_auto_kill_skips_persistent_and_locked(self):
        self._account("acc-a")
        self._account("acc-b")
        self._account("acc-c")
        self._account("acc-d")
        self._deployment("dep-normal", "acc-a", created_at=time.time() - 3600)
        self._deployment("dep-locked", "acc-b", created_at=time.time() - 3600, kill_locked=True)
        self._deployment("dep-persistent", "acc-c", created_at=time.time() - 3600, is_persistent=True)
        self._deployment("dep-terminal", "acc-d", status="stopped", created_at=time.time() - 3600)

        self.orch.scheduled_auto_kill_enabled = True
        self.orch.scheduled_auto_kill_time = datetime.now(IST).strftime("%H:%M")
        self.orch.last_scheduled_kill_date = None

        with patch.object(self.orch, "delete_deployment", new_callable=AsyncMock) as mock_del:
            asyncio.run(self.orch._check_scheduled_auto_kill())

        called = {c.args[0] for c in mock_del.call_args_list}
        self.assertEqual(called, {"dep-normal"})
        self.assertIn("dep-locked", self.orch.deployments)
        self.assertIn("dep-persistent", self.orch.deployments)

    def test_cleanup_expired_skips_persistent_and_locked(self):
        self._deployment("dep-normal", "acc-a", created_at=time.time() - 13 * 3600,
                         started_at=time.time() - 13 * 3600)
        self._deployment("dep-locked", "acc-b", created_at=time.time() - 13 * 3600,
                         started_at=time.time() - 13 * 3600, kill_locked=True)
        self._deployment("dep-persistent", "acc-c", created_at=time.time() - 13 * 3600,
                         started_at=time.time() - 13 * 3600, is_persistent=True)

        with patch.object(self.orch.kaggle, "stop_notebook", new_callable=AsyncMock) as mock_stop:
            asyncio.run(self.orch._cleanup_expired_deployments())

        self.assertEqual(self.orch.deployments["dep-normal"].notebook_status, "stopped")
        self.assertEqual(self.orch.deployments["dep-locked"].notebook_status, "running")
        self.assertEqual(self.orch.deployments["dep-persistent"].notebook_status, "running")
        # Only the unprotected deployment's notebook was stopped.
        self.assertEqual(mock_stop.await_count, 1)

    def test_scale_down_skips_persistent(self):
        from Orchestrator.server import set_orchestrator, set_workers_count
        self._account("acc-a")
        self._account("acc-b")
        self._deployment("dep-persist", "acc-a", is_persistent=True)
        self._deployment("dep-plain", "acc-b")

        set_orchestrator(self.orch)
        with patch.object(self.orch, "delete_deployment", new_callable=AsyncMock) as mock_del:
            res = asyncio.run(set_workers_count({"desired_count": 1}))

        self.assertEqual(res["stopped_deployments"], ["dep-plain"])
        mock_del.assert_awaited_once_with("dep-plain")

    def test_idle_failover_skips_persistent(self):
        dep = self._deployment("dep-persist-idle", "acc-a", status="idle", is_persistent=True)
        with patch.object(self.orch, "create_deployment", new_callable=AsyncMock) as mock_create:
            asyncio.run(self.orch._failover_idle_deployment(dep))
        mock_create.assert_not_called()


# --------------------------------------------------------------------------- #
# 2. Retention / history independence
# --------------------------------------------------------------------------- #

class TestRetentionHistory(_BaseOrchTest):
    def test_stop_then_reconcile_keeps_history_record(self):
        self._account("acc-1")
        dep = asyncio.run(self.orch.create_deployment(
            account_id="acc-1", model_repo="r/m", model_file="m.gguf", model_name="m",
        ))
        dep.notebook_status = "running"

        # User stops the deployment (deletes the Kaggle notebook).
        asyncio.run(self.orch.delete_deployment(dep.deployment_id))
        self.assertEqual(dep.notebook_status, "stopped")
        self.assertIn(dep.deployment_id, self.orch.deployments)

        # Reconciliation sees the notebook is gone — the record MUST survive.
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            asyncio.run(self.orch._reconcile_account_deployment(self.orch.accounts["acc-1"]))

        self.assertIn(dep.deployment_id, self.orch.deployments)
        self.assertIsNone(self.orch.accounts["acc-1"].deployment)

    def test_notebook_gone_marks_active_record_completed_but_retains(self):
        acc = self._account("acc-1")
        dep = self._deployment("dep-active-gone", "acc-1", status="running",
                               created_at=time.time() - 60)
        acc.deployment = dep

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            asyncio.run(self.orch._reconcile_account_deployment(acc))

        self.assertIn("dep-active-gone", self.orch.deployments)
        self.assertEqual(self.orch.deployments["dep-active-gone"].notebook_status, "completed")

    def test_completed_record_removed_only_after_retention(self):
        acc = self._account("acc-1")
        fresh = self._deployment("dep-fresh", "acc-1", status="completed", created_at=time.time() - 60)
        acc.deployment = None

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            # prune_terminal=True (periodic path) but record is within retention.
            asyncio.run(self.orch._reconcile_account_deployment(acc, prune_terminal=True))
        self.assertIn("dep-fresh", self.orch.deployments)

        # Age it past the retention window and purge.
        self.orch.runtime_settings.completed_deployment_retention_days = 10.0
        fresh.created_at = time.time() - 11 * 86400
        self.orch._purge_stale_deployment_records()
        self.assertNotIn("dep-fresh", self.orch.deployments)

    def test_reconcile_prune_terminal_removes_only_expired(self):
        acc = self._account("acc-1")
        old = self._deployment("dep-old-done", "acc-1", status="completed",
                               created_at=time.time() - 11 * 86400)
        recent = self._deployment("dep-recent-done", "acc-1", status="completed",
                                  created_at=time.time() - 3600)
        acc.deployment = None

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            asyncio.run(self.orch._reconcile_account_deployment(acc, prune_terminal=True))

        self.assertNotIn("dep-old-done", self.orch.deployments)
        self.assertIn("dep-recent-done", self.orch.deployments)

    def test_startup_discovery_never_prunes_terminal_history(self):
        """A completed record with no notebook must survive startup discovery."""
        acc = self._account("acc-1")
        old = self._deployment("dep-old-done", "acc-1", status="completed",
                               created_at=time.time() - 11 * 86400)

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            asyncio.run(self.orch.discover_existing_deployments())

        # Even beyond retention, startup discovery preserves the record; only the
        # retention purge removes it.
        self.assertIn("dep-old-done", self.orch.deployments)

    def test_state_roundtrip_preserves_records(self):
        """Application restart/reload preserves eligible deployment records."""
        acc = self._account("acc-1")
        self._deployment("dep-keep", "acc-1", status="completed")
        acc.active_deployment_ids = []
        self.orch.save_state()

        reloaded = Orchestrator()
        reloaded.state = self.orch.state
        accounts, deployments, _ = reloaded.state.load()
        self.assertIn("dep-keep", deployments)
        self.assertEqual(deployments["dep-keep"].notebook_status, "completed")


# --------------------------------------------------------------------------- #
# 3. Reconciliation discovery / idempotency
# --------------------------------------------------------------------------- #

class TestReconciliationDiscovery(_BaseOrchTest):
    def test_kaggle_notebook_discovered_and_added(self):
        acc = self._account("acc-1")
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-discovered"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time()}]
            mock_status.return_value = "running"
            asyncio.run(self.orch._reconcile_account_deployment(acc))

        self.assertIn("dep-discovered", self.orch.deployments)
        self.assertEqual(self.orch.deployments["dep-discovered"].notebook_status, "running")
        self.assertIn("dep-discovered", acc.active_deployment_ids)

    def test_missing_in_memory_deployment_reconstructed(self):
        acc = self._account("acc-1")
        # In-memory state lost entirely; notebook still on Kaggle.
        self.orch.deployments = {}
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-lost"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time()}]
            asyncio.run(self.orch.reconcile_all_accounts())
        self.assertIn("dep-lost", self.orch.deployments)

    def test_reconciliation_across_multiple_accounts(self):
        self._account("acc-1")
        self._account("acc-2")
        self.orch.deployments = {}

        async def _list(acc):
            return [{"slug": f"{NOTEBOOK_SLUG_PREFIX}dep-{acc.username}", "last_run_time": time.time()}]

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.side_effect = _list
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())

        self.assertIn("dep-acc-1", self.orch.deployments)
        self.assertIn("dep-acc-2", self.orch.deployments)

    def test_repeated_reconciliation_does_not_duplicate(self):
        acc = self._account("acc-1")
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-idem"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time()}]
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())
            first_id = self.orch.deployments["dep-idem"].deployment_id
            asyncio.run(self.orch.reconcile_all_accounts())

        self.assertEqual(len(self.orch.deployments), 1)
        self.assertEqual(self.orch.deployments["dep-idem"].deployment_id, first_id)
        self.assertEqual(acc.active_deployment_ids.count("dep-idem"), 1)

    def test_deleted_deployment_with_surviving_notebook_rediscovered(self):
        acc = self._account("acc-1")
        dep = self._deployment("dep-survivor", "acc-1", status="running")
        # Delete fails at Kaggle: record removed locally, notebook still exists.
        with patch.object(self.orch.kaggle, "stop_notebook", new_callable=AsyncMock) as mock_stop:
            mock_stop.side_effect = RuntimeError("kaggle delete failed")
            with self.assertRaises(HTTPException):
                asyncio.run(self.orch.purge_deployment("dep-survivor"))
        self.assertNotIn("dep-survivor", self.orch.deployments)

        # Reconciliation finds the surviving notebook and rebuilds the record.
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-survivor"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time()}]
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())

        self.assertIn("dep-survivor", self.orch.deployments)

    def test_deployment_whose_notebook_deleted_stays_deleted(self):
        acc = self._account("acc-1")
        self._deployment("dep-gone", "acc-1", status="running")
        asyncio.run(self.orch.purge_deployment("dep-gone"))
        self.assertNotIn("dep-gone", self.orch.deployments)

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            asyncio.run(self.orch.reconcile_all_accounts())

        self.assertNotIn("dep-gone", self.orch.deployments)

    def test_list_notebooks_api_failure_raises_not_empty(self):
        """KaggleService.list_notebooks must signal failure, not return []."""
        from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager
        service = KaggleService(session_manager=KaggleSessionManager())
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")

        ctx = MagicMock()
        ctx.__enter__.return_value.kernels_list.side_effect = RuntimeError("kaggle down")
        ctx.__exit__.return_value = None
        with patch.object(service, "_authenticated_api", return_value=ctx):
            with self.assertRaises(RuntimeError):
                asyncio.run(service.list_notebooks(acc))

    def test_reconcile_holds_state_when_listing_raises(self):
        acc = self._account("acc-1")
        live = self._deployment("dep-live-2", "acc-1", status="running")
        done = self._deployment("dep-done-2", "acc-1", status="completed",
                                created_at=time.time() - 11 * 86400)

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list:
            mock_list.side_effect = RuntimeError("kaggle down")
            asyncio.run(self.orch.reconcile_all_accounts())

        self.assertEqual(self.orch.deployments["dep-live-2"].notebook_status, "running")
        self.assertIn("dep-done-2", self.orch.deployments)

    def test_kaggle_api_failure_preserves_state(self):
        acc = self._account("acc-1")
        active = self._deployment("dep-live", "acc-1", status="running")
        done = self._deployment("dep-done", "acc-1", status="completed",
                                created_at=time.time() - 11 * 86400)

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list:
            mock_list.side_effect = RuntimeError("kaggle down")
            asyncio.run(self.orch.reconcile_all_accounts())

        self.assertIn("dep-live", self.orch.deployments)
        self.assertEqual(self.orch.deployments["dep-live"].notebook_status, "running")
        self.assertIn("dep-done", self.orch.deployments)

    def test_purge_deployment_removes_record_and_deletes_notebook(self):
        self._account("acc-1")
        self._deployment("dep-purge", "acc-1", status="running")
        with patch.object(self.orch.kaggle, "stop_notebook", new_callable=AsyncMock) as mock_stop:
            asyncio.run(self.orch.purge_deployment("dep-purge"))
        self.assertNotIn("dep-purge", self.orch.deployments)
        mock_stop.assert_awaited_once()

    def test_purge_unknown_deployment_404(self):
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.purge_deployment("nope"))
        self.assertEqual(ctx.exception.status_code, 404)

    def test_delete_deployment_endpoint_route(self):
        from fastapi.testclient import TestClient
        from Orchestrator.server import create_app, set_orchestrator
        self.orch.config.orchestrator_api_shared_secret = "secret"
        self._account("acc-1")
        self._deployment("dep-http", "acc-1", status="running")
        set_orchestrator(self.orch)
        app = create_app(self.orch)
        client = TestClient(app)
        with patch.object(self.orch.kaggle, "stop_notebook", new_callable=AsyncMock):
            res = client.delete("/api/deployments/dep-http/delete",
                                headers={"Authorization": "Bearer secret"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "deleted")


class TestCriticRegressions(_BaseOrchTest):
    """Cover the specific lifecycle bugs surfaced by the reviewer."""

    def test_reconcile_keeps_protected_deployment_past_age_limit(self):
        acc = self._account("acc-1")
        old = time.time() - 13 * 3600
        self._deployment("dep-persist-old", "acc-1", status="running",
                         created_at=old, started_at=old, is_persistent=True)
        self._deployment("dep-locked-old", "acc-1", status="running",
                         created_at=old, started_at=old, kill_locked=True)
        slug_p = f"{NOTEBOOK_SLUG_PREFIX}dep-persist-old"
        slug_l = f"{NOTEBOOK_SLUG_PREFIX}dep-locked-old"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [
                {"slug": slug_p, "last_run_time": old},
                {"slug": slug_l, "last_run_time": old},
            ]
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())

        self.assertEqual(self.orch.deployments["dep-persist-old"].notebook_status, "running")
        self.assertEqual(self.orch.deployments["dep-locked-old"].notebook_status, "running")

    def test_reconcile_marks_unprotected_deployment_completed_past_age(self):
        acc = self._account("acc-1")
        old = time.time() - 13 * 3600
        self._deployment("dep-plain-old", "acc-1", status="running",
                         created_at=old, started_at=old)
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-plain-old"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": slug, "last_run_time": old}]
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())
        self.assertEqual(self.orch.deployments["dep-plain-old"].notebook_status, "completed")

    def test_in_flight_purge_not_resurrected_by_reconcile(self):
        acc = self._account("acc-1")
        self._deployment("dep-inflight", "acc-1", status="running")
        # Simulate purge having removed the record and the Kaggle delete still
        # in flight.
        self.orch._remove_deployment_record("dep-inflight")
        self.orch._purging_deployment_ids.add("dep-inflight")
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-inflight"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time()}]
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())
        self.assertNotIn("dep-inflight", self.orch.deployments)

        # Once the delete call returns (guard cleared), a surviving notebook is
        # rediscovered.
        self.orch._purging_deployment_ids.discard("dep-inflight")
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time()}]
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())
        self.assertIn("dep-inflight", self.orch.deployments)

    def test_finished_notebook_past_retention_not_resurrected(self):
        """A truly finished notebook older than retention must not be recreated."""
        acc = self._account("acc-1")
        old = time.time() - 11 * 86400
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-ancient-finished"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": slug, "last_run_time": old}]
            mock_status.return_value = "completed"
            asyncio.run(self.orch.reconcile_all_accounts())
        self.assertNotIn("dep-ancient-finished", self.orch.deployments)

        # A still-running notebook is ALWAYS rediscovered regardless of age.
        live_slug = f"{NOTEBOOK_SLUG_PREFIX}dep-ancient-running"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{"slug": live_slug, "last_run_time": old}]
            mock_status.return_value = "running"
            asyncio.run(self.orch.reconcile_all_accounts())
        self.assertIn("dep-ancient-running", self.orch.deployments)

    def test_terminal_record_with_lingering_notebook_purged_after_retention(self):
        """A completed record whose notebook still lives on Kaggle is retained
        until the retention window, then purged (no unbounded history)."""
        acc = self._account("acc-1")
        recent = self._deployment("dep-recentlingering", "acc-1", status="completed",
                                  created_at=time.time() - 60)
        old = self._deployment("dep-oldlingering", "acc-1", status="completed",
                               created_at=time.time() - 11 * 86400)
        slug_recent = f"{NOTEBOOK_SLUG_PREFIX}dep-recentlingering"
        slug_old = f"{NOTEBOOK_SLUG_PREFIX}dep-oldlingering"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [
                {"slug": slug_recent, "last_run_time": time.time()},
                {"slug": slug_old, "last_run_time": time.time() - 11 * 86400},
            ]
            mock_status.return_value = "completed"
            asyncio.run(self.orch.reconcile_all_accounts(prune_terminal=True))

        self.assertIn("dep-recentlingering", self.orch.deployments)
        self.assertNotIn("dep-oldlingering", self.orch.deployments)

    def test_retention_purge_removes_redis_record(self):
        self._account("acc-1")
        dep = self._deployment("dep-redis", "acc-1", status="completed",
                               created_at=time.time() - 11 * 86400)
        fake_redis = MagicMock()
        fake_redis.available = True
        self.orch.sessions.redis = fake_redis
        self.orch._purge_stale_deployment_records()
        fake_redis.delete_deployment.assert_called_once_with("dep-redis")

    def test_get_notebook_status_transient_failure_preserves_status(self):
        from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager
        service = KaggleService(session_manager=KaggleSessionManager())
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
        dep = DeploymentState(deployment_id="d", account_id="acc-x",
                              notebook_id="nb", notebook_status="running")

        ctx = MagicMock()
        ctx.__enter__.return_value.kernels_status.side_effect = RuntimeError("gateway timeout")
        ctx.__exit__.return_value = None
        with patch.object(service, "_authenticated_api", return_value=ctx):
            res = asyncio.run(service.get_notebook_status(dep, acc))
        self.assertEqual(res, "running")

    def test_get_notebook_status_404_is_stopped(self):
        from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager
        service = KaggleService(session_manager=KaggleSessionManager())
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
        dep = DeploymentState(deployment_id="d", account_id="acc-x",
                              notebook_id="nb", notebook_status="running")

        err = RuntimeError("404 not found")
        err.response = MagicMock(status_code=404)
        ctx = MagicMock()
        ctx.__enter__.return_value.kernels_status.side_effect = err
        ctx.__exit__.return_value = None
        with patch.object(service, "_authenticated_api", return_value=ctx):
            res = asyncio.run(service.get_notebook_status(dep, acc))
        self.assertEqual(res, "stopped")

    def test_status_loop_polls_but_does_not_failover_protected(self):
        self._account("acc-1")
        dep = self._deployment("dep-prot-idle", "acc-1", status="idle", is_persistent=True)
        dep.idle_since = time.time() - 120  # would normally trigger failover

        with patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status, \
             patch.object(self.orch.websocket, "broadcast", new_callable=AsyncMock), \
             patch.object(self.orch, "save_state"), \
             patch.object(self.orch, "_cleanup_expired_deployments", new_callable=AsyncMock), \
             patch.object(self.orch, "_purge_stale_deployment_records"), \
             patch.object(self.orch, "_check_scheduled_auto_kill", new_callable=AsyncMock), \
             patch.object(self.orch, "_failover_idle_deployment", new_callable=AsyncMock) as mock_failover, \
             patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            mock_status.return_value = "running"
            mock_sleep.side_effect = [None, asyncio.CancelledError()]
            try:
                asyncio.run(self.orch.deployment_status_loop())
            except asyncio.CancelledError:
                pass
        mock_failover.assert_not_called()


class TestDeploymentsTabUI(unittest.TestCase):
    """Static checks that the Deployments tab exposes a delete action."""

    def _src(self):
        path = os.path.join(
            os.path.dirname(__file__), "..", "Orchestrator", "ui", "artifacts",
            "dashboard", "src", "components", "DeploymentsTab.tsx",
        )
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def test_delete_action_present(self):
        src = self._src()
        self.assertIn("useDeleteDeployment", src)
        self.assertIn("button-delete-", src)
        self.assertIn("Trash2", src)

    def test_delete_confirmation_present(self):
        src = self._src()
        # Confirmation is provided by the shared ConfirmDialog (which renders a
        # Radix AlertDialog). Accept either to keep the check behaviour-focused.
        self.assertTrue("ConfirmDialog" in src or "AlertDialog" in src)
        self.assertIn("button-confirm-delete", src)
        lowered = " ".join(src.lower().split())
        self.assertIn("reconciliation will rediscover", lowered)


if __name__ == "__main__":
    unittest.main()