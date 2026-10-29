"""
tests/test_max_deployments_per_account.py
================================================================================
Comprehensive test suite for max_deployments_per_account end-to-end:
1. Setting defaults and coercion (minimum 1, safe fallbacks on malformed values).
2. Persistence, GET/PUT validation, 400 on malformed values, safe legacy load.
3. N allowed and N+1 rejected under configured capacity.
4. Terminal slot release (stopping/completing frees capacity).
5. Stopping one deployment preserves remaining deployment associations on the account.
6. Concurrent create race prevention (reservations prevent exceeding capacity).
7. Scale-up capacity allocation across multi-deployment accounts.
8. Idle failover candidate selection respecting capacity limits.
9. Rotation candidate selection: same-account overlap permitted only when capacity permits.
10. Account API exposure: active_deployment_count, max_deployments, at_capacity, active_deployment_ids.
11. Legacy single-pointer state migration.
12. Account deletion prevention when any deployment on the account is active.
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

from fastapi import HTTPException
from fastapi.testclient import TestClient

from Orchestrator.config import (
    DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT,
    AccountState,
    DeploymentState,
    OrchestratorConfig,
    OrchestratorRuntimeSettings,
    canonical_notebook_status,
    coerce_max_deployments_per_account,
    is_active_deployment_status,
    is_terminal_deployment_status,
    load_orchestrator_config,
)
from Orchestrator.accounts import account_to_safe_dict, AccountRepository
from Orchestrator.worker_pool import Orchestrator
from Orchestrator.server import create_app, set_workers_count
from Orchestrator.rotation import SessionRotationCoordinator, ROTATION_STRATEGY_DRAIN, ROTATION_STRATEGY_STOP_THEN_START


class TestMaxDeploymentsDefaultsAndCoercion(unittest.TestCase):
    def test_default_constants(self):
        self.assertEqual(DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT, 1)
        settings = OrchestratorRuntimeSettings()
        self.assertEqual(settings.max_deployments_per_account, 1)
        cfg = OrchestratorConfig(inference_client_file="/tmp/dummy")
        self.assertEqual(cfg.max_deployments_per_account, 1)

    def test_coercion_rules(self):
        self.assertEqual(coerce_max_deployments_per_account(1), 1)
        self.assertEqual(coerce_max_deployments_per_account(3), 3)
        self.assertEqual(coerce_max_deployments_per_account("4"), 4)
        self.assertEqual(coerce_max_deployments_per_account(2.0), 2)
        # Invalid / non-positive values fall back to default
        self.assertEqual(coerce_max_deployments_per_account(0), 1)
        self.assertEqual(coerce_max_deployments_per_account(-1), 1)
        self.assertEqual(coerce_max_deployments_per_account("bad"), 1)
        self.assertEqual(coerce_max_deployments_per_account(True), 1)
        self.assertEqual(coerce_max_deployments_per_account(None), 1)
        self.assertEqual(coerce_max_deployments_per_account("", default=2), 2)

    def test_status_classifiers(self):
        for terminal in ("stopped", "completed", "complete", "error"):
            self.assertTrue(is_terminal_deployment_status(terminal))
            self.assertFalse(is_active_deployment_status(terminal))
        for active in ("running", "creating", "created", "idle", "unknown", "validating"):
            self.assertTrue(is_active_deployment_status(active))
            self.assertFalse(is_terminal_deployment_status(active))

    def test_cancel_family_statuses_never_occupy_a_slot(self):
        """A cancelled kernel must free the account's deployment slot.

        Kaggle reports these as KernelWorkerStatus enum names
        ("CANCEL_ACKNOWLEDGED"), which are NOT in the canonical status set; an
        unmapped spelling used to look like an active deployment and pinned the
        slot forever.
        """
        for status in ("CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED", "cancelPending",
                       "cancel_acknowledged", "cancel-requested", "Cancelled",
                       "canceled"):
            self.assertFalse(is_active_deployment_status(status), status)
            self.assertTrue(is_terminal_deployment_status(status), status)


class TestNotebookStatusCanonicalisation(unittest.TestCase):
    """Raw Kaggle statuses fold to one canonical vocabulary regardless of the
    spelling the SDK/API version hands back."""

    def test_maps_every_spelling_of_the_same_state(self):
        equivalents = [
            ("CANCEL_ACKNOWLEDGED", "cancelacknowledged", "cancelAcknowledged",
             "cancel acknowledged", "cancel-acknowledged"),
        ]
        for group in equivalents:
            for spelling in group:
                self.assertEqual(canonical_notebook_status(spelling), "stopped",
                                 spelling)

    def test_maps_the_int_enum_by_name(self):
        import enum

        class KernelWorkerStatus(enum.Enum):
            QUEUED = 0
            RUNNING = 1
            COMPLETE = 2
            ERROR = 3
            CANCEL_REQUESTED = 4
            CANCEL_ACKNOWLEDGED = 5
            NEW_SCRIPT = 6

        self.assertEqual(canonical_notebook_status(KernelWorkerStatus.QUEUED), "idle")
        self.assertEqual(canonical_notebook_status(KernelWorkerStatus.RUNNING), "running")
        self.assertEqual(canonical_notebook_status(KernelWorkerStatus.COMPLETE), "completed")
        self.assertEqual(canonical_notebook_status(KernelWorkerStatus.ERROR), "error")
        self.assertEqual(canonical_notebook_status(KernelWorkerStatus.CANCEL_REQUESTED),
                         "stopped")
        self.assertEqual(
            canonical_notebook_status(KernelWorkerStatus.CANCEL_ACKNOWLEDGED), "stopped")
        # An unknown/new state stays visible instead of being silently coerced.
        self.assertEqual(canonical_notebook_status(KernelWorkerStatus.NEW_SCRIPT),
                         "NEW_SCRIPT")
        # ...and intentionally still occupies the account's slot: the kernel is
        # provisioning a new script version, so releasing the slot here would let
        # a second deployment land on the same account mid-provision.
        self.assertTrue(is_active_deployment_status(KernelWorkerStatus.NEW_SCRIPT))

    def test_unknown_and_empty_statuses_are_surfaced(self):
        self.assertEqual(canonical_notebook_status("totally-new-state"),
                         "totally-new-state")
        self.assertEqual(canonical_notebook_status(None), "error")
        self.assertEqual(canonical_notebook_status("  RUNNING  "), "running")

    def test_cancelled_slot_is_released_for_capacity(self):
        """End-to-end: a cancel-acknowledged notebook must not block a deploy."""
        cfg = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="s",
            orchestrator_api_shared_secret="s",
            inference_client_file="/tmp/dummy",
        )
        orch = Orchestrator()
        orch.config = cfg
        orch.runtime_settings.max_deployments_per_account = 1
        for raw_status in ("running", "CANCEL_ACKNOWLEDGED"):
            orch.deployments["dep-1"] = DeploymentState(
                deployment_id="dep-1", account_id="acct", model_name="m",
                model_repo="r", model_file="f", notebook_id="nb",
                notebook_url="", notebook_status=raw_status,
                created_at=time.time(),
            )
            expected_free = raw_status != "running"
            self.assertEqual(orch.account_has_capacity("acct"), expected_free,
                             f"capacity with status {raw_status!r}")
            self.assertEqual(
                len(orch.active_deployments_for_account("acct")),
                0 if raw_status != "running" else 1)


class TestMaxDeploymentsSettingsApiAndPersistence(unittest.TestCase):
    def setUp(self):
        self.secret = "test-secret"
        self.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret=self.secret,
            orchestrator_api_shared_secret=self.secret,
            inference_client_file="/tmp/dummy",
        )
        self.orch = Orchestrator()
        self.orch.config = self.config
        self.orch.runtime_settings.max_deployments_per_account = 1
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.auth_headers = {"Authorization": f"Bearer {self.secret}"}

    def test_get_settings_exposes_max_deployments(self):
        res = self.client.get("/api/settings/orchestrator", headers=self.auth_headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("deployment", data)
        self.assertEqual(data["deployment"]["max_deployments_per_account"], 1)

    def test_put_settings_valid_update(self):
        res = self.client.put(
            "/api/settings/orchestrator",
            headers=self.auth_headers,
            json={"max_deployments_per_account": 3},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.orch.runtime_settings.max_deployments_per_account, 3)

        # GET confirms persistence
        get_res = self.client.get("/api/settings/orchestrator", headers=self.auth_headers)
        self.assertEqual(get_res.json()["deployment"]["max_deployments_per_account"], 3)

    def test_put_settings_rejects_malformed_values(self):
        for bad_val in (0, -1, -99, "invalid", True, False):
            res = self.client.put(
                "/api/settings/orchestrator",
                headers=self.auth_headers,
                json={"max_deployments_per_account": bad_val},
            )
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad_val}")
            self.assertIn("max_deployments_per_account must be an integer >= 1", res.json()["detail"])

    def test_malformed_persisted_state_loads_safe_default(self):
        persisted = {"max_deployments_per_account": "corrupted"}
        # Overlay logic in worker_pool safely falls back to default
        self.orch.runtime_settings.max_deployments_per_account = (
            coerce_max_deployments_per_account(persisted.get("max_deployments_per_account"))
        )
        self.assertEqual(self.orch.runtime_settings.max_deployments_per_account, 1)


class TestMaxDeploymentsCapacityLifecycle(unittest.TestCase):
    def setUp(self):
        self.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="sec",
            orchestrator_api_shared_secret="sec",
            inference_client_file="/tmp/dummy",
        )
        self.orch = Orchestrator()
        self.orch.config = self.config
        self.orch.runtime_settings.max_deployments_per_account = 2
        # A pinned llama-server SHA is required before any model deployment.
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.config.llama_server_binary_sha256 = "a" * 64

        self.account = AccountState(
            username="acc-multi",
            kaggle_api_token="KGAT_token123",
            gpu_quota_remaining_seconds=72000,
            gpu_quota_total_seconds=108000,
        )
        self.orch.accounts["acc-multi"] = self.account

        # Mock generator and kaggle service
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()
        self.orch.kaggle.upload_notebook = AsyncMock(return_value=("slug-1", "https://kaggle.com/code/user/slug-1"))
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())
        self.orch.kaggle.stop_notebook = AsyncMock()

    def test_n_allowed_n_plus_one_rejected(self):
        async def _run():
            # 1st creation succeeds
            dep1 = await self.orch.create_deployment(
                account_id="acc-multi", model_repo="r1/m1", model_file="m1.gguf"
            )
            self.assertIsNotNone(dep1)
            snap = self.orch.account_capacity_snapshot("acc-multi")
            self.assertEqual(snap["active_deployment_count"], 1)
            self.assertEqual(snap["max_deployments"], 2)
            self.assertFalse(snap["at_capacity"])

            # 2nd creation succeeds
            dep2 = await self.orch.create_deployment(
                account_id="acc-multi", model_repo="r2/m2", model_file="m2.gguf"
            )
            self.assertIsNotNone(dep2)
            snap2 = self.orch.account_capacity_snapshot("acc-multi")
            self.assertEqual(snap2["active_deployment_count"], 2)
            self.assertEqual(snap2["max_deployments"], 2)
            self.assertTrue(snap2["at_capacity"])
            self.assertFalse(self.orch.account_has_capacity("acc-multi"))

            # 3rd creation rejected with 400
            with self.assertRaises(HTTPException) as ctx:
                await self.orch.create_deployment(
                    account_id="acc-multi", model_repo="r3/m3", model_file="m3.gguf"
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("reached maximum deployment capacity", ctx.exception.detail)

        asyncio.run(_run())

    def test_stopping_one_preserves_remaining_associations(self):
        async def _run():
            dep1 = await self.orch.create_deployment(
                account_id="acc-multi", model_repo="r1/m1", model_file="m1.gguf"
            )
            dep2 = await self.orch.create_deployment(
                account_id="acc-multi", model_repo="r2/m2", model_file="m2.gguf"
            )

            self.assertEqual(len(self.account.active_deployment_ids), 2)
            self.assertIn(dep1.deployment_id, self.account.active_deployment_ids)
            self.assertIn(dep2.deployment_id, self.account.active_deployment_ids)

            # Stop deployment 1
            await self.orch.delete_deployment(dep1.deployment_id)

            # Account still has deployment 2 active!
            self.assertEqual(len(self.account.active_deployment_ids), 1)
            self.assertEqual(self.account.active_deployment_ids, [dep2.deployment_id])
            self.assertIsNotNone(self.account.deployment)
            self.assertEqual(self.account.deployment.deployment_id, dep2.deployment_id)
            self.assertEqual(self.account.active_deployment_id, dep2.deployment_id)

            # Slot was freed: capacity is available again
            self.assertTrue(self.orch.account_has_capacity("acc-multi"))
            snap = self.orch.account_capacity_snapshot("acc-multi")
            self.assertEqual(snap["active_deployment_count"], 1)
            self.assertFalse(snap["at_capacity"])

            # Stop deployment 2
            await self.orch.delete_deployment(dep2.deployment_id)
            self.assertEqual(len(self.account.active_deployment_ids), 0)
            self.assertIsNone(self.account.deployment)
            self.assertIsNone(self.account.active_deployment_id)
            self.assertFalse(self.account.has_active_deployment())

        asyncio.run(_run())

    def test_terminal_slot_release_on_error_or_completion(self):
        async def _run():
            self.orch.runtime_settings.max_deployments_per_account = 1
            dep = await self.orch.create_deployment(
                account_id="acc-multi", model_repo="r/m", model_file="m.gguf"
            )
            self.assertFalse(self.orch.account_has_capacity("acc-multi"))

            # Simulate deployment transitioning to error/completed
            dep.notebook_status = "error"
            self.orch._refresh_all_account_deployment_ids()

            # Capacity slot is released
            self.assertTrue(self.orch.account_has_capacity("acc-multi"))
            # Can deploy again
            dep2 = await self.orch.create_deployment(
                account_id="acc-multi", model_repo="r2/m2", model_file="m2.gguf"
            )
            self.assertIsNotNone(dep2)

        asyncio.run(_run())

    def test_concurrent_create_race_prevention(self):
        async def _run():
            self.orch.runtime_settings.max_deployments_per_account = 1

            # Simulate upload delay
            async def _slow_upload(*args, **kwargs):
                await asyncio.sleep(0.05)
                return ("slug-race", "https://kaggle.com/race")

            self.orch.kaggle.upload_notebook = _slow_upload

            results = []
            errors = []

            async def _attempt_create():
                try:
                    dep = await self.orch.create_deployment(
                        account_id="acc-multi", model_repo="r/m", model_file="m.gguf"
                    )
                    results.append(dep)
                except HTTPException as e:
                    errors.append(e)

            # Launch two creations concurrently
            await asyncio.gather(_attempt_create(), _attempt_create())

            self.assertEqual(len(results), 1, "Exactly one creation should succeed")
            self.assertEqual(len(errors), 1, "Exactly one creation should be rejected")
            self.assertEqual(errors[0].status_code, 400)
            self.assertEqual(len(self.orch.active_deployments_for_account("acc-multi")), 1)

        asyncio.run(_run())


class TestMaxDeploymentsScalingAndRotation(unittest.TestCase):
    def setUp(self):
        self.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="sec",
            orchestrator_api_shared_secret="sec",
            inference_client_file="/tmp/dummy",
        )
        self.orch = Orchestrator()
        self.orch.config = self.config
        self.orch.runtime_settings.max_deployments_per_account = 2
        # A pinned llama-server SHA is required before any model deployment.
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.config.llama_server_binary_sha256 = "a" * 64

        self.account_a = AccountState(
            username="acc-a",
            kaggle_api_token="token-a",
            gpu_quota_remaining_seconds=80000,
        )
        self.account_b = AccountState(
            username="acc-b",
            kaggle_api_token="token-b",
            gpu_quota_remaining_seconds=50000,
        )
        self.orch.accounts["acc-a"] = self.account_a
        self.orch.accounts["acc-b"] = self.account_b

        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()
        self.orch.kaggle.upload_notebook = AsyncMock(return_value=("slug", "https://kaggle.com/slug"))
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())

    def test_scale_up_allocates_multiple_slots_per_account(self):
        async def _run():
            from Orchestrator.server import set_orchestrator
            set_orchestrator(self.orch)

            # Scale up to 3 workers across 2 accounts (each can hold 2)
            res = await set_workers_count({
                "desired_count": 3,
                "model_repo": "r/m",
                "model_file": "m.gguf",
            })
            self.assertEqual(len(res["created_deployments"]), 3)
            # acc-a (higher quota) should take 2 slots, acc-b should take 1 slot
            self.assertEqual(len(self.orch.active_deployments_for_account("acc-a")), 2)
            self.assertEqual(len(self.orch.active_deployments_for_account("acc-b")), 1)

        asyncio.run(_run())

    def test_rotation_same_account_overlap_only_when_capacity_permits(self):
        coordinator = SessionRotationCoordinator()

        # When max_deployments = 1 and strategy is DRAIN, acc-a cannot overlap replacement
        self.orch.runtime_settings.max_deployments_per_account = 1
        dep_a = DeploymentState(
            deployment_id="dep-a1",
            account_id="acc-a",
            notebook_status="running",
            rotation_strategy=ROTATION_STRATEGY_DRAIN,
        )
        self.orch.deployments["dep-a1"] = dep_a
        self.orch._refresh_all_account_deployment_ids()

        cand = coordinator.select_candidate_account(
            orchestrator=self.orch,
            current_account_id="acc-a",
            excluded_account_ids=set(),
            enable_gpu=True,
            exclude_deployment_ids=None,
        )
        # acc-a is at capacity (1/1), so acc-b must be chosen
        self.assertIsNotNone(cand)
        self.assertEqual(cand.username, "acc-b")

        # When max_deployments = 2, acc-a HAS capacity (1/2), so acc-a can be chosen for overlap
        self.orch.runtime_settings.max_deployments_per_account = 2
        cand_multi = coordinator.select_candidate_account(
            orchestrator=self.orch,
            current_account_id="acc-a",
            excluded_account_ids=set(),  # not excluding current
            enable_gpu=True,
            exclude_deployment_ids=None,
        )
        # acc-a has higher quota and free slot -> acc-a is chosen
        self.assertEqual(cand_multi.username, "acc-a")

        # When strategy is STOP_THEN_START with max=1, old deployment is excluded from capacity
        self.orch.runtime_settings.max_deployments_per_account = 1
        cand_stop_start = coordinator.select_candidate_account(
            orchestrator=self.orch,
            current_account_id="acc-a",
            excluded_account_ids=set(),
            enable_gpu=True,
            exclude_deployment_ids={"dep-a1"},
        )
        self.assertEqual(cand_stop_start.username, "acc-a")


class TestMaxDeploymentsAccountApiFields(unittest.TestCase):
    def test_account_to_safe_dict_exposes_capacity_and_counts(self):
        orch = Orchestrator()
        orch.runtime_settings.max_deployments_per_account = 3
        account = AccountState(
            username="acc-api",
            kaggle_api_token="token-123",
            gpu_quota_remaining_seconds=36000,
            gpu_quota_total_seconds=72000,
        )
        orch.accounts["acc-api"] = account

        dep1 = DeploymentState(deployment_id="d1", account_id="acc-api", notebook_status="running", created_at=100)
        dep2 = DeploymentState(deployment_id="d2", account_id="acc-api", notebook_status="idle", created_at=200)
        orch.deployments["d1"] = dep1
        orch.deployments["d2"] = dep2
        orch._refresh_all_account_deployment_ids()

        d = account_to_safe_dict(account, orchestrator=orch)
        self.assertEqual(d["username"], "acc-api")
        self.assertEqual(d["active_deployment_count"], 2)
        self.assertEqual(d["max_deployments"], 3)
        self.assertFalse(d["at_capacity"])
        self.assertTrue(d["has_deployment"])
        self.assertEqual(d["active_deployment_id"], "d2")
        self.assertEqual(d["deployment_id"], "d2")
        self.assertEqual(d["active_deployment_ids"], ["d2", "d1"])

    def test_account_delete_prevented_while_any_deployment_active(self):
        orch = Orchestrator()
        repo = AccountRepository()
        acc = AccountState(username="acc-del", kaggle_api_token="tok")
        orch.accounts["acc-del"] = acc
        orch.deployments["dep-stopped"] = DeploymentState(deployment_id="dep-stopped", account_id="acc-del", notebook_status="stopped")
        orch.deployments["dep-live"] = DeploymentState(deployment_id="dep-live", account_id="acc-del", notebook_status="running")

        # Cannot delete while dep-live is running
        with self.assertRaises(HTTPException) as ctx:
            repo.delete_account("acc-del", orch.accounts, orch.deployments)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("while deployment 'dep-live' is active", ctx.exception.detail)

        # Once dep-live stops, deletion succeeds
        orch.deployments["dep-live"].notebook_status = "stopped"
        deleted = repo.delete_account("acc-del", orch.accounts, orch.deployments)
        self.assertTrue(deleted)
        self.assertNotIn("acc-del", orch.accounts)


class TestMaxDeploymentsAdversarialRegressions(unittest.TestCase):
    def test_two_active_deployments_during_startup_reconciliation(self):
        """1. Startup reconciliation must discover and retain ALL active deployments on an account, without purging valid ones."""
        orch = Orchestrator()
        orch.config = OrchestratorConfig(inference_client_file="/tmp/dummy")
        orch.runtime_settings.max_deployments_per_account = 2

        acc = AccountState(username="acc-dual", kaggle_api_token="KGAT_dual")
        orch.accounts["acc-dual"] = acc

        dep1_id = "dep-20261001-100000-aaaaaa"
        dep2_id = "dep-20261001-100001-bbbbbb"
        slug1 = f"orchestrated-inference-{dep1_id}"
        slug2 = f"orchestrated-inference-{dep2_id}"

        # Pre-populate local state with both deployments
        d1 = DeploymentState(
            deployment_id=dep1_id,
            account_id="acc-dual",
            notebook_id=slug1,
            notebook_status="running",
            created_at=time.time() - 1000,
        )
        d2 = DeploymentState(
            deployment_id=dep2_id,
            account_id="acc-dual",
            notebook_id=slug2,
            notebook_status="running",
            created_at=time.time() - 500,
        )
        orch.deployments[dep1_id] = d1
        orch.deployments[dep2_id] = d2

        # Mock Kaggle API listing both kernels as live
        now = time.time()
        mock_notebooks = [
            {"slug": slug1, "last_run_time": now - 1000},
            {"slug": slug2, "last_run_time": now - 500},
        ]
        orch.kaggle = MagicMock()
        orch.kaggle.list_notebooks = AsyncMock(return_value=mock_notebooks)
        orch.kaggle.get_notebook_status = AsyncMock(return_value="running")

        # Run startup reconciliation
        asyncio.run(orch.discover_existing_deployments())

        # BOTH deployments must be preserved and confirmed active
        self.assertIn(dep1_id, orch.deployments)
        self.assertIn(dep2_id, orch.deployments)
        self.assertEqual(orch.deployments[dep1_id].notebook_status, "running")
        self.assertEqual(orch.deployments[dep2_id].notebook_status, "running")

        self.assertEqual(len(acc.active_deployment_ids), 2)
        self.assertIn(dep1_id, acc.active_deployment_ids)
        self.assertIn(dep2_id, acc.active_deployment_ids)
        # Primary pointer is the newest
        self.assertEqual(acc.deployment.deployment_id, dep2_id)
        self.assertEqual(acc.active_deployment_id, dep2_id)

    def test_one_terminal_leaves_another_active(self):
        """2. When one deployment transitions to terminal status, remaining active deployments on that account stay active and linked."""
        orch = Orchestrator()
        acc = AccountState(username="acc-term", kaggle_api_token="KGAT_tok")
        orch.accounts["acc-term"] = acc

        d1 = DeploymentState(deployment_id="d1", account_id="acc-term", notebook_status="running", created_at=100)
        d2 = DeploymentState(deployment_id="d2", account_id="acc-term", notebook_status="running", created_at=200)
        orch.deployments["d1"] = d1
        orch.deployments["d2"] = d2
        orch._refresh_all_account_deployment_ids()

        self.assertEqual(sorted(acc.active_deployment_ids), ["d1", "d2"])
        self.assertEqual(acc.deployment.deployment_id, "d2")

        # d2 transitions to completed
        d2.notebook_status = "completed"
        orch._refresh_account_deployment_ids(acc)

        self.assertEqual(acc.active_deployment_ids, ["d1"])
        self.assertIsNotNone(acc.deployment)
        self.assertEqual(acc.deployment.deployment_id, "d1")
        self.assertEqual(acc.active_deployment_id, "d1")

    def test_no_state_mutation_on_rejected_create(self):
        """3. When create_deployment is rejected at capacity, existing active deployments are NOT mutated and no reservations leak."""
        orch = Orchestrator()
        orch.config = OrchestratorConfig(inference_client_file="/tmp/dummy")
        orch.runtime_settings.max_deployments_per_account = 1
        # Pin the binary so the rejection under test is the capacity one.
        orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        orch.config.llama_server_binary_sha256 = "a" * 64

        acc = AccountState(username="acc-nomut", kaggle_api_token="KGAT_tok")
        orch.accounts["acc-nomut"] = acc

        active_dep = DeploymentState(
            deployment_id="dep-original-running",
            account_id="acc-nomut",
            notebook_status="running",
            created_at=time.time(),
        )
        orch.deployments["dep-original-running"] = active_dep
        orch._refresh_all_account_deployment_ids()

        # Reconcile mock confirms kernel is still running
        orch._reconcile_account_deployment = AsyncMock(return_value=["dep-original-running"])

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(orch.create_deployment(
                account_id="acc-nomut", model_repo="r/m", model_file="m.gguf"
            ))

        self.assertEqual(ctx.exception.status_code, 400)
        # CRUCIAL: original running deployment must still be 'running' (not mutated to 'stopped')
        self.assertEqual(active_dep.notebook_status, "running")
        self.assertEqual(orch.deployments["dep-original-running"].notebook_status, "running")
        self.assertEqual(acc.active_deployment_ids, ["dep-original-running"])
        # No reservation leaked
        self.assertEqual(len(orch._pending_reservations.get("acc-nomut", set())), 0)

    def test_reservation_dedup_during_broadcast_window(self):
        """4. Snapshot and capacity checks must deduplicate pending reservations already committed to the registry."""
        orch = Orchestrator()
        orch.runtime_settings.max_deployments_per_account = 2
        acc = AccountState(username="acc-race", kaggle_api_token="KGAT_tok")
        orch.accounts["acc-race"] = acc

        # Simulate the exact broadcast window: deployment committed to registry, but reservation not yet discarded
        dep_id = "dep-broadcast-window"
        dep = DeploymentState(deployment_id=dep_id, account_id="acc-race", notebook_status="created")
        orch.deployments[dep_id] = dep
        orch._pending_reservations.setdefault("acc-race", set()).add(dep_id)

        # Capacity snapshot must count dep_id EXACTLY ONCE, not twice!
        snap = orch.account_capacity_snapshot("acc-race")
        self.assertEqual(snap["active_deployment_count"], 1, "Must not double count active + pending reservation")
        self.assertFalse(snap["at_capacity"])
        self.assertTrue(orch.account_has_capacity("acc-race"))

    def test_restore_accounts_preserves_active_deployment_ids(self):
        """5. AccountRepository.restore_and_sync preserves active_deployment_ids from existing local state."""
        repo = AccountRepository()
        existing_acc = AccountState(
            username="acc-sync",
            kaggle_api_token="token-xyz",
            active_deployment_ids=["dep-1", "dep-2"],
        )
        existing_dep = DeploymentState(deployment_id="dep-2", account_id="acc-sync", notebook_status="running")
        existing_acc.deployment = existing_dep

        fallback = {"acc-sync": existing_acc}
        # Simulate restore without Redis
        restored = repo.restore_and_sync(fallback_accounts=fallback, legacy_accounts_config=None)

        self.assertIn("acc-sync", restored)
        acc = restored["acc-sync"]
        self.assertIn("dep-1", acc.active_deployment_ids)
        self.assertIn("dep-2", acc.active_deployment_ids)
        self.assertEqual(acc.active_deployment_id, "dep-2")

    def test_dashboard_json_capacity_fields(self):
        """6. /dashboard endpoint exposes active_deployment_count, max_deployments, and at_capacity."""
        secret = "dashboard-secret"
        config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret=secret,
            orchestrator_api_shared_secret=secret,
            inference_client_file="/tmp/dummy",
        )
        orch = Orchestrator()
        orch.config = config
        orch.runtime_settings.max_deployments_per_account = 4

        acc = AccountState(username="acc-dash", kaggle_api_token="tok")
        orch.accounts["acc-dash"] = acc
        dep = DeploymentState(deployment_id="d-dash", account_id="acc-dash", notebook_status="running")
        orch.deployments["d-dash"] = dep
        orch._refresh_all_account_deployment_ids()

        app = create_app(orch)
        client = TestClient(app)

        res = client.get("/dashboard", headers={"Authorization": f"Bearer {secret}"})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("accounts", body)
        dash_acc = next(a for a in body["accounts"] if a["username"] == "acc-dash")
        self.assertEqual(dash_acc["active_deployment_count"], 1)
        self.assertEqual(dash_acc["max_deployments"], 4)
        self.assertFalse(dash_acc["at_capacity"])
        self.assertEqual(dash_acc["active_deployment_id"], "d-dash")
        self.assertEqual(dash_acc["active_deployment_ids"], ["d-dash"])

    def test_create_deployment_is_public_toggle_and_settings(self):
        """7. Verify is_public toggle on creation and fallback to default_deployment_is_public setting."""
        orch = Orchestrator()
        orch.runtime_settings.max_deployments_per_account = 10
        # A pinned llama-server SHA is required before any model deployment.
        orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        orch.generator = MagicMock()
        orch.generator.generate.return_value = {"cells": []}
        orch.kaggle = MagicMock()
        orch.kaggle.upload_notebook = AsyncMock(return_value=("slug-1", "https://kaggle.com/code/user/slug-1"))
        orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=123.4)

        acc = AccountState(username="acc-pub", kaggle_api_token="tok")
        orch.accounts["acc-pub"] = acc

        # 1. Default creation -> is_public is True
        dep1 = asyncio.run(orch.create_deployment(
            account_id="acc-pub",
            model_repo="r/m",
            model_file="m.gguf",
        ))
        self.assertTrue(dep1.is_public)

        # 2. Explicit is_public=False -> is_public is False
        dep2 = asyncio.run(orch.create_deployment(
            account_id="acc-pub",
            model_repo="r/m",
            model_file="m.gguf",
            is_public=False,
        ))
        self.assertFalse(dep2.is_public)

        # 3. Setting default_deployment_is_public=False
        orch.runtime_settings.default_deployment_is_public = False
        dep3 = asyncio.run(orch.create_deployment(
            account_id="acc-pub",
            model_repo="r/m",
            model_file="m.gguf",
        ))
        self.assertFalse(dep3.is_public)

        # 4. Explicit override beats setting
        dep4 = asyncio.run(orch.create_deployment(
            account_id="acc-pub",
            model_repo="r/m",
            model_file="m.gguf",
            is_public=True,
        ))
        self.assertTrue(dep4.is_public)


if __name__ == "__main__":
    unittest.main()
