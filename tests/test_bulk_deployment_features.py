"""
tests/test_bulk_deployment_features.py
================================================================================
Backend regression suite for the bulk deployment / deletion, notebook download,
async job reporting, and quota-never-blocks guarantees:

  1. POST /api/bulk-deployments returns 202 + job_id immediately; GET status
     works and an unknown job 404s.
  2. Candidate account ordering: remaining quota desc, then fewest active
     deployments, then username asc (recomputed after each assignment).
  3. Low/zero-quota accounts remain eligible (quota never causes a shortfall);
     capacity exhaustion yields a partial result with created/requested/shortfall.
  4. A single non-systemic failure is recorded and the job continues; a
     systemic (>=500 / unexpected) failure stops the job as failed. An
     account-scoped Kaggle upload failure (HTTP 500 raised by the real create
     path) is recorded per-account, and a lost capacity race is neither.
  5. Bulk delete mixes valid/duplicate/invalid/unknown/failing ids, retains
     successful deletions with no rollback, and reports per-id results/counts.
  6. Notebook download endpoint: headers, sanitized Content-Disposition,
     on-disk content preferred, spec fallback, unknown + unavailable errors.
  7. The new routes are auth-protected (401 without credentials).
  8. Route-level visibility regression: default_deployment_is_public=False with
     is_public omitted yields a private deployment; explicit True wins.
"""

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import (  # noqa: E402
    BULK_SHORTFALL_REASON,
    MAX_BULK_DELETE_COUNT,
    MAX_ROTATION_THRESHOLD_MINUTES,
    AccountState,
    DeploymentState,
    OrchestratorConfig,
)
from Orchestrator.kaggle_auth import (  # noqa: E402
    KaggleAccountOperationError,
    KaggleClientSetupError,
)
from Orchestrator.worker_pool import (  # noqa: E402
    BULK_SYSTEMIC_SHORTFALL_REASON,
    CapacityUnavailableError,
    MAX_CAPACITY_RECONSIDERATION_ROUNDS,
    MAX_RETAINED_BULK_JOBS,
    Orchestrator,
)
from Orchestrator.server import bulk_deploy, create_app  # noqa: E402


SECRET = "bulk_test_secret"


def _config(secret: str = SECRET) -> OrchestratorConfig:
    return OrchestratorConfig(
        proxy_url="http://127.0.0.1:8000",
        proxy_shared_secret=secret,
        orchestrator_api_shared_secret=secret,
        inference_client_file="/tmp/dummy",
    )


def _seed_orch(max_per_account: int = 5) -> Orchestrator:
    orch = Orchestrator()
    orch.config = _config()
    orch.runtime_settings.max_deployments_per_account = max_per_account
    _enable_model_deployments(orch)
    return orch


def _enable_model_deployments(orch: Orchestrator) -> None:
    """Pin a dummy llama-server binary so model deployments pass the gate.

    ``create_deployment`` / ``create_bulk_deployment_job`` refuse a model
    workload unless a SHA256 is configured in Orchestrator Settings.
    """
    orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
    if orch.config is not None:
        orch.config.llama_server_binary_sha256 = "a" * 64


def _add_account(orch: Orchestrator, username: str, quota: int, token: str = "KGAT_tok") -> AccountState:
    acc = AccountState(username=username, kaggle_api_token=token, gpu_quota_remaining_seconds=quota)
    orch.accounts[username] = acc
    return acc


class TestBulkDeployJobLifecycle(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch()
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def test_bulk_post_returns_202_and_status_gettable(self):
        # Patch the background runner so the request itself is deterministic.
        with patch.object(self.orch, "run_bulk_deployment_job", new=AsyncMock()) as mock_run:
            res = self.client.post(
                "/api/bulk-deployments",
                headers=self.headers,
                json={"count": 2, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            )

        self.assertEqual(res.status_code, 202)
        job = res.json()
        self.assertIn("job_id", job)
        self.assertEqual(job["requested"], 2)
        self.assertEqual(job["created"], 0)
        self.assertEqual(job["workload_type"], "model")
        # Internal launch payload must never leak to the API surface.
        self.assertNotIn("_payload", job)
        self.assertNotIn("_excluded_accounts", job)
        mock_run.assert_called_once_with(job["job_id"])

        # Status endpoint reflects the queued job.
        get_res = self.client.get(f"/api/bulk-deployments/{job['job_id']}", headers=self.headers)
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json()["job_id"], job["job_id"])

    def test_unknown_job_404(self):
        res = self.client.get("/api/bulk-deployments/bulk-does-not-exist", headers=self.headers)
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.json()["detail"], "Job not found")

    def test_invalid_count_rejected(self):
        for bad in (0, -1, 101, True, "3", 3.5):
            res = self.client.post(
                "/api/bulk-deployments",
                headers=self.headers,
                json={"count": bad, "model_repo": "r/m", "model_file": "m.gguf"},
            )
            self.assertEqual(res.status_code, 400, f"count={bad!r} should be rejected")

    def test_invalid_workload_spec_rejected_early(self):
        # script workload missing script_source
        res = self.client.post(
            "/api/bulk-deployments",
            headers=self.headers,
            json={"count": 1, "workload_type": "script"},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("script_source", res.json()["detail"])

        # notebook workload missing notebook_json
        res = self.client.post(
            "/api/bulk-deployments",
            headers=self.headers,
            json={"count": 1, "workload_type": "notebook"},
        )
        self.assertEqual(res.status_code, 400)

        # model workload missing repo/file
        res = self.client.post(
            "/api/bulk-deployments",
            headers=self.headers,
            json={"count": 1, "workload_type": "model"},
        )
        self.assertEqual(res.status_code, 400)


class TestBulkDeployOrdering(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch(max_per_account=5)

    def _run_job_with(self, orch, payload, side_effect):
        job = orch.create_bulk_deployment_job(payload)
        with patch.object(orch, "create_deployment", new=AsyncMock(side_effect=side_effect)):
            asyncio.run(orch.run_bulk_deployment_job(job["job_id"]))
        return orch.deployment_jobs[job["job_id"]]

    def test_candidate_ordering_quota_active_username(self):
        # Force spreading so quota-primary ordering is observable: each account
        # can hold 2 slots.
        self.orch.runtime_settings.max_deployments_per_account = 2
        _add_account(self.orch, "acc-hi", quota=100)
        _add_account(self.orch, "a-tie", quota=50)
        _add_account(self.orch, "b-tie", quota=50)
        # acc-busy has an equal quota but already one active deployment, so it
        # must sort last among the quota-50 accounts.
        acc_busy = _add_account(self.orch, "acc-busy", quota=50)
        busy_dep = DeploymentState(
            deployment_id="dep-busy", account_id="acc-busy", notebook_status="running",
        )
        self.orch.deployments["dep-busy"] = busy_dep
        self.orch._refresh_account_deployment_ids(acc_busy)

        calls = []

        async def _fake_create(account_id, **kwargs):
            calls.append(account_id)
            dep_id = f"dep-{account_id}-{uuid.uuid4().hex[:6]}"
            dep = DeploymentState(
                deployment_id=dep_id, account_id=account_id, notebook_status="creating",
                created_at=time.time(),
            )
            self.orch.deployments[dep_id] = dep
            self.orch._refresh_account_deployment_ids(self.orch.accounts[account_id])
            return dep

        job = self._run_job_with(
            self.orch,
            {"count": 4, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "completed")
        # acc-hi (highest quota) fills both slots first; then the equal-quota
        # accounts are ordered by active count asc (a-tie/b-tie with 0 before
        # acc-busy with 1), and the 0-active tie is broken by username asc.
        self.assertEqual(calls, ["acc-hi", "acc-hi", "a-tie", "b-tie"])


class TestBulkDeployQuotaAndCapacity(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch(max_per_account=1)

    def _run_job_with(self, orch, payload, side_effect):
        job = orch.create_bulk_deployment_job(payload)
        with patch.object(orch, "create_deployment", new=AsyncMock(side_effect=side_effect)):
            asyncio.run(orch.run_bulk_deployment_job(job["job_id"]))
        return orch.deployment_jobs[job["job_id"]]

    def test_zero_and_low_quota_accounts_remain_eligible(self):
        _add_account(self.orch, "zero-quota", quota=0)
        _add_account(self.orch, "low-quota", quota=60)
        self.orch.runtime_settings.max_deployments_per_account = 1

        calls = []

        async def _fake_create(account_id, **kwargs):
            calls.append(account_id)
            dep = DeploymentState(
                deployment_id=f"dep-{account_id}", account_id=account_id,
                notebook_status="creating", created_at=time.time(),
            )
            self.orch.deployments[dep.deployment_id] = dep
            self.orch._refresh_account_deployment_ids(self.orch.accounts[account_id])
            return dep

        job = self._run_job_with(
            self.orch,
            {"count": 2, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        # Quota must never filter: both accounts are used, no shortfall.
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["created"], 2)
        self.assertEqual(job["shortfall"], 0)
        self.assertEqual(set(calls), {"zero-quota", "low-quota"})

    def test_capacity_exhaustion_yields_partial_shortfall(self):
        _add_account(self.orch, "acc-1", quota=100)
        _add_account(self.orch, "acc-2", quota=50)
        self.orch.runtime_settings.max_deployments_per_account = 1

        async def _fake_create(account_id, **kwargs):
            dep = DeploymentState(
                deployment_id=f"dep-{account_id}", account_id=account_id,
                notebook_status="creating", created_at=time.time(),
            )
            self.orch.deployments[dep.deployment_id] = dep
            self.orch._refresh_account_deployment_ids(self.orch.accounts[account_id])
            return dep

        job = self._run_job_with(
            self.orch,
            {"count": 3, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "partially_completed")
        self.assertEqual(job["requested"], 3)
        self.assertEqual(job["created"], 2)
        self.assertEqual(job["shortfall"], 1)
        self.assertEqual(job["shortfall_reason"], BULK_SHORTFALL_REASON)
        # Quota is explicitly NOT cited as the shortfall reason.
        self.assertNotIn("quota", job["shortfall_reason"].lower())

    def test_no_eligible_accounts_marks_failed(self):
        # Accounts without a token are ineligible; the job cannot create anything.
        _add_account(self.orch, "no-token", quota=100, token="")
        self.orch.runtime_settings.max_deployments_per_account = 1

        async def _fake_create(account_id, **kwargs):  # pragma: no cover
            raise AssertionError("create_deployment must not be called")

        job = self._run_job_with(
            self.orch,
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["created"], 0)
        self.assertEqual(job["shortfall"], 1)


class TestBulkDeployFailureHandling(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch(max_per_account=5)

    def _run_job_with(self, orch, payload, side_effect):
        job = orch.create_bulk_deployment_job(payload)
        with patch.object(orch, "create_deployment", new=AsyncMock(side_effect=side_effect)):
            asyncio.run(orch.run_bulk_deployment_job(job["job_id"]))
        return orch.deployment_jobs[job["job_id"]]

    def test_non_systemic_failure_continues(self):
        _add_account(self.orch, "acc-bad", quota=100)
        _add_account(self.orch, "acc-good", quota=50)

        async def _fake_create(account_id, **kwargs):
            if account_id == "acc-bad":
                raise HTTPException(status_code=400, detail="Deployment rejected")
            return DeploymentState(
                deployment_id="dep-good", account_id=account_id,
                notebook_status="creating", created_at=time.time(),
            )

        job = self._run_job_with(
            self.orch,
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["created"], 1)
        self.assertEqual(job["failed"], 1)
        self.assertEqual(len(job["failures"]), 1)
        self.assertEqual(job["failures"][0]["account_id"], "acc-bad")

    def test_systemic_http_500_stops_failed(self):
        _add_account(self.orch, "acc-500", quota=100)
        _add_account(self.orch, "acc-other", quota=50)

        async def _fake_create(account_id, **kwargs):
            raise HTTPException(status_code=500, detail="boom")

        job = self._run_job_with(
            self.orch,
            {"count": 2, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["created"], 0)
        self.assertIsNotNone(job["error"])
        self.assertIn("boom", job["error"])

    def test_systemic_runtime_error_stops_failed(self):
        _add_account(self.orch, "acc-err", quota=100)

        async def _fake_create(account_id, **kwargs):
            raise RuntimeError("unexpected explosion")

        job = self._run_job_with(
            self.orch,
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "failed")
        self.assertIn("unexpected explosion", job["error"])

    def test_account_scoped_upload_failure_continues_using_next_account(self):
        """A real-ish create path where kernels_push fails for one account (HTTP
        500 from the Kaggle upload) must record that account's failure and keep
        deploying on the next account instead of aborting the job."""
        self.orch.runtime_settings.max_deployments_per_account = 1
        _add_account(self.orch, "acc-high", quota=1000)
        _add_account(self.orch, "acc-low", quota=10)

        # Fake Kaggle service: the high-quota account's push fails like a real
        # Kaggle upload_out (upload_notebook wraps it as HTTPException 500),
        # the second account succeeds.
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()

        async def _upload(account, notebook_json, deployment, config):
            if account.username == "acc-high":
                raise KaggleAccountOperationError(
                    "kernels_push failed: 403 Forbidden", account_id="acc-high"
                )
            return (f"orchestrated-inference-{deployment.deployment_id}",
                    f"https://www.kaggle.com/code/{account.username}/x")

        self.orch.kaggle.upload_notebook = AsyncMock(side_effect=_upload)
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())

        # NOTE: create_deployment is NOT mocked — the real create path runs.
        job = self.orch.create_bulk_deployment_job(
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
        )
        asyncio.run(self.orch.run_bulk_deployment_job(job["job_id"]))

        finished = self.orch.get_deployment_job(job["job_id"])
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["created"], 1)
        self.assertEqual(finished["failed"], 1)
        self.assertEqual([f["account_id"] for f in finished["failures"]], ["acc-high"])
        # The failed account's reservation was released (no leaked slot).
        self.assertEqual(self.orch._pending_reservations.get("acc-high", set()), set())
        # The deployment landed on the second account.
        created_dep = self.orch.deployments[finished["created_deployment_ids"][0]]
        self.assertEqual(created_dep.account_id, "acc-low")

    def test_capacity_race_not_counted_as_failure_and_uses_other_candidate(self):
        """A capacity rejection that is a lost concurrent race must not increment
        failed or append a failure; the job moves on to another candidate."""
        self.orch.runtime_settings.max_deployments_per_account = 1
        _add_account(self.orch, "acc-race", quota=1000)
        _add_account(self.orch, "acc-other", quota=10)

        calls = []

        async def _fake_create(account_id, **kwargs):
            calls.append(account_id)
            if account_id == "acc-race":
                raise CapacityUnavailableError("Account already has active deployment: x")
            dep = DeploymentState(
                deployment_id="dep-other", account_id=account_id,
                notebook_status="creating", created_at=time.time(),
            )
            self.orch.deployments[dep.deployment_id] = dep
            return dep

        job = self._run_job_with(
            self.orch,
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["created"], 1)
        self.assertEqual(job["failed"], 0)
        self.assertEqual(job["failures"], [])
        self.assertEqual(calls, ["acc-race", "acc-other"])

    def test_capacity_race_all_lost_yields_capacity_shortfall(self):
        """If every candidate loses the race the job has a partial shortfall with
        the capacity reason and NO account failures recorded."""
        self.orch.runtime_settings.max_deployments_per_account = 1
        _add_account(self.orch, "acc-race", quota=100)

        async def _fake_create(account_id, **kwargs):
            raise CapacityUnavailableError("lost the race")

        job = self._run_job_with(
            self.orch,
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["created"], 0)
        self.assertEqual(job["failed"], 0)
        self.assertEqual(job["failures"], [])
        self.assertEqual(job["shortfall"], 1)
        self.assertEqual(job["shortfall_reason"], BULK_SHORTFALL_REASON)

    def test_generator_failure_is_systemic(self):
        """A generator/config failure is orchestrator-wide and must stop the job
        as failed (it is not an account-scoped rejection)."""
        _add_account(self.orch, "acc-a", quota=100)
        _add_account(self.orch, "acc-b", quota=100)
        self.orch.generator = MagicMock()
        self.orch.generator.generate.side_effect = RuntimeError("generator exploded")
        self.orch.kaggle = MagicMock()
        self.orch.kaggle.upload_notebook = AsyncMock(return_value=("slug", "url"))

        job = self.orch.create_bulk_deployment_job(
            {"count": 2, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
        )
        asyncio.run(self.orch.run_bulk_deployment_job(job["job_id"]))

        finished = self.orch.get_deployment_job(job["job_id"])
        self.assertEqual(finished["status"], "failed")
        self.assertEqual(finished["created"], 0)
        self.assertIn("generator exploded", finished["error"])
        # A systemic shortfall is never reported as the capacity reason.
        self.assertEqual(finished["shortfall_reason"], BULK_SYSTEMIC_SHORTFALL_REASON)
        self.assertNotEqual(finished["shortfall_reason"], BULK_SHORTFALL_REASON)

    def test_systemic_shortfall_reason_is_not_capacity(self):
        _add_account(self.orch, "acc-500", quota=100)

        async def _fake_create(account_id, **kwargs):
            raise HTTPException(status_code=500, detail="boom")

        job = self._run_job_with(
            self.orch,
            {"count": 2, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"},
            _fake_create,
        )

        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["shortfall_reason"], BULK_SYSTEMIC_SHORTFALL_REASON)
        self.assertNotEqual(job["shortfall_reason"], BULK_SHORTFALL_REASON)

    def test_unexpected_exception_leaves_terminal_state_and_drops_payload(self):
        """An exception escaping outside the inner create catch (simulated via a
        failing final broadcast) must still leave a terminal job with an error,
        finished_at, and no internal payload."""
        _add_account(self.orch, "acc-a", quota=100)

        async def _fake_create(account_id, **kwargs):
            return DeploymentState(
                deployment_id="dep-a", account_id=account_id,
                notebook_status="creating", created_at=time.time(),
            )

        job = self.orch.create_bulk_deployment_job(
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
        )
        job_id = job["job_id"]

        # A broadcast failure (e.g. a client socket blowing up) must not be able
        # to leave the job stuck in 'running'.
        with patch.object(self.orch.websocket, "broadcast", new=AsyncMock(side_effect=RuntimeError("ws down"))), \
             patch.object(self.orch, "create_deployment", new=AsyncMock(side_effect=_fake_create)):
            asyncio.run(self.orch.run_bulk_deployment_job(job_id))

        raw = self.orch.deployment_jobs[job_id]
        self.assertEqual(raw["status"], "completed")
        self.assertIsNotNone(raw["finished_at"])
        self.assertNotIn("_payload", raw)
        self.assertNotIn("_excluded_accounts", raw)
        # Public view still pollable.
        self.assertIsNotNone(self.orch.get_deployment_job(job_id))


class TestBulkJobRetention(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch(max_per_account=1)
        _add_account(self.orch, "acc-a", quota=100)

    def _finished_job(self, *, created: int = 1, requested: int = 1, status: str = "completed") -> str:
        job = self.orch.create_bulk_deployment_job(
            {"count": requested, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
        )
        raw = self.orch.deployment_jobs[job["job_id"]]
        raw["status"] = status
        raw["created"] = created
        raw["shortfall"] = max(0, requested - created)
        raw["finished_at"] = time.time()
        return job["job_id"]

    def test_terminal_job_drops_internal_payload(self):
        job_id = self._finished_job()
        raw = self.orch.deployment_jobs[job_id]
        # Simulate the lifecycle finalizer marking it terminal.
        self.orch._finalize_bulk_job(raw, exclude_internal=True)
        self.assertNotIn("_payload", raw)
        self.assertNotIn("_excluded_accounts", raw)
        # The public view remains pollable after internals are dropped.
        self.assertIsNotNone(self.orch.get_deployment_job(job_id))

    def test_queued_job_is_never_pruned(self):
        queued = self.orch.create_bulk_deployment_job(
            {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
        )["job_id"]
        # Overfill the store with terminal jobs.
        for _ in range(MAX_RETAINED_BULK_JOBS + 25):
            self._finished_job()
        self.orch._prune_terminal_jobs()
        self.assertIn(queued, self.orch.deployment_jobs)
        self.assertLessEqual(len(self.orch.deployment_jobs), MAX_RETAINED_BULK_JOBS)

    def test_terminal_jobs_pruned_to_cap_oldest_first(self):
        # The pruner runs on registration; create enough to overflow the cap.
        job_ids = [
            self._finished_job()
            for _ in range(MAX_RETAINED_BULK_JOBS + 10)
        ]
        # The oldest terminal jobs fall off; the newest survive.
        self.assertNotIn(job_ids[0], self.orch.deployment_jobs)
        self.assertIn(job_ids[-1], self.orch.deployment_jobs)
        self.assertLessEqual(len(self.orch.deployment_jobs), MAX_RETAINED_BULK_JOBS)


class TestBulkDeployRouteErrors(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch()
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def test_unexpected_scheduling_error_is_500(self):
        with patch.object(
            self.orch, "create_bulk_deployment_job", side_effect=RuntimeError("programming fault")
        ):
            res = self.client.post(
                "/api/bulk-deployments",
                headers=self.headers,
                json={"count": 1, "model_repo": "r/m", "model_file": "m.gguf"},
            )
        self.assertEqual(res.status_code, 500)

    def test_http_validation_error_still_passes_through_as_400(self):
        # An HTTPException raised by validation must stay 400 (not be remapped).
        with patch.object(
            self.orch,
            "create_bulk_deployment_job",
            side_effect=HTTPException(status_code=400, detail="bad request"),
        ):
            res = self.client.post(
                "/api/bulk-deployments",
                headers=self.headers,
                json={"count": 1, "model_repo": "r/m", "model_file": "m.gguf"},
            )
        self.assertEqual(res.status_code, 400)

    def test_ordinary_invalid_body_remains_400(self):
        res = self.client.post(
            "/api/bulk-deployments",
            headers=self.headers,
            json={"count": 0, "model_repo": "r/m", "model_file": "m.gguf"},
        )
        self.assertEqual(res.status_code, 400)

    def test_direct_call_unexpected_error_is_500(self):
        async def _run():
            with patch.object(
                self.orch, "create_bulk_deployment_job", side_effect=RuntimeError("fault")
            ):
                with self.assertRaises(HTTPException) as ctx:
                    await bulk_deploy({"count": 1, "model_repo": "r/m", "model_file": "m.gguf"})
            self.assertEqual(ctx.exception.status_code, 500)

        asyncio.run(_run())


class TestBulkDeployStrictValidation(unittest.TestCase):
    """Malformed nested/option inputs must 400 synchronously (never 202/500)."""

    def setUp(self):
        self.orch = _seed_orch()
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}
        self.base = {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}

    def _post(self, payload):
        return self.client.post("/api/bulk-deployments", headers=self.headers, json=payload)

    def test_non_dict_config_rejected_not_500(self):
        # A string config previously reached `(body.get("config") or {}).get(...)`
        # and crashed with AttributeError -> 500. It must now be a clean 400.
        res = self._post({**self.base, "config": "not-a-dict"})
        self.assertEqual(res.status_code, 400)
        self.assertIn("config", res.json()["detail"])

    def test_non_dict_workload_spec_rejected_for_every_type(self):
        for wtype in ("model", "script", "notebook"):
            payload = {**self.base, "workload_spec": "oops"}
            if wtype != "model":
                payload["workload_type"] = wtype
            res = self._post(payload)
            self.assertEqual(res.status_code, 400, f"workload_type={wtype}")
            self.assertIn("workload_spec", res.json()["detail"])

    def test_malformed_config_inside_workload_spec_rejected(self):
        payload = {
            **self.base,
            "workload_spec": {"model_repo": "r/m", "model_file": "m.gguf", "config": "nope"},
        }
        res = self._post(payload)
        self.assertEqual(res.status_code, 400)

    def test_boolean_options_must_be_real_booleans(self):
        for key in ("enable_gpu", "keep_alive", "is_persistent", "is_public"):
            for bad in ("false", "true", 0, 1, [], {}):
                res = self._post({**self.base, key: bad})
                self.assertEqual(
                    res.status_code, 400, f"{key}={bad!r} must be rejected"
                )
                self.assertIn(key, res.json()["detail"])

    def test_boolean_options_accept_real_booleans(self):
        res = self._post(
            {**self.base, "enable_gpu": True, "keep_alive": False, "is_public": False, "is_persistent": True}
        )
        self.assertEqual(res.status_code, 202)

    def test_rotation_strategy_must_be_supported_enum(self):
        for bad in ("banana", "", 5, ["drain"]):
            res = self._post({**self.base, "rotation_strategy": bad})
            self.assertEqual(res.status_code, 400, f"rotation_strategy={bad!r}")
            self.assertIn("rotation_strategy", res.json()["detail"])

        for good in ("drain", "stop_then_start"):
            res = self._post({**self.base, "rotation_strategy": good})
            self.assertEqual(res.status_code, 202, good)

    def test_rotation_threshold_must_be_finite_positive_number(self):
        for bad in (0, -1, True, "45", MAX_ROTATION_THRESHOLD_MINUTES + 1):
            res = self._post({**self.base, "rotation_threshold_minutes": bad})
            self.assertEqual(res.status_code, 400, f"threshold={bad!r} must be rejected")
            self.assertIn("rotation_threshold_minutes", res.json()["detail"])

    def test_rotation_threshold_rejects_nan_and_inf_directly(self):
        # NaN/inf are not representable in strict JSON, so they are exercised
        # through the synchronous validator directly rather than over HTTP.
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(HTTPException) as ctx:
                self.orch.create_bulk_deployment_job(
                    {**self.base, "rotation_threshold_minutes": bad}
                )
            self.assertEqual(ctx.exception.status_code, 400)

    def test_rotation_threshold_accepts_sensible_numbers(self):
        for good in (1, 45.0, MAX_ROTATION_THRESHOLD_MINUTES):
            res = self._post({**self.base, "rotation_threshold_minutes": good})
            self.assertEqual(res.status_code, 202, good)

    def test_workload_type_must_be_a_string(self):
        for bad in ("", 5, ["model"], {"x": 1}, True):
            res = self._post({**self.base, "workload_type": bad})
            self.assertEqual(res.status_code, 400, f"workload_type={bad!r}")

    def test_nested_config_mmproj_is_validated_before_use(self):
        # A non-dict config nested under workload_spec must not leak a 500.
        res = self._post(
            {
                **self.base,
                "workload_spec": {"model_repo": "r/m", "model_file": "m.gguf", "config": 123},
            }
        )
        self.assertEqual(res.status_code, 400)

    def test_model_scalar_fields_must_be_strings(self):
        for key in ("model_repo", "model_file", "model_name", "mmproj_file"):
            for bad in (1, [], {}):
                res = self._post({**self.base, key: bad})
                self.assertEqual(res.status_code, 400, f"{key}={bad!r}")

    def test_model_workload_spec_scalar_fields_must_be_strings(self):
        for key in ("model_repo", "model_file", "model_name", "mmproj_file"):
            payload = {
                "count": 1,
                "workload_type": "model",
                "workload_spec": {"model_repo": "r/m", "model_file": "m.gguf", key: []},
            }
            res = self._post(payload)
            self.assertEqual(res.status_code, 400, key)

    def test_documented_nested_config_types_are_validated(self):
        bad_configs = (
            {"gpu": "bad"},
            {"gpu": {"flash_attn": "yes"}},
            {"gpu": {"tensor_split": [0.5, "bad"]}},
            {"vram_management": "bad"},
            {"vram_management": {"max_oom_retries": 1.5}},
            {"default_generation": "bad"},
            {"default_generation": {"temperature": "hot"}},
        )
        for config in bad_configs:
            res = self._post({**self.base, "config": config})
            self.assertEqual(res.status_code, 400, config)


class TestCapacityReconsideration(unittest.TestCase):
    """A capacity-race account must be reconsidered, not excluded forever."""

    def setUp(self):
        self.orch = _seed_orch(max_per_account=1)
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def _run_job(self, side_effect, count=1):
        job = self.orch.create_bulk_deployment_job(
            {"count": count, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
        )
        with patch.object(self.orch, "create_deployment", new=AsyncMock(side_effect=side_effect)):
            asyncio.run(self.orch.run_bulk_deployment_job(job["job_id"]))
        return self.orch.deployment_jobs[job["job_id"]]

    def test_released_slot_is_reused_after_reconsideration(self):
        _add_account(self.orch, "acc-only", quota=100)
        calls = []

        async def _fake_create(account_id, **kwargs):
            calls.append(account_id)
            # Fail capacity on the first attempt (simulating a concurrent create
            # that then releases its slot), then succeed on reconsideration.
            if len(calls) == 1:
                raise CapacityUnavailableError("lost the race")
            dep = DeploymentState(
                deployment_id="dep-ok", account_id=account_id,
                notebook_status="creating", created_at=time.time(),
            )
            self.orch.deployments["dep-ok"] = dep
            return dep

        job = self._run_job(_fake_create)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["created"], 1)
        self.assertEqual(job["failed"], 0)
        self.assertEqual(job["failures"], [])
        self.assertEqual(calls, ["acc-only", "acc-only"])

    def test_permanently_full_account_exits_with_capacity_shortfall(self):
        _add_account(self.orch, "acc-full", quota=100)
        calls = []

        async def _fake_create(account_id, **kwargs):
            calls.append(account_id)
            raise CapacityUnavailableError("always full")

        job = self._run_job(_fake_create)
        # Bounded: initial attempt + MAX_CAPACITY_RECONSIDERATION_ROUNDS retries.
        self.assertEqual(len(calls), 1 + MAX_CAPACITY_RECONSIDERATION_ROUNDS)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["created"], 0)
        self.assertEqual(job["failed"], 0)
        self.assertEqual(job["failures"], [])
        self.assertEqual(job["shortfall"], 1)
        self.assertEqual(job["shortfall_reason"], BULK_SHORTFALL_REASON)

    def test_reconsideration_skips_other_candidates_first(self):
        _add_account(self.orch, "acc-a", quota=100)
        _add_account(self.orch, "acc-b", quota=50)
        self.orch.runtime_settings.max_deployments_per_account = 1
        order = []

        async def _fake_create(account_id, **kwargs):
            order.append(account_id)
            if account_id == "acc-a":
                raise CapacityUnavailableError("a busy")
            dep = DeploymentState(
                deployment_id="dep-b", account_id=account_id,
                notebook_status="creating", created_at=time.time(),
            )
            self.orch.deployments["dep-b"] = dep
            return dep

        job = self._run_job(_fake_create)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["created"], 1)
        # The other candidate is tried before the deferred one is reconsidered.
        self.assertEqual(order[0], "acc-a")
        self.assertIn("acc-b", order)


class TestUploadFailureClassification(unittest.TestCase):
    """Account-scoped Kaggle push/auth failures continue on the next account;
    local disk and shared-setup failures stop the job systemically."""

    def setUp(self):
        self.orch = _seed_orch(max_per_account=1)

    def _run_real_create(self, count):
        job = self.orch.create_bulk_deployment_job(
            {"count": count, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
        )
        asyncio.run(self.orch.run_bulk_deployment_job(job["job_id"]))
        return self.orch.get_deployment_job(job["job_id"])

    def test_account_specific_auth_rejection_continues(self):
        _add_account(self.orch, "acc-auth", quota=1000)
        _add_account(self.orch, "acc-ok", quota=10)
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()

        async def _upload(account, notebook_json, deployment, config):
            if account.username == "acc-auth":
                raise KaggleAccountOperationError(
                    "Kaggle authentication failed", account_id="acc-auth"
                )
            return ("slug", f"https://www.kaggle.com/code/{account.username}/x")

        self.orch.kaggle.upload_notebook = AsyncMock(side_effect=_upload)
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())

        finished = self._run_real_create(1)
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["created"], 1)
        self.assertEqual(finished["failed"], 1)
        self.assertEqual([f["account_id"] for f in finished["failures"]], ["acc-auth"])

    def test_shared_client_setup_failure_is_systemic(self):
        _add_account(self.orch, "acc-a", quota=100)
        _add_account(self.orch, "acc-b", quota=100)
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()
        self.orch.kaggle.upload_notebook = AsyncMock(
            side_effect=KaggleClientSetupError("kaggle client not installed")
        )

        with patch.object(self.orch, "create_deployment", wraps=self.orch.create_deployment) as spy:
            finished = self._run_real_create(2)

        self.assertEqual(finished["status"], "failed")
        self.assertEqual(finished["created"], 0)
        self.assertEqual(finished["failures"], [])
        self.assertEqual(finished["shortfall_reason"], BULK_SYSTEMIC_SHORTFALL_REASON)
        # A shared failure is not retried on every account: one attempt aborts.
        self.assertEqual(spy.call_count, 1)

    def test_local_disk_write_failure_is_systemic(self):
        from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager

        _add_account(self.orch, "acc-disk", quota=100)
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = KaggleService(session_manager=KaggleSessionManager())

        def _boom(*args, **kwargs):
            raise OSError("read-only file system")

        # The disk write happens before any account-scoped Kaggle call, so it
        # must be a systemic abort (one attempt, no account failure recorded).
        with patch.object(self.orch, "create_deployment", wraps=self.orch.create_deployment) as spy:
            with patch("Orchestrator.kaggle_auth.os.makedirs", side_effect=_boom):
                finished = self._run_real_create(2)

        self.assertEqual(finished["status"], "failed")
        self.assertEqual(finished["created"], 0)
        self.assertEqual(finished["failures"], [])
        self.assertEqual(finished["shortfall_reason"], BULK_SYSTEMIC_SHORTFALL_REASON)
        self.assertIn("read-only file system", finished["error"])
        self.assertEqual(spy.call_count, 1)


class TestKaggleUploadErrorTyping(unittest.TestCase):
    """kaggle_auth.upload_notebook classifies failures with typed exceptions."""

    def _service(self):
        from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager
        return KaggleService(session_manager=KaggleSessionManager())

    def _deployment(self):
        return DeploymentState(deployment_id="dep-typing", account_id="acc-x")

    def _run_upload(self, service, account, config):
        return asyncio.run(
            service.upload_notebook(account, {"cells": []}, self._deployment(), config)
        )

    def test_local_disk_failure_is_not_account_scoped(self):
        service = self._service()
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
        cfg = OrchestratorConfig(orchestrator_api_shared_secret="s")

        with patch("Orchestrator.kaggle_auth.os.makedirs", side_effect=OSError("disk gone")):
            with self.assertRaises(OSError):
                self._run_upload(service, acc, cfg)

    def test_shared_setup_failure_is_client_setup_error(self):
        service = self._service()
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
        cfg = OrchestratorConfig(orchestrator_api_shared_secret="s")

        ctx = MagicMock()
        ctx.__enter__.side_effect = KaggleClientSetupError("no kaggle module")
        ctx.__exit__.return_value = None
        with patch.object(service, "_authenticated_api", return_value=ctx):
            with self.assertRaises(KaggleClientSetupError):
                self._run_upload(service, acc, cfg)

    def test_client_constructor_failure_is_systemic_setup_error(self):
        service = self._service()
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")

        fake_module = MagicMock()
        fake_extended = MagicMock()
        fake_extended.KaggleApi.side_effect = RuntimeError("SDK constructor broken")
        with patch.dict(
            sys.modules,
            {
                "kaggle": fake_module,
                "kaggle.api": MagicMock(),
                "kaggle.api.kaggle_api_extended": fake_extended,
            },
        ):
            # Avoid the production cache purge removing the patched modules.
            with patch.object(service, "_purge_kaggle_modules"):
                with self.assertRaises(KaggleClientSetupError):
                    with service._authenticated_api(acc):
                        pass

    def test_missing_token_is_account_scoped(self):
        service = self._service()
        acc = AccountState(username="acc-x", kaggle_api_token="")
        cfg = OrchestratorConfig(orchestrator_api_shared_secret="s")

        ctx = MagicMock()
        ctx.__enter__.side_effect = KaggleAccountOperationError(
            "no token", account_id="acc-x"
        )
        ctx.__exit__.return_value = None
        with patch.object(service, "_authenticated_api", return_value=ctx):
            with self.assertRaises(KaggleAccountOperationError):
                self._run_upload(service, acc, cfg)

    def test_kernels_push_failure_is_account_scoped(self):
        service = self._service()
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
        cfg = OrchestratorConfig(orchestrator_api_shared_secret="s")

        ctx = MagicMock()
        ctx.__enter__.return_value.kernels_push.side_effect = RuntimeError("403 Forbidden")
        ctx.__exit__.return_value = None
        with patch.object(service, "_authenticated_api", return_value=ctx):
            with self.assertRaises(KaggleAccountOperationError):
                self._run_upload(service, acc, cfg)

    def test_local_disk_failure_precedes_auth(self):
        """The disk write happens outside the account-scoped boundary."""
        service = self._service()
        acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
        cfg = OrchestratorConfig(orchestrator_api_shared_secret="s")

        with patch("Orchestrator.kaggle_auth.os.makedirs", side_effect=OSError("disk gone")):
            with self.assertRaises(OSError):
                self._run_upload(service, acc, cfg)


class TestSingleCreateUploadFailureStays500(unittest.TestCase):
    """An account-scoped upload failure on the *single* create route is still 500."""

    def setUp(self):
        self.orch = _seed_orch(max_per_account=5)
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()
        self.orch.kaggle.upload_notebook = AsyncMock(
            side_effect=KaggleAccountOperationError("kernels_push rejected", account_id="acc-x")
        )
        _add_account(self.orch, "acc-x", quota=100)
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def test_single_create_upload_failure_is_500(self):
        res = self.client.post(
            "/api/deployments",
            headers=self.headers,
            json={
                "account_id": "acc-x",
                "workload_type": "model",
                "model_repo": "r/m",
                "model_file": "m.gguf",
                "model_name": "m",
            },
        )
        self.assertEqual(res.status_code, 500)

    def test_create_deployment_translates_account_error_to_500(self):
        async def _run():
            with self.assertRaises(HTTPException) as ctx:
                await self.orch.create_deployment(
                    account_id="acc-x",
                    workload_type="model",
                    model_repo="r/m",
                    model_file="m.gguf",
                    model_name="m",
                )
            self.assertEqual(ctx.exception.status_code, 500)
            # The systemic client-setup escape hatch is not hit here.
            self.assertNotIsInstance(ctx.exception, KaggleClientSetupError)

        asyncio.run(_run())


class TestBulkDelete(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch()
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def test_bulk_delete_mixed_results_no_rollback(self):
        self.orch.deployments["d1"] = DeploymentState(deployment_id="d1", account_id="acc", notebook_status="running")
        self.orch.deployments["d2"] = DeploymentState(deployment_id="d2", account_id="acc", notebook_status="running")

        async def _fake_purge(deployment_id):
            if deployment_id == "d2":
                raise HTTPException(status_code=500, detail="kaggle delete failed")
            self.orch.deployments.pop(deployment_id, None)

        body = {"deployment_ids": ["d1", "d2", "ghost", "d1", "", 123]}

        with patch.object(self.orch, "purge_deployment", new=AsyncMock(side_effect=_fake_purge)):
            res = self.client.post("/api/bulk-delete", headers=self.headers, json=body)

        self.assertEqual(res.status_code, 200)
        data = res.json()
        # 5 distinct operations: d1, d2, ghost, "" (invalid), 123 (invalid).
        # The duplicate "d1" produces no second result, so `requested` equals the
        # actual reported operations and reconciles exactly.
        self.assertEqual(data["requested"], 5)
        self.assertEqual(data["requested"], data["deleted"] + data["failed"] + data["not_found"])
        self.assertEqual(data["deleted"], 1)
        self.assertEqual(data["failed"], 3)  # d2 failure + "" and 123 invalid entries
        self.assertEqual(data["not_found"], 1)

        statuses = {r["deployment_id"]: r["status"] for r in data["results"] if isinstance(r["deployment_id"], str)}
        self.assertEqual(statuses["d1"], "deleted")
        self.assertEqual(statuses["d2"], "failed")
        self.assertEqual(statuses["ghost"], "not_found")
        # Invalid entries are reported with an explicit 'invalid' status.
        invalid = [r for r in data["results"] if r["status"] == "invalid"]
        self.assertEqual(len(invalid), 2)

        # Duplicate d1 is deduped (single result), and the successful delete is
        # retained even though a later entry failed (no rollback).
        d1_results = [r for r in data["results"] if r["deployment_id"] == "d1"]
        self.assertEqual(len(d1_results), 1)
        self.assertNotIn("d1", self.orch.deployments)
        self.assertIn("d2", self.orch.deployments)

    def test_bulk_delete_all_valid_dedupes_and_reconciles(self):
        for dep_id in ("d1", "d2", "d3"):
            self.orch.deployments[dep_id] = DeploymentState(
                deployment_id=dep_id, account_id="acc", notebook_status="running"
            )

        async def _fake_purge(deployment_id):
            self.orch.deployments.pop(deployment_id, None)

        body = {"deployment_ids": ["d1", " d2 ", "d1", "d3", "d2"]}
        with patch.object(self.orch, "purge_deployment", new=AsyncMock(side_effect=_fake_purge)):
            res = self.client.post("/api/bulk-delete", headers=self.headers, json=body)

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["requested"], 3)
        self.assertEqual(data["deleted"], 3)
        self.assertEqual(data["failed"], 0)
        self.assertEqual(data["not_found"], 0)
        self.assertEqual(
            [r["deployment_id"] for r in data["results"]], ["d1", "d2", "d3"]
        )

    def test_bulk_delete_requested_reconciles_with_counts(self):
        self.orch.deployments["d1"] = DeploymentState(deployment_id="d1", account_id="acc", notebook_status="running")

        async def _fake_purge(deployment_id):
            self.orch.deployments.pop(deployment_id, None)

        with patch.object(self.orch, "purge_deployment", new=AsyncMock(side_effect=_fake_purge)):
            res = self.client.post(
                "/api/bulk-delete",
                headers=self.headers,
                json={"deployment_ids": ["d1", "ghost", None, "d1"]},
            )

        data = res.json()
        self.assertEqual(data["requested"], data["deleted"] + data["failed"] + data["not_found"])
        self.assertEqual(data["requested"], 3)  # d1, ghost, None (one duplicate dropped)

    def test_bulk_delete_validates_body(self):
        res = self.client.post("/api/bulk-delete", headers=self.headers, json={})
        self.assertEqual(res.status_code, 400)
        res = self.client.post("/api/bulk-delete", headers=self.headers, json={"deployment_ids": []})
        self.assertEqual(res.status_code, 400)

    def test_bulk_delete_rejects_over_max(self):
        ids = [f"d{i}" for i in range(MAX_BULK_DELETE_COUNT + 1)]
        res = self.client.post(
            "/api/bulk-delete", headers=self.headers, json={"deployment_ids": ids}
        )
        self.assertEqual(res.status_code, 400)


class TestNotebookDownload(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch()
        self.tmp = tempfile.mkdtemp(prefix="orch-kernels-")
        self.orch.kernels_workdir = self.tmp
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def _deployment(self, dep_id: str, model_name: str, notebook_id: str = "") -> DeploymentState:
        dep = DeploymentState(
            deployment_id=dep_id,
            account_id="acc",
            model_name=model_name,
            notebook_id=notebook_id,
            notebook_status="created",
        )
        self.orch.deployments[dep_id] = dep
        return dep

    def test_on_disk_notebook_preferred_with_sanitized_name(self):
        dep_id = "dep-nb-1"
        slug = f"orchestrated-inference-{dep_id}"
        self._deployment(dep_id, model_name="My Model v2!", notebook_id=slug)

        kernel_dir = os.path.join(self.tmp, dep_id)
        os.makedirs(kernel_dir, exist_ok=True)
        payload = {"cells": [{"cell_type": "code", "source": ["print('hi')\n"]}], "nbformat": 4}
        with open(os.path.join(kernel_dir, f"{slug}.ipynb"), "w") as f:
            json.dump(payload, f)

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["content-type"], "application/x-ipynb+json")
        self.assertEqual(
            res.headers["content-disposition"],
            'attachment; filename="My_Model_v2.ipynb"',
        )
        self.assertEqual(json.loads(res.content), payload)

    def test_spec_notebook_fallback_when_no_disk_file(self):
        dep_id = "dep-nb-spec"
        spec_payload = {"cells": [{"cell_type": "markdown", "source": ["# Title\n"]}], "nbformat": 4}
        dep = self._deployment(dep_id, model_name="spec-model", notebook_id="")
        dep.workload_spec = {"notebook_json": spec_payload}
        # Regeneration unavailable -> raw spec is the last-resort recovery.
        self.orch.generator = None

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.headers["content-disposition"],
            'attachment; filename="spec-model.ipynb"',
        )
        self.assertEqual(json.loads(res.content), spec_payload)

    def test_regeneration_preferred_over_raw_spec_when_disk_absent(self):
        """The deployed form (regenerated) must win over the raw pre-transform spec."""
        dep_id = "dep-nb-regen"
        spec_payload = {"cells": [{"cell_type": "markdown", "source": ["# raw spec\n"]}], "nbformat": 4}
        regen_payload = {
            "cells": [
                {"cell_type": "code", "source": ["%%writefile config.py\n"]},
                {"cell_type": "markdown", "source": ["# deployed form\n"]},
            ],
            "nbformat": 4,
        }
        dep = self._deployment(dep_id, model_name="regen-model", notebook_id="")
        dep.workload_spec = {"notebook_json": spec_payload}

        gen = MagicMock()
        gen.generate.return_value = regen_payload
        self.orch.generator = gen

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.headers["content-disposition"],
            'attachment; filename="regen-model.ipynb"',
        )
        # The current deploy transform wins; the raw spec is NOT returned.
        self.assertEqual(json.loads(res.content), regen_payload)
        self.assertNotEqual(json.loads(res.content), spec_payload)
        gen.generate.assert_called_once()

    def test_regen_failure_falls_back_to_raw_spec(self):
        """When regeneration raises, the raw workload_spec notebook is recovered."""
        dep_id = "dep-nb-regen-fail"
        spec_payload = {"cells": [{"cell_type": "markdown", "source": ["# recovery\n"]}], "nbformat": 4}
        dep = self._deployment(dep_id, model_name="recover-model", notebook_id="")
        dep.workload_spec = {"notebook_json": spec_payload}

        gen = MagicMock()
        gen.generate.side_effect = RuntimeError("generator exploded")
        self.orch.generator = gen

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), spec_payload)

    def test_unknown_deployment_404(self):
        res = self.client.get("/api/deployments/dep-missing/notebook", headers=self.headers)
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.json()["detail"], "Deployment not found")

    def test_unavailable_notebook_404(self):
        dep_id = "dep-nb-none"
        dep = self._deployment(dep_id, model_name="no-spec", notebook_id="")
        dep.workload_spec = None
        # No generator and no config-backed regeneration available; the real
        # config is kept so auth still succeeds (only regeneration is disabled).
        self.orch.generator = None

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.json()["detail"], "Notebook file is not available for this deployment")


class TestNewRoutesRequireAuth(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch()
        self.orch.deployments["d1"] = DeploymentState(deployment_id="d1", account_id="acc")
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)

    def test_unauthorized_requests_return_401(self):
        cases = [
            ("get", "/api/deployments/d1/notebook", None),
            ("post", "/api/bulk-deployments", {"count": 1, "model_repo": "r/m", "model_file": "m.gguf"}),
            ("get", "/api/bulk-deployments/whatever", None),
            ("post", "/api/bulk-delete", {"deployment_ids": ["d1"]}),
        ]
        for method, path, body in cases:
            fn = getattr(self.client, method)
            res = fn(path) if body is None else fn(path, json=body)
            self.assertEqual(res.status_code, 401, f"{method.upper()} {path} should require auth")


class TestSingleDeployVisibilityRegression(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch(max_per_account=5)
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()
        self.orch.kaggle.upload_notebook = AsyncMock(return_value=("slug", "https://kaggle.com/slug"))
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())
        self.orch.kaggle.stop_notebook = AsyncMock()
        _add_account(self.orch, "acc-pub", quota=1000)

        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def test_omitted_is_public_honors_private_default(self):
        self.orch.runtime_settings.default_deployment_is_public = False
        res = self.client.post(
            "/api/deployments",
            headers=self.headers,
            json={
                "account_id": "acc-pub",
                "workload_type": "model",
                "model_repo": "r/m",
                "model_file": "m.gguf",
                "model_name": "m",
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["is_public"])
        self.assertFalse(self.orch.deployments[res.json()["deployment_id"]].is_public)

    def test_explicit_is_public_true_wins_over_private_default(self):
        self.orch.runtime_settings.default_deployment_is_public = False
        res = self.client.post(
            "/api/deployments",
            headers=self.headers,
            json={
                "account_id": "acc-pub",
                "workload_type": "model",
                "model_repo": "r/m",
                "model_file": "m.gguf",
                "model_name": "m",
                "is_public": True,
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["is_public"])

    def test_single_create_delete_list_unchanged(self):
        create_res = self.client.post(
            "/api/deployments",
            headers=self.headers,
            json={
                "account_id": "acc-pub",
                "workload_type": "model",
                "model_repo": "r/m",
                "model_file": "m.gguf",
                "model_name": "m",
            },
        )
        self.assertEqual(create_res.status_code, 200)
        dep_id = create_res.json()["deployment_id"]

        list_res = self.client.get("/api/deployments", headers=self.headers)
        self.assertEqual(list_res.status_code, 200)
        ids = {d["deployment_id"] for d in list_res.json()["deployments"]}
        self.assertIn(dep_id, ids)

        del_res = self.client.delete(f"/api/deployments/{dep_id}/delete", headers=self.headers)
        self.assertEqual(del_res.status_code, 200)
        self.assertNotIn(dep_id, self.orch.deployments)


class TestPerformanceAuditOptimizations(unittest.TestCase):
    """Verifies performance and architectural fixes from the performance audit:
    - Concurrent Kaggle API operations across distinct accounts (no global lock blocking network I/O).
    - Deploy path on account B is not blocked by in-flight status checks on account A.
    - Per-account lock acquire timeout raises typed KaggleAccountOperationError.
    - Account-specific Kaggle client caching and reuse without repeated module purging.
    - StateManager saves compact JSON atomically, and Orchestrator.save_state dirty-checks.
    - RedisStore pipelined batch writes (save_deployments_batch) and scan_iter/mget reads.
    - WebSocketManager broadcast single JSON serialization with concurrent send_text.
    - O(1) indexed account deployments lookups.
    - HuggingFaceService bounded LRU cache with eviction.
    """

    def test_concurrent_kaggle_api_across_accounts(self):
        """Operations on different Kaggle accounts execute concurrently in parallel threads."""
        from Orchestrator.kaggle_auth import KaggleService
        import threading
        service = KaggleService()
        acc1 = AccountState(username="acc-1", kaggle_api_token="KGAT_tok1")
        acc2 = AccountState(username="acc-2", kaggle_api_token="KGAT_tok2")

        acc1_entered = threading.Event()
        acc2_entered = threading.Event()
        acc1_can_exit = threading.Event()

        def _worker1():
            with service._authenticated_api(acc1) as api:
                acc1_entered.set()
                acc2_entered.wait(timeout=5.0)
                acc1_can_exit.wait(timeout=5.0)

        def _worker2():
            acc1_entered.wait(timeout=5.0)
            # Must be able to enter while worker 1 is still inside _authenticated_api
            with service._authenticated_api(acc2) as api:
                acc2_entered.set()

        t1 = threading.Thread(target=_worker1)
        t2 = threading.Thread(target=_worker2)
        t1.start()
        t2.start()

        # Both must have entered their respective authenticated contexts simultaneously
        acc2_entered.wait(timeout=5.0)
        self.assertTrue(acc1_entered.is_set())
        self.assertTrue(acc2_entered.is_set())

        acc1_can_exit.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())

    def test_deploy_not_blocked_by_status_polling_on_other_account(self):
        """A deployment upload on acc-2 proceeds concurrently without waiting for polling on acc-1."""
        from Orchestrator.kaggle_auth import KaggleService
        import threading
        service = KaggleService()
        acc1 = AccountState(username="acc-poll", kaggle_api_token="KGAT_tok1")
        acc2 = AccountState(username="acc-deploy", kaggle_api_token="KGAT_tok2")

        polling_active = threading.Event()
        deploy_finished = threading.Event()
        release_poll = threading.Event()

        def _status_poll():
            with service._authenticated_api(acc1) as api:
                polling_active.set()
                release_poll.wait(timeout=5.0)

        def _deploy_upload():
            polling_active.wait(timeout=5.0)
            with service._authenticated_api(acc2) as api:
                deploy_finished.set()

        t_poll = threading.Thread(target=_status_poll)
        t_deploy = threading.Thread(target=_deploy_upload)
        t_poll.start()
        t_deploy.start()

        # Deploy finishes even while poll is still holding acc1's context
        deploy_finished.wait(timeout=5.0)
        self.assertTrue(deploy_finished.is_set())

        release_poll.set()
        t_poll.join(timeout=5.0)
        t_deploy.join(timeout=5.0)

    def test_account_lock_timeout_raises_typed_error(self):
        """When an account lock cannot be acquired within timeout, raises KaggleAccountOperationError."""
        from Orchestrator.kaggle_auth import KaggleService
        service = KaggleService()
        acc = AccountState(username="acc-timeout", kaggle_api_token="KGAT_tok")

        mock_lock = MagicMock()
        mock_lock.acquire.return_value = False
        with patch.object(service, "_get_account_lock", return_value=mock_lock):
            with self.assertRaises(KaggleAccountOperationError) as ctx:
                with service._authenticated_api(acc):
                    pass
            self.assertEqual(ctx.exception.account_id, "acc-timeout")
            self.assertIn("timed out", str(ctx.exception).lower())

    def test_client_caching_and_reuse_per_account(self):
        """KaggleApi instances are cached and reused per account, refreshing when token changes."""
        from Orchestrator.kaggle_auth import KaggleService
        service = KaggleService()
        acc = AccountState(username="acc-cache", kaggle_api_token="KGAT_tok1")

        with service._authenticated_api(acc) as api1:
            pass
        with service._authenticated_api(acc) as api2:
            pass

        self.assertIs(api1, api2)

        # Updating token constructs a new client with the updated token
        acc.kaggle_api_token = "KGAT_tok2"
        with service._authenticated_api(acc) as api3:
            pass

        self.assertIsNot(api1, api3)
        self.assertEqual(api3.config_values[api3.CONFIG_NAME_TOKEN], "KGAT_tok2")

    def test_state_persistence_dirty_check_and_compact_json(self):
        """save_state skips write when clean (_dirty=False) and saves compact JSON without indent."""
        from Orchestrator.state import StateManager
        orch = Orchestrator()
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "state.json")
            orch.state = StateManager(state_file)
            orch._dirty = False

            with patch.object(orch.state, "save") as mock_save:
                orch.save_state(force=False)
                mock_save.assert_not_called()

            # When marked dirty, it saves and resets _dirty
            orch._dirty = True
            orch.save_state(force=False)
            self.assertFalse(orch._dirty)
            self.assertTrue(os.path.exists(state_file))

            with open(state_file, "r") as f:
                content = f.read()
            # Compact serialization: no trailing whitespace or newline indentation per key
            self.assertNotIn("  ", content)

    def test_redis_batch_save_pipelining(self):
        """RedisStore.save_deployments_batch uses un-transacted pipeline for batch write."""
        fake_redis = MagicMock()
        fake_pipe = MagicMock()
        fake_redis.pipeline.return_value = fake_pipe

        from Orchestrator.state import RedisStore
        store = RedisStore()
        store._client = fake_redis
        store._disabled = False

        deployments = {
            "d1": {"deployment_id": "d1", "status": "running"},
            "d2": {"deployment_id": "d2", "status": "idle"},
        }
        res = store.save_deployments_batch(deployments, ttl=3600)
        self.assertTrue(res)
        fake_redis.pipeline.assert_called_once_with(transaction=False)
        self.assertEqual(fake_pipe.set.call_count, 2)
        fake_pipe.execute.assert_called_once()

    def test_redis_load_all_deployments_scan_iter_and_mget(self):
        """RedisStore.load_all_deployments uses scan_iter and mget in a single batch fetch."""
        fake_redis = MagicMock()
        fake_redis.scan_iter.return_value = ["orch:dep:d1", "orch:dep:d2"]
        fake_redis.mget.return_value = [
            '{"deployment_id": "d1", "status": "running"}',
            '{"deployment_id": "d2", "status": "completed"}',
        ]

        from Orchestrator.state import RedisStore
        store = RedisStore()
        store._client = fake_redis
        store._disabled = False

        deployments = store.load_all_deployments()
        self.assertEqual(set(deployments.keys()), {"d1", "d2"})
        self.assertEqual(deployments["d1"]["status"], "running")
        fake_redis.mget.assert_called_once_with(["orch:dep:d1", "orch:dep:d2"])

    def test_websocket_broadcast_concurrent_fanout(self):
        """WebSocket broadcast pre-serializes once and sends to clients concurrently."""
        from Orchestrator.worker_pool import WebSocketManager
        mgr = WebSocketManager()
        c1 = MagicMock()
        c2 = MagicMock()
        c1.send_text = AsyncMock()
        c2.send_text = AsyncMock()
        mgr.clients = {c1, c2}

        payload = {"event": "test_event", "value": 42}
        asyncio.run(mgr.broadcast(payload))

        expected_text = json.dumps(payload, default=str)
        c1.send_text.assert_called_once_with(expected_text)
        c2.send_text.assert_called_once_with(expected_text)

    def test_indexed_active_deployments_for_account(self):
        """Active deployments lookup uses in-memory index for fast O(1) query."""
        orch = Orchestrator()
        d1 = DeploymentState(deployment_id="d1", account_id="acc-x", notebook_status="running")
        d2 = DeploymentState(deployment_id="d2", account_id="acc-y", notebook_status="running")
        d3 = DeploymentState(deployment_id="d3", account_id="acc-x", notebook_status="completed")

        orch.deployments["d1"] = d1
        orch._index_deployment(d1)
        orch.deployments["d2"] = d2
        orch._index_deployment(d2)
        orch.deployments["d3"] = d3
        orch._index_deployment(d3)

        active_x = orch.active_deployments_for_account("acc-x")
        self.assertEqual([d.deployment_id for d in active_x], ["d1"])

        active_y = orch.active_deployments_for_account("acc-y")
        self.assertEqual([d.deployment_id for d in active_y], ["d2"])

        orch._remove_deployment_record("d1")
        self.assertEqual(orch.active_deployments_for_account("acc-x"), [])

    def test_huggingface_service_lru_cache_bounds(self):
        """HuggingFaceService bounds cache entries and evicts oldest items."""
        from Orchestrator.deployment import HuggingFaceService
        hf = HuggingFaceService(max_cache_size=3)
        now = time.time()
        hf._cache["repo1"] = (["f1.gguf"], now)
        hf._cache["repo2"] = (["f2.gguf"], now)
        hf._cache["repo3"] = (["f3.gguf"], now)
        hf._cache["repo4"] = (["f4.gguf"], now)
        hf._prune_cache()

        self.assertNotIn("repo1", hf._cache)
        self.assertEqual(len(hf._cache), 3)
        self.assertIn("repo4", hf._cache)

    def test_explicit_mutations_survive_reload_without_status_poll(self):
        """Rotation state, lock toggle, settings update, and deletion persist unconditionally."""
        from Orchestrator.state import StateManager
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "state.json")
            orch = Orchestrator()
            orch.state = StateManager(state_file)

            # 1. Lock toggle
            d1 = DeploymentState(deployment_id="dep-lock", account_id="acc-1", notebook_status="running", kill_locked=False)
            orch.deployments["dep-lock"] = d1
            orch._index_deployment(d1)
            orch._dirty = False  # Ensure we test that the mutator forces/marks save

            # Simulate toggle_deployment_lock
            d1.kill_locked = True
            orch.save_state()  # default force=True

            reloaded = Orchestrator()
            reloaded.state = StateManager(state_file)
            _, deps, _ = reloaded.state.load()
            self.assertTrue(deps["dep-lock"].kill_locked)

            # 2. Rotation transition
            d1.rotation_status = "rotating"
            d1.rotation_parent_id = "parent-123"
            orch.save_state()

            reloaded = Orchestrator()
            reloaded.state = StateManager(state_file)
            _, deps, _ = reloaded.state.load()
            self.assertEqual(deps["dep-lock"].rotation_status, "rotating")
            self.assertEqual(deps["dep-lock"].rotation_parent_id, "parent-123")

            # 3. Settings update
            orch.runtime_settings.session_limit_hours = 8.5
            orch.save_state()

            reloaded = Orchestrator()
            reloaded.state = StateManager(state_file)
            _, _, settings = reloaded.state.load()
            self.assertEqual(settings.get("runtime_settings", {}).get("session_limit_hours"), 8.5)

            # 4. Deletion
            orch._remove_deployment_record("dep-lock")
            orch.save_state()

            reloaded = Orchestrator()
            reloaded.state = StateManager(state_file)
            _, deps, _ = reloaded.state.load()
            self.assertNotIn("dep-lock", deps)

    def test_state_manager_concurrent_saves_use_unique_temp_files(self):
        """Concurrent StateManager saves use unique temp files and write atomically under lock."""
        from Orchestrator.state import StateManager
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "state.json")
            mgr = StateManager(state_file)

            temp_files_seen = set()
            orig_replace = os.replace

            def _tracking_replace(src, dst):
                temp_files_seen.add(src)
                orig_replace(src, dst)

            import threading
            with patch("Orchestrator.state.os.replace", side_effect=_tracking_replace):
                threads = []
                for i in range(5):
                    d = {"dep": DeploymentState(deployment_id=f"d{i}", account_id=f"acc{i}")}
                    t = threading.Thread(target=mgr.save, args=({}, d))
                    threads.append(t)
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)

            # All 5 concurrent saves used distinct temp paths
            self.assertEqual(len(temp_files_seen), 5)
            # The final file is valid JSON
            with open(state_file, "r") as f:
                loaded = json.load(f)
            self.assertIn("deployments", loaded)

    def test_reconciliation_probes_discovered_notebook_status(self):
        """Reconciliation always probes live Kaggle status and creates deployment record."""
        orch = Orchestrator()
        acc = AccountState(username="acc-rec", kaggle_api_token="KGAT_tok")
        orch.accounts["acc-rec"] = acc

        from Orchestrator.config import NOTEBOOK_SLUG_PREFIX
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-opt"
        discovered_nb = {
            "slug": slug,
            "last_run_time": time.time(),
        }

        orch.kaggle.list_notebooks = AsyncMock(return_value=[discovered_nb])
        orch.kaggle.get_notebook_status = AsyncMock(return_value="running")

        asyncio.run(orch._reconcile_account_deployment(acc))

        orch.kaggle.get_notebook_status.assert_called_once()
        self.assertIn("dep-opt", orch.deployments)
        self.assertEqual(orch.deployments["dep-opt"].notebook_status, "running")

    def test_out_of_order_saves_prevented_by_monotonic_revision(self):
        """Older revision write cannot overwrite newer revision write even if executed out of order."""
        from Orchestrator.state import StateManager
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "state.json")
            mgr = StateManager(state_file)

            data_rev1 = {"accounts": {}, "deployments": {"d1": {"status": "old_rev1"}}, "settings": {}}
            data_rev2 = {"accounts": {}, "deployments": {"d1": {"status": "new_rev2"}}, "settings": {}}

            # rev 2 arrives and writes first
            success2 = mgr.save_data(data_rev2["accounts"], data_rev2["deployments"], revision=2)
            self.assertTrue(success2)

            # rev 1 arrives late (simulating out-of-order threadpool execution)
            success1 = mgr.save_data(data_rev1["accounts"], data_rev1["deployments"], revision=1)
            # Must be dropped (not overwrite rev 2)
            self.assertFalse(success1)

            # Verify that rev 2 state survives on disk
            with open(state_file, "r") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["deployments"]["d1"]["status"], "new_rev2")

    def test_account_deletion_cleans_deployment_index(self):
        """Deleting an account removes its key from _account_deployments index."""
        orch = Orchestrator()
        acc = AccountState(username="acc-delete-idx", kaggle_api_token="KGAT_tok")
        orch.accounts["acc-delete-idx"] = acc
        orch._account_deployments["acc-delete-idx"] = set()

        # Add a stopped deployment
        d = DeploymentState(deployment_id="d-term", account_id="acc-delete-idx", notebook_status="stopped")
        orch.deployments["d-term"] = d
        orch._index_deployment(d)
        self.assertIn("acc-delete-idx", orch._account_deployments)

        # Delete account
        asyncio.run(orch.delete_account("acc-delete-idx"))
        self.assertNotIn("acc-delete-idx", orch.accounts)
        self.assertNotIn("acc-delete-idx", orch._account_deployments)

    def test_detached_snapshot_serialization_preserves_workload_spec(self):
        """Detached snapshot round-trips complex workload_spec and nested config exactly."""
        from Orchestrator.state import StateManager
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "state.json")
            orch = Orchestrator()
            orch.state = StateManager(state_file)

            spec = {
                "notebook_json": {"cells": [{"cell_type": "code", "source": ["print(1)"]}], "nbformat": 4},
                "nested_config": {"threads": 4, "spec_type": "draft-mtp", "features": [1, 2, 3]},
            }
            d = DeploymentState(
                deployment_id="dep-spec",
                account_id="acc-spec",
                notebook_status="running",
                workload_type="notebook",
                workload_spec=spec,
                config={"llama_cpp": {"context_size": 4096}},
            )
            orch.deployments["dep-spec"] = d
            orch._index_deployment(d)

            orch.save_state()

            reloaded = Orchestrator()
            reloaded.state = StateManager(state_file)
            _, deps, _ = reloaded.state.load()
            self.assertIn("dep-spec", deps)
            loaded_dep = deps["dep-spec"]
            self.assertEqual(loaded_dep.workload_spec, spec)
            self.assertEqual(loaded_dep.config, {"llama_cpp": {"context_size": 4096}})

    def test_same_account_deploy_lock_timeout_returns_503(self):
        """When an account lock wait times out, deploy route returns HTTP 503 with Retry-After header."""
        orch = _seed_orch(max_per_account=5)
        _add_account(orch, "acc-busy", quota=100)
        orch.generator = MagicMock()
        orch.generator.generate.return_value = {"cells": []}

        # Simulate lock timeout during upload_notebook
        orch.kaggle.upload_notebook = AsyncMock(
            side_effect=KaggleAccountOperationError(
                "Operation timed out waiting for account lock for acc-busy",
                account_id="acc-busy"
            )
        )

        app = create_app(orch)
        client = TestClient(app)
        headers = {"Authorization": f"Bearer {SECRET}"}

        res = client.post(
            "/api/deployments",
            headers=headers,
            json={
                "account_id": "acc-busy",
                "workload_type": "model",
                "model_repo": "r/m",
                "model_file": "m.gguf",
                "model_name": "m",
            },
        )
        self.assertEqual(res.status_code, 503)
        self.assertEqual(res.headers.get("retry-after"), "5")
        self.assertIn("temporarily busy", res.json()["detail"])


if __name__ == "__main__":
    unittest.main()
