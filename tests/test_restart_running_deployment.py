"""
tests/test_restart_running_deployment.py
================================================================================
"Restart now" for a CURRENTLY RUNNING deployment.

Requirement: a deployment that is currently running must be restartable in place
so that its Kaggle session clock — and therefore the 12h session limit window —
genuinely starts over.

The kernel slug is deterministic (``orchestrated-inference-<deployment_id>``),
so a bare re-push would leave the previous session (and its worker) alive next to
the new one; both would share the same WORKER_ID
(``<account>-<deployment_id>``) and fight over the proxy WebSocket while doubling
GPU usage. Therefore ``_restart_deployment_in_place`` must:

  1. STOP the live Kaggle session first (``kaggle.stop_notebook``), and only
     then re-push the same slug (``kaggle.upload_notebook``);
  2. abort with a 502 — pushing nothing and mutating nothing — when the live
     session cannot be stopped;
  3. preserve the deployment identity (id / worker id / account / slug);
  4. reset the session clock (``started_at``) so the age-based cleanup does not
     immediately reap the freshly restarted deployment.

The terminal-state restart path (persistent auto-restart watchdog) is unchanged
and already covered by ``tests/test_persistent_auto_restart.py``; the watchdog
only ever restarts terminal deployments, so it never performs the stop.
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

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
)
from Orchestrator.state import StateManager
from Orchestrator.worker_pool import Orchestrator


class _BaseRunningRestartTest(unittest.TestCase):
    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="sec",
            orchestrator_api_shared_secret="sec",
            inference_client_file="/tmp/dummy.py",
        )
        self.orch.runtime_settings.max_deployments_per_account = 5
        self.orch.runtime_settings.max_deployment_age_hours = 12.0
        # A pinned llama-server SHA is required before a model restart.
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.orch.config.llama_server_binary_sha256 = "a" * 64
        self._tmpdir = tempfile.TemporaryDirectory()
        self.orch.state = StateManager(os.path.join(self._tmpdir.name, "state.json"))
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": [], "metadata": {}}

        # Ordered record of the Kaggle side effects so the stop-before-push
        # ordering can be asserted directly (not inferred).
        self.calls = []

        async def _stop_notebook(deployment, account=None):
            self.calls.append(("stop_notebook", deployment.deployment_id))

        async def _upload_notebook(account, notebook_json, deployment, config):
            self.calls.append(("upload_notebook", deployment.deployment_id))
            # The slug is deterministic: the re-push recreates the same kernel.
            return (deployment.notebook_id, deployment.notebook_url)

        self.orch.kaggle.stop_notebook = AsyncMock(side_effect=_stop_notebook)
        self.orch.kaggle.upload_notebook = AsyncMock(side_effect=_upload_notebook)
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())
        self.orch.websocket.broadcast = AsyncMock()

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
            model_repo=kwargs.pop("model_repo", "r/r"),
            model_file=kwargs.pop("model_file", "m.gguf"),
            notebook_id=f"{NOTEBOOK_SLUG_PREFIX}{dep_id}",
            notebook_url=f"https://kaggle.com/code/{account_id}/{NOTEBOOK_SLUG_PREFIX}{dep_id}",
            notebook_status=status,
            worker_id=f"{account_id}-{dep_id}",
            created_at=kwargs.pop("created_at", time.time()),
            started_at=kwargs.pop("started_at", None),
            **kwargs,
        )
        self.orch.deployments[dep_id] = dep
        self.orch._index_deployment(dep)
        return dep


# --------------------------------------------------------------------------- #
# 1. Happy path: a RUNNING deployment is stopped, then re-pushed in place.
# --------------------------------------------------------------------------- #

class TestRunningRestartHappyPath(_BaseRunningRestartTest):
    def test_running_restart_stops_then_repushes_the_same_slug(self):
        self._account()
        dep = self._deployment("dep-live", status="running", started_at=time.time() - 13 * 3600)
        original_notebook_id = dep.notebook_id
        original_notebook_url = dep.notebook_url

        asyncio.run(self.orch.restart_deployment("dep-live", clear_user_stop=True))

        # The live session was ended exactly once, and BEFORE the re-push.
        self.orch.kaggle.stop_notebook.assert_awaited_once()
        self.orch.kaggle.upload_notebook.assert_awaited_once()
        self.assertEqual(
            self.calls,
            [("stop_notebook", "dep-live"), ("upload_notebook", "dep-live")],
        )

        # Identity is preserved: same deployment id / worker id / account / slug.
        self.assertEqual(dep.deployment_id, "dep-live")
        self.assertEqual(dep.worker_id, "acc-1-dep-live")
        self.assertEqual(dep.account_id, "acc-1")
        self.assertEqual(dep.notebook_id, original_notebook_id)
        self.assertEqual(dep.notebook_url, original_notebook_url)
        self.assertEqual(dep.worker_id, "acc-1-dep-live")

        # A fresh run is queued; nothing latched from the restart itself.
        self.assertEqual(dep.notebook_status, "created")
        self.assertIsNone(dep.error_message)
        self.assertTrue(dep.started_at is not None)


# --------------------------------------------------------------------------- #
# 2. The core requirement: the 12h session clock really restarts.
# --------------------------------------------------------------------------- #

class TestRunningRestartResetsSessionClock(_BaseRunningRestartTest):
    def test_13h_old_running_deployment_is_expired_by_cleanup(self):
        """Baseline: without a restart, the age limit reaps the session."""
        self._account()
        old = time.time() - 13 * 3600
        dep = self._deployment("dep-old", status="running", started_at=old, created_at=old)

        asyncio.run(self.orch._cleanup_expired_deployments())

        # Expired -> stopped (record retained for history).
        self.assertEqual(dep.notebook_status, "stopped")
        self.orch.kaggle.stop_notebook.assert_awaited_once()

    def test_restart_resets_the_session_clock_despite_a_stale_last_run_time(self):
        self._account()
        old = time.time() - 13 * 3600
        dep = self._deployment("dep-live", status="running", started_at=old, created_at=old)
        # Kaggle can still report the PREVIOUS run's timestamp right after a push.
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time() - 3600)

        before = time.time()
        asyncio.run(self.orch.restart_deployment("dep-live", clear_user_stop=True))

        # The session clock advanced to (approximately) now, not the stale value.
        self.assertGreaterEqual(dep.started_at, before)
        self.assertGreater(dep.started_at, old)

        # ...so the 12h window has genuinely restarted: cleanup keeps it.
        asyncio.run(self.orch._cleanup_expired_deployments())
        self.assertIn("dep-live", self.orch.deployments)
        self.assertEqual(dep.notebook_status, "created")
        # Only the restart's own stop was observed (no cleanup stop afterwards).
        self.assertEqual(
            [c for c in self.calls if c[0] == "stop_notebook"],
            [("stop_notebook", "dep-live")],
        )


# --------------------------------------------------------------------------- #
# 3. Concurrency: the in-flight claim is respected.
# --------------------------------------------------------------------------- #

class TestRunningRestartConflict(_BaseRunningRestartTest):
    def test_concurrent_restart_is_rejected_and_claim_preserved(self):
        self._account()
        self._deployment("dep-busy", status="running", started_at=time.time())
        self.orch._restarting_deployment_ids.add("dep-busy")

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("dep-busy"))

        self.assertEqual(ctx.exception.status_code, 409)
        self.orch.kaggle.stop_notebook.assert_not_awaited()
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        # The in-flight owner's claim is preserved (not released by the loser).
        self.assertIn("dep-busy", self.orch._restarting_deployment_ids)
        self.orch._restarting_deployment_ids.discard("dep-busy")


# --------------------------------------------------------------------------- #
# 4. A failed stop aborts the restart and leaves the deployment untouched.
# --------------------------------------------------------------------------- #

class TestRunningRestartStopFailure(_BaseRunningRestartTest):
    def test_failed_stop_aborts_with_502_and_never_pushes(self):
        self._account()
        started = time.time() - 600
        dep = self._deployment(
            "dep-live", status="running", started_at=started, user_stopped=False,
        )

        async def _stop_fails(deployment, account=None):
            raise RuntimeError("kaggle delete rejected the request")

        self.orch.kaggle.stop_notebook = AsyncMock(side_effect=_stop_fails)

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("dep-live"))

        self.assertEqual(ctx.exception.status_code, 502)
        detail = ctx.exception.detail
        self.assertIn("dep-live", detail)
        self.assertIn(dep.notebook_id, detail)
        self.assertIn("kaggle delete rejected the request", detail)
        self.assertIn("untouched", detail.lower())

        # Nothing was pushed, and the record is exactly as it was.
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        self.assertEqual(dep.notebook_status, "running")
        self.assertEqual(dep.started_at, started)
        self.assertFalse(dep.user_stopped)
        # A failed restart is not a user stop and not a UI stop.
        self.assertNotEqual(dep.notebook_status, "stopped")
        # The claim is released so the operator can retry.
        self.assertNotIn("dep-live", self.orch._restarting_deployment_ids)


# --------------------------------------------------------------------------- #
# 5. A generation failure aborts BEFORE the live session is stopped.
# --------------------------------------------------------------------------- #

class TestRunningRestartGenerationFailure(_BaseRunningRestartTest):
    """The notebook is generated up-front, so a broken generator cannot kill a
    running deployment.

    If ``generator.generate`` raised after the live session had already been
    stopped, nothing would be re-pushed and the deployment would be left dead.
    Generating first means a generation failure aborts the restart while the
    running session keeps serving: nothing is stopped and nothing is pushed.
    """

    def test_generate_failure_does_not_stop_or_push(self):
        self._account()
        started = time.time() - 600
        dep = self._deployment("dep-live", status="running", started_at=started)
        self.orch.generator.generate = MagicMock(side_effect=RuntimeError("generate boom"))

        with self.assertRaises(RuntimeError):
            asyncio.run(self.orch.restart_deployment("dep-live"))

        # The live session was never torn down and nothing was re-pushed.
        self.orch.kaggle.stop_notebook.assert_not_awaited()
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        # The deployment is left exactly as it was.
        self.assertEqual(dep.notebook_status, "running")
        self.assertEqual(dep.started_at, started)


# --------------------------------------------------------------------------- #
# 6. The pin gate still runs BEFORE the live session is torn down.
# --------------------------------------------------------------------------- #

class TestRunningRestartPinGate(_BaseRunningRestartTest):
    def test_missing_pin_never_stops_the_live_session(self):
        self._account()
        self.orch.runtime_settings.llama_server_binary_sha256 = ""
        self.orch.config.llama_server_binary_sha256 = ""
        dep = self._deployment("dep-live", status="running", started_at=time.time())

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("dep-live"))

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("llama-server binary SHA256 is not set", ctx.exception.detail)
        # The live session must NOT be torn down for a restart that cannot finish.
        self.orch.kaggle.stop_notebook.assert_not_awaited()
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        self.assertEqual(dep.notebook_status, "running")


# --------------------------------------------------------------------------- #
# 7. Endpoint level: POST /api/deployments/{id}/restart on a running deployment.
# --------------------------------------------------------------------------- #

class TestRunningRestartEndpoint(_BaseRunningRestartTest):
    def _client(self):
        from fastapi.testclient import TestClient
        from Orchestrator.server import create_app, set_orchestrator

        self.orch.config.orchestrator_api_shared_secret = "secret"
        set_orchestrator(self.orch)
        return TestClient(create_app(self.orch))

    def test_restart_running_deployment_endpoint(self):
        self._account()
        dep = self._deployment("dep-http-live", status="running", started_at=time.time() - 13 * 3600)
        client = self._client()

        res = client.post(
            "/api/deployments/dep-http-live/restart",
            headers={"Authorization": "Bearer secret"},
        )

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "restarted")
        self.assertEqual(body["deployment_id"], "dep-http-live")
        self.assertEqual(body["worker_id"], "acc-1-dep-http-live")
        self.assertEqual(body["account_id"], "acc-1")
        self.assertEqual(dep.notebook_status, "created")
        self.orch.kaggle.stop_notebook.assert_awaited_once()
        self.orch.kaggle.upload_notebook.assert_awaited_once()

    def test_concurrent_restart_endpoint_returns_409(self):
        self._account()
        self._deployment("dep-http-busy", status="running", started_at=time.time())
        self.orch._restarting_deployment_ids.add("dep-http-busy")
        client = self._client()

        try:
            res = client.post(
                "/api/deployments/dep-http-busy/restart",
                headers={"Authorization": "Bearer secret"},
            )
            self.assertEqual(res.status_code, 409)
            self.orch.kaggle.stop_notebook.assert_not_awaited()
            self.orch.kaggle.upload_notebook.assert_not_awaited()
        finally:
            self.orch._restarting_deployment_ids.discard("dep-http-busy")


# --------------------------------------------------------------------------- #
# 8. Dashboard surface: the "Restart now" affordance is wired up.
# --------------------------------------------------------------------------- #

class TestDashboardRestartNowSurface(unittest.TestCase):
    def _src(self) -> str:
        path = os.path.join(
            os.path.dirname(__file__), "..", "Orchestrator", "ui", "artifacts",
            "dashboard", "src", "components", "DeploymentsTab.tsx",
        )
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def test_restart_now_button_and_confirm_dialog_exist(self):
        src = self._src()
        self.assertIn("button-restart-now-", src)
        self.assertIn("button-confirm-restart-now", src)
        self.assertIn("Restart now", src)
        # The confirmation must name the operator-visible consequences.
        lowered = " ".join(src.lower().split())
        self.assertIn("session limit window starts over", lowered)
        self.assertIn("in-flight client requests", lowered)


if __name__ == "__main__":
    unittest.main()