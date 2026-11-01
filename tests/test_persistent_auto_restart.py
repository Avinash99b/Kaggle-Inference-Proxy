"""
tests/test_persistent_auto_restart.py
================================================================================
Regression suite for the persistent-deployment never-stay-down guarantee.

Core rule: as long as a persistent deployment exists in the orchestrator it must
keep running. Any terminal state it reaches — stopped, completed, cancelled,
errored, or anything else — is repaired by re-pushing the SAME kernel in place
(same deployment id / worker id / account).

The eligible terminal-status set is explicit (not implicit): a persistent
deployment is eligible exactly when ``is_terminal_deployment_status(status)`` is
true — "stopped", "completed", "complete", "error" and every cancel-family
status — and ``user_stopped`` is false. See
``PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES``.

The only two exceptions are:

1. the user stopped it from the orchestrator UI (``user_stopped`` latch), and
2. the record was deleted (``purge_deployment`` removes it, so there is nothing
   left to restart).

Rotation-managed sessions are handled by the rotation coordinator, never by the
watchdog, so the two can never race into duplicate sessions. Rotation itself
refuses to rotate/promote a parent that has no rebuildable workload definition,
because its replacement would be a canonical persistent record the watchdog must
abandon.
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
    TERMINAL_DEPLOYMENT_STATUSES,
    is_terminal_deployment_status,
)
from Orchestrator.rotation import SessionLifetimeCalculator, workload_is_rebuildable
from Orchestrator.state import StateManager
from Orchestrator.worker_pool import (
    PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES,
    PERSISTENT_RESTART_HEALTHY_WINDOW_SECONDS,
    PERSISTENT_RESTART_UNREBUILDABLE_REASON,
    Orchestrator,
)


class _BaseAutoRestartTest(unittest.TestCase):
    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="sec",
            orchestrator_api_shared_secret="sec",
            inference_client_file="/tmp/dummy.py",
        )
        self.orch.runtime_settings.max_deployments_per_account = 5
        # A pinned llama-server SHA is required before a model restart.
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.orch.config.llama_server_binary_sha256 = "a" * 64
        self._tmpdir = tempfile.TemporaryDirectory()
        self.orch.state = StateManager(os.path.join(self._tmpdir.name, "state.json"))
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": [], "metadata": {}}
        self.orch.kaggle.upload_notebook = AsyncMock(
            return_value=("slug", "https://kaggle.com/code/u/slug")
        )
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())
        self.orch.kaggle.stop_notebook = AsyncMock()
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

    def _run_watchdog(self):
        asyncio.run(self.orch._auto_restart_persistent_deployments())


# --------------------------------------------------------------------------- #
# 1. The core guarantee: persistent deployments are always brought back up.
# --------------------------------------------------------------------------- #

class TestPersistentAlwaysRestarted(_BaseAutoRestartTest):
    def test_stopped_persistent_is_restarted_in_place(self):
        self._account()
        dep = self._deployment("dep-p", status="stopped", is_persistent=True)

        self._run_watchdog()

        # Kernel was re-pushed on the same slug...
        self.orch.kaggle.upload_notebook.assert_awaited_once()
        pushed_dep = self.orch.kaggle.upload_notebook.await_args.args[2]
        self.assertIs(pushed_dep, dep)
        # ...and the record identity is preserved.
        self.assertEqual(dep.deployment_id, "dep-p")
        self.assertEqual(dep.worker_id, "acc-1-dep-p")
        self.assertEqual(dep.account_id, "acc-1")
        self.assertFalse(dep.user_stopped)
        self.assertEqual(dep.notebook_status, "created")
        self.assertEqual(dep.auto_restart_count, 1)
        self.assertIsNotNone(dep.auto_restart_last_at)
        # The attempt is counted; health has not been observed yet, so the
        # failure streak is 1 (this becomes the minimum re-push interval).
        self.assertEqual(dep.auto_restart_failures, 1)
        self.assertIsNone(dep.auto_restart_last_error)

    def test_every_terminal_status_is_repaired(self):
        self._account()
        # Terminal statuses as they are actually stored (already canonicalised by
        # the persistence/poll paths) plus raw cancel-family spellings, which
        # ``is_active_deployment_status`` also treats as terminal.
        statuses = ["stopped", "completed", "error", "cancelled", "CANCEL_ACKNOWLEDGED"]
        for i, status in enumerate(statuses):
            self._deployment(f"dep-{i}", status=status, is_persistent=True)

        self._run_watchdog()

        self.assertEqual(self.orch.kaggle.upload_notebook.await_count, len(statuses))
        for i in range(len(statuses)):
            self.assertEqual(self.orch.deployments[f"dep-{i}"].notebook_status, "created")

    def test_completed_and_complete_are_respawned(self):
        """Regression: a persistent deployment that reaches ``completed`` (or the
        raw Kaggle ``complete``) must be brought back in place — this is exactly
        the production failure where a rotation-promoted replacement sat at
        ``completed`` and was never respawned."""
        self._account()
        a = self._deployment("dep-completed", status="completed", is_persistent=True)
        b = self._deployment("dep-complete", status="complete", is_persistent=True)

        self._run_watchdog()

        self.assertEqual(self.orch.kaggle.upload_notebook.await_count, 2)
        self.assertEqual(a.notebook_status, "created")
        self.assertEqual(b.notebook_status, "created")
        self.assertEqual(a.auto_restart_count, 1)
        self.assertEqual(b.auto_restart_count, 1)

    def test_unrecognised_status_is_left_alone(self):
        """A brand-new/unknown Kaggle state is *not* assumed dead.

        ``is_active_deployment_status`` treats an unrecognised status as active
        (it may well still be a live worker), so the watchdog deliberately does
        not restart it — blindly re-pushing a healthy kernel would be worse than
        waiting for the next poll to disambiguate.
        """
        self._account()
        self._deployment("dep-weird", status="some_new_kaggle_state", is_persistent=True)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_running_persistent_is_untouched(self):
        self._account()
        self._deployment("dep-live", status="running", is_persistent=True)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_non_persistent_terminal_is_not_restarted(self):
        self._account()
        self._deployment("dep-plain", status="stopped", is_persistent=False)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_restart_resets_session_and_rotation_bookkeeping(self):
        self._account()
        dep = self._deployment(
            "dep-p", status="error", is_persistent=True,
            rotation_status="failed", rotation_attempt=3,
            rotation_target_id="dep-other", rotation_started_at=123.0,
            draining_since=456.0, failed_account_ids=["acc-x"],
        )
        before = time.time()
        self._run_watchdog()

        self.assertEqual(dep.rotation_status, "none")
        self.assertEqual(dep.rotation_attempt, 0)
        self.assertIsNone(dep.rotation_target_id)
        self.assertIsNone(dep.rotation_started_at)
        self.assertIsNone(dep.draining_since)
        self.assertEqual(dep.failed_account_ids, [])
        self.assertIsNone(dep.error_message)
        self.assertIsNotNone(dep.started_at)
        self.assertGreaterEqual(dep.started_at, before - 1)

    def test_unrebuildable_reconstructed_record_is_skipped(self):
        self._account()
        # A record recovered from Kaggle alone has no real workload definition.
        self._deployment(
            "dep-unknown", status="completed", is_persistent=True,
            model_repo="unknown", model_file="unknown",
        )
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()


# --------------------------------------------------------------------------- #
# 2. Exception 1: the user stopped it from the UI.
# --------------------------------------------------------------------------- #

class TestUserStopSuppressesRestart(_BaseAutoRestartTest):
    def test_user_stopped_persistent_stays_down(self):
        self._account()
        dep = self._deployment("dep-p", status="stopped", is_persistent=True, user_stopped=True)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        self.assertEqual(dep.notebook_status, "stopped")

    def test_user_stopped_completed_is_never_respawned(self):
        self._account()
        dep = self._deployment(
            "dep-usc", status="completed", is_persistent=True, user_stopped=True
        )
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        # A user stop is honoured silently: no operator warning/reason is
        # manufactured for it.
        self.assertIsNone(dep.auto_restart_last_error)
        self.assertIsNone(dep.auto_restart_next_at)

    def test_stop_deployment_latches_user_intent_and_does_not_restart(self):
        acc = self._account()
        dep = self._deployment("dep-p", status="running", is_persistent=True)
        acc.deployment = dep

        asyncio.run(self.orch.stop_deployment("dep-p"))

        self.assertTrue(dep.user_stopped)
        self.assertEqual(dep.notebook_status, "stopped")
        self.assertIsNone(dep.auto_restart_next_at)
        self.orch.kaggle.stop_notebook.assert_awaited_once()
        # A user-stopped record survives (history) but must not come back up.
        self.assertIn("dep-p", self.orch.deployments)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_internal_delete_does_not_latch_user_stop(self):
        self._account()
        dep = self._deployment("dep-p", status="running", is_persistent=True)
        # Rotation retirement / cleanup path: plain delete_deployment.
        asyncio.run(self.orch.delete_deployment("dep-p"))
        self.assertFalse(getattr(dep, "user_stopped", False))

    def test_internal_stopped_persistent_is_still_restarted(self):
        self._account()
        self._deployment("dep-p", status="running", is_persistent=True)
        asyncio.run(self.orch.delete_deployment("dep-p"))  # internal stop (no user intent)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_awaited_once()
        self.assertEqual(self.orch.deployments["dep-p"].notebook_status, "created")

    def test_undeploy_http_route_latches_user_stop(self):
        from fastapi.testclient import TestClient
        from Orchestrator.server import create_app, set_orchestrator
        self.orch.config.orchestrator_api_shared_secret = "secret"
        acc = self._account()
        dep = self._deployment("dep-http-stop", status="running", is_persistent=True)
        acc.deployment = dep
        set_orchestrator(self.orch)
        client = TestClient(create_app(self.orch))

        res = client.delete("/api/deployments/dep-http-stop",
                            headers={"Authorization": "Bearer secret"})

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "stopped")
        self.assertTrue(self.orch.deployments["dep-http-stop"].user_stopped)


# --------------------------------------------------------------------------- #
# 3. Exception 2: the record was deleted -> nothing to restart.
# --------------------------------------------------------------------------- #

class TestDeletedDeploymentStaysDeleted(_BaseAutoRestartTest):
    def test_purged_persistent_has_nothing_to_restart(self):
        self._account()
        self._deployment("dep-gone", status="stopped", is_persistent=True)
        asyncio.run(self.orch.purge_deployment("dep-gone"))
        self.assertNotIn("dep-gone", self.orch.deployments)

        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_delete_endpoint_removes_record(self):
        from fastapi.testclient import TestClient
        from Orchestrator.server import create_app, set_orchestrator
        self.orch.config.orchestrator_api_shared_secret = "secret"
        self._account()
        self._deployment("dep-del", status="running", is_persistent=True)
        set_orchestrator(self.orch)
        client = TestClient(create_app(self.orch))

        res = client.delete("/api/deployments/dep-del/delete",
                            headers={"Authorization": "Bearer secret"})
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("dep-del", self.orch.deployments)

        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()


# --------------------------------------------------------------------------- #
# 4. Rotation coordination: the watchdog never fights the rotation coordinator.
# --------------------------------------------------------------------------- #

class TestRotationManagedNotRestarted(_BaseAutoRestartTest):
    def test_rotation_managed_flag_blocks_restart(self):
        self._account()
        self._deployment("dep-repl", status="error", is_persistent=True, rotation_managed=True)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_retired_old_session_not_restarted(self):
        self._account()
        self._deployment(
            "dep-old", status="stopped", is_persistent=True,
            rotation_status="completed", rotation_target_id="dep-new",
        )
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_in_flight_rotation_parent_not_restarted(self):
        self._account()
        for status in ("triggered", "provisioning", "validating", "handover", "draining", "retiring"):
            self._deployment(
                f"dep-parent-{status}", status="stopped", is_persistent=True,
                rotation_status=status,
            )
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_pending_rotation_target_not_restarted(self):
        self._account()
        parent = self._deployment(
            "dep-parent", status="running", is_persistent=True,
            rotation_status="validating", rotation_target_id="dep-target",
        )
        self._deployment("dep-target", status="error", is_persistent=True, rotation_managed=True)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_promoted_replacement_is_supervised_again(self):
        # After a successful handover the replacement is canonical (rotation_managed
        # cleared) and the retired parent no longer blocks it.
        self._account()
        self._deployment(
            "dep-old", status="stopped", is_persistent=True,
            rotation_status="completed", rotation_target_id="dep-new",
        )
        dep = self._deployment("dep-new", status="completed", is_persistent=True, rotation_managed=False)
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_awaited_once()
        self.assertEqual(dep.notebook_status, "created")

    def test_rotation_promoted_replacement_respawned_after_parent_retires(self):
        """Model the exact production sequence for dep-...-256d65.

        Parent persistent + rebuildable -> replacement created with
        ``rotation_managed=True`` -> healthy handover clears the flag -> parent
        retires (``rotation_status="completed"`` + ``rotation_target_id`` set) ->
        the promoted replacement reaches ``completed`` -> the watchdog respawns
        it in place. While the parent is still draining, the watchdog must stay
        out of rotation's way.
        """
        self._account()
        parent = self._deployment(
            "dep-parent", status="stopped", is_persistent=True,
            rotation_status="draining", rotation_target_id="dep-repl",
        )
        repl = self._deployment(
            "dep-repl", status="completed", is_persistent=True, rotation_managed=False,
        )

        # Handover done, old session still draining: rotation still owns the
        # replacement, so the watchdog must not touch it yet.
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

        # Parent retires: rotation is over and the promoted replacement is the
        # canonical live session (this is where it sat unhandled in production).
        parent.rotation_status = "completed"
        self._run_watchdog()

        self.orch.kaggle.upload_notebook.assert_awaited_once()
        pushed_dep = self.orch.kaggle.upload_notebook.await_args.args[2]
        self.assertIs(pushed_dep, repl)
        self.assertEqual(repl.notebook_status, "created")
        self.assertEqual(repl.deployment_id, "dep-repl")
        self.assertEqual(repl.auto_restart_count, 1)


# --------------------------------------------------------------------------- #
# 4b. Unrebuildable persistent terminal records are never dropped silently.
# --------------------------------------------------------------------------- #

class TestUnrebuildablePersistentNotSilentlyDropped(_BaseAutoRestartTest):
    def _unrebuildable(self, dep_id="dep-unknown", status="completed"):
        # A record recovered from Kaggle alone, or a rotation promotion cloned
        # from placeholder metadata: no real workload definition.
        return self._deployment(
            dep_id, status=status, is_persistent=True,
            model_repo="unknown", model_file="unknown",
        )

    def test_reason_recorded_and_warning_emitted(self):
        self._account()
        dep = self._unrebuildable()

        with self.assertLogs("Orchestrator.worker_pool", level="WARNING") as cm:
            self._run_watchdog()

        # No restart is attempted (there is nothing to rebuild)...
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        # ...but it is NOT silent: the operator sees an explicit reason.
        self.assertEqual(dep.auto_restart_last_error, PERSISTENT_RESTART_UNREBUILDABLE_REASON)
        self.assertIn("cannot auto-restart", dep.auto_restart_last_error)
        self.assertIsNotNone(dep.auto_restart_next_at)
        self.assertGreater(dep.auto_restart_next_at, time.time())
        # No attempt -> no failure streak, no success count.
        self.assertEqual(dep.auto_restart_failures, 0)
        self.assertEqual(dep.auto_restart_count, 0)
        self.assertTrue(any(dep.deployment_id in msg for msg in cm.output))
        self.assertTrue(any("cannot auto-restart" in msg for msg in cm.output))

    def test_warning_is_throttled_not_every_cycle(self):
        self._account()
        dep = self._unrebuildable("dep-unknown-throttle")

        self._run_watchdog()  # first pass records the reason
        first_next_at = dep.auto_restart_next_at
        self.assertIsNotNone(first_next_at)

        # A second immediate pass is inside the backoff window: no new attempt
        # AND no repeated warning (no tight spin).
        with self.assertNoLogs("Orchestrator.worker_pool", level="WARNING"):
            self._run_watchdog()

        self.orch.kaggle.upload_notebook.assert_not_awaited()
        self.assertEqual(dep.auto_restart_next_at, first_next_at)
        self.assertEqual(dep.auto_restart_last_error, PERSISTENT_RESTART_UNREBUILDABLE_REASON)

    def test_does_not_bump_failure_streak(self):
        self._account()
        dep = self._unrebuildable("dep-unknown-streak")
        # A genuinely crash-looping record may already carry a streak; the
        # unrebuildable path must not advance it (nothing was attempted).
        dep.auto_restart_failures = 2

        self._run_watchdog()

        self.assertEqual(dep.auto_restart_failures, 2)
        self.assertEqual(dep.auto_restart_count, 0)

    def test_user_stopped_unrebuildable_is_silent(self):
        self._account()
        dep = self._unrebuildable("dep-unknown-stopped")
        dep.user_stopped = True

        with self.assertNoLogs("Orchestrator.worker_pool", level="WARNING"):
            self._run_watchdog()

        self.orch.kaggle.upload_notebook.assert_not_awaited()
        self.assertIsNone(dep.auto_restart_last_error)


# --------------------------------------------------------------------------- #
# 4c. Rotation never promotes an unrebuildable parent into a canonical record.
# --------------------------------------------------------------------------- #

class TestRotationRefusesUnrebuildableParent(_BaseAutoRestartTest):
    def test_is_rotation_due_false_for_unrebuildable_parent(self):
        now = time.time()
        dep = self._deployment(
            "dep-unreb", status="running", is_persistent=True,
            model_repo="unknown", model_file="unknown",
            started_at=now - (11 * 3600 - 1200),  # 20 min remaining (< 45m threshold)
            created_at=now - (11 * 3600 - 1200),
            rotation_threshold_minutes=45.0,
        )
        self.assertFalse(workload_is_rebuildable(dep))
        with self.assertLogs("Orchestrator.rotation", level="WARNING") as cm:
            due = SessionLifetimeCalculator.is_rotation_due(
                dep, None, now=now, session_limit_hours=11.0,
                can_rebuild=workload_is_rebuildable,
            )
        self.assertFalse(due)
        self.assertTrue(any("skipping rotation" in msg for msg in cm.output))

    def test_evaluate_does_not_trigger_rotation_for_unrebuildable_parent(self):
        self._account()
        now = time.time()
        dep = self._deployment(
            "dep-unreb2", status="running", is_persistent=True,
            model_repo="unknown", model_file="unknown",
            started_at=now - (11 * 3600 - 1200),
            created_at=now - (11 * 3600 - 1200),
            rotation_threshold_minutes=45.0,
        )

        with self.assertLogs("Orchestrator.rotation", level="WARNING"):
            asyncio.run(self.orch.rotation_coordinator.evaluate_deployments(self.orch))

        self.assertEqual(dep.rotation_status, "none")
        self.assertIsNone(dep.rotation_target_id)
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_start_rotation_refuses_unrebuildable_parent(self):
        self._account()
        dep = self._deployment(
            "dep-unreb3", status="running", is_persistent=True,
            model_repo="unknown", model_file="unknown",
        )

        with self.assertLogs("Orchestrator.rotation", level="WARNING") as cm:
            asyncio.run(self.orch.rotation_coordinator._start_rotation(dep, self.orch))

        self.assertEqual(dep.rotation_status, "none")
        self.assertIsNone(dep.rotation_target_id)
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        self.assertTrue(any("Refusing to start rotation" in msg for msg in cm.output))

    def test_evaluate_still_rotates_a_rebuildable_parent(self):
        """Guard the guard: a real (rebuildable) parent still rotates."""
        acc = self._account("acc-1")
        self.orch.accounts["acc-2"] = AccountState(
            username="acc-2", kaggle_api_token="KGAT_tok2",
            gpu_quota_remaining_seconds=100000,
        )
        now = time.time()
        dep = self._deployment(
            "dep-real", status="running", is_persistent=True,
            model_repo="r/r", model_file="m.gguf",
            started_at=now - (11 * 3600 - 1200),
            created_at=now - (11 * 3600 - 1200),
            rotation_threshold_minutes=45.0,
        )

        asyncio.run(self.orch.rotation_coordinator.evaluate_deployments(self.orch))

        # The rebuildable parent was accepted by the rotation path (a replacement
        # was provisioned / validation started), NOT refused.
        self.assertIn(dep.rotation_status, ("validating", "triggered", "provisioning"))
        self.assertIsNotNone(dep.rotation_target_id)


# --------------------------------------------------------------------------- #
# 5. Throttling / backoff.
# --------------------------------------------------------------------------- #

class TestRestartBackoff(_BaseAutoRestartTest):
    def test_failure_sets_exponential_backoff(self):
        self._account()
        dep = self._deployment("dep-p", status="error", is_persistent=True)
        self.orch.kaggle.upload_notebook = AsyncMock(side_effect=RuntimeError("kaggle down"))

        self._run_watchdog()
        self.assertEqual(dep.auto_restart_failures, 1)
        self.assertIsNotNone(dep.auto_restart_next_at)
        self.assertIn("kaggle down", dep.auto_restart_last_error)
        first_backoff = dep.auto_restart_next_at - time.time()

        # A second immediate pass must be throttled (no second attempt).
        attempts = self.orch.kaggle.upload_notebook.await_count
        self._run_watchdog()
        self.assertEqual(self.orch.kaggle.upload_notebook.await_count, attempts)

        # Force the backoff window open: the next attempt escalates the backoff.
        dep.auto_restart_next_at = time.time() - 1
        self._run_watchdog()
        self.assertEqual(dep.auto_restart_failures, 2)
        second_backoff = dep.auto_restart_next_at - time.time()
        self.assertGreater(second_backoff, first_backoff)
        self.assertAlmostEqual(second_backoff, 120.0, delta=5.0)

    def test_success_counts_attempt_and_throttles_next_attempt(self):
        self._account()
        dep = self._deployment("dep-p", status="stopped", is_persistent=True)
        dep.auto_restart_failures = 4  # e.g. previous crash-loop attempts
        dep.auto_restart_last_error = "old error"

        self._run_watchdog()

        # The push succeeded...
        self.assertEqual(dep.auto_restart_count, 1)
        self.assertIsNone(dep.auto_restart_last_error)
        # ...but health has not been observed yet, so the failure streak keeps
        # escalating (this is what stops a crash-looping workload hammering
        # Kaggle) and a minimum interval applies before the next attempt.
        self.assertEqual(dep.auto_restart_failures, 5)
        self.assertGreater(dep.auto_restart_next_at, time.time())

        # Immediately terminal again -> throttled by the backoff window.
        dep.notebook_status = "stopped"
        self._run_watchdog()
        self.assertEqual(dep.auto_restart_count, 1)

    def test_completed_within_backoff_window_is_not_repushed(self):
        """A terminal state reached again inside the backoff window is throttled:
        no second push for the same window."""
        self._account()
        dep = self._deployment("dep-window", status="completed", is_persistent=True)
        self._run_watchdog()
        self.assertEqual(self.orch.kaggle.upload_notebook.await_count, 1)
        self.assertGreater(dep.auto_restart_next_at, time.time())

        # The workload completes again immediately; the window still holds.
        dep.notebook_status = "completed"
        self._run_watchdog()
        self.assertEqual(self.orch.kaggle.upload_notebook.await_count, 1)
        self.assertEqual(dep.auto_restart_count, 1)

    def test_crash_loop_escalates_backoff_even_when_upload_succeeds(self):
        """Upload success != workload health: a kernel that dies seconds after
        every push must back off exponentially, not re-push every 60s."""
        self._account()
        dep = self._deployment("dep-crash", status="error", is_persistent=True)
        observed = []
        backoffs = []

        for _ in range(4):
            # A successful push, then the workload crashes again immediately.
            self._run_watchdog()
            observed.append(dep.auto_restart_failures)
            backoffs.append((dep.auto_restart_next_at or 0) - time.time())
            dep.notebook_status = "error"
            dep.auto_restart_next_at = time.time() - 1  # force the window open

        self.assertEqual(observed, [1, 2, 3, 4])
        self.assertEqual(dep.auto_restart_count, 4)
        # Backoff grows: 60 -> 120 -> 240 -> 480 seconds.
        expected = [60.0, 120.0, 240.0, 480.0]
        for actual, want in zip(backoffs, expected):
            self.assertAlmostEqual(actual, want, delta=5.0)

    def test_brief_running_observation_does_not_reset_backoff(self):
        self._account()
        dep = self._deployment("dep-p", status="created", is_persistent=True)
        dep.auto_restart_failures = 3
        dep.auto_restart_last_error = "boom"
        dep.auto_restart_next_at = time.time() + 500

        dep.notebook_status = "running"
        self.assertTrue(self.orch._note_persistent_health(dep))
        self.assertIsNotNone(dep.auto_restart_running_since)
        self.assertEqual(dep.auto_restart_failures, 3)
        self.assertEqual(dep.auto_restart_last_error, "boom")
        self.assertIsNotNone(dep.auto_restart_next_at)

    def test_sustained_healthy_running_resets_backoff(self):
        self._account()
        dep = self._deployment("dep-p", status="running", is_persistent=True)
        dep.auto_restart_failures = 3
        dep.auto_restart_last_error = "boom"
        dep.auto_restart_next_at = time.time() + 500
        dep.auto_restart_running_since = time.time() - PERSISTENT_RESTART_HEALTHY_WINDOW_SECONDS - 1

        self.assertTrue(self.orch._note_persistent_health(dep))
        self.assertEqual(dep.auto_restart_failures, 0)
        self.assertIsNone(dep.auto_restart_last_error)
        self.assertIsNone(dep.auto_restart_next_at)

    def test_non_running_status_breaks_health_window_without_resetting_backoff(self):
        self._account()
        dep = self._deployment("dep-p", status="error", is_persistent=True)
        dep.auto_restart_failures = 3
        dep.auto_restart_running_since = time.time() - 10
        self.assertTrue(self.orch._note_persistent_health(dep))
        self.assertIsNone(dep.auto_restart_running_since)
        self.assertEqual(dep.auto_restart_failures, 3)

    def test_backoff_cap(self):
        self.orch.runtime_settings.persistent_restart_backoff_seconds = 60.0
        self.orch.runtime_settings.persistent_restart_max_backoff_seconds = 900.0
        self.assertEqual(self.orch._auto_restart_backoff_seconds(1), 60.0)
        self.assertEqual(self.orch._auto_restart_backoff_seconds(2), 120.0)
        self.assertEqual(self.orch._auto_restart_backoff_seconds(5), 900.0)
        self.assertEqual(self.orch._auto_restart_backoff_seconds(50), 900.0)


# --------------------------------------------------------------------------- #
# 6. Retention: a supervised persistent record is never aged out.
# --------------------------------------------------------------------------- #

class TestRetentionNeverDropsSupervisedRecords(_BaseAutoRestartTest):
    def test_retention_purge_exempts_supervised_persistent(self):
        self._account()
        old = time.time() - 11 * 86400
        self._deployment("dep-p", status="completed", is_persistent=True, created_at=old)
        self._deployment(
            "dep-user-stopped", status="stopped", is_persistent=True,
            created_at=old, user_stopped=True,
        )
        self._deployment(
            "dep-retired", status="stopped", is_persistent=True, created_at=old,
            rotation_status="completed", rotation_target_id="dep-new",
        )
        self._deployment("dep-plain", status="completed", created_at=old)

        self.orch._purge_stale_deployment_records()

        # The watchdog's deployment survives no matter how old it is...
        self.assertIn("dep-p", self.orch.deployments)
        # ...while ordinary history follows the normal retention rule.
        self.assertNotIn("dep-user-stopped", self.orch.deployments)
        self.assertNotIn("dep-retired", self.orch.deployments)
        self.assertNotIn("dep-plain", self.orch.deployments)

    def test_reconcile_prune_exempts_supervised_persistent(self):
        acc = self._account()
        old = time.time() - 11 * 86400
        self._deployment("dep-p", status="completed", is_persistent=True, created_at=old)

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            asyncio.run(self.orch._reconcile_account_deployment(acc, prune_terminal=True))

        self.assertIn("dep-p", self.orch.deployments)

    def test_reconcile_marks_vanished_persistent_kernel_for_restart(self):
        """A persistent deployment whose kernel vanished is flagged completed so
        the watchdog can bring it back — the record itself is retained."""
        acc = self._account()
        self._deployment("dep-p", status="running", is_persistent=True)

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock):
            mock_list.return_value = []
            asyncio.run(self.orch._reconcile_account_deployment(acc))

        dep = self.orch.deployments["dep-p"]
        self.assertEqual(dep.notebook_status, "completed")
        self.assertTrue(self.orch._should_auto_restart(dep, time.time()))


# --------------------------------------------------------------------------- #
# 7. Settings / wiring.
# --------------------------------------------------------------------------- #

class TestWatchdogWiring(_BaseAutoRestartTest):
    def test_disabled_setting_skips_watchdog(self):
        self._account()
        self._deployment("dep-p", status="stopped", is_persistent=True)
        self.orch.runtime_settings.persistent_auto_restart_enabled = False
        self._run_watchdog()
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_missing_account_records_failure_then_backs_off(self):
        # No account configured at all: the attempt must fail gracefully.
        dep = self._deployment("dep-p", status="stopped", is_persistent=True)
        self._run_watchdog()
        self.assertEqual(dep.auto_restart_failures, 1)
        self.assertIsNotNone(dep.auto_restart_next_at)
        self.assertIsNotNone(dep.auto_restart_last_error)

    def test_user_stop_during_in_flight_restart_wins(self):
        self._account()
        dep = self._deployment("dep-p", status="stopped", is_persistent=True)

        async def _restart_that_races_a_stop(deployment_id, clear_user_stop=False):
            # The user presses Stop while the re-push is in flight.
            dep.user_stopped = True
            return dep

        with patch.object(self.orch, "_restart_deployment_in_place", side_effect=_restart_that_races_a_stop):
            self._run_watchdog()

        # The watchdog must honour the stop: no success bookkeeping, and the
        # freshly-pushed run is torn back down.
        self.assertEqual(dep.auto_restart_count, 0)
        self.orch.kaggle.stop_notebook.assert_awaited()
        self.assertEqual(dep.notebook_status, "stopped")

    def test_stale_last_run_time_does_not_backdate_session_clock(self):
        """A restart of an existing slug can still report the PREVIOUS run's
        last_run_time; adopting it would make rotation think the fresh session is
        already expired."""
        self._account()
        dep = self._deployment("dep-p", status="stopped", is_persistent=True)
        old_run = time.time() - 11 * 3600
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=old_run)

        before = time.time()
        self._run_watchdog()

        self.assertGreaterEqual(dep.started_at, before - 1)
        self.assertNotEqual(dep.started_at, old_run)

    def test_fresh_last_run_time_is_adopted(self):
        self._account()
        dep = self._deployment("dep-p", status="stopped", is_persistent=True)
        fresh = time.time() - 2
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=fresh)

        self._run_watchdog()

        self.assertAlmostEqual(dep.started_at, fresh, delta=1.0)

    def test_reconcile_never_moves_started_at_backwards(self):
        acc = self._account()
        recent = time.time() - 30
        dep = self._deployment("dep-p", status="running", is_persistent=True, started_at=recent)
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-p"
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            # Kaggle still reports the previous (much older) run.
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time() - 11 * 3600}]
            mock_status.return_value = "running"
            asyncio.run(self.orch._reconcile_account_deployment(acc))

        self.assertEqual(dep.started_at, recent)

    def test_deleted_during_in_flight_restart_cleans_up_untracked_kernel(self):
        self._account()
        dep = self._deployment("dep-p", status="stopped", is_persistent=True)

        async def _restart_during_delete(deployment_id, clear_user_stop=False):
            # The operator deletes the record while the push is in flight.
            self.orch.deployments.pop(deployment_id, None)
            return dep

        with patch.object(self.orch, "_restart_deployment_in_place", side_effect=_restart_during_delete):
            self._run_watchdog()

        self.orch.kaggle.stop_notebook.assert_awaited()
        self.assertEqual(dep.auto_restart_count, 0)

    def test_status_loop_runs_the_watchdog(self):
        self._account()
        self._deployment("dep-idle", status="idle", is_persistent=True)

        with patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status, \
             patch.object(self.orch, "save_state"), \
             patch.object(self.orch, "_cleanup_expired_deployments", new_callable=AsyncMock), \
             patch.object(self.orch, "_purge_stale_deployment_records"), \
             patch.object(self.orch, "_check_scheduled_auto_kill", new_callable=AsyncMock), \
             patch.object(self.orch.rotation_coordinator, "evaluate_deployments", new_callable=AsyncMock) as mock_rot, \
             patch.object(self.orch, "_auto_restart_persistent_deployments", new_callable=AsyncMock) as mock_watch, \
             patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            mock_status.return_value = "running"
            mock_sleep.side_effect = [None, asyncio.CancelledError()]
            try:
                asyncio.run(self.orch.deployment_status_loop())
            except asyncio.CancelledError:
                pass

        mock_rot.assert_awaited()
        mock_watch.assert_awaited()

    def test_runtime_settings_expose_auto_restart_controls(self):
        settings = self.orch.get_runtime_settings_dict()
        dep = settings["deployment"]
        self.assertIn("persistent_auto_restart_enabled", dep)
        self.assertIn("persistent_restart_backoff_seconds", dep)
        self.assertIn("persistent_restart_max_backoff_seconds", dep)

    def test_restart_endpoint_clears_user_stop(self):
        from fastapi.testclient import TestClient
        from Orchestrator.server import create_app, set_orchestrator
        self.orch.config.orchestrator_api_shared_secret = "secret"
        self._account()
        dep = self._deployment("dep-revive", status="stopped", is_persistent=True, user_stopped=True)
        set_orchestrator(self.orch)
        client = TestClient(create_app(self.orch))

        res = client.post("/api/deployments/dep-revive/restart",
                          headers={"Authorization": "Bearer secret"})

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "restarted")
        self.assertFalse(dep.user_stopped)
        self.assertEqual(dep.notebook_status, "created")

    def test_explicit_restart_unknown_deployment_404(self):
        self._account()
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("nope"))
        self.assertEqual(ctx.exception.status_code, 404)

    def test_explicit_restart_resets_backoff_state(self):
        self._account()
        dep = self._deployment("dep-revive2", status="error", is_persistent=True)
        dep.auto_restart_failures = 4
        dep.auto_restart_last_error = "boom"
        dep.auto_restart_next_at = time.time() + 600

        asyncio.run(self.orch.restart_deployment("dep-revive2", clear_user_stop=True))

        self.assertEqual(dep.auto_restart_failures, 0)
        self.assertIsNone(dep.auto_restart_last_error)
        self.assertIsNone(dep.auto_restart_next_at)

    def test_explicit_restart_rejects_unrebuildable_record(self):
        self._account()
        self._deployment(
            "dep-unknown2", status="completed", is_persistent=True,
            model_repo="unknown", model_file="unknown",
        )
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("dep-unknown2"))
        self.assertEqual(ctx.exception.status_code, 400)
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_concurrent_restarts_are_rejected(self):
        self._account()
        dep = self._deployment("dep-busy", status="stopped", is_persistent=True)
        # Simulate another restart already holding the claim.
        self.orch._restarting_deployment_ids.add("dep-busy")

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("dep-busy"))
        self.assertEqual(ctx.exception.status_code, 409)
        self.orch.kaggle.upload_notebook.assert_not_awaited()
        # The in-flight owner's claim is preserved (not released by the loser).
        self.assertIn("dep-busy", self.orch._restarting_deployment_ids)
        self.orch._restarting_deployment_ids.discard("dep-busy")

    def test_restart_claim_is_released_after_failure(self):
        self._account()
        self._deployment("dep-fails", status="stopped", is_persistent=True)
        self.orch.kaggle.upload_notebook = AsyncMock(side_effect=RuntimeError("kaggle down"))

        with self.assertRaises(Exception):
            asyncio.run(self.orch.restart_deployment("dep-fails"))

        self.assertNotIn("dep-fails", self.orch._restarting_deployment_ids)

    def test_state_roundtrip_preserves_auto_restart_fields(self):
        self._account()
        dep = self._deployment(
            "dep-rt", status="stopped", is_persistent=True,
            user_stopped=True, auto_restart_count=3,
            auto_restart_last_at=111.0, auto_restart_running_since=123.0,
            auto_restart_next_at=222.0,
            auto_restart_failures=2, auto_restart_last_error="boom",
        )
        self.orch.save_state()

        reloaded = Orchestrator()
        reloaded.state = self.orch.state
        _, deployments, _ = reloaded.state.load()
        loaded = deployments["dep-rt"]
        self.assertTrue(loaded.user_stopped)
        self.assertEqual(loaded.auto_restart_count, 3)
        self.assertEqual(loaded.auto_restart_last_at, 111.0)
        self.assertEqual(loaded.auto_restart_running_since, 123.0)
        self.assertEqual(loaded.auto_restart_next_at, 222.0)
        self.assertEqual(loaded.auto_restart_failures, 2)
        self.assertEqual(loaded.auto_restart_last_error, "boom")


class TestEligibleTerminalStatusesDocumented(unittest.TestCase):
    """The eligible terminal-status set is explicit and documented, not implicit."""

    def test_eligible_constant_contains_the_terminal_vocabulary(self):
        for status in ("stopped", "completed", "complete", "error"):
            self.assertIn(status, PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES)
        self.assertIn("completed", PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES)
        self.assertEqual(
            set(PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES),
            set(TERMINAL_DEPLOYMENT_STATUSES),
        )

    def test_cancel_family_is_eligible_via_the_predicate(self):
        # The constant mirrors the *named* terminal vocabulary; the cancel family
        # is eligible through the same predicate the watchdog uses.
        for status in ("CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED", "cancelled"):
            self.assertTrue(is_terminal_deployment_status(status))
        self.assertTrue(is_terminal_deployment_status("completed"))

    def test_unknown_status_is_not_eligible(self):
        self.assertFalse(is_terminal_deployment_status("some_new_kaggle_state"))
        self.assertNotIn("some_new_kaggle_state", PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES)

    def test_worker_pool_documents_the_eligibility_contract(self):
        path = os.path.join(
            os.path.dirname(__file__), "..", "Orchestrator", "worker_pool.py",
        )
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES", src)
        self.assertIn("and not user_stopped", src)


class TestDashboardSurface(unittest.TestCase):
    """Static checks that the dashboard exposes the auto-restart contract."""

    def _src(self, name: str) -> str:
        path = os.path.join(
            os.path.dirname(__file__), "..", "Orchestrator", "ui", "artifacts",
            "dashboard", "src", "components", name,
        )
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def test_card_shows_auto_restart_state(self):
        src = self._src("DeploymentsTab.tsx")
        self.assertIn("Auto-restart", src)
        self.assertIn("user_stopped", src)

    def test_card_exposes_restart_action(self):
        src = self._src("DeploymentsTab.tsx")
        self.assertIn("useRestartDeployment", src)
        self.assertIn("button-restart-", src)

    def test_stop_dialog_warns_persistent_stop_disables_auto_restart(self):
        src = self._src("DeploymentsTab.tsx")
        lowered = " ".join(src.lower().split())
        self.assertIn("disables its automatic restart", lowered)

    def test_openapi_declares_restart_endpoint(self):
        path = os.path.join(
            os.path.dirname(__file__), "..", "Orchestrator", "ui", "lib",
            "api-spec", "openapi.yaml",
        )
        with open(path, "r", encoding="utf-8") as f:
            spec = f.read()
        self.assertIn("/deployments/{deploymentId}/restart:", spec)
        self.assertIn("operationId: restartDeployment", spec)


if __name__ == "__main__":
    unittest.main()
