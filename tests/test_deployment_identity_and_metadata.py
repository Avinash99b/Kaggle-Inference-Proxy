"""
tests/test_deployment_identity_and_metadata.py
================================================================================
Regression suite for deployment identity / metadata integrity (Issue 4).

Root causes covered:

(a) ``worker_pool._reconcile_account_deployment`` used to reconstruct a record
    that was missing from local state (e.g. after a purge whose Kaggle delete
    failed with HTTP 403) with the literal placeholders
    ``model_name=model_repo=model_file="unknown"`` and ``is_persistent=False``.
    The API/UI then rendered "unknown / unknown".

(b) ``_cleanup_expired_deployments`` expired on
    ``started_at OR created_at`` while logging the age from ``started_at``, so a
    deployment the user had *just restarted* (fresh ``started_at``, old
    ``created_at``) was auto-deleted and logged as "0.0h old (limit 12.0h)".

The fixes (and their guarantees) verified here:

1. A record reconstructed from Kaggle carries an explicit, honest identity: the
   real notebook reference is preserved, the display name is derived from the
   deployment id, missing workload metadata is represented explicitly
   (``recovered_from_kaggle=True`` with empty repo/file) instead of "unknown",
   and the record is NOT presented as a normal/restartable deployment.
2. Identity (``notebook_id``/``notebook_url``/``deployment_id``) survives
   stop/restart; partial/legacy metadata serializes without fabricating
   "unknown".
3. Expiry is measured on the session clock (``started_at`` with ``created_at``
   only as a fallback), and the logged age matches the condition.
4. The deployments list/detail API exposes the honest identity + the recovered
   signal, and never emits "unknown / unknown".
"""

import asyncio
import base64
import json
import os
import re
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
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

from Orchestrator.config import (  # noqa: E402
    AccountState,
    DeploymentState,
    NOTEBOOK_SLUG_PREFIX,
    OrchestratorConfig,
)
from Orchestrator.state import StateManager  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402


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
        self.orch.runtime_settings.max_deployment_age_hours = 12.0
        # A pinned llama-server SHA is required before any model deployment.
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
            model_name=kwargs.pop("model_name", "m"),
            model_repo=kwargs.pop("model_repo", "r/r"),
            model_file=kwargs.pop("model_file", "m.gguf"),
            notebook_id=kwargs.pop("notebook_id", f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"),
            notebook_url=kwargs.pop(
                "notebook_url",
                f"https://www.kaggle.com/code/{account_id}/{NOTEBOOK_SLUG_PREFIX}{dep_id}",
            ),
            notebook_status=status,
            worker_id=account_id,
            created_at=kwargs.pop("created_at", time.time()),
            started_at=kwargs.pop("started_at", None),
            **kwargs,
        )
        self.orch.deployments[dep_id] = dep
        return dep


# --------------------------------------------------------------------------- #
# 1. Reconstructed records carry an explicit, honest identity (root cause a)
# --------------------------------------------------------------------------- #

class TestReconstructedIdentity(_BaseOrchTest):
    def _reconcile_slug(self, acc, slug, status="running", last_run=None):
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{
                "slug": slug,
                "last_run_time": last_run if last_run is not None else time.time(),
            }]
            mock_status.return_value = status
            asyncio.run(self.orch._reconcile_account_deployment(acc))

    def test_reconstruct_preserves_notebook_and_flags_missing_metadata(self):
        acc = self._account("acc-1")
        self.orch.deployments = {}
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-recovered"
        self._reconcile_slug(acc, slug)

        dep = self.orch.deployments["dep-recovered"]
        # Real notebook identity is preserved...
        self.assertEqual(dep.notebook_id, slug)
        self.assertEqual(dep.notebook_url, f"https://www.kaggle.com/code/acc-1/{slug}")
        self.assertEqual(dep.notebook_status, "running")
        # ...identity is explicit and never the literal placeholder...
        self.assertTrue(dep.recovered_from_kaggle)
        self.assertEqual(dep.model_name, "dep-recovered")
        self.assertNotEqual(dep.model_name.strip().lower(), "unknown")
        # ...and missing workload metadata is explicit (empty), not fabricated.
        self.assertEqual(dep.model_repo, "")
        self.assertEqual(dep.model_file, "")
        # It is NOT presented as a normal/restartable deployment.
        self.assertFalse(self.orch._can_rebuild_notebook(dep))

    def test_reconstruct_does_not_claim_persistence(self):
        acc = self._account("acc-1")
        self.orch.deployments = {}
        self._reconcile_slug(acc, f"{NOTEBOOK_SLUG_PREFIX}dep-notpersistent")
        dep = self.orch.deployments["dep-notpersistent"]
        self.assertFalse(dep.is_persistent)
        self.assertTrue(dep.recovered_from_kaggle)

    def test_reconstruct_is_idempotent_and_keeps_recovered_flag(self):
        acc = self._account("acc-1")
        self.orch.deployments = {}
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-idem"
        self._reconcile_slug(acc, slug)
        self._reconcile_slug(acc, slug)
        self.assertEqual(len(self.orch.deployments), 1)
        dep = self.orch.deployments["dep-idem"]
        self.assertTrue(dep.recovered_from_kaggle)
        self.assertEqual(dep.model_name, "dep-idem")

    def test_reconstruct_survives_purge_delete_403_then_rediscovery(self):
        """End-to-end: purge removes the record, the Kaggle delete 403s, and the
        still-existing notebook is rediscovered with an honest identity."""
        acc = self._account("acc-1")
        dep = self._deployment("dep-survivor", "acc-1", status="running")
        with patch.object(self.orch.kaggle, "stop_notebook", new_callable=AsyncMock) as mock_stop:
            mock_stop.side_effect = RuntimeError("403 Permission denied")
            with self.assertRaises(Exception):
                asyncio.run(self.orch.purge_deployment("dep-survivor"))
        self.assertNotIn("dep-survivor", self.orch.deployments)

        self._reconcile_slug(acc, f"{NOTEBOOK_SLUG_PREFIX}dep-survivor")
        rebuilt = self.orch.deployments["dep-survivor"]
        self.assertTrue(rebuilt.recovered_from_kaggle)
        self.assertEqual(rebuilt.notebook_id, f"{NOTEBOOK_SLUG_PREFIX}dep-survivor")
        self.assertNotEqual(rebuilt.model_name.strip().lower(), "unknown")


# --------------------------------------------------------------------------- #
# 2. Serialization / deserialization never fabricates "unknown"
# --------------------------------------------------------------------------- #

class TestMetadataSerialization(_BaseOrchTest):
    def test_legacy_unknown_placeholders_are_normalized(self):
        from Orchestrator.server import _deployment_list_dict, _deployment_detail_dict
        legacy = DeploymentState(
            deployment_id="dep-legacy",
            account_id="acc-1",
            model_name="unknown",
            model_repo="unknown",
            model_file="unknown",
            notebook_id=f"{NOTEBOOK_SLUG_PREFIX}dep-legacy",
            notebook_url="https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-legacy",
            notebook_status="stopped",
        )
        data = _deployment_list_dict(legacy)
        self.assertNotEqual((data["model_name"] or "").strip().lower(), "unknown")
        self.assertEqual(data["model_name"], "dep-legacy")
        self.assertEqual(data["model_repo"], "")
        self.assertEqual(data["model_file"], "")
        self.assertTrue(data["recovered_from_kaggle"])
        # detail endpoint keeps the same honest identity
        detail = _deployment_detail_dict(legacy)
        self.assertEqual(detail["model_name"], "dep-legacy")
        self.assertTrue(detail["recovered_from_kaggle"])

    def test_partial_metadata_never_becomes_unknown(self):
        from Orchestrator.server import _deployment_list_dict
        empty = DeploymentState(deployment_id="dep-empty", account_id="acc-1")
        data = _deployment_list_dict(empty)
        self.assertEqual(data["model_name"], "dep-empty")
        self.assertEqual(data["model_repo"], "")
        self.assertTrue(data["recovered_from_kaggle"])

    def test_normal_model_deployment_is_not_flagged_recovered(self):
        from Orchestrator.server import _deployment_list_dict
        normal = DeploymentState(
            deployment_id="dep-ok",
            account_id="acc-1",
            model_name="llama-3",
            model_repo="meta/llama",
            model_file="llama.gguf",
        )
        data = _deployment_list_dict(normal)
        self.assertFalse(data["recovered_from_kaggle"])
        self.assertEqual(data["model_name"], "llama-3")
        self.assertEqual(data["model_repo"], "meta/llama")

    def test_state_roundtrip_preserves_recovered_flag_and_metadata(self):
        from Orchestrator.server import _deployment_list_dict
        recovered = DeploymentState(
            deployment_id="dep-persist",
            account_id="acc-1",
            model_name="dep-persist",
            model_repo="",
            model_file="",
            notebook_id=f"{NOTEBOOK_SLUG_PREFIX}dep-persist",
            notebook_url="https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-persist",
            notebook_status="completed",
            recovered_from_kaggle=True,
        )
        self.orch.deployments["dep-persist"] = recovered
        self.orch.save_state()

        reloaded = Orchestrator()
        reloaded.state = self.orch.state
        _accounts, deployments, _ = reloaded.state.load()
        loaded = deployments["dep-persist"]
        # The explicit flag and empty metadata survive a full round-trip.
        self.assertTrue(loaded.recovered_from_kaggle)
        self.assertEqual(loaded.model_name, "dep-persist")
        self.assertEqual(loaded.model_repo, "")
        self.assertEqual(loaded.model_file, "")
        self.assertEqual(loaded.notebook_id, f"{NOTEBOOK_SLUG_PREFIX}dep-persist")
        data = _deployment_list_dict(loaded)
        self.assertTrue(data["recovered_from_kaggle"])
        self.assertNotEqual((data["model_name"] or "").lower(), "unknown")

    def test_completed_deployment_retains_full_metadata(self):
        from Orchestrator.server import _deployment_list_dict
        dep = self._deployment(
            "dep-done", "acc-1", status="completed",
            model_name="m", model_repo="r/r", model_file="m.gguf",
        )
        self.orch.save_state()
        reloaded = Orchestrator()
        reloaded.state = self.orch.state
        _accounts, deployments, _ = reloaded.state.load()
        loaded = deployments["dep-done"]
        data = _deployment_list_dict(loaded)
        self.assertEqual(data["model_name"], "m")
        self.assertEqual(data["model_repo"], "r/r")
        self.assertEqual(data["model_file"], "m.gguf")
        self.assertEqual(data["notebook_id"], f"{NOTEBOOK_SLUG_PREFIX}dep-done")
        self.assertTrue(data["notebook_url"])
        self.assertFalse(data["recovered_from_kaggle"])


# --------------------------------------------------------------------------- #
# 3. Stop / restart preserve identity
# --------------------------------------------------------------------------- #

class TestStopRestartIdentity(_BaseOrchTest):
    def test_stop_then_restart_preserves_identity(self):
        self._account("acc-1")
        dep = self._deployment("dep-lifecycle", "acc-1", status="running")
        original_id = dep.deployment_id
        original_notebook_id = dep.notebook_id
        original_notebook_url = dep.notebook_url

        # Stop (UI Stop) keeps the history record and its notebook reference.
        asyncio.run(self.orch.stop_deployment("dep-lifecycle"))
        self.assertEqual(dep.deployment_id, original_id)
        self.assertEqual(dep.notebook_id, original_notebook_id)
        self.assertEqual(dep.notebook_url, original_notebook_url)
        self.assertEqual(dep.notebook_status, "stopped")
        self.assertIn("dep-lifecycle", self.orch.deployments)

        # Restart re-pushes the SAME kernel id; identity is preserved/refreshed,
        # never blanked.
        self.orch.kaggle.upload_notebook = AsyncMock(return_value=(
            f"{NOTEBOOK_SLUG_PREFIX}dep-lifecycle",
            "https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-lifecycle",
        ))
        restarted = asyncio.run(self.orch.restart_deployment("dep-lifecycle", clear_user_stop=True))
        self.assertEqual(restarted.deployment_id, original_id)
        self.assertEqual(restarted.notebook_id, f"{NOTEBOOK_SLUG_PREFIX}dep-lifecycle")
        self.assertEqual(
            restarted.notebook_url,
            "https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-lifecycle",
        )
        self.assertTrue(restarted.notebook_id)
        self.assertTrue(restarted.notebook_url)
        self.assertEqual(restarted.notebook_status, "created")
        self.assertFalse(restarted.recovered_from_kaggle)

    def test_restart_refuses_recovered_record(self):
        """A reconstructed record has no workload spec and must not restart."""
        from fastapi import HTTPException
        self._account("acc-1")
        rec = DeploymentState(
            deployment_id="dep-norebuild",
            account_id="acc-1",
            model_name="dep-norebuild",
            model_repo="",
            model_file="",
            notebook_id=f"{NOTEBOOK_SLUG_PREFIX}dep-norebuild",
            notebook_url="https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-norebuild",
            notebook_status="stopped",
            recovered_from_kaggle=True,
        )
        self.orch.deployments["dep-norebuild"] = rec
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("dep-norebuild"))
        self.assertEqual(ctx.exception.status_code, 400)


# --------------------------------------------------------------------------- #
# 4. Expiry is measured on the session clock (root cause b)
# --------------------------------------------------------------------------- #

class TestExpirySessionClock(_BaseOrchTest):
    def test_just_restarted_deployment_is_not_auto_deleted(self):
        # Old created_at, FRESH started_at (a restart): must survive.
        dep = self._deployment(
            "dep-restarted", "acc-1", status="running",
            created_at=time.time() - 13 * 3600, started_at=time.time() - 60,
        )
        with patch.object(self.orch, "delete_deployment", new_callable=AsyncMock) as mock_del:
            asyncio.run(self.orch._cleanup_expired_deployments())
        mock_del.assert_not_called()
        self.assertEqual(dep.notebook_status, "running")

    def test_genuinely_old_deployment_is_deleted_with_consistent_log(self):
        self._deployment(
            "dep-old", "acc-1", status="running",
            created_at=time.time() - 13 * 3600, started_at=time.time() - 13 * 3600,
        )
        with patch.object(self.orch, "delete_deployment", new_callable=AsyncMock) as mock_del, \
             self.assertLogs(level="INFO") as cm:
            asyncio.run(self.orch._cleanup_expired_deployments())
        mock_del.assert_awaited_once_with("dep-old")
        joined = "\n".join(cm.output)
        self.assertIn("dep-old", joined)
        self.assertIn("auto-deleting", joined)
        # The logged age must reflect the value actually used in the condition
        # (~13h), never a bogus "0.0h old".
        self.assertNotIn("is 0.0h old", joined)
        match = re.search(r"is ([\d.]+)h old", joined)
        self.assertIsNotNone(match, "log line missing age")
        self.assertGreaterEqual(float(match.group(1)), 12.0)

    def test_created_at_fallback_still_expires_records_without_start_time(self):
        self._deployment(
            "dep-nostart", "acc-1", status="running",
            created_at=time.time() - 13 * 3600, started_at=None,
        )
        with patch.object(self.orch, "delete_deployment", new_callable=AsyncMock) as mock_del:
            asyncio.run(self.orch._cleanup_expired_deployments())
        mock_del.assert_awaited_once_with("dep-nostart")


# --------------------------------------------------------------------------- #
# 5. API serialization never emits "unknown / unknown"
# --------------------------------------------------------------------------- #

class TestApiSerialization(_BaseOrchTest):
    def _client(self):
        from fastapi.testclient import TestClient
        from Orchestrator.server import create_app, set_orchestrator
        self.orch.config.orchestrator_api_shared_secret = "secret"
        set_orchestrator(self.orch)
        return TestClient(create_app(self.orch)), {"Authorization": "Bearer secret"}

    def test_list_and_detail_never_emit_unknown_identity(self):
        self._account("acc-1")
        self.orch.deployments["dep-rec"] = DeploymentState(
            deployment_id="dep-rec",
            account_id="acc-1",
            model_name="dep-rec",
            model_repo="",
            model_file="",
            notebook_id=f"{NOTEBOOK_SLUG_PREFIX}dep-rec",
            notebook_url="https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-rec",
            notebook_status="running",
            recovered_from_kaggle=True,
        )
        # A legacy record persisted with the old "unknown" placeholders.
        self.orch.deployments["dep-leg"] = DeploymentState(
            deployment_id="dep-leg",
            account_id="acc-1",
            model_name="unknown",
            model_repo="unknown",
            model_file="unknown",
            notebook_status="stopped",
        )
        client, headers = self._client()

        res = client.get("/api/deployments", headers=headers)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        for dep in body["deployments"]:
            self.assertNotEqual((dep.get("model_name") or "").strip().lower(), "unknown")
            self.assertNotEqual((dep.get("model_repo") or "").strip().lower(), "unknown")

        rec = next(d for d in body["deployments"] if d["deployment_id"] == "dep-rec")
        self.assertTrue(rec["recovered_from_kaggle"])
        self.assertEqual(rec["model_name"], "dep-rec")
        self.assertEqual(rec["notebook_id"], f"{NOTEBOOK_SLUG_PREFIX}dep-rec")
        self.assertTrue(rec["notebook_url"])

        leg = next(d for d in body["deployments"] if d["deployment_id"] == "dep-leg")
        self.assertTrue(leg["recovered_from_kaggle"])
        self.assertEqual(leg["model_name"], "dep-leg")

        detail = client.get("/api/deployments/dep-rec", headers=headers)
        self.assertEqual(detail.status_code, 200)
        self.assertTrue(detail.json()["recovered_from_kaggle"])
        self.assertEqual(detail.json()["model_name"], "dep-rec")

    def test_normal_deployment_api_identity_unchanged(self):
        self._account("acc-1")
        self._deployment("dep-normal", "acc-1", status="running",
                         model_name="llama-3", model_repo="meta/llama", model_file="llama.gguf")
        client, headers = self._client()
        res = client.get("/api/deployments", headers=headers)
        self.assertEqual(res.status_code, 200)
        dep = next(d for d in res.json()["deployments"] if d["deployment_id"] == "dep-normal")
        self.assertEqual(dep["model_name"], "llama-3")
        self.assertEqual(dep["model_repo"], "meta/llama")
        self.assertEqual(dep["model_file"], "llama.gguf")
        self.assertFalse(dep["recovered_from_kaggle"])


# --------------------------------------------------------------------------- #
# 6. Reconciliation concurrency: never race a create/restart, never clobber
# --------------------------------------------------------------------------- #

class TestReconcileConcurrency(_BaseOrchTest):
    """Finding 1: reconciliation must not fabricate/overwrite a record while a
    create/restart is in flight, and must restore persisted metadata instead."""

    def _reconcile(self, acc, slug, status="running", last_run=None):
        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new_callable=AsyncMock) as mock_status:
            mock_list.return_value = [{
                "slug": slug,
                "last_run_time": last_run if last_run is not None else time.time(),
            }]
            mock_status.return_value = status
            asyncio.run(self.orch._reconcile_account_deployment(acc))
            return mock_list, mock_status

    def test_pending_reservation_skips_and_does_not_complete_live_record(self):
        acc = self._account("acc-1")
        dep = self._deployment("dep-inflight", "acc-1", status="running")
        self.orch._pending_reservations = {"acc-1": {"dep-inflight"}}
        _mock_list, mock_status = self._reconcile(acc, dep.notebook_id)

        # Untouched: same object, still active, probe never issued.
        self.assertIs(self.orch.deployments["dep-inflight"], dep)
        self.assertEqual(dep.notebook_status, "running")
        mock_status.assert_not_awaited()

    def test_pending_reservation_does_not_create_missing_record(self):
        acc = self._account("acc-1")
        self.orch.deployments = {}
        self.orch._pending_reservations = {"acc-1": {"dep-creating"}}
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-creating"
        self._reconcile(acc, slug)
        self.assertNotIn("dep-creating", self.orch.deployments)

    def test_restarting_deployment_is_skipped(self):
        acc = self._account("acc-1")
        dep = self._deployment("dep-restarting", "acc-1", status="running")
        self.orch._restarting_deployment_ids.add("dep-restarting")
        _mock_list, mock_status = self._reconcile(acc, dep.notebook_id)

        self.assertIs(self.orch.deployments["dep-restarting"], dep)
        self.assertEqual(dep.notebook_status, "running")
        mock_status.assert_not_awaited()

    def test_persisted_record_restores_real_metadata(self):
        acc = self._account("acc-1")
        self.orch.deployments = {}
        persisted = DeploymentState(
            deployment_id="dep-persisted",
            account_id="acc-1",
            model_name="persisted-name",
            model_repo="org/repo",
            model_file="weights.gguf",
            workload_type="notebook",
            workload_spec={"notebook_json": {"cells": []}},
            is_persistent=True,
            notebook_id=f"{NOTEBOOK_SLUG_PREFIX}dep-persisted",
            notebook_url="https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-persisted",
            notebook_status="running",
        )
        fake = MagicMock()
        fake.available = True
        fake.load_deployment.return_value = asdict(persisted)
        self.orch.redis = fake

        self._reconcile(acc, persisted.notebook_id)

        restored = self.orch.deployments["dep-persisted"]
        self.assertEqual(restored.workload_type, "notebook")
        self.assertEqual(restored.model_name, "persisted-name")
        self.assertEqual(restored.model_repo, "org/repo")
        self.assertEqual(restored.model_file, "weights.gguf")
        self.assertEqual(restored.workload_spec, {"notebook_json": {"cells": []}})
        self.assertTrue(restored.is_persistent)
        self.assertFalse(restored.recovered_from_kaggle)
        fake.load_deployment.assert_called_once_with("dep-persisted")

    def test_concurrent_record_appearing_during_probe_is_not_clobbered(self):
        acc = self._account("acc-1")
        self.orch.deployments = {}
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-race"
        real = DeploymentState(
            deployment_id="dep-race",
            account_id="acc-1",
            model_name="real-model",
            model_repo="real/repo",
            model_file="real.gguf",
            notebook_id=slug,
            notebook_url="https://www.kaggle.com/code/acc-1/orchestrated-inference-dep-race",
            notebook_status="running",
        )

        async def _install_during_probe(probe, account):
            # Simulate a concurrent create/rotate installing the REAL record
            # while reconciliation awaits the status probe.
            self.orch.deployments["dep-race"] = real
            return "running"

        with patch.object(self.orch.kaggle, "list_notebooks", new_callable=AsyncMock) as mock_list, \
             patch.object(self.orch.kaggle, "get_notebook_status", new=_install_during_probe):
            mock_list.return_value = [{"slug": slug, "last_run_time": time.time()}]
            asyncio.run(self.orch._reconcile_account_deployment(acc))

        self.assertIs(self.orch.deployments["dep-race"], real)
        self.assertEqual(self.orch.deployments["dep-race"].model_repo, "real/repo")
        self.assertFalse(self.orch.deployments["dep-race"].recovered_from_kaggle)

    def test_normal_reconstruction_when_nothing_persisted(self):
        acc = self._account("acc-1")
        self.orch.deployments = {}
        fake = MagicMock()
        fake.available = True
        fake.load_deployment.return_value = None
        self.orch.redis = fake
        slug = f"{NOTEBOOK_SLUG_PREFIX}dep-fresh-rec"
        self._reconcile(acc, slug)

        dep = self.orch.deployments["dep-fresh-rec"]
        self.assertTrue(dep.recovered_from_kaggle)
        self.assertEqual(dep.model_name, "dep-fresh-rec")
        self.assertEqual(dep.notebook_id, slug)
        self.assertFalse(self.orch._can_rebuild_notebook(dep))


if __name__ == "__main__":
    unittest.main()
