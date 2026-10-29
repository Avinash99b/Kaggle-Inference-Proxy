"""
tests/test_llama_server_binary_settings.py
================================================================================
Coverage for the hot-editable, Redis-persisted llama-server binary pin.

The pinned native ``llama-server`` binary (URL + SHA256) is an orchestrator
runtime setting, editable from the dashboard's Orchestrator Settings. It is:

  1. Exposed under the ``deployment`` category of GET
     ``/api/settings/orchestrator``.
  2. Settable through PUT ``/api/settings/orchestrator`` (flat or nested),
     validated before applying, and echoed back.
  3. Persisted to the ``orchestrator:config:settings`` Redis blob and the local
     state file.
  4. Re-overlaid from Redis on startup and copied onto ``orch.config``.
  5. REQUIRED before starting any model (LLM) deployment — an empty SHA rejects
     the request with a 400 that names the setting; script/notebook workloads
     are exempt.
  6. Injected into the generated model notebook as ``LLAMA_SERVER_URL`` /
     ``LLAMA_SERVER_SHA256``.
"""

import asyncio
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

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import (  # noqa: E402
    AccountState,
    DeploymentState,
    OrchestratorConfig,
    OrchestratorRuntimeSettings,
    WORKLOAD_TYPE_MODEL,
    WORKLOAD_TYPE_SCRIPT,
)
from Orchestrator.deployment import NotebookGenerator  # noqa: E402
from Orchestrator.server import create_app  # noqa: E402
from Orchestrator.state import RedisStore, StateManager  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402


SECRET = "llama_pin_secret"
VALID_SHA = "b" * 64
VALID_URL = "https://files.example.invalid/llama-server-sm75"


class FakeRedisClient:
    """In-memory Redis client simulator (mirrors test_config_bootstrap_and_accounts)."""

    def __init__(self):
        self.data = {}

    def ping(self):
        return True

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, **kwargs):
        self.data[key] = value
        return True

    def delete(self, key):
        return self.data.pop(key, None) is not None

    def close(self):
        pass


def _config(secret: str = SECRET) -> OrchestratorConfig:
    return OrchestratorConfig(
        proxy_url="http://127.0.0.1:8000",
        proxy_shared_secret=secret,
        orchestrator_api_shared_secret=secret,
        inference_client_file="/tmp/dummy_client.py",
    )


def _env_from_notebook(notebook: dict) -> dict:
    """Return the parsed ``worker_env`` dict from the generated config cell."""
    env_cell = next(
        "".join(c["source"]) for c in notebook["cells"] if c.get("id") == "config-cell"
    )
    namespace: dict = {}
    exec(env_cell, namespace)  # noqa: S102 - verifying an orchestrator-generated cell
    return namespace["worker_env"]


class _RedisBackedSettingsTest(unittest.TestCase):
    """Base wiring: an Orchestrator with a fake Redis + temp state file + TestClient."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.orch = Orchestrator()
        self.orch.config = _config()
        self.orch.state = StateManager(os.path.join(self._tmpdir.name, "state.json"))
        self.fake_redis = FakeRedisClient()
        self.redis_store = RedisStore()
        self.redis_store._client = self.fake_redis
        self.redis_store._disabled = False
        self.orch.sessions.redis = self.redis_store
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def tearDown(self):
        self._tmpdir.cleanup()

    def _persisted_blob(self) -> dict:
        raw = self.fake_redis.get("orchestrator:config:settings")
        self.assertIsNotNone(raw, "settings were not written to the Redis blob")
        return json.loads(raw)


class TestLlamaServerPinSettingsApi(_RedisBackedSettingsTest):
    """GET/PUT surface, validation, and persistence of the binary pin."""

    def test_get_settings_exposes_both_fields_empty_by_default(self):
        res = self.client.get("/api/settings/orchestrator", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("deployment", data)
        self.assertIn("llama_server_binary_url", data["deployment"])
        self.assertIn("llama_server_binary_sha256", data["deployment"])
        self.assertEqual(data["deployment"]["llama_server_binary_url"], "")
        self.assertEqual(data["deployment"]["llama_server_binary_sha256"], "")

    def test_put_flat_sets_echoes_and_persists(self):
        res = self.client.put(
            "/api/settings/orchestrator",
            headers=self.headers,
            json={
                "llama_server_binary_url": VALID_URL,
                "llama_server_binary_sha256": VALID_SHA,
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["deployment"]["llama_server_binary_url"], VALID_URL)
        self.assertEqual(body["deployment"]["llama_server_binary_sha256"], VALID_SHA)

        # Hot-reloaded onto the live runtime settings AND the threaded config.
        self.assertEqual(self.orch.runtime_settings.llama_server_binary_url, VALID_URL)
        self.assertEqual(self.orch.runtime_settings.llama_server_binary_sha256, VALID_SHA)
        self.assertEqual(self.orch.config.llama_server_binary_url, VALID_URL)
        self.assertEqual(self.orch.config.llama_server_binary_sha256, VALID_SHA)

        # Force a deterministic, synchronous save so the assertions below never
        # race the endpoint's executor-offloaded write.
        self.orch.save_state()

        blob = self._persisted_blob()
        self.assertEqual(blob["llama_server_binary_url"], VALID_URL)
        self.assertEqual(blob["llama_server_binary_sha256"], VALID_SHA)

        # ...and to the on-disk state file.
        _, _, settings = self.orch.state.load()
        self.assertEqual(settings["runtime_settings"]["llama_server_binary_url"], VALID_URL)
        self.assertEqual(settings["runtime_settings"]["llama_server_binary_sha256"], VALID_SHA)

    def test_put_nested_under_deployment_category(self):
        res = self.client.put(
            "/api/settings/orchestrator",
            headers=self.headers,
            json={"deployment": {"llama_server_binary_sha256": VALID_SHA}},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.orch.runtime_settings.llama_server_binary_sha256, VALID_SHA)

    def test_put_rejects_malformed_sha(self):
        for bad in ("xyz", "a" * 63, "a" * 65, "g" * 64, "  " + "a" * 63):
            res = self.client.put(
                "/api/settings/orchestrator",
                headers=self.headers,
                json={"llama_server_binary_sha256": bad},
            )
            self.assertEqual(res.status_code, 400, f"sha={bad!r}")
            self.assertIn("llama_server_binary_sha256", res.json()["detail"])
        # Nothing partial persisted: runtime + config still empty.
        self.assertEqual(self.orch.runtime_settings.llama_server_binary_sha256, "")

    def test_put_rejects_malformed_url(self):
        for bad in ("ftp://example.com/x", "example.com/x", "htp://x", "file:///x"):
            res = self.client.put(
                "/api/settings/orchestrator",
                headers=self.headers,
                json={"llama_server_binary_url": bad},
            )
            self.assertEqual(res.status_code, 400, f"url={bad!r}")
            self.assertIn("llama_server_binary_url", res.json()["detail"])

    def test_put_accepts_empty_to_clear_and_valid_sha(self):
        # Seed a valid pin first.
        self.client.put(
            "/api/settings/orchestrator",
            headers=self.headers,
            json={
                "llama_server_binary_url": VALID_URL,
                "llama_server_binary_sha256": VALID_SHA,
            },
        )
        # Clearing is allowed (empty strings) and mirrored onto config.
        res = self.client.put(
            "/api/settings/orchestrator",
            headers=self.headers,
            json={"llama_server_binary_url": "", "llama_server_binary_sha256": ""},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.orch.runtime_settings.llama_server_binary_sha256, "")
        self.assertEqual(self.orch.runtime_settings.llama_server_binary_url, "")
        self.assertEqual(self.orch.config.llama_server_binary_sha256, "")

    def test_put_accepts_uppercase_hex(self):
        upper = "A" * 64
        res = self.client.put(
            "/api/settings/orchestrator",
            headers=self.headers,
            json={"llama_server_binary_sha256": upper},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.orch.runtime_settings.llama_server_binary_sha256, upper)


class TestLlamaServerPinStartupOverlay(unittest.TestCase):
    """The persisted Redis blob is re-overlaid onto runtime settings at startup."""

    def test_startup_restores_pin_from_redis_and_copies_to_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_redis = FakeRedisClient()
            redis_store = RedisStore()
            redis_store._client = fake_redis
            redis_store._disabled = False
            # Seed the shared settings blob as a previous process would have.
            redis_store.set_json(
                "orchestrator:config:settings",
                {
                    "llama_server_binary_url": VALID_URL,
                    "llama_server_binary_sha256": VALID_SHA,
                },
                ttl=None,
            )

            cfg = _config()
            # Config defaults are empty; only the Redis blob carries the pin.
            self.assertEqual(cfg.llama_server_binary_sha256, "")

            orch = Orchestrator()
            orch.state = StateManager(os.path.join(tmpdir, "state.json"))

            with patch("Orchestrator.worker_pool.RedisStore", return_value=redis_store), \
                 patch.object(orch, "_load_config", return_value=cfg), \
                 patch.object(orch, "_build_notebook_generator", return_value=MagicMock()), \
                 patch.object(orch, "start_background_tasks", MagicMock()), \
                 patch.object(orch, "discover_existing_deployments", new=AsyncMock()):
                asyncio.run(orch.startup())

            self.assertEqual(orch.runtime_settings.llama_server_binary_url, VALID_URL)
            self.assertEqual(orch.runtime_settings.llama_server_binary_sha256, VALID_SHA)
            # ...and threaded onto the config used to build notebooks.
            self.assertEqual(orch.config.llama_server_binary_url, VALID_URL)
            self.assertEqual(orch.config.llama_server_binary_sha256, VALID_SHA)


class TestLlamaServerPinDeployGate(unittest.TestCase):
    """A model deployment cannot start without a configured SHA256."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.config = _config()
        self.orch = Orchestrator()
        self.orch.config = self.config
        self.orch.state = StateManager(os.path.join(self._tmpdir.name, "state.json"))
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = {"cells": []}
        self.orch.kaggle = MagicMock()
        self.orch.kaggle.upload_notebook = AsyncMock(
            return_value=("slug-1", "https://kaggle.com/code/u/slug-1")
        )
        self.orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=time.time())
        self.orch.accounts["acc-1"] = AccountState(
            username="acc-1", kaggle_api_token="KGAT_tok", gpu_quota_remaining_seconds=72000
        )
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def tearDown(self):
        self._tmpdir.cleanup()

    def _set_pin(self):
        self.orch.runtime_settings.llama_server_binary_sha256 = VALID_SHA
        self.config.llama_server_binary_sha256 = VALID_SHA

    def test_create_deployment_rejects_empty_sha(self):
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                self.orch.create_deployment(
                    account_id="acc-1", model_repo="r/m", model_file="m.gguf"
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("llama-server binary SHA256 is not set", ctx.exception.detail)
        self.assertIn("Orchestrator Settings", ctx.exception.detail)
        self.orch.kaggle.upload_notebook.assert_not_awaited()

    def test_create_deployment_proceeds_with_valid_sha(self):
        self._set_pin()
        dep = asyncio.run(
            self.orch.create_deployment(
                account_id="acc-1", model_repo="r/m", model_file="m.gguf"
            )
        )
        self.assertIsNotNone(dep)
        self.assertEqual(dep.workload_type, WORKLOAD_TYPE_MODEL)
        self.orch.kaggle.upload_notebook.assert_awaited_once()

    def test_script_workload_is_exempt_from_the_gate(self):
        self.orch.deployments = {}
        dep = asyncio.run(
            self.orch.create_deployment(
                account_id="acc-1",
                workload_type=WORKLOAD_TYPE_SCRIPT,
                workload_spec={"script_source": "print('hi')"},
            )
        )
        self.assertIsNotNone(dep)
        self.assertEqual(dep.workload_type, WORKLOAD_TYPE_SCRIPT)

    def test_http_endpoint_returns_400_without_pin(self):
        res = self.client.post(
            "/api/deployments",
            headers=self.headers,
            json={
                "account_id": "acc-1",
                "workload_type": "model",
                "model_repo": "r/m",
                "model_file": "m.gguf",
                "model_name": "m",
            },
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("llama-server binary SHA256 is not set", res.json()["detail"])

    def test_bulk_deployment_rejects_empty_sha_early(self):
        with self.assertRaises(HTTPException) as ctx:
            self.orch.create_bulk_deployment_job(
                {"count": 1, "model_repo": "r/m", "model_file": "m.gguf", "model_name": "m"}
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("llama-server binary SHA256 is not set", ctx.exception.detail)
        # No job was ever queued.
        self.assertEqual(self.orch.deployment_jobs, {})

    def test_restart_of_model_deployment_rejects_empty_sha(self):
        self._set_pin()
        dep = DeploymentState(
            deployment_id="dep-restart",
            account_id="acc-1",
            model_name="m",
            model_repo="r/m",
            model_file="m.gguf",
            notebook_id="orchestrated-inference-dep-restart",
            notebook_status="stopped",
        )
        self.orch.deployments[dep.deployment_id] = dep
        self.orch._index_deployment(dep)
        # Clear the pin after the deployment already exists.
        self.orch.runtime_settings.llama_server_binary_sha256 = ""

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.orch.restart_deployment("dep-restart"))
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("llama-server binary SHA256 is not set", ctx.exception.detail)
        # A script/notebook record is exempt even with no pin.
        script_dep = DeploymentState(
            deployment_id="dep-script",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_SCRIPT,
            workload_spec={"script_source": "print('hi')"},
            notebook_status="stopped",
        )
        self.orch.deployments["dep-script"] = script_dep
        self.orch._index_deployment(script_dep)
        restarted = asyncio.run(self.orch.restart_deployment("dep-script"))
        self.assertIs(restarted, script_dep)

    def test_watchdog_survives_a_missing_pin(self):
        """The persistent auto-restart loop logs the 400 instead of crashing."""
        dep = DeploymentState(
            deployment_id="dep-persistent",
            account_id="acc-1",
            model_name="m",
            model_repo="r/m",
            model_file="m.gguf",
            notebook_status="stopped",
            is_persistent=True,
            created_at=time.time(),
        )
        self.orch.deployments[dep.deployment_id] = dep
        self.orch._index_deployment(dep)
        self.orch.websocket.broadcast = AsyncMock()
        # Empty pin: the restart attempt must fail gracefully.
        asyncio.run(self.orch._auto_restart_persistent_deployments())
        self.assertIn("llama-server binary SHA256 is not set", dep.auto_restart_last_error or "")
        self.assertNotIn("dep-persistent", self.orch._restarting_deployment_ids)


class TestLlamaServerPinNotebookInjection(unittest.TestCase):
    """The configured URL/SHA are emitted into the generated model notebook."""

    def setUp(self):
        self.generator = NotebookGenerator(
            worker_script_source="print('worker running')",
            llama_server_binary_source="# binary module",
            llama_server_supervisor_source="# supervisor module",
            llama_server_client_source="# client module",
        )

    def _generate(self, config: OrchestratorConfig) -> dict:
        dep = DeploymentState(
            deployment_id="dep-pin-1",
            account_id="acc-1",
            model_name="Qwen-Test",
            model_repo="Qwen/Qwen3-8B-GGUF",
            model_file="Qwen3-8B-Q4_K_M.gguf",
            workload_type=WORKLOAD_TYPE_MODEL,
        )
        return self.generator.generate(dep, config)

    def test_injects_configured_url_and_sha(self):
        config = _config()
        config.llama_server_binary_url = VALID_URL
        config.llama_server_binary_sha256 = VALID_SHA

        nb = self._generate(config)
        env_cell = next(
            "".join(c["source"]) for c in nb["cells"] if c.get("id") == "config-cell"
        )
        self.assertIn('"LLAMA_SERVER_URL"', env_cell)
        self.assertIn('"LLAMA_SERVER_SHA256"', env_cell)

        env = _env_from_notebook(nb)
        self.assertEqual(env["LLAMA_SERVER_URL"], VALID_URL)
        self.assertEqual(env["LLAMA_SERVER_SHA256"], VALID_SHA)

    def test_empty_defaults_emit_empty_strings(self):
        env = _env_from_notebook(self._generate(_config()))
        self.assertEqual(env["LLAMA_SERVER_URL"], "")
        self.assertEqual(env["LLAMA_SERVER_SHA256"], "")


class TestLlamaServerPinRuntimeSettingsDefaults(unittest.TestCase):
    """The dataclass fields exist with safe empty defaults on both structures."""

    def test_defaults_are_empty_strings(self):
        settings = OrchestratorRuntimeSettings()
        self.assertEqual(settings.llama_server_binary_url, "")
        self.assertEqual(settings.llama_server_binary_sha256, "")
        cfg = OrchestratorConfig(inference_client_file="/tmp/dummy")
        self.assertEqual(cfg.llama_server_binary_url, "")
        self.assertEqual(cfg.llama_server_binary_sha256, "")


if __name__ == "__main__":
    unittest.main()
