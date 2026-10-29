"""
tests/test_orchestrator_jev.py
================================================================================
Orchestrator-side coverage for Jev / TypeSafe "System One" mode support.

The orchestrator exposes a deployment toggle ``enable_jev`` that (a) injects
``ENABLE_JEV=1/0`` into the worker notebook environment and (b) validates the
key as a strict boolean on the bulk-deployment path. Naming mirrors the
existing ``enable_embeddings`` / ``ENABLE_EMBEDDINGS`` pair.

  1. ModelWorkloadLauncher emits ``ENABLE_JEV="1"`` when ``enable_jev`` is true.
  2. ``enable_jev`` absent (or false) emits ``ENABLE_JEV="0"``.
  3. ``enable_jev`` is independent of ``enable_embeddings``.
  4. ``_validate_deployment_config`` (reached via create_bulk_deployment_job /
     POST /api/bulk-deployments) rejects a non-boolean ``enable_jev`` (400),
     matching the ``enable_embeddings`` behaviour.
"""

import os
import sys
import unittest

# Ensure repo root and Orchestrator on sys.path (mirrors the sibling suites).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import (  # noqa: E402
    DeploymentState,
    OrchestratorConfig,
    WORKLOAD_TYPE_MODEL,
)
from Orchestrator.deployment import NotebookGenerator  # noqa: E402
from Orchestrator.server import create_app  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402


SECRET = "jev_test_secret"


def _config() -> OrchestratorConfig:
    return OrchestratorConfig(
        proxy_url="http://127.0.0.1:8000",
        proxy_shared_secret=SECRET,
        orchestrator_api_shared_secret=SECRET,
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


class TestModelLauncherJevEnv(unittest.TestCase):
    """ModelWorkloadLauncher must translate enable_jev into ENABLE_JEV."""

    def setUp(self):
        self.config = _config()
        self.generator = NotebookGenerator(
            worker_script_source="print('worker running')",
            llama_server_binary_source="# binary module",
            llama_server_supervisor_source="# supervisor module",
            llama_server_client_source="# client module",
        )

    def _generate(self, **config_overrides):
        dep = DeploymentState(
            deployment_id="dep-jev-1",
            account_id="acc-1",
            model_name="Qwen-Test",
            model_repo="Qwen/Qwen3-8B-GGUF",
            model_file="Qwen3-8B-Q4_K_M.gguf",
            workload_type=WORKLOAD_TYPE_MODEL,
            config=dict(config_overrides) if config_overrides else None,
        )
        return self.generator.generate(dep, self.config)

    def test_enable_jev_true_sets_env_to_one(self):
        nb = self._generate(enable_jev=True)
        env_cell = next(
            "".join(c["source"]) for c in nb["cells"] if c.get("id") == "config-cell"
        )
        self.assertIn('"ENABLE_JEV": "1"', env_cell)
        self.assertEqual(_env_from_notebook(nb)["ENABLE_JEV"], "1")

    def test_enable_jev_absent_sets_env_to_zero(self):
        nb = self._generate()
        env_cell = next(
            "".join(c["source"]) for c in nb["cells"] if c.get("id") == "config-cell"
        )
        self.assertIn('"ENABLE_JEV": "0"', env_cell)
        self.assertEqual(_env_from_notebook(nb)["ENABLE_JEV"], "0")

    def test_enable_jev_false_sets_env_to_zero(self):
        nb = self._generate(enable_jev=False)
        self.assertEqual(_env_from_notebook(nb)["ENABLE_JEV"], "0")

    def test_enable_jev_is_independent_of_enable_embeddings(self):
        nb = self._generate(enable_jev=True, enable_embeddings=False)
        env = _env_from_notebook(nb)
        self.assertEqual(env["ENABLE_JEV"], "1")
        self.assertEqual(env["ENABLE_EMBEDDINGS"], "0")

        nb2 = self._generate(enable_jev=False, enable_embeddings=True)
        env2 = _env_from_notebook(nb2)
        self.assertEqual(env2["ENABLE_JEV"], "0")
        self.assertEqual(env2["ENABLE_EMBEDDINGS"], "1")


class TestJevConfigValidation(unittest.TestCase):
    """A non-boolean enable_jev must be rejected with 400, like enable_embeddings."""

    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = _config()
        # Model bulk deployments require a pinned llama-server SHA256.
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.orch.config.llama_server_binary_sha256 = "a" * 64
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}
        self.base = {
            "count": 1,
            "model_repo": "r/m",
            "model_file": "m.gguf",
            "model_name": "m",
        }

    def _post(self, payload):
        return self.client.post(
            "/api/bulk-deployments", headers=self.headers, json=payload
        )

    def test_create_bulk_deployment_job_rejects_non_bool_enable_jev(self):
        for bad in ("true", "false", 0, 1, [], {}):
            with self.assertRaises(HTTPException) as ctx:
                self.orch.create_bulk_deployment_job(
                    {**self.base, "config": {"enable_jev": bad}}
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("enable_jev", ctx.exception.detail)

    def test_create_bulk_deployment_job_rejects_non_bool_in_workload_spec(self):
        with self.assertRaises(HTTPException) as ctx:
            self.orch.create_bulk_deployment_job(
                {
                    **self.base,
                    "workload_spec": {
                        "model_repo": "r/m",
                        "model_file": "m.gguf",
                        "config": {"enable_jev": "yes"},
                    },
                }
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("enable_jev", ctx.exception.detail)

    def test_http_endpoint_rejects_non_bool_enable_jev(self):
        for bad in ("true", 1, {}, []):
            res = self._post({**self.base, "config": {"enable_jev": bad}})
            self.assertEqual(res.status_code, 400, f"enable_jev={bad!r}")
            self.assertIn("enable_jev", res.json()["detail"])

    def test_http_endpoint_accepts_boolean_enable_jev(self):
        res = self._post({**self.base, "config": {"enable_jev": True}})
        self.assertEqual(res.status_code, 202)

        res = self._post({**self.base, "config": {"enable_jev": False}})
        self.assertEqual(res.status_code, 202)


if __name__ == "__main__":
    unittest.main()
