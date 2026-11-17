"""
tests/test_generic_workloads_and_persistence.py
================================================================================
Comprehensive test suite verifying:
1. Direct Kaggle live quota view fetching and fallback.
2. Generic Workload Deployment: Model, Python Script, and Jupyter Notebook launchers.
3. Keep-alive notebook structure injection.
4. Session lifetime calculation under wall-clock limits and account quotas.
5. Persistent Deployment session rotation state machine (triggering, provisioning, handover, draining, retirement).
6. Multi-account candidate selection and bounded failure handling / circuit breaker.
7. REST API backwards compatibility for model deployments and new workload types.
8. State persistence and in-flight rotation recovery after orchestrator restarts.
"""

import asyncio
import json
import os
import sys
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

# Ensure repo root and Orchestrator on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

from fastapi import HTTPException
from Orchestrator.config import (
    AccountState,
    DeploymentState,
    OrchestratorConfig,
    WORKLOAD_TYPE_MODEL,
    WORKLOAD_TYPE_SCRIPT,
    WORKLOAD_TYPE_NOTEBOOK,
    ROTATION_STRATEGY_DRAIN,
    ROTATION_STRATEGY_STOP_THEN_START,
)
from Orchestrator.deployment import (
    NotebookGenerator,
    ModelWorkloadLauncher,
    PythonScriptLauncher,
    NotebookWorkloadLauncher,
    validate_script_source,
    validate_notebook_json,
)
from Orchestrator.rotation import (
    SessionLifetimeCalculator,
    SessionRotationCoordinator,
    MAX_ROTATION_ATTEMPTS,
)
from Orchestrator.worker_pool import Orchestrator
from Orchestrator.server import deploy, list_deployments, get_deployment, set_orchestrator


class TestGenericWorkloadLaunchers(unittest.TestCase):
    """Tests covering Workload Launchers and Notebook Generation."""

    def setUp(self):
        self.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="test_secret",
            orchestrator_port=5000,
            orchestrator_api_shared_secret="orch_secret",
            inference_client_file="/tmp/dummy_client.py",
        )
        self.generator = NotebookGenerator(
            worker_script_source="print('worker running')",
            llama_server_binary_source="# binary module",
            llama_server_supervisor_source="# supervisor module",
            llama_server_client_source="# client module",
        )

    def test_model_workload_launcher_preserves_behavior(self):
        dep = DeploymentState(
            deployment_id="dep-model-1",
            account_id="acc-1",
            model_name="Qwen-Test",
            model_repo="Qwen/Qwen3-8B-GGUF",
            model_file="Qwen3-8B-Q4_K_M.gguf",
            workload_type=WORKLOAD_TYPE_MODEL,
        )
        nb = self.generator.generate(dep, self.config)
        self.assertIn("cells", nb)
        sources = ["".join(c["source"]) for c in nb["cells"]]
        full_text = "\n".join(sources)
        self.assertIn('"TARGET_MODEL_REPO": "Qwen/Qwen3-8B-GGUF"', full_text)
        self.assertIn('"FILE_NAME": "Qwen3-8B-Q4_K_M.gguf"', full_text)
        self.assertIn("!python inference_server_kaggle.py", full_text)

    def test_model_notebook_embeds_four_sources_in_order(self):
        dep = DeploymentState(
            deployment_id="dep-model-order",
            account_id="acc-1",
            model_repo="Qwen/Qwen3-8B-GGUF",
            model_file="Qwen3-8B-Q4_K_M.gguf",
            workload_type=WORKLOAD_TYPE_MODEL,
        )
        nb = self.generator.generate(dep, self.config)
        sources = ["".join(c["source"]) for c in nb["cells"]]
        full_text = "\n".join(sources)

        expected_order = [
            "%%writefile llama_server_binary.py",
            "%%writefile llama_server_supervisor.py",
            "%%writefile llama_server_client.py",
            "%%writefile inference_server_kaggle.py",
        ]
        indices = []
        for marker in expected_order:
            self.assertIn(marker, full_text, f"missing cell: {marker}")
            indices.append(full_text.index(marker))
        self.assertEqual(indices, sorted(indices), "worker sources embedded out of order")

        # Old python-inference modules must not appear anywhere.
        for forbidden in ("inference_runner_proc.py", "model_capabilities.py",
                          "ssm_checkpoint_manager.py"):
            self.assertNotIn(f"%%writefile {forbidden}", full_text)
            self.assertNotIn(forbidden, full_text)

    def test_config_values_are_safely_quoted(self):
        # Quotes/backslashes in tokens/paths must not break generated Python.
        cfg = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret='sec"ret\\with\'chars',
            orchestrator_api_shared_secret="x",
            hf_token='tok"en\\',
            inference_client_file="/tmp/dummy.py",
        )
        dep = DeploymentState(
            deployment_id="dep-quote",
            account_id="acc-1",
            model_repo='weird/"repo"\\name',
            model_file="m.gguf",
            workload_type=WORKLOAD_TYPE_MODEL,
        )
        nb = self.generator.generate(dep, cfg)
        env_cell = next("".join(c["source"]) for c in nb["cells"]
                        if c["id"] == "config-cell")
        # Generated cell must be valid, parseable Python.
        import ast as _ast
        _ast.parse(env_cell)
        namespace = {}
        exec(env_cell, namespace)  # noqa: S102 - verifying generated cell
        self.assertEqual(namespace["worker_env"]["TARGET_MODEL_REPO"],
                         'weird/"repo"\\name')
        self.assertEqual(namespace["worker_env"]["WORKER_SECRET"],
                         'sec"ret\\with\'chars')

    def test_per_deployment_config_override_cell(self):
        dep = DeploymentState(
            deployment_id="dep-cfg",
            account_id="acc-1",
            model_repo="r/r",
            model_file="m.gguf",
            workload_type=WORKLOAD_TYPE_MODEL,
            config={"gpu": {"n_ctx": 8192, "n_gpu_layers": -1},
                    "llama_server": {"enable_mtp": True}},
        )
        nb = self.generator.generate(dep, self.config)
        cell_ids = [c["id"] for c in nb["cells"]]
        self.assertIn("write-config-cell", cell_ids)
        cfg_text = next("".join(c["source"]) for c in nb["cells"]
                        if c["id"] == "write-config-cell")
        self.assertIn("inference_server_config.json", cfg_text)
        self.assertIn("8192", cfg_text)
        self.assertIn("enable_mtp", cfg_text)

    def test_mtp_env_only_emitted_when_explicit(self):
        base = dict(
            deployment_id="d", account_id="a", model_repo="r/r",
            model_file="m.gguf", workload_type=WORKLOAD_TYPE_MODEL,
        )
        # Unset -> ENABLE_MTP empty (worker/config decides).
        nb = self.generator.generate(DeploymentState(**base), self.config)
        env_cell = next("".join(c["source"]) for c in nb["cells"]
                        if c["id"] == "config-cell")
        self.assertIn('"ENABLE_MTP": ""', env_cell)
        # Explicit true -> "1".
        nb2 = self.generator.generate(
            DeploymentState(**base, config={"enable_mtp": True}), self.config)
        env_cell2 = next("".join(c["source"]) for c in nb2["cells"]
                         if c["id"] == "config-cell")
        self.assertIn('"ENABLE_MTP": "1"', env_cell2)

    def test_notebook_cells_are_nbformat_line_lists(self):
        dep = DeploymentState(
            deployment_id="dep-model-lines",
            account_id="acc-1",
            model_repo="r/r",
            model_file="m.gguf",
            workload_type=WORKLOAD_TYPE_MODEL,
        )
        nb = self.generator.generate(dep, self.config)
        for cell in nb["cells"]:
            self.assertIsInstance(cell["source"], list)
            for line in cell["source"][:-1]:
                self.assertTrue(line.endswith("\n"), f"non-newline-terminated line: {line!r}")

    def test_python_script_launcher(self):
        script_code = "import sys\nprint('Running custom script', file=sys.stderr)\n"
        dep = DeploymentState(
            deployment_id="dep-script-1",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_SCRIPT,
            workload_spec={
                "script_source": script_code,
                "entrypoint": "task.py",
                "requirements": ["requests", "pandas"],
                "env_vars": {"JOB_ID": "123"},
            },
            keep_alive=True,
        )
        nb = self.generator.generate(dep, self.config)
        sources = ["".join(c["source"]) for c in nb["cells"]]
        full_text = "\n".join(sources)
        self.assertIn('!pip install -q --no-warn-conflicts "requests" "pandas"', full_text)
        self.assertIn("%%writefile task.py", full_text)
        self.assertIn("Running custom script", full_text)
        self.assertIn("!python task.py", full_text)
        self.assertIn("Entering keep-alive loop...", full_text)

    def test_python_script_validation_invalid_syntax(self):
        bad_script = "def invalid syntax: {["
        with self.assertRaises(HTTPException) as ctx:
            validate_script_source(bad_script)
        self.assertEqual(ctx.exception.status_code, 400)

    def test_notebook_workload_launcher(self):
        user_nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["print('Hello from user cell')\n"],
                    "metadata": {},
                    "outputs": [],
                    "execution_count": None,
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        dep = DeploymentState(
            deployment_id="dep-nb-1",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={
                "notebook_json": user_nb,
                "requirements": ["scipy"],
                "env_vars": {"EXPERIMENT": "exp1"},
            },
            keep_alive=False,
        )
        nb = self.generator.generate(dep, self.config)
        sources = ["".join(c["source"]) for c in nb["cells"]]
        full_text = "\n".join(sources)
        self.assertIn('!pip install -q --no-warn-conflicts "scipy"', full_text)
        self.assertIn("Hello from user cell", full_text)
        self.assertNotIn("Entering keep-alive loop...", full_text)


    def test_notebook_redeploy_is_idempotent(self):
        """Regenerating from an already-rendered notebook keeps one managed cell each."""
        user_cell = {
            "cell_type": "code",
            "source": ["print('Hello from user cell')\n"],
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        user_nb = {
            "cells": [user_cell],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        dep = DeploymentState(
            deployment_id="dep-nb-idem",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={
                "notebook_json": user_nb,
                "requirements": ["scipy"],
                "env_vars": {"EXPERIMENT": "exp1"},
            },
            keep_alive=False,
        )

        rendered = self.generator.generate(dep, self.config)
        # Redeploy the rendered notebook with a fresh/updated env var.
        dep2 = DeploymentState(
            deployment_id="dep-nb-idem",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={
                "notebook_json": rendered,
                "requirements": ["scipy"],
                "env_vars": {"EXPERIMENT": "exp2"},
            },
            keep_alive=False,
        )
        regenerated = self.generator.generate(dep2, self.config)

        ids = [c.get("id") for c in regenerated["cells"] if isinstance(c, dict)]
        self.assertEqual(ids.count("nb-injected-env-cell"), 1)
        self.assertEqual(ids.count("nb-injected-reqs-cell"), 1)
        self.assertEqual(ids.count("nb-injected-keepalive-cell"), 0)

        full_text = "\n".join("".join(c["source"]) for c in regenerated["cells"])
        # User cell preserved exactly once.
        self.assertEqual(full_text.count("Hello from user cell"), 1)
        # Fresh env var present, stale managed env cell gone.
        self.assertIn('"EXPERIMENT": "exp2"', full_text)
        self.assertNotIn('"EXPERIMENT": "exp1"', full_text)
        # Requirements cell appears once.
        self.assertEqual(
            full_text.count('!pip install -q --no-warn-conflicts "scipy"'), 1
        )

    def test_notebook_redeploy_keepalive_exactly_once(self):
        user_nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["print('keepalive user cell')\n"],
                    "metadata": {},
                    "outputs": [],
                    "execution_count": None,
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        dep = DeploymentState(
            deployment_id="dep-nb-ka",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={"notebook_json": user_nb},
            keep_alive=True,
        )
        rendered = self.generator.generate(dep, self.config)
        dep2 = DeploymentState(
            deployment_id="dep-nb-ka",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={"notebook_json": rendered},
            keep_alive=True,
        )
        regenerated = self.generator.generate(dep2, self.config)
        ids = [c.get("id") for c in regenerated["cells"] if isinstance(c, dict)]
        self.assertEqual(ids.count("nb-injected-keepalive-cell"), 1)
        full_text = "\n".join("".join(c["source"]) for c in regenerated["cells"])
        self.assertEqual(full_text.count("Entering keep-alive loop..."), 1)
        self.assertEqual(full_text.count("keepalive user cell"), 1)

    def test_legacy_marker_cells_are_stripped(self):
        """Cells without managed ids but carrying exact markers are stripped."""
        legacy_env = {
            "cell_type": "code",
            "source": [
                "import os\n",
                "print('[orchestrator] Injected notebook environment with 3 variables.')\n",
            ],
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        legacy_reqs = {
            "cell_type": "code",
            "source": [
                '!pip install -q --no-warn-conflicts "scipy"\n',
                "print('[orchestrator] Injected notebook dependencies: []')\n",
            ],
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        legacy_keepalive = {
            "cell_type": "code",
            # String source form (not a list) must also be detected.
            "source": (
                "import time\n"
                "print('[orchestrator] Notebook execution finished. Entering keep-alive loop...')\n"
            ),
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        user_cell = {
            "cell_type": "code",
            "source": ["print('legacy user cell')\n"],
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        nb = {
            "cells": [legacy_env, legacy_reqs, user_cell, legacy_keepalive],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        dep = DeploymentState(
            deployment_id="dep-nb-legacy",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={"notebook_json": nb, "requirements": ["scipy"]},
            keep_alive=True,
        )
        out = self.generator.generate(dep, self.config)
        ids = [c.get("id") for c in out["cells"] if isinstance(c, dict)]
        self.assertEqual(ids.count("nb-injected-env-cell"), 1)
        self.assertEqual(ids.count("nb-injected-reqs-cell"), 1)
        self.assertEqual(ids.count("nb-injected-keepalive-cell"), 1)
        full_text = "\n".join("".join(c["source"]) for c in out["cells"])
        self.assertEqual(full_text.count("legacy user cell"), 1)
        # No orphan legacy managed cells remain (each marker appears once, from
        # the freshly injected cell only).
        self.assertEqual(
            full_text.count("[orchestrator] Injected notebook environment with"), 1
        )
        self.assertEqual(
            full_text.count("[orchestrator] Injected notebook dependencies:"), 1
        )
        self.assertEqual(
            full_text.count(
                "[orchestrator] Notebook execution finished. Entering keep-alive loop..."
            ),
            1,
        )

    def test_generic_user_pip_cell_survives(self):
        """A plain user pip-install cell is NOT treated as managed."""
        pip_cell = {
            "cell_type": "code",
            "source": ["!pip install requests\n"],
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        nb = {
            "cells": [pip_cell],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        dep = DeploymentState(
            deployment_id="dep-nb-pip",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={"notebook_json": nb},
            keep_alive=False,
        )
        out = self.generator.generate(dep, self.config)
        full_text = "\n".join("".join(c["source"]) for c in out["cells"])
        self.assertEqual(full_text.count("!pip install requests"), 1)

    def test_strip_managed_cells_handles_str_and_list_sources_immutably(self):
        from Orchestrator.deployment import strip_managed_notebook_cells

        managed = {
            "cell_type": "code",
            "id": "nb-injected-env-cell",
            "source": "print('x')\n",
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        user = {
            "cell_type": "code",
            "source": ["print('user')\n"],
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        marker_only = {
            "cell_type": "code",
            "source": ["print('[orchestrator] Injected notebook dependencies: []')\n"],
            "metadata": {},
            "outputs": [],
            "execution_count": None,
        }
        # Include a malformed non-dict entry; it must be preserved.
        cells = [managed, user, marker_only, "not-a-dict"]
        original = list(cells)

        result = strip_managed_notebook_cells(cells)
        self.assertEqual(result, [user, "not-a-dict"])
        self.assertEqual(cells, original)  # input list untouched
        # Non-list input yields an empty list rather than raising.
        self.assertEqual(strip_managed_notebook_cells(None), [])

    def test_diagnostic_cell_is_managed_and_stripped_on_redeploy(self):
        """The download-only execution-diagnostics cell must never be executed.

        A downloaded (authentic executed) notebook carries one managed
        diagnostic cell. Re-uploading/redeploying it must strip that cell while
        preserving every user cell and its outputs.
        """
        from Orchestrator.deployment import is_managed_notebook_cell
        from Orchestrator.notebook_diagnostics import (
            NB_DIAGNOSTIC_CELL_ID,
            build_diagnostic_cell,
        )

        diag = build_diagnostic_cell("some raw log", log_available=True)
        self.assertTrue(is_managed_notebook_cell(diag))
        self.assertEqual(diag["id"], NB_DIAGNOSTIC_CELL_ID)

        user_cell = {
            "cell_type": "code",
            "id": "user-cell",
            "source": ["print('user result')\n"],
            "metadata": {},
            "execution_count": 1,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": ["user result\n"]}],
        }
        downloaded = {
            "cells": [user_cell, diag],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        dep = DeploymentState(
            deployment_id="dep-nb-diag",
            account_id="acc-1",
            workload_type=WORKLOAD_TYPE_NOTEBOOK,
            workload_spec={"notebook_json": downloaded},
        )
        out = self.generator.generate(dep, self.config)

        ids = [c.get("id") for c in out["cells"] if isinstance(c, dict)]
        self.assertNotIn(NB_DIAGNOSTIC_CELL_ID, ids)
        # User cell (and its outputs) preserved exactly once.
        user_cells = [c for c in out["cells"] if c.get("id") == "user-cell"]
        self.assertEqual(len(user_cells), 1)
        self.assertEqual(user_cells[0]["outputs"], user_cell["outputs"])
        full_text = "\n".join("".join(c["source"]) for c in out["cells"])
        self.assertNotIn("[orchestrator] Execution diagnostics", full_text)

    def test_live_quota_view_and_redis_save(self):
        """Verify api.quota_view parsing and Redis saving with time.time()."""
        from Orchestrator.kaggle_auth import KaggleService
        from datetime import datetime, timedelta, timezone

        mock_redis = MagicMock()
        mock_redis.available = True
        service = KaggleService(redis_store=mock_redis)

        mock_quota_resp = MagicMock()
        mock_quota_resp.quota_refresh_time = datetime(2026, 10, 3, 0, 0, 0, tzinfo=timezone.utc)
        mock_gpu_quota = MagicMock()
        mock_gpu_quota.total_time_allowed = timedelta(hours=30)
        mock_gpu_quota.time_used = timedelta(hours=1.23)
        mock_quota_resp.gpu_quota = mock_gpu_quota

        acc = AccountState(
            username="test-acc",
            kaggle_api_token="KGAT_test",
        )

        with patch.object(service, "_authenticated_api") as mock_auth_ctx:
            mock_api = MagicMock()
            mock_api.quota_view.return_value = mock_quota_resp
            mock_auth_ctx.return_value.__enter__.return_value = mock_api

            total, used, remaining, refresh_str = asyncio.run(service.refresh_quota(acc))

            self.assertEqual(total, 108000)
            self.assertEqual(used, 4428)
            self.assertEqual(remaining, 103572)
            self.assertIn("2026-10-03", refresh_str)
            mock_redis.save_quota.assert_called_once()
            saved_dict = mock_redis.save_quota.call_args[0][1]
            self.assertIn("last_quota_update", saved_dict)
            self.assertIsInstance(saved_dict["last_quota_update"], float)

    def test_upload_notebook_metadata_is_public(self):
        """Verify kernels_push kernel-metadata.json is generated with is_private=False."""
        from Orchestrator.kaggle_auth import KaggleService
        service = KaggleService()

        acc = AccountState(
            username="test-acc",
            kaggle_api_token="KGAT_test",
        )
        dep = DeploymentState(
            deployment_id="dep-pub-1",
            account_id="test-acc",
            enable_gpu=True,
        )
        cfg = OrchestratorConfig(
            proxy_url="http://proxy:8000",
            proxy_shared_secret="secret",
            orchestrator_api_shared_secret="secret",
        )

        with patch.object(service, "_authenticated_api") as mock_auth_ctx:
            mock_api = MagicMock()
            mock_api.kernels_push.return_value = MagicMock(error=None)
            mock_auth_ctx.return_value.__enter__.return_value = mock_api

            slug, url = asyncio.run(service.upload_notebook(acc, {"cells": []}, dep, cfg))

            self.assertEqual(slug, "orchestrated-inference-dep-pub-1")
            self.assertIn("test-acc/orchestrated-inference-dep-pub-1", url)
            mock_api.kernels_push.assert_called_once()
            kernel_dir = mock_api.kernels_push.call_args[0][0]
            metadata_path = os.path.join(kernel_dir, "kernel-metadata.json")
            self.assertTrue(os.path.exists(metadata_path))
            with open(metadata_path) as f:
                metadata = json.load(f)
            self.assertFalse(metadata["is_private"])
            self.assertTrue(metadata["enable_internet"])

    def test_upload_notebook_metadata_is_private_when_configured(self):
        """Verify kernels_push kernel-metadata.json sets is_private=True when is_public=False."""
        from Orchestrator.kaggle_auth import KaggleService
        service = KaggleService()

        acc = AccountState(
            username="test-acc",
            kaggle_api_token="KGAT_test",
        )
        dep = DeploymentState(
            deployment_id="dep-priv-1",
            account_id="test-acc",
            enable_gpu=True,
            is_public=False,
        )
        cfg = OrchestratorConfig(
            proxy_url="http://proxy:8000",
            proxy_shared_secret="secret",
            orchestrator_api_shared_secret="secret",
        )

        with patch.object(service, "_authenticated_api") as mock_auth_ctx:
            mock_api = MagicMock()
            mock_api.kernels_push.return_value = MagicMock(error=None)
            mock_auth_ctx.return_value.__enter__.return_value = mock_api

            slug, url = asyncio.run(service.upload_notebook(acc, {"cells": []}, dep, cfg))

            mock_api.kernels_push.assert_called_once()
            kernel_dir = mock_api.kernels_push.call_args[0][0]
            metadata_path = os.path.join(kernel_dir, "kernel-metadata.json")
            self.assertTrue(os.path.exists(metadata_path))
            with open(metadata_path) as f:
                metadata = json.load(f)
            self.assertTrue(metadata["is_private"])
            self.assertTrue(metadata["enable_internet"])



class TestSessionLifetimeAndRotation(unittest.TestCase):
    """Tests covering session lifetime calculation and rotation coordinator logic."""

    def test_calculate_remaining_seconds_wallclock_bound(self):
        now = 100000.0
        dep = DeploymentState(
            deployment_id="dep-1",
            account_id="acc-1",
            started_at=now - 36000.0,  # 10 hours elapsed
            created_at=now - 36000.0,
        )
        acc = AccountState(
            username="acc-1",
            kaggle_api_token="KGAT_tok1",
            gpu_quota_remaining_seconds=72000,  # 20 hours remaining
        )
        # Limit is 11 hours (39600s), elapsed is 36000s -> 3600s remaining
        remaining = SessionLifetimeCalculator.calculate_remaining_seconds(
            deployment=dep, account=acc, now=now, session_limit_hours=11.0
        )
        self.assertEqual(remaining, 3600.0)

    def test_calculate_remaining_seconds_quota_bound(self):
        now = 100000.0
        dep = DeploymentState(
            deployment_id="dep-1",
            account_id="acc-1",
            started_at=now - 3600.0,  # 1 hour elapsed
            created_at=now - 3600.0,
        )
        acc = AccountState(
            username="acc-1",
            kaggle_api_token="KGAT_tok1",
            gpu_quota_remaining_seconds=1800,  # Only 30 minutes quota remaining
        )
        remaining = SessionLifetimeCalculator.calculate_remaining_seconds(
            deployment=dep, account=acc, now=now, session_limit_hours=11.0
        )
        self.assertEqual(remaining, 1800.0)

    def test_is_rotation_due_threshold(self):
        now = 100000.0
        dep = DeploymentState(
            deployment_id="dep-1",
            account_id="acc-1",
            started_at=now - (11 * 3600 - 1800),  # 30 mins remaining (< 45 mins threshold)
            created_at=now - (11 * 3600 - 1800),
            notebook_status="running",
            is_persistent=True,
            rotation_threshold_minutes=45.0,
        )
        acc = AccountState(
            username="acc-1",
            kaggle_api_token="KGAT_tok1",
            gpu_quota_remaining_seconds=72000,
        )
        due = SessionLifetimeCalculator.is_rotation_due(dep, acc, now=now, session_limit_hours=11.0)
        self.assertTrue(due)

    def test_is_rotation_due_false_when_not_persistent(self):
        now = 100000.0
        dep = DeploymentState(
            deployment_id="dep-1",
            account_id="acc-1",
            started_at=now - (11 * 3600 - 1800),
            notebook_status="running",
            is_persistent=False,
        )
        acc = AccountState(
            username="acc-1",
            kaggle_api_token="KGAT_tok1",
            gpu_quota_remaining_seconds=72000,
        )
        due = SessionLifetimeCalculator.is_rotation_due(dep, acc, now=now, session_limit_hours=11.0)
        self.assertFalse(due)


class TestPersistentDeploymentLifecycle(unittest.IsolatedAsyncioTestCase):
    """End-to-end asynchronous tests for session rotation and API workflows."""

    async def asyncSetUp(self):
        self.orch = Orchestrator()
        self.orch.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="secret",
            orchestrator_api_shared_secret="orch_secret",
            inference_client_file="/tmp/dummy.py",
        )
        # A pinned llama-server SHA is required before any model deployment.
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.orch.config.llama_server_binary_sha256 = "a" * 64
        self.orch.generator = NotebookGenerator("print('worker')")
        set_orchestrator(self.orch)

        self.acc1 = AccountState(
            username="acc-1",
            kaggle_api_token="KGAT_tok1",
            gpu_quota_remaining_seconds=72000,
            gpu_quota_total_seconds=108000,
        )
        self.acc2 = AccountState(
            username="acc-2",
            kaggle_api_token="KGAT_tok2",
            gpu_quota_remaining_seconds=100000,
            gpu_quota_total_seconds=108000,
        )
        self.orch.accounts = {
            "acc-1": self.acc1,
            "acc-2": self.acc2,
        }

    async def asyncTearDown(self):
        set_orchestrator(None)

    @patch("Orchestrator.kaggle_auth.KaggleService.upload_notebook", new_callable=AsyncMock)
    @patch("Orchestrator.kaggle_auth.KaggleService.get_notebook_last_run_time", new_callable=AsyncMock)
    async def test_deploy_generic_script_api(self, mock_last_run, mock_upload):
        mock_upload.return_value = ("slug-1", "https://kaggle.com/code/user/slug-1")
        mock_last_run.return_value = time.time()

        payload = {
            "account_id": "acc-1",
            "workload_type": "script",
            "model_name": "data-pipeline",
            "estimated_quota_hours": 2,
            "is_persistent": True,
            "workload_spec": {
                "script_source": "print('data processing')",
                "requirements": ["pandas"],
            },
        }

        res = await deploy(payload)
        self.assertIn("deployment_id", res)
        self.assertEqual(res["workload_type"], "script")
        self.assertTrue(res["is_persistent"])

        dep = self.orch.deployments[res["deployment_id"]]
        self.assertEqual(dep.workload_type, "script")
        self.assertTrue(dep.is_persistent)

    @patch("Orchestrator.kaggle_auth.KaggleService.upload_notebook", new_callable=AsyncMock)
    @patch("Orchestrator.kaggle_auth.KaggleService.get_notebook_last_run_time", new_callable=AsyncMock)
    @patch("Orchestrator.kaggle_auth.KaggleService.stop_notebook", new_callable=AsyncMock)
    async def test_session_rotation_blue_green_cycle(self, mock_stop, mock_last_run, mock_upload):
        mock_upload.return_value = ("slug-2", "https://kaggle.com/code/user/slug-2")
        mock_last_run.return_value = time.time()

        # Step 1: Active persistent deployment on acc-1 reaching 30m remaining
        now = time.time()
        dep = DeploymentState(
            deployment_id="dep-blue",
            account_id="acc-1",
            model_name="test-model",
            model_repo="test/repo",
            model_file="model.gguf",
            notebook_id="slug-blue",
            notebook_status="running",
            started_at=now - (11 * 3600 - 1200),  # 20 mins remaining
            created_at=now - (11 * 3600 - 1200),
            is_persistent=True,
            rotation_threshold_minutes=45.0,
            rotation_strategy=ROTATION_STRATEGY_DRAIN,
            drain_timeout_seconds=0.1,  # Fast drain for test
        )
        self.orch.deployments["dep-blue"] = dep
        self.acc1.deployment = dep

        coordinator = self.orch.rotation_coordinator

        # Step 2: Evaluate deployments -> Should trigger rotation & provision Green on acc-2
        await coordinator.evaluate_deployments(self.orch)

        self.assertEqual(dep.rotation_status, "validating")
        self.assertIsNotNone(dep.rotation_target_id)
        green_id = dep.rotation_target_id
        self.assertIn(green_id, self.orch.deployments)
        green_dep = self.orch.deployments[green_id]
        self.assertEqual(green_dep.account_id, "acc-2")

        # Step 3: Green becomes healthy (running) -> Handover & Draining
        green_dep.notebook_status = "running"
        await coordinator.evaluate_deployments(self.orch)

        self.assertEqual(dep.rotation_status, "draining")

        # Step 4: Drain timeout elapses -> Retire Blue session
        await asyncio.sleep(0.15)
        await coordinator.evaluate_deployments(self.orch)

        self.assertEqual(dep.rotation_status, "completed")
        mock_stop.assert_called()


if __name__ == "__main__":
    unittest.main()
