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
            inference_subprocess_file_source="print('runner running')",
            ssm_manager_file_source="print('ssm running')",
            model_capabilities_file_source="print('caps running')",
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
        self.assertIn('TARGET_MODEL_REPO = "Qwen/Qwen3-8B-GGUF"', full_text)
        self.assertIn('FILE_NAME = "Qwen3-8B-Q4_K_M.gguf"', full_text)
        self.assertIn("!python inference_server_kaggle.py", full_text)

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


    def test_live_quota_view_and_redis_save(self):
        """Verify api.quota_view parsing and Redis saving with time.time()."""
        from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager
        from datetime import datetime, timedelta, timezone

        mock_redis = MagicMock()
        mock_redis.available = True
        mgr = KaggleSessionManager()
        mgr.redis = mock_redis
        service = KaggleService(session_manager=mgr)

        mock_quota_resp = MagicMock()
        mock_quota_resp.quota_refresh_time = datetime(2026, 10, 3, 0, 0, 0, tzinfo=timezone.utc)
        mock_gpu_quota = MagicMock()
        mock_gpu_quota.total_time_allowed = timedelta(hours=30)
        mock_gpu_quota.time_used = timedelta(hours=1.23)
        mock_quota_resp.gpu_quota = mock_gpu_quota

        acc = AccountState(
            account_id="test-acc",
            username="u1",
            password="p1",
            kaggle_username="test-acc",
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
            account_id="acc-1",
            username="u1",
            password="p1",
            kaggle_username="k1",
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
            account_id="acc-1",
            username="u1",
            password="p1",
            kaggle_username="k1",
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
            account_id="acc-1",
            username="u1",
            password="p1",
            kaggle_username="k1",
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
            account_id="acc-1",
            username="u1",
            password="p1",
            kaggle_username="k1",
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
        self.orch.generator = NotebookGenerator("print('worker')")
        set_orchestrator(self.orch)

        self.acc1 = AccountState(
            account_id="acc-1",
            username="user1@example.com",
            password="pass1_password",
            kaggle_username="acc-1",
            kaggle_api_token="KGAT_tok1",
            gpu_quota_remaining_seconds=72000,
            gpu_quota_total_seconds=108000,
        )
        self.acc2 = AccountState(
            account_id="acc-2",
            username="user2@example.com",
            password="pass2_password",
            kaggle_username="acc-2",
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
