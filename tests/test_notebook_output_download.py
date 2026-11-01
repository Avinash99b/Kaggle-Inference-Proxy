"""
tests/test_notebook_output_download.py
================================================================================
Regression suite for notebook download of a *terminal* deployment (Issue 6).

When a deployment is no longer running/created (completed / errored / stopped /
cancelled), its locally-generated source notebook carries no cell outputs, so
the user cannot see what the run produced. The download endpoint must instead
fetch the **executed** notebook from Kaggle via ``kernels_output`` and serve it.
For any non-terminal status (running / created / idle / unknown) the existing
on-disk / regenerated / workload_spec resolution must be preserved.

Guarantees verified here:

1. Terminal status + Kaggle output available -> the bytes served come from
   ``kernels_output`` (called with ``<username>/<notebook_id>``, ``force=False``)
   and are delivered as an ``application/x-ipynb+json`` attachment.
2. Non-terminal status -> ``kernels_output`` is never called; the on-disk
   notebook is served (current behaviour preserved).
3. Any Kaggle failure (403 permission denied) -> falls back to the local
   notebook, never a 500.
4. Terminal status but no ``notebook_id`` / no usable account token -> falls back.
5. Terminal status but no ``.ipynb`` among the Kaggle output files -> falls back.
6. ``KaggleService.download_notebook_output`` returns ``None`` cleanly (never
   raises) and never logs the API token.
"""

import asyncio
import contextlib
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import (  # noqa: E402
    AccountState,
    DeploymentState,
    NOTEBOOK_SLUG_PREFIX,
    OrchestratorConfig,
)
from Orchestrator.kaggle_auth import KaggleService  # noqa: E402
from Orchestrator.server import create_app  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402


SECRET = "notebook_output_test_secret"
TOKEN = "KGAT_super_secret_token_value"


def _config() -> OrchestratorConfig:
    return OrchestratorConfig(
        proxy_url="http://127.0.0.1:8000",
        proxy_shared_secret=SECRET,
        orchestrator_api_shared_secret=SECRET,
        inference_client_file="/tmp/dummy",
    )


class _FakeHTTPError(Exception):
    """Mimics a ``requests.HTTPError`` carrying a response (for 403 handling)."""

    def __init__(self, status_code: int, text: str = "Permission denied"):
        super().__init__(f"HTTP {status_code}: {text}")
        self.response = MagicMock(status_code=status_code, text=text)


SOURCE_NOTEBOOK = {"cells": [{"cell_type": "code", "source": ["print('source')\n"]}], "nbformat": 4}
EXECUTED_NOTEBOOK = {
    "cells": [
        {
            "cell_type": "code",
            "source": ["print('executed')\n"],
            "outputs": [{"output_type": "stream", "text": ["executed\n"]}],
        }
    ],
    "nbformat": 4,
}
REGEN_NOTEBOOK = {"cells": [{"cell_type": "markdown", "source": ["# regenerated\n"]}], "nbformat": 4}


# --------------------------------------------------------------------------- #
# KaggleService.download_notebook_output (unit)
# --------------------------------------------------------------------------- #

class TestKaggleServiceDownloadNotebookOutput(unittest.TestCase):
    def setUp(self):
        self.service = KaggleService()
        self.tmp = tempfile.mkdtemp(prefix="orch-kaggle-output-")
        self.account = AccountState(
            username="acc", kaggle_api_token=TOKEN, gpu_quota_remaining_seconds=72000
        )
        self.dep_id = "dep-out"
        self.slug = f"{NOTEBOOK_SLUG_PREFIX}{self.dep_id}"
        self.dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
        )
        self.output_dir = os.path.join(self.tmp, self.dep_id, "kaggle_output")

    def _run(self, side_effect):
        api = MagicMock()
        api.kernels_output.side_effect = side_effect
        with patch("Orchestrator.kaggle_auth.KERNELS_WORKDIR", self.tmp), patch.object(
            self.service, "_authenticated_api", return_value=contextlib.nullcontext(api)
        ):
            result = asyncio.run(self.service.download_notebook_output(self.dep, self.account))
        return result, api

    def _write(self, path, name, payload):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, name), "w") as f:
            json.dump(payload, f)

    def test_returns_executed_notebook_bytes_and_calls_kernels_output(self):
        def side_effect(kernel, path, **kwargs):
            self._write(path, f"{self.slug}.ipynb", EXECUTED_NOTEBOOK)
            return ([], "")

        result, api = self._run(side_effect)

        self.assertIsNotNone(result)
        self.assertEqual(json.loads(result), EXECUTED_NOTEBOOK)
        api.kernels_output.assert_called_once()
        args, kwargs = api.kernels_output.call_args
        self.assertEqual(args[0], f"acc/{self.slug}")
        self.assertEqual(args[1], self.output_dir)
        self.assertIs(kwargs.get("force"), False)

    def test_returns_none_on_http_error_without_raising(self):
        result, _ = self._run(_FakeHTTPError(403))
        self.assertIsNone(result)

    def test_returns_none_when_no_ipynb_in_output(self):
        def side_effect(kernel, path, **kwargs):
            self._write(path, "run.log", {"not": "a notebook"})
            return ([], "")

        result, _ = self._run(side_effect)
        self.assertIsNone(result)

    def test_only_ipynb_is_selected_when_not_named_by_slug(self):
        def side_effect(kernel, path, **kwargs):
            self._write(path, "something-else.ipynb", EXECUTED_NOTEBOOK)
            return ([], "")

        result, _ = self._run(side_effect)
        self.assertIsNotNone(result)
        self.assertEqual(json.loads(result), EXECUTED_NOTEBOOK)

    def test_largest_ipynb_is_preferred_among_many(self):
        def side_effect(kernel, path, **kwargs):
            self._write(path, "small.ipynb", {"cells": []})
            self._write(path, "big.ipynb", EXECUTED_NOTEBOOK)
            return ([], "")

        result, _ = self._run(side_effect)
        self.assertEqual(json.loads(result), EXECUTED_NOTEBOOK)

    def test_returns_none_when_no_notebook_id(self):
        dep = DeploymentState(deployment_id="d", account_id="acc", notebook_id="")
        with patch("Orchestrator.kaggle_auth.KERNELS_WORKDIR", self.tmp), patch.object(
            self.service, "_authenticated_api"
        ) as api_ctx:
            result = asyncio.run(self.service.download_notebook_output(dep, self.account))
        self.assertIsNone(result)
        api_ctx.assert_not_called()

    def test_returns_none_when_no_account_token(self):
        account = AccountState(username="acc", kaggle_api_token="")
        with patch("Orchestrator.kaggle_auth.KERNELS_WORKDIR", self.tmp), patch.object(
            self.service, "_authenticated_api"
        ) as api_ctx:
            result = asyncio.run(self.service.download_notebook_output(self.dep, account))
        self.assertIsNone(result)
        api_ctx.assert_not_called()

    def test_returns_none_when_account_missing(self):
        result = asyncio.run(self.service.download_notebook_output(self.dep, None))
        self.assertIsNone(result)

    def test_failure_log_does_not_leak_token(self):
        with self.assertLogs("Orchestrator.kaggle_auth", level="DEBUG") as cm:
            result, _ = self._run(_FakeHTTPError(403))
        self.assertIsNone(result)
        self.assertNotIn(TOKEN, "\n".join(cm.output))


# --------------------------------------------------------------------------- #
# GET /api/deployments/{id}/notebook (endpoint)
# --------------------------------------------------------------------------- #

class TestNotebookDownloadTerminalStatus(unittest.TestCase):
    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = _config()
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.tmp = tempfile.mkdtemp(prefix="orch-kernels-")
        self.orch.kernels_workdir = self.tmp
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = REGEN_NOTEBOOK
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}
        self.orch.accounts["acc"] = AccountState(
            username="acc", kaggle_api_token=TOKEN, gpu_quota_remaining_seconds=72000
        )

    def tearDown(self):
        # Safety net if a test forgot to stop its patches.
        patch.stopall()

    # ----- helpers -------------------------------------------------------- #

    def _deployment(self, dep_id, *, status="created", notebook_id="", model_name="m"):
        dep = DeploymentState(
            deployment_id=dep_id,
            account_id="acc",
            model_name=model_name,
            notebook_id=notebook_id,
            notebook_status=status,
        )
        self.orch.deployments[dep_id] = dep
        return dep

    def _write_disk_notebook(self, dep_id, slug, payload):
        kernel_dir = os.path.join(self.tmp, dep_id)
        os.makedirs(kernel_dir, exist_ok=True)
        with open(os.path.join(kernel_dir, f"{slug}.ipynb"), "w") as f:
            json.dump(payload, f)

    def _install_kaggle_output(self, side_effect):
        """Patch the Kaggle API + workdir so the real ``kernels_output`` path runs."""
        api = MagicMock()
        api.kernels_output.side_effect = side_effect
        self._api = patch.object(
            self.orch.kaggle, "_authenticated_api", return_value=contextlib.nullcontext(api)
        )
        self._workdir = patch("Orchestrator.kaggle_auth.KERNELS_WORKDIR", self.tmp)
        self._api.start()
        self._workdir.start()
        self.addCleanup(self._api.stop)
        self.addCleanup(self._workdir.stop)
        return api

    # ----- tests ---------------------------------------------------------- #

    def test_terminal_status_serves_kaggle_executed_notebook(self):
        dep_id = "dep-terminal-kaggle"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug, model_name="My Model")

        def side_effect(kernel, path, **kwargs):
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, f"{slug}.ipynb"), "w") as f:
                json.dump(EXECUTED_NOTEBOOK, f)
            return ([], "")

        api = self._install_kaggle_output(side_effect)

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["content-type"], "application/x-ipynb+json")
        self.assertEqual(
            res.headers["content-disposition"],
            'attachment; filename="My_Model.ipynb"',
        )
        self.assertEqual(json.loads(res.content), EXECUTED_NOTEBOOK)
        api.kernels_output.assert_called_once()
        args, kwargs = api.kernels_output.call_args
        self.assertEqual(args[0], f"acc/{slug}")
        self.assertIs(kwargs.get("force"), False)

    def test_running_status_does_not_fetch_kaggle_output(self):
        dep_id = "dep-running"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="running", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        with patch.object(
            self.orch.kaggle, "download_notebook_output", new_callable=AsyncMock
        ) as mock_dl:
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)
        mock_dl.assert_not_called()

    def test_created_status_does_not_fetch_kaggle_output(self):
        dep_id = "dep-created"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="created", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        with patch.object(
            self.orch.kaggle, "download_notebook_output", new_callable=AsyncMock
        ) as mock_dl:
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)
        mock_dl.assert_not_called()

    def test_terminal_kaggle_403_falls_back_to_disk(self):
        dep_id = "dep-terminal-403"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="error", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        self._install_kaggle_output(_FakeHTTPError(403))

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)

    def test_terminal_kaggle_raises_falls_back_and_never_500s(self):
        """An unexpected failure from the Kaggle helper must not surface as 500."""
        dep_id = "dep-terminal-raise"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        with patch.object(
            self.orch.kaggle,
            "download_notebook_output",
            new_callable=AsyncMock,
            side_effect=RuntimeError("kaboom"),
        ):
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)

    def test_terminal_without_notebook_id_falls_back(self):
        dep_id = "dep-terminal-noid"
        self._deployment(dep_id, status="completed", notebook_id="")

        api = self._install_kaggle_output(lambda *a, **k: ([], ""))

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), REGEN_NOTEBOOK)
        api.kernels_output.assert_not_called()

    def test_terminal_without_account_token_falls_back(self):
        dep_id = "dep-terminal-notoken"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self.orch.accounts["acc"].kaggle_api_token = ""

        api = self._install_kaggle_output(lambda *a, **k: ([], ""))

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), REGEN_NOTEBOOK)
        api.kernels_output.assert_not_called()

    def test_terminal_without_account_falls_back(self):
        dep_id = "dep-terminal-noaccount"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self.orch.accounts.pop("acc", None)

        with patch.object(
            self.orch.kaggle, "download_notebook_output", new_callable=AsyncMock, return_value=None
        ) as mock_dl:
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), REGEN_NOTEBOOK)
        mock_dl.assert_called_once()

    def test_terminal_with_no_ipynb_output_falls_back(self):
        dep_id = "dep-terminal-noipynb"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="stopped", notebook_id=slug)

        def side_effect(kernel, path, **kwargs):
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "run.log"), "w") as f:
                f.write("no notebook here\n")
            return ([], "")

        self._install_kaggle_output(side_effect)

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), REGEN_NOTEBOOK)

    def test_terminal_unavailable_everywhere_still_404s(self):
        dep_id = "dep-terminal-nowhere"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        dep = self._deployment(dep_id, status="completed", notebook_id=slug)
        dep.workload_spec = None
        self.orch.generator = None

        with patch.object(
            self.orch.kaggle, "download_notebook_output", new_callable=AsyncMock, return_value=None
        ):
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 404)
        self.assertEqual(
            res.json()["detail"], "Notebook file is not available for this deployment"
        )


if __name__ == "__main__":
    unittest.main()
