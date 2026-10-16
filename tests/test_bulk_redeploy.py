"""
tests/test_bulk_redeploy.py
================================================================================
Regression suite for the bulk-redeploy capability:

  1. ``Orchestrator.bulk_redeploy_deployments`` creates a new deployment for
     each existing id, copying the original's workload settings.
  2. Notebook overrides replace ``workload_spec.notebook_json``/``filename`` and
     preserve the model name / account.
  3. Script overrides replace ``script_source``/``entrypoint``.
  4. Mutable values (``config`` / ``workload_spec``) are deep-copied: the
     original deployment is never mutated.
  5. Account fallback: when the original account is full the first
     ``_bulk_candidate_accounts`` account with capacity is used.
  6. Unknown ids report ``not_found``; a failing ``create_deployment`` is
     recorded as ``failed`` (never aborting the batch).
  7. ``POST /api/bulk-redeploy`` is strict + auth-protected: empty / oversized /
     non-string ``deployment_ids`` and malformed ``overrides`` are 400s.
"""

import asyncio
import os
import sys
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import (  # noqa: E402
    AccountState,
    DeploymentState,
    OrchestratorConfig,
    WORKLOAD_TYPE_MODEL,
    WORKLOAD_TYPE_NOTEBOOK,
    WORKLOAD_TYPE_SCRIPT,
)
from Orchestrator.server import create_app  # noqa: E402
from Orchestrator.worker_pool import CapacityUnavailableError, Orchestrator  # noqa: E402


SECRET = "bulk_redeploy_test_secret"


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
    return orch


def _add_account(orch: Orchestrator, username: str, quota: int = 100, token: str = "KGAT_tok") -> AccountState:
    acc = AccountState(username=username, kaggle_api_token=token, gpu_quota_remaining_seconds=quota)
    orch.accounts[username] = acc
    return acc


def _register(orch: Orchestrator, dep: DeploymentState) -> DeploymentState:
    orch.deployments[dep.deployment_id] = dep
    account = orch.accounts.get(dep.account_id)
    if account is not None:
        orch._refresh_account_deployment_ids(account)
    return dep


def _new_deployment(account_id: str, deployment_id: str = "dep-new") -> DeploymentState:
    return DeploymentState(
        deployment_id=deployment_id,
        account_id=account_id,
        notebook_status="creating",
    )


class TestBulkRedeployMethod(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch(max_per_account=5)

    def test_notebook_redeploy_applies_overrides(self):
        _add_account(self.orch, "acc-1")
        original_spec = {
            "notebook_json": {"cells": [{"cell_type": "markdown", "source": ["# old\n"]}], "nbformat": 4},
            "filename": "orig.ipynb",
        }
        original = _register(
            self.orch,
            DeploymentState(
                deployment_id="dep-nb",
                account_id="acc-1",
                notebook_status="running",
                model_name="nb-model",
                model_repo="jupyter-notebook",
                model_file="orig.ipynb",
                workload_type=WORKLOAD_TYPE_NOTEBOOK,
                workload_spec=original_spec,
            ),
        )

        new_notebook = {"cells": [{"cell_type": "code", "source": ["print('new')\n"]}], "nbformat": 4}
        overrides = {"notebook_json": new_notebook, "notebook_filename": "new.ipynb"}

        with patch.object(
            self.orch, "create_deployment", new=AsyncMock(return_value=_new_deployment("acc-1"))
        ) as mock_create:
            result = asyncio.run(
                self.orch.bulk_redeploy_deployments(["dep-nb"], overrides)
            )

        self.assertEqual(result["requested"], 1)
        self.assertEqual(result["created"], 1)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["not_found"], 0)
        self.assertEqual(
            result["results"],
            [{
                "deployment_id": "dep-nb",
                "status": "created",
                "account_id": "acc-1",
                "new_deployment_id": "dep-new",
            }],
        )

        kwargs = mock_create.call_args.kwargs
        self.assertEqual(kwargs["workload_type"], WORKLOAD_TYPE_NOTEBOOK)
        self.assertEqual(kwargs["model_name"], "nb-model")
        self.assertEqual(kwargs["workload_spec"]["notebook_json"], new_notebook)
        self.assertEqual(kwargs["workload_spec"]["filename"], "new.ipynb")
        # The override JSON is deep-copied, not aliased to the caller's object.
        self.assertIsNot(kwargs["workload_spec"]["notebook_json"], new_notebook)
        # The original deployment is left untouched.
        self.assertEqual(original.workload_spec, original_spec)
        self.assertEqual(original.workload_spec["filename"], "orig.ipynb")

    def test_script_redeploy_applies_overrides(self):
        _add_account(self.orch, "acc-1")
        original = _register(
            self.orch,
            DeploymentState(
                deployment_id="dep-script",
                account_id="acc-1",
                notebook_status="running",
                model_name="script-model",
                model_repo="python-script",
                model_file="old.py",
                workload_type=WORKLOAD_TYPE_SCRIPT,
                workload_spec={"script_source": "print('old')\n", "entrypoint": "old.py"},
            ),
        )

        overrides = {"script_source": "print('new')\n", "script_entrypoint": "main.py"}

        with patch.object(
            self.orch, "create_deployment", new=AsyncMock(return_value=_new_deployment("acc-1"))
        ) as mock_create:
            result = asyncio.run(
                self.orch.bulk_redeploy_deployments(["dep-script"], overrides)
            )

        self.assertEqual(result["created"], 1)
        kwargs = mock_create.call_args.kwargs
        self.assertEqual(kwargs["workload_type"], WORKLOAD_TYPE_SCRIPT)
        self.assertEqual(kwargs["workload_spec"]["script_source"], "print('new')\n")
        self.assertEqual(kwargs["workload_spec"]["entrypoint"], "main.py")
        self.assertEqual(kwargs["model_name"], "script-model")
        # Original spec is unchanged.
        self.assertEqual(original.workload_spec["script_source"], "print('old')\n")
        self.assertEqual(original.workload_spec["entrypoint"], "old.py")

    def test_model_redeploy_deep_copies_and_preserves_settings(self):
        _add_account(self.orch, "acc-1")
        original_config = {"gpu": {"n_ctx": 4096}, "enable_mtp": False}
        original_spec = {"model_repo": "r/m", "model_file": "m.gguf", "config": {"gpu": {"n_ctx": 4096}}}
        original = _register(
            self.orch,
            DeploymentState(
                deployment_id="dep-model",
                account_id="acc-1",
                notebook_status="running",
                model_name="m",
                model_repo="r/m",
                model_file="m.gguf",
                mmproj_file="mmproj.gguf",
                workload_type=WORKLOAD_TYPE_MODEL,
                workload_spec=original_spec,
                config=original_config,
                enable_gpu=True,
                keep_alive=True,
                is_persistent=True,
                is_public=False,
                rotation_strategy="drain",
                rotation_threshold_minutes=30.0,
            ),
        )

        with patch.object(
            self.orch, "create_deployment", new=AsyncMock(return_value=_new_deployment("acc-1"))
        ) as mock_create:
            result = asyncio.run(self.orch.bulk_redeploy_deployments(["dep-model"]))

        self.assertEqual(result["created"], 1)
        kwargs = mock_create.call_args.kwargs
        self.assertEqual(kwargs["workload_type"], WORKLOAD_TYPE_MODEL)
        self.assertEqual(kwargs["model_repo"], "r/m")
        self.assertEqual(kwargs["model_file"], "m.gguf")
        self.assertEqual(kwargs["model_name"], "m")
        self.assertEqual(kwargs["mmproj_file"], "mmproj.gguf")
        self.assertEqual(kwargs["config"], original_config)
        self.assertEqual(kwargs["enable_gpu"], True)
        self.assertEqual(kwargs["keep_alive"], True)
        self.assertEqual(kwargs["is_persistent"], True)
        self.assertEqual(kwargs["is_public"], False)
        self.assertEqual(kwargs["rotation_threshold_minutes"], 30.0)

        # Deep copy: mutating the values handed to create_deployment (as its
        # in-place normalization would) must not touch the original.
        kwargs["config"]["gpu"]["n_ctx"] = 1
        kwargs["workload_spec"]["model_repo"] = "mutated"
        self.assertEqual(original.config["gpu"]["n_ctx"], 4096)
        self.assertEqual(original.workload_spec["model_repo"], "r/m")
        # And the originals are distinct objects from the args.
        self.assertIsNot(kwargs["config"], original.config)
        self.assertIsNot(kwargs["workload_spec"], original.workload_spec)

    def test_account_fallback_to_first_candidate_with_capacity(self):
        self.orch.runtime_settings.max_deployments_per_account = 1
        _add_account(self.orch, "orig", quota=100)
        _add_account(self.orch, "spare", quota=50)

        # The original deployment occupies orig's only slot, so orig is full.
        _register(
            self.orch,
            DeploymentState(
                deployment_id="dep-orig",
                account_id="orig",
                notebook_status="running",
                model_name="m",
                model_repo="r/m",
                model_file="m.gguf",
                workload_type=WORKLOAD_TYPE_MODEL,
            ),
        )

        with patch.object(
            self.orch, "create_deployment", new=AsyncMock(return_value=_new_deployment("spare"))
        ) as mock_create:
            result = asyncio.run(self.orch.bulk_redeploy_deployments(["dep-orig"]))

        self.assertEqual(result["created"], 1)
        self.assertEqual(result["results"][0]["account_id"], "spare")
        # account_id is passed as a keyword; the original (full) account was not
        # used.
        self.assertEqual(mock_create.call_args.args, ())
        self.assertEqual(mock_create.call_args.kwargs["account_id"], "spare")

    def test_unknown_and_failures_do_not_abort_batch(self):
        _add_account(self.orch, "acc-1")
        _register(
            self.orch,
            DeploymentState(
                deployment_id="dep-a",
                account_id="acc-1",
                notebook_status="running",
                model_name="a",
                model_repo="r/m",
                model_file="m.gguf",
                workload_type=WORKLOAD_TYPE_MODEL,
            ),
        )
        _register(
            self.orch,
            DeploymentState(
                deployment_id="dep-b",
                account_id="acc-1",
                notebook_status="running",
                model_name="b",
                model_repo="r/m",
                model_file="m.gguf",
                workload_type=WORKLOAD_TYPE_MODEL,
            ),
        )

        async def _create(account_id, **kwargs):
            if kwargs["model_name"] == "a":
                raise CapacityUnavailableError("capacity full for a", account_id=account_id)
            return _new_deployment(account_id, deployment_id="dep-b-new")

        with patch.object(self.orch, "create_deployment", new=AsyncMock(side_effect=_create)):
            result = asyncio.run(
                self.orch.bulk_redeploy_deployments(["ghost", "dep-a", "dep-b"])
            )

        self.assertEqual(result["requested"], 3)
        self.assertEqual(result["created"], 1)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["not_found"], 1)
        self.assertEqual(
            [r["status"] for r in result["results"]],
            ["not_found", "failed", "created"],
        )
        failed = result["results"][1]
        self.assertEqual(failed["deployment_id"], "dep-a")
        self.assertEqual(failed["error"], "capacity full for a")
        self.assertEqual(result["results"][2]["new_deployment_id"], "dep-b-new")


class TestBulkRedeployEndpoint(unittest.TestCase):
    def setUp(self):
        self.orch = _seed_orch(max_per_account=5)
        _add_account(self.orch, "acc-1")
        _register(
            self.orch,
            DeploymentState(
                deployment_id="dep-1",
                account_id="acc-1",
                notebook_status="running",
                model_name="m",
                model_repo="r/m",
                model_file="m.gguf",
                workload_type=WORKLOAD_TYPE_MODEL,
            ),
        )
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def test_redeploy_returns_200_with_report(self):
        with patch.object(
            self.orch, "create_deployment", new=AsyncMock(return_value=_new_deployment("acc-1"))
        ):
            res = self.client.post(
                "/api/bulk-redeploy",
                headers=self.headers,
                json={"deployment_ids": ["dep-1", "ghost"]},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["requested"], 2)
        self.assertEqual(data["created"], 1)
        self.assertEqual(data["not_found"], 1)
        self.assertEqual(
            [r["status"] for r in data["results"]], ["created", "not_found"]
        )

    def test_validation_errors_are_400(self):
        cases = [
            {},
            {"deployment_ids": []},
            {"deployment_ids": "dep-1"},
            {"deployment_ids": [1, 2]},
            {"deployment_ids": [f"d{i}" for i in range(51)]},
            {"deployment_ids": ["dep-1"], "overrides": "nope"},
            {"deployment_ids": ["dep-1"], "overrides": {"notebook_json": "nope"}},
            {"deployment_ids": ["dep-1"], "overrides": {"notebook_filename": 5}},
            {"deployment_ids": ["dep-1"], "overrides": {"script_source": 5}},
            {"deployment_ids": ["dep-1"], "overrides": {"script_entrypoint": []}},
        ]
        for payload in cases:
            res = self.client.post("/api/bulk-redeploy", headers=self.headers, json=payload)
            self.assertEqual(res.status_code, 400, f"payload={payload!r} should be 400")

    def test_route_requires_auth(self):
        res = self.client.post("/api/bulk-redeploy", json={"deployment_ids": ["dep-1"]})
        self.assertEqual(res.status_code, 401)


if __name__ == "__main__":
    unittest.main()