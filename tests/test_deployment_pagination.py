"""
test_deployment_pagination.py
================================================================================
Regression tests for server-side deployment pagination + lightweight list
payloads:

  * GET /api/deployments returns a paginated, newest-first page
  * list records omit heavyweight workload_spec (and full detail retains it)
  * pagination metadata (total/page/page_size/total_pages) is correct
  * status filtering is applied server-side
  * list payload is dramatically smaller than the detail/full payload
  * existing single-deployment detail endpoint still returns workload_spec
"""

import asyncio
import base64
import json
import os
import sys
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import AccountState, DeploymentState, OrchestratorConfig  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402
from Orchestrator import server as orch_server  # noqa: E402
from Orchestrator.server import (  # noqa: E402
    _list_deployments_response,
    _deployment_list_dict,
    _deployment_detail_dict,
    create_app,
)

SECRET = "pagination_test_secret"


def _make_deployment(i: int, status: str = "running") -> DeploymentState:
    # ~56 KB workload_spec mirrors the historical notebook deployments that
    # bloated the list endpoint.
    big_spec = {"notebook_json": {"cells": [{"source": "x" * 56000}]}}
    return DeploymentState(
        deployment_id=f"dep-{i:03d}",
        account_id="acc",
        model_name=f"model-{i}",
        model_repo="repo/model",
        model_file="model.gguf",
        notebook_status=status,
        created_at=1000.0 + i,
        workload_spec=big_spec,
    )


class TestListDeploymentsPure(unittest.TestCase):
    def setUp(self):
        self.orch = Orchestrator()
        for i in range(60):
            self.orch.deployments[f"dep-{i:03d}"] = _make_deployment(
                i, "running" if i % 2 == 0 else "completed")

    def test_pagination_metadata_and_newest_first(self):
        res = _list_deployments_response(self.orch, 1, 25, None)
        self.assertEqual(res["total"], 60)
        self.assertEqual(res["page"], 1)
        self.assertEqual(res["page_size"], 25)
        self.assertEqual(res["total_pages"], 3)
        self.assertEqual(len(res["deployments"]), 25)
        # Unknown session starts fall back to created_at (dep-059 is newest).
        self.assertEqual(res["deployments"][0]["deployment_id"], "dep-059")
        self.assertEqual(res["deployments"][-1]["deployment_id"], "dep-035")

    def test_last_page_partial(self):
        res = _list_deployments_response(self.orch, 3, 25, None)
        self.assertEqual(len(res["deployments"]), 10)
        self.assertEqual(res["deployments"][-1]["deployment_id"], "dep-000")

    def test_status_filter_and_counts(self):
        res = _list_deployments_response(self.orch, 1, 100, "running")
        self.assertEqual(res["total"], 30)
        self.assertTrue(all(d["notebook_status"] == "running"
                            for d in res["deployments"]))
        self.assertEqual(res["status_counts"]["running"], 30)
        self.assertEqual(res["status_counts"]["completed"], 30)

    def test_recent_session_moves_old_record_to_first_page_in_every_status(self):
        dep = self.orch.deployments["dep-000"]
        original_created = dep.created_at
        dep.started_at = 2000.0
        for status in ("creating", "created", "queued", "running", "completed"):
            with self.subTest(status=status):
                dep.notebook_status = status
                first = _list_deployments_response(self.orch, 1, 25, None)
                self.assertEqual(first["deployments"][0]["deployment_id"], dep.deployment_id)
                self.assertEqual(first["deployments"][0]["created_at"], original_created)
                self.assertEqual(first["deployments"][0]["started_at"], 2000.0)
                self.assertEqual(first["total"], 60)
                self.assertEqual(first["total_pages"], 3)
                ids = [
                    d["deployment_id"]
                    for page in range(1, 4)
                    for d in _list_deployments_response(self.orch, page, 25, None)["deployments"]
                ]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertEqual(set(ids), set(self.orch.deployments))
                self.assertNotIn(dep.deployment_id, ids[25:])

    def test_session_timestamp_fallback_preserves_zero(self):
        self.orch.deployments = {
            "zero": DeploymentState(deployment_id="zero", created_at=5000.0, started_at=0.0),
            "unknown": DeploymentState(deployment_id="unknown", created_at=2000.0, started_at=None),
            "session": DeploymentState(deployment_id="session", created_at=4000.0, started_at=1000.0),
        }
        res = _list_deployments_response(self.orch, 1, 25, None)
        self.assertEqual([d["deployment_id"] for d in res["deployments"]],
                         ["unknown", "session", "zero"])

    def test_equal_session_timestamps_break_ties_by_id_before_pagination(self):
        # Mixed known/unknown starts, unequal creation dates and insertion order
        # must not influence equal effective timestamps.
        self.orch.deployments = {
            "dep-b": DeploymentState(deployment_id="dep-b", created_at=20.0, started_at=100.0),
            "dep-a": DeploymentState(deployment_id="dep-a", created_at=100.0, started_at=None),
            "dep-c": DeploymentState(deployment_id="dep-c", created_at=10.0, started_at=100.0),
        }
        ids = [
            _list_deployments_response(self.orch, page, 1, None)["deployments"][0]["deployment_id"]
            for page in range(1, 4)
        ]
        self.assertEqual(ids, ["dep-c", "dep-b", "dep-a"])

    def test_status_filter_keeps_global_counts_and_orders_before_pagination(self):
        dep = self.orch.deployments["dep-000"]
        dep.started_at = 2000.0
        res = _list_deployments_response(self.orch, 1, 5, "running")
        self.assertEqual(res["deployments"][0]["deployment_id"], "dep-000")
        self.assertEqual(res["total"], 30)
        self.assertEqual(res["total_pages"], 6)
        self.assertEqual(len(res["deployments"]), 5)
        self.assertEqual(res["status_counts"], {"running": 30, "completed": 30})
        self.assertTrue(all(d["notebook_status"] == "running" for d in res["deployments"]))

    def test_no_workload_spec_in_list_records(self):
        res = _list_deployments_response(self.orch, 1, 25, None)
        for d in res["deployments"]:
            self.assertNotIn("workload_spec", d)
        # Detail DOES retain it.
        detail = _deployment_detail_dict(self.orch.deployments["dep-000"])
        self.assertIn("workload_spec", detail)

    def test_list_payload_much_smaller_than_full(self):
        page = _list_deployments_response(self.orch, 1, 25, None)
        list_bytes = len(json.dumps(page))
        full_bytes = sum(
            len(json.dumps(_deployment_detail_dict(d)))
            for d in list(self.orch.deployments.values())[:25]
        )
        # Lightweight list must be a small fraction of the full records.
        self.assertLess(list_bytes, full_bytes / 10)

    def test_clamps_invalid_page_size(self):
        res = _list_deployments_response(self.orch, 1, 100000, None)
        self.assertEqual(res["page_size"], 100)
        res0 = _list_deployments_response(self.orch, 0, 0, None)
        self.assertEqual(res0["page"], 1)
        self.assertEqual(res0["page_size"], 25)


class TestListDeploymentsRoute(unittest.TestCase):
    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="test_secret",
            orchestrator_api_shared_secret=SECRET,
        )
        self.orch.accounts = {}
        for i in range(60):
            self.orch.deployments[f"dep-{i:03d}"] = _make_deployment(
                i, "running" if i % 2 == 0 else "completed")
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def test_route_returns_pagination_metadata(self):
        res = self.client.get(
            "/api/deployments", params={"page": 2, "page_size": 10},
            headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total"], 60)
        self.assertEqual(data["page"], 2)
        self.assertEqual(data["page_size"], 10)
        self.assertEqual(data["total_pages"], 6)
        self.assertEqual(len(data["deployments"]), 10)

    def test_route_omits_workload_spec(self):
        res = self.client.get("/api/deployments", params={"page_size": 5},
                              headers=self.headers)
        self.assertEqual(res.status_code, 200)
        for d in res.json()["deployments"]:
            self.assertNotIn("workload_spec", d)

    def test_route_status_filter(self):
        res = self.client.get("/api/deployments",
                              params={"status": "completed", "page_size": 100},
                              headers=self.headers)
        data = res.json()
        self.assertEqual(data["total"], 30)
        self.assertTrue(all(d["notebook_status"] == "completed"
                            for d in data["deployments"]))

    def test_route_detail_retains_workload_spec(self):
        res = self.client.get("/api/deployments/dep-000", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIn("workload_spec", res.json())

    def test_route_rejects_invalid_page_size(self):
        res = self.client.get("/api/deployments", params={"page_size": 0},
                              headers=self.headers)
        self.assertEqual(res.status_code, 422)

    def test_route_respects_bounded_default(self):
        res = self.client.get("/api/deployments", headers=self.headers)
        data = res.json()
        self.assertEqual(data["page"], 1)
        self.assertEqual(data["page_size"], 25)
        self.assertEqual(len(data["deployments"]), 25)


class TestRestartSessionPagination(unittest.TestCase):
    def test_restart_endpoint_promotes_same_record_with_stale_or_missing_run_time(self):
        for old_status in ("completed", "running"):
            for previous_run in (None, time.time() - 10 * 86400):
                with self.subTest(old_status=old_status, previous_run=previous_run):
                    orch = Orchestrator()
                    orch.config = OrchestratorConfig(
                        proxy_url="http://127.0.0.1:8000",
                        proxy_shared_secret="test_secret",
                        orchestrator_api_shared_secret=SECRET,
                    )
                    orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
                    orch.accounts["acc"] = AccountState(username="acc", kaggle_api_token="KGAT_test")
                    now = time.time()
                    dep = _make_deployment(0, old_status)
                    dep.created_at = now - 10 * 86400
                    dep.started_at = dep.created_at
                    dep.notebook_id = f"orchestrated-inference-{dep.deployment_id}"
                    dep.notebook_url = f"https://www.kaggle.com/code/acc/{dep.notebook_id}"
                    original = (dep.deployment_id, dep.account_id, dep.worker_id,
                                dep.created_at, dep.notebook_id)
                    orch.deployments[dep.deployment_id] = dep
                    for i in range(1, 61):
                        newer = _make_deployment(i, "completed")
                        newer.created_at = now - i * 60
                        orch.deployments[newer.deployment_id] = newer
                    orch._rebuild_deployment_index()
                    orch.generator = MagicMock()
                    orch.generator.generate.return_value = {"cells": [], "metadata": {}}
                    orch.save_state = MagicMock()  # No disk/Redis writes.
                    orch.websocket.broadcast = AsyncMock()
                    orch.kaggle.stop_notebook = AsyncMock()
                    orch.kaggle.upload_notebook = AsyncMock(return_value=(dep.notebook_id, dep.notebook_url))
                    orch.kaggle.get_notebook_last_run_time = AsyncMock(return_value=previous_run)
                    orch.kaggle.get_notebook_status = AsyncMock(return_value="running")
                    client = TestClient(create_app(orch))
                    headers = {"Authorization": f"Bearer {SECRET}"}
                    before_page = client.get("/api/deployments", headers=headers).json()
                    self.assertNotIn(dep.deployment_id,
                                     [d["deployment_id"] for d in before_page["deployments"]])

                    before_restart = time.time()
                    response = client.post(f"/api/deployments/{dep.deployment_id}/restart", headers=headers)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["deployment_id"], dep.deployment_id)
                    self.assertEqual(response.json()["account_id"], dep.account_id)
                    self.assertEqual(response.json()["worker_id"], dep.worker_id)
                    self.assertIs(orch.deployments[dep.deployment_id], dep)
                    self.assertEqual((dep.deployment_id, dep.account_id, dep.worker_id,
                                      dep.created_at, dep.notebook_id), original)
                    self.assertGreaterEqual(dep.started_at, before_restart)
                    self.assertNotIn(dep.deployment_id, orch._restarting_deployment_ids)
                    orch.kaggle.upload_notebook.assert_awaited_once()
                    self.assertEqual(orch.kaggle.stop_notebook.await_count,
                                     1 if old_status == "running" else 0)
                    self.assertIn("deployment_restarted",
                                  [c.args[0]["event"] for c in orch.websocket.broadcast.await_args_list])

                    for expected_status in ("created", "running"):
                        if expected_status == "running":
                            refresh = client.post(f"/api/deployments/{dep.deployment_id}/refresh-status",
                                                  headers=headers)
                            self.assertEqual(refresh.status_code, 200)
                        page = client.get("/api/deployments", headers=headers).json()
                        self.assertEqual(page["deployments"][0]["deployment_id"], dep.deployment_id)
                        self.assertEqual(page["deployments"][0]["notebook_status"], expected_status)
                        self.assertEqual(page["deployments"][0]["created_at"], original[3])
                        filtered = client.get("/api/deployments", headers=headers,
                                              params={"status": expected_status}).json()
                        self.assertEqual(filtered["deployments"][0]["deployment_id"], dep.deployment_id)


if __name__ == "__main__":
    unittest.main()
