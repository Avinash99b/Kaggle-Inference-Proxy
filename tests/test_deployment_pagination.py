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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import DeploymentState, OrchestratorConfig  # noqa: E402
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
        # Newest-first: highest created_at (dep-059) comes first.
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


if __name__ == "__main__":
    unittest.main()