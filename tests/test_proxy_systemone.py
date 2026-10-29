"""
test_proxy_systemone.py
================================================================================
Proxy-side coverage for TypeSafe "System One" (JEV mode) support:

  * ``POST /v1/systemone`` faithfully round-trips the llama.cpp System One
    request/response shape through the proxy as a non-streaming job of kind
    ``"systemone"`` (contract items 1-5, 7).
  * ``400`` when ``model`` or ``questions`` is missing.
  * ``format_systemone_response`` forces ``model`` to the requested alias and
    falls back to the canonical ``model``/``answers``/``usage`` shape when the
    worker wrapper is absent (contract item 6).
  * log sanitization redacts a top-level ``images``/``files`` list of inline
    data-URL strings to ``"<Image>"`` while leaving small/normal values intact
    (contract item 10).
  * ``GET /v1/models/{model_id}`` surfaces the ``supports_jev`` capability.
"""

import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import proxy_api  # noqa: E402
import proxy_config  # noqa: E402
from proxy_jobs import Job, format_systemone_response  # noqa: E402
from proxy_workers import WorkerRegistry, WorkerState  # noqa: E402


DATA_URL = "data:image/png;base64," + ("A" * 400)


def _make_registry(model="sys-model", supports_jev=True):
    reg = WorkerRegistry()
    worker = WorkerState("w-systemone")
    worker.status = "idle"
    worker.transport = "ws"
    worker.touch()
    worker.models = {
        model: {
            "repo": "owner/model",
            "file": "model.gguf",
            "supports_jev": supports_jev,
        },
    }
    reg.workers[worker.worker_id] = worker
    return reg, worker


class TestSystemoneRoute(unittest.TestCase):
    def setUp(self):
        self._patch = patch.dict(proxy_config.CONFIG, {
            "worker_shared_secret": "test-secret",
            "orchestrator_api_shared_secret": "test-secret",
            "client_api_keys": ["test-secret"],
            "logging": {"log_models_endpoint": False},
        })
        self._patch.start()
        self.reg, self.worker = _make_registry()
        app = FastAPI()
        app.include_router(proxy_api.create_router(self.reg))
        self.client = TestClient(app)
        self.headers = {"Authorization": "Bearer test-secret"}
        self.seen = {}

    def tearDown(self):
        self._patch.stop()

    def _stub_run_job(self, result):
        async def fake_run_job_and_wait(worker, kind, payload, request, registry=None):
            self.seen["worker"] = worker
            self.seen["kind"] = kind
            self.seen["payload"] = payload
            job = Job(id="job-systemone", kind=kind, payload=payload)
            return job, result

        return patch.object(proxy_api, "run_job_and_wait",
                            side_effect=fake_run_job_and_wait)

    def test_happy_path_passthrough(self):
        backend = {
            "model": "backend-internal-name",
            "answers": {"q1": "a1", "q2": "a2"},
            "usage": {"prompt_tokens": 3, "total_tokens": 7},
        }
        body = {
            "model": "sys-model",
            "state": {"goal": "decide"},
            "questions": {"q1": "?", "q2": "??"},
            "images": [DATA_URL],
            "files": ["data:text/plain;base64," + ("B" * 400)],
        }
        with self._stub_run_job({"systemone": backend}):
            res = self.client.post("/v1/systemone", json=body, headers=self.headers)

        self.assertEqual(res.status_code, 200)
        payload_json = res.json()
        # Faithful passthrough with "model" forced to the requested alias.
        self.assertEqual(payload_json["model"], "sys-model")
        self.assertEqual(payload_json["answers"], backend["answers"])
        self.assertEqual(payload_json["usage"], backend["usage"])

        # Job kind + worker payload follow the frozen contract.
        self.assertEqual(self.seen["kind"], "systemone")
        sent = self.seen["payload"]
        self.assertEqual(sent["kind"], "systemone")
        self.assertEqual(sent["model"], "sys-model")
        self.assertEqual(sent["state"], {"goal": "decide"})
        self.assertEqual(sent["questions"], {"q1": "?", "q2": "??"})
        self.assertEqual(sent["images"], [DATA_URL])
        self.assertEqual(sent["files"], ["data:text/plain;base64," + ("B" * 400)])

    def test_images_and_files_omitted_when_absent(self):
        with self._stub_run_job({"systemone": {"model": "m", "answers": {},
                                               "usage": {}}}):
            res = self.client.post(
                "/v1/systemone",
                json={"model": "sys-model", "questions": {"q": "?"}},
                headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("images", self.seen["payload"])
        self.assertNotIn("files", self.seen["payload"])

    def test_missing_model_is_400(self):
        res = self.client.post("/v1/systemone",
                               json={"questions": {"q": "?"}},
                               headers=self.headers)
        self.assertEqual(res.status_code, 400)

    def test_missing_questions_is_400(self):
        res = self.client.post("/v1/systemone",
                               json={"model": "sys-model", "state": {}},
                               headers=self.headers)
        self.assertEqual(res.status_code, 400)

    def test_requires_auth(self):
        res = self.client.post("/v1/systemone",
                               json={"model": "sys-model", "questions": {}})
        self.assertEqual(res.status_code, 401)

    def test_unknown_model_is_503(self):
        res = self.client.post("/v1/systemone",
                               json={"model": "nope", "questions": {}},
                               headers=self.headers)
        self.assertEqual(res.status_code, 503)

    def test_model_metadata_exposes_supports_jev(self):
        res = self.client.get("/v1/models/sys-model", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIs(res.json()["supports_jev"], True)

        reg, _worker = _make_registry(model="plain-model", supports_jev=False)
        app = FastAPI()
        app.include_router(proxy_api.create_router(reg))
        client = TestClient(app)
        res = client.get("/v1/models/plain-model", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIs(res.json()["supports_jev"], False)


class TestFormatSystemoneResponse(unittest.TestCase):
    def test_wrapper_present_forces_model_and_passes_through(self):
        backend = {"model": "internal", "answers": {"q": "a"},
                   "usage": {"total_tokens": 5}, "extra": [1, 2, 3]}
        out = format_systemone_response("alias", {"systemone": backend})
        self.assertEqual(out["model"], "alias")
        self.assertEqual(out["answers"], {"q": "a"})
        self.assertEqual(out["usage"], {"total_tokens": 5})
        self.assertEqual(out["extra"], [1, 2, 3])

    def test_wrapper_missing_falls_back_to_canonical_shape(self):
        out = format_systemone_response(
            "alias", {"answers": {"q": "a"}, "usage": {"total_tokens": 5}})
        self.assertEqual(out, {"model": "alias",
                               "answers": {"q": "a"},
                               "usage": {"total_tokens": 5}})

    def test_never_raises_on_odd_shapes(self):
        self.assertEqual(
            format_systemone_response("alias", {}),
            {"model": "alias", "answers": {}, "usage": {}})
        self.assertEqual(
            format_systemone_response("alias", {"systemone": "not-a-dict"}),
            {"model": "alias", "answers": {}, "usage": {}})
        self.assertEqual(
            format_systemone_response("alias", None),
            {"model": "alias", "answers": {}, "usage": {}})


class TestSystemoneLogRedaction(unittest.TestCase):
    def test_top_level_images_and_files_lists_are_redacted(self):
        blob = "data:image/png;base64," + ("A" * 400)
        long_plain = "B" * 300
        out = proxy_config.sanitize_log_payload({
            "model": "sys-model",
            "state": {"goal": "decide"},
            "questions": {"q": "?"},
            "images": [blob, {"image_url": blob}],
            "files": [blob, "short.txt", 7],
        })
        self.assertEqual(out["images"][0], "<Image>")
        # non-string items still recurse with the normal redactor, so a nested
        # recognized image key (image_url) is redacted too.
        self.assertEqual(out["images"][1]["image_url"], "<Image>")
        self.assertEqual(out["files"][0], "<Image>")
        # small/plain values are left intact
        self.assertEqual(out["files"][1], "short.txt")
        self.assertEqual(out["files"][2], 7)
        self.assertEqual(out["model"], "sys-model")
        self.assertEqual(out["questions"], {"q": "?"})
        # A long string that is not under an images/files list key is untouched.
        self.assertEqual(
            proxy_config.sanitize_log_payload({"note": long_plain})["note"],
            long_plain)

    def test_non_list_images_key_left_alone(self):
        out = proxy_config.sanitize_log_payload({"images": "data:image/png;base64,AAAA"})
        # Only list-valued images/files keys get the list treatment.
        self.assertEqual(out["images"], "data:image/png;base64,AAAA")


class TestSystemoneUsageLogging(unittest.TestCase):
    """The persisted inference-log usage must map System One's token aliases.

    A /v1/systemone response carries ``usage = {"input_tokens": N,
    "output_tokens": M}``; before this the log entry always recorded
    ``prompt_tokens=0, completion_tokens=0``.
    """

    def _log_entry(self, response_body):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logs.json")
            orig = proxy_config.PROXY_LOGS_FILE
            proxy_config.PROXY_LOGS_FILE = type(orig)(path)
            with proxy_config._PROXY_LOGS_LOCK:
                proxy_config._PROXY_LOGS_CACHE = None
            try:
                proxy_config._sync_log_proxy_request(
                    "/v1/systemone", "POST", {"model": response_body.get("model", "m")},
                    response_body, 200)
                return proxy_config.get_inference_logs(0, 10)["logs"][0]
            finally:
                proxy_config.PROXY_LOGS_FILE = orig
                with proxy_config._PROXY_LOGS_LOCK:
                    proxy_config._PROXY_LOGS_CACHE = None

    def test_systemone_input_output_tokens_are_mapped(self):
        entry = self._log_entry({
            "model": "sys-model",
            "answers": {"q": "a"},
            "usage": {"input_tokens": 130, "output_tokens": 0},
        })
        self.assertEqual(entry["usage"], {
            "prompt_tokens": 130, "completion_tokens": 0, "total_tokens": 130})

    def test_systemone_total_is_summed_when_absent(self):
        entry = self._log_entry({
            "model": "sys-model",
            "answers": {},
            "usage": {"input_tokens": 10, "output_tokens": 4},
        })
        self.assertEqual(entry["usage"], {
            "prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})

    def test_normal_chat_usage_is_unchanged(self):
        entry = self._log_entry({
            "model": "chat",
            "choices": [],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        })
        self.assertEqual(entry["usage"], {
            "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10})

    def test_standard_keys_win_over_aliases(self):
        entry = self._log_entry({
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10,
                      "input_tokens": 100, "output_tokens": 200},
        })
        self.assertEqual(entry["usage"], {
            "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10})

    def test_odd_usage_shapes_never_raise(self):
        for usage in ({"input_tokens": "lots"}, {"input_tokens": None},
                      "not-a-dict", None):
            entry = self._log_entry({"usage": usage})
            self.assertIn("prompt_tokens", entry["usage"])
            self.assertIn("total_tokens", entry["usage"])


if __name__ == "__main__":
    unittest.main()
