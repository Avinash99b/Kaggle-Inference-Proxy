"""
test_llama_server_client_systemone.py
================================================================================
Focused unit tests for "systemone" (TypeSafe decision-model) support in
Proxy-Client/llama_server_client.py and the worker capability advertisement in
Proxy-Client/inferece_client.py.

Covers:
  * job kind -> backend path mapping for systemone
  * systemone request body translation (state/questions, optional images/files,
    no "model", no "stream")
  * non-streaming systemone response normalization (raw backend JSON passthrough)
  * streaming rejection for systemone
  * run_job omitting the stream field for systemone
  * supports_jev capability advertisement (env- and config-driven)
  * the non-streaming completion log staying meaningful for a systemone result
    (nested ``output_tokens`` usage, no spurious ``None``)
"""

import copy
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

from llama_server_client import (  # noqa: E402
    LlamaServerClient,
    backend_path_for_kind,
    build_systemone_body,
    normalize_completion_response,
)


class TestSystemonePathMapping(unittest.TestCase):
    def test_systemone_path(self):
        self.assertEqual(backend_path_for_kind("systemone"), "/v1/systemone")


class TestSystemoneBodyTranslation(unittest.TestCase):
    def test_body_includes_state_questions_and_omits_model_and_stream(self):
        payload = {
            "kind": "systemone",
            "model": "type-safe-decision",
            "state": {"7": "@@@@@@@"},
            "questions": {"7": {"type": "card", "played": True}},
        }
        body = build_systemone_body(payload)
        self.assertEqual(body["state"], {"7": "@@@@@@@"})
        self.assertEqual(body["questions"], {"7": {"type": "card", "played": True}})
        self.assertNotIn("model", body)
        self.assertNotIn("stream", body)
        self.assertNotIn("images", body)
        self.assertNotIn("files", body)

    def test_body_forwards_images_and_files_when_present(self):
        payload = {
            "kind": "systemone",
            "state": {},
            "questions": {},
            "images": ["data:image/png;base64,AAAA"],
            "files": [{"name": "board.txt", "data": "abc"}],
        }
        body = build_systemone_body(payload)
        self.assertEqual(body["images"], ["data:image/png;base64,AAAA"])
        self.assertEqual(body["files"], [{"name": "board.txt", "data": "abc"}])
        self.assertNotIn("model", body)


class TestSystemoneNormalization(unittest.TestCase):
    def test_raw_backend_json_passthrough(self):
        raw = {
            "model": "SystemOne",
            "answers": {"7": {"type": "card", "played": True}},
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
        result = normalize_completion_response("systemone", raw)
        self.assertEqual(result, {"systemone": raw})
        # Same object contents, not a reformatted chat/completion shape.
        self.assertNotIn("text", result)
        self.assertNotIn("choices", result)


class TestSystemoneStreamingRejected(unittest.TestCase):
    def test_systemone_streaming_rejected(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        with self.assertRaises(RuntimeError):
            client.run_job_streaming({"kind": "systemone"}, lambda *a: None)


class TestSystemoneRunJob(unittest.TestCase):
    def test_systemone_request_omits_stream_field_and_posts_systemone_path(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock(status_code=200)
        raw = {"model": "SystemOne", "answers": {}, "usage": {}}
        resp.json.return_value = raw
        client._session = MagicMock()
        client._session.post.return_value = resp

        result = client.run_job({
            "kind": "systemone",
            "model": "type-safe-decision",
            "state": {"7": "@@@@@@@"},
            "questions": {"7": {"type": "card"}},
        })

        call = client._session.post.call_args
        body = call.kwargs["json"]
        self.assertNotIn("stream", body)
        self.assertNotIn("model", body)
        self.assertEqual(body["state"], {"7": "@@@@@@@"})
        self.assertEqual(body["questions"], {"7": {"type": "card"}})
        self.assertEqual(result, {"systemone": raw})
        # Forwarded to the /v1/systemone backend path.
        self.assertTrue(str(call.args[0]).endswith("/v1/systemone"))


class TestWorkerCapabilityAdvertisement(unittest.TestCase):
    """Proxy-Client/inferece_client.py must advertise supports_jev. Imported
    lazily so the path/body tests above do not require the full worker deps."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("TARGET_MODEL_REPO", "test/model")
        os.environ.setdefault("FILE_NAME", "model.gguf")
        os.environ["SKIP_BACKEND_INSTALL"] = "1"
        os.environ.setdefault(
            "WORKER_CONFIG_PATH",
            os.path.join(PROJECT_ROOT, "Proxy-Client", "inference_server_config.json"))
        import inferece_client as w  # noqa: E402
        cls.w = w

    def _client(self, jev):
        # ProxyClient needs the full worker config (proxy_url, transport,
        # worker_id, secret); build it from CONFIG and only vary the
        # llama_server.jev setting under test.
        cfg = copy.deepcopy(self.w.CONFIG)
        cfg.setdefault("llama_server", {})["jev"] = jev
        return self.w.ProxyClient(
            cfg, "test/model/model.gguf", "test/model", "model.gguf")

    def test_default_payload_includes_supports_jev(self):
        payload = self._client(False)._worker_model_payload()
        self.assertIn("supports_jev", payload)

    def test_env_enables_supports_jev(self):
        with patch.object(self.w, "ENABLE_JEV", True):
            payload = self._client(False)._worker_model_payload()
        self.assertTrue(payload["supports_jev"])

    def test_config_enables_supports_jev(self):
        with patch.object(self.w, "ENABLE_JEV", False):
            payload = self._client(True)._worker_model_payload()
        self.assertTrue(payload["supports_jev"])

    def test_disabled_by_default(self):
        with patch.object(self.w, "ENABLE_JEV", False):
            payload = self._client(False)._worker_model_payload()
        self.assertFalse(payload["supports_jev"])


class TestSystemoneCompletionLog(unittest.TestCase):
    """The non-streaming completion log must stay meaningful (and never raise)
    for a systemone result, whose wrapped backend usage block reports
    ``output_tokens`` instead of ``completion_tokens``."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("TARGET_MODEL_REPO", "test/model")
        os.environ.setdefault("FILE_NAME", "model.gguf")
        os.environ["SKIP_BACKEND_INSTALL"] = "1"
        os.environ.setdefault(
            "WORKER_CONFIG_PATH",
            os.path.join(PROJECT_ROOT, "Proxy-Client", "inference_server_config.json"))
        import inferece_client as w  # noqa: E402
        cls.w = w

    def test_helper_reads_nested_systemone_output_tokens(self):
        tokens = self.w._log_completion_tokens(
            {"systemone": {"usage": {"input_tokens": 5, "output_tokens": 0}}})
        self.assertEqual(tokens, 0)
        self.assertIsNotNone(tokens)

    def test_helper_prefers_top_level_completion_tokens(self):
        self.assertEqual(
            self.w._log_completion_tokens({"usage": {"completion_tokens": 7}}), 7)

    def test_helper_tolerates_missing_or_non_dict_usage(self):
        for weird in ({}, {"usage": None}, {"usage": []}, {"systemone": []},
                      {"systemone": {"usage": "x"}}, {"systemone": None}, [1, 2]):
            self.assertIsNone(self.w._log_completion_tokens(weird))

    def test_run_job_systemone_log_path_reports_non_none_token_count(self):
        client = MagicMock()
        systemone_result = {
            "systemone": {"usage": {"input_tokens": 5, "output_tokens": 0}}}
        client.run_job.return_value = systemone_result
        backend = MagicMock()
        backend.get_client.return_value = client
        with patch.object(self.w, "BACKEND", backend), \
                patch.object(self.w.logger, "info") as log_info:
            out = self.w.run_job({"kind": "systemone"}, "job-1")

        # Job succeeded (the log path did not raise) and the payload is intact.
        self.assertEqual(out, {"result": systemone_result})
        tokens = log_info.call_args.args[-1]
        self.assertEqual(tokens, 0)
        self.assertIsNotNone(tokens)


if __name__ == "__main__":
    unittest.main()
