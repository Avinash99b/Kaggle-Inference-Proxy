"""
test_inference_logging.py
================================================================================
Tests for the proxy's full inference request/response logging:

  * image payload redaction to the literal "<Image>"
  * retention-window pruning (default 3 days) on read and on append
  * paginated reads (get_inference_logs) with total/offset/limit + newest-first
  * clearing and exporting the store
  * the hard safety cap (MAX_INFERENCE_LOG_ENTRIES)
  * streaming requests are logged exactly once with an assembled response
  * the /api/inference-logs* router endpoints (auth + shapes)
"""

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import proxy_config  # noqa: E402
import proxy_jobs  # noqa: E402
from proxy_jobs import (  # noqa: E402
    Job,
    finalize_usage,
    real_stream_generator,
    _worker_ttft_ms,
)


class _FakeWorker:
    worker_id = "worker-test"
    in_flight_jobs = 0


class TestRedactImages(unittest.TestCase):
    def test_redacts_image_url_block_but_keeps_text(self):
        payload = {
            "model": "m",
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url",
                     "image_url": {"url": "data:image/png;base64,AAAA"}},
                ]},
            ],
        }
        out = proxy_config.redact_images(payload)
        blocks = out["messages"][0]["content"]
        self.assertEqual(blocks[0], {"type": "text", "text": "describe this"})
        self.assertEqual(blocks[1]["image_url"], "<Image>")
        # Deep-copy: the original payload must be untouched.
        self.assertEqual(
            payload["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AAAA")

    def test_redacts_input_image_and_video_payloads(self):
        out = proxy_config.redact_images({
            "type": "input_image",
            "input_image": {"data": "AAAA", "url": "http://x/y.png"},
            "other": "keep",
        })
        self.assertEqual(out["input_image"], "<Image>")
        self.assertEqual(out["type"], "input_image")
        self.assertEqual(out["other"], "keep")

        out2 = proxy_config.redact_images(
            {"type": "video", "video_url": {"url": "http://v"}, "data": "zzz"})
        self.assertEqual(out2["video_url"], "<Image>")
        self.assertEqual(out2["data"], "<Image>")

    def test_redacts_bare_image_url_dict_value(self):
        out = proxy_config.redact_images(
            {"image_url": {"url": "data:image/jpeg;base64,BBBB"}})
        self.assertEqual(out["image_url"], "<Image>")

    def test_never_raises_on_odd_shapes(self):
        self.assertEqual(proxy_config.redact_images("plain"), "plain")
        self.assertEqual(proxy_config.redact_images(5), 5)
        self.assertEqual(proxy_config.redact_images([1, {"a": "b"}]),
                         [1, {"a": "b"}])

    def test_redacts_data_uri_string_under_image_url(self):
        out = proxy_config.redact_images({
            "type": "text",
            "image_url": "data:image/png;base64," + "A" * 10,
            "text": "keep",
        })
        self.assertEqual(out["image_url"], "<Image>")
        self.assertEqual(out["text"], "keep")

    def test_redacts_long_string_under_image_keys(self):
        out = proxy_config.redact_images({"image": "B" * 300})
        self.assertEqual(out["image"], "<Image>")
        # A short, non-data string is left untouched.
        out2 = proxy_config.redact_images({"image": "short"})
        self.assertEqual(out2["image"], "short")

    def test_redacts_anthropic_style_source_data(self):
        payload = {"type": "image",
                   "source": {"type": "base64", "data": "QUJDRA=="}}
        out = proxy_config.redact_images(payload)
        self.assertEqual(out["source"], "<Image>")
        self.assertEqual(out["type"], "image")
        # Deep-copy semantics preserved.
        self.assertEqual(payload["source"]["data"], "QUJDRA==")


class TestEmbeddingTruncation(unittest.TestCase):
    """Embedding vectors must never be persisted in full (they OOM the proxy)."""

    def test_openai_embeddings_response_is_previewed(self):
        vec = [round(i / 1000, 3) for i in range(1024)]
        payload = {
            "object": "list",
            "model": "embed",
            "data": [
                {"object": "embedding", "index": 0, "embedding": vec},
                {"object": "embedding", "index": 1, "embedding": vec},
            ],
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        }
        out = proxy_config.sanitize_log_payload(payload)
        for item in out["data"]:
            self.assertEqual(item["embedding"], [vec[0], vec[1], "..", vec[-2], vec[-1]])
        # Everything that is not a vector is untouched.
        self.assertEqual(out["usage"], payload["usage"])
        self.assertEqual(out["model"], "embed")
        # Original payload not mutated.
        self.assertEqual(len(payload["data"][0]["embedding"]), 1024)

    def test_short_vector_is_left_intact(self):
        out = proxy_config.sanitize_log_payload({"embedding": [0.1, 0.2, 0.3, 0.4]})
        self.assertEqual(out["embedding"], [0.1, 0.2, 0.3, 0.4])

    def test_list_of_vectors_under_embeddings_key(self):
        vecs = [[float(i) for i in range(200)], [float(i) for i in range(200)]]
        out = proxy_config.sanitize_log_payload({"embeddings": vecs})
        self.assertEqual(out["embeddings"][0], [0.0, 1.0, "..", 198.0, 199.0])
        self.assertEqual(out["embeddings"][1], [0.0, 1.0, "..", 198.0, 199.0])

    def test_long_numeric_array_anywhere_is_previewed(self):
        # Not under an "embedding" key, but clearly a vector.
        out = proxy_config.sanitize_log_payload({"vector": [float(i) for i in range(500)]})
        self.assertEqual(out["vector"], [0.0, 1.0, "..", 498.0, 499.0])
        # A small numeric array (e.g. usage counts) is preserved.
        out2 = proxy_config.sanitize_log_payload({"values": [1, 2, 3, 4, 5]})
        self.assertEqual(out2["values"], [1, 2, 3, 4, 5])

    def test_sanitize_still_redacts_images(self):
        out = proxy_config.sanitize_log_payload({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]}],
        })
        self.assertEqual(out["messages"][0]["content"][1]["image_url"], "<Image>")

    def test_sync_log_stores_previewed_embeddings(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logs.json")
            orig = proxy_config.PROXY_LOGS_FILE
            proxy_config.PROXY_LOGS_FILE = type(orig)(path)
            with proxy_config._PROXY_LOGS_LOCK:
                proxy_config._PROXY_LOGS_CACHE = None
            try:
                vec = [float(i) for i in range(4096)]
                proxy_config._sync_log_proxy_request(
                    "/v1/embeddings", "POST", {"model": "embed", "input": "hello"},
                    {"object": "list",
                     "data": [{"object": "embedding", "index": 0, "embedding": vec}]},
                    200)
                entry = proxy_config.get_inference_logs(0, 10)["logs"][0]
                self.assertEqual(
                    entry["response"]["data"][0]["embedding"],
                    [0.0, 1.0, "..", 4094.0, 4095.0])
            finally:
                proxy_config.PROXY_LOGS_FILE = orig
                with proxy_config._PROXY_LOGS_LOCK:
                    proxy_config._PROXY_LOGS_CACHE = None

    def test_sanitizer_truncates_vectors_before_image_redaction(self):
        vec = [float(i) for i in range(1000)]
        payload = {
            "embedding": vec,
            "image": "data:image/png;base64," + "A" * 100,
        }
        # Spy on _redact_images to ensure it never receives the raw 1000-float list
        original_redact = proxy_config._redact_images
        redacted_lists = []

        def spy_redact(val):
            if isinstance(val, list):
                redacted_lists.append(len(val))
            return original_redact(val)

        with patch.object(proxy_config, "_redact_images", side_effect=spy_redact):
            sanitized = proxy_config.sanitize_log_payload(payload)

        self.assertEqual(sanitized["image"], "<Image>")
        self.assertEqual(sanitized["embedding"], [0.0, 1.0, "..", 998.0, 999.0])
        # _redact_images was called only on the 5-element preview list, not the 1000-element list
        self.assertNotIn(1000, redacted_lists)
        self.assertIn(5, redacted_lists)


class _LogStoreTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.tmp.name, "logs.json")
        self._orig_file = proxy_config.PROXY_LOGS_FILE
        self._orig_logging = json.loads(json.dumps(proxy_config.CONFIG.get("logging", {})))
        proxy_config.PROXY_LOGS_FILE = type(self._orig_file)(self.log_path)
        proxy_config.CONFIG.setdefault("logging", {})["inference_log_retention_days"] = 3.0
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None
        proxy_config._LOG_APPENDS_SINCE_COMPACT = 0

    def tearDown(self):
        proxy_config.PROXY_LOGS_FILE = self._orig_file
        proxy_config.CONFIG["logging"] = self._orig_logging
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None
        proxy_config._LOG_APPENDS_SINCE_COMPACT = 0
        self.tmp.cleanup()

    def _write_raw(self, entries):
        """Write a whole-document JSON array (legacy format) for seeding tests."""
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(entries, f)
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None

    def _read_raw(self):
        """Parse the on-disk JSONL file into a list (oldest-first file order)."""
        with open(self.log_path, "r", encoding="utf-8") as f:
            text = f.read()
        entries = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries


class TestRetention(_LogStoreTestBase):
    def test_old_entries_pruned_on_read(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        now_ms = int(time.time() * 1000)
        old_ms = now_ms - int(10 * 86400 * 1000)
        fresh_ms = now_ms - 1000
        self._write_raw([
            {"id": "fresh", "timestamp": "x", "timestamp_ms": fresh_ms, "model": "m"},
            {"id": "old", "timestamp": "y", "timestamp_ms": old_ms, "model": "m"},
        ])
        res = proxy_config.get_inference_logs()
        self.assertEqual([e["id"] for e in res["logs"]], ["fresh"])
        self.assertEqual(res["total"], 1)

    def test_small_retention_window_prunes(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 1.0 / 86400.0
        now_ms = int(time.time() * 1000)
        self._write_raw([
            {"id": "justnow", "timestamp": "x", "timestamp_ms": now_ms, "model": "m"},
            {"id": "before", "timestamp": "y",
             "timestamp_ms": now_ms - 5000, "model": "m"},
        ])
        res = proxy_config.get_inference_logs()
        self.assertEqual([e["id"] for e in res["logs"]], ["justnow"])

    def test_old_entry_pruned_on_append(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        old_ms = int(time.time() * 1000) - int(10 * 86400 * 1000)
        self._write_raw([
            {"id": "old", "timestamp": "y", "timestamp_ms": old_ms, "model": "m"},
        ])
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)

        # Retention is honored on read...
        ids = [e["id"] for e in proxy_config.get_inference_logs()["logs"]]
        self.assertNotIn("old", ids)
        self.assertEqual(len(ids), 1)

        # ...and after compaction it is gone from disk too.
        proxy_config._compact_log_store()
        disk_ids = [e["id"] for e in self._read_raw()]
        self.assertNotIn("old", disk_ids)
        self.assertEqual(disk_ids, ids)


class TestPagination(_LogStoreTestBase):
    def test_pagination_metadata_and_newest_first_order(self):
        base = int(time.time() * 1000)
        entries = [
            {"id": f"e{i}", "timestamp": f"t{i}", "timestamp_ms": base + i, "model": "m"}
            for i in range(5)
        ]
        self._write_raw(list(reversed(entries)))  # store newest-first
        res = proxy_config.get_inference_logs(offset=1, limit=2)
        self.assertEqual(res["total"], 5)
        self.assertEqual(res["offset"], 1)
        self.assertEqual(res["limit"], 2)
        self.assertEqual([e["id"] for e in res["logs"]], ["e3", "e2"])

    def test_limit_and_offset_clamped(self):
        res = proxy_config.get_inference_logs(offset=-5, limit=1000)
        self.assertEqual(res["limit"], 200)
        self.assertEqual(res["offset"], 0)
        res = proxy_config.get_inference_logs(offset=0, limit=0)
        self.assertEqual(res["limit"], 1)

    def test_exclude_endpoint_filters_before_pagination(self):
        base = int(time.time() * 1000)
        self._write_raw([
            {"id": "a", "timestamp": "t1", "timestamp_ms": base + 3,
             "endpoint": "/v1/models"},
            {"id": "b", "timestamp": "t2", "timestamp_ms": base + 2,
             "endpoint": "/v1/chat/completions"},
            {"id": "c", "timestamp": "t3", "timestamp_ms": base + 1,
             "endpoint": "/v1/models/gpt"},
            {"id": "d", "timestamp": "t4", "timestamp_ms": base + 0,
             "endpoint": "/v1/embeddings"},
        ])
        res = proxy_config.get_inference_logs(0, 10, exclude_endpoint="/models")
        self.assertEqual([e["id"] for e in res["logs"]], ["b", "d"])
        self.assertEqual(res["total"], 2)
        # No exclusion returns everything.
        self.assertEqual(proxy_config.get_inference_logs(0, 10)["total"], 4)
        # Case-insensitive substring match.
        self.assertEqual(
            proxy_config.get_inference_logs(0, 10, exclude_endpoint="MODELS")["total"], 2)


class TestClearAndExport(_LogStoreTestBase):
    def test_clear_empties_store(self):
        self._write_raw([
            {"id": "a", "timestamp": "x", "timestamp_ms": int(time.time() * 1000)},
        ])
        out = proxy_config.clear_inference_logs()
        self.assertEqual(out["status"], "cleared")
        self.assertEqual(out["cleared"], 1)
        self.assertEqual(self._read_raw(), [])
        self.assertEqual(proxy_config.get_inference_logs()["logs"], [])

    def test_export_returns_all_with_metadata(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        base = int(time.time() * 1000)
        self._write_raw([
            {"id": f"e{i}", "timestamp": f"t{i}", "timestamp_ms": base + i}
            for i in range(3)
        ])
        out = proxy_config.export_inference_logs()
        self.assertIn("exported_at", out)
        self.assertEqual(out["total"], 3)
        self.assertEqual(out["retention_days"], 3.0)
        self.assertEqual([e["id"] for e in out["logs"]], ["e2", "e1", "e0"])


class TestCap(_LogStoreTestBase):
    def test_max_entries_cap_enforced(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        with patch.object(proxy_config, "MAX_INFERENCE_LOG_ENTRIES", 5):
            for i in range(12):
                proxy_config._sync_log_proxy_request(
                    "/v1/chat/completions", "POST", {"model": f"m{i}"},
                    {"usage": {}}, 200)
            # Reads are capped in memory...
            self.assertLessEqual(proxy_config.get_inference_logs()["total"], 5)
            # ...and compaction enforces the cap on disk.
            proxy_config._compact_log_store()
            raw = self._read_raw()
        self.assertEqual(len(raw), 5)


class TestAppendOnlyStore(_LogStoreTestBase):
    def test_legacy_array_migrated_to_jsonl_on_first_append(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        now_ms = int(time.time() * 1000)
        self._write_raw([
            {"id": "l2", "timestamp": "t2", "timestamp_ms": now_ms - 100, "model": "m"},
            {"id": "l1", "timestamp": "t1", "timestamp_ms": now_ms - 200, "model": "m"},
        ])
        with open(self.log_path, encoding="utf-8") as f:
            self.assertTrue(f.read().lstrip().startswith("["))  # legacy, not JSONL

        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)

        with open(self.log_path, encoding="utf-8") as f:
            text = f.read()
        self.assertFalse(text.lstrip().startswith("["))
        lines = [ln for ln in text.splitlines() if ln.strip()]
        ids = [json.loads(ln)["id"] for ln in lines]  # every line is valid JSON
        self.assertEqual(len(ids), 3)
        self.assertIn("l1", ids)
        self.assertIn("l2", ids)

    def test_concurrent_appends_valid_jsonl_no_loss(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        n = 60

        def worker(i):
            proxy_config._sync_log_proxy_request(
                "/v1/chat/completions", "POST", {"model": f"model-{i}"},
                {"usage": {}}, 200)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        with open(self.log_path, encoding="utf-8") as f:
            text = f.read()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        objs = [json.loads(ln) for ln in lines]  # must remain valid JSONL
        self.assertEqual(len(lines), n)
        self.assertEqual(len({o["id"] for o in objs}), n)

    def test_compact_produces_valid_jsonl_oldest_first(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        base = int(time.time() * 1000)
        self._write_raw([
            {"id": f"e{i}", "timestamp": f"t{i}", "timestamp_ms": base + i,
             "model": "m"}
            for i in range(4)
        ])
        proxy_config._compact_log_store()
        raw = self._read_raw()
        self.assertEqual([e["id"] for e in raw], ["e0", "e1", "e2", "e3"])


class TestStreamingLogging(unittest.TestCase):
    def _run(self, items, kind="chat", request_body=None, model="m"):
        job = Job(id="job-1", kind=kind, payload={}, stream=True,
                  stream_queue=asyncio.Queue())

        async def scenario():
            for item in items:
                await job.stream_queue.put(item)
            await job.stream_queue.put(None)
            events = []
            async for raw in real_stream_generator(
                job, model, kind, request=None, worker=_FakeWorker(),
                registry=None, request_body=request_body,
            ):
                events.append(raw)
            return events

        return asyncio.run(scenario())

    def test_stream_logs_exactly_one_entry_with_assembled_response(self):
        calls = []
        request_body = {"model": "m",
                        "messages": [{"role": "user", "content": "hi"}]}
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([
                {"delta": "Hel", "finish_reason": None},
                {"delta": "lo", "finish_reason": None},
                {"delta": "", "finish_reason": "stop", "usage": usage},
            ], request_body=request_body)

        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        endpoint, method, req_body, assembled, status_code, worker_id = args
        self.assertEqual(endpoint, "/v1/chat/completions")
        self.assertEqual(method, "POST")
        self.assertEqual(req_body, request_body)
        self.assertEqual(worker_id, "worker-test")
        self.assertEqual(status_code, 200)
        self.assertTrue(kwargs.get("stream"))
        self.assertIsNotNone(kwargs.get("duration_ms"))
        self.assertEqual(assembled["object"], "chat.completion")
        self.assertEqual(assembled["id"], "chatcmpl-job-1")
        self.assertEqual(
            assembled["choices"][0]["message"]["content"], "Hello")
        self.assertEqual(assembled["choices"][0]["finish_reason"], "stop")
        self.assertEqual(assembled["usage"]["total_tokens"], 5)

    def test_stream_error_logs_500(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([{"error": "boom"}])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][4], 500)

    def test_completion_stream_logs_text(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([
                {"delta": "wor", "finish_reason": None},
                {"delta": "ld", "finish_reason": "stop"},
            ], kind="completion", request_body={"model": "m", "prompt": "hi"})
        self.assertEqual(len(calls), 1)
        args = calls[0][0]
        self.assertEqual(args[0], "/v1/completions")
        self.assertEqual(args[3]["object"], "text_completion")
        self.assertEqual(args[3]["choices"][0]["text"], "world")


class TestInferenceLogEndpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.tmp.name, "logs.json")
        self._orig_file = proxy_config.PROXY_LOGS_FILE
        proxy_config.PROXY_LOGS_FILE = type(self._orig_file)(self.log_path)
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None
        proxy_config._LOG_APPENDS_SINCE_COMPACT = 0
        self._patch = patch.dict(proxy_config.CONFIG, {
            "worker_shared_secret": "test-secret",
            "orchestrator_api_shared_secret": "test-secret",
            "client_api_keys": ["test-secret"],
        })
        self._patch.start()

        import proxy_api
        app = FastAPI()
        app.include_router(proxy_api.create_router())
        self.client = TestClient(app)
        self.headers = {"Authorization": "Bearer test-secret"}

    def tearDown(self):
        self._patch.stop()
        proxy_config.PROXY_LOGS_FILE = self._orig_file
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None
        proxy_config._LOG_APPENDS_SINCE_COMPACT = 0
        self.tmp.cleanup()

    def test_requires_auth(self):
        self.assertEqual(
            self.client.get("/api/inference-logs").status_code, 401)

    def test_list_export_and_clear_shapes(self):
        proxy_config.CONFIG.setdefault("logging", {})["inference_log_retention_days"] = 3.0
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)

        res = self.client.get("/api/inference-logs", headers=self.headers,
                              params={"offset": 0, "limit": 10})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["offset"], 0)
        self.assertEqual(data["limit"], 10)
        self.assertEqual(len(data["logs"]), 1)

        exp = self.client.get("/api/inference-logs/export", headers=self.headers)
        self.assertEqual(exp.status_code, 200)
        self.assertEqual(exp.json()["total"], 1)
        self.assertIn("exported_at", exp.json())

        clr = self.client.post("/api/inference-logs/clear", headers=self.headers)
        self.assertEqual(clr.status_code, 200)
        self.assertEqual(clr.json()["status"], "cleared")
        self.assertEqual(clr.json()["cleared"], 1)

        # DELETE variant also clears.
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)
        dele = self.client.delete("/api/inference-logs", headers=self.headers)
        self.assertEqual(dele.status_code, 200)
        self.assertEqual(dele.json()["status"], "cleared")

    def test_exclude_endpoint_query_param(self):
        proxy_config.CONFIG.setdefault("logging", {})["inference_log_retention_days"] = 3.0
        for ep in ("/v1/models", "/v1/chat/completions", "/v1/models/abc"):
            proxy_config._sync_log_proxy_request(ep, "POST", {"model": "m"}, {"usage": {}}, 200)
        res = self.client.get(
            "/api/inference-logs", headers=self.headers,
            params={"offset": 0, "limit": 50, "exclude_endpoint": "/models"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["logs"][0]["endpoint"], "/v1/chat/completions")


class TestTtftLogStore(_LogStoreTestBase):
    """Prefill latency (TTFT) must be persisted for every entry, from both
    measurements: the proxy's own and the inference worker's reported value."""

    def test_records_both_ttft_values_rounded(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"},
            {"usage": {}}, 200, "worker-1", stream=True,
            duration_ms=1500.0, ttft_ms=123.45678, client_ttft_ms=98.4)
        entry = proxy_config.get_inference_logs(0, 10)["logs"][0]
        self.assertEqual(entry["ttft_ms"], 123.457)
        self.assertEqual(entry["client_ttft_ms"], 98.4)

    def test_keys_present_and_null_when_not_measured(self):
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)
        entry = proxy_config.get_inference_logs(0, 10)["logs"][0]
        # Schema stability: the keys always exist so exports/UI never have to
        # special-case their absence.
        self.assertIn("ttft_ms", entry)
        self.assertIn("client_ttft_ms", entry)
        self.assertIsNone(entry["ttft_ms"])
        self.assertIsNone(entry["client_ttft_ms"])

    def test_coerce_ms_rejects_bogus_values(self):
        self.assertIsNone(proxy_config._coerce_ms(None))
        self.assertIsNone(proxy_config._coerce_ms("123"))
        self.assertIsNone(proxy_config._coerce_ms(True))
        self.assertIsNone(proxy_config._coerce_ms(float("nan")))
        self.assertIsNone(proxy_config._coerce_ms(float("inf")))
        # A latency can never be negative.
        self.assertIsNone(proxy_config._coerce_ms(-0.001))
        self.assertIsNone(proxy_config._coerce_ms(-45.6))
        self.assertEqual(proxy_config._coerce_ms(0), 0.0)
        self.assertEqual(proxy_config._coerce_ms(1), 1.0)
        self.assertEqual(proxy_config._coerce_ms(12.3456), 12.346)

    def test_batch_requests_never_persist_ttft(self):
        """TTFT is undefined for a batch response: even a (hypothetical) value
        passed in must be dropped so the stored contract holds."""
        proxy_config.CONFIG["logging"]["inference_log_retention_days"] = 3.0
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200,
            None, stream=False, ttft_ms=99.0, client_ttft_ms=55.0)
        entry = proxy_config.get_inference_logs(0, 10)["logs"][0]
        self.assertIsNone(entry["ttft_ms"])
        self.assertIsNone(entry["client_ttft_ms"])


class TestStreamingTtftLogging(unittest.TestCase):
    """The streaming generator measures the proxy TTFT and forwards the
    worker-reported TTFT into the single log entry it emits."""

    def _run(self, items, client_ttft=None, request_t0=None, kind="chat",
             result=None):
        job = Job(id="job-1", kind=kind, payload={}, stream=True,
                  stream_queue=asyncio.Queue())
        job.client_ttft_ms = client_ttft
        job.result = result

        async def scenario():
            for item in items:
                await job.stream_queue.put(item)
            await job.stream_queue.put(None)
            async for _raw in real_stream_generator(
                job, "m", kind, request=None, worker=_FakeWorker(),
                registry=None, request_body={"model": "m"}, request_t0=request_t0,
            ):
                pass

        asyncio.run(scenario())
        return job

    def test_proxy_ttft_measured_and_client_ttft_forwarded(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([
                {"delta": "hi", "finish_reason": None},
                {"delta": "", "finish_reason": "stop"},
            ], client_ttft=42.0)
        self.assertEqual(len(calls), 1)
        kwargs = calls[0][1]
        self.assertIsNotNone(kwargs.get("ttft_ms"))
        self.assertGreaterEqual(kwargs["ttft_ms"], 0.0)
        self.assertEqual(kwargs.get("client_ttft_ms"), 42.0)

    def test_request_t0_is_used_as_the_ttft_origin(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([{"delta": "a", "finish_reason": "stop"}],
                      request_t0=time.perf_counter() - 0.25)
        self.assertEqual(len(calls), 1)
        kwargs = calls[0][1]
        # The origin predates the stream by ~250ms; TTFT must reflect that.
        self.assertGreaterEqual(kwargs["ttft_ms"], 200.0)
        # duration_ms must share the SAME origin: a total duration can never be
        # smaller than the time taken to emit the first token.
        self.assertGreaterEqual(kwargs["duration_ms"], kwargs["ttft_ms"])

    def test_proxy_ttft_also_recorded_on_the_job(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            job = self._run([{"delta": "hi", "finish_reason": "stop"}])
        self.assertIsNotNone(job.proxy_ttft_ms)
        self.assertEqual(job.proxy_ttft_ms, calls[0][1]["ttft_ms"])

    def test_reasoning_first_token_sets_proxy_ttft(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([
                {"delta": "", "finish_reason": None, "reasoning_content": "hmm"},
                {"delta": "answer", "finish_reason": "stop"},
            ])
        self.assertIsNotNone(calls[0][1]["ttft_ms"])

    def test_tool_call_first_token_sets_proxy_ttft(self):
        calls = []
        calls_payload = [{"index": 0, "id": "c1", "type": "function",
                          "function": {"name": "f", "arguments": "{}"}}]
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([
                {"delta": "", "finish_reason": None, "tool_calls": calls_payload},
                {"delta": "", "finish_reason": "tool_calls"},
            ])
        self.assertIsNotNone(calls[0][1]["ttft_ms"])

    def test_empty_tool_call_list_is_not_a_token(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([
                {"delta": "", "finish_reason": None, "tool_calls": []},
                {"delta": "late", "finish_reason": "stop"},
            ])
        assembled = calls[0][0][3]
        message = assembled["choices"][0]["message"]
        # An empty tool_calls frame is not generated output.
        self.assertNotIn("tool_calls", message)
        self.assertEqual(message["content"], "late")
        self.assertEqual(calls[0][0][4], 200)

    def test_tool_call_only_empty_stream_is_empty_output_error(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([
                {"delta": "", "finish_reason": None, "tool_calls": []},
                {"delta": "", "finish_reason": "stop"},
            ])
        # Nothing was actually generated, so this is an empty backend output.
        self.assertEqual(calls[0][0][4], 500)
        self.assertIsNone(calls[0][1]["ttft_ms"])

    def test_completion_stream_measures_ttft(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([{"delta": "wor", "finish_reason": "stop"}],
                      kind="completion")
        self.assertEqual(calls[0][0][0], "/v1/completions")
        self.assertIsNotNone(calls[0][1]["ttft_ms"])

    def test_metadata_only_stream_has_no_proxy_ttft(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([{"delta": "", "finish_reason": "stop"}])
        self.assertIsNone(calls[0][1].get("ttft_ms"))

    def test_worker_ttft_prefers_field_over_result_key(self):
        job = Job(id="j", kind="chat", payload={}, stream=True,
                  stream_queue=asyncio.Queue())
        self.assertIsNone(_worker_ttft_ms(job))
        job.client_ttft_ms = 12.5
        self.assertEqual(_worker_ttft_ms(job), 12.5)
        # Fall back to the result payload when only that was populated.
        job2 = Job(id="j2", kind="chat", payload={}, stream=True,
                   stream_queue=asyncio.Queue())
        job2.result = {"ttft_ms": 9.25}
        self.assertEqual(_worker_ttft_ms(job2), 9.25)
        # A bogus reported value is ignored rather than logged verbatim.
        job2.result = {"ttft_ms": "fast"}
        self.assertIsNone(_worker_ttft_ms(job2))

    def test_client_ttft_from_result_payload_is_logged(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([{"delta": "hi", "finish_reason": "stop"}],
                      result={"ttft_ms": 33.0, "text": "hi"})
        self.assertEqual(calls[0][1].get("client_ttft_ms"), 33.0)


class TestFinalizeUsage(unittest.TestCase):
    """A completed generation must never be logged as 0/0/0 tokens.

    llama-server only returns a usage object for a streamed response when it was
    asked to, so the proxy resolves usage from (1) what the backend reported,
    (2) the worker's own count, then (3) a request/response estimate.
    """

    def test_reported_usage_is_used_verbatim(self):
        usage = finalize_usage(
            "chat", {"messages": [{"role": "user", "content": "hi"}]}, "hello",
            reported={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
        self.assertEqual(usage, {"prompt_tokens": 3, "completion_tokens": 2,
                                 "total_tokens": 5})

    def test_all_zero_usage_falls_back_to_worker_count(self):
        """An all-zero usage object must be treated as 'absent'."""
        usage = finalize_usage(
            "chat", {"messages": [{"role": "user", "content": "12345678"}]},
            "hello world!",
            reported={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            fallback={"completion_tokens": 42},
            produced_tokens=7,
        )
        # Completion takes the worker's exact count (its fallback beats the
        # proxy's own delta count), prompt is estimated from the request.
        self.assertEqual(usage["completion_tokens"], 42)
        self.assertGreater(usage["prompt_tokens"], 0)
        self.assertEqual(usage["total_tokens"],
                         usage["prompt_tokens"] + usage["completion_tokens"])

    def test_partial_usage_is_completed_per_field(self):
        usage = finalize_usage(
            "chat", {"messages": [{"role": "user", "content": "hi there"}]}, "ok",
            reported={"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 0},
            produced_tokens=4,
        )
        self.assertEqual(usage["prompt_tokens"], 9)
        self.assertEqual(usage["completion_tokens"], 4)
        self.assertEqual(usage["total_tokens"], 13)

    def test_estimates_when_nothing_reported(self):
        usage = finalize_usage(
            "chat",
            {"messages": [{"role": "user", "content": "x" * 400}]},
            "y" * 200,
        )
        # Input estimated from the message length, output from the response text.
        self.assertEqual(usage["prompt_tokens"], 4 + 400 // 4)
        self.assertEqual(usage["completion_tokens"], 200 // 4)
        self.assertEqual(usage["total_tokens"],
                         usage["prompt_tokens"] + usage["completion_tokens"])

    def test_completion_kind_estimates_from_the_prompt(self):
        usage = finalize_usage("completion", {"prompt": "z" * 80}, "reply")
        self.assertEqual(usage["prompt_tokens"], 20)
        self.assertGreater(usage["completion_tokens"], 0)

    def test_never_negative_and_ignores_bogus_counts(self):
        usage = finalize_usage(
            "chat", {"messages": []}, "",
            reported={"prompt_tokens": -5, "completion_tokens": "lots",
                      "total_tokens": None},
            produced_tokens=-3,
        )
        self.assertEqual(usage, {"prompt_tokens": 0, "completion_tokens": 0,
                                 "total_tokens": 0})

    def test_produced_token_count_is_exact_for_a_stream(self):
        usage = finalize_usage("chat", {}, "some text", produced_tokens=17)
        self.assertEqual(usage["completion_tokens"], 17)
        self.assertEqual(usage["total_tokens"], 17)

    def test_total_never_understates_its_parts(self):
        """A partial backend total must not contradict prompt + completion."""
        usage = finalize_usage(
            "chat", {"messages": [{"role": "user", "content": "hello"}]}, "hi",
            reported={"prompt_tokens": 50, "completion_tokens": 0,
                      "total_tokens": 50},
            produced_tokens=25,
        )
        self.assertEqual(usage["prompt_tokens"], 50)
        self.assertEqual(usage["completion_tokens"], 25)
        self.assertEqual(usage["total_tokens"], 75)


class TestUsageEstimatedFlag(unittest.TestCase):
    """"estimated" must mean "guessed from text length", never merely "derived"."""

    def test_reported_usage_is_not_estimated(self):
        usage, estimated = proxy_jobs.resolve_usage(
            "chat", {"messages": [{"role": "user", "content": "hi"}]}, "hello",
            reported={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
        self.assertEqual(usage["total_tokens"], 5)
        self.assertFalse(estimated)

    def test_counted_stream_tokens_are_not_estimated(self):
        # A counted stream (one delta == one token) plus a worker prompt count
        # is real telemetry, not a guess.
        usage, estimated = proxy_jobs.resolve_usage(
            "chat", {"messages": []}, "hi",
            fallback={"prompt_tokens": 9, "completion_tokens": 4},
            produced_tokens=4)
        self.assertEqual(usage, {"prompt_tokens": 9, "completion_tokens": 4,
                                 "total_tokens": 13})
        self.assertFalse(estimated)

    def test_text_estimates_are_flagged(self):
        _, estimated = proxy_jobs.resolve_usage(
            "chat", {"messages": [{"role": "user", "content": "hello there"}]},
            "some generated text")
        self.assertTrue(estimated)

    def test_tool_call_estimate_is_flagged(self):
        _, estimated = proxy_jobs.resolve_usage(
            "chat", {"messages": []}, "",
            tool_calls_text='[{"function": {"name": "f", "arguments": "{}"}}]')
        self.assertTrue(estimated)

    def test_mixed_text_and_tool_calls_includes_both(self):
        usage, estimated = proxy_jobs.resolve_usage(
            "chat", {"messages": []}, "text",
            fallback={"completion_tokens": 3},
            produced_tokens=3,
            tool_calls_text='[{"function": {"name": "f", "arguments": "{}"}}]',
        )
        # The counted text share survives and the tool-call share is added.
        self.assertGreater(usage["completion_tokens"], 3)
        self.assertTrue(estimated)

    def test_reported_completion_is_never_augmented(self):
        """The backend's own completion count already includes tool calls."""
        usage, estimated = proxy_jobs.resolve_usage(
            "chat", {"messages": []}, "text",
            reported={"prompt_tokens": 5, "completion_tokens": 9,
                      "total_tokens": 14},
            tool_calls_text='[{"function": {"name": "f", "arguments": "{}"}}]',
        )
        self.assertEqual(usage["completion_tokens"], 9)
        self.assertFalse(estimated)

    def test_nothing_produced_is_not_estimated(self):
        usage, estimated = proxy_jobs.resolve_usage("chat", {"messages": []}, "")
        self.assertEqual(usage, {"prompt_tokens": 0, "completion_tokens": 0,
                                 "total_tokens": 0})
        self.assertFalse(estimated)

    def test_sync_log_records_the_flag(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logs.json")
            orig = proxy_config.PROXY_LOGS_FILE
            proxy_config.PROXY_LOGS_FILE = type(orig)(path)
            with proxy_config._PROXY_LOGS_LOCK:
                proxy_config._PROXY_LOGS_CACHE = None
            try:
                proxy_config._sync_log_proxy_request(
                    "/v1/chat/completions", "POST", {"model": "m"},
                    {"usage": {}}, 200, None, stream=True, usage_estimated=True)
                proxy_config._sync_log_proxy_request(
                    "/v1/completions", "POST", {"model": "m"},
                    {"usage": {}}, 200)
                by_endpoint = {e["endpoint"]: e
                               for e in proxy_config.get_inference_logs(0, 10)["logs"]}
                self.assertTrue(
                    by_endpoint["/v1/chat/completions"]["usage_estimated"])
                self.assertFalse(by_endpoint["/v1/completions"]["usage_estimated"])
            finally:
                proxy_config.PROXY_LOGS_FILE = orig
                with proxy_config._PROXY_LOGS_LOCK:
                    proxy_config._PROXY_LOGS_CACHE = None


class TestStreamUsageLogging(unittest.TestCase):
    """The streamed log entry must carry real token counts, not 0/0/0."""

    def _run(self, items, request_body=None, result=None, kind="chat"):
        job = Job(id="job-1", kind=kind, payload={}, stream=True,
                  stream_queue=asyncio.Queue())
        job.result = result

        async def scenario():
            for item in items:
                await job.stream_queue.put(item)
            await job.stream_queue.put(None)
            async for _raw in real_stream_generator(
                job, "m", kind, request=None, worker=_FakeWorker(),
                registry=None, request_body=request_body):
                pass

        asyncio.run(scenario())

    def _assembled(self, items, **kwargs):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run(items, **kwargs)
        return calls[0][0][3]

    def test_stream_without_backend_usage_is_not_logged_as_zero(self):
        assembled = self._assembled(
            [{"delta": "Hel", "finish_reason": None},
             {"delta": "lo", "finish_reason": "stop"}],
            request_body={"model": "m",
                          "messages": [{"role": "user", "content": "hello there"}]},
        )
        usage = assembled["usage"]
        self.assertGreater(usage["prompt_tokens"], 0)
        # Two streamed deltas == two generated tokens.
        self.assertEqual(usage["completion_tokens"], 2)
        self.assertEqual(usage["total_tokens"],
                         usage["prompt_tokens"] + usage["completion_tokens"])

    def test_worker_reported_usage_fills_in_a_missing_prompt_count(self):
        assembled = self._assembled(
            [{"delta": "hi", "finish_reason": "stop"}],
            request_body={"model": "m",
                          "messages": [{"role": "user", "content": "hello"}]},
            result={"usage": {"completion_tokens": 11}},
        )
        self.assertEqual(assembled["usage"]["completion_tokens"], 11)
        self.assertGreater(assembled["usage"]["prompt_tokens"], 0)

    def test_backend_reported_usage_is_kept(self):
        usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        assembled = self._assembled(
            [{"delta": "hi", "finish_reason": None},
             {"delta": "", "finish_reason": "stop", "usage": usage}],
            request_body={"model": "m", "messages": []},
        )
        self.assertEqual(assembled["usage"], usage)

    def test_reasoning_only_stream_counts_reasoning_tokens(self):
        assembled = self._assembled(
            [{"delta": "", "finish_reason": None, "reasoning_content": "think"},
             {"delta": "", "finish_reason": None, "reasoning_content": " hard"},
             {"delta": "", "finish_reason": "stop"}],
            request_body={"model": "m", "messages": []},
        )
        self.assertEqual(assembled["usage"]["completion_tokens"], 2)

    def test_stream_flags_estimated_usage(self):
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([{"delta": "hi", "finish_reason": "stop"}],
                      request_body={"model": "m",
                                    "messages": [{"role": "user", "content": "hello"}]})
        self.assertTrue(calls[0][1]["usage_estimated"])

    def test_stream_does_not_flag_reported_usage(self):
        usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        calls = []
        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: calls.append((a, k))):
            self._run([{"delta": "hi", "finish_reason": None},
                       {"delta": "", "finish_reason": "stop", "usage": usage}],
                      request_body={"model": "m", "messages": []})
        self.assertFalse(calls[0][1]["usage_estimated"])
        self.assertEqual(calls[0][0][3]["usage"], usage)

    def test_tool_call_only_stream_is_not_zero_output_tokens(self):
        """A tool call has no ``text`` (content is null) but is still output."""
        calls = [{"index": 0, "id": "c1", "type": "function",
                  "function": {"name": "get_weather",
                               "arguments": "{\"city\":\"Paris\"}"}}]
        assembled = self._assembled(
            [{"delta": "", "finish_reason": None, "tool_calls": calls},
             {"delta": "", "finish_reason": "tool_calls"}],
            request_body={"model": "m", "messages": [{"role": "user", "content": "w?"}]},
        )
        self.assertGreater(assembled["usage"]["completion_tokens"], 0)
        self.assertGreater(assembled["usage"]["prompt_tokens"], 0)
        self.assertEqual(assembled["choices"][0]["message"]["content"], None)


class TestPerformanceAuditLogPath(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.tmp.name, "logs.json")
        self._orig_file = proxy_config.PROXY_LOGS_FILE
        self._orig_logging = json.loads(json.dumps(proxy_config.CONFIG.get("logging", {})))
        proxy_config.PROXY_LOGS_FILE = type(self._orig_file)(self.log_path)
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None
        proxy_config._LOG_APPENDS_SINCE_COMPACT = 0

    def tearDown(self):
        proxy_config.PROXY_LOGS_FILE = self._orig_file
        proxy_config.CONFIG["logging"] = self._orig_logging
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None
        proxy_config._LOG_APPENDS_SINCE_COMPACT = 0
        self.tmp.cleanup()

    def test_log_append_keeps_cache_valid_and_serves_from_memory(self):
        # First append writes to disk and populates cache.
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m1"}, {"usage": {}}, 200)
        self.assertIsNotNone(proxy_config._PROXY_LOGS_CACHE)
        self.assertEqual(len(proxy_config._PROXY_LOGS_CACHE[1]), 1)

        # Second append prepends to cache without invalidating it.
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m2"}, {"usage": {}}, 200)
        self.assertIsNotNone(proxy_config._PROXY_LOGS_CACHE)
        self.assertEqual(len(proxy_config._PROXY_LOGS_CACHE[1]), 2)
        self.assertEqual(proxy_config._PROXY_LOGS_CACHE[1][0]["model"], "m2")

        # get_inference_logs serves directly from cache without reading disk.
        with patch.object(proxy_config.Path, "read_text", side_effect=AssertionError("disk read called")):
            res = proxy_config.get_inference_logs(offset=0, limit=10)
            self.assertEqual(res["total"], 2)
            self.assertEqual(res["logs"][0]["model"], "m2")
            self.assertEqual(res["logs"][1]["model"], "m1")

    def test_repeated_append_skips_looks_like_whole_document(self):
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)
        with patch.object(proxy_config, "_looks_like_whole_document", side_effect=AssertionError("unnecessary check")):
            proxy_config._sync_log_proxy_request(
                "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)
            proxy_config._sync_log_proxy_request(
                "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)

    def test_models_polling_does_not_write_to_inference_logs_by_default(self):
        import proxy_api
        from proxy_workers import REGISTRY
        proxy_config.CONFIG.setdefault("logging", {})["log_models_endpoint"] = False
        proxy_config.CONFIG["worker_shared_secret"] = "sec"
        proxy_config.CONFIG["client_api_keys"] = ["sec"]

        app = FastAPI()
        app.include_router(proxy_api.create_router(REGISTRY))
        client = TestClient(app)

        res = client.get("/v1/models", headers={"Authorization": "Bearer sec"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(proxy_config.get_inference_logs()["total"], 0)

        # Enabling the config flag logs models polling
        proxy_config.CONFIG["logging"]["log_models_endpoint"] = True
        res = client.get("/v1/models", headers={"Authorization": "Bearer sec"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(proxy_config.get_inference_logs()["total"], 1)

    def test_secret_fallback_cached(self):
        proxy_config._ORCH_API_SECRET_CACHED = None
        proxy_config._ORCH_API_SECRET_CACHE_KEY = None
        with patch.dict(os.environ, {"ORCHESTRATOR_CONFIG": ""}):
            sec1 = proxy_config._get_orchestrator_api_secret_fallback()
            with patch("os.path.exists", side_effect=AssertionError("unexpected filesystem probe")):
                sec2 = proxy_config._get_orchestrator_api_secret_fallback()
                self.assertEqual(sec1, sec2)

    def test_concurrent_append_during_cold_cache_load_survives(self):
        """If a request logs concurrently while a cold-cache load reads/parses, the appended entry is merged and never lost."""
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "initial-1"}, {"usage": {}}, 200)
        # Invalidate cache to simulate cold read
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None

        original_sort_key = proxy_config._entry_sort_key
        interleaved = False

        def hook_sort_key(entry):
            nonlocal interleaved
            if not interleaved:
                interleaved = True
                # Simulate a concurrent append happening while parsing/sorting
                proxy_config._sync_log_proxy_request(
                    "/v1/chat/completions", "POST", {"model": "concurrent-2"}, {"usage": {}}, 200)
            return original_sort_key(entry)

        with patch.object(proxy_config, "_entry_sort_key", side_effect=hook_sort_key):
            loaded = proxy_config._load_proxy_logs()

        models = [e["model"] for e in loaded]
        self.assertIn("concurrent-2", models)
        self.assertIn("initial-1", models)
        self.assertEqual(models[0], "concurrent-2")

    def test_log_cache_is_deque_without_linear_scan(self):
        from collections import deque
        proxy_config._sync_log_proxy_request(
            "/v1/chat/completions", "POST", {"model": "m"}, {"usage": {}}, 200)
        self.assertIsInstance(proxy_config._PROXY_LOGS_CACHE[1], deque)
        self.assertEqual(proxy_config._PROXY_LOGS_CACHE[1].maxlen, proxy_config.MAX_INFERENCE_LOG_ENTRIES)


class TestResultTextForUsage(unittest.TestCase):
    def test_text_and_reasoning_are_joined(self):
        self.assertEqual(proxy_jobs.result_text_for_usage({"text": "hi"}), "hi")
        self.assertEqual(
            proxy_jobs.result_text_for_usage({"reasoning_content": "think"}), "think")
        self.assertEqual(
            proxy_jobs.result_text_for_usage({"text": "a", "reasoning_content": "b"}), "ab")

    def test_tool_calls_are_serialised_separately(self):
        result = {"text": "", "tool_calls": [{"id": "c", "function": {"name": "f"}}]}
        self.assertEqual(proxy_jobs.result_text_for_usage(result), "")
        text = proxy_jobs.tool_calls_text_for_usage(result)
        self.assertIn("f", text)
        self.assertGreater(len(text), 0)

    def test_handles_missing_and_odd_shapes(self):
        self.assertEqual(proxy_jobs.result_text_for_usage(None), "")
        self.assertEqual(proxy_jobs.tool_calls_text_for_usage(None), "")
        self.assertEqual(proxy_jobs.tool_calls_text_for_usage({"text": "hi"}), "")
        self.assertEqual(proxy_jobs.tool_calls_text_for_usage({"tool_calls": []}), "")


if __name__ == "__main__":
    unittest.main()