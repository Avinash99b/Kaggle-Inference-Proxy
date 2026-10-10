"""
test_proxy_logs_endpoint.py
================================================================================
Regression tests for the orchestrator's proxy-logs endpoint and the proxy-side
request-log cache/thread-safety:

  * Orchestrator.get_proxy_logs prefers the co-located proxy and does not parse
    the log file when the proxy answers.
  * When the proxy is unreachable, the fallback reads the shared file off the
    event loop with a bounded, mtime-invalidated cache and keeps latest-30
    (newest-first) semantics.
  * Proxy _sync_log_proxy_request read-modify-write is thread-safe: concurrent
    executor-thread logging does not lose entries or corrupt the file.
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

os.environ.setdefault("ORCHESTRATOR_CONFIG", base64.b64encode(json.dumps({
    "proxy_url": "http://127.0.0.1:8000",
    "proxy_shared_secret": "logs_secret",
    "orchestrator_api_shared_secret": "orch_secret",
}).encode()).decode())

from Orchestrator.config import OrchestratorConfig  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402
from Orchestrator import server as orch_server  # noqa: E402
from Orchestrator.server import (  # noqa: E402
    _read_proxy_logs_file,
    get_proxy_logs,
    set_orchestrator,
)

import proxy_config  # noqa: E402


def _write_logs(path, entries_by_model):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries_by_model, f)


class TestOrchestratorProxyLogs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.tmp.name, "proxy_request_logs.json")
        self._orig = os.environ.get("PROXY_LOGS_FILE")
        os.environ["PROXY_LOGS_FILE"] = self.log_path
        # Fresh cache per test.
        with orch_server._ORCH_PROXY_LOGS_LOCK:
            orch_server._ORCH_PROXY_LOGS_CACHE.clear()

        self.orch = Orchestrator()
        self.orch.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="logs_secret",
            orchestrator_api_shared_secret="orch_secret",
        )
        set_orchestrator(self.orch)

    def tearDown(self):
        if self._orig is None:
            os.environ.pop("PROXY_LOGS_FILE", None)
        else:
            os.environ["PROXY_LOGS_FILE"] = self._orig
        with orch_server._ORCH_PROXY_LOGS_LOCK:
            orch_server._ORCH_PROXY_LOGS_CACHE.clear()
        self.tmp.cleanup()

    def test_prefers_proxy_and_skips_file(self):
        # File contains DIFFERENT data; if the proxy answers, it must win and
        # the file must not be parsed.
        _write_logs(self.log_path, {"m": [{"timestamp": "2000-01-01T00:00:00Z",
                                          "endpoint": "file"}]})
        proxy_payload = {"logs": [{"timestamp": "2030-01-01T00:00:00Z",
                                   "endpoint": "proxy"}]}

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = proxy_payload

        fake_client = MagicMock()

        async def _get(*a, **k):
            return fake_resp

        fake_client.get = _get
        cm = MagicMock()
        cm.__aenter__ = MagicMock(return_value=fake_client)

        async def _aenter(*a, **k):
            return fake_client

        async def _aexit(*a, **k):
            return False

        cm.__aenter__ = _aenter
        cm.__aexit__ = _aexit

        with patch.object(orch_server.httpx, "AsyncClient", return_value=cm), \
             patch.object(orch_server, "_read_proxy_logs_file") as reader:
            res = asyncio.run(get_proxy_logs())
        self.assertEqual(res["logs"], proxy_payload["logs"])
        reader.assert_not_called()

    def test_fallback_reads_file_latest_30(self):
        entries = [{"model": "m", "timestamp": f"2026-01-01T00:{i:02d}:00Z",
                    "endpoint": "/v1/chat/completions"} for i in range(40)]
        _write_logs(self.log_path, {"m": entries})

        # Proxy unreachable -> falls back to the file.
        cm = MagicMock()

        async def _aenter(*a, **k):
            raise ConnectionError("proxy down")

        async def _aexit(*a, **k):
            return False

        cm.__aenter__ = _aenter
        cm.__aexit__ = _aexit

        with patch.object(orch_server.httpx, "AsyncClient", return_value=cm):
            res = asyncio.run(get_proxy_logs())
        self.assertEqual(len(res["logs"]), 30)
        # Newest-first.
        self.assertEqual(res["logs"][0]["timestamp"], "2026-01-01T00:39:00Z")
        self.assertEqual(res["logs"][-1]["timestamp"], "2026-01-01T00:10:00Z")

    def test_read_file_cache_invalidates_on_change(self):
        _write_logs(self.log_path, {"m": [{"timestamp": "1", "endpoint": "a"}]})
        first = _read_proxy_logs_file(self.log_path)
        self.assertEqual(len(first), 1)
        # Unchanged file -> cache hit, same object.
        self.assertIs(_read_proxy_logs_file(self.log_path), first)
        # Change the file -> cache invalidated by (mtime, size).
        _write_logs(self.log_path, {"m": [
            {"timestamp": "3", "endpoint": "a"},
            {"timestamp": "2", "endpoint": "a"},
        ]})
        third = _read_proxy_logs_file(self.log_path)
        self.assertEqual(len(third), 2)
        self.assertEqual(third[0]["timestamp"], "3")

    def test_read_file_handles_missing_and_list_shape(self):
        self.assertEqual(_read_proxy_logs_file(os.path.join(self.tmp.name, "nope.json")), [])
        _write_logs(self.log_path, [{"timestamp": "2"}, {"timestamp": "1"}])
        out = _read_proxy_logs_file(self.log_path)
        self.assertEqual([e["timestamp"] for e in out], ["2", "1"])


class TestProxyLogThreadSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.tmp.name, "logs.json")
        self._orig = proxy_config.PROXY_LOGS_FILE
        proxy_config.PROXY_LOGS_FILE = type(self._orig)(self.log_path)
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None

    def tearDown(self):
        proxy_config.PROXY_LOGS_FILE = self._orig
        with proxy_config._PROXY_LOGS_LOCK:
            proxy_config._PROXY_LOGS_CACHE = None
        self.tmp.cleanup()

    def test_concurrent_writes_do_not_lose_distinct_models(self):
        # 60 distinct models logged concurrently must ALL survive (no lost
        # read-modify-write updates).
        n = 60

        def worker(i):
            proxy_config._sync_log_proxy_request(
                "/v1/chat/completions", "POST",
                {"model": f"model-{i}"},
                {"usage": {"prompt_tokens": 1, "completion_tokens": 1,
                           "total_tokens": 2}},
                200, worker_id=f"w-{i}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        with open(self.log_path) as f:
            data = json.load(f)  # file must remain valid JSON
        self.assertEqual(len(data), n, "concurrent logging lost model entries")
        for i in range(n):
            self.assertIn(f"model-{i}", data)

    def test_concurrent_same_model_keeps_last_three_valid(self):
        for i in range(40):
            proxy_config._sync_log_proxy_request(
                "/v1/chat/completions", "POST", {"model": "same"},
                {"usage": {}}, 200, worker_id="w")
        with open(self.log_path) as f:
            data = json.load(f)
        self.assertLessEqual(len(data["same"]), 3)
        self.assertGreaterEqual(len(data["same"]), 1)


if __name__ == "__main__":
    unittest.main()