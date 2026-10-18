"""
test_worker_llama_server_lifecycle.py
================================================================================
Focused tests for the rewritten Proxy-Client/inferece_client.py entrypoint:
  * no llama_cpp / deleted-module imports remain
  * native MTP mapping (explicit enable_mtp -> --spec-type draft-mtp)
  * build-flag composition
  * job result/streaming error coercion
  * BackendManager reload/kill behavior with fakes
  * ProxyClient heartbeat/model payload and HMAC signing
  * WS job dispatch and cancel wiring (with a fake WebSocket)

These run without a GPU, a real binary, or a network.
"""

import asyncio
import hashlib
import hmac
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))

os.environ.setdefault("TARGET_MODEL_REPO", "test/model")
os.environ.setdefault("FILE_NAME", "model.gguf")
os.environ["SKIP_BACKEND_INSTALL"] = "1"
os.environ.setdefault("WORKER_CONFIG_PATH", os.path.join(PROJECT_ROOT,
                                                         "Proxy-Client",
                                                         "inference_server_config.json"))

import inferece_client as w  # noqa: E402


class TestNoLegacyImports(unittest.TestCase):
    def test_source_has_no_llama_cpp_or_deleted_modules(self):
        src_path = os.path.join(PROJECT_ROOT, "Proxy-Client", "inferece_client.py")
        with open(src_path) as f:
            src = f.read()
        for forbidden in ("import llama_cpp", "from llama_cpp",
                          "model_capabilities", "ssm_checkpoint_manager",
                          "inference_runner_proc"):
            self.assertNotIn(forbidden, src, f"forbidden reference: {forbidden}")

    def test_runtime_has_no_llama_cpp(self):
        self.assertFalse(hasattr(w, "Llama"))
        self.assertFalse(hasattr(w, "PersistentRunner"))
        self.assertFalse(hasattr(w, "DualGpuEmbeddingPool"))

    def test_intentional_removal_of_old_mtp_and_ssm_internals(self):
        # Old MTP stats/detection and SSM checkpointing internals must be gone.
        for removed in ("detect_model_capabilities", "attach_mtp_draft_model",
                        "patch_llama_for_mtp_if_needed", "are_mtp_symbols_available",
                        "SSMCheckpointManager", "model_capabilities_module"):
            self.assertFalse(hasattr(w, removed), f"{removed} should be removed")

    def test_removed_long_poll_transport_config(self):
        transport = w.DEFAULT_CONFIG["transport"]
        for dead in ("prefer_websocket", "poll_interval_seconds", "long_poll_wait_seconds",
                     "ws_failure_threshold_before_poll_fallback"):
            self.assertNotIn(dead, transport)
        self.assertIn("reconnect_initial_backoff_seconds", transport)
        self.assertIn("reconnect_max_backoff_seconds", transport)


class TestMTPMapping(unittest.TestCase):
    def test_explicit_enable_mtp_maps_to_spec_type(self):
        cfg = {"llama_server": {"build_flags": ["--jinja"], "enable_mtp": True}}
        flags = w.build_llama_server_build_flags(cfg)
        self.assertIn("--spec-type", flags)
        self.assertEqual(flags[flags.index("--spec-type") + 1], "draft-mtp")

    def test_disabled_mtp_omits_spec_type(self):
        cfg = {"llama_server": {"build_flags": ["--jinja"], "enable_mtp": False}}
        self.assertNotIn("--spec-type", w.build_llama_server_build_flags(cfg))

    def test_env_overrides_config(self):
        with patch.dict(os.environ, {"ENABLE_MTP": "1"}, clear=False):
            self.assertTrue(w.resolve_enable_mtp({"llama_server": {"enable_mtp": False}}))
        with patch.dict(os.environ, {"ENABLE_MTP": "0"}, clear=False):
            self.assertFalse(w.resolve_enable_mtp({"llama_server": {"enable_mtp": True}}))

    def test_no_duplicate_spec_type(self):
        cfg = {"llama_server": {"build_flags": ["--spec-type", "draft-mtp"],
                                "enable_mtp": True}}
        flags = w.build_llama_server_build_flags(cfg)
        self.assertEqual(flags.count("--spec-type"), 1)


class TestErrorCoercion(unittest.TestCase):
    def test_prefix_added_once(self):
        self.assertEqual(w._coerce_worker_error(RuntimeError("boom")), "inference_error: boom")

    def test_known_prefix_preserved(self):
        for prefix in ("cancelled:", "context_length_exceeded:", "backend_error:",
                       "model_not_available:", "cuda_out_of_memory:"):
            self.assertEqual(w._coerce_worker_error(RuntimeError(prefix + "x")), prefix + "x")

    def test_backend_error_classification(self):
        from llama_server_client import BackendError
        e = BackendError(400, json.dumps({"error": {"message": "prompt is too long"}}),
                         "http://x")
        self.assertTrue(w._classify_backend_error(e).startswith("context_length_exceeded:"))
        e2 = BackendError(500, "CUDA out of memory", "http://x")
        self.assertTrue(w._classify_backend_error(e2).startswith("cuda_out_of_memory:"))


class TestModelPayloadAndSigning(unittest.TestCase):
    def _client(self):
        return w.ProxyClient(w.CONFIG, "test/model/model.gguf", "test/model", "model.gguf")

    def test_model_payload_shape(self):
        client = self._client()
        payload = client._worker_model_payload()
        self.assertEqual(payload["repo"], "test/model")
        self.assertEqual(payload["file"], "model.gguf")
        self.assertIn("supports_embeddings", payload)
        self.assertIn("supports_mtp", payload)
        self.assertIn("supports_vision", payload)

    def test_signature_is_hmac_of_worker_and_ts(self):
        client = self._client()
        signed = client._sign()
        expected = hmac.new(client.secret.encode(),
                            f"{client.worker_id}:{signed['timestamp']}".encode(),
                            hashlib.sha256).hexdigest()
        self.assertEqual(signed["signature"], expected)

    def test_heartbeat_payload(self):
        client = self._client()
        with patch.object(w, "aggregate_gpu_stats", return_value={"total_mb": 1}):
            payload = asyncio.run(client._heartbeat_payload())
        self.assertEqual(payload["type"], "heartbeat")
        self.assertEqual(payload["current_model"], "test/model/model.gguf")
        self.assertIn("n_ctx", payload)


class TestBackendManager(unittest.TestCase):
    def _manager(self):
        return w.BackendManager(dict(w.CONFIG), "test/model/model.gguf")

    def test_reload_skips_when_same_ctx(self):
        mgr = self._manager()
        sup = MagicMock()
        mgr.supervisor = sup
        mgr.client = MagicMock()
        mgr._n_ctx = 4096
        mgr._ready = True
        self.assertTrue(mgr.reload(4096))
        sup.start_with_oom_retries.assert_not_called()

    def test_reload_uses_oom_retries_and_updates_ctx(self):
        mgr = self._manager()
        sup = MagicMock()
        sup.base_url.return_value = "http://127.0.0.1:1"
        sup.n_ctx = 2048
        mgr.supervisor = sup
        mgr.client = MagicMock()
        mgr._n_ctx = 4096
        with patch.object(w, "LlamaServerClient", return_value=MagicMock()):
            self.assertTrue(mgr.reload(2048))
        sup.stop.assert_called_once()
        sup.start_with_oom_retries.assert_called_once()
        self.assertEqual(mgr._n_ctx, 2048)
        self.assertTrue(mgr._ready)

    def test_reload_failure_restores_previous_context(self):
        mgr = self._manager()
        sup = MagicMock()
        sup.base_url.return_value = "http://127.0.0.1:1"

        calls = {"n": 0}

        def start_with_retries():
            calls["n"] += 1
            if calls["n"] == 1:
                # requested context fails
                raise w.LlamaServerStartupError("oom", category="oom")
            sup.n_ctx = 4096  # restored context succeeds

        sup.start_with_oom_retries.side_effect = start_with_retries
        mgr.supervisor = sup
        mgr.client = MagicMock()
        mgr._n_ctx = 4096
        with patch.object(w, "LlamaServerClient", return_value=MagicMock()):
            ok = mgr.reload(8192)
        self.assertFalse(ok)
        self.assertEqual(sup.n_ctx, 4096)
        self.assertTrue(mgr._ready)

    def test_ensure_ready_recovers_crashed_process(self):
        mgr = self._manager()
        dead = MagicMock()
        dead.is_alive.return_value = False
        mgr.supervisor = dead
        mgr._ready = True
        with patch.object(mgr, "start") as start:
            # start is a no-op mock, so simulate it making us ready again.
            def _start():
                mgr._ready = True
                mgr.supervisor = MagicMock()
                mgr.supervisor.is_alive.return_value = True
            start.side_effect = _start
            mgr.ensure_ready()
        start.assert_called_once()
        dead.stop.assert_called_once()
        self.assertTrue(mgr.ready)

    def test_ensure_ready_raises_when_recovery_fails(self):
        mgr = self._manager()
        mgr.supervisor = None
        mgr._ready = False
        with patch.object(mgr, "start", side_effect=RuntimeError("cannot start")):
            with self.assertRaises(RuntimeError):
                mgr.ensure_ready()

    def test_kill_all_restarts(self):
        mgr = self._manager()
        old_sup = MagicMock()
        mgr.supervisor = old_sup
        mgr.client = MagicMock()
        mgr._ready = True
        with patch.object(mgr, "start") as start:
            mgr.kill_all()
        old_sup.stop.assert_called_once()
        start.assert_called_once()

    def test_stop_closes_client_and_supervisor(self):
        mgr = self._manager()
        mgr.supervisor = MagicMock()
        mgr.client = MagicMock()
        mgr._ready = True
        mgr.stop()
        mgr.supervisor.stop.assert_called_once()
        self.assertFalse(mgr._ready)

    def test_get_client_returns_active_client(self):
        mgr = self._manager()
        mgr.supervisor = MagicMock()
        mgr.supervisor.is_alive.return_value = True
        client = MagicMock()
        mgr.client = client
        mgr._ready = True
        self.assertIs(mgr.get_client(), client)

    def test_get_client_recovers_when_crashed(self):
        mgr = self._manager()
        dead = MagicMock()
        dead.is_alive.return_value = False
        mgr.supervisor = dead
        mgr._ready = True

        def _start():
            mgr._ready = True
            mgr.supervisor = MagicMock()
            mgr.supervisor.is_alive.return_value = True
            mgr.client = MagicMock()

        with patch.object(mgr, "start", side_effect=_start):
            client = mgr.get_client()
        self.assertIsNotNone(client)


class _FakeWS:
    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(json.loads(data))


def _run(coro):
    return asyncio.run(coro)


class TestProxyClientDispatch(unittest.TestCase):
    def _client(self):
        return w.ProxyClient(w.CONFIG, "test/model/model.gguf", "test/model", "model.gguf")

    def test_nonstream_job_sends_result(self):
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws
        with patch.object(w, "run_job", return_value={"result": {"text": "hi"}}) as rj:
            _run(client._run_and_send_job(ws, "job-1", {"kind": "chat", "stream": False}))
        self.assertTrue(any(m.get("type") == "result" for m in ws.sent))
        result_msg = [m for m in ws.sent if m.get("type") == "result"][0]
        self.assertEqual(result_msg["result"], {"text": "hi"})

    def test_stream_job_emits_chunks_and_done(self):
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws

        def fake_stream(payload, job_id, on_chunk):
            on_chunk("Hel", None, None, None)
            on_chunk("lo", None, None, None)
            on_chunk("", "stop", None, None)
            return {"text": "Hello", "finish_reason": "stop",
                    "usage": {"completion_tokens": 2}}

        with patch.object(w, "run_job_streaming", side_effect=fake_stream):
            _run(client.process_stream_job(ws, "job-2", {"kind": "chat", "stream": True}))

        types = [m["type"] for m in ws.sent]
        self.assertIn("stream_chunk", types)
        self.assertIn("stream_done", types)
        chunks = [m for m in ws.sent if m["type"] == "stream_chunk"]
        self.assertEqual("".join(c["delta"] for c in chunks), "Hello")
        done = [m for m in ws.sent if m["type"] == "stream_done"][0]
        self.assertEqual(done["result"]["usage"]["completion_tokens"], 2)

    def test_stream_job_emits_reasoning_and_usage_frames(self):
        """GPT-OSS-style reasoning deltas and usage-only chunks must be carried
        on the worker wire frames end-to-end (not silently dropped)."""
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws
        usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

        def fake_stream(payload, job_id, on_chunk):
            on_chunk("", None, None, None, "think ")
            on_chunk("", None, None, None, "hard")
            on_chunk(None, None, None, usage, None)
            on_chunk("", "stop", None, usage, None)
            return {"text": "", "reasoning_content": "think hard",
                    "finish_reason": "stop", "usage": usage}

        with patch.object(w, "run_job_streaming", side_effect=fake_stream):
            _run(client.process_stream_job(ws, "job-reason",
                                           {"kind": "chat", "stream": True}))

        chunks = [m for m in ws.sent if m["type"] == "stream_chunk"]
        reasoning = "".join(c.get("reasoning_content", "") for c in chunks)
        self.assertEqual(reasoning, "think hard")
        usage_frames = [c for c in chunks if c.get("usage")]
        self.assertTrue(usage_frames, "usage-only chunk should be forwarded")
        done = [m for m in ws.sent if m["type"] == "stream_done"][0]
        self.assertEqual(done["result"]["reasoning_content"], "think hard")
        self.assertEqual(done["result"]["usage"], usage)

    def test_stream_job_tool_calls_in_done(self):
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws
        calls = [{"id": "c", "type": "function",
                  "function": {"name": "f", "arguments": "{}"}}]

        def fake_stream(payload, job_id, on_chunk):
            return {"text": "", "tool_calls": calls, "finish_reason": "tool_calls",
                    "usage": {}}

        with patch.object(w, "run_job_streaming", side_effect=fake_stream):
            _run(client.process_stream_job(ws, "job-3", {"kind": "chat", "stream": True}))
        done = [m for m in ws.sent if m["type"] == "stream_done"][0]
        self.assertEqual(done["result"]["tool_calls"], calls)

    def test_stream_job_forwards_client_ttft_in_done(self):
        """The worker-measured prefill latency must ride the stream_done frame
        so the proxy can log it next to its own proxy-observed TTFT."""
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws

        def fake_stream(payload, job_id, on_chunk):
            on_chunk("hi", None, None, None)
            on_chunk("", "stop", None, None)
            return {"text": "hi", "finish_reason": "stop",
                    "usage": {"completion_tokens": 1}, "ttft_ms": 61.5}

        with patch.object(w, "run_job_streaming", side_effect=fake_stream):
            _run(client.process_stream_job(ws, "job-ttft",
                                           {"kind": "chat", "stream": True}))
        done = [m for m in ws.sent if m["type"] == "stream_done"][0]
        self.assertEqual(done["result"]["ttft_ms"], 61.5)

    def test_stream_job_counts_tokens_when_backend_reports_no_usage(self):
        """Without a backend usage object the worker still reports the number of
        streamed deltas (one delta == one token), which the proxy logs instead of
        a misleading 0."""
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws

        def fake_stream(payload, job_id, on_chunk):
            on_chunk("a", None, None, None)
            on_chunk("b", None, None, None)
            on_chunk("", "stop", None, None)
            return {"text": "ab", "finish_reason": "stop"}

        with patch.object(w, "run_job_streaming", side_effect=fake_stream):
            _run(client.process_stream_job(ws, "job-usage",
                                           {"kind": "chat", "stream": True}))
        done = [m for m in ws.sent if m["type"] == "stream_done"][0]
        self.assertEqual(done["result"]["usage"]["completion_tokens"], 2)

    def test_stream_job_reports_cancellation_as_such(self):
        """A cancelled stream must reach the proxy as a 'cancelled:' error (so a
        still-waiting loop cannot hang) rather than a crash traceback."""
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws

        def fake_stream(payload, job_id, on_chunk):
            raise RuntimeError("cancelled: backend request cancelled")

        with patch.object(w, "run_job_streaming", side_effect=fake_stream):
            _run(client.process_stream_job(ws, "job-cancel",
                                           {"kind": "chat", "stream": True}))
        errors = [m for m in ws.sent if m["type"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0]["error"].startswith("cancelled:"))

    def test_is_cancellation_error_discrimination(self):
        from llama_server_client import BackendCancelled
        self.assertTrue(w._is_cancellation_error(BackendCancelled("x")))
        self.assertTrue(w._is_cancellation_error(
            RuntimeError("cancelled: backend request cancelled")))
        self.assertFalse(w._is_cancellation_error(RuntimeError("boom")))
        self.assertFalse(w._is_cancellation_error(
            RuntimeError("inference_error: nope")))

    def test_cancel_closes_active_backend_op(self):
        client = self._client()
        client._send_lock = asyncio.Lock()
        with patch.object(w.BACKEND, "cancel") as cancel:
            _run(client._cancel_active())
        cancel.assert_called_once()

    def test_duplicate_stream_job_short_circuits(self):
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.seen_job_ids["job-dup"] = True
        _run(client.process_stream_job(ws, "job-dup", {"kind": "chat", "stream": True}))
        self.assertEqual(ws.sent[0]["type"], "stream_done")
        self.assertTrue(ws.sent[0]["result"]["duplicate"])

    def test_stream_job_emits_tool_call_chunks(self):
        """Regression: streamed tool_call deltas must be forwarded on the wire
        as stream_chunk frames carrying the tool_calls payload."""
        client = self._client()
        ws = _FakeWS()
        client._send_lock = asyncio.Lock()
        client.current_ws = ws
        delta_calls = [{"index": 0, "id": "c1", "type": "function",
                        "function": {"name": "f", "arguments": "{}"}}]

        def fake_stream(payload, job_id, on_chunk):
            on_chunk("", None, delta_calls, None)
            on_chunk("", "tool_calls", None, None)
            return {"text": "", "tool_calls": delta_calls,
                    "finish_reason": "tool_calls", "usage": {}}

        with patch.object(w, "run_job_streaming", side_effect=fake_stream):
            _run(client.process_stream_job(ws, "job-tc", {"kind": "chat", "stream": True}))
        chunks = [m for m in ws.sent if m["type"] == "stream_chunk"]
        tool_frames = [c for c in chunks if "tool_calls" in c]
        self.assertEqual(len(tool_frames), 1)
        self.assertEqual(tool_frames[0]["tool_calls"], delta_calls)

    def test_send_lock_created_safely_when_unset(self):
        async def scenario():
            client = self._client()
            self.assertIsNone(client._send_lock)
            ws = _FakeWS()
            await client._ws_send(ws, {"type": "hello"})
            self.assertIsNotNone(client._send_lock)
            return ws.sent
        sent = _run(scenario())
        self.assertEqual(sent[0]["type"], "hello")


class TestJobForwarding(unittest.TestCase):
    def test_run_job_forwards_through_backend_client(self):
        fake_client = MagicMock()
        fake_client.run_job.return_value = {"text": "ok", "finish_reason": "stop",
                                            "usage": {"completion_tokens": 1}}
        with patch.object(w.BACKEND, "get_client", return_value=fake_client):
            outcome = w.run_job({"kind": "chat", "messages": []}, "j1")
        self.assertEqual(outcome["result"]["text"], "ok")
        fake_client.run_job.assert_called_once()

    def test_run_job_rejects_unknown_model(self):
        outcome = w.run_job({"kind": "chat", "model": "other/model"}, "j1")
        self.assertTrue(outcome["error"].startswith("model_not_available:"))

    def test_run_job_backend_error_classified(self):
        from llama_server_client import BackendError
        fake_client = MagicMock()
        fake_client.run_job.side_effect = BackendError(
            400, json.dumps({"error": {"message": "prompt too long"}}), "u")
        with patch.object(w.BACKEND, "get_client", return_value=fake_client):
            outcome = w.run_job({"kind": "chat", "messages": []}, "j1")
        self.assertTrue(outcome["error"].startswith("context_length_exceeded:"))

    def test_run_job_streaming_forwards_chunks(self):
        fake_client = MagicMock()

        def fake_stream(payload, on_chunk):
            on_chunk("a", None, None, None)
            return {"text": "a", "finish_reason": "stop", "usage": {}}

        fake_client.run_job_streaming.side_effect = fake_stream
        received = []
        with patch.object(w.BACKEND, "get_client", return_value=fake_client):
            result = w.run_job_streaming({"kind": "chat", "messages": []}, "j1",
                                         lambda *a: received.append(a))
        self.assertEqual(result["text"], "a")
        self.assertEqual(received[0][0], "a")


class TestShutdownHandling(unittest.TestCase):
    def test_signal_handlers_installed_and_set_event(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            event = asyncio.Event()
            installed = w._install_signal_handlers(loop, event)
            self.assertIn(w.signal.SIGTERM, installed)
            self.assertIn(w.signal.SIGINT, installed)
            # Simulate the handler firing.
            loop.call_soon(event.set)
            await asyncio.wait_for(event.wait(), timeout=1)
            for sig in installed:
                loop.remove_signal_handler(sig)

        _run(scenario())

    def test_main_stops_backend_on_shutdown(self):
        class FakeClient:
            def __init__(self, *a, **k):
                pass

            async def run_forever(self):
                await asyncio.sleep(30)

            async def deregister(self):
                pass

        async def scenario():
            calls = {"stop": 0, "start": 0}
            orig_stop = w.BACKEND.stop
            orig_start = w.BACKEND.start
            try:
                w.BACKEND.stop = lambda: calls.__setitem__("stop", calls["stop"] + 1)
                w.BACKEND.start = lambda: calls.__setitem__("start", calls["start"] + 1)
                with patch.object(w.MODELS, "download_model", lambda: None), \
                     patch.object(w, "ProxyClient", FakeClient), \
                     patch.object(w, "_install_signal_handlers",
                                  lambda loop, ev: ev.set()):
                    await asyncio.wait_for(w.main(), timeout=3)
            finally:
                w.BACKEND.stop = orig_stop
                w.BACKEND.start = orig_start
            return calls

        calls = _run(scenario())
        self.assertEqual(calls["start"], 1)
        self.assertEqual(calls["stop"], 1)

    def test_run_worker_until_shutdown_cancels_worker(self):
        cancelled = {"yes": False}

        class FakeClient:
            async def run_forever(self):
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    cancelled["yes"] = True
                    raise

            async def deregister(self):
                pass

        async def scenario():
            event = asyncio.Event()
            task = asyncio.ensure_future(
                w._run_worker_until_shutdown(FakeClient(), event))
            await asyncio.sleep(0.05)
            event.set()
            await asyncio.wait_for(task, timeout=2)

        _run(scenario())
        self.assertTrue(cancelled["yes"])


class TestReconnectBackoff(unittest.TestCase):
    def test_exponential_backoff_and_current_ws_cleared(self):
        client = w.ProxyClient(w.CONFIG, "test/model/model.gguf", "test/model", "model.gguf")
        sleeps = []
        connect_calls = {"n": 0}

        class _ConnectCtx:
            async def __aenter__(self):
                connect_calls["n"] += 1
                raise ConnectionError("refused")

            async def __aexit__(self, *exc):
                return False

        def fake_connect(*a, **k):
            return _ConnectCtx()

        async def fake_sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) >= 3:
                raise asyncio.CancelledError()

        async def scenario():
            with patch.object(w.websockets, "connect", side_effect=fake_connect), \
                 patch.object(w.asyncio, "sleep", side_effect=fake_sleep):
                try:
                    await client.run_websocket_forever()
                except asyncio.CancelledError:
                    pass

        _run(scenario())
        # initial 2s then doubling (config: initial 2, max 60)
        self.assertEqual(sleeps[:3], [2, 4, 8])
        self.assertIsNone(client.current_ws)


if __name__ == "__main__":
    unittest.main()