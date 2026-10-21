"""
test_disconnect_cancels_inference.py
================================================================================
When an OpenAI client disconnects from the proxy, the inference that request
started must stop -- promptly, and only for that request.

Covered here:

Proxy side
  * the return-path liveness watcher covers *streaming* jobs too (it used to
    skip them, which is why a mid-stream disconnect kept generating)
  * a disconnecting client sets a dedicated ClientDisconnected error (499, not
    a bogus 5xx) and asks the worker to abort that job
  * real_stream_generator treats a cancellation by Starlette (uvicorn's ASGI
    spec 2.3 path) exactly like GeneratorExit: schedule the worker cancel, write
    nothing more, never swallow the cancellation

Worker side
  * backend cancellation is job-scoped: a cancel can only abort the request it
    was meant for, and a cancel that arrives just before its request is issued
    still aborts it
  * the `cancel` WS frame carries the job id down to the backend client
  * against a real streaming HTTP "llama-server", cancelling closes the socket,
    which stops the server from producing further tokens
"""

import asyncio
import json
import os
import socket
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

import proxy_config  # noqa: E402
import proxy_jobs  # noqa: E402
from proxy_jobs import ClientDisconnected, Job, real_stream_generator  # noqa: E402
from proxy_workers import WorkerRegistry, WorkerState  # noqa: E402

os.environ.setdefault("TARGET_MODEL_REPO", "test/model")
os.environ.setdefault("FILE_NAME", "model.gguf")
os.environ["SKIP_BACKEND_INSTALL"] = "1"
os.environ.setdefault("WORKER_CONFIG_PATH", os.path.join(
    PROJECT_ROOT, "Proxy-Client", "inference_server_config.json"))


# --------------------------------------------------------------------------- #
# Proxy-side helpers
# --------------------------------------------------------------------------- #

class _FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, text):
        self.sent.append(json.loads(text))

    async def close(self, code=None, reason=None):
        pass


def _worker_with_ws(worker_id="w-live"):
    worker = WorkerState(worker_id)
    worker.ws = _FakeWS()
    worker.transport = "ws"
    worker.touch()
    worker.in_flight_jobs = 1
    return worker


class _DisconnectedRequest:
    """A request whose client has gone away (is_disconnected() -> True)."""

    def __init__(self):
        self.checks = 0

    async def is_disconnected(self):
        self.checks += 1
        return True


class _ConnectedRequest:
    async def is_disconnected(self):
        return False


class _CancelRecordingWorker:
    worker_id = "w-cancel"

    def __init__(self):
        self.cancel_calls = []
        self.in_flight_jobs = 1

    async def request_cancel(self, job_id, reason):
        self.cancel_calls.append((job_id, reason))

    async def dec_in_flight(self):
        self.in_flight_jobs = max(0, self.in_flight_jobs - 1)


class _DisconnectInterval:
    """Run the liveness watcher with a tiny poll interval."""

    def __enter__(self):
        self._orig = proxy_config.CONFIG.get("client_disconnect_check_interval_seconds")
        proxy_config.CONFIG["client_disconnect_check_interval_seconds"] = 0.01

    def __exit__(self, *exc):
        proxy_config.CONFIG["client_disconnect_check_interval_seconds"] = self._orig


class TestLivenessWatcherCancelsInference(unittest.TestCase):
    def _job(self, stream=False, job_id="job-live-1"):
        job = Job(id=job_id, kind="chat", payload={}, stream=stream,
                  stream_queue=asyncio.Queue() if stream else None)
        job.delivered = True
        job.delivered_at = time.time()
        job.last_activity_at = job.delivered_at
        return job

    def test_nonstreaming_disconnect_cancels_the_worker_job(self):
        reg = WorkerRegistry()
        worker = _worker_with_ws()
        job = self._job(stream=False)

        async def scenario():
            with _DisconnectInterval():
                await reg.watch_job_liveness(worker, job, _DisconnectedRequest())

        asyncio.run(scenario())

        self.assertTrue(job.abandoned)
        self.assertTrue(job.done_event.is_set())
        self.assertIsInstance(job.error, ClientDisconnected)
        self.assertEqual([m["type"] for m in worker.ws.sent], ["cancel"])
        self.assertEqual(worker.ws.sent[0]["job_id"], job.id)
        self.assertEqual(worker.in_flight_jobs, 0)

    def test_streaming_job_disconnect_is_left_to_its_generator(self):
        """The watcher must stand down once a streaming generator owns the
        request: Starlette already reads the same ASGI receive channel, and two
        concurrent readers would race. (Mid-stream detection is covered by
        TestStreamGeneratorClientGone.)"""
        reg = WorkerRegistry()
        worker = _worker_with_ws()
        job = self._job(stream=True)
        job.stream_response_active = True
        request = _DisconnectedRequest()

        async def scenario():
            with _DisconnectInterval():
                await reg.watch_job_liveness(worker, job, request)

        asyncio.run(scenario())
        self.assertEqual(worker.ws.sent, [])
        self.assertFalse(job.abandoned)
        self.assertEqual(request.checks, 0)

    def test_finished_job_is_never_cancelled_by_a_late_disconnect(self):
        """A disconnect seen after the response completed must not abort the
        worker's *next* generation."""
        reg = WorkerRegistry()
        worker = _worker_with_ws()
        job = self._job(stream=True)
        job.done_event.set()

        async def scenario():
            with _DisconnectInterval():
                await reg.watch_job_liveness(worker, job, _DisconnectedRequest())

        asyncio.run(scenario())
        self.assertEqual(worker.ws.sent, [])
        self.assertFalse(job.abandoned)

    def test_connected_client_is_never_cancelled(self):
        reg = WorkerRegistry()
        worker = _worker_with_ws()
        job = self._job(stream=True)

        async def scenario():
            with _DisconnectInterval():
                task = asyncio.create_task(
                    reg.watch_job_liveness(worker, job, _ConnectedRequest()))
                await asyncio.sleep(0.05)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        asyncio.run(scenario())
        self.assertEqual(worker.ws.sent, [])


class TestStreamGeneratorPollsClient(unittest.TestCase):
    """The detector that works on ASGI spec >= 2.4 servers (uvicorn >= 0.30),
    where Starlette never cancels the generator and send() silently drops
    writes once the client is gone."""

    def _run(self, mode="gone", job_id="job-poll-1"):
        job = Job(id=job_id, kind="chat", payload={}, stream=True,
                  stream_queue=asyncio.Queue())
        worker = _CancelRecordingWorker()
        events = []
        logged = []
        polls = {"n": 0}

        class Request:
            async def is_disconnected(self):
                polls["n"] += 1
                return mode == "gone" and polls["n"] > 1   # first poll: still there

        async def scenario():
            gen = real_stream_generator(job, "model-test", "chat", Request(),
                                        worker, None)
            await job.stream_queue.put({"delta": "hello", "finish_reason": None})
            if mode == "complete":
                await job.stream_queue.put(None)
            frames = 0
            while frames < 400:
                try:
                    events.append(await asyncio.wait_for(gen.__anext__(), timeout=2))
                except StopAsyncIteration:
                    break
                frames += 1
            await gen.aclose()

        with patch.dict(proxy_config.CONFIG,
                        {"client_disconnect_check_interval_seconds": 0.05,
                         "stream_ping_interval_seconds": 0.05}):
            with patch.object(proxy_jobs, "log_proxy_request",
                              side_effect=lambda *a, **k: logged.append(
                                  k.get("status_code", a[4] if len(a) > 4 else None))):
                asyncio.run(scenario())
        return events, job, worker, logged, polls

    def test_poll_detects_a_gone_client_and_stops_inference(self):
        events, job, worker, logged, polls = self._run(mode="gone")
        self.assertGreaterEqual(polls["n"], 2)
        self.assertIn("hello", "".join(events))
        self.assertEqual(worker.cancel_calls,
                         [(job.id, "no return path: client disconnected")])
        self.assertTrue(job.abandoned)
        self.assertEqual(job.client_disconnect_detected_by, "stream_poll")
        self.assertTrue(job.done_event.is_set())
        # No terminal frame is written to a client that is gone, and the
        # request is logged as 499 rather than a completed 200.
        self.assertNotIn("data: [DONE]\n\n", events)
        self.assertEqual(logged, [499])

    def test_client_that_stays_connected_is_never_cancelled(self):
        events, job, worker, logged, polls = self._run(mode="complete")
        self.assertEqual(worker.cancel_calls, [])
        self.assertFalse(job.abandoned)
        self.assertIsNone(job.client_disconnect_detected_by)
        self.assertIn("data: [DONE]\n\n", events)
        self.assertEqual(logged, [200])


class TestStreamGeneratorClientGone(unittest.TestCase):
    def _consume_with_cancel(self, mode, job_id="job-gen-1"):
        """Run the real generator, feed a token, then tear it down the way the
        ASGI layer does and return (events, job, worker, logged_statuses)."""
        job = Job(id=job_id, kind="chat", payload={}, stream=True,
                  stream_queue=asyncio.Queue())
        worker = _CancelRecordingWorker()
        events = []
        logged = []

        def fake_log(*args, **kwargs):
            logged.append(kwargs.get("status_code", args[4] if len(args) > 4 else None))

        async def scenario():
            if mode == "genexit":
                # Simulate Starlette/GC closing the body iterator: iterate one
                # frame, then aclose() -> GeneratorExit inside the generator.
                gen = real_stream_generator(job, "model-test", "chat", None,
                                            worker, None)
                await job.stream_queue.put({"delta": "hello", "finish_reason": None})
                async for raw in gen:
                    events.append(raw)
                    break
                await gen.aclose()
            else:
                async def consume():
                    async for raw in real_stream_generator(
                            job, "model-test", "chat", None, worker, None):
                        events.append(raw)

                task = asyncio.create_task(consume())
                await job.stream_queue.put({"delta": "hello", "finish_reason": None})
                await asyncio.sleep(0.05)      # let the token reach the "client"
                self.assertTrue(any("hello" in e for e in events), events)
                task.cancel()                  # Starlette cancel scope (spec 2.3)
                with self.assertRaises(asyncio.CancelledError):
                    await task
            await asyncio.sleep(0.05)          # let the scheduled abandon task run

        with patch.object(proxy_jobs, "log_proxy_request", side_effect=fake_log):
            asyncio.run(scenario())
        return events, job, worker, logged

    def test_cancelled_generator_stops_the_worker_inference(self):
        events, job, worker, logged = self._consume_with_cancel("cancel")

        self.assertEqual(worker.cancel_calls,
                         [(job.id, "no return path: client disconnected")])
        self.assertTrue(job.done_event.is_set())
        self.assertTrue(job.abandoned)
        # Nothing more is written to a client that is gone: no terminal chunk,
        # no [DONE] sentinel.
        self.assertNotIn("data: [DONE]\n\n", events)
        self.assertEqual(logged, [499])

    def test_generator_exit_stops_the_worker_inference(self):
        events, job, worker, logged = self._consume_with_cancel("genexit")
        self.assertEqual(worker.cancel_calls,
                         [(job.id, "no return path: generator closed")])
        self.assertNotIn("data: [DONE]\n\n", events)

    def test_normal_completion_still_flushes_and_logs_200(self):
        """The disconnect handling must not break the happy path."""
        job = Job(id="job-ok", kind="chat", payload={}, stream=True,
                  stream_queue=asyncio.Queue())
        worker = _CancelRecordingWorker()
        events = []
        logged = []

        async def scenario():
            await job.stream_queue.put({"delta": "hi", "finish_reason": "stop"})
            await job.stream_queue.put(None)
            async for raw in real_stream_generator(
                    job, "model-test", "chat", None, worker, None):
                events.append(raw)

        with patch.object(proxy_jobs, "log_proxy_request",
                          side_effect=lambda *a, **k: logged.append(
                              k.get("status_code", a[4] if len(a) > 4 else None))):
            asyncio.run(scenario())

        self.assertEqual(worker.cancel_calls, [])
        self.assertTrue(any("hi" in e for e in events))
        self.assertIn("data: [DONE]\n\n", events)
        self.assertEqual(logged, [200])


class TestNonStreamingHandlerReturns499(unittest.TestCase):
    def test_client_disconnect_maps_to_499_not_500(self):
        import proxy_workers
        reg = WorkerRegistry()
        worker = _worker_with_ws()
        job = Job(id="job-wait", kind="chat", payload={}, stream=False)
        worker.jobs[job.id] = job
        # The liveness watcher decided the caller is gone before the worker
        # answered (this is what it stores on the job).
        job.error = ClientDisconnected("client disconnected")
        job.done_event.set()

        async def submit(*args, **kwargs):
            return job

        async def scenario():
            with patch.object(reg, "submit_job", side_effect=submit):
                try:
                    await proxy_workers.run_job_and_wait(
                        worker, "chat", {}, request=None, registry=reg)
                except BaseException as e:      # noqa: BLE001 - asserted below
                    return e
            return None

        exc = asyncio.run(scenario())
        self.assertIsNotNone(exc)
        self.assertEqual(getattr(exc, "status_code", None), 499)
        self.assertNotEqual(getattr(exc, "status_code", None), 500)


# --------------------------------------------------------------------------- #
# Worker-side: job-scoped backend cancellation
# --------------------------------------------------------------------------- #

import llama_server_client  # noqa: E402
import inferece_client as w  # noqa: E402
from llama_server_client import BackendCancelled, LlamaServerClient  # noqa: E402


class _ScriptedStreamResponse:
    """Streaming response whose body emits lines and raises on the read that
    follows a close (the way urllib3 does when the socket is closed under it)."""

    def __init__(self, lines):
        self._lines = list(lines)
        self.status_code = 200
        self.closed = False
        self._yielded = 0

    def _next(self):
        if self._yielded and self.closed:
            raise AttributeError("'NoneType' object has no attribute 'read'")
        self._yielded += 1

    def iter_lines(self, decode_unicode=False):
        for line in self._lines:
            self._next()
            yield line

    def iter_content(self, chunk_size=1024, decode_unicode=False):
        for line in self._lines:
            self._next()
            yield line

    def json(self):
        return {}

    @property
    def text(self):
        return ""

    def close(self):
        self.closed = True


def _client_with_scripted_stream(lines, job_id_holder=None):
    client = LlamaServerClient("http://127.0.0.1:9")
    resp = _ScriptedStreamResponse(lines)
    client._session = MagicMock()

    def fake_post(path, body, stream):
        if job_id_holder is not None:
            job_id_holder["active_at_post"] = client._active_job_id
        return resp

    client._post = MagicMock(side_effect=fake_post)
    return client, resp


_SSE_TOKEN = b'data: {"choices": [{"delta": {"content": "tok"}}]}\n\n'
_SSE_TOKENS = [_SSE_TOKEN] * 5


class TestJobScopedBackendCancel(unittest.TestCase):
    def test_cancel_only_aborts_the_job_that_owns_the_request(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock()
        state = llama_server_client._ActiveRequest()
        client._active_response = resp
        client._active_cancel_state = state
        client._active_job_id = "job-B"

        # A late cancel for a finished job A must not touch job B's request.
        self.assertFalse(client.cancel("job-A"))
        self.assertFalse(state.cancelled)
        resp.close.assert_not_called()

        # The matching cancel aborts it.
        self.assertTrue(client.cancel("job-B"))
        self.assertTrue(state.cancelled)
        resp.close.assert_called_once()

    def test_cancel_before_issue_aborts_that_job_without_calling_the_backend(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        client._session = MagicMock()
        client._post = MagicMock()
        # Nothing on the wire yet: the cancel is remembered for job A only.
        self.assertFalse(client.cancel("job-A"))

        with self.assertRaises(BackendCancelled):
            client.run_job({"kind": "chat", "messages": []}, "job-A")
        client._post.assert_not_called()

        # A different job must not inherit the stale intent.
        client._post = MagicMock(return_value=_ScriptedStreamResponse([]))
        client.run_job({"kind": "chat", "messages": []}, "job-B")
        client._post.assert_called_once()

    def test_cancel_during_stream_aborts_the_read(self):
        holder = {}
        client, resp = _client_with_scripted_stream(_SSE_TOKENS, holder)

        def on_chunk(*args):
            client.cancel("job-live")       # the proxy's cancel lands mid-read

        with self.assertRaises(BackendCancelled):
            client.run_job_streaming({"kind": "chat", "messages": []},
                                     on_chunk, "job-live")
        self.assertEqual(holder["active_at_post"], "job-live")
        self.assertTrue(resp.closed)

    def test_cancel_for_another_job_does_not_abort_the_stream(self):
        holder = {}
        client, resp = _client_with_scripted_stream(_SSE_TOKENS, holder)

        def on_chunk(*args):
            if client._active_job_id == "job-other":
                client.cancel("job-somewhere-else")

        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          on_chunk, "job-other")
        self.assertEqual(holder["active_at_post"], "job-other")
        self.assertIsInstance(result, dict)
        self.assertIn("tok", result["text"])

    def test_stream_surfaces_an_abort_as_a_cancellation(self):
        client, resp = _client_with_scripted_stream(_SSE_TOKENS)

        def on_chunk(*args):
            # The proxy's cancel lands while this job is streaming.
            client.cancel("job-stream")

        with self.assertRaises(BackendCancelled):
            client.run_job_streaming({"kind": "chat", "messages": []},
                                     on_chunk, "job-stream")

    def test_overlapping_teardown_cannot_hand_over_the_active_job(self):
        """Two jobs can overlap on different executor threads. A finished job's
        teardown must not clear the newer job's id (that would let a late cancel
        for the old job abort the new generation)."""
        client = LlamaServerClient("http://127.0.0.1:9")
        # Job 1 claimed the backend, then Job 2 took over before Job 1 unwound.
        client._begin_request("job-1")
        resp1, state1 = MagicMock(), llama_server_client._ActiveRequest()
        client._begin_request("job-2")
        resp2, state2 = MagicMock(), llama_server_client._ActiveRequest()
        client._active_response = resp2
        client._active_cancel_state = state2

        client._finish_request(resp1, state1, "job-1")     # job 1 unwinds late

        self.assertEqual(client._active_job_id, "job-2")
        self.assertIs(client._active_response, resp2)

        self.assertFalse(client.cancel("job-1"))           # late cancel, wrong job
        resp2.close.assert_not_called()
        self.assertFalse(state2.cancelled)

    def test_pending_cancels_are_remembered_per_job(self):
        """Several jobs can be cancelled before either request is issued; none of
        the intents may be dropped or mis-applied."""
        client = LlamaServerClient("http://127.0.0.1:9")
        client._session = MagicMock()
        self.assertFalse(client.cancel("job-X"))
        self.assertFalse(client.cancel("job-Y"))
        self.assertEqual(set(client._pending_cancel_job_ids), {"job-X", "job-Y"})

        with self.assertRaises(BackendCancelled):
            client.run_job({"kind": "chat", "messages": []}, "job-X")
        # ...and the other one is still remembered for its own request.
        with self.assertRaises(BackendCancelled):
            client.run_job({"kind": "chat", "messages": []}, "job-Y")

        # A job that was never cancelled still runs.
        client._session = MagicMock()
        client._post = MagicMock(return_value=_ScriptedStreamResponse([]))
        client.run_job({"kind": "chat", "messages": []}, "job-Z")
        client._post.assert_called_once()

    def test_pending_cancel_memory_is_bounded(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        for i in range(LlamaServerClient._PENDING_CANCEL_MAX + 25):
            client.cancel(f"job-{i}")
        self.assertEqual(len(client._pending_cancel_job_ids),
                         LlamaServerClient._PENDING_CANCEL_MAX)

    def test_backend_manager_forwards_the_job_id(self):
        with patch.object(w.BACKEND, "cancel", return_value=True) as cancel:
            self.assertTrue(w.BACKEND.cancel("job-xyz"))
            client = w.ProxyClient(w.CONFIG, "test/model/model.gguf", "test/model",
                                   "model.gguf")
            self.assertTrue(asyncio.run(client._cancel_active("job-abc")))
        self.assertEqual(cancel.call_args_list[0].args, ("job-xyz",))
        self.assertEqual(cancel.call_args_list[1].args, ("job-abc",))


class TestWorkerCancelFrameIsJobScoped(unittest.TestCase):
    """A `cancel` frame from the proxy must abort exactly that job's backend
    request -- end to end through the worker's real WebSocket loop."""

    def test_cancel_frame_aborts_the_matching_backend_request(self):
        import websockets

        async def scenario():
            seen = {}

            async def handler(ws):
                await ws.recv()                      # hello
                await ws.send(json.dumps({"type": "hello_ack"}))
                seen["ws"] = ws
                async for _ in ws:                   # keep the loop alive
                    pass

            server = await websockets.serve(handler, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            cfg = dict(w.CONFIG)
            cfg["proxy_url"] = f"http://127.0.0.1:{port}"
            client = w.ProxyClient(cfg, "test/model/model.gguf", "test/model",
                                   "model.gguf")
            task = asyncio.create_task(client.run_websocket_forever())
            try:
                for _ in range(200):
                    if "ws" in seen:
                        break
                    await asyncio.sleep(0.01)
                self.assertIn("ws", seen)

                with patch.object(w.BACKEND, "cancel", return_value=True) as cancel:
                    await seen["ws"].send(json.dumps(
                        {"type": "cancel", "job_id": "job-target"}))
                    for _ in range(200):
                        if cancel.called:
                            break
                        await asyncio.sleep(0.01)
                    self.assertTrue(cancel.called, "worker never cancelled the job")
                    self.assertEqual(cancel.call_args.args, ("job-target",))
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                server.close()
                await server.wait_closed()

        asyncio.run(scenario())


class _SlowSSEHandler(BaseHTTPRequestHandler):
    """Mimics llama-server: streams tokens until its client goes away."""

    protocol_version = "HTTP/1.1"
    state = None

    def log_message(self, *args):        # keep the test output clean
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        state = type(self).state
        i = 0
        while i < 20000:
            i += 1
            payload = (f'data: {json.dumps({"choices": [{"delta": {"content": "tok%d " % i}}]})}'
                       "\n\n").encode()
            try:
                self.wfile.write(b"%x\r\n" % len(payload) + payload + b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                state["stopped_after"] = i
                state["stopped_at"] = time.time()
                return
            state["tokens"] = i
            time.sleep(0.005)


class TestRealBackendStopsGeneratingOnCancel(unittest.TestCase):
    """Proves the llama-server request itself stops (socket closed), rather than
    the worker merely ignoring the result."""

    def _serve(self):
        state = {"tokens": 0, "stopped_after": None, "stopped_at": None}
        handler = type("_Handler", (_SlowSSEHandler,), {"state": state})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd, state

    def _wait_for(self, predicate, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return False

    def test_cancel_stops_the_backend_stream(self):
        httpd, state = self._serve()
        try:
            client = LlamaServerClient(f"http://127.0.0.1:{httpd.server_address[1]}")
            outcome = {}

            def run():
                try:
                    client.run_job_streaming({"kind": "chat", "messages": []},
                                             lambda *a: None, "job-live")
                    outcome["result"] = "completed"
                except BackendCancelled:
                    outcome["result"] = "cancelled"
                except Exception as e:                      # pragma: no cover
                    outcome["result"] = f"error: {type(e).__name__}: {e}"

            thread = threading.Thread(target=run, daemon=True)
            thread.start()

            self.assertTrue(self._wait_for(lambda: state["tokens"] >= 5),
                            "backend never started streaming")
            self.assertTrue(client.cancel("job-live"))
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive(), "reader did not stop after cancel")

            self.assertEqual(outcome.get("result"), "cancelled")
            self.assertTrue(self._wait_for(lambda: state["stopped_after"] is not None),
                            "backend kept generating after the cancel")
            tokens_at_cancel = state["tokens"]
            time.sleep(0.3)
            # The fake llama-server must have produced no further tokens: the
            # generation was aborted, not merely detached from.
            self.assertLessEqual(state["tokens"] - tokens_at_cancel, 1)
        finally:
            httpd.shutdown()

    def test_cancel_for_another_job_does_not_stop_the_stream(self):
        httpd, state = self._serve()
        try:
            client = LlamaServerClient(f"http://127.0.0.1:{httpd.server_address[1]}")
            outcome = {}

            def run():
                try:
                    client.run_job_streaming({"kind": "chat", "messages": []},
                                             lambda *a: None, "job-live")
                    outcome["result"] = "completed"
                except BackendCancelled:
                    outcome["result"] = "cancelled"

            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            self.assertTrue(self._wait_for(lambda: state["tokens"] >= 3))

            # A stale cancel for some other job must not touch this request.
            self.assertFalse(client.cancel("job-somewhere-else"))
            tokens = state["tokens"]
            self.assertTrue(self._wait_for(lambda: state["tokens"] > tokens + 3),
                            "stream stopped although the cancel was for another job")

            self.assertTrue(client.cancel("job-live"))     # clean up
            thread.join(timeout=5)
            self.assertEqual(outcome.get("result"), "cancelled")
        finally:
            httpd.shutdown()


if __name__ == "__main__":
    unittest.main()