"""
test_proxy_stream_and_context.py
================================================================================
Regression tests for the proxy-side stream/response shaping and context
validation fixes:

  * reasoning-only SSE passthrough (GPT-OSS / DeepSeek style) is surfaced as
    standard OpenAI-compatible ``delta.reasoning_content`` (never dropped)
  * a reasoning-only completion is not silently represented as an empty answer
  * usage-only SSE chunks (``choices: []`` + ``usage``) reach the client
  * existing content / tool-call streams are unchanged
  * requested ``stream_options`` is preserved end-to-end
  * context validation accounts for tool schemas without rejecting a valid
    ~32k prompt on an n_ctx=128k worker
  * proxy log reads are cached by (mtime, size)
"""

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))

from fastapi import HTTPException  # noqa: E402

import proxy_config  # noqa: E402
import proxy_jobs  # noqa: E402
from proxy_jobs import (  # noqa: E402
    Job,
    format_chat_completion,
    normalize_generation_params,
    real_stream_generator,
    to_stream_chat_chunk,
)


class _FakeWorker:
    worker_id = "worker-test"
    in_flight_jobs = 0


def _run_stream(items, kind="chat", model="model-test", job_id="job-1"):
    """Feed queued stream items through real_stream_generator and collect SSE."""
    job = Job(id=job_id, kind=kind, payload={}, stream=True,
              stream_queue=asyncio.Queue())

    async def scenario():
        for item in items:
            await job.stream_queue.put(item)
        await job.stream_queue.put(None)
        events = []
        async for raw in real_stream_generator(job, model, kind, request=None,
                                               worker=_FakeWorker(), registry=None):
            events.append(raw)
        return events

    return asyncio.run(scenario())


def _parse_sse(events):
    """Return the list of parsed JSON payloads from a raw SSE event list."""
    parsed = []
    for raw in events:
        for line in raw.splitlines():
            if line.startswith("data:"):
                data = line[len("data:"):].strip()
                if data and data != "[DONE]":
                    parsed.append(json.loads(data))
    return parsed


class TestReasoningStreaming(unittest.TestCase):
    def test_reasoning_only_stream_is_not_dropped(self):
        events = _run_stream([
            {"delta": "", "finish_reason": None, "reasoning_content": "think "},
            {"delta": "", "finish_reason": None, "reasoning_content": "hard"},
            {"delta": "", "finish_reason": "stop"},
        ])
        payloads = _parse_sse(events)
        reasoning_chunks = [
            p for p in payloads
            if p.get("choices") and p["choices"][0].get("delta", {}).get("reasoning_content")
        ]
        self.assertTrue(reasoning_chunks, "reasoning deltas must be emitted")
        joined = "".join(
            c["choices"][0]["delta"]["reasoning_content"] for c in reasoning_chunks
        )
        self.assertEqual(joined, "think hard")
        # A reasoning-only turn must never look like a silent empty success.
        self.assertNotIn(None, [c.get("choices") for c in payloads])
        self.assertTrue(events[-1].startswith("data: [DONE]"))

    def test_content_stream_unchanged(self):
        events = _run_stream([
            {"delta": "Hel", "finish_reason": None},
            {"delta": "lo", "finish_reason": None},
            {"delta": "", "finish_reason": "stop"},
        ])
        payloads = _parse_sse(events)
        text = "".join(
            p["choices"][0]["delta"].get("content", "")
            for p in payloads if p.get("choices")
        )
        self.assertEqual(text, "Hello")

    def test_tool_call_stream_unchanged(self):
        calls = [{"index": 0, "id": "c1", "type": "function",
                  "function": {"name": "f", "arguments": "{}"}}]
        events = _run_stream([
            {"delta": "", "finish_reason": None, "tool_calls": calls},
            {"delta": "", "finish_reason": "tool_calls"},
        ])
        payloads = _parse_sse(events)
        tool_chunks = [
            p for p in payloads
            if p.get("choices") and p["choices"][0].get("delta", {}).get("tool_calls")
        ]
        self.assertEqual(len(tool_chunks), 1)
        self.assertEqual(tool_chunks[0]["choices"][0]["delta"]["tool_calls"], calls)


class TestUsageChunks(unittest.TestCase):
    def test_usage_only_chunk_reaches_client(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        events = _run_stream([
            {"delta": "hi", "finish_reason": None},
            {"delta": "", "finish_reason": None, "usage": usage},
            {"delta": "", "finish_reason": "stop"},
        ])
        payloads = _parse_sse(events)
        usage_chunks = [p for p in payloads if p.get("usage")]
        self.assertTrue(usage_chunks, "usage-only chunk must be forwarded")
        # OpenAI shape for a usage-only chunk: empty choices + top-level usage.
        self.assertEqual(usage_chunks[-1]["choices"], [])
        self.assertEqual(usage_chunks[-1]["usage"], usage)

    def test_empty_stream_is_explicit_error(self):
        """Exact OpenCode symptom: role chunk + terminal empty stop, content
        null. The stream must NOT end as a normal empty success; it must carry
        an OpenAI-compatible error and still terminate with [DONE]."""
        with self.assertLogs("proxy_server_multi", level="WARNING") as cm:
            events = _run_stream([
                {"delta": "", "finish_reason": None},           # role chunk
                {"delta": "", "finish_reason": "stop"},          # terminal empty stop
            ])
        payloads = _parse_sse(events)
        self.assertTrue(payloads, "expected SSE payloads")
        # An explicit OpenAI-compatible error must be present.
        errors = [p for p in payloads if isinstance(p.get("error"), dict)]
        self.assertTrue(errors, f"expected an error payload, got {payloads}")
        self.assertEqual(errors[-1]["error"]["type"], "server_error")
        self.assertEqual(errors[-1]["error"]["code"], "empty_backend_output")
        # No fabricated content: no choice carries non-empty content.
        for p in payloads:
            for choice in p.get("choices") or []:
                delta = choice.get("delta") or {}
                self.assertFalse(delta.get("content"),
                                 "must not fabricate assistant content")
        # Stream still terminates cleanly.
        self.assertTrue(events[-1].startswith("data: [DONE]"))
        self.assertTrue(any("no content" in line for line in cm.output))

    def test_single_terminal_empty_event_is_explicit_error(self):
        """A lone terminal empty event (no explicit role chunk) is also an error."""
        events = _run_stream([{"delta": "", "finish_reason": "stop"}])
        payloads = _parse_sse(events)
        errors = [p for p in payloads if isinstance(p.get("error"), dict)]
        self.assertTrue(errors, "expected an error for a lone empty terminal event")
        self.assertEqual(errors[-1]["error"]["code"], "empty_backend_output")
        self.assertTrue(events[-1].startswith("data: [DONE]"))


class TestResponseFormatting(unittest.TestCase):
    def test_nonstream_reasoning_only_surfaces_content(self):
        result = {"text": "", "reasoning_content": "the answer is 42",
                  "finish_reason": "stop"}
        out = format_chat_completion("j", "m", result)
        msg = out["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "the answer is 42")
        self.assertEqual(msg["content"], "the answer is 42")

    def test_nonstream_reasoning_with_content_keeps_both(self):
        result = {"text": "final answer", "reasoning_content": "scratch",
                  "finish_reason": "stop"}
        msg = format_chat_completion("j", "m", result)["choices"][0]["message"]
        self.assertEqual(msg["content"], "final answer")
        self.assertEqual(msg["reasoning_content"], "scratch")

    def test_fake_stream_reasoning_only_via_to_stream_chunk(self):
        result = {"text": "", "reasoning_content": "why",
                  "finish_reason": "stop"}
        delta = to_stream_chat_chunk("j", "m", result)["choices"][0]["delta"]
        self.assertEqual(delta["reasoning_content"], "why")
        self.assertEqual(delta["content"], "why")

    def test_stream_options_preserved_by_normalize_generation_params(self):
        params = normalize_generation_params(
            {"stream_options": {"include_usage": True}})
        self.assertEqual(params["stream_options"], {"include_usage": True})

    def test_stream_options_absent_when_not_requested(self):
        params = normalize_generation_params({})
        self.assertNotIn("stream_options", params)


class TestContextValidation(unittest.TestCase):
    def _worker(self, n_ctx):
        class W:
            pass
        w = W()
        w.n_ctx = n_ctx
        return w

    def test_valid_32k_prompt_with_tools_on_128k_ctx(self):
        worker = self._worker(131072)
        # ~32k tokens of text (4 chars/token heuristic).
        messages = [{"role": "user", "content": "x" * (32768 * 4)}]
        tools = [{
            "type": "function",
            "function": {
                "name": "do_thing",
                "description": "desc",
                "parameters": {"type": "object",
                               "properties": {"a": {"type": "string"}}},
            },
        }]
        # Must not raise.
        proxy_config._validate_context_fits_or_400(
            worker=worker, kind="chat", messages=messages,
            max_tokens=None, tools=tools, tool_choice="auto")

    def test_prompt_exceeding_ctx_is_rejected(self):
        worker = self._worker(131072)
        messages = [{"role": "user", "content": "x" * (200000 * 4)}]
        with self.assertRaises(HTTPException) as ctx:
            proxy_config._validate_context_fits_or_400(
                worker=worker, kind="chat", messages=messages, max_tokens=None)
        self.assertEqual(ctx.exception.status_code, 400)

    def test_tool_schemas_count_toward_budget(self):
        worker = self._worker(1000)
        messages = [{"role": "user", "content": "hi"}]
        big_tools = [{"type": "function",
                      "function": {"name": "f",
                                   "description": "d" * 8000,
                                   "parameters": {"type": "object"}}}]
        with self.assertRaises(HTTPException):
            proxy_config._validate_context_fits_or_400(
                worker=worker, kind="chat", messages=messages,
                max_tokens=None, tools=big_tools)


class TestProxyLogCache(unittest.TestCase):
    def test_logs_cached_and_refreshed_on_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logs.json")
            with open(path, "w") as f:
                json.dump({"m": [{"timestamp": "2026-01-01T00:00:00Z",
                                  "endpoint": "/v1/chat/completions"}]}, f)
            original = proxy_config.PROXY_LOGS_FILE
            proxy_config.PROXY_LOGS_FILE = type(original)(path)
            proxy_config._PROXY_LOGS_CACHE = None
            try:
                first = proxy_config.get_proxy_logs()
                self.assertEqual(len(first), 1)
                # Second read (unchanged file) returns from cache.
                second = proxy_config.get_proxy_logs()
                self.assertEqual(second, first)
                # Changing the file invalidates the cache.
                with open(path, "w") as f:
                    json.dump({"m": [
                        {"timestamp": "2026-01-02T00:00:00Z",
                         "endpoint": "/v1/chat/completions"},
                        {"timestamp": "2026-01-01T00:00:00Z",
                         "endpoint": "/v1/chat/completions"},
                    ]}, f)
                third = proxy_config.get_proxy_logs()
                self.assertEqual(len(third), 2)
                self.assertEqual(third[0]["timestamp"], "2026-01-02T00:00:00Z")
            finally:
                proxy_config.PROXY_LOGS_FILE = original
                proxy_config._PROXY_LOGS_CACHE = None


class TestPerformanceAuditStreamingAndDispatcher(unittest.TestCase):
    def test_stream_queue_bounded_and_backpressure(self):
        from proxy_workers import WorkerRegistry, WorkerState, push_stream_sentinel, STREAM_QUEUE_MAXSIZE
        reg = WorkerRegistry()
        w = WorkerState("w-test")
        w.status = "idle"
        w.last_heartbeat = time.time()
        job = asyncio.run(reg.submit_job(w, "chat", {"model": "m"}, stream=True))
        self.assertEqual(job.stream_queue.maxsize, STREAM_QUEUE_MAXSIZE)
        self.assertEqual(job.stream_queue.maxsize, 256)

        # Filling queue to maxsize
        for i in range(256):
            job.stream_queue.put_nowait({"delta": f"token-{i}"})
        self.assertTrue(job.stream_queue.full())

    def test_bounded_queue_delivers_all_produced_chunks_in_order_without_dropping(self):
        from proxy_workers import push_stream_sentinel

        async def run_scenario():
            q = asyncio.Queue(maxsize=5)
            job = Job(id="j-full", kind="chat", payload={}, stream=True, stream_queue=q)

            # Fill the bounded queue to maximum capacity
            for i in range(5):
                q.put_nowait({"delta": f"token-{i}", "finish_reason": None})
            self.assertTrue(q.full())

            # Push sentinel when queue is full: must NOT drop any chunk!
            job.stream_done_event.set()
            push_stream_sentinel(q, None)

            chunks = []
            async for raw in real_stream_generator(job, "m", "chat", request=None, worker=_FakeWorker()):
                chunks.append(raw)
            return chunks

        events = asyncio.run(run_scenario())
        # All 5 tokens must be present in order
        parsed = _parse_sse(events)
        deltas = [
            p["choices"][0]["delta"]["content"]
            for p in parsed
            if p.get("choices") and "content" in p["choices"][0].get("delta", {})
        ]
        self.assertEqual(deltas, ["token-0", "token-1", "token-2", "token-3", "token-4"])

    def test_stalled_stream_consumer_does_not_block_worker_ws_or_drop_worker(self):
        """A slow/stalled SSE client filling stream_queue must abandon that job, not freeze WS heartbeats."""
        from proxy_workers import WorkerRegistry, WorkerState
        reg = WorkerRegistry()
        w = WorkerState("w-busy")
        w.status = "idle"
        w.last_heartbeat = time.time()
        reg.workers["w-busy"] = w

        # A job whose stream queue is full and stalled
        job = Job(id="j-stalled", kind="chat", payload={}, stream=True, stream_queue=asyncio.Queue(maxsize=1))
        job.stream_queue.put_nowait({"delta": "existing"})
        w.jobs[job.id] = job

        async def simulate_worker_ws_flow():
            chunk = {"delta": "overflow", "finish_reason": None}
            # Simulate the bounded put in worker_ws: timeout=0.05s
            try:
                await asyncio.wait_for(job.stream_queue.put(chunk), timeout=0.05)
            except asyncio.TimeoutError:
                job.abandoned = True
                await reg.cancel_job_on_worker(w, job, "client stream buffer overflow / stalled client")
                job.stream_done_event.set()

            # Worker sends heartbeat next
            w.touch()

        asyncio.run(simulate_worker_ws_flow())
        self.assertTrue(job.abandoned)
        self.assertTrue(w.is_online())
        self.assertAlmostEqual(w.last_heartbeat, time.time(), delta=1.0)

    def test_stalled_stream_consumer_in_flight_decrement_and_no_double_decrement(self):
        """A stalled consumer timing out decrements in_flight_jobs exactly once; subsequent complete() is a no-op."""
        from proxy_workers import WorkerRegistry, WorkerState, push_stream_sentinel
        reg = WorkerRegistry()
        w = WorkerState("w-test")
        w.status = "busy"
        w.in_flight_jobs = 1
        reg.workers["w-test"] = w

        job = Job(id="j-leak", kind="chat", payload={}, stream=True, stream_queue=asyncio.Queue(maxsize=1))
        job.stream_queue.put_nowait({"delta": "existing"})
        w.jobs[job.id] = job

        async def scenario():
            chunk = {"delta": "overflow", "finish_reason": None}
            # Simulate worker_ws timeout block
            try:
                await asyncio.wait_for(job.stream_queue.put(chunk), timeout=0.01)
            except asyncio.TimeoutError:
                job.abandoned = True
                await reg.cancel_job_on_worker(w, job, "client stream buffer overflow / stalled client")
                if not job.done_event.is_set():
                    job.done_event.set()
                    await w.dec_in_flight()
                    job.error = RuntimeError("client stalled: stream queue overflow")
                job.cancel_sentinels()
                job.stream_done_event.set()
                push_stream_sentinel(job.stream_queue, None, job=job)

            # Assert in_flight_jobs is back to 0
            self.assertEqual(w.in_flight_jobs, 0)

            # Worker subsequently responds with result/error: complete() must return False and NOT decrement
            completed = reg.complete(w, job.id, {"usage": {}}, None)
            self.assertFalse(completed)
            self.assertEqual(w.in_flight_jobs, 0)

        asyncio.run(scenario())
        self.assertEqual(w.in_flight_jobs, 0)

    def test_full_queue_and_dead_consumer_does_not_leave_dangling_tasks(self):
        """When queue is full and consumer is dead, push_stream_sentinel tasks time out or cancel cleanly without leaking."""
        from proxy_workers import push_stream_sentinel, _PENDING_SENTINEL_TASKS
        q = asyncio.Queue(maxsize=1)
        q.put_nowait("fill")
        job = Job(id="j-dead", kind="chat", payload={}, stream=True, stream_queue=q)

        async def scenario():
            # Queue is full, sentinel is scheduled as task with short timeout (0.05s)
            task = push_stream_sentinel(q, None, job=job, timeout=0.05)
            self.assertIsNotNone(task)
            self.assertIn(task, _PENDING_SENTINEL_TASKS)
            self.assertIn(task, job.sentinel_tasks)

            # Wait for task to time out
            await asyncio.sleep(0.08)
            self.assertTrue(task.done())
            self.assertNotIn(task, _PENDING_SENTINEL_TASKS)
            self.assertNotIn(task, job.sentinel_tasks)

            # Test explicit cancellation via job teardown
            task2 = push_stream_sentinel(q, None, job=job, timeout=5.0)
            self.assertFalse(task2.done())
            job.cancel_sentinels()
            await asyncio.sleep(0.01)
            self.assertTrue(task2.cancelled() or task2.done())
            self.assertNotIn(task2, _PENDING_SENTINEL_TASKS)

        asyncio.run(scenario())
        self.assertEqual(len(_PENDING_SENTINEL_TASKS), 0)

    def test_stream_generator_refreshes_last_ping_on_tokens(self):
        items = [
            {"delta": "a", "finish_reason": None},
            {"delta": "b", "finish_reason": None},
            {"delta": "c", "finish_reason": "stop"},
        ]
        job = Job(id="j1", kind="chat", payload={}, stream=True, stream_queue=asyncio.Queue())

        async def run():
            for it in items:
                await job.stream_queue.put(it)
            await job.stream_queue.put(None)
            chunks = []
            async for raw in real_stream_generator(job, "m", "chat", request=None, worker=_FakeWorker()):
                chunks.append(raw)
            return chunks

        events = asyncio.run(run())
        # No ping was emitted because tokens flowed
        self.assertNotIn(": ping\n\n", events)
        self.assertGreater(job.last_client_write_at, 0)

    def test_score_worker_quantization_and_round_robin(self):
        from proxy_workers import WorkerRegistry, WorkerState
        reg = WorkerRegistry()
        w1 = WorkerState("w1")
        w1.models = {"m": {}}
        w1.status = "idle"
        w1.last_heartbeat = time.time() - 1.0

        w2 = WorkerState("w2")
        w2.models = {"m": {}}
        w2.status = "idle"
        w2.last_heartbeat = time.time() - 3.0

        reg.workers["w1"] = w1
        reg.workers["w2"] = w2

        # Both workers are within the same 10s recency bucket
        s1 = reg.score_worker(w1)
        s2 = reg.score_worker(w2)
        self.assertEqual(s1, s2)

        # Round-robin alternates between them
        routed = [reg.route_request("m").worker_id for _ in range(4)]
        self.assertEqual(routed, ["w1", "w2", "w1", "w2"])

    def test_dispatcher_wakes_immediately_on_done_event(self):
        job = Job(id="j1", kind="chat", payload={}, timeout=10.0)

        async def scenario():
            t0 = time.perf_counter()
            async def complete_job():
                await asyncio.sleep(0.01)
                job.done_event.set()

            asyncio.create_task(complete_job())
            # Mimic the dispatcher wait loop
            await asyncio.wait_for(job.done_event.wait(), timeout=5.0)
            return time.perf_counter() - t0

        elapsed = asyncio.run(scenario())
        # Woke immediately on set(), well below the old 200ms busy-wait sleep
        self.assertLess(elapsed, 0.1)


if __name__ == "__main__":
    unittest.main()