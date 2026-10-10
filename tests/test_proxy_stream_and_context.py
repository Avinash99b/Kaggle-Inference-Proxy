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


if __name__ == "__main__":
    unittest.main()