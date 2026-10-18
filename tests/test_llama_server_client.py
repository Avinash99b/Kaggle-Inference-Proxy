"""
test_llama_server_client.py
================================================================================
Focused unit tests for Proxy-Client/llama_server_client.py.

Covers:
  * job kind -> backend path mapping
  * request body translation (chat/completions/embeddings)
  * non-streaming response normalization (chat/tool calls/completion/embeddings)
  * backend error preservation
  * incremental SSE parsing across split chunks
  * streamed tool_call delta accumulation and usage propagation
  * cancellation closes the active response
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

from llama_server_client import (  # noqa: E402
    BackendError,
    LlamaServerClient,
    SSEParser,
    backend_path_for_kind,
    build_chat_body,
    build_completion_body,
    build_embeddings_body,
    normalize_completion_response,
    usage_from_timings,
)


class TestPathMapping(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(backend_path_for_kind("chat"), "/v1/chat/completions")
        self.assertEqual(backend_path_for_kind("completion"), "/v1/completions")
        self.assertEqual(backend_path_for_kind("embeddings"), "/v1/embeddings")
        self.assertEqual(backend_path_for_kind("weird"), "/v1/completions")


class TestBodyTranslation(unittest.TestCase):
    def test_chat_body_merges_params(self):
        payload = {
            "kind": "chat",
            "messages": [{"role": "user", "content": "hi"}],
            "params": {"temperature": 0.5, "top_p": 0.9, "max_tokens": 64,
                       "enable_thinking": True, "seed": 7},
        }
        body = build_chat_body(payload)
        self.assertEqual(body["messages"][0]["content"], "hi")
        self.assertEqual(body["temperature"], 0.5)
        self.assertEqual(body["max_tokens"], 64)
        self.assertEqual(body["seed"], 7)
        self.assertNotIn("enable_thinking", body)  # worker-internal

    def test_chat_body_omits_unlimited_max_tokens(self):
        body = build_chat_body({"messages": [], "params": {"max_tokens": None}})
        self.assertNotIn("max_tokens", body)

    def test_chat_body_preserves_tools(self):
        payload = {"messages": [], "params": {}, "tools": [{"type": "function"}],
                   "tool_choice": "auto"}
        body = build_chat_body(payload)
        self.assertEqual(body["tools"], [{"type": "function"}])
        self.assertEqual(body["tool_choice"], "auto")

    def test_chat_body_passes_multimodal_content_through(self):
        """Multimodal content blocks must survive translation untouched so the
        backend (with --mmproj) receives them verbatim."""
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }]
        body = build_chat_body({"messages": messages, "params": {}})
        self.assertEqual(body["messages"], messages)
        blocks = body["messages"][0]["content"]
        self.assertEqual(blocks[1]["type"], "image_url")
        self.assertEqual(blocks[1]["image_url"]["url"], "data:image/png;base64,AAAA")

    def test_chat_body_preserves_message_tool_calls_and_ids(self):
        messages = [
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        body = build_chat_body({"messages": messages, "params": {}})
        self.assertEqual(body["messages"], messages)

    def test_chat_body_preserves_stream_options_from_params(self):
        """A requested stream_options (include_usage) must survive translation so
        the backend is asked for usage even when worker config is off."""
        body = build_chat_body({
            "messages": [],
            "params": {"stream_options": {"include_usage": True}},
        })
        self.assertEqual(body.get("stream_options"), {"include_usage": True})

    def test_chat_body_preserves_top_level_stream_options(self):
        body = build_chat_body({
            "messages": [],
            "params": {},
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(body.get("stream_options"), {"include_usage": True})

    def test_completion_body(self):
        body = build_completion_body({"prompt": "hello", "params": {"max_tokens": 5}})
        self.assertEqual(body["prompt"], "hello")
        self.assertEqual(body["max_tokens"], 5)

    def test_embeddings_body(self):
        body = build_embeddings_body({"input": ["a", "b"], "encoding_format": "float",
                                      "dimensions": 8})
        self.assertEqual(body["input"], ["a", "b"])
        self.assertEqual(body["encoding_format"], "float")
        self.assertEqual(body["dimensions"], 8)


class TestResponseNormalization(unittest.TestCase):
    def test_chat_response(self):
        data = {"choices": [{"message": {"role": "assistant", "content": "hey"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}
        result = normalize_completion_response("chat", data)
        self.assertEqual(result["text"], "hey")
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["usage"]["total_tokens"], 4)
        self.assertNotIn("tool_calls", result)

    def test_chat_tool_calls(self):
        calls = [{"id": "c1", "type": "function",
                  "function": {"name": "f", "arguments": "{}"}}]
        data = {"choices": [{"message": {"role": "assistant", "content": None,
                                         "tool_calls": calls},
                             "finish_reason": "tool_calls"}]}
        result = normalize_completion_response("chat", data)
        self.assertEqual(result["tool_calls"], calls)
        self.assertEqual(result["finish_reason"], "tool_calls")

    def test_completion_response(self):
        data = {"choices": [{"text": "world", "finish_reason": "length"}], "usage": {}}
        result = normalize_completion_response("completion", data)
        self.assertEqual(result["text"], "world")
        self.assertEqual(result["finish_reason"], "length")

    def test_chat_response_preserves_reasoning_content(self):
        data = {"choices": [{"message": {"role": "assistant", "content": "",
                                         "reasoning_content": "think"},
                             "finish_reason": "stop"}]}
        result = normalize_completion_response("chat", data)
        self.assertEqual(result["reasoning_content"], "think")

    def test_chat_response_preserves_reasoning_field_alias(self):
        data = {"choices": [{"message": {"role": "assistant",
                                         "reasoning": "alt field"},
                             "finish_reason": "stop"}]}
        result = normalize_completion_response("chat", data)
        self.assertEqual(result["reasoning_content"], "alt field")

    def test_embeddings_response(self):
        data = {"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3]}],
                "usage": {"prompt_tokens": 2, "total_tokens": 2}}
        result = normalize_completion_response("embeddings", data)
        self.assertEqual(result["embeddings"], [[0.1, 0.2], [0.3]])
        self.assertEqual(result["usage"]["total_tokens"], 2)


class TestUsageFromTimings(unittest.TestCase):
    """llama.cpp reports exact prompt/predicted counts in ``timings``; the worker
    must turn those into an OpenAI usage object when the backend omits ``usage``
    (a streamed response only carries usage when it was asked to)."""

    def test_derives_usage_from_timings(self):
        usage = usage_from_timings({"prompt_n": 21, "predicted_n": 30,
                                    "prompt_ms": 100.0})
        self.assertEqual(usage, {"prompt_tokens": 21, "completion_tokens": 30,
                                 "total_tokens": 51})

    def test_returns_none_without_counts(self):
        self.assertIsNone(usage_from_timings(None))
        self.assertIsNone(usage_from_timings({}))
        self.assertIsNone(usage_from_timings({"prompt_ms": 5.0}))
        self.assertIsNone(usage_from_timings("nope"))

    def test_ignores_bogus_and_negative_counts(self):
        self.assertIsNone(usage_from_timings({"prompt_n": -3, "predicted_n": "x"}))
        self.assertEqual(usage_from_timings({"prompt_n": True, "predicted_n": 4}),
                         {"prompt_tokens": 0, "completion_tokens": 4,
                          "total_tokens": 4})

    def test_nonstreaming_response_without_usage_derives_from_timings(self):
        data = {"choices": [{"message": {"role": "assistant", "content": "hi"},
                             "finish_reason": "stop"}],
                "timings": {"prompt_n": 12, "predicted_n": 3}}
        result = normalize_completion_response("chat", data)
        self.assertEqual(result["usage"]["prompt_tokens"], 12)
        self.assertEqual(result["usage"]["completion_tokens"], 3)

    def test_nonstreaming_reported_usage_wins_over_timings(self):
        usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        data = {"choices": [{"message": {"role": "assistant", "content": "hi"},
                             "finish_reason": "stop"}],
                "usage": usage,
                "timings": {"prompt_n": 99, "predicted_n": 99}}
        result = normalize_completion_response("chat", data)
        self.assertEqual(result["usage"], usage)


class TestSSEParser(unittest.TestCase):
    def test_incremental_split_data_line(self):
        p = SSEParser()
        self.assertEqual(p.feed("da"), [])
        self.assertEqual(p.feed("ta: {\"a\""), [])
        self.assertEqual(p.feed(":1}\n\n"), ['{"a":1}'])

    def test_multiple_events_and_comments(self):
        p = SSEParser()
        events = p.feed(": ping\n\ndata: one\n\ndata: two\n\n")
        self.assertEqual(events, ["one", "two"])

    def test_crlf_framing(self):
        p = SSEParser()
        self.assertEqual(p.feed("data: x\r\n\r\n"), ["x"])

    def test_close_flushes_partial(self):
        p = SSEParser()
        p.feed("data: partial")
        self.assertEqual(p.close(), ["partial"])


class _FakeStreamResponse:
    def __init__(self, lines, status=200):
        self._lines = lines
        self.status_code = status
        self.closed = False

    def iter_lines(self, decode_unicode=False):
        for line in self._lines:
            yield line

    def json(self):
        return {}

    @property
    def text(self):
        return ""

    def raise_for_status(self):
        pass

    def close(self):
        self.closed = True


def _sse(data_obj):
    """Return the lines iter_lines() would yield for one SSE event (no \\n)."""
    return [f"data: {json.dumps(data_obj)}".encode(), b""]


class TestStreaming(unittest.TestCase):
    def _client_with_lines(self, lines, **kwargs):
        client = LlamaServerClient("http://127.0.0.1:9", **kwargs)
        resp = _FakeStreamResponse(lines)
        client._session = MagicMock()
        client._post = MagicMock(return_value=resp)
        return client, resp

    def test_stream_include_usage_flag_controls_body(self):
        lines = [b"data: [DONE]", b""]
        client, _ = self._client_with_lines(lines, stream_include_usage=True)
        client.run_job_streaming({"kind": "chat", "messages": []}, lambda *a: None)
        body = client._post.call_args.args[1]
        self.assertEqual(body.get("stream_options"), {"include_usage": True})

    def test_stream_include_usage_off_by_default(self):
        lines = [b"data: [DONE]", b""]
        client, _ = self._client_with_lines(lines)
        client.run_job_streaming({"kind": "chat", "messages": []}, lambda *a: None)
        body = client._post.call_args.args[1]
        self.assertNotIn("stream_options", body)

    def test_stream_accumulates_text_and_usage(self):
        lines = (
            _sse({"choices": [{"delta": {"role": "assistant", "content": "Hel"},
                               "finish_reason": None}]})
            + _sse({"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]})
            + _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            + [b"data: [DONE]", b""]
        )
        client, resp = self._client_with_lines(lines)
        chunks = []
        result = client.run_job_streaming(
            {"kind": "chat", "messages": []},
            lambda d, f, t, u, r=None: chunks.append((d, f, t, u)))
        self.assertEqual(result["text"], "Hello")
        self.assertEqual(result["finish_reason"], "stop")
        self.assertTrue(resp.closed)
        # three deltas emitted (two content + one finish)
        self.assertEqual(len(chunks), 3)

    def test_stream_usage_from_final_chunk(self):
        lines = _sse({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2,
                                               "total_tokens": 3}}) + [b"data: [DONE]", b""]
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertEqual(result["usage"]["total_tokens"], 3)

    def test_stream_reasoning_content_passthrough(self):
        """A reasoning-only (GPT-OSS-style) stream must be preserved: the final
        result carries reasoning_content and observable reasoning deltas are
        emitted, not silently dropped."""
        lines = (
            _sse({"choices": [{"delta": {"reasoning_content": "let me "},
                               "finish_reason": None}]})
            + _sse({"choices": [{"delta": {"reasoning_content": "think"},
                                 "finish_reason": None}]})
            + _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        chunks = []
        result = client.run_job_streaming(
            {"kind": "chat", "messages": []},
            lambda d, f, t, u, r=None: chunks.append((d, f, t, u, r)))
        self.assertEqual(result["text"], "")
        self.assertEqual(result["reasoning_content"], "let me think")
        self.assertEqual(result["finish_reason"], "stop")
        # Reasoning deltas were observable to the callback.
        reasoning_deltas = [c[4] for c in chunks if c[4]]
        self.assertEqual(reasoning_deltas, ["let me ", "think"])

    def test_stream_reasoning_field_alias_passthrough(self):
        lines = (
            _sse({"choices": [{"delta": {"reasoning": "hm"},
                               "finish_reason": "stop"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertEqual(result["reasoning_content"], "hm")

    def test_stream_usage_only_chunk_is_emitted(self):
        """A usage-only final chunk (choices == []) must still reach on_chunk so
        the proxy can forward usage; the result keeps the usage."""
        lines = (
            _sse({"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]})
            + _sse({"choices": [], "usage": {"prompt_tokens": 5,
                                             "completion_tokens": 1,
                                             "total_tokens": 6}})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        seen_usage = []
        result = client.run_job_streaming(
            {"kind": "chat", "messages": []},
            lambda d, f, t, u, r=None: seen_usage.append(u))
        self.assertEqual(result["usage"]["total_tokens"], 6)
        self.assertIn({"prompt_tokens": 5, "completion_tokens": 1,
                       "total_tokens": 6}, seen_usage)

    def test_requested_stream_options_survive_include_usage_off(self):
        """Even with worker stream_include_usage=False, a per-request
        stream_options from params must be forwarded verbatim."""
        lines = [b"data: [DONE]", b""]
        client, _ = self._client_with_lines(lines, stream_include_usage=False)
        client.run_job_streaming(
            {"kind": "chat", "messages": [],
             "params": {"stream_options": {"include_usage": True}}},
            lambda *a: None)
        body = client._post.call_args.args[1]
        self.assertEqual(body.get("stream_options"), {"include_usage": True})

    def test_stream_tool_call_deltas_merge(self):
        lines = (
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "type": "function",
                 "function": {"name": "get", "arguments": "{\"a\""}}]},
                "finish_reason": None}]})
            + _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": ":1}"}}]},
                "finish_reason": "tool_calls"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertIn("tool_calls", result)
        self.assertEqual(result["tool_calls"][0]["id"], "call_1")
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "get")
        self.assertEqual(result["tool_calls"][0]["function"]["arguments"], '{"a":1}')
        self.assertEqual(result["finish_reason"], "tool_calls")

    def test_stream_tool_call_null_index_is_handled(self):
        # Regression: an explicit null (or missing) index must not crash and
        # should continue the current/last tool call.
        lines = (
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "c1", "type": "function",
                 "function": {"name": "f", "arguments": "{\"a\""}}]},
                "finish_reason": None}]})
            + _sse({"choices": [{"delta": {"tool_calls": [
                {"index": None, "function": {"arguments": ":1}"}}]},
                "finish_reason": "tool_calls"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "f")
        self.assertEqual(result["tool_calls"][0]["function"]["arguments"], '{"a":1}')

    def test_merge_null_index_no_existing_entry(self):
        from llama_server_client import _merge_tool_call_deltas
        accumulated = []
        _merge_tool_call_deltas(accumulated, [{"index": None,
                                               "function": {"name": "f"}}])
        self.assertEqual(len(accumulated), 1)
        self.assertEqual(accumulated[0]["function"]["name"], "f")

    def test_stream_reports_client_ttft(self):
        """The client must measure its own prefill latency (time from issuing the
        backend request to the first generated token) and return it as ttft_ms."""
        lines = (
            _sse({"choices": [{"delta": {"role": "assistant"},
                               "finish_reason": None}]})
            + _sse({"choices": [{"delta": {"content": "hi"},
                                 "finish_reason": None}]})
            + _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertIn("ttft_ms", result)
        self.assertIsInstance(result["ttft_ms"], float)
        self.assertGreaterEqual(result["ttft_ms"], 0.0)

    def test_stream_without_generated_token_has_no_ttft(self):
        """A role-only / finish-only stream (no tokens) must not fabricate a
        TTFT measurement."""
        lines = (
            _sse({"choices": [{"delta": {"role": "assistant"},
                               "finish_reason": None}]})
            + _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertNotIn("ttft_ms", result)

    def test_stream_reasoning_first_token_counts_as_ttft(self):
        lines = (
            _sse({"choices": [{"delta": {"reasoning_content": "hmm"},
                               "finish_reason": None}]})
            + _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertIn("ttft_ms", result)

    def test_stream_tool_call_first_token_counts_as_ttft(self):
        lines = (
            _sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "c1", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}}]},
                "finish_reason": None}]})
            + _sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertIn("ttft_ms", result)

    def test_stream_derives_usage_from_timings_when_absent(self):
        """A stream with no usage object must still report token counts when the
        backend exposes llama.cpp timings."""
        lines = (
            _sse({"choices": [{"delta": {"content": "hi"},
                               "finish_reason": "stop"}],
                  "timings": {"prompt_n": 8, "predicted_n": 1}})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertEqual(result["usage"]["prompt_tokens"], 8)
        self.assertEqual(result["usage"]["completion_tokens"], 1)

    def test_stream_reported_usage_wins_over_timings(self):
        usage = {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11}
        lines = (
            _sse({"choices": [{"delta": {"content": "hi"},
                               "finish_reason": "stop"}],
                  "usage": usage, "timings": {"prompt_n": 99, "predicted_n": 99}})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertEqual(result["usage"], usage)

    def test_stream_without_usage_or_timings_omits_usage_key(self):
        """No usage and no timings => no fabricated usage; the worker's own
        delta count supplies the completion fallback."""
        lines = (
            _sse({"choices": [{"delta": {"content": "hi"},
                               "finish_reason": "stop"}]})
            + [b"data: [DONE]", b""]
        )
        client, _ = self._client_with_lines(lines)
        result = client.run_job_streaming({"kind": "chat", "messages": []},
                                          lambda *a: None)
        self.assertNotIn("usage", result)

    def test_embeddings_streaming_rejected(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        with self.assertRaises(RuntimeError):
            client.run_job_streaming({"kind": "embeddings"}, lambda *a: None)


class TestErrorsAndCancellation(unittest.TestCase):
    def test_embeddings_request_omits_stream_field(self):
        # Regression: embeddings must not carry a stream=false field.
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"data": [{"embedding": [0.1]}]}
        client._session = MagicMock()
        client._session.post.return_value = resp
        client.run_job({"kind": "embeddings", "input": ["x"]})
        body = client._session.post.call_args.kwargs["json"]
        self.assertNotIn("stream", body)
        self.assertEqual(body["input"], ["x"])

    def test_chat_request_sets_stream_false(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"choices": [{"message": {"content": "hi"},
                                               "finish_reason": "stop"}]}
        client._session = MagicMock()
        client._session.post.return_value = resp
        client.run_job({"kind": "chat", "messages": []})
        body = client._session.post.call_args.kwargs["json"]
        self.assertIs(body["stream"], False)

    def test_backend_error_preserved(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock(status_code=400)
        resp.text = json.dumps({"error": {"message": "context too long"}})
        client._session = MagicMock()
        client._session.post.return_value = resp
        with self.assertRaises(BackendError) as ctx:
            client.run_job({"kind": "chat", "messages": []})
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("context too long", str(ctx.exception))
        self.assertIn("backend_error:", str(ctx.exception))

    def test_cancel_closes_active_response(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock()
        client._active_response = resp
        self.assertTrue(client.cancel())
        resp.close.assert_called_once()
        self.assertIsNone(client._active_response)

    def test_cancel_without_active_returns_false(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        self.assertFalse(client.cancel())


if __name__ == "__main__":
    unittest.main()