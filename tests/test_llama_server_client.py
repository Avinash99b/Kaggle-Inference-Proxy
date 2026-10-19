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
    BackendCancelled,
    BackendConnectionLost,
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
import llama_server_client  # noqa: E402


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

    def test_multiline_event_concatenation(self):
        p = SSEParser()
        events = p.feed("data: line1\ndata: line2\n\n")
        self.assertEqual(events, ["line1\nline2"])

    def test_split_crlf_across_chunks(self):
        p = SSEParser()
        self.assertEqual(p.feed("data: split_crlf\r"), [])
        self.assertEqual(p.feed("\n\r\n"), ["split_crlf"])

    def test_multiple_events_in_single_large_chunk(self):
        p = SSEParser()
        chunk = "".join(f"data: evt_{i}\n\n" for i in range(100))
        events = p.feed(chunk)
        self.assertEqual(len(events), 100)
        self.assertEqual(events[0], "evt_0")
        self.assertEqual(events[99], "evt_99")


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


class _FailingStreamResponse(_FakeStreamResponse):
    """A streaming response whose body read fails the way urllib3 does when the
    underlying response object is released (closed) in the middle of a read."""

    def __init__(self, on_read=None, status=200):
        super().__init__([], status=status)
        self.on_read = on_read

    def iter_lines(self, decode_unicode=False):
        if self.on_read is not None:
            self.on_read()
        raise AttributeError("'NoneType' object has no attribute 'read'")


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

    def test_merge_tool_call_deltas_accumulates_without_immediate_join(self):
        from llama_server_client import _merge_tool_call_deltas, _finalize_tool_calls
        accumulated = []
        deltas1 = [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{\"q\":"}}]
        deltas2 = [{"index": 0, "function": {"arguments": "\"test\"}"}}]
        _merge_tool_call_deltas(accumulated, deltas1, finalize=False)
        _merge_tool_call_deltas(accumulated, deltas2, finalize=False)
        self.assertEqual(accumulated[0]["function"]["_chunks"], ["{\"q\":", "\"test\"}"])
        _finalize_tool_calls(accumulated)
        self.assertEqual(accumulated[0]["function"]["arguments"], "{\"q\":\"test\"}")
        self.assertNotIn("_chunks", accumulated[0]["function"])

    def test_iter_chunks_prefers_raw_content(self):
        from llama_server_client import _iter_chunks
        class RawResp:
            def iter_content(self, chunk_size=1024):
                yield b"data: test1\n\n"
                yield b"data: test2\n\n"
        chunks = list(_iter_chunks(RawResp()))
        self.assertEqual(chunks, ["data: test1\n\n", "data: test2\n\n"])

    def test_multibyte_utf8_split_across_chunk_boundaries(self):
        """A multi-byte CJK character and 4-byte emoji bisected across chunk
        boundaries must decode without producing \\ufffd or dropping JSON events."""
        data1 = json.dumps({"choices": [{"delta": {"content": "世界"}, "finish_reason": None}]}, ensure_ascii=False).encode("utf-8")
        data2 = json.dumps({"choices": [{"delta": {"content": " 🚀!"}, "finish_reason": None}]}, ensure_ascii=False).encode("utf-8")
        full_bytes = b"data: " + data1 + b"\n\ndata: " + data2 + b"\n\ndata: [DONE]\n\n"

        # Find exact index of the middle byte of '世' (b'\xe4\xb8\x96') and '🚀' (b'\xf0\x9f\x9a\x80')
        idx_cjk = full_bytes.index(b"\xe4") + 1
        idx_emoji = full_bytes.index(b"\xf0") + 2

        chunk1 = full_bytes[:idx_cjk]
        chunk2 = full_bytes[idx_cjk:idx_emoji]
        chunk3 = full_bytes[idx_emoji:]

        class ChunkedResp:
            def iter_content(self, chunk_size=1024):
                yield chunk1
                yield chunk2
                yield chunk3

        client = LlamaServerClient("http://127.0.0.1:9")
        client._session = MagicMock()
        client._post = MagicMock(return_value=ChunkedResp())

        deltas = []
        client.run_job_streaming(
            {"kind": "chat", "messages": []},
            lambda d, f, tc, u, r=None: deltas.append(d) if d else None
        )
        self.assertEqual("".join(deltas), "世界 🚀!")

    def test_data_line_split_mid_character_across_chunks(self):
        """A data: line split in the middle of a 2-byte UTF-8 character ('café')."""
        payload = json.dumps({"choices": [{"delta": {"content": "café"}, "finish_reason": None}]}, ensure_ascii=False).encode("utf-8")
        line = b"data: " + payload + b"\n\ndata: [DONE]\n\n"
        idx = line.index(b"\xc3") + 1
        chunk1 = line[:idx]
        chunk2 = line[idx:]

        class BisectedResp:
            def iter_content(self, chunk_size=1024):
                yield chunk1
                yield chunk2

        client = LlamaServerClient("http://127.0.0.1:9")
        client._session = MagicMock()
        client._post = MagicMock(return_value=BisectedResp())

        deltas = []
        client.run_job_streaming(
            {"kind": "chat", "messages": []},
            lambda d, f, tc, u, r=None: deltas.append(d) if d else None
        )
        self.assertEqual(deltas, ["café"])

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


class TestCancellationDuringRead(unittest.TestCase):
    """Cancelling closes the socket underneath the reader; that must surface as a
    cancellation, not as the cryptic urllib3 "'NoneType' has no attribute
    'read'" AttributeError the worker used to log with a full traceback."""

    def _client_with_failing_stream(self, on_read=None):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = _FailingStreamResponse(on_read=on_read)
        client._session = MagicMock()
        client._post = MagicMock(return_value=resp)
        return client, resp

    def test_cancelled_stream_surfaces_as_cancellation(self):
        client, resp = self._client_with_failing_stream()
        # Reproduce the race: cancel() runs while iter_lines() is in flight.
        resp.on_read = client.cancel
        with self.assertRaises(BackendCancelled):
            client.run_job_streaming({"kind": "chat", "messages": []},
                                     lambda *a: None)

    def test_teardown_close_during_read_is_a_cancellation(self):
        """kill-all / reload / shutdown close the client out from under the
        reader; that abort must not look like a lost backend connection."""
        client, resp = self._client_with_failing_stream()
        resp.on_read = client.close
        with self.assertRaises(BackendCancelled):
            client.run_job_streaming({"kind": "chat", "messages": []},
                                     lambda *a: None)

    def test_cancel_flag_does_not_leak_into_the_next_request(self):
        """The flag lives on the per-request state, so a genuine failure on a
        later request is still reported as a connection loss."""
        client = LlamaServerClient("http://127.0.0.1:9")
        first = _FailingStreamResponse(on_read=lambda: client.cancel())
        client._session = MagicMock()
        client._post = MagicMock(return_value=first)
        with self.assertRaises(BackendCancelled):
            client.run_job_streaming({"kind": "chat", "messages": []},
                                     lambda *a: None)

        second = _FailingStreamResponse()
        client._post = MagicMock(return_value=second)
        with self.assertRaises(BackendConnectionLost):
            client.run_job_streaming({"kind": "chat", "messages": []},
                                     lambda *a: None)
        self.assertIsNone(client._active_cancel_state)

    def test_lost_backend_connection_is_reported_distinctly(self):
        client, _ = self._client_with_failing_stream()
        with self.assertRaises(BackendConnectionLost) as ctx:
            client.run_job_streaming({"kind": "chat", "messages": []},
                                     lambda *a: None)
        self.assertIn("connection lost", str(ctx.exception))

    def test_nonstreaming_read_while_cancelled_is_a_cancellation(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock(status_code=200)

        def boom():
            client.cancel()
            raise AttributeError("'NoneType' object has no attribute 'read'")

        resp.json.side_effect = boom
        client._session = MagicMock()
        client._session.post.return_value = resp
        with self.assertRaises(BackendCancelled):
            client.run_job({"kind": "chat", "messages": []})

    def test_cancel_flags_the_in_flight_request(self):
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock()
        state = llama_server_client._ActiveRequest()
        client._active_response = resp
        client._active_cancel_state = state
        self.assertTrue(client.cancel())
        self.assertTrue(state.cancelled)
        resp.close.assert_called_once()
        self.assertIsNone(client._active_response)
        # Nothing active any more: a second cancel is a no-op.
        self.assertFalse(client.cancel())

    def test_close_flags_the_in_flight_request_as_cancelled(self):
        """Teardown (kill-all / reload) must not look like a connection loss."""
        client = LlamaServerClient("http://127.0.0.1:9")
        resp = MagicMock()
        state = llama_server_client._ActiveRequest()
        client._active_response = resp
        client._active_cancel_state = state
        client._session = MagicMock()
        client.close()
        self.assertTrue(state.cancelled)
        resp.close.assert_called_once()
        client._session.close.assert_called_once()

    def test_finish_clears_only_its_own_request_state(self):
        """A late cancel of a previous request must not disturb the next one."""
        client = LlamaServerClient("http://127.0.0.1:9")
        old_state = llama_server_client._ActiveRequest()
        new_state = llama_server_client._ActiveRequest()
        new_resp = MagicMock()
        client._active_cancel_state = new_state
        client._active_response = new_resp
        # cancel() flags whatever is currently active.
        self.assertTrue(client.cancel())
        self.assertTrue(new_state.cancelled)
        self.assertFalse(old_state.cancelled)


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