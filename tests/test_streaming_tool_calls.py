"""
test_streaming_tool_calls.py
================================================================================
Regression tests for streaming tool-call emission.

Background: the incremental streaming tool-call parser is re-parsed over a
growing text buffer. A prior implementation assigned the OpenAI streaming
`index` by enumerating only the calls newly detected in each `feed()` call,
so two distinct tool calls were both emitted at `index: 0`. OpenAI-compatible
clients accumulate `arguments` per `index`, so their JSON was concatenated and
failed to parse ("Extra data: line 1 column N"). Tool-call control tags
(`<tool_call>...</tool_call>`) also leaked into `delta.content`.

These tests lock in:
  1. Distinct tool calls get distinct, stable indices.
  2. Identical parallel calls are both preserved (not deduped away).
  3. Control tags never leak into streamed content.
  4. Prose before/between calls is preserved as content.
  5. Arguments reconstruct to valid JSON under char-by-char streaming.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Client")))

from inference_runner_proc import StreamingToolCallParser

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
    },
]


def stream(full_text, chunk_size=1):
    """Feed `full_text` through the parser in `chunk_size` slices and return
    (accumulated_calls_by_index, streamed_content)."""
    parser = StreamingToolCallParser(TOOLS, "job")
    emitted = []
    content = []
    for i in range(0, len(full_text), chunk_size):
        safe, new_calls = parser.feed(full_text[i:i + chunk_size])
        content.append(safe)
        emitted.extend(new_calls)
    safe, new_calls = parser.finalize()
    content.append(safe)
    emitted.extend(new_calls)

    # Reconstruct the way an OpenAI client does: append name + arguments per
    # stable `index`.
    acc = {}
    for index, tc in emitted:
        slot = acc.setdefault(index, {"name": "", "arguments": ""})
        slot["name"] += tc["function"]["name"]
        slot["arguments"] += tc["function"]["arguments"]
    return acc, "".join(content)


QWEN_TWO_SEQUENTIAL = (
    "<tool_call>\n<function=read_file>\n<parameter=path>\n/a.txt\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=read_file>\n<parameter=path>\n/b.txt\n</parameter>\n</function>\n</tool_call>"
)

QWEN_TWO_IDENTICAL = (
    "<tool_call>\n<function=read_file>\n<parameter=path>\n/same.txt\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=read_file>\n<parameter=path>\n/same.txt\n</parameter>\n</function>\n</tool_call>"
)

HERMES_TWO = (
    '<tool_call>\n{"name":"read_file","arguments":{"path":"/h.txt"}}\n</tool_call>\n'
    '<tool_call>\n{"name":"search_files","arguments":{"query":"ready"}}\n</tool_call>'
)


class StreamingToolCallIndexTests(unittest.TestCase):
    def _assert_valid_distinct(self, acc, expected_count):
        self.assertEqual(len(acc), expected_count)
        self.assertEqual(sorted(acc.keys()), list(range(expected_count)))
        for slot in acc.values():
            json.loads(slot["arguments"])  # raises on "Extra data"

    def test_sequential_calls_get_distinct_indices(self):
        for chunk in (1, 3, 7, 1000):
            acc, content = stream(QWEN_TWO_SEQUENTIAL, chunk)
            self._assert_valid_distinct(acc, 2)
            self.assertEqual(json.loads(acc[0]["arguments"]), {"path": "/a.txt"})
            self.assertEqual(json.loads(acc[1]["arguments"]), {"path": "/b.txt"})

    def test_identical_parallel_calls_are_preserved(self):
        acc, _ = stream(QWEN_TWO_IDENTICAL, 1)
        self._assert_valid_distinct(acc, 2)
        self.assertEqual(json.loads(acc[0]["arguments"]), {"path": "/same.txt"})
        self.assertEqual(json.loads(acc[1]["arguments"]), {"path": "/same.txt"})

    def test_control_tags_do_not_leak_into_content(self):
        _acc, content = stream(QWEN_TWO_SEQUENTIAL, 1)
        for tag in ("<tool_call", "</tool_call>", "<function", "</function>"):
            self.assertNotIn(tag, content)

    def test_content_before_call_is_preserved(self):
        text = "Let me check that file.\n" + QWEN_TWO_SEQUENTIAL
        _acc, content = stream(text, 1)
        self.assertIn("Let me check that file.", content)
        for tag in ("<tool_call", "</tool_call>"):
            self.assertNotIn(tag, content)

    def test_hermes_json_parser_streaming(self):
        for chunk in (1, 3, 7, 1000):
            acc, content = stream(HERMES_TWO, chunk)
            self._assert_valid_distinct(acc, 2)
            self.assertEqual(json.loads(acc[0]["arguments"]), {"path": "/h.txt"})
            self.assertEqual(json.loads(acc[1]["arguments"]), {"query": "ready"})
            self.assertNotIn("<tool_call", content)

    def test_tagless_json_parser_streaming(self):
        text = '{"name":"read_file","arguments":{"path":"/g.txt"}}'
        for chunk in (1, 3, 7, 1000):
            acc, _content = stream(text, chunk)
            self._assert_valid_distinct(acc, 1)
            self.assertEqual(json.loads(acc[0]["arguments"]), {"path": "/g.txt"})


if __name__ == "__main__":
    unittest.main()