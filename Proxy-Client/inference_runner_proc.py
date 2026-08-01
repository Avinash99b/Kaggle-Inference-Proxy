"""
inference_runner_proc.py
================================================================================
PERSISTENT child-process entrypoint used by inference_client.py to run
llama.cpp generation calls in a KILLABLE, isolated process.

Why this exists
----------------
llama-cpp-python's create_chat_completion()/__call__() is a blocking native
call with no cancellation hook. If a client disconnects or a job times out
while that call is running in-process, there is no way to stop it: it just
keeps burning GPU time and holding the model's single execution context,
blocking every other queued job behind it until it finally returns on its
own.

Running generation in a separate OS process fixes this: the parent
(inference_client.py) can terminate()/kill() this process the instant a
cancellation is needed, which immediately frees the GPU/context. That's the
only reliable way to "force kill" a stuck inference call.

Persistent, not per-job
------------------------
This process loads the model ONCE at startup and then serves jobs one at a
time in a loop for as long as it lives -- it is NOT spawned fresh per job,
because reloading a multi-GB GGUF model for every single request would add
unacceptable latency to normal (non-cancelled) traffic. The parent only
kills and respawns this process when a job actually needs to be cancelled;
every other job reuses the same warm model.

Protocol (line-delimited JSON over stdin/stdout)
-------------------------------------------------
On startup, this process reads ONE "load" line describing how to load the
model:

    {"type": "load", "model_path": "...", "n_ctx": 4096, "n_batch": 512,
     "n_threads": 8, "n_gpu_layers": -1, "tensor_split": [0.5, 0.5] | null,
     "embedding": false}

"embedding" (default false) tells llama.cpp to build the model with
embedding output enabled, which is required before any "embeddings"-kind
job will work -- see the embeddings section below.

and emits either:

    {"type": "loaded"}                      -- ready for jobs
    {"type": "load_error", "error": "..."}  -- fatal, process should be
                                                treated as dead by the parent

After a successful load, it then reads one "job" line at a time in a loop:

    {"type": "job", "job_id": "...", "job": { ...same shape as before... }}

and emits, per job:

    {"type": "token", "job_id": ..., "delta": "...", "finish_reason": null|"stop"}
      (zero or more, streaming chat/completion jobs only -- never emitted
       for jobs where tool calling was requested, see TOOL CALLING below)
    {"type": "done", "job_id": ..., "result": {"text": ..., "finish_reason": ...,
                                                 "usage": {...}}}
      (chat/completion jobs)
    {"type": "done", "job_id": ..., "result": {"embeddings": [[...], ...],
                                                 "usage": {...}}}
      (embeddings jobs -- always non-streaming, one vector per input string)
    {"type": "error", "job_id": ..., "error": "..."}

job["kind"] is one of "chat", "completion", or "embeddings". For chat/
completion jobs, job["max_tokens"] may be None/absent, meaning UNLIMITED
generation -- llama-cpp-python itself already treats max_tokens<=0 or None
as "generate until EOS/stop/context limit" (see run_job() below), so this
script passes it straight through rather than substituting its own
default cap.

Embeddings jobs require the model to have been loaded with
{"embedding": true} in the "load" message (see below) -- llama.cpp needs
this flag set at load time to build the model with an embedding-capable
compute graph/pooling head. A model loaded without it will fail any
embeddings job with a clear error rather than silently returning
garbage. Whether a given GGUF actually has good embedding quality still
depends on the model itself (dedicated embedding models like
nomic-embed-text or bge-* work well; a generic chat model's embeddings
are usable but not optimized for retrieval).

then waits for the next "job" line. job_id is included purely so the parent
can sanity-check it's reading events for the job it thinks is running
(this process only ever works on one job at a time).

If the parent kills this process (SIGTERM/SIGKILL) at any point -- during
load, during a job, or while idle between jobs -- the OS tears the whole
thing down immediately, including whatever CUDA context/VRAM it was
holding. There is no cleanup this script needs to do for that case; that's
the entire point of running generation here instead of in-process.

TOOL CALLING
--------------------------------------------------------------------------
This is the ONLY place in the whole stack (proxy / worker / runner) that
knows anything about how a particular model expresses a tool call in text.
The proxy is completely model-agnostic: it just forwards "tools",
"tool_choice", and "parallel_tool_calls" from the client request straight
through, and expects a normalized OpenAI-compatible response back. This
runner is what does that normalization.

Different model families emit tool calls in wildly different text shapes
when there's no llama-cpp-python chat-handler support that already returns
structured tool_calls (which, empirically, is the common case -- e.g. with
chat_format left as None, so llama-cpp-python renders prompts using the
GGUF's own tokenizer.chat_template, Qwen3-Coder happily accepts a "tools"
list and produces correct native XML in message.content, but
llama-cpp-python does NOT parse that XML back into message.tool_calls
itself -- note there is no registered chat_format="qwen" handler in
llama-cpp-python; don't reintroduce that string here). Rather than
hardcode one model's tag format,
tool-call extraction is done by a small PARSER REGISTRY
(TOOL_CALL_PARSERS below): each registered ToolCallParser knows how to
recognize and parse ONE text shape. normalize_model_output() tries each
parser in order and uses the first one that successfully matches:

    QwenXMLParser     -- Qwen3-Coder's native <tool_call><function=...>
                          <parameter=...>...</parameter></function>
                          </tool_call> XML-ish tags.
    HermesJSONParser  -- NousResearch Hermes-style
                          <tool_call>{"name": ..., "arguments": {...}}
                          </tool_call> (plain JSON inside the XML tag,
                          no nested function/parameter tags).
    OpenAIJSONParser   -- a raw OpenAI-shaped tool_calls JSON array/object
                          emitted directly as/within the text, no XML tag
                          wrapper at all (some models/prompt templates do
                          this).
    GenericJSONParser  -- last-resort fallback for models with no native
                          tool-calling training (e.g. Gemma) that have
                          instead been PROMPTED to emit a JSON object
                          naming a function and arguments. Scans the text
                          for the first JSON value that looks tool-call
                          shaped ({"name": ..., "arguments": {...}} or a
                          list of those) and accepts it if it does.

Adding support for a new model's tag format later means writing one new
ToolCallParser subclass and adding it to TOOL_CALL_PARSERS -- nothing
else in this file, the worker, or the proxy needs to change.

Every chat job (streaming or not) is funneled through
normalize_model_output(), which returns a single canonical shape:

    {"content": "...", "tool_calls": None,      "finish_reason": "stop"}
    {"content": "",    "tool_calls": [...],      "finish_reason": "tool_calls"}

"tool_calls", when present, is already OpenAI-shaped:

    [{"id": "call_...", "type": "function",
      "function": {"name": "...", "arguments": "<json string>"}}, ...]

The proxy and inference_client.py never need to know which parser matched
or what the model's native format was -- they only ever see this shape.

Streaming is intentionally disabled whenever tool calling is requested
(tools present and tool_choice != "none"), even if the client asked for
stream=True. Detecting a tagged tool call reliably requires seeing the
model's full output -- a partial "<tool_c" at the end of a token chunk is
indistinguishable from prose that happens to start the same way -- so a
non-streaming generation pass followed by parsing is the simple, correct
choice here. Streamed/incremental tool-call detection could be added
later by teaching each parser to work against a growing text buffer, but
that's deliberately out of scope for now.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


# --------------------------------------------------------------------------- #
# Logging -- goes to stderr so it never gets mixed into the stdout
# line-protocol the parent process is reading token/done/error frames from.
# --------------------------------------------------------------------------- #

logger = logging.getLogger("inference_runner")
_LOG_LEVEL = os.environ.get("RUNNER_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    stream=sys.stderr,
    level=getattr(logging, _LOG_LEVEL, logging.INFO),
    format="[runner] %(levelname)s %(message)s",
)


# --------------------------------------------------------------------------- #
# Protect the stdout line-protocol from llama.cpp's native (C-level) logging.
#
# llama-cpp-python's verbose=True (and, on some builds/versions, even
# verbose=False -- see e.g. abetlen/llama-cpp-python#478/#1245) does NOT
# route through Python's sys.stdout/sys.stderr. The underlying llama.cpp
# library logs via printf()/fprintf() directly against the OS-level file
# descriptors (FD 1 = stdout, FD 2 = stderr), completely bypassing any
# Python-level stream redirection. That native logging includes, among
# other things, a full dump of the GGUF's Jinja2 chat_template -- a
# multi-thousand-character blob containing literal embedded newlines --
# printed once per model load ("Using gguf chat template: ...").
#
# This runner's entire IPC contract with its parent (inference_client.py)
# is a STRICT line-delimited JSON channel over stdout: the parent calls
# proc.stdout.readline() expecting exactly one JSON object per line. If
# llama.cpp's native logger writes to the real FD 1 at any point --
# especially something as large and multi-line as the chat template dump
# -- it corrupts that channel: the parent's readline()/json.loads() either
# throws or blocks forever waiting for a line boundary that never arrives
# in the shape it expects. In production this showed up as a job_lock
# acquisition timeout (30s), a forced subprocess kill, and a garbled
# fragment of raw Jinja2 template source showing up inside what looked
# like a stderr-based error explanation (it was really just whatever
# unconsumed bytes were sitting in the pipe at cleanup time).
#
# Fix: before doing ANYTHING else (importing llama_cpp, loading a model),
# duplicate the process's real stdout FD aside so _emit() can keep writing
# well-formed JSON through it directly, then redirect the process's actual
# FD 1 to point at FD 2 (stderr). Any native C-level printf() to "stdout"
# after this point -- verbose=True or not, this llama-cpp-python version
# or a future one -- lands harmlessly on stderr instead of corrupting the
# JSON protocol. sys.stdout (the Python-level object _emit() uses) is
# replaced with a file object wrapping the duplicated FD, so no code below
# needs to change how it calls _emit()/print().
# --------------------------------------------------------------------------- #

def _protect_stdout_protocol() -> None:
    """Redirect the OS-level stdout FD to stderr, after saving a private
    duplicate of the original stdout FD for _emit() to write the JSON
    protocol through. Idempotent-ish: safe to call once, early, before any
    native library that might log to stdout gets imported/used."""
    try:
        real_stdout_fd = os.dup(sys.stdout.fileno())
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        # Reopen sys.stdout as a proper Python file object wrapping the
        # saved duplicate, line-buffered, so _emit()'s existing
        # sys.stdout.write(...)/.flush() calls keep working unchanged --
        # they just now go through the private duplicate FD instead of
        # the (now stderr-aliased) original FD 1.
        sys.stdout = os.fdopen(real_stdout_fd, mode="w", buffering=1)
    except Exception:
        # If this fails for any reason (unusual stdio setup, FDs already
        # closed, etc.), fall back to the old behavior rather than
        # crashing the runner outright -- worst case we're back to the
        # pre-fix corruption risk, not a new failure mode.
        logger.warning(
            "could not isolate stdout FD from native library logging; "
            "the JSON protocol channel may be at risk if any native "
            "library logs to stdout",
        )


_protect_stdout_protocol()


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _read_line() -> dict:
    """Read and parse one JSON line from stdin. Returns {} on EOF (parent
    closed the pipe / this process should exit)."""
    raw = sys.stdin.readline()
    if not raw:
        return {}
    raw = raw.strip()
    if not raw:
        return {}
    return json.loads(raw)


# =============================================================================
# Tool-call parser registry
# =============================================================================


@dataclass
class ParsedToolCalls:
    """Result of a successful parse: the leftover prose (if any) that came
    before/around the tool-call block, plus the extracted calls already in
    OpenAI tool_calls shape."""

    content: str
    tool_calls: list[dict]


class ToolCallParser:
    """One parser = one model family's native (or prompted) tool-call text
    shape. Implementations should be conservative: return None quickly if
    the text clearly doesn't match this parser's shape, rather than
    guessing. normalize_model_output() relies on that to try the next
    parser in the registry instead of misfiring on partially-matching
    text."""

    name = "base"

    def parse(
        self, text: str, tools: Any, job_id: str
    ) -> Optional[ParsedToolCalls]:
        raise NotImplementedError


def _clean_tag_value(value: str) -> str:
    return value.strip().strip('"').strip("'")


def _extract_tool_schema_map(tools: object) -> dict:
    schema_map = {}
    if not isinstance(tools, list):
        return schema_map
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = (
            tool.get("function") if isinstance(tool.get("function"), dict) else None
        )
        if not function:
            continue
        name = function.get("name")
        if not name:
            continue
        schema_map[str(name)] = function.get("parameters") or {}
    return schema_map


def _convert_tools_for_template(tools: object) -> dict | list | None:
    """Convert OpenAI tools list format to dict format expected by GGUF chat templates.

    Some GGUF embedded chat templates (e.g., Qwen) expect tools as a dict mapping
    function names to their schemas, not as a list. This converts the format to
    avoid "Can only get item pairs from a mapping" Jinja2 errors.
    """
    if tools is None:
        return None
    if not isinstance(tools, list):
        return tools
    converted = {}
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else None
        if not function:
            continue
        name = function.get("name")
        if not name:
            continue
        converted[str(name)] = function.get("parameters") or {}
    return converted


def _known_tool_names(tools: object) -> set[str]:
    return set(_extract_tool_schema_map(tools).keys())


def _normalize_jsonish_text(value: str) -> str:
    text = value.strip()
    if not text:
        return text
    lowered = text.lower()
    if lowered in {"true", "false", "null"}:
        return lowered
    return text


def _coerce_scalar_value(raw_value: str, schema: dict | None = None):
    text = _normalize_jsonish_text(raw_value)
    schema_type = None
    if isinstance(schema, dict):
        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            schema_type = next(
                (t for t in schema_type if t != "null"),
                schema_type[0] if schema_type else None,
            )
    if schema_type == "boolean":
        lowered = text.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    if schema_type == "integer":
        try:
            return int(float(text))
        except Exception:
            return text
    if schema_type == "number":
        try:
            return float(text)
        except Exception:
            return text
    if schema_type in {"array", "object"}:
        try:
            return json.loads(text)
        except Exception:
            return text
    lowered = text.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if re.fullmatch(r"[-+]?\d+", text.strip()):
        try:
            return int(text.strip())
        except Exception:
            pass
    if re.fullmatch(
        r"[-+]?((\d+\.\d*)|(\d*\.\d+))(e[-+]?\d+)?", text.strip(), re.IGNORECASE
    ) or re.fullmatch(r"[-+]?\d+[eE][-+]?\d+", text.strip()):
        try:
            return float(text.strip())
        except Exception:
            pass
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except Exception:
            pass
    return raw_value.strip()


def _make_tool_call(name: str, arguments: dict, job_id: str, idx: int) -> dict:
    return {
        "id": f"call_{job_id or 'job'}_{uuid.uuid4().hex[:8]}_{idx}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


class QwenXMLParser(ToolCallParser):
    """Qwen3-Coder native format:

        <tool_call>
        <function=write_file>
        <parameter=content>
        print("hi")
        </parameter>
        <parameter=absolute_path>
        hello.py
        </parameter>
        </function>
        </tool_call>

    Confirmed against a real Qwen3-Coder-30B-A3B-Instruct GGUF: with
    chat_format left as None (letting llama-cpp-python use the GGUF's own
    tokenizer.chat_template -- there is no registered chat_format="qwen"
    handler), passing a "tools" list produces this exact shape in
    message.content, but llama-cpp-python does not parse it into
    message.tool_calls itself -- that's what this parser is for.
    """

    name = "QwenXMLParser"

    _BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
    _FUNCTION_RE = re.compile(
        r"<function(?:=|\s+name=)([^>\s]+)>(.*?)</function>", re.IGNORECASE | re.DOTALL
    )
    _PARAMETER_RE = re.compile(
        r"<parameter(?:=|\s+name=)([^>\s]+)>(.*?)</parameter>",
        re.IGNORECASE | re.DOTALL,
    )

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text or "<tool_call>" not in text.lower():
            return None
        matches = list(self._BLOCK_RE.finditer(text))
        if not matches:
            return None

        schema_map = _extract_tool_schema_map(tools)
        tool_calls: list[dict] = []

        for idx, match in enumerate(matches):
            block = match.group(1).strip()
            func_match = self._FUNCTION_RE.search(block)
            if not func_match:
                # Doesn't have the <function=...> nesting this parser
                # expects -- likely a different family's format (e.g.
                # Hermes' plain-JSON-in-tag). Bail out entirely rather
                # than partially matching, so the next parser gets a
                # clean shot at it.
                return None

            tool_name = _clean_tag_value(func_match.group(1))
            body = func_match.group(2)
            params: dict = {}
            tool_schema = schema_map.get(tool_name, {})
            for p_match in self._PARAMETER_RE.finditer(body):
                param_name = _clean_tag_value(p_match.group(1))
                raw_value = p_match.group(2).strip()
                schema = {}
                if isinstance(tool_schema, dict):
                    properties = tool_schema.get("properties") or {}
                    if isinstance(properties, dict):
                        schema = properties.get(param_name) or {}
                params[param_name] = _coerce_scalar_value(raw_value, schema=schema)

            tool_calls.append(_make_tool_call(tool_name, params, job_id, idx))

        if not tool_calls:
            return None

        prefix = text[: matches[0].start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


class HermesJSONParser(ToolCallParser):
    """Hermes-style format: plain JSON directly inside a <tool_call> tag,
    no nested XML function/parameter tags:

        <tool_call>
        {"name": "write_file", "arguments": {"content": "...", "absolute_path": "hello.py"}}
        </tool_call>

    One or more such tags may appear back to back for parallel calls.
    """

    name = "HermesJSONParser"

    _BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text or "<tool_call>" not in text.lower():
            return None
        matches = list(self._BLOCK_RE.finditer(text))
        if not matches:
            return None

        tool_calls: list[dict] = []
        for idx, match in enumerate(matches):
            block = match.group(1).strip()
            try:
                payload = json.loads(block)
            except Exception:
                # Not plain JSON inside the tag -- leave this to
                # QwenXMLParser (nested tags) instead.
                return None
            name, arguments = _extract_name_and_arguments(payload)
            if not name:
                return None
            tool_calls.append(_make_tool_call(name, arguments, job_id, idx))

        if not tool_calls:
            return None
        prefix = text[: matches[0].start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


def _extract_name_and_arguments(payload: Any) -> tuple[Optional[str], dict]:
    """Pull a function name + arguments dict out of one of the several
    JSON shapes different models/templates use for a single tool call."""
    if not isinstance(payload, dict):
        return None, {}
    name = (
        payload.get("name")
        or payload.get("function")
        or payload.get("tool")
        or payload.get("tool_name")
    )
    if isinstance(name, dict):
        # Some templates nest as {"function": {"name": ..., "arguments": ...}}
        inner_name, inner_args = _extract_name_and_arguments(name)
        if inner_name:
            return inner_name, inner_args
        return None, {}
    if not name:
        return None, {}
    args = (
        payload.get("arguments")
        or payload.get("args")
        or payload.get("parameters")
        or {}
    )
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"arguments": args}
    if not isinstance(args, dict):
        args = {"value": args}
    return str(name), args


class OpenAIJSONParser(ToolCallParser):
    """Some models/prompt templates emit an already-OpenAI-shaped
    tool_calls array or a single {"type": "function", "function": {...}}
    object directly in the text, with no XML tag wrapper at all:

        [{"type": "function", "function": {"name": "...", "arguments": "{...}"}}]

    or a single object of that same inner shape. This parser looks for
    that specific shape anywhere a JSON array/object appears in the
    output; it deliberately checks for the "type": "function" /
    "function": {"name": ...} marker so it doesn't fire on arbitrary JSON
    a model might output for unrelated reasons (that's GenericJSONParser's
    much looser job, and it runs after this one).
    """

    name = "OpenAIJSONParser"

    _JSON_VALUE_RE = re.compile(r"(\[[\s\S]*\]|\{[\s\S]*\})")

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text or '"function"' not in text:
            return None
        match = self._JSON_VALUE_RE.search(text)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except Exception:
            return None

        items = payload if isinstance(payload, list) else [payload]
        tool_calls: list[dict] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                return None
            function = item.get("function")
            if not isinstance(function, dict) or not function.get("name"):
                return None
            name = str(function["name"])
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    arguments = {"arguments": arguments}
            if not isinstance(arguments, dict):
                arguments = {"value": arguments}
            tool_calls.append(_make_tool_call(name, arguments, job_id, idx))

        if not tool_calls:
            return None
        prefix = text[: match.start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


class GenericJSONParser(ToolCallParser):
    """Last-resort fallback for models with no native tool-calling
    training (e.g. Gemma) that have instead been PROMPTED to emit a JSON
    object naming a function and its arguments, with no special tag or
    OpenAI-shaped wrapper -- just something like:

        {"name": "write_file", "arguments": {"content": "...", "absolute_path": "hello.py"}}

    This is intentionally the loosest parser and the last one tried.
    To avoid false-positiving on a model that happens to output unrelated
    JSON, it requires the parsed object's "name" to match one of the tool
    names actually offered in this request (when tools were provided) --
    unmatched names are rejected rather than accepted, since accepting an
    arbitrary name here would create a tool_call the client's tool
    dispatcher was never going to be able to handle in the first place.
    """

    name = "GenericJSONParser"

    _JSON_VALUE_RE = re.compile(r"(\[[\s\S]*\]|\{[\s\S]*\})")

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text:
            return None
        match = self._JSON_VALUE_RE.search(text)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except Exception:
            return None

        known_names = _known_tool_names(tools)
        items = payload if isinstance(payload, list) else [payload]
        tool_calls: list[dict] = []
        for idx, item in enumerate(items):
            name, arguments = _extract_name_and_arguments(item)
            if not name:
                return None
            if known_names and name not in known_names:
                return None
            tool_calls.append(_make_tool_call(name, arguments, job_id, idx))

        if not tool_calls:
            return None
        prefix = text[: match.start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


# Order matters: each parser should be conservative and bail (return None)
# fast on text that isn't its shape, so trying them in sequence is safe.
# Most-specific/least-ambiguous first, GenericJSONParser last since it's
# the loosest match and most likely to false-positive on unrelated JSON.
TOOL_CALL_PARSERS: list[ToolCallParser] = [
    QwenXMLParser(),
    HermesJSONParser(),
    OpenAIJSONParser(),
    GenericJSONParser(),
]


def normalize_model_output(
    text: str, tools: Any, tool_calling_requested: bool, job_id: str
) -> dict:
    """Single entrypoint that turns raw model text into the canonical
    internal response shape used everywhere downstream of this file:

        {"content": "...", "tool_calls": None,     "finish_reason": "stop"}
        {"content": "",    "tool_calls": [...],     "finish_reason": "tool_calls"}

    Tries each parser in TOOL_CALL_PARSERS in order and uses the first
    one that successfully matches. Only attempted at all when the caller
    requested tool calling for this job (tools present / tool_choice !=
    "none") -- a model rambling something that happens to look like JSON
    on a job where no tools were even offered should never be
    reinterpreted as a tool call.
    """
    if not tool_calling_requested:
        return {"content": text, "tool_calls": None, "finish_reason": "stop"}

    for parser in TOOL_CALL_PARSERS:
        try:
            result = parser.parse(text, tools, job_id)
        except Exception as e:
            logger.debug("parser %s raised while parsing job %s: %s", parser.name, job_id, e)
            continue
        if result is not None:
            names = [tc["function"]["name"] for tc in result.tool_calls]
            logger.info(
                "job %s: tool calls parsed by %s (%d call(s))",
                job_id, parser.name, len(result.tool_calls),
            )
            logger.debug("job %s: detected tool name(s): %s", job_id, names)
            return {
                "content": result.content,
                "tool_calls": result.tool_calls,
                "finish_reason": "tool_calls",
            }

    logger.info(
        "job %s: tool calling was requested but no parser matched the "
        "model's output; falling back to plain text content",
        job_id,
    )
    return {"content": text, "tool_calls": None, "finish_reason": "stop"}


# =============================================================================
# Job execution
# =============================================================================


def _message_content_from_choice(choice: dict) -> str:
    message = choice.get("message") or {}
    if isinstance(message, dict):
        content = message.get("content")
        if content is None:
            content = choice.get("text")
        return content or ""
    return choice.get("text", "") or ""


def run_embeddings_job(llm, job: dict, job_id: str) -> None:
    """Non-streaming only -- embeddings are a single blocking call, there's
    no token-by-token output to push. Requires the model to have been
    loaded with embedding=True (see main()); llama-cpp-python raises if
    you call create_embedding() on a model that wasn't."""
    inputs = job.get("input") or []
    if isinstance(inputs, str):
        inputs = [inputs]
    try:
        out = llm.create_embedding(input=inputs)
    except Exception as e:
        raise RuntimeError(
            "embeddings_not_supported: this worker's loaded model was not "
            f"initialized with embedding=True, or does not support "
            f"embeddings: {e}"
        ) from e
    # llama-cpp-python's create_embedding() returns OpenAI-shaped
    # {"data": [{"embedding": [...], "index": 0}, ...], "usage": {...}}.
    # Sort by index defensively (should already be in order) and hand
    # back just the vectors, in request order, for format_embeddings_
    # response() on the proxy side to wrap into the final OpenAI shape.
    data = sorted(out.get("data", []), key=lambda d: d.get("index", 0))
    vectors = [d["embedding"] for d in data]
    usage = out.get("usage", {})
    _emit(
        {
            "type": "done",
            "job_id": job_id,
            "result": {"embeddings": vectors, "usage": usage},
        }
    )


def _sanitize_messages_for_template(messages: list) -> list:
    """Coerce `content: None` to `content: ""` on every message before it
    reaches llama-cpp-python's Jinja renderer.

    `content: None` is the correct, OpenAI-spec value for an assistant
    message that carries `tool_calls` (see format_chat_completion() in
    proxy_server.py, which sets it deliberately). Any OpenAI-compatible
    client -- including our own tool_tester_v2.py -- round-trips that
    exact message back into `messages` on the next multi-turn request,
    which is spec-compliant behavior on the client's part.

    The GGUF's own embedded chat template, however, only guards against
    None in its dedicated tool_calls branch; its generic
    user/system/assistant fallback branch does `'\n' + message.content +
    ...` with Jinja's `+` operator (not `~`), which does not
    auto-stringify and raises `TypeError: can only concatenate str (not
    "NoneType") to str` the moment a message with `content: None` lands
    there instead -- e.g. a round-tripped tool-call message being
    re-rendered as history, or any other message that legitimately ends
    up with None content.

    Rather than patching every call site that might originate a None
    (proxy, client, future callers), this normalizes right before the
    one place that actually breaks on it, so it can't recur regardless
    of which upstream code produced the None. Non-string, non-None
    content (e.g. OpenAI's list-of-content-parts form for multimodal
    messages) is passed through unchanged -- only bare None is coerced.
    """
    sanitized = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("content") is None:
            msg = {**msg, "content": ""}
        sanitized.append(msg)
    return sanitized


def run_job(llm, job: dict, job_id: str) -> None:
    kind = job["kind"]

    if kind == "embeddings":
        run_embeddings_job(llm, job, job_id)
        return

    tools = job.get("tools")
    tool_choice = job.get("tool_choice")
    parallel_tool_calls = job.get("parallel_tool_calls")
    tool_calling_requested = bool(tools) or tool_choice not in (None, "none")

    # max_tokens<=0 or None is passed straight through to llama-cpp-python
    # unchanged -- it already treats that as "unlimited, bounded only by
    # n_ctx" (see its own create_chat_completion/__call__ docstrings), so
    # there is no default to substitute here. The old code's
    # `job.get("max_tokens", 512)` used to silently cap every request that
    # didn't explicitly set max_tokens at 512 tokens; that default is gone.
    gen_kwargs = dict(
        temperature=job.get("temperature", 0.8),
        top_p=job.get("top_p", 0.95),
        max_tokens=job.get("max_tokens"),
        stop=job.get("stop"),
        presence_penalty=job.get("presence_penalty", 0.0),
        frequency_penalty=job.get("frequency_penalty", 0.0),
    )
    if job.get("seed") is not None:
        gen_kwargs["seed"] = job["seed"]

    if kind == "chat":
        chat_kwargs = {
            "messages": _sanitize_messages_for_template(job["messages"]),
            **gen_kwargs,
        }
        if tools is not None:
            chat_kwargs["tools"] = _convert_tools_for_template(tools)
        if tool_choice is not None:
            chat_kwargs["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            chat_kwargs["parallel_tool_calls"] = parallel_tool_calls
    else:
        chat_kwargs = None

    # When tool calling is requested, we intentionally collapse streaming
    # into a single non-streaming completion regardless of job["stream"].
    # Detecting a tagged/JSON tool call reliably needs the model's full
    # output -- see the TOOL CALLING section in this file's module
    # docstring for why partial-chunk detection isn't attempted here.
    stream = bool(job.get("stream", False)) and not tool_calling_requested

    if not stream:
        if kind == "chat":
            n_prompt_tokens_hint = sum(
                len(str(m.get("content", ""))) for m in chat_kwargs.get("messages", [])
            ) // 4  # very rough char->token estimate, just for the log line below
            logger.info(
                "job %s: calling create_chat_completion (tools=%s, tool_choice=%s, "
                "~%d prompt chars/4 est. tokens, max_tokens=%s)",
                job_id, bool(tools), tool_choice, n_prompt_tokens_hint,
                gen_kwargs.get("max_tokens"),
            )
            _t0 = time.time()
            out = llm.create_chat_completion(**chat_kwargs)
            logger.info(
                "job %s: create_chat_completion returned after %.1fs",
                job_id, time.time() - _t0,
            )
            choice = out["choices"][0]
            raw_text = _message_content_from_choice(choice)
            normalized = normalize_model_output(
                raw_text, tools, tool_calling_requested, job_id
            )
            result = {
                "text": normalized["content"],
                "finish_reason": normalized["finish_reason"],
                "usage": out.get("usage", {}),
            }
            if normalized["tool_calls"]:
                result["tool_calls"] = normalized["tool_calls"]
        else:
            out = llm(prompt=job["prompt"], **gen_kwargs)
            choice = out["choices"][0]
            text = choice["text"]
            finish_reason = choice.get("finish_reason", "stop")
            result = {
                "text": text,
                "finish_reason": finish_reason,
                "usage": out.get("usage", {}),
            }
        _emit({"type": "done", "job_id": job_id, "result": result})
        return

    completion_tokens = 0
    if kind == "chat":
        gen = llm.create_chat_completion(stream=True, **chat_kwargs)
        for chunk in gen:
            choice = chunk["choices"][0]
            delta = choice.get("delta", {}) or {}
            text = delta.get("content", "") or ""
            finish_reason = choice.get("finish_reason")
            if text:
                completion_tokens += 1
            if text or finish_reason:
                _emit(
                    {
                        "type": "token",
                        "job_id": job_id,
                        "delta": text,
                        "finish_reason": finish_reason,
                    }
                )
    else:
        gen = llm(prompt=job["prompt"], stream=True, **gen_kwargs)
        for chunk in gen:
            choice = chunk["choices"][0]
            text = choice.get("text", "") or ""
            finish_reason = choice.get("finish_reason")
            if text:
                completion_tokens += 1
            if text or finish_reason:
                _emit(
                    {
                        "type": "token",
                        "job_id": job_id,
                        "delta": text,
                        "finish_reason": finish_reason,
                    }
                )

    logger.debug(
        "job %s finished streaming, completion_tokens=%d", job_id, completion_tokens
    )

    _emit(
        {
            "type": "done",
            "job_id": job_id,
            "result": {"usage": {"completion_tokens": completion_tokens}},
        }
    )


def _validate_chat_format(chat_format) -> None:
    """Fail loudly, at load time, if chat_format names a handler that
    llama-cpp-python doesn't actually have registered -- rather than
    letting Llama(...) raise an opaque
    LlamaChatCompletionHandlerNotFoundException deep in a subprocess, or
    (worse) silently mis-templating if some future llama-cpp-python
    version ever treats an unknown name as a no-op instead of raising.

    chat_format=None is always valid: it means "let llama-cpp-python use
    the GGUF's own tokenizer.chat_template", which is the default and
    correct choice for most modern instruct-tuned GGUFs (including
    Qwen3-Coder).
    """
    if chat_format is None:
        return
    try:
        from llama_cpp.llama_chat_format import LlamaChatCompletionHandlerRegistry
    except Exception:
        # Older/newer llama-cpp-python versions may not expose this
        # registry at this import path -- don't block startup over a
        # best-effort sanity check.
        return
    try:
        LlamaChatCompletionHandlerRegistry().get_chat_completion_handler_by_name(chat_format)
    except Exception as e:
        raise RuntimeError(
            f"chat_format={chat_format!r} is not a registered llama-cpp-python "
            f"chat format. Leave chat_format unset (None) to use the GGUF's "
            f"own tokenizer.chat_template instead, which is almost always "
            f"the correct choice. Original error: {e}"
        ) from e


def main() -> None:
    load_req = _read_line()
    if not load_req or load_req.get("type") != "load":
        _emit(
            {
                "type": "load_error",
                "error": "expected a 'load' message as the first line",
            }
        )
        return

    model_path = load_req["model_path"]
    n_ctx = load_req["n_ctx"]
    n_batch = load_req.get("n_batch", 512)
    n_threads = load_req.get("n_threads") or (os.cpu_count() or 4)
    n_gpu_layers = load_req.get("n_gpu_layers", -1)
    tensor_split = load_req.get("tensor_split")
    # Must be set at load time -- llama.cpp builds a different compute
    # graph/pooling head for embedding output. A model loaded with
    # embedding=False can still run chat/completion jobs fine, but any
    # "embeddings" job against it will fail with a clear error from
    # run_embeddings_job() above rather than silently misbehaving.
    embedding = bool(load_req.get("embedding", False))
    # Which chat template llama-cpp-python uses to render messages (and,
    # for some formats, tool definitions) into the model's expected
    # prompt shape. Default is None, NOT a model-family shorthand like
    # "qwen" -- llama-cpp-python's chat_format is looked up in a fixed
    # registry of pre-registered handlers (chatml, llama-2, gemma,
    # functionary-v1/v2, chatml-function-calling, llava-1-5, ...);
    # "qwen" was never one of them, and passing it raises
    # LlamaChatCompletionHandlerNotFoundException at load time. Leaving
    # this None lets llama-cpp-python fall through to the GGUF's own
    # embedded tokenizer.chat_template, which is what actually encodes
    # Qwen3-Coder's real tool-calling prompt format. _validate_chat_format()
    # below fails loudly instead of silently mis-templating if an
    # invalid name is ever passed in again.
    chat_format = load_req.get("chat_format")
    try:
        _validate_chat_format(chat_format)
    except Exception as e:
        _emit({"type": "load_error", "error": str(e)})
        return

    try:
        from llama_cpp import Llama
    except Exception as e:
        _emit({"type": "load_error", "error": f"could not import llama_cpp: {e}"})
        return

    # The n_ctx we're handed here was validated once by the parent's
    # startup probe, but that validation can go stale by the time this
    # (freshly spawned, separate) process actually tries to allocate its
    # own llama_context: VRAM fragments, other Kaggle processes claim
    # memory, or the compute-buffer allocation is simply right on the
    # edge (see "sched_reserve: compute buffer allocation failed,
    # retrying without pipeline parallelism" in worker logs -- that retry
    # already tells you the probe barely fit). Rather than treating a
    # single failed attempt at the parent's cached n_ctx as fatal, retry
    # a few times with a smaller n_ctx, same as the parent's own
    # load_startup_model() OOM-shrink loop.
    min_ctx = load_req.get("min_ctx", 256)
    shrink_factor = load_req.get("oom_shrink_factor", 0.75)
    max_retries = load_req.get("max_load_retries", 3)

    attempts = 0
    last_error = None
    llm = None
    cur_ctx = n_ctx
    while True:
        attempts += 1
        try:
            kwargs = dict(
                model_path=model_path,
                n_ctx=cur_ctx,
                n_batch=n_batch,
                n_threads=n_threads,
                n_gpu_layers=n_gpu_layers,
                embedding=embedding,
                chat_format=chat_format,
                verbose=True,
            )
            logger.debug(
                "Loading llama.cpp with config:\n%s",
                json.dumps(
                    {
                        "model_path": model_path,
                        "n_ctx": cur_ctx,
                        "n_batch": n_batch,
                        "n_threads": n_threads,
                        "n_gpu_layers": n_gpu_layers,
                        "tensor_split": tensor_split,
                        "embedding": embedding,
                        "chat_format": chat_format,
                        "verbose": True,
                    },
                    indent=2,
                ),
            )

            if tensor_split:
                llm = Llama(tensor_split=tensor_split, **kwargs)
            else:
                llm = Llama(**kwargs)
            break
        except Exception as e:
            last_error = f"{e}\n{traceback.format_exc()}"
            if attempts >= max_retries + 1 or cur_ctx <= min_ctx:
                _emit(
                    {
                        "type": "load_error",
                        "error": f"model load failed in runner after {attempts} attempt(s) "
                        f"(last n_ctx={cur_ctx}): {last_error}",
                    }
                )
                return
            new_ctx = max(min_ctx, int(cur_ctx * shrink_factor))
            logger.warning(
                "load failed at n_ctx=%d (attempt %d/%d); retrying at n_ctx=%d",
                cur_ctx, attempts, max_retries + 1, new_ctx,
            )
            cur_ctx = new_ctx

    if cur_ctx != n_ctx:
        # Tell the parent what we actually ended up loading with, so its
        # dashboard/state (MODELS.n_ctx) doesn't keep reporting a context
        # size that no longer matches what's actually loaded -- otherwise
        # the next respawn will just repeat this same failed attempt.
        _emit({"type": "loaded", "n_ctx": cur_ctx})
    else:
        _emit({"type": "loaded"})

    # Main job loop: block waiting for the next job, run it, emit results,
    # repeat. Exits cleanly on EOF (parent closed stdin, e.g. during a
    # graceful shutdown) or gets torn down instantly by SIGTERM/SIGKILL at
    # any point (including mid-job) when the parent needs to cancel.
    while True:
        req = _read_line()
        if not req:
            return  # EOF: parent closed the pipe, nothing more to do
        if req.get("type") != "job":
            continue
        job_id = req.get("job_id", "")
        job = req.get("job", {})
        logger.info(
            "job %s: received by runner subprocess (kind=%s, stream=%s, tools=%s)",
            job_id, job.get("kind"), job.get("stream"), bool(job.get("tools")),
        )
        try:
            run_job(llm, job, job_id)
        except Exception as e:
            _emit(
                {
                    "type": "error",
                    "job_id": job_id,
                    "error": f"{e}\n{traceback.format_exc()}",
                }
            )


if __name__ == "__main__":
    main()