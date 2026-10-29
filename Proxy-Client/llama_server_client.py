"""
llama_server_client.py
================================================================================
Thin HTTP client that forwards worker jobs to the local ``llama-server``
backend and translates its responses into the worker's existing wire format.

Responsibilities:
  * Map each job kind to the correct localhost path:
      - chat       -> POST /v1/chat/completions
      - completion -> POST /v1/completions
      - embeddings -> POST /v1/embeddings
      - systemone  -> POST /v1/systemone
  * Preserve backend error bodies distinctly (so the proxy can surface the
    real status/detail instead of a generic inference_error).
  * Non-streaming responses are mapped to the current worker result shape
    (``text``, ``tool_calls``, ``finish_reason``, ``usage`` /
    ``embeddings``).
  * Streaming responses are parsed as real SSE framing incrementally (a
    response may split a ``data:`` line across chunk boundaries) and emitted
    as the existing ``stream_chunk`` / ``stream_done``-compatible callbacks.
  * Tool-call deltas, backend ``usage`` (including usage-only chunks) and
    reasoning deltas (``reasoning_content``/``reasoning`` for thinking models
    such as GPT-OSS/DeepSeek) are carried through end-to-end.
  * A single active request at a time; ``cancel()`` closes the underlying
    HTTP response which aborts the in-flight generation.
"""

from __future__ import annotations

import codecs
import collections
import json
import logging
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

logger = logging.getLogger("worker.llama_server_client")


class BackendError(RuntimeError):
    """A non-2xx response from llama-server, preserving status and body."""

    def __init__(self, status_code: int, body_text: str, url: str):
        self.status_code = status_code
        self.body_text = body_text
        self.url = url
        super().__init__(self._format())

    def _format(self) -> str:
        detail = self.body_text.strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    detail = err.get("message") or detail
                elif isinstance(err, str):
                    detail = err
        except Exception:
            pass
        return f"backend_error: HTTP {self.status_code}: {detail[:800]}"


class BackendCancelled(RuntimeError):
    """The in-flight backend request was aborted locally.

    ``cancel()`` aborts a request by closing its socket, which makes the reader
    thread fail with a low-level urllib3 error such as::

        AttributeError: 'NoneType' object has no attribute 'read'

    (the response object was released while its body was still being read).
    Raising this instead lets callers treat that as an intentional cancellation
    rather than a crash, and keeps the traceback out of the worker logs.
    """


class BackendConnectionLost(RuntimeError):
    """The response body could not be read to the end without a cancellation.

    Covers a llama-server crash/restart or a dropped loopback connection
    mid-stream, replacing raw urllib3 internals with something actionable.
    """


class _ActiveRequest:
    """Per-request flag shared between the reader thread and ``cancel()``.

    Held per request (not as a client attribute) so a cancellation can never be
    mis-attributed to a later request that reused the same client.
    """

    __slots__ = ("cancelled",)

    def __init__(self) -> None:
        self.cancelled = False


# --------------------------------------------------------------------------- #
# Job -> backend request translation
# --------------------------------------------------------------------------- #

def _clean_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Copy generation params and drop worker-only keys the backend rejects."""
    out = dict(params or {})
    # These are proxy/worker internal hints, not OpenAI/llama-server fields.
    out.pop("enable_thinking", None)
    # max_tokens=None means unlimited in our contract; omit it so the backend
    # generates until EOS/context limit rather than defaulting to a small cap.
    if out.get("max_tokens") is None:
        out.pop("max_tokens", None)
    return out


def build_chat_body(payload: Dict[str, Any]) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "messages": payload.get("messages", []),
        "stream": bool(payload.get("stream", False)),
    }
    params = _clean_params(payload.get("params") or {})
    body.update(params)
    # Preserve structured tool-calling controls if present at top level.
    for key in ("tools", "tool_choice", "parallel_tool_calls"):
        if payload.get(key) is not None:
            body[key] = payload[key]
    # Preserve stream_options (e.g. {"include_usage": true}) end-to-end: the
    # normalized params carry it, but also accept a top-level copy so a caller
    # that bypasses normalize_generation_params still has it forwarded.
    if "stream_options" not in body and payload.get("stream_options") is not None:
        body["stream_options"] = payload["stream_options"]
    return body


# Delta keys under which reasoning/thinking models expose hidden reasoning in
# an OpenAI-compatible stream. llama.cpp's GPT-OSS/DeepSeek parsers emit
# ``reasoning_content``; some backends use ``reasoning``.
_REASONING_DELTA_KEYS = ("reasoning_content", "reasoning")


def extract_reasoning_delta(delta: Dict[str, Any]) -> Optional[str]:
    """Return a reasoning delta from a message/delta object, if present."""
    if not isinstance(delta, dict):
        return None
    for key in _REASONING_DELTA_KEYS:
        value = delta.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _timing_token_count(value: Any) -> Optional[int]:
    """Coerce a llama.cpp timing count to a non-negative int, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def usage_from_timings(timings: Any) -> Optional[Dict[str, int]]:
    """Derive an OpenAI ``usage`` object from llama.cpp's ``timings`` block.

    llama.cpp reports exact ``prompt_n`` / ``predicted_n`` counts there. A
    streamed response only carries ``usage`` when the backend was asked to
    include it, so this is often the only exact token count the worker can give
    the proxy (which otherwise has to estimate).
    """
    if not isinstance(timings, dict):
        return None
    prompt_tokens = _timing_token_count(timings.get("prompt_n"))
    completion_tokens = _timing_token_count(timings.get("predicted_n"))
    if not prompt_tokens and not completion_tokens:
        return None
    prompt_tokens = prompt_tokens or 0
    completion_tokens = completion_tokens or 0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def build_completion_body(payload: Dict[str, Any]) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "prompt": payload.get("prompt", ""),
        "stream": bool(payload.get("stream", False)),
    }
    body.update(_clean_params(payload.get("params") or {}))
    return body


def build_embeddings_body(payload: Dict[str, Any]) -> Dict[str, Any]:
    body: Dict[str, Any] = {"input": payload.get("input", [])}
    if payload.get("encoding_format") is not None:
        body["encoding_format"] = payload["encoding_format"]
    if payload.get("dimensions") is not None:
        body["dimensions"] = payload["dimensions"]
    return body


def build_systemone_body(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a "systemone" job into llama-server's /v1/systemone body.

    The proxy's ``model`` alias is NOT the backend's model id, so it is omitted;
    ``images``/``files`` are forwarded only when present. Systemone (decision
    models) has no streaming form, so no ``stream`` field is added.
    """
    body: Dict[str, Any] = {
        "state": payload.get("state"),
        "questions": payload.get("questions"),
    }
    if payload.get("images") is not None:
        body["images"] = payload["images"]
    if payload.get("files") is not None:
        body["files"] = payload["files"]
    return body


def backend_path_for_kind(kind: str) -> str:
    if kind == "chat":
        return "/v1/chat/completions"
    if kind == "embeddings":
        return "/v1/embeddings"
    if kind == "systemone":
        return "/v1/systemone"
    return "/v1/completions"


# --------------------------------------------------------------------------- #
# Response normalization
# --------------------------------------------------------------------------- #

def _extract_tool_calls(message: Dict[str, Any]) -> Optional[List[dict]]:
    tool_calls = message.get("tool_calls")
    if not tool_calls:
        return None
    return tool_calls


def normalize_completion_response(kind: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Map a non-streaming backend response to the worker result shape."""
    choices = data.get("choices") or []
    usage = data.get("usage") or {}

    if kind == "systemone":
        # Decision-model response is passed through raw; the proxy formatter
        # owns the final response shape.
        return {"systemone": data}

    if kind == "embeddings":
        vectors = []
        for item in data.get("data", []) or []:
            if isinstance(item, dict) and "embedding" in item:
                vectors.append(item["embedding"])
        result: Dict[str, Any] = {"embeddings": vectors}
        if usage:
            result["usage"] = usage
        elif "prompt_tokens" in data:
            result["usage"] = {
                "prompt_tokens": data.get("prompt_tokens", 0),
                "total_tokens": data.get("total_tokens", data.get("prompt_tokens", 0)),
            }
        return result

    text = ""
    reasoning = ""
    tool_calls: Optional[List[dict]] = None
    finish_reason = "stop"
    if choices:
        choice = choices[0]
        finish_reason = choice.get("finish_reason") or "stop"
        if kind == "chat":
            message = choice.get("message") or {}
            text = message.get("content") or ""
            reasoning = extract_reasoning_delta(message) or ""
            tool_calls = _extract_tool_calls(message)
        else:
            text = choice.get("text") or ""

    result = {"text": text, "finish_reason": finish_reason, "usage": usage}
    if not usage:
        # Fall back to llama.cpp's exact prompt/predicted counts so the proxy
        # never logs 0/0/0 tokens for a response that clearly has text.
        derived = usage_from_timings(data.get("timings"))
        if derived:
            result["usage"] = derived
    if reasoning:
        result["reasoning_content"] = reasoning
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


# --------------------------------------------------------------------------- #
# SSE parsing
# --------------------------------------------------------------------------- #

class SSEParser:
    """Incremental Server-Sent Events parser.

    Feed raw byte/text chunks; get back complete event ``data`` strings. This
    handles ``data:`` lines split across network chunk boundaries and ignores
    comment/keepalive lines, exactly as the SSE spec requires.
    """

    def __init__(self):
        self._buffer = ""
        self._data_lines: List[str] = []

    def feed(self, chunk: str) -> List[str]:
        if not chunk:
            return []
        self._buffer += chunk
        if "\n" not in self._buffer:
            return []
        lines = self._buffer.split("\n")
        self._buffer = lines.pop()
        events: List[str] = []
        for line in lines:
            if line.endswith("\r"):
                line = line[:-1]
            if not line:
                if self._data_lines:
                    if len(self._data_lines) == 1:
                        events.append(self._data_lines[0])
                    else:
                        events.append("\n".join(self._data_lines))
                    self._data_lines = []
                continue
            if line.startswith(":"):
                continue  # comment / keepalive
            if line.startswith("data:"):
                value = line[5:]
                if value.startswith(" "):
                    value = value[1:]
                self._data_lines.append(value)
        return events

    def close(self) -> List[str]:
        events: List[str] = []
        if self._buffer:
            line = self._buffer
            if line.endswith("\r"):
                line = line[:-1]
            if line.startswith("data:"):
                value = line[5:]
                if value.startswith(" "):
                    value = value[1:]
                self._data_lines.append(value)
            self._buffer = ""
        if self._data_lines:
            if len(self._data_lines) == 1:
                events.append(self._data_lines[0])
            else:
                events.append("\n".join(self._data_lines))
            self._data_lines = []
        return events


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #

class LlamaServerClient:
    """HTTP client bound to one running llama-server base URL.

    Only one request may be active at a time. The active response is tracked
    so ``cancel()`` can abort it by closing the socket.
    """

    # How many "cancelled before it was issued" job ids to remember.
    _PENDING_CANCEL_MAX = 128

    def __init__(self, base_url: str, request_timeout: Optional[float] = None,
                 stream_include_usage: bool = False):
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout
        # Whether to ask llama-server to emit a usage object in streaming mode
        # via ``stream_options``. Off by default: some builds reject unknown
        # request fields, and usage is still captured when the backend sends
        # it unprompted.
        self.stream_include_usage = bool(stream_include_usage)
        self._active_response = None
        # Cancellation state for the request whose response is active; see
        # _ActiveRequest. Cleared when that request finishes.
        self._active_cancel_state: Optional[_ActiveRequest] = None
        # Which job owns the backend right now, and the ids of jobs whose cancel
        # arrived before their request was issued. Both exist so a cancellation
        # can only ever abort the request it was meant for -- never the next one.
        self._active_job_id: Optional[str] = None
        self._pending_cancel_job_ids: "collections.OrderedDict[str, None]" = \
            collections.OrderedDict()
        self._session = requests.Session() if requests is not None else None

    # -- request plumbing --------------------------------------------------
    def _timeout(self) -> Any:
        if self.request_timeout is None:
            return (30, None)  # connect timeout, no read timeout (streaming)
        return (30, self.request_timeout)

    def _post(self, path: str, body: dict, stream: bool):
        if self._session is None:
            raise RuntimeError("requests is not available")
        url = f"{self.base_url}{path}"
        logger.debug("POST %s (stream=%s)", url, stream)
        resp = self._session.post(url, json=body, stream=stream, timeout=self._timeout())
        if resp.status_code >= 400:
            text = ""
            try:
                text = resp.text
            except Exception:
                pass
            # Do not leak the rejected response's socket.
            try:
                resp.close()
            except Exception:
                pass
            raise BackendError(resp.status_code, text, url)
        return resp

    def close(self) -> None:
        """Close the session, aborting any in-flight request.

        Teardown (kill-all, reload, shutdown) closes the session out from under a
        streaming reader, so the active request is flagged as cancelled first —
        otherwise that abort would be reported as a backend connection loss.
        """
        state = self._active_cancel_state
        if state is not None:
            state.cancelled = True
        # Teardown aborts whatever is on the wire; any intent aimed at a job that
        # has not started yet is moot.
        self._pending_cancel_job_ids.clear()
        resp = self._active_response
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                pass

    # -- cancellation ------------------------------------------------------
    def _classify_read_failure(self, state: _ActiveRequest,
                               exc: BaseException) -> BaseException:
        """Turn a low-level body-read failure into something meaningful.

        A locally cancelled request has its socket closed underneath the reader,
        so urllib3 fails with an unhelpful ``'NoneType' object has no attribute
        'read'``. Anything else that interrupts the body is a genuine loss of the
        backend connection.
        """
        if state.cancelled:
            return BackendCancelled("backend request cancelled")
        if isinstance(exc, BackendCancelled):
            # Already a cancellation: never downgrade it to a connection loss.
            return exc
        return BackendConnectionLost(
            f"backend connection lost before the response was fully read "
            f"({self.base_url}): {type(exc).__name__}: {exc}")

    def cancel(self, job_id: Optional[str] = None) -> bool:
        """Abort the active HTTP response, if any. Returns True if aborted.

        The in-flight request is flagged as cancelled *before* the socket is
        closed, so its reader thread can tell an intentional abort apart from a
        real backend failure instead of logging a confusing urllib3 traceback.

        ``job_id`` scopes the abort to one job:

        * matching the in-flight request -> abort it;
        * arriving before that job's request was issued -> remembered for that
          job, so the request aborts the moment it is issued (or is never
          issued at all);
        * belonging to some other job -> does nothing to the request currently on
          the wire (a late cancel must never kill the *next* generation).
        """
        if job_id is not None and self._active_job_id is not None \
                and self._active_job_id != job_id:
            self._remember_pending_cancel(job_id)
            logger.info("Cancel for job %s does not match active job %s; "
                        "not aborting the active request.", job_id, self._active_job_id)
            return False

        state = self._active_cancel_state
        if state is not None:
            state.cancelled = True
        resp = self._active_response
        if resp is None:
            if job_id is not None:
                # No request on the wire yet: remember the intent for this job so
                # a request for it that is issued later aborts at once.
                self._remember_pending_cancel(job_id)
            return False
        try:
            resp.close()
            raw = getattr(resp, "raw", None)
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
            return True
        except Exception as e:
            logger.warning("Error closing active backend response: %s", e)
            return False
        finally:
            if self._active_response is resp:
                self._active_response = None

    # -- job-scoped request bookkeeping -------------------------------------
    def _remember_pending_cancel(self, job_id: str) -> None:
        """Record a cancel for a job whose request has not been issued yet.

        Bounded: job ids are never reused, and a stale intent is harmless (it can
        only match the job it names), but an unbounded set fed by a misbehaving
        peer must not grow the worker's memory.
        """
        self._pending_cancel_job_ids[job_id] = None
        self._pending_cancel_job_ids.move_to_end(job_id)
        while len(self._pending_cancel_job_ids) > self._PENDING_CANCEL_MAX:
            self._pending_cancel_job_ids.popitem(last=False)

    def _begin_request(self, job_id: Optional[str]) -> bool:
        """Claim the backend for ``job_id``.

        Returns True when this job was already cancelled, so the request must not
        be issued at all.
        """
        self._active_job_id = job_id
        if job_id is None or job_id not in self._pending_cancel_job_ids:
            return False
        del self._pending_cancel_job_ids[job_id]
        logger.info("Job %s was cancelled before its backend request was "
                    "issued; not starting it.", job_id)
        return True

    def _finish_request(self, resp, state: "_ActiveRequest",
                        job_id: Optional[str] = None) -> None:
        """Release the backend: clear this request's state and close it.

        Only the fields that still belong to *this* request are cleared: a job
        that finishes while a newer one is already on the wire (two executor
        threads can overlap) must not hand its job id or states over to it.
        """
        if self._active_response is resp:
            self._active_response = None
        if self._active_cancel_state is state:
            self._active_cancel_state = None
        if self._active_job_id == job_id:
            self._active_job_id = None
        try:
            resp.close()
        except Exception:
            pass

    def _abort_if_cancelled_early(self, job_id: Optional[str],
                                  state: "_ActiveRequest", resp) -> None:
        """Abort a request whose cancel landed while it was being issued."""
        if job_id is None or job_id not in self._pending_cancel_job_ids:
            return
        del self._pending_cancel_job_ids[job_id]
        state.cancelled = True
        try:
            resp.close()
        except Exception:
            pass
        raise BackendCancelled("backend request cancelled before it produced output")

    # -- non-streaming -----------------------------------------------------
    def run_job(self, payload: Dict[str, Any], job_id: Optional[str] = None) -> Dict[str, Any]:
        kind = payload.get("kind", "chat")
        path = backend_path_for_kind(kind)
        if kind == "chat":
            body = build_chat_body(payload)
        elif kind == "embeddings":
            body = build_embeddings_body(payload)
        elif kind == "systemone":
            body = build_systemone_body(payload)
        else:
            body = build_completion_body(payload)
        # Embeddings and systemone (decision models) have no streaming form; do
        # not inject a stream field the backend does not expect.
        if kind not in ("embeddings", "systemone"):
            body["stream"] = False
        if self._begin_request(job_id):
            self._active_job_id = None
            raise BackendCancelled("backend request cancelled before issue")
        resp = self._post(path, body, stream=False)
        state = _ActiveRequest()
        self._active_response = resp
        self._active_cancel_state = state
        try:
            self._abort_if_cancelled_early(job_id, state, resp)
            data = resp.json()
        except Exception as exc:
            raise self._classify_read_failure(state, exc) from exc
        finally:
            self._finish_request(resp, state, job_id)
        return normalize_completion_response(kind, data)

    # -- streaming ---------------------------------------------------------
    def run_job_streaming(
        self,
        payload: Dict[str, Any],
        on_chunk: Callable[[Optional[str], Optional[str], Optional[List[dict]], Optional[dict], Optional[str]], None],
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stream a chat/completion job.

        ``on_chunk(delta_text, finish_reason, tool_calls, usage, reasoning)`` is
        invoked for each parsed SSE event that carries meaningful content. A
        usage-only event (``choices`` empty, ``usage`` present) is also emitted
        so the proxy can forward usage in a final chunk. Returns the final
        result dict in the worker shape (``text``, ``tool_calls``,
        ``finish_reason``, ``usage``, and ``reasoning_content`` when the backend
        emitted reasoning).

        The returned result also carries ``ttft_ms``: the time from issuing the
        backend request to the first generated token (content, reasoning, or
        tool calls). This is the inference client's own prefill measurement; the
        worker reports it to the proxy so the proxy can log it next to its own.
        """
        kind = payload.get("kind", "chat")
        if kind == "embeddings":
            raise RuntimeError("embeddings jobs do not support streaming")
        if kind == "systemone":
            raise RuntimeError("systemone jobs do not support streaming")
        path = backend_path_for_kind(kind)
        body = build_chat_body(payload) if kind == "chat" else build_completion_body(payload)
        body["stream"] = True
        # Ask llama-server for usage in the final streamed chunk when the
        # worker config requests it; never clobber a per-request
        # stream_options (honor include_usage end-to-end).
        if self.stream_include_usage and "stream_options" not in body:
            body["stream_options"] = {"include_usage": True}

        request_started_at = time.perf_counter()
        if self._begin_request(job_id):
            self._active_job_id = None
            raise BackendCancelled("backend request cancelled before issue")
        resp = self._post(path, body, stream=True)
        state = _ActiveRequest()
        self._active_response = resp
        self._active_cancel_state = state

        parser = SSEParser()
        accumulated_text: List[str] = []
        accumulated_reasoning: List[str] = []
        accumulated_tool_calls: List[dict] = []
        finish_reason: Optional[str] = None
        usage: Optional[dict] = None
        timings: Optional[dict] = None
        ttft_ms: Optional[float] = None
        got_done = False

        def _handle_event(event: dict) -> None:
            nonlocal usage, finish_reason, ttft_ms, timings
            if isinstance(event.get("timings"), dict):
                # llama.cpp puts its exact prompt/predicted counts here (usually
                # on the final chunk); keep the latest one seen.
                timings = event["timings"]
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]

            choices = event.get("choices") or []
            if not choices:
                # Usage-only chunk (stream_options.include_usage final frame):
                # forward it so the proxy can emit usage even with no choices.
                if isinstance(event.get("usage"), dict):
                    on_chunk(None, None, None, event.get("usage"), None)
                return
            choice = choices[0]
            event_finish = choice.get("finish_reason")
            if event_finish is not None:
                finish_reason = event_finish

            delta_text = None
            reasoning_delta = None
            tool_calls = None
            delta = choice.get("delta")
            if delta is None and kind == "completion":
                delta_text = choice.get("text")
            elif isinstance(delta, dict):
                delta_text = delta.get("content")
                reasoning_delta = extract_reasoning_delta(delta)
                tool_calls = delta.get("tool_calls")

            # First generated token ends prefill: record the client-side TTFT
            # once (metadata-only frames such as the initial role delta do not
            # count as a token).
            if ttft_ms is None and (delta_text or reasoning_delta or tool_calls):
                ttft_ms = (time.perf_counter() - request_started_at) * 1000.0

            if delta_text:
                accumulated_text.append(delta_text)
            if reasoning_delta:
                accumulated_reasoning.append(reasoning_delta)
            if tool_calls:
                _merge_tool_call_deltas(accumulated_tool_calls, tool_calls, finalize=False)
            if delta_text or reasoning_delta or tool_calls or event_finish is not None:
                on_chunk(delta_text, event_finish, tool_calls,
                         event.get("usage"), reasoning_delta)

        try:
            self._abort_if_cancelled_early(job_id, state, resp)
            for chunk in _iter_chunks(resp):
                # Deterministic mid-stream abort: cancel() also closes the
                # response, but checking the flag means a cancel already applied
                # by the reader loop is never missed between chunks.
                if state.cancelled:
                    raise BackendCancelled("backend request cancelled")
                for data in parser.feed(chunk):
                    if data.strip() == "[DONE]":
                        got_done = True
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        logger.debug("Skipping non-JSON SSE data: %r", data[:200])
                        continue
                    _handle_event(event)
                if got_done:
                    break
            # Flush any trailing partial event.
            for data in parser.close():
                if data.strip() == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                _handle_event(event)
        except Exception as exc:
            # A cancelled request (or a backend that went away) closes/releases
            # the socket underneath this read loop; report what actually
            # happened instead of the raw urllib3 internals.
            raise self._classify_read_failure(state, exc) from exc
        finally:
            self._finish_request(resp, state, job_id)

        result: Dict[str, Any] = {
            "text": "".join(accumulated_text),
            "finish_reason": finish_reason or ("tool_calls" if accumulated_tool_calls else "stop"),
        }
        if ttft_ms is not None:
            result["ttft_ms"] = round(ttft_ms, 3)
        if accumulated_reasoning:
            result["reasoning_content"] = "".join(accumulated_reasoning)
        if accumulated_tool_calls:
            _finalize_tool_calls(accumulated_tool_calls)
            result["tool_calls"] = accumulated_tool_calls
        if not usage:
            # No usage object came from the backend (it only streams one when
            # asked): derive the exact counts from llama.cpp's timings if it
            # reported them, so the proxy can log real numbers.
            usage = usage_from_timings(timings)
        if usage:
            result["usage"] = usage
        return result


def _iter_chunks(resp) -> Iterator[str]:
    """Iterate text chunks from a streaming response with minimal allocation.

    Bypasses `resp.iter_lines()` double line splitting when raw chunk streaming
    via `iter_content()` is available, decoding utf-8 incrementally with an
    incremental decoder so multi-byte characters (CJK, emojis) that straddle
    chunk boundaries are preserved without replacement/corruption. Falls
    back to line-based streaming if the response only provides `iter_lines()`.
    """
    if hasattr(resp, "iter_content") and callable(resp.iter_content):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for chunk in resp.iter_content(chunk_size=1024):
            if not chunk:
                continue
            if isinstance(chunk, bytes):
                text = decoder.decode(chunk, final=False)
                if text:
                    yield text
            else:
                yield chunk
        trailing = decoder.decode(b"", final=True)
        if trailing:
            yield trailing
        return

    if hasattr(resp, "iter_lines") and callable(resp.iter_lines):
        for raw_line in resp.iter_lines(decode_unicode=False):
            if raw_line is None:
                continue
            if isinstance(raw_line, bytes):
                yield raw_line.decode("utf-8", "replace") + "\n"
            else:
                yield raw_line + "\n"


def _finalize_tool_calls(accumulated: List[dict]) -> None:
    for item in accumulated:
        fn = item.get("function")
        if isinstance(fn, dict) and "_chunks" in fn:
            fn["arguments"] = "".join(fn.pop("_chunks"))


def _merge_tool_call_deltas(accumulated: List[dict], deltas: List[dict], finalize: bool = True) -> None:
    """Merge OpenAI-style incremental tool_call deltas into full tool calls.

    Each delta carries an ``index`` identifying which tool call it belongs to;
    ``function.arguments`` arrives as fragments that must be concatenated.
    """
    for delta in deltas:
        if not isinstance(delta, dict):
            continue
        # ``index`` may be missing OR explicitly null in some backends. A
        # null/invalid index means "continue the current tool call", so fall
        # back to the last accumulated entry (or 0 if none yet), never crash.
        raw_idx = delta.get("index")
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0:
            idx = max(0, len(accumulated) - 1)
        else:
            idx = raw_idx
        while len(accumulated) <= idx:
            accumulated.append({"id": None, "type": "function",
                                "function": {"name": "", "arguments": ""}})
        target = accumulated[idx]
        if delta.get("id"):
            target["id"] = delta["id"]
        if delta.get("type"):
            target["type"] = delta["type"]
        fn = delta.get("function") or {}
        if fn.get("name"):
            target["function"]["name"] = fn["name"]
        if fn.get("arguments"):
            fn_dict = target["function"]
            chunks = fn_dict.setdefault("_chunks", [])
            chunks.append(fn["arguments"])
    if finalize:
        _finalize_tool_calls(accumulated)