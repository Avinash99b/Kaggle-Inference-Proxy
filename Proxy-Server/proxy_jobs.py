"""
proxy_jobs.py
================================================================================
Job dataclass, OpenAI response formatters, stream chunking, SSE stream generators,
and request parameter parsing utilities.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Request

from proxy_config import (
    CONFIG,
    _coerce_ms,
    _estimate_chat_prompt_tokens,
    _estimate_tokens_from_chars,
    logger,
    log_proxy_request,
    openai_error,
)


# --------------------------------------------------------------------------- #
# Job dataclass
# --------------------------------------------------------------------------- #

class ClientDisconnected(Exception):
    """The OpenAI client went away before the worker returned a result.

    Raised (via ``job.error``) by the return-path liveness watcher so the
    request handler can answer with 499 instead of logging a bogus 5xx for a
    client-caused abort.
    """


async def _is_client_disconnected(request: Any) -> bool:
    """True when the ASGI server says this request's client is gone.

    Works on every server version because ``receive()`` reports
    ``http.disconnect`` once the connection is known to be gone -- unlike
    relying on ``StreamingResponse`` tearing the generator down, which only
    happens when the server advertises ASGI spec < 2.4.
    """
    if request is None:
        return False
    try:
        return bool(await request.is_disconnected())
    except Exception as e:                                   # pragma: no cover
        logger.debug("is_disconnected() check failed: %s", e)
        return False


@dataclass
class Job:
    id: str
    kind: str                                  # "chat", "completions", "embeddings", "systemone"
    payload: dict                              # normalized job payload sent to worker
    worker_id: Optional[str] = None            # which worker this job was routed to
    created_at: float = field(default_factory=time.time)
    timeout: float = 300.0
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    result: Optional[dict] = None
    error: Optional[Exception] = None
    delivered: bool = False
    delivered_at: Optional[float] = None
    last_activity_at: Optional[float] = None   # refreshed on every streamed token
    retries: int = 0
    stream: bool = False
    stream_queue: Optional[asyncio.Queue] = None  # only set for true (WS) streaming jobs
    stream_done_event: asyncio.Event = field(default_factory=asyncio.Event)
    sentinel_tasks: Set[asyncio.Task] = field(default_factory=set)
    cancel_requested: bool = False             # True once we've asked the worker to abort this job
    # Time-to-first-token (ms) as measured by the inference worker and reported
    # back to the proxy. Stashed here the moment the worker's final frame
    # arrives so the streaming generator can log it even if the generator is
    # resumed before job.result is assigned.
    client_ttft_ms: Optional[float] = None
    # Time-to-first-token (ms) as measured by the proxy, recorded once the first
    # token has been streamed (for the live per-worker diagnostics view).
    proxy_ttft_ms: Optional[float] = None

    # -- Return-path liveness -------------------------------------------- #
    abandoned: bool = False
    liveness_task: Optional[asyncio.Task] = None
    stream_response_active: bool = False
    # Which detector noticed the client was gone (diagnostics): "stream_poll",
    # "liveness_poll", "generator_cancelled", "generator_closed",
    # "write_failed", "stalled_stream", "stream_queue_overflow", ...
    client_disconnect_detected_by: Optional[str] = None

    # -- Stream diagnostics, for the dashboard's per-worker detail dialog - #
    stream_ping_sent_count: int = 0
    stream_ping_ok_count: int = 0
    stream_ping_failed_count: int = 0
    last_ping_sent_at: Optional[float] = None
    last_ping_ok_at: Optional[float] = None
    last_ping_failed_at: Optional[float] = None
    generator_exit_at: Optional[float] = None
    last_is_disconnected_check_at: Optional[float] = None
    last_is_disconnected_result: Optional[bool] = None
    last_client_write_at: Optional[float] = None

    def cancel_sentinels(self) -> None:
        """Cancel any in-flight background sentinel enqueue tasks for this job."""
        for t in list(self.sentinel_tasks):
            if not t.done():
                t.cancel()
        self.sentinel_tasks.clear()

    def diagnostic_snapshot(self) -> dict:
        """Everything the dashboard's per-worker detail dialog shows about
        this job's stream-receiver / disconnect-detection state. Purely
        informational -- read-only view onto the fields above."""
        now = time.time()

        def age(ts: Optional[float]) -> Optional[float]:
            return round(now - ts, 1) if ts is not None else None

        return {
            "job_id": self.id,
            "kind": self.kind,
            "stream": self.stream,
            "created_at": self.created_at,
            "age_seconds": age(self.created_at),
            "delivered": self.delivered,
            "delivered_at": self.delivered_at,
            "delivered_age_seconds": age(self.delivered_at),
            "last_activity_at": self.last_activity_at,
            "last_activity_age_seconds": age(self.last_activity_at),
            "client_ttft_ms": self.client_ttft_ms,
            "proxy_ttft_ms": self.proxy_ttft_ms,
            "done": self.done_event.is_set(),
            "abandoned": self.abandoned,
            "cancel_requested": self.cancel_requested,
            "stream_response_active": self.stream_response_active,
            "client_disconnect_detected_by": self.client_disconnect_detected_by,
            "stream_ping_sent_count": self.stream_ping_sent_count,
            "stream_ping_ok_count": self.stream_ping_ok_count,
            "stream_ping_failed_count": self.stream_ping_failed_count,
            "last_ping_sent_at": self.last_ping_sent_at,
            "last_ping_sent_age_seconds": age(self.last_ping_sent_at),
            "last_ping_ok_at": self.last_ping_ok_at,
            "last_ping_ok_age_seconds": age(self.last_ping_ok_at),
            "last_ping_failed_at": self.last_ping_failed_at,
            "generator_exit_at": self.generator_exit_at,
            "generator_exit_age_seconds": age(self.generator_exit_at),
            "last_client_write_at": self.last_client_write_at,
            "last_client_write_age_seconds": age(self.last_client_write_at),
            "last_is_disconnected_check_at": self.last_is_disconnected_check_at,
            "last_is_disconnected_check_age_seconds": age(self.last_is_disconnected_check_at),
            "last_is_disconnected_result": self.last_is_disconnected_result,
        }


# --------------------------------------------------------------------------- #
# OpenAI Response Formatting Helpers
# --------------------------------------------------------------------------- #

def format_chat_completion(job_id: str, model: str, result: dict) -> dict:
    tool_calls = result.get("tool_calls")
    reasoning = result.get("reasoning_content")
    # If the backend produced ONLY reasoning (no content, no tool calls) we must
    # not silently report an empty assistant message: surface the reasoning
    # trace as content so the client always sees the generated text.
    content = result.get("text", "")
    if not content and not tool_calls and reasoning:
        content = reasoning
    msg = {"role": "assistant", "content": None if tool_calls else content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{job_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": result.get("finish_reason", "stop"),
        }],
        "usage": result.get("usage", {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0
        }),
    }


def format_text_completion(job_id: str, model: str, result: dict) -> dict:
    return {
        "id": f"cmpl-{job_id}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "text": result.get("text", ""),
            "logprobs": None,
            "finish_reason": result.get("finish_reason", "stop"),
        }],
        "usage": result.get("usage", {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0
        }),
    }


def format_embeddings_response(model: str, result: dict) -> dict:
    """Build an OpenAI-compatible /v1/embeddings response from a worker result."""
    vectors = result.get("embeddings")
    if vectors is None:
        single = result.get("embedding")
        vectors = [single] if single is not None else []
    data = [
        {"object": "embedding", "index": i, "embedding": vec}
        for i, vec in enumerate(vectors)
    ]
    usage = result.get("usage") or {
        "prompt_tokens": result.get("prompt_tokens", 0),
        "total_tokens": result.get("total_tokens", result.get("prompt_tokens", 0)),
    }
    return {
        "object": "list",
        "data": data,
        "model": model,
        "usage": usage,
    }


def format_systemone_response(model: str, result: dict) -> dict:
    """Build a System One (/v1/systemone) response from a worker result.

    The worker wraps the raw backend JSON as ``{"systemone": <backend_json>}``.
    We faithfully pass that JSON through with ``model`` forced to the requested
    alias. When the wrapper is absent the result itself is treated as the
    backend JSON and reduced to the canonical ``model``/``answers``/``usage``
    shape. Never raises on odd shapes.
    """
    if not isinstance(result, dict):
        result = {}
    raw = result.get("systemone")
    if not isinstance(raw, dict):
        # No wrapper: fall back to the canonical answer/usage shape.
        answers = result.get("answers")
        usage = result.get("usage")
        return {
            "model": model,
            "answers": answers if isinstance(answers, dict) else {},
            "usage": usage if isinstance(usage, dict) else {},
        }
    out = dict(raw)
    out["model"] = model
    return out


async def fake_sse_stream(final_chunk_builder):
    """Used only when the winning worker is on the long-poll fallback transport."""
    payload = final_chunk_builder()
    yield f"data: {json.dumps(payload)}\n\n"
    yield "data: [DONE]\n\n"


def to_stream_chat_chunk(job_id: str, model: str, result: dict) -> dict:
    tool_calls = result.get("tool_calls")
    reasoning = result.get("reasoning_content")
    content = result.get("text", "")
    if not content and not tool_calls and reasoning:
        content = reasoning
    delta = {"role": "assistant", "content": None if tool_calls else content}
    if reasoning:
        delta["reasoning_content"] = reasoning
    if tool_calls:
        delta["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{job_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": result.get("finish_reason", "stop"),
        }],
    }


def to_stream_text_chunk(job_id: str, model: str, result: dict) -> dict:
    return {
        "id": f"cmpl-{job_id}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "text": result.get("text", ""),
            "logprobs": None,
            "finish_reason": result.get("finish_reason", "stop"),
        }],
    }


# --------------------------------------------------------------------------- #
# True token streaming generator
# --------------------------------------------------------------------------- #

def _worker_ttft_ms(job: Job) -> Optional[float]:
    """Worker-reported time-to-first-token (ms) for a job, or ``None``.

    Prefers the dedicated ``client_ttft_ms`` field (assigned the instant the
    worker's terminal frame is handled, before the stream generator resumes) and
    falls back to the ``ttft_ms`` key of the worker's returned result, so the
    measurement survives whichever path stored it first. The value is run
    through the same sanitiser as the log store, so a bogus (negative/NaN/Inf/
    non-numeric) reported value can never be returned here.
    """
    value = job.client_ttft_ms
    if value is None and isinstance(job.result, dict):
        value = job.result.get("ttft_ms")
    return _coerce_ms(value)


def _as_token_count(value: Any) -> int:
    """Coerce a usage token count to a non-negative int (0 for anything else)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


def _estimated_prompt_tokens(kind: str, request_body: Any) -> int:
    """Rough prompt-token estimate from the request body (never negative)."""
    if not isinstance(request_body, dict):
        return 0
    if kind == "chat":
        messages = request_body.get("messages")
        if isinstance(messages, list):
            return _estimate_chat_prompt_tokens(
                messages, tools=request_body.get("tools"),
                tool_choice=request_body.get("tool_choice"))
        return 0
    if kind == "completion":
        prompt = request_body.get("prompt")
        if isinstance(prompt, str):
            return _estimate_tokens_from_chars(prompt)
        if isinstance(prompt, list):
            return sum(_estimate_tokens_from_chars(item)
                       for item in prompt if isinstance(item, str))
    return 0


def result_text_for_usage(result: Any) -> str:
    """Concatenate the generated text/reasoning of a worker result.

    Used only for estimating token counts, never for what is returned to a
    client. Tool calls are handled separately by ``tool_calls_text_for_usage``.
    """
    if not isinstance(result, dict):
        return ""
    return (result.get("text") or "") + (result.get("reasoning_content") or "")


def _tool_calls_json(tool_calls: Any) -> str:
    """Serialise tool calls for token estimation; "" when there are none."""
    if not tool_calls:
        return ""
    try:
        return json.dumps(tool_calls)
    except (TypeError, ValueError):
        return ""


def tool_calls_text_for_usage(result: Any) -> str:
    """Serialised tool calls of a worker result (for token estimation).

    A tool-call response has ``content: null`` and no text at all, so without
    this it would be estimated as 0 output tokens.
    """
    if not isinstance(result, dict):
        return ""
    return _tool_calls_json(result.get("tool_calls"))


def resolve_usage(kind: str, request_body: Optional[dict], text: str,
                  reported: Optional[dict] = None,
                  fallback: Optional[dict] = None,
                  produced_tokens: Optional[int] = None,
                  tool_calls_text: Optional[str] = None) -> Tuple[dict, bool]:
    """Resolve the token usage to record for a finished request.

    Returns ``(usage, estimated)``. ``estimated`` is True when at least one field
    had to be guessed from text length (as opposed to reported by the backend or
    counted exactly from the stream) — the caller records it so an estimate is
    never mistaken for real telemetry.

    llama-server only emits a ``usage`` object for a *streamed* response when it
    was explicitly asked to (``stream_options.include_usage``), so a completed
    stream that clearly produced text was previously logged as ``0/0/0`` tokens.
    Resolution order, per field:

      1. ``reported``  -- usage the backend actually sent (stream chunks).
      2. ``fallback``  -- usage the worker reported with the final result (it
                          counts streamed deltas, so the completion count is
                          exact for text even without include_usage).
      3. a count        -- the number of generated deltas this proxy observed
                          (one delta == one token for text/reasoning).
      4. an estimate   -- prompt tokens from the request body, completion tokens
                          from the serialised tool calls or the produced text,
                          so the logged usage is never misleadingly zero.
    """
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    for candidate in (reported, fallback):
        if not isinstance(candidate, dict):
            continue
        if not prompt_tokens:
            prompt_tokens = _as_token_count(candidate.get("prompt_tokens"))
        if not completion_tokens:
            completion_tokens = _as_token_count(candidate.get("completion_tokens"))
        if not total_tokens:
            total_tokens = _as_token_count(candidate.get("total_tokens"))

    estimated = False
    if not prompt_tokens:
        prompt_tokens = _estimated_prompt_tokens(kind, request_body or {})
        estimated = estimated or prompt_tokens > 0

    # Only the backend's own usage is authoritative for completion tokens. The
    # worker's counted fallback (and this proxy's delta count) miss tool-call
    # output — a tool-call frame is a JSON fragment, not a token — so size that
    # share from the serialised payload instead of trusting it as complete.
    reported_completion = (_as_token_count(reported.get("completion_tokens"))
                           if isinstance(reported, dict) else 0)
    tool_tokens = _estimate_tokens_from_chars(tool_calls_text or "")
    if not reported_completion:
        counted = _as_token_count(produced_tokens)
        base = completion_tokens or counted          # worker count, else ours
        if tool_tokens:
            base += tool_tokens
        if base:
            completion_tokens = base
            # A tool-call share, or a purely text-length guess, is an estimate.
            estimated = estimated or tool_tokens > 0 or counted == 0
        else:
            completion_tokens = _estimate_tokens_from_chars(text or "")
            estimated = estimated or completion_tokens > 0

    # total_tokens must never understate prompt + completion: the dashboard
    # renders it directly, and a total smaller than its parts is nonsense.
    if not total_tokens or total_tokens < prompt_tokens + completion_tokens:
        total_tokens = prompt_tokens + completion_tokens

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }, estimated


def finalize_usage(kind: str, request_body: Optional[dict], text: str,
                   reported: Optional[dict] = None,
                   fallback: Optional[dict] = None,
                   produced_tokens: Optional[int] = None,
                   tool_calls_text: Optional[str] = None) -> dict:
    """Usage-only wrapper around :func:`resolve_usage` (drops the flag)."""
    return resolve_usage(
        kind, request_body, text,
        reported=reported, fallback=fallback,
        produced_tokens=produced_tokens, tool_calls_text=tool_calls_text,
    )[0]


async def real_stream_generator(job: Job, model: str, kind: str, request: Request,
                                 worker: Any, registry: Optional[Any] = None,
                                 request_body: Optional[dict] = None,
                                 request_t0: Optional[float] = None):
    """True token-by-token SSE stream for jobs delivered over a worker's WebSocket.

    ``request_t0`` is the ``time.perf_counter()`` captured when the client
    request first arrived; when supplied, the proxy-observed time-to-first-token
    (``ttft_ms``) is measured from there so it includes routing/queue/transport
    overhead instead of only the time spent reading the worker's stream.
    """
    role_sent = False
    last_finish_reason = None
    # Set whenever the client is gone: Starlette tears this generator down with
    # GeneratorExit *or* (uvicorn advertises ASGI spec 2.3, so StreamingResponse's
    # listen_for_disconnect path applies) by cancelling it, which arrives as
    # asyncio.CancelledError. Both mean "stop working on this request".
    client_gone = False
    had_fatal_write_error = False
    saw_content = False
    saw_tool_calls = False
    saw_reasoning = False
    # Accumulators used to emit exactly one inference-log entry when the stream
    # ends (streaming requests would otherwise be invisible to the log store).
    t0 = time.perf_counter()
    # Single clock origin for this request: the moment the client request
    # arrived at the proxy when known, else the moment this generator started.
    # BOTH ttft_ms and duration_ms are measured from here, so duration can never
    # be logged as smaller than ttft (routing/queue/parse time is included in
    # both).
    origin_t0 = request_t0 if request_t0 is not None else t0
    # Proxy-observed prefill: set once, on the first real generated token
    # (content / reasoning / tool calls) that this stream carries.
    proxy_ttft_ms: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls_accum: List[Any] = []
    last_usage: Optional[dict] = None
    # Number of generated tokens this stream actually carried (one SSE delta ==
    # one token), used as an exact completion-token fallback when the backend
    # never sent a usage object.
    streamed_token_count = 0
    error_emitted = False
    # Terminal/usage chunks are deferred until the stream completes so an empty
    # backend completion can be reported as an explicit error instead of a
    # normal empty stop with a finish_reason.
    pending_chunks: List[dict] = []
    ping_interval = CONFIG.get("stream_ping_interval_seconds", 1.0)
    # How often to ask the ASGI request whether the client is still connected.
    # Not tied to the keepalive cadence: on ASGI spec >= 2.4 servers this poll
    # is the only thing that notices a vanished client.
    disconnect_poll_interval = max(
        0.2, float(CONFIG.get("client_disconnect_check_interval_seconds", 1.0) or 1.0))
    last_ping_at = time.time()
    _PING_DUE = object()

    job.stream_response_active = True
    if job.liveness_task is not None and not job.liveness_task.done():
        job.liveness_task.cancel()

    async def abandon(reason: str) -> None:
        if job.done_event.is_set():
            return
        job.abandoned = True
        logger.info("No live return path for job %s (%s); marking abandoned and "
                    "halting on worker '%s'.", job.id, reason, worker.worker_id)
        if registry is not None:
            await registry.cancel_job_on_worker(worker, job, f"no return path: {reason}")
        else:
            if not job.cancel_requested:
                await worker.request_cancel(job.id, f"no return path: {reason}")
        worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
        job.error = ClientDisconnected(f"client disconnected: {reason}")
        job.done_event.set()
        job.cancel_sentinels()

    try:
        next_disconnect_poll_at = time.time() + disconnect_poll_interval
        while True:
            # Stop producing as soon as we know the response is dead: the
            # liveness watcher / stalled-stream watchdog mark the job abandoned
            # and push sentinels to wake us, and writing to a gone client is
            # wasted work at best.
            if job.abandoned:
                break
            # Ask the request whether the client is still connected. This is the
            # ONLY detector on servers advertising ASGI spec >= 2.4 (uvicorn
            # >= 0.30): Starlette's StreamingResponse then skips
            # listen_for_disconnect and waits for send() to raise OSError -- but
            # uvicorn's send() silently returns once the client is gone, so
            # nothing else would ever stop this generator and the worker would
            # generate to its token cap. Checked on every iteration (throttled):
            # a runaway generation keeps this loop busy, so an idle-only check
            # would never get a chance to run.
            now = time.time()
            if now >= next_disconnect_poll_at:
                next_disconnect_poll_at = now + disconnect_poll_interval
                if await _is_client_disconnected(request):
                    client_gone = True
                    job.client_disconnect_detected_by = "stream_poll"
                    logger.info(
                        "Client disconnected (polled) while streaming job %s on worker "
                        "'%s'; halting the worker's inference.",
                        job.id, getattr(worker, "worker_id", "?"))
                    await abandon("client disconnected")
                    break
            try:
                item = job.stream_queue.get_nowait()
            except asyncio.QueueEmpty:
                if job.stream_done_event.is_set():
                    break
                wait_budget = max(0.01, min(
                    ping_interval - (time.time() - last_ping_at),
                    disconnect_poll_interval))
                try:
                    item = await asyncio.wait_for(job.stream_queue.get(), timeout=wait_budget)
                except asyncio.TimeoutError:
                    if job.stream_done_event.is_set() and job.stream_queue.empty():
                        break
                    item = _PING_DUE

            if item is _PING_DUE:
                if (time.time() - last_ping_at) < ping_interval:
                    # Woken early only to poll disconnect during prompt processing;
                    # keepalive ping is not due yet.
                    continue
                if job.last_activity_at is not None:
                    stalled_for = time.time() - job.last_activity_at
                else:
                    stalled_for = time.time() - (job.delivered_at or job.created_at)
                if stalled_for > job.timeout:
                    err = openai_error(
                        "Timed out waiting for streamed tokens from the worker.",
                        "server_error")
                    yield f"data: {json.dumps(err)}\n\n"
                    error_emitted = True
                    if registry is not None:
                        await registry.cancel_job_on_worker(worker, job, "stream token timeout")
                    else:
                        if not job.cancel_requested:
                            await worker.request_cancel(job.id, "stream token timeout")
                    break
                job.stream_ping_sent_count += 1
                job.last_ping_sent_at = time.time()
                try:
                    yield ": ping\n\n"
                    last_ping_at = time.time()
                    job.last_ping_ok_at = last_ping_at
                    job.last_client_write_at = last_ping_at
                    job.stream_ping_ok_count += 1
                except Exception:
                    job.last_ping_failed_at = time.time()
                    job.stream_ping_failed_count += 1
                    had_fatal_write_error = True
                    await abandon("keepalive write failed")
                    raise
                continue

            if item is None:
                break

            if "error" in item:
                err = openai_error(f"Worker streaming error: {item['error']}", "server_error")
                yield f"data: {json.dumps(err)}\n\n"
                error_emitted = True
                break

            delta_text = item.get("delta", "") or ""
            finish_reason = item.get("finish_reason")
            reasoning = item.get("reasoning_content")
            item_usage = item.get("usage")
            # First generated token (content, reasoning, or tool calls) marks the
            # end of prefill. Metadata-only frames (role, usage, finish) and empty
            # tool-call lists do not.
            if proxy_ttft_ms is None and (delta_text or reasoning or item.get("tool_calls")):
                proxy_ttft_ms = (time.perf_counter() - origin_t0) * 1000.0
                job.proxy_ttft_ms = proxy_ttft_ms
            if finish_reason is not None:
                last_finish_reason = finish_reason
            if item_usage is not None:
                last_usage = item_usage
            if delta_text:
                saw_content = True
                content_parts.append(delta_text)
            if reasoning:
                saw_reasoning = True
                reasoning_parts.append(reasoning)
            if delta_text or reasoning:
                streamed_token_count += 1

            if kind == "chat":
                if not role_sent:
                    role_chunk = {
                        "id": f"chatcmpl-{job.id}", "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    pending_chunks.append(role_chunk)
                delta_obj = {"content": delta_text} if delta_text else {}
                item_tool_calls = item.get("tool_calls")
                # Presence with an empty list/None is NOT a tool call; only
                # actual tool-call payloads count as generated output.
                if item_tool_calls:
                    delta_obj["tool_calls"] = item_tool_calls
                    saw_tool_calls = True
                    if isinstance(item_tool_calls, list):
                        tool_calls_accum.extend(item_tool_calls)
                    elif item_tool_calls is not None:
                        tool_calls_accum.append(item_tool_calls)
                if reasoning:
                    delta_obj["reasoning_content"] = reasoning

                # A terminal event (finish_reason or usage) with no delta payload
                # is held back until the stream completes; it is only emitted if
                # the backend actually produced content/tool_calls/reasoning.
                is_terminal = (finish_reason is not None) or (
                    item_usage is not None and not delta_obj)
                if is_terminal and not delta_obj:
                    if item_usage is not None:
                        pending_chunks.append({
                            "id": f"chatcmpl-{job.id}", "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model,
                            "choices": [], "usage": item_usage,
                        })
                    if finish_reason is not None:
                        pending_chunks.append({
                            "id": f"chatcmpl-{job.id}", "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        })
                    continue

                chunk = {
                    "id": f"chatcmpl-{job.id}", "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": finish_reason}],
                }
                if item_usage is not None:
                    chunk["usage"] = item_usage
            else:
                is_terminal = finish_reason is not None
                if is_terminal and not delta_text:
                    if item_usage is not None:
                        pending_chunks.append({
                            "id": f"cmpl-{job.id}", "object": "text_completion",
                            "created": int(time.time()), "model": model,
                            "choices": [], "usage": item_usage,
                        })
                    pending_chunks.append({
                        "id": f"cmpl-{job.id}", "object": "text_completion",
                        "created": int(time.time()), "model": model,
                        "choices": [{"index": 0, "text": "", "logprobs": None,
                                     "finish_reason": finish_reason}],
                    })
                    continue
                chunk = {
                    "id": f"cmpl-{job.id}", "object": "text_completion",
                    "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "text": delta_text, "logprobs": None,
                                 "finish_reason": finish_reason}],
                }
                if item_usage is not None:
                    chunk["usage"] = item_usage

            try:
                if pending_chunks:
                    for buffered in pending_chunks:
                        yield f"data: {json.dumps(buffered)}\n\n"
                    pending_chunks = []
                    role_sent = True
                yield f"data: {json.dumps(chunk)}\n\n"
                now = time.time()
                job.last_client_write_at = now
                last_ping_at = now
            except Exception:
                had_fatal_write_error = True
                job.client_disconnect_detected_by = (
                    job.client_disconnect_detected_by or "write_failed")
                await abandon("content write failed")
                raise
    except asyncio.CancelledError:
        # The client disconnected and this stack tears the generator down by
        # cancelling it (Starlette's listen_for_disconnect cancel scope, used
        # when the server advertises ASGI spec < 2.4). Without this branch the
        # request would keep generating on the worker until it finished on its
        # own. Schedule the cancel (a fresh asyncio task survives the cancel
        # scope that is unwinding us) and stop: no further writes, and never
        # yield while unwinding a cancellation.
        client_gone = True
        job.client_disconnect_detected_by = job.client_disconnect_detected_by or "generator_cancelled"
        job.generator_exit_at = time.time()
        if not job.done_event.is_set():
            _abandon_task = asyncio.create_task(abandon("client disconnected"))
            _abandon_task.add_done_callback(
                lambda task: task.exception() if not task.cancelled() else None)
        raise
    except GeneratorExit:
        client_gone = True
        job.client_disconnect_detected_by = job.client_disconnect_detected_by or "generator_closed"
        job.generator_exit_at = time.time()
        if not job.done_event.is_set():
            _abandon_task = asyncio.create_task(abandon("generator closed"))
            _abandon_task.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)
        raise
    finally:
        if job.liveness_task is not None and not job.liveness_task.done():
            job.liveness_task.cancel()
        job.cancel_sentinels()
        # Nothing may be written back once the client is gone -- and yielding
        # while a cancellation unwinds would swallow it. `job.abandoned` covers
        # an abort decided elsewhere (liveness watcher / stalled-stream
        # watchdog), which also means the response never completed.
        client_gone = client_gone or had_fatal_write_error or job.abandoned
        if not client_gone:
            if not saw_content and not saw_tool_calls and not saw_reasoning:
                # A backend completion that produced nothing is a failure, not a
                # useful empty success. This is exactly the GPT-OSS/OpenCode
                # symptom (role chunk + empty stop, content null): surface an
                # explicit OpenAI-compatible stream error rather than a normal
                # empty stop. Never fabricate content.
                logger.warning(
                    "[proxy] Job %s (%s) finished with no content, tool_calls, or "
                    "reasoning from worker '%s' (finish_reason=%s); emitting an "
                    "error instead of an empty success.",
                    job.id, kind, getattr(worker, "worker_id", "?"),
                    last_finish_reason or "stop")
                err = openai_error(
                    "The model returned no content, tool calls, or reasoning. "
                    "This usually indicates a backend/parser failure or an "
                    "unsupported request shape.",
                    "server_error",
                    code="empty_backend_output")
                yield f"data: {json.dumps(err)}\n\n"
                error_emitted = True
            else:
                # Real output was produced: flush the deferred terminal/usage
                # chunks, then synthesise a terminal chunk if the backend never
                # sent one.
                for buffered in pending_chunks:
                    yield f"data: {json.dumps(buffered)}\n\n"
                pending_chunks = []
                if last_finish_reason is None:
                    final_finish = "tool_calls" if getattr(job, "tool_calls", None) else "stop"
                    if kind == "chat":
                        final_chunk = {
                            "id": f"chatcmpl-{job.id}", "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                        }
                    else:
                        final_chunk = {
                            "id": f"cmpl-{job.id}", "object": "text_completion",
                            "created": int(time.time()), "model": model,
                            "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": final_finish}],
                        }
                    yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        # Emit exactly one inference-log entry for this streamed request, on
        # every exit path (normal completion, backend error, timeout, or early
        # client disconnect). This makes streaming requests visible to the log
        # store just like non-streaming ones.
        try:
            _endpoint = ("/v1/chat/completions" if kind == "chat"
                         else "/v1/completions")
            _text = "".join(content_parts)
            _reasoning_text = "".join(reasoning_parts)
            _tool_calls_for_log = tool_calls_accum or None
            # Never log a fully-zero usage for a response that produced output:
            # prefer real reported numbers, then the worker's own count, then an
            # estimate (see resolve_usage). The second element flags whether any
            # field had to be guessed so the log never presents a guess as
            # backend telemetry.
            _usage, _usage_estimated = resolve_usage(
                kind, request_body or {}, _text + _reasoning_text,
                reported=last_usage,
                fallback=(job.result.get("usage")
                          if isinstance(job.result, dict) else None),
                produced_tokens=streamed_token_count,
                tool_calls_text=_tool_calls_json(_tool_calls_for_log),
            )
            if kind == "chat":
                _tool_calls = tool_calls_accum or None
                _reasoning = "".join(reasoning_parts) or None
                _message = {
                    "role": "assistant",
                    "content": None if _tool_calls else (_text or None),
                }
                if _reasoning:
                    _message["reasoning_content"] = _reasoning
                if _tool_calls:
                    _message["tool_calls"] = _tool_calls
                _assembled = {
                    "id": f"chatcmpl-{job.id}",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": _message,
                        "finish_reason": last_finish_reason or "stop",
                    }],
                    "usage": _usage,
                }
            else:
                _assembled = {
                    "id": f"cmpl-{job.id}",
                    "object": "text_completion",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "text": _text,
                        "finish_reason": last_finish_reason or "stop",
                    }],
                    "usage": _usage,
                }
            log_proxy_request(
                _endpoint, "POST", request_body or {}, _assembled,
                # A client that disconnected mid-stream is a 499 (client closed
                # request), never a completed 200 or a server-side 5xx.
                500 if error_emitted else (499 if client_gone else 200),
                getattr(worker, "worker_id", None),
                stream=True,
                duration_ms=(time.perf_counter() - origin_t0) * 1000.0,
                ttft_ms=proxy_ttft_ms,
                client_ttft_ms=_worker_ttft_ms(job),
                usage_estimated=_usage_estimated,
            )
            # One compact summary line per streamed request, including whether
            # the client was ever seen to go away and by which detector. This is
            # what makes a runaway generation (client stopped, worker kept
            # producing) obvious in the logs.
            logger.info(
                "[proxy] Streamed job %s on worker '%s': %d token(s) in %.1fs, "
                "client_gone=%s%s",
                job.id, getattr(worker, "worker_id", "?"), streamed_token_count,
                time.perf_counter() - origin_t0, client_gone,
                (f" (detected by {job.client_disconnect_detected_by})"
                 if client_gone else ""))
        except Exception as e:
            logger.warning(
                "[proxy] Failed to log streamed request for job %s: %s", job.id, e)


# --------------------------------------------------------------------------- #
# Request Parameter Parsing Helpers
# --------------------------------------------------------------------------- #

def extract_tool_call_fields(body: dict) -> dict:
    fields = {}
    for key in ("tools", "tool_choice", "parallel_tool_calls"):
        if key in body:
            fields[key] = body[key]
    return fields


def normalize_generation_params(body: dict) -> dict:
    max_tokens = None
    for key in ("max_tokens", "max_completion_tokens", "max_new_tokens", "max_output_tokens"):
        if key in body:
            value = body.get(key)
            if value is not None:
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    value = None
                if value is not None and value <= 0:
                    value = None
            max_tokens = value
            break

    reasoning_effort = str(body.get("reasoning_effort", "none")).lower().strip()
    if reasoning_effort in ("none", "disabled", "off", "false"):
        reasoning_effort = "none"
        enable_thinking = False
    elif reasoning_effort == "low":
        enable_thinking = True
        if max_tokens is None:
            max_tokens = 1024
    elif reasoning_effort == "medium":
        enable_thinking = True
        if max_tokens is None:
            max_tokens = 4096
    elif reasoning_effort in ("high", "on", "true", "enabled"):
        reasoning_effort = "high"
        enable_thinking = True
    else:
        reasoning_effort = "none"
        enable_thinking = False

    res = {
        "temperature": body.get("temperature", 0.8),
        "top_p": body.get("top_p", 0.95),
        "max_tokens": max_tokens,
        "stop": body.get("stop"),
        "presence_penalty": body.get("presence_penalty", 0.0),
        "frequency_penalty": body.get("frequency_penalty", 0.0),
        "seed": body.get("seed"),
        "reasoning_effort": reasoning_effort,
        "enable_thinking": enable_thinking,
    }
    # Preserve stream_options (include_usage) end-to-end so the worker can ask
    # llama-server for a usage chunk and honor it per request.
    stream_options = body.get("stream_options")
    if isinstance(stream_options, dict):
        res["stream_options"] = stream_options
    if "tools" in body:
        res["tools"] = body["tools"]
    if "tool_choice" in body:
        res["tool_choice"] = body["tool_choice"]
    return res


def affinity_worker_id(request: Request) -> Optional[str]:
    header = CONFIG["routing"].get("affinity_header", "X-Worker-Id")
    value = (
        request.headers.get(header)
        or request.headers.get("x-worker-id")
        or request.headers.get("X-Worker-Id")
    )
    if not value:
        return None
    value = value.strip()
    return value or None


_VALID_CONTENT_BLOCK_TYPES = {"text", "image_url", "input_audio", "file"}


def validate_chat_messages(messages: Any) -> Optional[str]:
    """Shape-check `messages` for the standard OpenAI multimodal content form."""
    if not isinstance(messages, list) or not messages:
        return "'messages' must be a non-empty array."
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return f"messages[{i}] must be an object."
        if "role" not in msg:
            return f"messages[{i}] is missing 'role'."
        content = msg.get("content")
        if content is None:
            continue
        if isinstance(content, str):
            continue
        if isinstance(content, list):
            for j, block in enumerate(content):
                if not isinstance(block, dict) or "type" not in block:
                    return f"messages[{i}].content[{j}] must be an object with a 'type'."
                block_type = block["type"]
                if block_type == "image_url":
                    image_url = block.get("image_url")
                    url = image_url.get("url") if isinstance(image_url, dict) else None
                    if not url:
                        return (f"messages[{i}].content[{j}] is an image_url block "
                                f"missing image_url.url.")
            continue
        return f"messages[{i}].content must be a string or an array of content blocks."
    return None


def extract_conversation_id(request: Request, body: dict) -> Optional[str]:
    cid = (
        body.get("conversation_id")
        or body.get("session_id")
        or body.get("user")
        or request.headers.get("x-conversation-id")
        or request.headers.get("x-session-id")
    )
    return str(cid).strip() if cid else None
