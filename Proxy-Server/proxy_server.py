"""
proxy_server_multi.py
================================================================================
Public-facing, OpenAI-compatible API proxy — MULTI-WORKER ROUTER.

This is the multi-inference-server evolution of proxy_server.py. Instead of
tracking a single active worker, this process can accept connections from
many Kaggle-hosted inference workers simultaneously (one model loaded per
worker), and routes each incoming client request to whichever connected
worker is:

    1. Actually serving the requested model
    2. Least busy right now (fewest in-flight jobs, lowest GPU utilization)
    3. Most recently heard from (tie-break), then round-robin as a final
       deterministic tie-break

Clients only ever see a normal, stateless OpenAI-compatible API:

    GET  /v1/models
    POST /v1/chat/completions    (supports multimodal image content blocks)
    POST /v1/completions
    POST /v1/embeddings          (routed to any worker serving the model)
    GET  /health
    GET  /dashboard

max_tokens handling:
    Clients may specify a generation-length cap via max_tokens,
    max_completion_tokens, max_new_tokens, or max_output_tokens (whichever
    their SDK/library uses) -- see normalize_generation_params(). If none
    is given, or it's given as null/0/negative, generation is UNLIMITED:
    the worker generates until it hits EOS, a stop sequence, or its own
    context limit, rather than the proxy silently imposing a default cap.

Multimodal (image) support:
    `messages` content blocks are forwarded to the worker as-is, including
    OpenAI-style {"type": "image_url", "image_url": {"url": "data:..." |
    "https://..."}} blocks. validate_chat_messages() below only checks
    shape (so a malformed request gets a clean 400 instead of a confusing
    worker-side failure) -- it does not fetch, decode, or transform image
    data itself; that's the worker's job, and only workers whose loaded
    model actually supports vision will produce something meaningful from
    it. Non-vision workers will typically either ignore the image blocks
    or error, depending on how the worker/runner is implemented.

Workers connect OUTBOUND to this server (this server never dials into
Kaggle) via one of two transports:

    * WebSocket  (ws://.../worker/ws)   <- preferred, low latency, push-based
    * Long-poll  (POST /worker/register, GET /worker/poll,
                  POST /worker/result, POST /worker/heartbeat,
                  POST /worker/deregister)  <- fallback transport

Unlike the single-worker reference, MANY workers may be connected and
"active" at the same time. Each worker has its own job queue; a job is
routed to exactly one worker's queue based on the scoring function below and
never migrates between workers mid-flight (especially not mid-stream).

CANCELLATION
------------
A job's computed result is only useful if someone is still waiting for it.
The proxy now actively cancels jobs on the worker side (not just locally)
whenever that stops being true:

  * The client disconnects while a request is in flight (checked for both
    streaming and non-streaming requests).
  * A job's request_timeout_seconds elapses without a result (existing
    watchdog behavior), which previously only resolved the job locally with
    an error while the worker kept computing in the background.
  * A worker connection drops mid-job (existing requeue_or_fail behavior)
    and the job is ultimately failed rather than retried.

In each case the proxy now sends `{"type": "cancel", "job_id": ...}` to the
owning worker over its WebSocket (if connected), so the worker can hard-kill
whatever is computing that job instead of letting it run to completion and
block every job queued up behind it. For long-poll workers (no push
channel), a pending cancellation is instead piggybacked onto the next
heartbeat response as `{"cancel_job_id": "..."}`, which the worker polls at
its regular heartbeat interval -- this bounds cancellation latency on that
transport to one heartbeat interval, which is the best a pure
request/response fallback transport can offer; WS remains the transport to
prefer for prompt cancellation.

Config loading:
    Config is normally read from (and, if missing, written to) the JSON file
    at PROXY_CONFIG_PATH (default "proxy_server_config.json"). If the
    PROXY_SERVER_CONFIG environment variable is set, it takes priority over
    the file entirely: its value is expected to be a base64-encoded JSON
    document containing the config (or a partial config to overlay onto the
    defaults), and no file is read or written in that case.

Worker reconnect handling:
    If a worker's connection drops while it still has queued or in-flight
    jobs, the proxy gives it a grace window (worker_reconnect_grace_seconds,
    default 30s) to reconnect (same worker_id, either transport). If the
    worker has not come back online by the time that window elapses, ALL of
    its remaining jobs (queued and in-flight) are cancelled with an error,
    and the worker is removed from the registry entirely.

Run:
    pip install fastapi "uvicorn[standard]" websockets
    python proxy_server_multi.py
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import itertools
import json
import logging
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

CONFIG_PATH = os.environ.get("PROXY_CONFIG_PATH", "proxy_server_config.json")
CONFIG_ENV_VAR = "PROXY_SERVER_CONFIG"

DEFAULT_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "client_api_keys": ["sk-your-api-key-here"],
    "worker_shared_secret": "change-me-worker-secret",
    "max_queue_size_per_worker": 100,
    "request_timeout_seconds": 300,
    "long_poll_timeout_seconds": 40,
    "job_delivery_ack_timeout_seconds": 15,
    "worker_offline_after_seconds": 90,
    "worker_reconnect_grace_seconds": 30,
    "auth_timestamp_skew_seconds": 300,
    "client_disconnect_check_interval_seconds": 1.0,
    "stream_ping_interval_seconds": 1.0,
    # How long a streaming job's SSE generator can go with no successful
    # ping/token write before watchdog_loop treats its driving coroutine
    # as wedged and force-fails the job directly (see watchdog_loop).
    # Deliberately much shorter than request_timeout_seconds -- this
    # catches a stuck writer within seconds/tens-of-seconds, not minutes.
    "stalled_stream_grace_seconds": 15,
    "websocket": {
        "heartbeat_interval_seconds": 20,
        "heartbeat_timeout_seconds": 60,
    },
    "retry": {
        "max_job_retries": 1,
    },
    "routing": {
        "prefer_least_busy_gpu": True,
        "fallback_to_round_robin": True,
        "affinity_header": "X-Worker-Id",
    },
    "logging": {
        "level": "INFO",
        "file": "proxy_server.log",
    },
    "dashboard": {
        "enabled": True,
        "refresh_seconds": 5,
    },
    "cors": {
        "enabled": True,
        "allow_origins": ["*"],
    },
}


def _merge_config(defaults: dict, overlay: dict) -> dict:
    """Deep-merge `overlay` onto `defaults` (one level of nested dicts, which
    is all this config shape uses), without mutating either input."""
    merged = json.loads(json.dumps(defaults))
    merged.update(overlay)
    for k, v in defaults.items():
        if isinstance(v, dict) and isinstance(overlay.get(k), dict):
            merged[k] = {**v, **overlay[k]}
    return merged


def load_config_from_env(var_name: str, defaults: dict) -> Optional[dict]:
    """If `var_name` is set, decode it as base64-encoded JSON and merge it
    onto `defaults`. Returns None if the env var isn't set, so the caller
    can fall back to file-based config. Raises a clear error if the env var
    is set but malformed, rather than silently ignoring it."""
    raw = os.environ.get(var_name)
    if raw is None or raw.strip() == "":
        return None
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as e:
        raise RuntimeError(
            f"Environment variable {var_name} is set but is not valid "
            f"base64: {e}") from e
    try:
        parsed = json.loads(decoded.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise RuntimeError(
            f"Environment variable {var_name} decoded from base64 but is "
            f"not valid JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Environment variable {var_name} must decode to a JSON object, "
            f"got {type(parsed).__name__}.")
    print(f"[proxy_server_multi] Loaded config from ${var_name} "
          f"(base64-encoded JSON env var); ignoring '{CONFIG_PATH}'.")
    return _merge_config(defaults, parsed)


def load_or_create_config(path: str, defaults: dict) -> dict:
    """Load config with the following precedence:

    1. PROXY_SERVER_CONFIG env var (base64-encoded JSON) if set -- no file
       is read or written in this case.
    2. JSON config file at `path`, backfilling any missing keys from
       `defaults` without clobbering user edits.
    3. If neither is present, write out a default config file to `path` and
       use the defaults, same as before.
    """
    from_env = load_config_from_env(CONFIG_ENV_VAR, defaults)
    if from_env is not None:
        return from_env

    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(defaults, f, indent=2)
        print(f"[proxy_server_multi] No config found at '{path}' and "
              f"${CONFIG_ENV_VAR} is not set. A default config has been "
              f"created. Please review/edit it (API keys, secrets, ports) "
              f"before exposing this server publicly.")
        return json.loads(json.dumps(defaults))
    with open(path, "r") as f:
        cfg = json.load(f)
    return _merge_config(defaults, cfg)


CONFIG = load_or_create_config(CONFIG_PATH, DEFAULT_CONFIG)

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

log_level = getattr(logging, CONFIG["logging"].get("level", "INFO").upper(), logging.INFO)
logging.basicConfig(
    level=log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(CONFIG["logging"].get("file", "proxy_server.log")),
    ],
)
logger = logging.getLogger("proxy_server_multi")

# --------------------------------------------------------------------------- #
# Request/Response Logging (last 3 requests with token counts)
# --------------------------------------------------------------------------- #

# Global store for last 3 request/response logs
PROXY_REQUEST_LOGS: deque = deque(maxlen=3)

def log_proxy_request(endpoint: str, method: str, request_body: dict, response_body: dict, status_code: int, worker_id: Optional[str] = None):
    """Log request/response with token counts to the global deque."""
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    if response_body and isinstance(response_body, dict):
        usage = response_body.get("usage", {})
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens", 0) or 0
            completion_tokens = usage.get("completion_tokens", 0) or 0
            total_tokens = usage.get("total_tokens", 0) or (prompt_tokens + completion_tokens)

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "method": method,
        "worker_id": worker_id,
        "status_code": status_code,
        "request": {
            "model": request_body.get("model") if isinstance(request_body, dict) else None,
            "messages": request_body.get("messages") if isinstance(request_body, dict) else None,
            "max_tokens": request_body.get("max_tokens") if isinstance(request_body, dict) else None,
            "stream": request_body.get("stream") if isinstance(request_body, dict) else None,
        },
        "response": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "finish_reason": response_body.get("choices", [{}])[0].get("finish_reason") if isinstance(response_body, dict) and response_body.get("choices") else None,
        }
    }
    PROXY_REQUEST_LOGS.append(log_entry)
    logger.info(f"Request logged: {method} {endpoint} | Tokens: {prompt_tokens}+{completion_tokens}={total_tokens} | Worker: {worker_id}")


def get_proxy_logs() -> List[dict]:
    """Get the last 3 request/response logs (newest first)."""
    return list(reversed(PROXY_REQUEST_LOGS))


# --------------------------------------------------------------------------- #
# Bearer Token Auth (like orchestrator) - uses worker_shared_secret
# --------------------------------------------------------------------------- #

from fastapi.security.utils import get_authorization_scheme_param
from starlette import status

def require_proxy_shared_secret(authorization: Optional[str] = Header(default=None)) -> None:
    """
    FastAPI dependency enforcing `Authorization: Bearer <worker_shared_secret>`
    on dashboard and admin endpoints. Raises 401 on any mismatch, missing header,
    wrong scheme, or if the secret isn't configured.
    """
    configured_secret = CONFIG.get("worker_shared_secret", "")

    if not configured_secret:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")

    scheme, credentials = get_authorization_scheme_param(authorization or "")
    if not authorization or scheme.lower() != "bearer" or not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header; expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not _constant_time_eq(credentials, configured_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )


# --------------------------------------------------------------------------- #
# Auth helpers
# --------------------------------------------------------------------------- #


def check_client_key(authorization: Optional[str]) -> None:
    """Client -> Proxy auth: simple bearer token, like a real OpenAI API key."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail=openai_error(
            "Missing or malformed Authorization header.", "invalid_request_error"))
    token = authorization[len("Bearer "):].strip()
    if token not in CONFIG["client_api_keys"]:
        raise HTTPException(status_code=401, detail=openai_error(
            "Invalid API key.", "invalid_request_error"))


def make_worker_signature(worker_id: str, timestamp: str, secret: str) -> str:
    msg = f"{worker_id}:{timestamp}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


def verify_worker_auth(worker_id: str, timestamp: str, signature: str) -> bool:
    """Worker -> Proxy auth: HMAC over worker_id+timestamp with shared secret,
    with a timestamp freshness check to reduce replay risk."""
    try:
        ts = float(timestamp)
    except (TypeError, ValueError):
        return False
    skew = CONFIG.get("auth_timestamp_skew_seconds", 300)
    if abs(time.time() - ts) > skew:
        return False
    expected = make_worker_signature(worker_id, timestamp, CONFIG["worker_shared_secret"])
    return hmac.compare_digest(expected, signature or "")


def openai_error(message: str, err_type: str = "server_error", code: Optional[str] = None,
                  status: Optional[int] = None) -> dict:
    return {
        "error": {
            "message": message,
            "type": err_type,
            "param": None,
            "code": code,
        }
    }


# --------------------------------------------------------------------------- #
# Job dataclass (unchanged shape from the single-worker reference)
# --------------------------------------------------------------------------- #


@dataclass
class Job:
    id: str
    kind: str                      # "chat", "completions", "embeddings"
    payload: dict                  # normalized job payload sent to worker
    worker_id: Optional[str] = None            # which worker this job was routed to
    created_at: float = field(default_factory=time.time)
    timeout: float = 300.0
    done_event: "asyncio.Event" = field(default_factory=asyncio.Event)
    result: "Optional[dict]" = None
    error: "Optional[Exception]" = None
    delivered: bool = False
    delivered_at: Optional[float] = None
    last_activity_at: Optional[float] = None   # refreshed on every streamed token
    retries: int = 0
    stream: bool = False
    stream_queue: Optional["asyncio.Queue"] = None   # only set for true (WS) streaming jobs
    cancel_requested: bool = False             # True once we've asked the worker to abort this job

    # -- Return-path liveness -------------------------------------------- #
    # abandoned=True means the client that wanted this job's output is
    # confirmed gone (its request.is_disconnected() came back true during
    # our once-a-second liveness check -- see watch_job_liveness() below).
    # Once set, this job must never be handed to a worker: if it's still
    # sitting in worker.queue, the dispatcher discards it on pop instead of
    # delivering it; if it's already delivered/running, the owning worker
    # is told to hard-kill it. This is the single source of truth the
    # dispatcher consults -- there is no other path by which a job with no
    # live return path is allowed to occupy the runner.
    abandoned: bool = False
    liveness_task: "Optional[asyncio.Task]" = None

    # True once real_stream_generator() has actually started being
    # iterated by Starlette's StreamingResponse machinery for this job.
    # From that point on, Starlette's own internal disconnect-listener
    # task owns the request's ASGI receive() channel -- see the long
    # comment in watch_job_liveness() for why watch_job_liveness() MUST
    # NOT call request.is_disconnected() (which itself calls receive())
    # concurrently with that once this is True, on pain of the two
    # consumers racing for the same 'http.disconnect' message and one of
    # them silently losing it.
    stream_response_active: bool = False

    # -- Stream diagnostics, for the dashboard's per-worker detail dialog - #
    # Purely informational; nothing else in the proxy reads these. Updated
    # by real_stream_generator() (the ping_* and generator_exit_at fields)
    # and by watch_job_liveness() (the is_disconnected_* fields) so an
    # operator can see, live, which of the layered disconnect signals (if
    # any) is actually firing for a given in-flight streaming job.
    stream_ping_sent_count: int = 0
    stream_ping_ok_count: int = 0
    stream_ping_failed_count: int = 0
    last_ping_sent_at: Optional[float] = None
    last_ping_ok_at: Optional[float] = None
    last_ping_failed_at: Optional[float] = None
    generator_exit_at: Optional[float] = None
    last_is_disconnected_check_at: Optional[float] = None
    last_is_disconnected_result: Optional[bool] = None

    # True timestamp of the last write that ACTUALLY succeeded against the
    # real client socket -- set on every successful yield out of
    # real_stream_generator(), ping or content alike. This is deliberately
    # separate from last_activity_at (which is refreshed purely by tokens
    # ARRIVING FROM THE WORKER over the WS 'stream_chunk' handler, i.e. is
    # producer-side and says nothing about whether anyone downstream is
    # still receiving them). See watchdog_loop()'s staleness check for why
    # conflating the two lets a dead-consumer/live-producer job run
    # forever undetected.
    last_client_write_at: Optional[float] = None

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
            "done": self.done_event.is_set(),
            "abandoned": self.abandoned,
            "cancel_requested": self.cancel_requested,
            # True once the SSE StreamingResponse actually took over this
            # request's receive() channel (see stream_response_active on
            # the Job dataclass). If this is False for a job the operator
            # expects to be streaming, the stream never actually started
            # (e.g. still queued) -- so "no cancel yet" may just mean
            # "not delivered yet", not a detection failure.
            "stream_response_active": self.stream_response_active,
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
            # Only meaningful while stream_response_active is False (see
            # watch_job_liveness): once the SSE generator takes over, this
            # stops updating on purpose, to avoid racing the generator's
            # own disconnect detection for the same receive() channel.
            "last_is_disconnected_check_at": self.last_is_disconnected_check_at,
            "last_is_disconnected_check_age_seconds": age(self.last_is_disconnected_check_at),
            "last_is_disconnected_result": self.last_is_disconnected_result,
        }


# --------------------------------------------------------------------------- #
# Per-worker state
# --------------------------------------------------------------------------- #


class WorkerState:
    """Tracks one connected inference worker (whichever transport it is
    using) along with its own private job queue."""

    def __init__(self, worker_id: str) -> None:
        self.worker_id: str = worker_id
        self.transport: Optional[str] = None        # "ws" or "poll"
        self.ws: Optional[WebSocket] = None
        self.last_heartbeat: float = 0.0
        self.models: Dict[str, Any] = {}
        self.status: str = "unknown"                 # idle / busy / loading_model / unknown
        self.current_model: Optional[str] = None
        self.in_flight_jobs: int = 0
        self.gpu_stats: dict = {}                     # {"total_mb", "used_mb", "free_mb", "utilization_percent"}
        self.n_ctx: Optional[int] = None               # loaded context size, reported via heartbeat
        self.lock = asyncio.Lock()

        # Per-worker job queue + job map (jobs routed to this worker only).
        self.queue: "asyncio.Queue[str]" = asyncio.Queue(
            maxsize=CONFIG.get("max_queue_size_per_worker", 100))
        self.jobs: Dict[str, Job] = {}

        # Bookkeeping for the WS dispatcher task tied to this connection.
        self.dispatcher_task: Optional["asyncio.Task"] = None

        # Job id the worker should be told to cancel on its next heartbeat
        # response, for workers on the long-poll transport (which has no
        # push channel to deliver a cancel immediately). WS workers instead
        # get an immediate out-of-band "cancel" message -- see
        # request_cancel() below -- and don't use this field.
        self.pending_cancel_job_id: Optional[str] = None

        # Set by /kill-all (see request_kill_all() below) for long-poll
        # workers, which have no push channel: relayed on the worker's next
        # heartbeat/poll response, same pattern as pending_cancel_job_id.
        # WS workers instead get an immediate out-of-band "kill_all"
        # message and don't use this field.
        self.pending_kill_all: bool = False

        # Set by /worker/{id}/set-context (see request_reload_context()
        # below) for long-poll workers, which have no push channel:
        # relayed on the worker's next heartbeat/poll response, same
        # pattern as pending_kill_all. WS workers instead get an
        # immediate out-of-band "reload_model" message and don't use this
        # field.
        self.pending_reload_n_ctx: Optional[int] = None

        # Set the instant we positively learn the worker's connection is
        # gone (WS close, explicit deregister, or heartbeat staleness during
        # a sweep). Used by the reconnect-grace watchdog below to decide
        # when a disconnected worker has been gone too long and should be
        # torn down entirely, rather than left around indefinitely with a
        # dead queue. Cleared (set back to None) the moment the worker
        # successfully re-registers, on either transport.
        self.disconnected_at: Optional[float] = None

    def is_online(self) -> bool:
        if self.last_heartbeat == 0:
            return False
        return (time.time() - self.last_heartbeat) < CONFIG["worker_offline_after_seconds"]

    def touch(self) -> None:
        self.last_heartbeat = time.time()
        self.disconnected_at = None

    def mark_offline(self) -> None:
        """Immediately mark the worker offline instead of waiting for the
        worker_offline_after_seconds grace window to elapse. Used whenever we
        positively know the connection is gone (WS close, explicit
        deregister, or heartbeat staleness during a sweep). Also stamps
        disconnected_at (if not already stamped), which starts the
        reconnect-grace clock consulted by reap_unreconnected_workers()."""
        self.last_heartbeat = 0.0
        self.status = "unknown"
        if self.disconnected_at is None:
            self.disconnected_at = time.time()

    async def request_cancel(self, job_id: str, reason: str) -> None:
        """Ask this worker to hard-kill whatever is running for job_id, right
        now if possible. On WS this is an immediate out-of-band push; on
        long-poll it's queued to ride along with the next heartbeat
        response (see /worker/heartbeat), which bounds latency to one
        heartbeat interval on that transport."""
        job = self.jobs.get(job_id)
        if job is not None:
            job.cancel_requested = True
        if self.transport == "ws" and self.ws is not None:
            try:
                # Shares self.lock with the main recv loop's heartbeat_ack
                # sends and the dispatcher task's job sends (see worker_ws)
                # -- all three run concurrently on the same websocket, and
                # unserialized concurrent send_text() calls can interleave
                # partial frames on the wire, corrupting the connection.
                async with self.lock:
                    await self.ws.send_text(json.dumps({"type": "cancel", "job_id": job_id}))
                logger.info("Sent cancel for job %s to worker '%s' (%s) over WS.",
                            job_id, self.worker_id, reason)
            except Exception as e:
                logger.warning("Failed to send cancel for job %s to worker '%s': %s",
                                job_id, self.worker_id, e)
        else:
            # Long-poll: no push channel. Stash it; /worker/heartbeat will
            # hand it back on the worker's next heartbeat call. Only keep
            # the most recent request -- a worker running one job at a time
            # only ever needs to cancel the one it's currently working on.
            self.pending_cancel_job_id = job_id
            logger.info("Queued cancel for job %s for worker '%s' (%s); will be delivered "
                        "on next long-poll heartbeat.", job_id, self.worker_id, reason)

    async def request_kill_all(self, reason: str) -> None:
        """Tell this worker to unconditionally hard-kill and reset its
        local runner subprocess, regardless of which job_id (if any) it
        currently thinks it's running. Unlike request_cancel(), this isn't
        keyed to a specific job -- it's an emergency reset for when the
        normal per-job cancel path has stopped working (e.g. a wedged
        subprocess that never released its job lock, so the worker keeps
        reporting busy and further cancels for it get silently ignored
        because the job_id no longer matches whatever the worker thinks is
        current)."""
        if self.transport == "ws" and self.ws is not None:
            try:
                async with self.lock:
                    await self.ws.send_text(json.dumps({"type": "kill_all"}))
                logger.info("Sent kill_all to worker '%s' (%s) over WS.", self.worker_id, reason)
            except Exception as e:
                logger.warning("Failed to send kill_all to worker '%s': %s", self.worker_id, e)
        else:
            self.pending_kill_all = True
            logger.info("Queued kill_all for worker '%s' (%s); will be delivered on next "
                        "long-poll heartbeat.", self.worker_id, reason)

    async def request_reload_context(self, n_ctx: int, reason: str) -> None:
        """Ask this worker to reload its model with a new n_ctx (context
        size), replacing whatever it's currently using. Delivered
        immediately over WS if connected, or queued to ride along with the
        worker's next heartbeat/poll response on long-poll -- same dual
        pattern as request_kill_all(). The worker is expected to hard-kill
        its current runner subprocess (there's no way to resize a live
        llama_context in place) and respawn it with the new n_ctx, the
        same way it already does for a cancelled/wedged job."""
        if self.transport == "ws" and self.ws is not None:
            try:
                async with self.lock:
                    await self.ws.send_text(json.dumps({"type": "reload_model", "n_ctx": n_ctx}))
                logger.info("Sent reload_model (n_ctx=%d) to worker '%s' (%s) over WS.",
                            n_ctx, self.worker_id, reason)
            except Exception as e:
                logger.warning("Failed to send reload_model to worker '%s': %s", self.worker_id, e)
        else:
            self.pending_reload_n_ctx = n_ctx
            logger.info("Queued reload_model (n_ctx=%d) for worker '%s' (%s); will be "
                        "delivered on next long-poll heartbeat.", n_ctx, self.worker_id, reason)

    def qsize(self) -> int:
        return self.queue.qsize()

    def snapshot(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "online": self.is_online(),
            "transport": self.transport,
            "status": self.status,
            "current_model": self.current_model,
            "n_ctx": self.n_ctx,
            "in_flight_jobs": self.in_flight_jobs,
            "gpu_stats": self.gpu_stats,
            "known_models": list(self.models.keys()),
            "queue_depth": self.qsize(),
            "last_heartbeat_age_seconds": round(time.time() - self.last_heartbeat, 1)
            if self.last_heartbeat else None,
            "disconnected_for_seconds": round(time.time() - self.disconnected_at, 1)
            if self.disconnected_at else None,
        }


# --------------------------------------------------------------------------- #
# Worker registry + routing
# --------------------------------------------------------------------------- #


class WorkerRegistry:
    """Owns the Dict[worker_id -> WorkerState] and all job bookkeeping across
    every worker. Routing decisions (which worker gets a given request) live
    here too, since they need a global view of all workers."""

    def __init__(self) -> None:
        self.workers: Dict[str, WorkerState] = {}
        self._rr_counter = itertools.count()  # round-robin tiebreaker source
        self._registry_lock = asyncio.Lock()

    async def get_or_create(self, worker_id: str) -> WorkerState:
        async with self._registry_lock:
            w = self.workers.get(worker_id)
            if w is None:
                w = WorkerState(worker_id)
                self.workers[worker_id] = w
            return w

    def get(self, worker_id: str) -> Optional[WorkerState]:
        return self.workers.get(worker_id)

    def all_workers(self) -> List[WorkerState]:
        return list(self.workers.values())

    def online_workers(self) -> List[WorkerState]:
        return [w for w in self.workers.values() if w.is_online()]

    def all_known_models(self) -> Dict[str, dict]:
        """Union of models across all currently-online workers, for
        GET /v1/models. If multiple workers serve the same model id, the
        last one wins for metadata purposes (metadata itself is usually
        trivial/empty)."""
        merged: Dict[str, dict] = {}
        for w in self.online_workers():
            for model_id, meta in w.models.items():
                entry = dict(meta)
                # Loaded context size as reported via the worker's latest
                # heartbeat (None until the model has actually loaded).
                entry["context_length"] = w.n_ctx
                merged[model_id] = entry
        return merged

    def total_queue_depth(self) -> int:
        return sum(w.qsize() for w in self.workers.values())

    def total_in_flight(self) -> int:
        return sum(
            1
            for w in self.workers.values()
            for j in w.jobs.values()
            if not j.done_event.is_set()
        )

    def score_worker(self, worker: WorkerState) -> Tuple[float, float, float, int]:
        """Lower score = better. Used for routing decisions.

        priority = (in_flight_jobs, gpu_utilization_percent, heartbeat_age,
                    round_robin_counter)

        The round-robin counter is only consulted as the final tiebreaker
        when everything else is equal (e.g. two freshly-registered, idle
        workers serving the same model)."""
        utilization = worker.gpu_stats.get("utilization_percent", 0) or 0
        in_flight = worker.in_flight_jobs
        recency = time.time() - worker.last_heartbeat if worker.last_heartbeat else float("inf")
        rr = next(self._rr_counter) if CONFIG["routing"].get("fallback_to_round_robin", True) else 0
        return (in_flight, utilization, recency, rr)

    def route_request(self, model: str,
                      affinity_worker_id: Optional[str] = None) -> Optional[WorkerState]:
        """Pick the best online worker currently serving `model`.

        If `affinity_worker_id` is given (from an affinity header), that
        specific worker is returned whenever it is online and serves the
        model -- enabling deterministic request->worker pinning (e.g. for
        prefix-cache reuse verification). Otherwise the least-busy worker
        is chosen."""
        if affinity_worker_id:
            pinned = self.workers.get(affinity_worker_id)
            if pinned is not None and pinned.is_online() and model in pinned.models:
                return pinned
        candidates = [
            w for w in self.workers.values()
            if w.is_online() and model in w.models
        ]
        if not candidates:
            return None
        scored = [(self.score_worker(w), w) for w in candidates]
        scored.sort(key=lambda pair: pair[0])
        return scored[0][1]

    async def submit_job(self, worker: WorkerState, kind: str, payload: dict,
                          stream: bool, request: Optional[Request] = None) -> Job:
        if worker.queue.full():
            raise HTTPException(status_code=429, detail=openai_error(
                "Selected inference server's queue is full. Please retry shortly.",
                "rate_limit_error"))
        job = Job(
            id=str(uuid.uuid4()),
            kind=kind,
            payload=payload,
            worker_id=worker.worker_id,
            timeout=CONFIG["request_timeout_seconds"],
            stream=stream,
        )
        if stream:
            job.stream_queue = asyncio.Queue()
        worker.jobs[job.id] = job
        worker.in_flight_jobs += 1
        await worker.queue.put(job.id)
        logger.info("Routed job %s (kind=%s, model=%s) -> worker '%s' "
                    "(in_flight=%d, gpu_util=%s%%)",
                    job.id, kind, payload.get("model"), worker.worker_id,
                    worker.in_flight_jobs, worker.gpu_stats.get("utilization_percent"))
        # Start the once-a-second return-path liveness check for the FULL
        # lifetime of this job (queued AND delivered), not just while it's
        # actively running. This is the single rule that replaces the old
        # per-endpoint disconnect watchers: from the moment a job exists,
        # if there is ever no live client connection to deliver its output
        # to, the job is marked abandoned and torn down immediately --
        # cancelled on the worker if it's already delivered/running, and
        # made ineligible for delivery if it's still sitting in the queue.
        if request is not None:
            job.liveness_task = asyncio.create_task(
                self.watch_job_liveness(worker, job, request))
        return job

    async def watch_job_liveness(self, worker: WorkerState, job: Job,
                                  request: Request) -> None:
        """Polls for a live return path once a second for as long as `job`
        is neither finished nor already abandoned. This is the ONE rule
        the proxy enforces for every job it holds, queued or delivered: no
        live return path -> halt immediately.

        IMPORTANT CAVEAT this function exists to work around: Starlette's
        Request.is_disconnected() only returns True once the ASGI server
        has actually observed an 'http.disconnect' message on the receive
        channel. For a request whose body was already fully read (true of
        every request here) and whose response is a StreamingResponse
        (pure send-side traffic), uvicorn has no ongoing reason to probe
        the receive channel on its own -- so is_disconnected() can go on
        returning False indefinitely after the client is actually gone,
        especially behind an intermediary (reverse proxy / CDN) that
        doesn't propagate the close immediately. Calling it once is not
        enough; we have to keep *forcing* a receive-channel check every
        tick by calling it repeatedly, AND we cannot assume a single False
        means "still connected" -- only a True is trustworthy, so we poll
        aggressively and treat this as a best-effort signal, not a
        guarantee. The dashboard/API kill switches (kill_worker/kill_all)
        exist specifically as the deterministic backstop for whenever this
        signal fails to fire (e.g. a reverse proxy masking the disconnect
        entirely) -- see /worker/{worker_id}/kill.

        CRITICAL SECOND CAVEAT (this is what was actually breaking
        streaming cancellation): request.is_disconnected() itself calls
        `await request.receive()` under the hood. For a *streaming*
        response, Starlette's own StreamingResponse machinery runs a
        concurrent `listen_for_disconnect` task that ALSO calls
        `receive()` on that exact same ASGI channel, specifically so it
        can turn a real 'http.disconnect' message into a GeneratorExit on
        real_stream_generator(). An ASGI receive() channel has exactly
        ONE message per event and can only be consumed by whichever
        coroutine happens to call receive() first. Running this polling
        loop's is_disconnected() calls concurrently with that means the
        two consumers are racing for the same disconnect message: on any
        given tick, either this loop "wins" and correctly learns the
        client is gone (fine), OR Starlette's own listener wins instead
        -- and receive() delivers a message to exactly one caller, so
        whichever one didn't win never sees it. If THIS loop happens to
        be mid-receive() when the real disconnect lands and loses that
        race silently (no exception, it just never gets that particular
        message), it will keep returning False on every subsequent call
        forever, since there is nothing left in the channel to read; and
        Starlette's own listener, having "lost" a race on some other
        tick, may equally fail to fire GeneratorExit. Depending purely on
        scheduling timing, this produces exactly the symptom reported:
        intermittent, unreliable detection of streaming disconnects --
        including runs where cancellation flat-out never happens despite
        working when tested manually. The fix: once
        job.stream_response_active is True (real_stream_generator has
        started running and therefore Starlette's own listener now owns
        this request's receive() channel), this loop MUST stop calling
        request.is_disconnected() entirely and fall back to a read-only
        wait on job.done_event -- detection during active streaming is left
        entirely to real_stream_generator's own keepalive-ping/
        GeneratorExit signals, which no longer have a competing consumer
        stealing their messages.
        """
        interval = CONFIG.get("client_disconnect_check_interval_seconds", 1.0)
        try:
            while not job.done_event.is_set() and not job.abandoned:
                await asyncio.sleep(interval)
                if job.done_event.is_set():
                    return
                if job.stream_response_active:
                    # The SSE generator now owns request's receive()
                    # channel exclusively. Don't touch is_disconnected()
                    # -- just keep idling so we're still around to react
                    # if job.done_event resolves (e.g. the generator's own
                    # ping/GeneratorExit path abandons the job), and loop
                    # back to sleep otherwise.
                    continue
                disconnected = False
                try:
                    disconnected = await request.is_disconnected()
                except Exception:
                    # Treat an inability to even ask the ASGI server about
                    # connection state as a strong signal something's
                    # wrong with the transport -- fail safe by treating it
                    # as disconnected rather than looping forever assuming
                    # the connection is fine.
                    disconnected = True
                job.last_is_disconnected_check_at = time.time()
                job.last_is_disconnected_result = disconnected
                if disconnected:
                    job.abandoned = True
                    logger.info(
                        "No live return path for job %s (client disconnected); "
                        "marking abandoned and halting on worker '%s'.",
                        job.id, worker.worker_id)
                    await self.cancel_job_on_worker(
                        worker, job, "no return path: client disconnected")
                    if job.stream_queue is not None and not job.done_event.is_set():
                        await job.stream_queue.put({"error": "client disconnected"})
                        await job.stream_queue.put(None)
                    if not job.done_event.is_set():
                        job.error = RuntimeError("client disconnected: no return path for job output")
                        job.done_event.set()
                        worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
                    return
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.warning("Liveness watcher for job %s crashed: %s", job.id, e)

    def find_job(self, job_id: str) -> Tuple[Optional[WorkerState], Optional[Job]]:
        """Locate a job (and its owning worker) by id, searching across all
        workers. Used by long-poll result/heartbeat endpoints which only
        carry worker_id + job_id, not a direct WorkerState reference."""
        for w in self.workers.values():
            j = w.jobs.get(job_id)
            if j is not None:
                return w, j
        return None, None

    def pop_next_for_delivery(self, worker: WorkerState) -> Optional[Job]:
        """Non-blocking pop from this worker's queue. Skips (drains without
        delivering) any job that has already been marked abandoned by its
        liveness watcher -- a job with no live return path must never reach
        the worker, queued or not."""
        while True:
            try:
                job_id = worker.queue.get_nowait()
            except asyncio.QueueEmpty:
                return None
            job = worker.jobs.get(job_id)
            if job is None or job.done_event.is_set():
                continue
            if job.abandoned:
                logger.info("Dropping queued job %s before delivery: no live return path.", job_id)
                continue
            job.delivered = True
            job.delivered_at = time.time()
            job.last_activity_at = job.delivered_at
            return job

    async def wait_next_for_delivery(self, worker: WorkerState, timeout: float) -> Optional[Job]:
        """Blocking (up to timeout) pop from this worker's queue, used by
        both the WS dispatcher loop and the long-poll endpoint. Skips any
        job already marked abandoned by its liveness watcher, same as
        pop_next_for_delivery -- a job that has no live return path never
        gets handed to the worker."""
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            try:
                job_id = await asyncio.wait_for(worker.queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                return None
            job = worker.jobs.get(job_id)
            if job is None or job.done_event.is_set():
                continue
            if job.abandoned:
                logger.info("Dropping queued job %s before delivery: no live return path.", job_id)
                continue
            job.delivered = True
            job.delivered_at = time.time()
            job.last_activity_at = job.delivered_at
            return job

    def mark_activity(self, worker: WorkerState, job_id: str) -> None:
        """Called whenever a streamed token arrives, so long-running streams
        aren't mistaken for a stalled/dead worker by the watchdog."""
        job = worker.jobs.get(job_id)
        if job is not None:
            job.last_activity_at = time.time()

    def complete(self, worker: WorkerState, job_id: str, result: Optional[dict],
                 error: Optional[str]) -> bool:
        job = worker.jobs.get(job_id)
        if job is None or job.done_event.is_set():
            return False  # unknown or duplicate delivery -- ignore safely
        if error:
            job.error = RuntimeError(error)
            job.done_event.set()
        else:
            job.result = result
            job.done_event.set()
        worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
        if worker.pending_cancel_job_id == job_id:
            worker.pending_cancel_job_id = None
        return True

    async def cancel_job_on_worker(self, worker: WorkerState, job: Job, reason: str) -> None:
        """Tell the owning worker to hard-kill whatever compute is currently
        happening for `job`, because nobody will ever consume its result
        (client disconnected, or it's already been failed/timed-out
        locally). Safe to call even if the job was never delivered yet (the
        worker will simply report "not running" and ignore it) or has
        already completed (worker-side cancel is a no-op post-completion)."""
        if job.cancel_requested:
            return  # already asked; avoid spamming duplicate cancel messages
        await worker.request_cancel(job.id, reason)

    async def requeue_or_fail(self, worker: WorkerState, job: Job, reason: str) -> None:
        """Called by the watchdog (or by an immediate disconnect handler)
        when a delivered job never got a result. Jobs are only ever
        requeued onto the SAME worker's queue (never migrated to a
        different worker), matching the "streaming job MUST stay with same
        worker" requirement -- for non-streaming jobs this still means a
        retry only makes sense if that worker is expected to come back
        (e.g. a transient send failure), otherwise it will simply fail once
        retries are exhausted or the worker is confirmed offline.

        Whenever a job is being permanently failed here (not requeued),
        the owning worker is also told to cancel/hard-kill it, since the
        result -- if the worker is even still computing it -- will never be
        read by anyone. Requeued jobs are NOT cancelled: they haven't been
        given up on, they're being retried on the same worker."""
        if job.done_event.is_set():
            return
        # A streaming job that has already sent tokens to the client cannot
        # be safely retried (the client already received a partial
        # response) -- fail it outright and unblock the SSE consumer.
        if job.stream_queue is not None:
            logger.error("Failing streaming job %s on worker '%s': %s",
                         job.id, worker.worker_id, reason)
            await job.stream_queue.put({"error": reason})
            await job.stream_queue.put(None)
            job.error = RuntimeError(reason)
            job.done_event.set()
            worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
            await self.cancel_job_on_worker(worker, job, reason)
            return
        if job.retries < CONFIG["retry"]["max_job_retries"] and worker.is_online():
            job.retries += 1
            job.delivered = False
            job.delivered_at = None
            job.last_activity_at = None
            logger.warning("Requeuing job %s on worker '%s' after failure: %s",
                           job.id, worker.worker_id, reason)
            await worker.queue.put(job.id)
        else:
            logger.error("Failing job %s on worker '%s' permanently: %s",
                         job.id, worker.worker_id, reason)
            job.error = RuntimeError(reason)
            job.done_event.set()
            worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
            await self.cancel_job_on_worker(worker, job, reason)

    async def fail_in_flight_jobs_for_worker(self, worker: WorkerState, reason: str) -> None:
        """Immediately fail/requeue every job that was already delivered to
        this (now-gone) worker connection, instead of waiting for the
        watchdog to notice via its timeout. Jobs still only queued (never
        delivered) are left in this worker's queue -- if the worker comes
        back online within the reconnect grace window they'll be picked up
        then; if it doesn't come back within that window,
        cancel_all_jobs_for_worker() below will cancel those too and the
        worker will be removed entirely."""
        in_flight = [j for j in worker.jobs.values() if not j.done_event.is_set() and j.delivered]
        for job in in_flight:
            await self.requeue_or_fail(worker, job, reason)

    async def cancel_all_jobs_for_worker(self, worker: WorkerState, reason: str) -> int:
        """Forcefully cancels every still-pending job owned by this worker
        (both delivered/in-flight and merely queued-but-undelivered), used
        when a disconnected worker has exceeded its reconnect grace window
        and is about to be removed from the registry entirely. Unlike
        requeue_or_fail, this never retries -- the worker is being deleted,
        so there is nowhere left to requeue to. Returns the number of jobs
        cancelled."""
        cancelled = 0
        for job in list(worker.jobs.values()):
            if job.done_event.is_set():
                continue
            job.abandoned = True
            if job.stream_queue is not None:
                await job.stream_queue.put({"error": reason})
                await job.stream_queue.put(None)
            job.error = RuntimeError(reason)
            job.done_event.set()
            if job.liveness_task is not None and not job.liveness_task.done():
                job.liveness_task.cancel()
            cancelled += 1
        worker.in_flight_jobs = 0
        # Drain the queue itself so nothing lingers referencing job ids that
        # are about to be discarded along with the worker.
        while not worker.queue.empty():
            try:
                worker.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        return cancelled

    async def kill_all(self, reason: str = "kill-all requested") -> dict:
        """Emergency stop: empties every worker's queue, fails every
        in-flight job across the whole fleet, and tells every worker
        (regardless of transport) to unconditionally hard-kill and reset
        its local runner subprocess -- not just whatever job_id it thinks
        is current, which is what makes this a useful escape hatch when
        the normal per-job cancel path has gotten stuck (see
        request_kill_all's docstring). Intentionally does not distinguish
        online/offline workers: an offline worker still gets its jobs
        cancelled locally here, and will pick up the kill_all the moment
        it reconnects and calls /worker/heartbeat or /worker/poll (both
        check pending_kill_all)."""
        total_cancelled = 0
        workers_signalled: List[str] = []
        for worker in self.all_workers():
            total_cancelled += await self.cancel_all_jobs_for_worker(worker, reason)
            await worker.request_kill_all(reason)
            workers_signalled.append(worker.worker_id)
        return {
            "status": "ok",
            "jobs_cancelled": total_cancelled,
            "workers_signalled": workers_signalled,
        }

    async def kill_worker(self, worker: WorkerState, reason: str = "manual worker kill") -> dict:
        """Scoped version of kill_all: nukes exactly ONE worker's queue and
        in-flight jobs (proxy-side) and unconditionally hard-kills and
        resets that worker's runner subprocess, without touching any other
        worker in the fleet. This is what the dashboard's per-worker Kill
        button and POST /worker/{worker_id}/kill call. Also cancels
        job.liveness_task for everything that gets cancelled here, since
        those jobs are being resolved directly rather than through their
        own disconnect-detection path."""
        cancelled = await self.cancel_all_jobs_for_worker(worker, reason)
        await worker.request_kill_all(reason)
        return {
            "status": "ok",
            "worker_id": worker.worker_id,
            "jobs_cancelled": cancelled,
        }

    async def set_worker_context(self, worker: WorkerState, n_ctx: int,
                                  reason: str = "manual context change via dashboard/API") -> dict:
        """Tells exactly ONE worker to reload its model with a new n_ctx.
        Does not cancel or touch any in-flight/queued jobs itself -- the
        worker's own reload handling hard-kills its runner subprocess
        (which necessarily aborts whatever job that subprocess was
        running, if any) and respawns it with the new context size, the
        same teardown path used for a wedged-job kill_all reset."""
        await worker.request_reload_context(n_ctx, reason)
        return {
            "status": "ok",
            "worker_id": worker.worker_id,
            "n_ctx": n_ctx,
        }

    async def reap_unreconnected_workers(self, grace_seconds: float, reason: str) -> List[str]:
        """Watchdog helper: for every worker that has been continuously
        disconnected for longer than `grace_seconds`, cancel all of its
        pending/in-flight jobs and remove it from the registry entirely
        (rather than leaving a dead entry around whose queue nothing will
        ever service again). Returns the list of worker_ids that were
        removed."""
        now = time.time()
        to_remove = [
            w for w in self.workers.values()
            if w.disconnected_at is not None
            and (now - w.disconnected_at) >= grace_seconds
        ]
        removed_ids: List[str] = []
        for worker in to_remove:
            # Re-check online status defensively -- a worker could have
            # reconnected (which clears disconnected_at via touch()) between
            # building the list above and getting here.
            if worker.is_online() or worker.disconnected_at is None:
                continue
            n = await self.cancel_all_jobs_for_worker(worker, reason)
            if n:
                logger.warning(
                    "Worker '%s' did not reconnect within %.0fs of "
                    "disconnecting; cancelled %d pending job(s) and "
                    "removed the worker from the registry.",
                    worker.worker_id, grace_seconds, n)
            else:
                logger.info(
                    "Worker '%s' did not reconnect within %.0fs of "
                    "disconnecting; removed the worker from the registry.",
                    worker.worker_id, grace_seconds)
            self.workers.pop(worker.worker_id, None)
            removed_ids.append(worker.worker_id)
        return removed_ids

    def cleanup(self, max_age: float = 3600) -> None:
        now = time.time()
        for w in self.workers.values():
            stale = [jid for jid, j in w.jobs.items()
                     if j.done_event.is_set() and (now - j.created_at) > max_age]
            for jid in stale:
                del w.jobs[jid]

    def prune_finished_jobs_for_worker(self, worker: WorkerState, keep: int = 3) -> None:
        """Keep only the `keep` most-recently-created FINISHED jobs for
        this worker; drop older finished ones. Never touches a job that
        isn't done yet (still queued or in-flight), regardless of age --
        this is purely about not letting old, already-resolved job
        history pile up in worker.jobs (which cleanup() also does, on a
        much longer 1-hour horizon; this is the tighter, dashboard-facing
        version of the same idea, called on-demand from the detail
        endpoint so the dialog never shows more than a handful of stale
        past jobs for a long-running worker)."""
        finished = [j for j in worker.jobs.values() if j.done_event.is_set()]
        if len(finished) <= keep:
            return
        finished.sort(key=lambda j: j.created_at, reverse=True)
        for j in finished[keep:]:
            worker.jobs.pop(j.id, None)

    def prune_dead_workers(self, max_age: float = 24 * 3600) -> None:
        """Drop bookkeeping for workers that have been offline for a very
        long time, so the registry doesn't grow unbounded across many
        Kaggle session churns. Only prunes workers with no in-flight/queued
        jobs left. In normal operation, reap_unreconnected_workers() (30s
        grace window, or as configured) will have already removed and
        cancelled any disconnected worker with pending jobs long before
        this much slower long-horizon prune ever runs; this remains as a
        backstop for workers that disconnect cleanly with no pending work."""
        now = time.time()
        dead = []
        for wid, w in self.workers.items():
            if w.is_online():
                continue
            if w.in_flight_jobs > 0 or w.qsize() > 0:
                continue
            if w.last_heartbeat and (now - w.last_heartbeat) > max_age:
                dead.append(wid)
        for wid in dead:
            del self.workers[wid]
            logger.info("Pruned long-dead worker '%s' from registry.", wid)


REGISTRY = WorkerRegistry()


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #

app = FastAPI(title="GGUF-Kaggle OpenAI-Compatible Multi-Worker Proxy")

if CONFIG["cors"].get("enabled"):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CONFIG["cors"].get("allow_origins", ["*"]),
        allow_methods=["*"],
        allow_headers=["*"],
    )


# --------------------------------------------------------------------------- #
# OpenAI response formatting helpers (unchanged from reference)
# --------------------------------------------------------------------------- #


def format_chat_completion(job_id: str, model: str, result: dict) -> dict:
    tool_calls = result.get("tool_calls")
    msg = {"role": "assistant", "content": None if tool_calls else result.get("text", "")}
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
    """Build an OpenAI-compatible /v1/embeddings response from a worker
    result. The worker is expected to return either:

      {"embeddings": [[...], [...], ...]}   -- one vector per input, OR
      {"embedding": [...]}                  -- single input shorthand

    both alongside an optional "usage" dict, mirroring the flexibility
    OpenAI-compatible embedding servers (llama.cpp, text-embeddings-
    inference, vLLM, etc.) typically offer."""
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


async def fake_sse_stream(final_chunk_builder):
    """Used only when the winning worker is on the long-poll fallback
    transport, which cannot push individual tokens as they're generated. We
    compute the full result and then emit it as a single SSE 'delta' chunk
    followed by [DONE]. This keeps stream=True clients working (just
    without real incremental output) whenever that worker isn't on WS."""
    payload = final_chunk_builder()
    yield f"data: {json.dumps(payload)}\n\n"
    yield "data: [DONE]\n\n"


def to_stream_chat_chunk(job_id: str, model: str, result: dict) -> dict:
    tool_calls = result.get("tool_calls")
    delta = {"role": "assistant", "content": None if tool_calls else result.get("text", "")}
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


async def real_stream_generator(job: Job, model: str, kind: str, request: Request,
                                 worker: WorkerState):
    """True token-by-token SSE stream for jobs delivered over a worker's
    WebSocket. Reads from job.stream_queue as that worker's WS handler
    feeds it (see 'stream_chunk' / 'stream_done' / 'error' below), and
    yields OpenAI-compatible chunk frames as soon as each token arrives.
    The job (and therefore the stream) never migrates to a different
    worker mid-flight.

    THREE layered disconnect signals feed into the same abandon-this-job
    path. This is deliberately redundant: request.is_disconnected() alone
    is NOT reliable for a pure send-side SSE stream -- see the long
    comment on WorkerRegistry.watch_job_liveness for the mechanism (it
    only reflects a receive-channel message that, on many deployments
    including behind a reverse proxy like Render, is never generated in
    the first place once the request body has already been consumed and
    nothing calls receive() again). So detection here does NOT depend on
    that alone:

    1. Active keepalive pings (this function, below): every
       stream_ping_interval_seconds (default well under a second of real
       generation gaps -- but also fires between tokens during active
       generation) we WRITE an SSE comment line (": ping\\n\\n") even if no
       token is ready yet. This is the one thing that reliably surfaces a
       dead connection: is_disconnected() *reads* a channel that may never
       receive a fresh event; a periodic *write* forces the OS/ASGI server
       to actually attempt delivery on the socket, which is what surfaces
       a broken pipe. We wrap that write in a try/except -- if it raises,
       the connection is definitively gone and we abandon the job right
       there, with zero dependency on is_disconnected() ever firing.
    2. job.liveness_task (started in submit_job) polls
       request.is_disconnected() once a second for this job's entire
       lifetime as a secondary, cheap signal -- still useful for the
       subset of disconnects it does catch (e.g. before any bytes have
       been sent), and for jobs still sitting in queue with no stream
       open yet.
    3. GeneratorExit, caught here: when uvicorn/Starlette actually tears
       this async generator down (e.g. after its own internal
       listen_for_disconnect task sees an http.disconnect message), we
       catch that and fire the same abandon path immediately rather than
       waiting for a timer.

    IMPORTANT FIX: the keepalive write (#1, the only signal that reliably
    surfaces a dead socket) used to only run inside the `except
    asyncio.TimeoutError` branch below -- i.e. only on loop iterations
    where `job.stream_queue.get()` did NOT return a real token within
    ping_interval. That meant it never ran at all while the model was
    actively streaming tokens faster than ping_interval, which is the
    normal case: a queue read that keeps succeeding means TimeoutError
    never fires, so the one check capable of detecting a closed socket
    was starved out for the entire duration of an active stream. A
    client that disconnected mid-stream would then only be caught by the
    unreliable is_disconnected()/GeneratorExit signals (or not at all
    until request_timeout_seconds / stalled-job detection much later) --
    matching the exact symptom of streaming cancellation not firing
    while non-streaming worked fine. Fixed by tracking last_ping_at
    independently of whether a token arrived, and bounding the queue
    wait to whatever time remains until the next ping is due, so a ping
    fires on schedule even when tokens are flowing continuously.
    """
    role_sent = False
    exiting_via_generator_exit = False
    # Set the instant ANY write to the client fails for a reason other than
    # GeneratorExit (ping OR content). Distinct from exiting_via_generator_exit
    # because a plain write failure (BrokenPipeError / ConnectionResetError /
    # anyio's BrokenResourceError, depending on the ASGI server) is not
    # guaranteed to arrive as a GeneratorExit -- see the long comment above
    # the content-yield try/except below for why that gap mattered.
    had_fatal_write_error = False
    ping_interval = CONFIG.get("stream_ping_interval_seconds", 1.0)
    last_ping_at = time.time()
    _PING_DUE = object()  # sentinel; stream_queue itself only ever holds
                          # dict items or None, so this can't collide

    # From this point on, Starlette's StreamingResponse is actively
    # iterating this generator, which means its own internal
    # listen_for_disconnect task now owns request's ASGI receive()
    # channel. Tell watch_job_liveness to back off from
    # request.is_disconnected() (which also calls receive()) so the two
    # don't race for the same 'http.disconnect' message -- see the long
    # comment on watch_job_liveness for why that race is what was
    # actually breaking streaming cancellation.
    job.stream_response_active = True

    async def abandon(reason: str) -> None:
        if job.done_event.is_set():
            return
        job.abandoned = True
        logger.info("No live return path for job %s (%s); marking abandoned and "
                    "halting on worker '%s'.", job.id, reason, worker.worker_id)
        await REGISTRY.cancel_job_on_worker(worker, job, f"no return path: {reason}")
        worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
        job.error = RuntimeError(f"client disconnected: {reason}")
        job.done_event.set()

    try:
        while True:
            # Wait for the *shorter* of "next token" and "next ping is
            # due" -- not a fresh ping_interval from now, or a steady
            # stream of sub-interval tokens would keep pushing the
            # deadline out forever and we'd be back to never probing.
            wait_budget = max(0.01, ping_interval - (time.time() - last_ping_at))
            try:
                item = await asyncio.wait_for(job.stream_queue.get(), timeout=wait_budget)
            except asyncio.TimeoutError:
                item = _PING_DUE

            if item is _PING_DUE:
                # Either no token arrived within the remaining budget, or
                # a token stream has been flowing continuously and it's
                # simply time to probe again regardless. Either way,
                # actively probe the connection by writing an SSE
                # comment. If the client is genuinely gone, this write is
                # what will actually fail (or, for transports that
                # buffer silently, this at least gives
                # is_disconnected()/GeneratorExit more opportunities to
                # catch up) -- and if job.timeout has fully elapsed with
                # no worker activity at all, treat it as a stalled job
                # same as before.
                if job.last_activity_at is not None:
                    stalled_for = time.time() - job.last_activity_at
                else:
                    stalled_for = time.time() - (job.delivered_at or job.created_at)
                if stalled_for > job.timeout:
                    err = openai_error(
                        "Timed out waiting for streamed tokens from the worker.",
                        "server_error")
                    yield f"data: {json.dumps(err)}\n\n"
                    await REGISTRY.cancel_job_on_worker(worker, job, "stream token timeout")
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
                    # The write itself failed -- this IS the connection
                    # being confirmed dead, no polling needed. abandon()
                    # is called HERE, synchronously, rather than relying on
                    # the outer except GeneratorExit below, because a raw
                    # write failure is not guaranteed to be a GeneratorExit
                    # (see the content-yield try/except further down for
                    # the full explanation -- this mirrors that fix).
                    job.last_ping_failed_at = time.time()
                    job.stream_ping_failed_count += 1
                    had_fatal_write_error = True
                    await abandon("keepalive write failed")
                    raise
                continue

            if item is None:
                break  # normal end-of-stream sentinel (includes the
                       # abandoned-job sentinel pushed by watch_job_liveness)

            if "error" in item:
                err = openai_error(f"Worker streaming error: {item['error']}", "server_error")
                yield f"data: {json.dumps(err)}\n\n"
                break

            delta_text = item.get("delta", "") or ""
            finish_reason = item.get("finish_reason")

            if kind == "chat":
                if not role_sent:
                    first = {
                        "id": f"chatcmpl-{job.id}", "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                else:
                    first = None
                delta_obj = {"content": delta_text} if delta_text else {}
                if "tool_calls" in item:
                    delta_obj["tool_calls"] = item["tool_calls"]
                chunk = {
                    "id": f"chatcmpl-{job.id}", "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": finish_reason}],
                }
            else:
                first = None
                chunk = {
                    "id": f"cmpl-{job.id}", "object": "text_completion",
                    "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "text": delta_text, "logprobs": None,
                                 "finish_reason": finish_reason}],
                }

            # THE ACTUAL BUG: these writes used to be bare yields with no
            # try/except at all, while the keepalive ping (above) was
            # carefully wrapped. But content tokens are what's actually
            # being written on nearly every loop iteration during active
            # generation -- the ping only fires on gaps -- so a failed
            # write almost always surfaces HERE first in practice, not on
            # a ping. Depending on the ASGI server, a write into a dead
            # socket can raise a plain exception (BrokenPipeError,
            # ConnectionResetError, anyio's BrokenResourceError) rather
            # than manifesting as GeneratorExit -- GeneratorExit is only
            # guaranteed once Starlette's own listen_for_disconnect task
            # notices the disconnect AND tears this generator down; the
            # two can race, and a raw write failure can beat it. An
            # unwrapped yield meant that exception sailed past `except
            # GeneratorExit` below untouched (wrong exception type),
            # straight into `finally`, where the old code -- seeing
            # exiting_via_generator_exit was still False -- tried to
            # yield "data: [DONE]\n\n" as if the stream had ended
            # normally. That yield-in-finally swallowed the original
            # exception, cancel_job_on_worker()/abandon() was never
            # called, and the runner subprocess kept generating into
            # job.stream_queue indefinitely: each new token still updates
            # job.last_activity_at (that update comes from the WS
            # 'stream_chunk' handler on the PRODUCER side -- see
            # worker_ws() -- and has nothing to do with whether this
            # consumer is even still running), so even
            # watchdog_loop()'s stalled_stream_grace backstop never
            # tripped. Mirroring the ping's try/except closes exactly
            # that gap.
            try:
                if first is not None:
                    yield f"data: {json.dumps(first)}\n\n"
                    role_sent = True
                yield f"data: {json.dumps(chunk)}\n\n"
                job.last_client_write_at = time.time()
            except Exception:
                # GeneratorExit is a BaseException, not an Exception, so it
                # is never caught here -- it still falls through to the
                # `except GeneratorExit` clause below exactly as before.
                # Every other write failure now abandons the job
                # immediately instead of silently running to completion.
                had_fatal_write_error = True
                await abandon("content write failed")
                raise
    except GeneratorExit:
        # The ASGI server just tore this generator down early -- the
        # connection is confirmed gone. Fire the same abandon path
        # immediately rather than waiting for the polling liveness task or
        # the next ping tick to catch up. We must NOT yield again after
        # this (the generator is being closed, not paused -- attempting to
        # yield would raise "generator ignored GeneratorExit"), so the
        # `finally` below skips its usual DONE sentinel in this case.
        exiting_via_generator_exit = True
        job.generator_exit_at = time.time()
        if not job.done_event.is_set():
            asyncio.create_task(abandon("generator closed"))
        raise
    finally:
        if job.liveness_task is not None and not job.liveness_task.done():
            job.liveness_task.cancel()
        if not exiting_via_generator_exit and not had_fatal_write_error:
            yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------- #
# Shared request handling / routing
# --------------------------------------------------------------------------- #


def extract_tool_call_fields(body: dict) -> dict:
    """Pull 'tools', 'tool_choice', and 'parallel_tool_calls' out of an
    incoming OpenAI-compatible request body, unchanged, for merging into
    the job payload sent to a worker.

    This proxy is intentionally model-agnostic about tool calling: it does
    not validate, transform, or interpret these fields in any way -- it
    only forwards whatever the client sent through to the worker, which is
    the only layer of this stack that knows anything about a specific
    model's tool-call text format (see inference_runner_proc.py). Only
    keys actually present in the request are included, so a request with
    no tool-calling fields at all produces an empty dict here and leaves
    the job payload exactly as it was before tool-calling support existed.
    """
    fields = {}
    for key in ("tools", "tool_choice", "parallel_tool_calls"):
        if key in body:
            fields[key] = body[key]
    return fields


def normalize_generation_params(body: dict) -> dict:
    """Pull out generation params, tolerant of the several different field
    names various client libraries/SDKs use for "how many tokens to
    generate": max_tokens (classic OpenAI), max_completion_tokens (newer
    OpenAI), max_new_tokens (HuggingFace/vLLM-native/KoboldAI), and
    max_output_tokens (Gemini-style/Anthropic-shim clients). Whichever is
    present wins, in that priority order. If none are present, or the one
    present is null/0/negative, generation is UNLIMITED: max_tokens=None
    is passed to the worker, which should generate until EOS/stop/context
    limit instead of stopping at a proxy-imposed default."""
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

    res = {
        "temperature": body.get("temperature", 0.8),
        "top_p": body.get("top_p", 0.95),
        "max_tokens": max_tokens,
        "stop": body.get("stop"),
        "presence_penalty": body.get("presence_penalty", 0.0),
        "frequency_penalty": body.get("frequency_penalty", 0.0),
        "seed": body.get("seed"),
    }
    if "tools" in body:
        res["tools"] = body["tools"]
    if "tool_choice" in body:
        res["tool_choice"] = body["tool_choice"]
    return res


def affinity_worker_id(request: Request) -> Optional[str]:
    """Read the optional worker-affinity header from an incoming request.

    Returns the raw header value (or None). Empty/whitespace-only values
    are treated as absent. The header name is configurable via
    CONFIG["routing"]["affinity_header"] (default "X-Worker-Id")."""
    header = CONFIG["routing"].get("affinity_header", "X-Worker-Id")
    value = request.headers.get(header)
    if not value:
        return None
    value = value.strip()
    return value or None


def route_or_503(model: str,
                 affinity_worker_id: Optional[str] = None) -> WorkerState:
    """Find the best worker for `model`, or raise a clean 503.

    If `affinity_worker_id` is supplied it is used to pin the request to a
    specific worker (see WorkerRegistry.route_request)."""
    worker = REGISTRY.route_request(model, affinity_worker_id)
    if worker is None:
        # Distinguish "model unknown anywhere" from "model exists but all
        # workers serving it are offline" for a clearer error message.
        known_anywhere = any(model in w.models for w in REGISTRY.all_workers())
        if known_anywhere:
            msg = (f"No inference server currently has model '{model}' "
                   f"online. It is configured on a worker that is not "
                   f"currently connected.")
        else:
            msg = f"No inference server currently has model '{model}' loaded."
        raise HTTPException(status_code=503, detail=openai_error(msg, "server_error"))
    return worker


async def run_job_and_wait(worker: WorkerState, kind: str, payload: dict,
                            request: Request) -> Tuple[Job, dict]:
    """Non-streaming (or poll-fallback) path: submit a job to a specific
    worker's queue and block until that worker returns the full result.

    Disconnect handling is NOT done here anymore -- job.liveness_task
    (started inside submit_job, since it's passed `request`) already polls
    request.is_disconnected() once a second for this job's ENTIRE
    lifetime, including however long it sits queued before a worker ever
    picks it up. The moment it sees the client is gone, it marks the job
    abandoned, cancels it on the worker if already delivered, and resolves
    job.done_event with an exception -- which is exactly what unblocks the
    await below. This function just needs to translate that outcome into
    an HTTP response.
    """
    job = await REGISTRY.submit_job(worker, kind, payload, stream=False, request=request)
    try:
        result = await asyncio.wait_for(job.done_event.wait(), timeout=job.timeout)
        if job.error:
            raise job.error
        result = job.result
    except asyncio.TimeoutError:
        await REGISTRY.cancel_job_on_worker(worker, job, "request_timeout_seconds elapsed")
        raise HTTPException(status_code=504, detail=openai_error(
            "Timed out waiting for the inference worker to respond.",
            "server_error"))
    except RuntimeError as e:
        message = str(e)
        if "context_length_exceeded" in message:
            # The prompt didn't fit the loaded context window -- that's the
            # *request's* fault, not the server's, so report it as a 4xx
            # (OpenAI clients conventionally expect 400 here) and strip the
            # internal "context_length_exceeded:" prefix from the surfaced
            # message. The runner normalizes this error to a single clean
            # line; nothing in it is sensitive.
            raise HTTPException(status_code=400, detail=openai_error(
                message.split("context_length_exceeded:", 1)[-1].strip(),
                "invalid_request_error"))
        raise HTTPException(status_code=502, detail=openai_error(
            f"Worker failed to process the request: {message}", "server_error"))
    finally:
        if job.liveness_task is not None and not job.liveness_task.done():
            job.liveness_task.cancel()
    return job, result


def worker_supports_real_streaming(worker: WorkerState) -> bool:
    """True token streaming requires the persistent WebSocket transport --
    long-polling has no way to push individual tokens as they're produced."""
    return worker.is_online() and worker.transport == "ws"


_VALID_CONTENT_BLOCK_TYPES = {"text", "image_url", "input_audio", "file"}


def validate_chat_messages(messages: Any) -> Optional[str]:
    """Shape-check `messages` for the standard OpenAI multimodal content
    form, so a malformed request fails fast with a clear 400 instead of a
    confusing worker-side error. `content` on each message may be either
    a plain string (text-only, the common case) or a list of content
    blocks for multimodal messages, e.g.:

        {"role": "user", "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        ]}

    Returns an error message string if invalid, or None if OK. Does not
    mutate or otherwise touch the messages -- they're forwarded to the
    worker byte-for-byte via payload["messages"] either way."""
    if not isinstance(messages, list) or not messages:
        return "'messages' must be a non-empty array."
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return f"messages[{i}] must be an object."
        if "role" not in msg:
            return f"messages[{i}] is missing 'role'."
        content = msg.get("content")
        if content is None:
            continue  # allowed for some assistant tool-call messages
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
                # Unknown block types are passed through rather than
                # rejected -- workers may support types this proxy
                # doesn't know about yet (e.g. provider-specific blocks).
            continue
        return f"messages[{i}].content must be a string or an array of content blocks."
    return None


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(None)):
    check_client_key(authorization)
    body = await request.json()
    model = body.get("model")
    messages = body.get("messages")
    if not model or not messages:
        raise HTTPException(status_code=400, detail=openai_error(
            "'model' and 'messages' are required.", "invalid_request_error"))
    validation_error = validate_chat_messages(messages)
    if validation_error:
        raise HTTPException(status_code=400, detail=openai_error(
            validation_error, "invalid_request_error"))
    stream = bool(body.get("stream", False))

    affinity = affinity_worker_id(request)
    worker = route_or_503(model, affinity)

    if stream and worker_supports_real_streaming(worker):
        payload = {
            "kind": "chat", "model": model, "messages": messages, "stream": True,
            "params": normalize_generation_params(body),
            **extract_tool_call_fields(body),
        }
        job = await REGISTRY.submit_job(worker, "chat", payload, stream=True, request=request)
        return StreamingResponse(
            real_stream_generator(job, model, "chat", request, worker),
            media_type="text/event-stream",
        )

    # Non-streaming, or the chosen worker is currently on the long-poll
    # fallback transport (no true incremental push available there).
    payload = {
        "kind": "chat", "model": model, "messages": messages, "stream": False,
        "params": normalize_generation_params(body),
        **extract_tool_call_fields(body),
    }
    job, result = await run_job_and_wait(worker, "chat", payload, request)
    response_data = format_chat_completion(job.id, model, result)
    log_proxy_request("/v1/chat/completions", "POST", body, response_data, 200, worker.worker_id if worker else None)
    if stream:
        return StreamingResponse(
            fake_sse_stream(lambda: to_stream_chat_chunk(job.id, model, result)),
            media_type="text/event-stream",
        )
    return JSONResponse(response_data)


@app.post("/v1/completions")
async def completions(request: Request, authorization: Optional[str] = Header(None)):
    check_client_key(authorization)
    body = await request.json()
    model = body.get("model")
    prompt = body.get("prompt")
    if not model or prompt is None:
        raise HTTPException(status_code=400, detail=openai_error(
            "'model' and 'prompt' are required.", "invalid_request_error"))
    stream = bool(body.get("stream", False))

    affinity = affinity_worker_id(request)
    worker = route_or_503(model, affinity)

    if stream and worker_supports_real_streaming(worker):
        payload = {
            "kind": "completion", "model": model, "prompt": prompt, "stream": True,
            "params": normalize_generation_params(body),
        }
        job = await REGISTRY.submit_job(worker, "completions", payload, stream=True, request=request)
        return StreamingResponse(
            real_stream_generator(job, model, "completion", request, worker),
            media_type="text/event-stream",
        )

    payload = {
        "kind": "completion", "model": model, "prompt": prompt, "stream": False,
        "params": normalize_generation_params(body),
    }
    job, result = await run_job_and_wait(worker, "completions", payload, request)
    response_data = format_text_completion(job.id, model, result)
    log_proxy_request("/v1/completions", "POST", body, response_data, 200, worker.worker_id if worker else None)
    if stream:
        return StreamingResponse(
            fake_sse_stream(lambda: to_stream_text_chunk(job.id, model, result)),
            media_type="text/event-stream",
        )
    return JSONResponse(response_data)


@app.post("/v1/embeddings")
async def embeddings(request: Request, authorization: Optional[str] = Header(None)):
    """Routes to whichever connected worker advertises the requested
    embedding model, the same way chat/completions does. A worker
    "serves" an embedding model simply by including its id in the
    `models` dict it sent in its hello/register payload -- there is no
    separate capability flag, so any worker (embedding-only, or a
    generation worker that also exposes an embedding model) can serve
    this as long as it knows that model id and returns the shape
    format_embeddings_response() expects (see its docstring).

    Accepts the standard OpenAI request shape:
        {"model": "...", "input": "text" | ["text", ...] | [token_ids, ...]}
    `input` may be a single string, a list of strings, or (per the OpenAI
    spec) a list of pre-tokenized integer arrays -- passed through as-is
    to the worker, which is responsible for interpreting it correctly."""
    check_client_key(authorization)
    body = await request.json()
    model = body.get("model")
    input_ = body.get("input")
    if not model or input_ is None:
        raise HTTPException(status_code=400, detail=openai_error(
            "'model' and 'input' are required.", "invalid_request_error"))

    # Normalize to a list the way OpenAI's own API does internally, so the
    # worker always receives a list regardless of whether the client sent
    # a bare string or an array.
    inputs = input_ if isinstance(input_, list) else [input_]

    affinity = affinity_worker_id(request)
    worker = route_or_503(model, affinity)
    payload = {
        "kind": "embeddings",
        "model": model,
        "input": inputs,
        "encoding_format": body.get("encoding_format", "float"),
        "dimensions": body.get("dimensions"),
    }
    job, result = await run_job_and_wait(worker, "embeddings", payload, request)
    response_data = format_embeddings_response(model, result)
    log_proxy_request("/v1/embeddings", "POST", body, response_data, 200, worker.worker_id if worker else None)
    return JSONResponse(response_data)


@app.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(None)):
    check_client_key(authorization)
    now = int(time.time())
    data = [
        {
            "id": alias,
            "object": "model",
            "created": now,
            "owned_by": "kaggle-worker",
            "context_length": meta.get("context_length"),
        }
        for alias, meta in REGISTRY.all_known_models().items()
    ]
    return {"object": "list", "data": data}


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str, authorization: Optional[str] = Header(None)):
    """OpenAI-compatible model info endpoint. Returns the full metadata a
    connected worker reported for this model id, plus the loaded context
    length (None until the worker's model has actually loaded)."""
    check_client_key(authorization)
    meta = REGISTRY.all_known_models().get(model_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=openai_error(
            f"The model '{model_id}' does not exist or no worker is "
            f"currently serving it.", "invalid_request_error"))
    return {
        "id": model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "kaggle-worker",
        "context_length": meta.get("context_length"),
        "repo": meta.get("repo"),
        "file": meta.get("file"),
        "supports_embeddings": meta.get("supports_embeddings", False),
    }


@app.get("/health")
async def health():
    REGISTRY.cleanup()
    workers_snapshot = [w.snapshot() for w in REGISTRY.all_workers()]
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workers": workers_snapshot,
        "queue_depth": REGISTRY.total_queue_depth(),
        "in_flight_jobs": REGISTRY.total_in_flight(),
    }


@app.get("/kill-all", dependencies=[Depends(require_proxy_shared_secret)])
async def kill_all():
    """Emergency stop button: empties every worker's queue, fails every
    in-flight job across the whole fleet, and tells every worker
    (WS: immediately; long-poll: on its next heartbeat/poll) to
    unconditionally hard-kill and reset its local runner subprocess --
    regardless of which job_id it currently thinks it owns. Meant as a
    manual escape hatch for exactly the failure mode where a wedged
    subprocess never released its local job lock, so per-job cancels for
    later jobs keep getting silently ignored (job_id no longer matches
    whatever the worker thinks is "current") and the worker just sits
    reporting busy forever.

    Bearer token auth required: Authorization: Bearer <worker_shared_secret>."""
    result = await REGISTRY.kill_all()
    logger.warning("kill-all invoked: %s", result)
    return result


@app.get("/worker/{worker_id}/detail")
async def worker_detail(worker_id: str):
    """Everything the dashboard's per-worker detail dialog shows: the
    worker's own snapshot() plus a diagnostic_snapshot() for its 3 most
    recent jobs (queued or in-flight jobs are always included regardless
    of age; only finished jobs are subject to the cap -- see
    REGISTRY.prune_finished_jobs_for_worker, called here so the dialog
    never shows more than 3 finished jobs' worth of history even for a
    worker that's been running a long time). This is what lets an
    operator see, live, whether a streaming job's SSE receiver is still
    considered connected, when it last got a ping through successfully,
    whether GeneratorExit has fired, etc. -- instead of only being able to
    infer it indirectly from worker-side logs."""
    worker = REGISTRY.get(worker_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"unknown worker_id '{worker_id}'")
    REGISTRY.prune_finished_jobs_for_worker(worker, keep=3)
    jobs = sorted(worker.jobs.values(), key=lambda j: j.created_at, reverse=True)[:3]
    return {
        "worker": worker.snapshot(),
        "jobs": [j.diagnostic_snapshot() for j in jobs],
    }


@app.post("/worker/{worker_id}/kill", dependencies=[Depends(require_proxy_shared_secret)])
async def kill_worker(worker_id: str):
    """Per-worker emergency stop: empties THIS worker's queue, fails every
    job it currently owns (queued or in-flight), and tells it to
    unconditionally hard-kill and reset its runner subprocess --
    regardless of which job_id it thinks is current. Scoped equivalent of
    /kill-all for when only one worker in the fleet is wedged/misbehaving
    and the rest should keep serving traffic undisturbed. This is what the
    dashboard's per-worker "Kill" button calls.

    Bearer token auth required: Authorization: Bearer <worker_shared_secret>."""
    worker = REGISTRY.get(worker_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"unknown worker_id '{worker_id}'")
    result = await REGISTRY.kill_worker(worker, reason=f"manual kill via dashboard/API for '{worker_id}'")
    logger.warning("Per-worker kill invoked for '%s': %s", worker_id, result)
    return result


@app.post("/worker/{worker_id}/set-context", dependencies=[Depends(require_proxy_shared_secret)])
async def set_worker_context(worker_id: str, request: Request):
    """Change the context size (n_ctx) a worker's model is loaded with.
    There's no way to resize a live llama_context in place, so this tells
    the worker to hard-kill its current runner subprocess and respawn it
    with the new n_ctx -- any job that subprocess was running is aborted
    the same way a kill_all reset would abort it. This is what the
    dashboard's per-worker context-size field + "Set" button calls.

    Body: {"n_ctx": <int>}

    Bearer token auth required: Authorization: Bearer <worker_shared_secret>."""
    worker = REGISTRY.get(worker_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"unknown worker_id '{worker_id}'")
    body = await request.json()
    n_ctx = body.get("n_ctx")
    if not isinstance(n_ctx, int) or n_ctx <= 0:
        raise HTTPException(status_code=400, detail="n_ctx must be a positive integer")
    result = await REGISTRY.set_worker_context(worker, n_ctx)
    logger.warning("Context change requested for '%s': n_ctx=%d", worker_id, n_ctx)
    return result


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    if not CONFIG["dashboard"].get("enabled", True):
        raise HTTPException(status_code=404)
    refresh = CONFIG["dashboard"].get("refresh_seconds", 5)
    workers = REGISTRY.all_workers()
    workers_sorted = sorted(workers, key=lambda w: w.worker_id)
    total_queue = REGISTRY.total_queue_depth()
    total_in_flight = REGISTRY.total_in_flight()
    online_count = sum(1 for w in workers if w.is_online())

    html = f"""
    <html><head>
    <title>Multi-Worker Proxy Dashboard</title>
    <style>
        body {{ font-family: monospace; background:#0d1117; color:#c9d1d9; padding:2rem; }}
        .ok {{ color:#3fb950; }} .bad {{ color:#f85149; }}
        table {{ border-collapse: collapse; width: 100%; }}
        td, th {{ padding: 6px 12px; text-align:left; border-bottom: 1px solid #21262d; }}
        th {{ color: #8b949e; text-transform: uppercase; font-size: 0.8em; }}
        .summary td {{ padding: 4px 12px; }}
        h2 {{ margin-bottom: 0.2em; }}
        .sub {{ color: #8b949e; margin-top:0; }}
        .kill-btn {{
            background:#f85149; color:#fff; border:none; border-radius:4px;
            padding:4px 10px; cursor:pointer; font-family: monospace; font-size:0.85em;
        }}
        .kill-btn:hover {{ background:#da3633; }}
        .kill-btn:disabled {{ background:#6e2c2a; cursor:default; }}
        .ctx-input {{
            width: 90px; background:#0d1117; color:#c9d1d9; border:1px solid #30363d;
            border-radius:4px; padding:3px 6px; font-family: monospace; font-size:0.85em;
        }}
        .ctx-btn {{
            background:#238636; color:#fff; border:none; border-radius:4px;
            padding:4px 10px; cursor:pointer; font-family: monospace; font-size:0.85em;
            margin-left: 4px;
        }}
        .ctx-btn:hover {{ background:#2ea043; }}
        .kill-all-btn {{
            background:#f85149; color:#fff; border:none; border-radius:4px;
            padding:8px 16px; cursor:pointer; font-family: monospace; font-size:0.95em;
            margin-top: 0.5em;
        }}
        .kill-all-btn:hover {{ background:#da3633; }}
        #status-msg {{ color:#8b949e; margin-left: 1em; }}
        .worker-row {{ cursor: pointer; }}
        .worker-row:hover {{ background: #161b22; }}
        #detail-overlay {{
            display:none; position:fixed; inset:0; background:rgba(0,0,0,0.6);
            z-index: 10;
        }}
        #detail-dialog {{
            display:none; position:fixed; top:8%; left:50%; transform:translateX(-50%);
            width:min(760px, 90vw); max-height:80vh; overflow-y:auto;
            background:#0d1117; border:1px solid #30363d; border-radius:8px;
            padding:1.5rem; z-index:11;
        }}
        #detail-dialog h3 {{ margin-top:0; }}
        #detail-dialog .close-btn {{
            float:right; background:none; border:none; color:#8b949e;
            font-size:1.2em; cursor:pointer;
        }}
        #detail-dialog table {{ margin-top: 0.5em; }}
        #detail-dialog td:first-child {{ color:#8b949e; white-space:nowrap; }}
        .sig-ok {{ color:#3fb950; }} .sig-bad {{ color:#f85149; }} .sig-warn {{ color:#d29922; }}
        .job-block {{ border-top: 1px solid #21262d; margin-top: 1em; padding-top: 0.8em; }}
    </style></head><body>
    <h2>GGUF Kaggle Multi-Worker Proxy Dashboard</h2>
    <p class="sub">{online_count}/{len(workers)} workers online &middot;
       total queue depth {total_queue} &middot; total in-flight {total_in_flight}</p>
    <table>
      <tr>
        <th>Worker ID</th><th>Online</th><th>Transport</th><th>Status</th>
        <th>Current Model</th><th>Context Size (n_ctx)</th><th>Known Models</th><th>In-Flight</th>
        <th>Queue</th><th>GPU</th><th>Last HB (s)</th><th>Action</th>
      </tr>
      <tr><td colspan="12">Loading...</td></tr>
    </table>
    <button class="kill-all-btn" onclick="killAll()">Kill ALL Workers</button>
    <span id="status-msg"></span>

    <div id="detail-overlay" onclick="closeDetail()"></div>
    <div id="detail-dialog">
        <button class="close-btn" onclick="closeDetail()">&times;</button>
        <h3 id="detail-title">Worker detail</h3>
        <div id="detail-body">Loading…</div>
    </div>

    <script>
        const refreshSeconds = {refresh};

        document.addEventListener("DOMContentLoaded", () => {{
            updateDashboard();
        }});

        async function updateDashboard() {{
            try {{
                const resp = await fetch('/health');
                if (!resp.ok) return;
                const data = await resp.json();

                // Update header stats
                const onlineCount = data.workers.filter(w => w.online).length;
                const sub = document.querySelector('.sub');
                if (sub) {{
                    sub.innerHTML = `${{onlineCount}}/${{data.workers.length}} workers online &middot; ` +
                                    `total queue depth ${{data.queue_depth}} &middot; total in-flight ${{data.in_flight_jobs}}`;
                }}

                // Update table
                const tbody = document.querySelector('table');
                if (!tbody) return;

                if (data.workers.length === 0) {{
                    tbody.innerHTML = `
                      <tr>
                        <th>Worker ID</th><th>Online</th><th>Transport</th><th>Status</th>
                        <th>Current Model</th><th>Context Size (n_ctx)</th><th>Known Models</th><th>In-Flight</th>
                        <th>Queue</th><th>GPU</th><th>Last HB (s)</th><th>Action</th>
                      </tr>
                      <tr><td colspan="12">No workers have registered yet.</td></tr>
                    `;
                    return;
                }}

                // Keep the header
                const headerHtml = `
                  <tr>
                    <th>Worker ID</th><th>Online</th><th>Transport</th><th>Status</th>
                    <th>Current Model</th><th>Context Size (n_ctx)</th><th>Known Models</th><th>In-Flight</th>
                    <th>Queue</th><th>GPU</th><th>Last HB (s)</th><th>Action</th>
                  </tr>
                `;

                let rowsHtml = '';
                const sortedWorkers = data.workers.sort((a, b) => a.worker_id.localeCompare(b.worker_id));

                for (const snap of sortedWorkers) {{
                    const statusClass = snap.online ? "ok" : "bad";
                    const gpu = snap.gpu_stats || {{}};
                    const gpuStr = gpu.total_mb ? `${{gpu.used_mb || '?'}}/${{gpu.total_mb}} MB (${{gpu.utilization_percent || '?'}}%)` : "—";
                    const nCtxStr = snap.n_ctx ? snap.n_ctx.toLocaleString() : "—";
                    const wid = snap.worker_id;
                    const knownModels = snap.known_models.join(', ') || '(none reported yet)';

                    // We need to preserve the input value if it's currently focused or has a value
                    let currentInputValue = '';
                    const existingInput = document.getElementById(`ctx-input-${{wid}}`);
                    if (existingInput) {{
                        currentInputValue = existingInput.value;
                    }}

                    rowsHtml += `
                      <tr class="worker-row" onclick="showDetail('${{wid}}')">
                        <td>${{wid}}</td>
                        <td class="${{statusClass}}">${{snap.online}}</td>
                        <td>${{snap.transport}}</td>
                        <td>${{snap.status}}</td>
                        <td>${{snap.current_model || '—'}}</td>
                        <td onclick="event.stopPropagation()">
                          <input type="number" class="ctx-input" id="ctx-input-${{wid}}"
                                 placeholder="${{nCtxStr}}" min="1" step="1" value="${{currentInputValue}}" />
                          <button class="ctx-btn" onclick="setContext('${{wid}}')">Set</button>
                        </td>
                        <td>${{knownModels}}</td>
                        <td>${{snap.in_flight_jobs}}</td>
                        <td>${{snap.queue_depth}}</td>
                        <td>${{gpuStr}}</td>
                        <td>${{snap.last_heartbeat_age_seconds !== null ? snap.last_heartbeat_age_seconds : 'null'}}</td>
                        <td><button class="kill-btn" onclick="event.stopPropagation(); killWorker('${{wid}}')">Kill</button></td>
                      </tr>
                    `;
                }}

                // Determine what has focus
                const activeElement = document.activeElement;
                let activeId = null;
                let selectionStart = null;
                let selectionEnd = null;
                if (activeElement && activeElement.tagName === 'INPUT') {{
                    activeId = activeElement.id;
                    try {{
                        selectionStart = activeElement.selectionStart;
                        selectionEnd = activeElement.selectionEnd;
                    }} catch (e) {{}}
                }}

                tbody.innerHTML = headerHtml + rowsHtml;

                // Restore focus
                if (activeId) {{
                    const restoredInput = document.getElementById(activeId);
                    if (restoredInput) {{
                        restoredInput.focus();
                        try {{
                            if (selectionStart !== null && selectionEnd !== null) {{
                                restoredInput.setSelectionRange(selectionStart, selectionEnd);
                            }}
                        }} catch (e) {{}}
                    }}
                }}
            }} catch (e) {{
                console.error("Dashboard update failed:", e);
            }}
        }}

        async function killWorker(workerId) {{
            if (!confirm('Kill worker "' + workerId + '"? This empties its entire ' +
                         'queue, fails every job it currently owns, and hard-resets ' +
                         'its runner subprocess. This cannot be undone.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Killing ' + workerId + '...';
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(workerId) + '/kill', {{
                    method: 'POST'
                }});
                const data = await resp.json();
                if (!resp.ok) {{
                    msg.textContent = 'Error: ' + (data.detail || resp.statusText);
                    return;
                }}
                msg.textContent = 'Killed ' + workerId + ' (' + data.jobs_cancelled + ' jobs cancelled).';
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        async function setContext(workerId) {{
            const input = document.getElementById('ctx-input-' + workerId);
            const nCtx = parseInt(input.value, 10);
            if (!nCtx || nCtx <= 0) {{
                alert('Enter a positive context size (number of tokens) first.');
                return;
            }}
            if (!confirm('Reload worker "' + workerId + '" with n_ctx=' + nCtx + '? ' +
                         'This will safely finish any job it is currently running, ' +
                         'then reload the model with the new context size.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Setting context size for ' + workerId + '...';
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(workerId) + '/set-context', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ n_ctx: nCtx }})
                }});
                const data = await resp.json();
                if (!resp.ok) {{
                    msg.textContent = 'Error: ' + (data.detail || resp.statusText);
                    return;
                }}
                msg.textContent = 'Context size for ' + workerId + ' set to ' + nCtx + '.';
                input.value = ''; // clear input on success
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        async function killAll() {{
            if (!confirm('Kill ALL workers? This empties every queue, fails every ' +
                         'in-flight job across the whole fleet, and hard-resets every ' +
                         'runner subprocess. This cannot be undone.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Killing all workers...';
            try {{
                const resp = await fetch('/kill-all');
                const data = await resp.json();
                msg.textContent = 'Killed all workers (' + data.jobs_cancelled + ' jobs cancelled).';
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        let detailOpen = false;
        let detailWorkerId = null;
        let detailPollTimer = null;

        function fmtAge(seconds) {{
            if (seconds === null || seconds === undefined) return 'never';
            return seconds.toFixed(1) + 's ago';
        }}

        function renderJob(job) {{
            // Green = signal fired and looks healthy, yellow = signal hasn't
            // fired yet but stream is young, red = signal notably absent
            // given how long the job's been running.
            const age = job.age_seconds ?? 0;
            const streamActiveCls = job.stream_response_active ? 'sig-ok' : 'sig-warn';
            let pingCls = 'sig-warn';
            if (job.last_ping_ok_age_seconds !== null && job.last_ping_ok_age_seconds !== undefined) {{
                pingCls = job.last_ping_ok_age_seconds < 5 ? 'sig-ok' : 'sig-bad';
            }} else if (job.stream_response_active && age > 5) {{
                pingCls = 'sig-bad';
            }}
            const genExitCls = job.generator_exit_at ? 'sig-warn' : '';
            const disconnCls = job.last_is_disconnected_result ? 'sig-bad'
                              : (job.last_is_disconnected_result === false ? 'sig-ok' : '');
            return `
                <div class="job-block">
                  <table>
                    <tr><td>Job ID</td><td>${{job.job_id}}</td></tr>
                    <tr><td>Kind / streaming</td><td>${{job.kind}} / ${{job.stream}}</td></tr>
                    <tr><td>Age</td><td>${{age.toFixed(1)}}s</td></tr>
                    <tr><td>Done / abandoned / cancel requested</td>
                        <td>${{job.done}} / ${{job.abandoned}} / ${{job.cancel_requested}}</td></tr>
                    <tr><td>Stream receiver connected</td>
                        <td class="${{streamActiveCls}}">${{job.stream_response_active}}
                        ${{job.stream_response_active ? '' : '(not streaming yet, or non-streaming job)'}}</td></tr>
                    <tr><td>Pings sent / ok / failed</td>
                        <td>${{job.stream_ping_sent_count}} / ${{job.stream_ping_ok_count}} / ${{job.stream_ping_failed_count}}</td></tr>
                    <tr><td>Last ping ok</td>
                        <td class="${{pingCls}}">${{fmtAge(job.last_ping_ok_age_seconds)}}</td></tr>
                    <tr><td>Last ping failed</td><td>${{job.last_ping_failed_at ? 'yes, at ' + new Date(job.last_ping_failed_at * 1000).toLocaleTimeString() : 'no'}}</td></tr>
                    <tr><td>GeneratorExit fired</td>
                        <td class="${{genExitCls}}">${{job.generator_exit_at ? fmtAge(job.generator_exit_age_seconds) : 'no'}}</td></tr>
                    <tr><td>Last is_disconnected() check</td>
                        <td class="${{disconnCls}}">${{job.last_is_disconnected_result === null || job.last_is_disconnected_result === undefined ? 'never checked' : (job.last_is_disconnected_result + ', ' + fmtAge(job.last_is_disconnected_check_age_seconds))}}</td></tr>
                    <tr><td>Last token activity (from worker)</td><td>${{fmtAge(job.last_activity_age_seconds)}}</td></tr>
                    <tr><td>Last successful write (to client)</td><td>${{fmtAge(job.last_client_write_age_seconds)}}</td></tr>
                  </table>
                </div>`;
        }}

        async function refreshDetail() {{
            if (!detailOpen || !detailWorkerId) return;
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(detailWorkerId) + '/detail');
                if (!resp.ok) {{
                    document.getElementById('detail-body').textContent = 'Worker no longer found.';
                    return;
                }}
                const data = await resp.json();
                const body = document.getElementById('detail-body');
                if (!data.jobs.length) {{
                    body.innerHTML = '<p>No jobs (queued or in-flight) currently tracked for this worker.</p>';
                    return;
                }}
                body.innerHTML = data.jobs.map(renderJob).join('');
            }} catch (e) {{
                document.getElementById('detail-body').textContent = 'Fetch failed: ' + e;
            }}
        }}

        function showDetail(workerId) {{
            detailOpen = true;
            detailWorkerId = workerId;
            document.getElementById('detail-title').textContent = 'Worker: ' + workerId;
            document.getElementById('detail-overlay').style.display = 'block';
            document.getElementById('detail-dialog').style.display = 'block';
            refreshDetail();
            detailPollTimer = setInterval(refreshDetail, 1000);
        }}

        function closeDetail() {{
            detailOpen = false;
            detailWorkerId = null;
            document.getElementById('detail-overlay').style.display = 'none';
            document.getElementById('detail-dialog').style.display = 'none';
            if (detailPollTimer) {{
                clearInterval(detailPollTimer);
                detailPollTimer = null;
            }}
        }}

        // Poll for updates without reloading the page so user input isn't lost
        setInterval(() => {{
            if (!detailOpen) {{
                updateDashboard();
            }}
        }}, refreshSeconds * 1000);
    </script>
    </body></html>
    """
    return HTMLResponse(html)


###############################################################################
# Proxy Request Logs Endpoint (Bearer Token Auth)
###############################################################################

@app.get("/api/proxy-logs", dependencies=[Depends(require_proxy_shared_secret)])
async def get_proxy_logs():
    """Get the last 3 request/response logs with token counts."""
    return {"logs": get_proxy_logs()}


###############################################################################
# Dashboard Endpoint with Bearer Token Auth (HTML)
###############################################################################

@app.get("/dashboard", response_class=HTMLResponse, dependencies=[Depends(require_proxy_shared_secret)])
async def dashboard_with_auth():
    if not CONFIG["dashboard"].get("enabled", True):
        raise HTTPException(status_code=404)
    refresh = CONFIG["dashboard"].get("refresh_seconds", 5)
    workers = REGISTRY.all_workers()
    workers_sorted = sorted(workers, key=lambda w: w.worker_id)
    total_queue = REGISTRY.total_queue_depth()
    total_in_flight = REGISTRY.total_in_flight()
    online_count = sum(1 for w in workers if w.is_online())

    html = f"""
    <html><head>
    <title>Multi-Worker Proxy Dashboard</title>
    <style>
        body {{ font-family: monospace; background:#0d1117; color:#c9d1d9; padding:2rem; }}
        .ok {{ color:#3fb950; }} .bad {{ color:#f85149; }}
        table {{ border-collapse: collapse; width: 100%; }}
        td, th {{ padding: 6px 12px; text-align:left; border-bottom: 1px solid #21262d; }}
        th {{ color: #8b949e; text-transform: uppercase; font-size: 0.8em; }}
        .summary td {{ padding: 4px 12px; }}
        h2 {{ margin-bottom: 0.2em; }}
        .sub {{ color: #8b949e; margin-top:0; }}
        .kill-btn {{
            background:#f85149; color:#fff; border:none; border-radius:4px;
            padding:4px 10px; cursor:pointer; font-family: monospace; font-size:0.85em;
        }}
        .kill-btn:hover {{ background:#da3633; }}
        .kill-btn:disabled {{ background:#6e2c2a; cursor:default; }}
        .ctx-input {{
            width: 90px; background:#0d1117; color:#c9d1d9; border:1px solid #30363d;
            border-radius:4px; padding:3px 6px; font-family: monospace; font-size:0.85em;
        }}
        .ctx-btn {{
            background:#238636; color:#fff; border:none; border-radius:4px;
            padding:4px 10px; cursor:pointer; font-family: monospace; font-size:0.85em;
            margin-left: 4px;
        }}
        .ctx-btn:hover {{ background:#2ea043; }}
        .kill-all-btn {{
            background:#f85149; color:#fff; border:none; border-radius:4px;
            padding:8px 16px; cursor:pointer; font-family: monospace; font-size:0.95em;
            margin-top: 0.5em;
        }}
        .kill-all-btn:hover {{ background:#da3633; }}
        #status-msg {{ color:#8b949e; margin-left: 1em; }}
        .worker-row {{ cursor: pointer; }}
        .worker-row:hover {{ background: #161b22; }}
        #detail-overlay {{
            display:none; position:fixed; inset:0; background:rgba(0,0,0,0.6);
            z-index: 10;
        }}
        #detail-dialog {{
            display:none; position:fixed; top:8%; left:50%; transform:translateX(-50%);
            width:min(760px, 90vw); max-height:80vh; overflow-y:auto;
            background:#0d1117; border:1px solid #30363d; border-radius:8px;
            padding:1.5rem; z-index:11;
        }}
        #detail-dialog h3 {{ margin-top:0; }}
        #detail-dialog .close-btn {{
            float:right; background:none; border:none; color:#8b949e;
            font-size:1.2em; cursor:pointer;
        }}
        #detail-dialog table {{ margin-top: 0.5em; }}
        #detail-dialog td:first-child {{ color:#8b949e; white-space:nowrap; }}
        .sig-ok {{ color:#3fb950; }} .sig-bad {{ color:#f85149; }} .sig-warn {{ color:#d29922; }}
        .job-block {{ border-top: 1px solid #21262d; margin-top: 1em; padding-top: 0.8em; }}
    </style></head><body>
    <h2>GGUF Kaggle Multi-Worker Proxy Dashboard</h2>
    <p class="sub">{online_count}/{len(workers)} workers online &middot;
       total queue depth {total_queue} &middot; total in-flight {total_in_flight}</p>
    <table>
      <tr>
        <th>Worker ID</th><th>Online</th><th>Transport</th><th>Status</th>
        <th>Current Model</th><th>Context Size (n_ctx)</th><th>Known Models</th><th>In-Flight</th>
        <th>Queue</th><th>GPU</th><th>Last HB (s)</th><th>Action</th>
      </tr>
      <tr><td colspan="12">Loading...</td></tr>
    </table>
    <button class="kill-all-btn" onclick="killAll()">Kill ALL Workers</button>
    <span id="status-msg"></span>

    <div id="detail-overlay" onclick="closeDetail()"></div>
    <div id="detail-dialog">
        <button class="close-btn" onclick="closeDetail()">&times;</button>
        <h3 id="detail-title">Worker detail</h3>
        <div id="detail-body">Loading…</div>
    </div>

    <script>
        const refreshSeconds = {refresh};

        document.addEventListener("DOMContentLoaded", () => {{
            updateDashboard();
        }});

        async function updateDashboard() {{
            try {{
                const resp = await fetch('/health');
                if (!resp.ok) return;
                const data = await resp.json();

                const tbody = document.querySelector('table tbody') || document.querySelector('table');
                let headerHtml = '';
                let rowsHtml = '';

                if (data.workers) {{
                    data.workers.forEach(snap => {{
                        const statusClass = snap.online ? 'ok' : 'bad';
                        const gpuStr = snap.gpu_name ? `${{snap.gpu_name}} (${{snap.gpu_util}}%, ${{snap.gpu_mem_used}}MB/${{snap.gpu_mem_total}}MB)` : '—';
                        const nCtxStr = snap.n_ctx ? snap.n_ctx.toLocaleString() : '—';
                        const wid = snap.worker_id;
                        const knownModels = snap.known_models.join(', ') || '(none reported yet)';

                        let currentInputValue = '';
                        const existingInput = document.getElementById(`ctx-input-${{wid}}`);
                        if (existingInput) {{
                            currentInputValue = existingInput.value;
                        }}

                        rowsHtml += `
                          <tr class="worker-row" onclick="showDetail('${{wid}}')">
                            <td>${{wid}}</td>
                            <td class="${{statusClass}}">${{snap.online}}</td>
                            <td>${{snap.transport}}</td>
                            <td>${{snap.status}}</td>
                            <td>${{snap.current_model || '—'}}</td>
                            <td onclick="event.stopPropagation()">
                              <input type="number" class="ctx-input" id="ctx-input-${{wid}}"
                                     placeholder="${{nCtxStr}}" min="1" step="1" value="${{currentInputValue}}" />
                              <button class="ctx-btn" onclick="setContext('${{wid}}')">Set</button>
                            </td>
                            <td>${{knownModels}}</td>
                            <td>${{snap.in_flight_jobs}}</td>
                            <td>${{snap.queue_depth}}</td>
                            <td>${{gpuStr}}</td>
                            <td>${{snap.last_heartbeat_age_seconds !== null ? snap.last_heartbeat_age_seconds : 'null'}}</td>
                            <td><button class="kill-btn" onclick="event.stopPropagation(); killWorker('${{wid}}')">Kill</button></td>
                          </tr>
                        `;
                    }});
                }}

                const activeElement = document.activeElement;
                let activeId = null;
                let selectionStart = null;
                let selectionEnd = null;
                if (activeElement && activeElement.tagName === 'INPUT') {{
                    activeId = activeElement.id;
                    try {{
                        selectionStart = activeElement.selectionStart;
                        selectionEnd = activeElement.selectionEnd;
                    }} catch (e) {{}}
                }}

                tbody.innerHTML = headerHtml + rowsHtml;

                if (activeId) {{
                    const restoredInput = document.getElementById(activeId);
                    if (restoredInput) {{
                        restoredInput.focus();
                        try {{
                            if (selectionStart !== null && selectionEnd !== null) {{
                                restoredInput.setSelectionRange(selectionStart, selectionEnd);
                            }}
                        }} catch (e) {{}}
                    }}
                }}
            }} catch (e) {{
                console.error("Dashboard update failed:", e);
            }}
        }}

        async function killWorker(workerId) {{
            if (!confirm('Kill worker "' + workerId + '"? This empties its entire ' +
                         'queue, fails every job it currently owns, and hard-resets ' +
                         'its runner subprocess. This cannot be undone.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Killing ' + workerId + '...';
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(workerId) + '/kill', {{
                    method: 'POST',
                    headers: {{ 'Authorization': 'Bearer ' + getSecret() }}
                }});
                const data = await resp.json();
                if (!resp.ok) {{
                    msg.textContent = 'Error: ' + (data.detail || resp.statusText);
                    return;
                }}
                msg.textContent = 'Killed ' + workerId + ' (' + data.jobs_cancelled + ' jobs cancelled).';
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        async function setContext(workerId) {{
            const input = document.getElementById('ctx-input-' + workerId);
            const nCtx = parseInt(input.value, 10);
            if (!nCtx || nCtx <= 0) {{
                alert('Enter a positive context size (number of tokens) first.');
                return;
            }}
            if (!confirm('Reload worker "' + workerId + '" with n_ctx=' + nCtx + '? ' +
                         'This will safely finish any job it is currently running, ' +
                         'then reload the model with the new context size.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Setting context size for ' + workerId + '...';
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(workerId) + '/set-context', {{
                    method: 'POST',
                    headers: {{
                        'Content-Type': 'application/json',
                        'Authorization': 'Bearer ' + getSecret()
                    }},
                    body: JSON.stringify({{ n_ctx: nCtx }})
                }});
                const data = await resp.json();
                if (!resp.ok) {{
                    msg.textContent = 'Error: ' + (data.detail || resp.statusText);
                    return;
                }}
                msg.textContent = 'Context size for ' + workerId + ' set to ' + nCtx + '.';
                input.value = ''; // clear input on success
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        async function killAll() {{
            if (!confirm('Kill ALL workers? This empties every queue, fails every ' +
                         'in-flight job across the whole fleet, and hard-resets every ' +
                         'runner subprocess. This cannot be undone.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Killing all workers...';
            try {{
                const resp = await fetch('/kill-all', {{
                    headers: {{ 'Authorization': 'Bearer ' + getSecret() }}
                }});
                const data = await resp.json();
                msg.textContent = 'Killed all workers (' + data.jobs_cancelled + ' jobs cancelled).';
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        function getSecret() {{
            // Try to get from localStorage, or prompt
            let secret = localStorage.getItem('proxy_secret');
            if (!secret) {{
                secret = prompt('Enter proxy shared secret (worker_shared_secret):');
                if (secret) localStorage.setItem('proxy_secret', secret);
            }}
            return secret;
        }}

        let detailOpen = false;
        let detailWorkerId = null;
        let detailPollTimer = null;

        function fmtAge(seconds) {{
            if (seconds === null || seconds === undefined) return 'never';
            return seconds.toFixed(1) + 's ago';
        }}

        function renderJob(job) {{
            let statusClass = 'ok';
            if (job.status === 'failed') statusClass = 'bad';
            else if (job.status === 'queued' || job.status === 'running') statusClass = 'sig-warn';

            return `
              <div class="job-block">
                <strong>Job ID:</strong> ${{job.id}}<br/>
                <strong>Type:</strong> ${{job.kind}}<br/>
                <strong>Status:</strong> <span class="${{statusClass}}">${{job.status}}</span><br/>
                <strong>Created:</strong> ${{new Date(job.created_at * 1000).toLocaleTimeString()}}<br/>
                <strong>Started:</strong> ${{job.started_at ? new Date(job.started_at * 1000).toLocaleTimeString() : '—'}}<br/>
                <strong>Finished:</strong> ${{job.finished_at ? new Date(job.finished_at * 1000).toLocaleTimeString() : '—'}}<br/>
                <strong>Model:</strong> ${{job.model}}<br/>
                <strong>Error:</strong> ${{job.error || '—'}}<br/>
                <strong>Usage:</strong> ${{job.usage ? JSON.stringify(job.usage) : '—'}}
              </div>
            `;
        }}

        async function refreshDetail() {{
            if (!detailWorkerId) return;
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(detailWorkerId) + '/detail');
                const data = await resp.json();
                const body = document.getElementById('detail-body');
                if (!data.jobs.length) {{
                    body.innerHTML = '<p>No jobs (queued or in-flight) currently tracked for this worker.</p>';
                    return;
                }}
                body.innerHTML = data.jobs.map(renderJob).join('');
            }} catch (e) {{
                document.getElementById('detail-body').textContent = 'Fetch failed: ' + e;
            }}
        }}

        function showDetail(workerId) {{
            detailOpen = true;
            detailWorkerId = workerId;
            document.getElementById('detail-title').textContent = 'Worker: ' + workerId;
            document.getElementById('detail-overlay').style.display = 'block';
            document.getElementById('detail-dialog').style.display = 'block';
            refreshDetail();
            detailPollTimer = setInterval(refreshDetail, 1000);
        }}

        function closeDetail() {{
            detailOpen = false;
            detailWorkerId = null;
            document.getElementById('detail-overlay').style.display = 'none';
            document.getElementById('detail-dialog').style.display = 'none';
            if (detailPollTimer) {{
                clearInterval(detailPollTimer);
                detailPollTimer = null;
            }}
        }}

        // Poll for updates without reloading the page so user input isn't lost
        setInterval(() => {{
            if (!detailOpen) {{
                updateDashboard();
            }}
        }}, refreshSeconds * 1000);
    </script>
    </body></html>
    """
    return HTMLResponse(html)


# --------------------------------------------------------------------------- #
# Worker registration payload (shared by WS hello and long-poll register)
# --------------------------------------------------------------------------- #


def apply_worker_hello(worker: WorkerState, models: dict, transport: str) -> None:
    worker.models = models or {}
    worker.transport = transport
    worker.status = "idle"
    worker.touch()
    logger.info("Worker '%s' registered via %s. Models: %s",
                worker.worker_id, transport, list(worker.models.keys()))


# --------------------------------------------------------------------------- #
# WebSocket transport (primary)
# --------------------------------------------------------------------------- #


@app.websocket("/worker/ws")
async def worker_ws(websocket: WebSocket):
    await websocket.accept()
    authed = False
    worker_id = None
    worker: Optional[WorkerState] = None
    try:
        # First message must be an auth/hello frame.
        hello_raw = await asyncio.wait_for(websocket.receive_text(), timeout=15)
        hello = json.loads(hello_raw)
        if hello.get("type") != "hello":
            await websocket.close(code=4001)
            return
        worker_id = hello.get("worker_id")
        if not worker_id:
            await websocket.send_text(json.dumps({
                "type": "auth_failed", "reason": "worker_id is required",
            }))
            await websocket.close(code=4001)
            return
        timestamp = hello.get("timestamp", "")
        signature = hello.get("signature", "")
        if not verify_worker_auth(worker_id, timestamp, signature):
            await websocket.send_text(json.dumps({"type": "auth_failed"}))
            await websocket.close(code=4003)
            return

        worker = await REGISTRY.get_or_create(worker_id)

        if worker.is_online() and worker.ws is not None:
            # This specific worker_id already has an active connection --
            # reject the new one rather than silently stealing the slot.
            # (Unlike the single-worker reference, DIFFERENT worker_ids are
            # always allowed to be active simultaneously; this check only
            # guards against the same worker_id double-connecting.)
            await websocket.send_text(json.dumps({
                "type": "auth_failed",
                "reason": f"worker_id '{worker_id}' already has an active connection",
            }))
            await websocket.close(code=4009)
            return

        authed = True
        worker.ws = websocket
        apply_worker_hello(worker, hello.get("models", {}), "ws")
        await websocket.send_text(json.dumps({"type": "hello_ack"}))

        heartbeat_timeout = CONFIG["websocket"]["heartbeat_timeout_seconds"]

        # worker.lock guards every websocket.send_text() for the rest of
        # this connection's life. dispatcher() below runs as its own
        # asyncio task and pushes "job" frames whenever work is queued,
        # the main recv loop (further down) concurrently sends
        # "heartbeat_ack" frames, and request_cancel() (WorkerState, above)
        # can push an out-of-band "cancel" frame at any moment from a
        # third task entirely -- all three write to the SAME websocket.
        # Unserialized concurrent send_text() calls can interleave partial
        # frames on the wire, corrupting the connection. That corruption
        # (not real network jitter) is what was showing up as spurious
        # "worker disconnected mid-request" / keepalive-timeout failures on
        # the worker side during active streaming. Every send from here on
        # must go through send() below instead of calling
        # websocket.send_text() directly.
        async def send(obj: dict) -> None:
            async with worker.lock:
                await websocket.send_text(json.dumps(obj))

        async def dispatcher(w: WorkerState):
            """Pulls jobs off THIS worker's queue and pushes them to it one
            at a time (a single GGUF backend processes one request at a
            time), waiting for the result before moving on. For streaming
            jobs, 'done' means the worker sent stream_done/error -- the
            individual tokens themselves are delivered separately via the
            job's stream_queue and consumed directly by the SSE response."""
            while True:
                job = await REGISTRY.wait_next_for_delivery(w, timeout=5)
                if job is None:
                    if not w.is_online() or w.ws is not websocket:
                        return
                    continue
                w.status = "busy"
                try:
                    await send({
                        "type": "job",
                        "job_id": job.id,
                        "payload": job.payload,
                    })
                except Exception as e:
                    await REGISTRY.requeue_or_fail(w, job, f"send failed: {e}")
                    return
                # Wait for the job's future to resolve. The window is
                # rolling (based on last_activity_at) rather than a single
                # fixed deadline, so a long but actively-streaming
                # generation doesn't get killed just for taking a while.
                # Note: job.liveness_task resolves job.done_event immediately
                # (not after job.timeout) the moment it detects no live
                # return path, so an abandoned job falls out of this loop
                # on the very next 0.2s tick rather than waiting out the
                # full timeout window.
                while not job.done_event.is_set():
                    await asyncio.sleep(0.2)
                    if not w.is_online() or w.ws is not websocket:
                        break
                    last_activity = job.last_activity_at or job.delivered_at or time.time()
                    if time.time() - last_activity > job.timeout:
                        break
                if not job.done_event.is_set():
                    await REGISTRY.requeue_or_fail(w, job, "worker did not respond in time")
                w.status = "idle"

        dispatcher_task = asyncio.create_task(dispatcher(worker))
        worker.dispatcher_task = dispatcher_task

        try:
            while True:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=heartbeat_timeout)
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "heartbeat":
                    worker.touch()
                    worker.status = msg.get("status", worker.status)
                    worker.current_model = msg.get("current_model", worker.current_model)
                    if "n_ctx" in msg:
                        worker.n_ctx = msg.get("n_ctx")
                    gpu_stats = msg.get("gpu_stats")
                    if isinstance(gpu_stats, dict):
                        worker.gpu_stats = gpu_stats
                    await send({"type": "heartbeat_ack"})
                elif mtype == "ack":
                    worker.touch()  # job delivery acknowledged, nothing else to do
                elif mtype == "result":
                    worker.touch()
                    job_id = msg.get("job_id")
                    REGISTRY.complete(worker, job_id, msg.get("result"), msg.get("error"))
                elif mtype == "stream_chunk":
                    # A single token/delta for an in-progress streaming job.
                    worker.touch()
                    job_id = msg.get("job_id")
                    REGISTRY.mark_activity(worker, job_id)
                    job = worker.jobs.get(job_id)
                    if job is not None and job.stream_queue is not None:
                        chunk = {
                            "delta": msg.get("delta", ""),
                            "finish_reason": msg.get("finish_reason"),
                        }
                        if "tool_calls" in msg:
                            chunk["tool_calls"] = msg["tool_calls"]
                        await job.stream_queue.put(chunk)
                elif mtype == "stream_done":
                    # Streaming job finished successfully -- unblock the SSE
                    # consumer with the end-of-stream sentinel and resolve
                    # the job future (carries aggregated usage, if any).
                    worker.touch()
                    job_id = msg.get("job_id")
                    job = worker.jobs.get(job_id)
                    if job is not None and job.stream_queue is not None:
                        await job.stream_queue.put(None)
                    REGISTRY.complete(worker, job_id, msg.get("result", {}), None)
                elif mtype == "error":
                    # Out-of-band error for a job that may be mid-stream.
                    worker.touch()
                    job_id = msg.get("job_id")
                    job = worker.jobs.get(job_id)
                    if job is not None and job.stream_queue is not None:
                        await job.stream_queue.put({"error": msg.get("error", "unknown error")})
                        await job.stream_queue.put(None)
                    REGISTRY.complete(worker, job_id, None, msg.get("error", "unknown error"))
                elif mtype == "models_update":
                    worker.models = msg.get("models", worker.models)
                else:
                    logger.debug("Unknown WS message type from worker '%s': %s",
                                worker_id, mtype)
        finally:
            dispatcher_task.cancel()

    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    except Exception as e:
        logger.warning("Worker '%s' WS session error: %s", worker_id, e)
    finally:
        if authed and worker is not None and worker.ws is websocket:
            worker.ws = None
            worker.transport = None
            # Mark offline THE INSTANT the socket is gone -- don't wait for
            # worker_offline_after_seconds. The dispatcher task tied to this
            # connection has already been cancelled above, so nothing will
            # ever pull queued jobs or resolve in-flight ones for this
            # connection; without this, is_online() would keep reporting
            # True for up to worker_offline_after_seconds, so new requests
            # would be routed to it and then hang, and any job that was
            # already delivered would just sit until its own (much longer)
            # per-job timeout expired. mark_offline() also stamps
            # disconnected_at, which starts the reconnect-grace clock used
            # by the watchdog to decide when to cancel remaining jobs and
            # remove this worker entirely if it never comes back.
            worker.mark_offline()
            logger.info("Worker '%s' disconnected from WebSocket.", worker_id)
            await REGISTRY.fail_in_flight_jobs_for_worker(
                worker, "worker disconnected mid-request")


# --------------------------------------------------------------------------- #
# Long-poll transport (fallback)
# --------------------------------------------------------------------------- #


@app.post("/worker/register")
async def worker_register(request: Request):
    body = await request.json()
    worker_id = body.get("worker_id")
    if not worker_id:
        raise HTTPException(status_code=400, detail="worker_id is required")
    if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
        raise HTTPException(status_code=401, detail="bad worker signature")

    worker = await REGISTRY.get_or_create(worker_id)
    if worker.is_online() and worker.transport == "ws":
        # This worker_id already has a live WebSocket connection; don't let
        # a stray long-poll registration for the same id silently steal or
        # confuse routing. Other worker_ids are unaffected.
        raise HTTPException(status_code=409, detail=(
            f"worker_id '{worker_id}' already has an active WebSocket connection"))
    apply_worker_hello(worker, body.get("models", {}), "poll")
    return {"status": "registered"}


@app.get("/worker/poll")
async def worker_poll(worker_id: str, timestamp: str, signature: str):
    if not verify_worker_auth(worker_id, timestamp, signature):
        raise HTTPException(status_code=401, detail="bad worker signature")
    worker = REGISTRY.get(worker_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=(
            "worker_id not registered -- call /worker/register first"))
    worker.touch()
    if worker.transport != "ws":
        worker.transport = "poll"
    worker.status = "idle"
    if worker.pending_kill_all:
        worker.pending_kill_all = False
        return {"job": None, "kill_all": True}
    if worker.pending_reload_n_ctx is not None:
        n_ctx = worker.pending_reload_n_ctx
        worker.pending_reload_n_ctx = None
        return {"job": None, "reload_model": {"n_ctx": n_ctx}}
    job = await REGISTRY.wait_next_for_delivery(
        worker, timeout=CONFIG["long_poll_timeout_seconds"])
    if job is None:
        return {"job": None}
    worker.status = "busy"
    return {"job": {"job_id": job.id, "payload": job.payload}}


@app.post("/worker/result")
async def worker_result(request: Request):
    body = await request.json()
    worker_id = body.get("worker_id")
    if not worker_id:
        raise HTTPException(status_code=400, detail="worker_id is required")
    if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
        raise HTTPException(status_code=401, detail="bad worker signature")
    worker = REGISTRY.get(worker_id)
    if worker is None:
        raise HTTPException(status_code=404, detail="unknown worker_id")
    worker.touch()
    worker.status = "idle"
    job_id = body.get("job_id")
    ok = REGISTRY.complete(worker, job_id, body.get("result"), body.get("error"))
    return {"accepted": ok}


@app.post("/worker/heartbeat")
async def worker_heartbeat(request: Request):
    """Used by long-poll workers between jobs so they're marked online even
    while /worker/poll is (deliberately) blocked waiting for work. Also
    carries GPU stats and loaded n_ctx, since long-poll workers have no
    other channel to push them outside of a job cycle.

    The response may include `cancel_job_id`: if the proxy has a pending
    cancellation queued for this worker (see WorkerState.request_cancel),
    it's handed back here so the worker can hard-kill that job on its next
    check -- this is the long-poll equivalent of the immediate WS "cancel"
    push, just bounded to one heartbeat interval of latency instead of
    being instant.
    """
    body = await request.json()
    worker_id = body.get("worker_id")
    if not worker_id:
        raise HTTPException(status_code=400, detail="worker_id is required")
    if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
        raise HTTPException(status_code=401, detail="bad worker signature")
    worker = REGISTRY.get(worker_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=(
            "worker_id not registered -- call /worker/register first"))
    worker.touch()
    worker.status = body.get("status", worker.status)
    worker.current_model = body.get("current_model", worker.current_model)
    if "n_ctx" in body:
        worker.n_ctx = body.get("n_ctx")
    gpu_stats = body.get("gpu_stats")
    if isinstance(gpu_stats, dict):
        worker.gpu_stats = gpu_stats
    if "models" in body:
        worker.models = body["models"]

    response: Dict[str, Any] = {"status": "ok"}
    if worker.pending_cancel_job_id:
        response["cancel_job_id"] = worker.pending_cancel_job_id
        worker.pending_cancel_job_id = None
    if worker.pending_kill_all:
        response["kill_all"] = True
        worker.pending_kill_all = False
    if worker.pending_reload_n_ctx is not None:
        response["reload_model"] = {"n_ctx": worker.pending_reload_n_ctx}
        worker.pending_reload_n_ctx = None
    return response


@app.post("/worker/deregister")
async def worker_deregister(request: Request):
    """Explicit 'I'm shutting down' signal. Both transports can call this on
    a clean shutdown (e.g. Ctrl+C in a Kaggle notebook) so the proxy learns
    about the disconnect immediately instead of relying purely on the
    WebSocket close event or the long-poll heartbeat timeout."""
    body = await request.json()
    worker_id = body.get("worker_id")
    if not worker_id:
        raise HTTPException(status_code=400, detail="worker_id is required")
    if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
        raise HTTPException(status_code=401, detail="bad worker signature")
    worker = REGISTRY.get(worker_id)
    if worker is not None:
        worker.ws = None
        worker.transport = None
        worker.mark_offline()
        logger.info("Worker '%s' explicitly deregistered.", worker_id)
        await REGISTRY.fail_in_flight_jobs_for_worker(worker, "worker deregistered")
    return {"status": "deregistered"}


# --------------------------------------------------------------------------- #
# Background watchdog: fail jobs that were delivered but never completed
# (covers the case of a worker dying mid-job on either transport, as a
# backstop for anything the immediate-disconnect handlers above don't catch
# -- e.g. a long-poll worker that vanishes without ever calling
# /worker/deregister). Now iterates every worker's job map, not a single
# global one. It also enforces the reconnect grace window: any worker that
# has been continuously disconnected for longer than
# worker_reconnect_grace_seconds (default 30s) has ALL of its remaining
# jobs cancelled and is removed from the registry outright, rather than
# lingering with a queue nothing will ever service.
# --------------------------------------------------------------------------- #


async def watchdog_loop():
    reconnect_grace = CONFIG.get("worker_reconnect_grace_seconds", 30)
    # How long a streaming job's SSE generator is allowed to go without a
    # successful ping/token write before we conclude its coroutine is
    # wedged (e.g. stuck forever on a hung `send()` into a dead
    # connection whose closure the transport never surfaced as an
    # exception) and force it closed from here instead. Deliberately much
    # shorter than job.timeout/request_timeout_seconds (default 300s):
    # this isn't "the job is taking a long time", it's "the one write
    # that's supposed to happen every ~stream_ping_interval_seconds
    # hasn't happened in several multiples of that interval", which is a
    # much stronger and much faster signal that something is stuck.
    stalled_stream_grace = CONFIG.get("stalled_stream_grace_seconds", 15)
    while True:
        await asyncio.sleep(5)
        now = time.time()
        for worker in REGISTRY.all_workers():
            for job in list(worker.jobs.values()):
                if job.done_event.is_set():
                    continue
                if job.delivered:
                    last_activity = job.last_activity_at or job.delivered_at or now
                    if (now - last_activity) > job.timeout:
                        await REGISTRY.requeue_or_fail(worker, job, "delivery watchdog timeout")
                        continue
                    # INDEPENDENT staleness check for streaming jobs. This
                    # does NOT depend on real_stream_generator() ever
                    # running again to notice anything -- if that
                    # coroutine is wedged (permanently suspended inside a
                    # `send()` that will never return because the
                    # transport swallowed the disconnect instead of
                    # raising, which is exactly what a hung yield looks
                    # like from the outside), nothing inside that
                    # generator can ever fire again, including its own
                    # ping logic, its GeneratorExit handler, or its
                    # exception handling. This loop runs as a genuinely
                    # separate task, so it can still notice and act.
                    if job.stream_response_active:
                        # Deliberately NOT including job.last_activity_at
                        # here. That field is refreshed by the WS
                        # 'stream_chunk' handler purely on tokens ARRIVING
                        # FROM THE WORKER (producer side) -- see
                        # worker_ws() -- and keeps ticking forward even
                        # when the SSE generator that's supposed to write
                        # those tokens to the actual client has already
                        # died. Using it here would mean this backstop can
                        # never trip for the exact "consumer is dead but
                        # the worker is still merrily generating" case it
                        # exists to catch: a live producer would mask a
                        # dead consumer forever. last_client_write_at only
                        # advances on a write that ACTUALLY succeeded
                        # against the real client socket (ping or
                        # content), so it's the only signal here that
                        # reflects consumer liveness rather than worker
                        # liveness.
                        last_signal = max(
                            job.last_ping_ok_at or 0,
                            job.last_client_write_at or 0,
                            job.delivered_at or 0,
                        )
                        stale_for = now - last_signal
                        if stale_for > stalled_stream_grace:
                            logger.warning(
                                "Job %s on worker '%s' has had no successful write to "
                                "its client for %.1fs (last signal at %.1fs ago) while "
                                "its SSE generator is marked active -- treating its "
                                "driving coroutine as wedged and force-failing the "
                                "job directly instead of waiting on it.",
                                job.id, worker.worker_id, stale_for, stale_for)
                            if job.stream_queue is not None:
                                await job.stream_queue.put(
                                    {"error": "stream generator stalled (no activity)"})
                                await job.stream_queue.put(None)
                            try:
                                job.error = RuntimeError("stream generator stalled: no ping or "
                                                 "token activity for "
                                                 f"{stale_for:.0f}s")
                                job.done_event.set()
                            except asyncio.InvalidStateError:
                                pass
                            worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
                            await REGISTRY.cancel_job_on_worker(
                                worker, job, "stalled stream generator")
                elif (now - job.created_at) > job.timeout:
                    if job.stream_queue is not None:
                        await job.stream_queue.put({"error": "timed out waiting in queue"})
                        await job.stream_queue.put(None)
                    job.error = RuntimeError("timed out waiting in queue")
                    job.done_event.set()
                    worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
                    await REGISTRY.cancel_job_on_worker(worker, job, "timed out waiting in queue")
            # A worker whose heartbeat has gone stale (e.g. a long-poll
            # worker that stopped calling /worker/heartbeat or /worker/poll
            # without ever hitting /worker/deregister) should be swept to
            # offline here too, so routing stops sending it new work even
            # before worker_offline_after_seconds would naturally expire on
            # its own via is_online()'s own check. (is_online() already
            # handles the expiry math; this block only handles failing its
            # in-flight jobs once that expiry has occurred, and stamping
            # disconnected_at so the reconnect-grace reaper below can
            # eventually pick it up too.)
            if not worker.is_online() and worker.in_flight_jobs > 0:
                await REGISTRY.fail_in_flight_jobs_for_worker(
                    worker, "worker heartbeat expired")
                if worker.disconnected_at is None:
                    worker.disconnected_at = now
        # Any worker that has now been disconnected continuously for at
        # least `reconnect_grace` seconds gets its remaining jobs cancelled
        # (queued ones included, not just in-flight) and is dropped from
        # the registry entirely -- it does not get to sit around waiting
        # for a reconnect that isn't guaranteed to come.
        await REGISTRY.reap_unreconnected_workers(
            reconnect_grace, "worker did not reconnect within the grace period")
        REGISTRY.cleanup()
        REGISTRY.prune_dead_workers()
        for worker in REGISTRY.all_workers():
            REGISTRY.prune_finished_jobs_for_worker(worker, keep=3)


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(watchdog_loop())
    logger.info("Multi-worker proxy server started on %s:%s",
                CONFIG["host"], CONFIG["port"])


if __name__ == "__main__":
    uvicorn.run(app, host=CONFIG["host"], port=CONFIG["port"], log_level="info")