"""
proxy_workers.py
================================================================================
Worker state tracking, registry, load-balanced scoring/routing, lifecycle control,
and execution helpers.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import time
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import HTTPException, Request, WebSocket

from proxy_config import CONFIG, logger, openai_error
from proxy_jobs import ClientDisconnected, Job


# --------------------------------------------------------------------------- #
# Per-worker State
# --------------------------------------------------------------------------- #

STREAM_QUEUE_MAXSIZE = 256

_PENDING_SENTINEL_TASKS: Set[asyncio.Task] = set()


# --------------------------------------------------------------------------- #
# WebSocket session ownership
# --------------------------------------------------------------------------- #

# Close codes used on the worker WS channel (private-use range 4000-4999).
WS_CLOSE_SESSION_TAKEOVER = 4000     # incumbent evicted: it had gone silent
WS_CLOSE_DUPLICATE_SESSION = 4009    # newcomer refused: a live socket owns the id

DEFAULT_TAKEOVER_GUARD_SECONDS = 12.0


def takeover_guard_seconds() -> float:
    """How long a bound-but-silent socket keeps its worker_id before we evict it.

    A worker heartbeats every few seconds. If the most recent heartbeat is
    inside this window the socket is presumed alive and must never be replaced
    by a newcomer; otherwise a duplicate process (same WORKER_ID) and the real
    worker would evict each other forever.
    """
    ws_cfg = CONFIG.get("websocket")
    raw = (ws_cfg.get("takeover_guard_seconds", DEFAULT_TAKEOVER_GUARD_SECONDS)
           if isinstance(ws_cfg, dict) else DEFAULT_TAKEOVER_GUARD_SECONDS)
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return DEFAULT_TAKEOVER_GUARD_SECONDS


def incumbent_owns_session(worker: "WorkerState", now: Optional[float] = None) -> bool:
    """True when the socket currently bound to ``worker`` is still heartbeating.

    Callers must refuse (not evict) a new connection in that case. Eviction is
    only safe once the incumbent has been silent for ``takeover_guard_seconds``.
    """
    if worker.ws is None or worker.last_heartbeat <= 0:
        return False
    now = time.time() if now is None else now
    return (now - worker.last_heartbeat) <= takeover_guard_seconds()


# Possible outcomes when a new authenticated WS connection claims a worker_id.
SESSION_BIND = "bind"          # no incumbent: just bind
SESSION_TAKEOVER = "takeover"  # evict the incumbent and bind the newcomer
SESSION_REFUSE = "refuse"      # reject the newcomer; the incumbent keeps serving


def resolve_session_action(worker: "WorkerState", newcomer_instance_id: Optional[str] = None,
                           now: Optional[float] = None) -> str:
    """Decide what to do with a new WS connection for an already-bound worker_id.

    * No incumbent -> bind.
    * Incumbent silent past the guard window -> takeover (recovers half-open
      sockets, the case the 4000/session_takeover path exists for).
    * Incumbent healthy and the newcomer is the *same process* reconnecting
      (same ``instance_id``) -> takeover; its own old socket is dead by
      definition, so waiting out the guard window would only stall recovery.
    * Incumbent healthy and the newcomer is a different process -> refuse. Two
      processes sharing a WORKER_ID would otherwise evict each other forever.

    Callers must run the decision and the ``worker.ws = <new socket>`` bind with
    no ``await`` in between, so two concurrent handshakes for one worker_id can
    never both observe "no incumbent" and bind.
    """
    if worker.ws is None:
        return SESSION_BIND
    if not incumbent_owns_session(worker, now):
        return SESSION_TAKEOVER
    if newcomer_instance_id and worker.instance_id \
            and newcomer_instance_id == worker.instance_id:
        return SESSION_TAKEOVER
    return SESSION_REFUSE


_EVICTION_TASKS: Set[asyncio.Task] = set()


def evict_replaced_ws(old_ws: Any, worker_id: str, reason: str = "session_takeover") -> None:
    """Close a dethroned socket in the background.

    The new connection is already bound when this runs, so a slow/half-open
    peer must never delay the newcomer's handshake (or hold an ``await`` in the
    takeover path).
    """
    async def _close() -> None:
        try:
            await old_ws.close(code=WS_CLOSE_SESSION_TAKEOVER, reason=reason)
        except Exception as e:
            logger.debug("Error closing replaced WS for worker '%s': %s", worker_id, e)

    try:
        task = asyncio.create_task(_close())
    except RuntimeError:  # no running loop (defensive; the WS handler always has one)
        return
    _EVICTION_TASKS.add(task)
    task.add_done_callback(_EVICTION_TASKS.discard)


def push_stream_sentinel(queue: Optional[asyncio.Queue], item: Any,
                         job: Optional[Job] = None,
                         timeout: float = 10.0) -> Optional[asyncio.Task]:
    """Non-blocking injection of errors/sentinels without evicting token chunks."""
    if queue is None:
        return None
    try:
        queue.put_nowait(item)
        return None
    except asyncio.QueueFull:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        async def _bounded_put():
            try:
                await asyncio.wait_for(queue.put(item), timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            except Exception as e:
                logger.debug("Sentinel put failed: %s", e)

        task = loop.create_task(_bounded_put())
        _PENDING_SENTINEL_TASKS.add(task)
        task.add_done_callback(_PENDING_SENTINEL_TASKS.discard)
        if job is not None:
            job.sentinel_tasks.add(task)
            task.add_done_callback(job.sentinel_tasks.discard)
        return task


class WorkerState:
    """Tracks one connected inference worker along with its private job queue."""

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
        self.requested_n_ctx: Optional[int] = None     # target/pending context size requested via set-context
        self.lock = asyncio.Lock()

        self.queue: asyncio.Queue[str] = asyncio.Queue(
            maxsize=CONFIG.get("max_queue_size_per_worker", 100))
        self.jobs: Dict[str, Job] = {}

        self.dispatcher_task: Optional[asyncio.Task] = None
        self.pending_cancel_job_ids: Set[str] = set()
        self.pending_kill_all: bool = False
        self.pending_reload_n_ctx: Optional[int] = None
        self.disconnected_at: Optional[float] = None

        # Observability for duplicate-session attempts (two processes sharing
        # one WORKER_ID). Conflicts are counted but must never evict the
        # incumbent while it is healthy.
        self.instance_id: Optional[str] = None
        self.session_conflicts: int = 0
        self.last_session_conflict_at: Optional[float] = None
        self._session_conflict_logged_at: Optional[float] = None

    def note_session_conflict(self) -> bool:
        """Record a refused duplicate connection.

        Returns True when the caller should log it (throttled to one line per
        60s) so a duplicate instance retrying on a loop cannot flood the log.
        """
        now = time.time()
        self.session_conflicts += 1
        self.last_session_conflict_at = now
        if (self._session_conflict_logged_at is None
                or (now - self._session_conflict_logged_at) >= 60.0):
            self._session_conflict_logged_at = now
            return True
        return False

    @property
    def effective_n_ctx(self) -> Optional[int]:
        """Returns requested_n_ctx if set (reload pending), otherwise loaded n_ctx."""
        return self.requested_n_ctx if self.requested_n_ctx is not None else self.n_ctx

    def is_online(self) -> bool:
        if self.last_heartbeat == 0:
            return False
        return (time.time() - self.last_heartbeat) < CONFIG["worker_offline_after_seconds"]

    def touch(self) -> None:
        self.last_heartbeat = time.time()
        self.disconnected_at = None

    async def inc_in_flight(self) -> int:
        async with self.lock:
            self.in_flight_jobs += 1
            return self.in_flight_jobs

    async def dec_in_flight(self) -> int:
        async with self.lock:
            self.in_flight_jobs = max(0, self.in_flight_jobs - 1)
            return self.in_flight_jobs

    async def reset_in_flight(self) -> None:
        async with self.lock:
            self.in_flight_jobs = 0

    def mark_offline(self) -> None:
        """Immediately mark the worker offline and stamp disconnected_at."""
        self.last_heartbeat = 0.0
        self.status = "unknown"
        if self.disconnected_at is None:
            self.disconnected_at = time.time()

    async def request_cancel(self, job_id: str, reason: str) -> None:
        """Ask this worker to hard-kill whatever is running for job_id."""
        job = self.jobs.get(job_id)
        if job is not None:
            job.cancel_requested = True
        if self.transport == "ws" and self.ws is not None:
            try:
                async with self.lock:
                    await self.ws.send_text(json.dumps({"type": "cancel", "job_id": job_id}))
                logger.info("Sent cancel for job %s to worker '%s' (%s) over WS.",
                            job_id, self.worker_id, reason)
            except Exception as e:
                logger.warning("Failed to send cancel for job %s to worker '%s': %s",
                               job_id, self.worker_id, e)
        else:
            self.pending_cancel_job_ids.add(job_id)
            logger.info("Queued cancel for job %s for worker '%s' (%s); will be delivered "
                        "on next long-poll heartbeat.", job_id, self.worker_id, reason)

    async def request_kill_all(self, reason: str) -> None:
        """Tell this worker to unconditionally hard-kill and reset its runner subprocess."""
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
        """Ask this worker to reload its model with a new n_ctx."""
        self.requested_n_ctx = n_ctx
        self.pending_reload_n_ctx = n_ctx
        if self.transport == "ws" and self.ws is not None:
            try:
                async with self.lock:
                    await self.ws.send_text(json.dumps({"type": "reload_model", "n_ctx": n_ctx}))
                logger.info("Sent reload_model (n_ctx=%d) to worker '%s' (%s) over WS.",
                            n_ctx, self.worker_id, reason)
            except Exception as e:
                if self.requested_n_ctx == n_ctx:
                    self.requested_n_ctx = None
                logger.warning("Failed to send reload_model to worker '%s': %s", self.worker_id, e)
        else:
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
            "requested_n_ctx": self.requested_n_ctx,
            "n_ctx_reload_pending": self.requested_n_ctx is not None and self.requested_n_ctx != self.n_ctx,
            "in_flight_jobs": self.in_flight_jobs,
            "gpu_stats": self.gpu_stats,
            "known_models": list(self.models.keys()),
            "queue_depth": self.qsize(),
            "pending_cancel_job_ids": list(self.pending_cancel_job_ids),
            "instance_id": self.instance_id,
            "session_conflicts": self.session_conflicts,
            "last_session_conflict_age_seconds": (
                round(time.time() - self.last_session_conflict_at, 1)
                if self.last_session_conflict_at else None),
            "last_heartbeat_age_seconds": round(time.time() - self.last_heartbeat, 1)
            if self.last_heartbeat else None,
            "disconnected_for_seconds": round(time.time() - self.disconnected_at, 1)
            if self.disconnected_at else None,
        }


# --------------------------------------------------------------------------- #
# Worker Registry & Router
# --------------------------------------------------------------------------- #

class WorkerRegistry:
    """Owns Dict[worker_id -> WorkerState] and all job routing and bookkeeping."""

    def __init__(self) -> None:
        self.workers: Dict[str, WorkerState] = {}
        self._rr_counter = itertools.count()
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
        """Union of models across all currently-online workers, for GET /v1/models."""
        merged: Dict[str, dict] = {}
        model_workers: Dict[str, List[str]] = {}
        for w in self.online_workers():
            for model_id, meta in w.models.items():
                if model_id not in model_workers:
                    model_workers[model_id] = []
                model_workers[model_id].append(w.worker_id)
                entry = dict(meta)
                entry["context_length"] = w.effective_n_ctx
                merged[model_id] = entry

        for model_id, workers in model_workers.items():
            if model_id in merged:
                merged[model_id]["worker_id"] = ", ".join(workers) if len(workers) > 1 else workers[0]
                merged[model_id]["worker_ids"] = workers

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

    def score_worker(self, worker: WorkerState) -> Tuple[float, float, float]:
        """Lower score = better. (in_flight_jobs, gpu_utilization_percent, heartbeat_age_bucket)"""
        utilization = worker.gpu_stats.get("utilization_percent", 0) or 0
        in_flight = worker.in_flight_jobs
        recency = time.time() - worker.last_heartbeat if worker.last_heartbeat else float("inf")
        # Quantize recency into 10-second buckets so idle workers with equal load
        # and GPU utilization tie and are evenly distributed via round-robin.
        recency_bucket = int(recency // 10) if worker.last_heartbeat else float("inf")
        return (in_flight, utilization, recency_bucket)

    def route_request(self, model: str,
                      affinity_worker_id: Optional[str] = None) -> Optional[WorkerState]:
        """Pick the best online worker currently serving `model`."""
        if affinity_worker_id:
            pinned = self.workers.get(affinity_worker_id)
            if pinned is not None and pinned.is_online():
                return pinned
            return None
        candidates = [
            w for w in self.workers.values()
            if w.is_online() and model in w.models
        ]
        if not candidates:
            return None
        scored = [(self.score_worker(w), w) for w in candidates]
        min_score = min(pair[0] for pair in scored)
        best_candidates = [w for s, w in scored if s == min_score]
        if len(best_candidates) == 1:
            return best_candidates[0]
        idx = next(self._rr_counter) % len(best_candidates) if CONFIG["routing"].get("fallback_to_round_robin", True) else 0
        return best_candidates[idx]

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
            job.stream_queue = asyncio.Queue(maxsize=STREAM_QUEUE_MAXSIZE)
        worker.jobs[job.id] = job
        await worker.inc_in_flight()
        await worker.queue.put(job.id)
        logger.info("Routed job %s (kind=%s, model=%s) -> worker '%s' "
                    "(in_flight=%d, gpu_util=%s%%)",
                    job.id, kind, payload.get("model"), worker.worker_id,
                    worker.in_flight_jobs, worker.gpu_stats.get("utilization_percent"))
        if request is not None:
            job.liveness_task = asyncio.create_task(
                self.watch_job_liveness(worker, job, request))
        return job

    async def watch_job_liveness(self, worker: WorkerState, job: Job,
                                  request: Request) -> None:
        """Polls for a live return path once a second for as long as `job`
        is neither finished nor already abandoned.

        Scope: a true streaming response is deliberately *not* watched here.
        When its SSE generator starts it cancels this task, because Starlette's
        `StreamingResponse` already reads the request's receive channel
        (`listen_for_disconnect`); two concurrent readers of one ASGI connection
        would race. A mid-stream disconnect is handled inside
        `real_stream_generator` (GeneratorExit / CancelledError) instead. This
        watcher therefore covers non-streaming requests and the window before a
        streaming generator takes over.
        """
        interval = CONFIG.get("client_disconnect_check_interval_seconds", 1.0)
        try:
            while not job.done_event.is_set() and not job.abandoned:
                await asyncio.sleep(interval)
                if job.done_event.is_set() or job.abandoned:
                    return
                if job.stream_response_active:
                    # The SSE generator owns disconnect detection from here on.
                    return
                disconnected = False
                try:
                    disconnected = await request.is_disconnected()
                except Exception:
                    disconnected = True
                job.last_is_disconnected_check_at = time.time()
                job.last_is_disconnected_result = disconnected
                if disconnected:
                    job.abandoned = True
                    logger.info(
                        "No live return path for job %s (client disconnected); "
                        "marking abandoned and halting on worker '%s'.",
                        job.id, worker.worker_id)
                    job.client_disconnect_detected_by = "liveness_poll"
                    await self.cancel_job_on_worker(
                        worker, job, "no return path: client disconnected")
                    if job.stream_queue is not None and not job.done_event.is_set():
                        job.stream_done_event.set()
                        push_stream_sentinel(job.stream_queue, {"error": "client disconnected"}, job=job)
                        push_stream_sentinel(job.stream_queue, None, job=job)
                    if not job.done_event.is_set():
                        job.done_event.set()
                        job.cancel_sentinels()
                        await worker.dec_in_flight()
                        job.error = ClientDisconnected(
                            "client disconnected: no return path for job output")
                    return
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.warning("Liveness watcher for job %s crashed: %s", job.id, e)

    def find_job(self, job_id: str) -> Tuple[Optional[WorkerState], Optional[Job]]:
        for w in self.workers.values():
            j = w.jobs.get(job_id)
            if j is not None:
                return w, j
        return None, None

    def pop_next_for_delivery(self, worker: WorkerState) -> Optional[Job]:
        """Non-blocking pop from this worker's queue."""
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
        """Blocking (up to timeout) pop from this worker's queue."""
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
        job = worker.jobs.get(job_id)
        if job is not None:
            job.last_activity_at = time.time()

    def complete(self, worker: WorkerState, job_id: str, result: Optional[dict],
                 error: Optional[str]) -> bool:
        job = worker.jobs.get(job_id)
        if job is None or job.done_event.is_set():
            return False
        if error:
            job.error = RuntimeError(error)
            job.done_event.set()
        else:
            job.result = result
            job.done_event.set()
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(worker.dec_in_flight())
        except RuntimeError:
            worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
        worker.pending_cancel_job_ids.discard(job_id)
        return True

    async def cancel_job_on_worker(self, worker: WorkerState, job: Job, reason: str) -> None:
        if job.cancel_requested:
            return
        await worker.request_cancel(job.id, reason)

    async def requeue_or_fail(self, worker: WorkerState, job: Job, reason: str) -> None:
        if job.done_event.is_set():
            return
        if job.stream_queue is not None:
            logger.error("Failing streaming job %s on worker '%s': %s",
                         job.id, worker.worker_id, reason)
            job.stream_done_event.set()
            push_stream_sentinel(job.stream_queue, {"error": reason}, job=job)
            push_stream_sentinel(job.stream_queue, None, job=job)
            job.error = RuntimeError(reason)
            job.done_event.set()
            job.cancel_sentinels()
            await worker.dec_in_flight()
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
            await worker.dec_in_flight()
            await self.cancel_job_on_worker(worker, job, reason)

    async def fail_in_flight_jobs_for_worker(self, worker: WorkerState, reason: str) -> None:
        in_flight = [j for j in worker.jobs.values() if not j.done_event.is_set() and j.delivered]
        for job in in_flight:
            await self.requeue_or_fail(worker, job, reason)

    async def cancel_all_jobs_for_worker(self, worker: WorkerState, reason: str) -> int:
        cancelled = 0
        for job in list(worker.jobs.values()):
            if job.done_event.is_set():
                continue
            job.abandoned = True
            if job.stream_queue is not None:
                job.stream_done_event.set()
                push_stream_sentinel(job.stream_queue, {"error": reason}, job=job)
                push_stream_sentinel(job.stream_queue, None, job=job)
            job.error = RuntimeError(reason)
            job.done_event.set()
            job.cancel_sentinels()
            if job.liveness_task is not None and not job.liveness_task.done():
                job.liveness_task.cancel()
            cancelled += 1
        worker.in_flight_jobs = 0
        while not worker.queue.empty():
            try:
                worker.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        return cancelled

    async def kill_all(self, reason: str = "kill-all requested") -> dict:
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
        cancelled = await self.cancel_all_jobs_for_worker(worker, reason)
        await worker.request_kill_all(reason)
        return {
            "status": "ok",
            "worker_id": worker.worker_id,
            "jobs_cancelled": cancelled,
        }

    async def set_worker_context(self, worker: WorkerState, n_ctx: int,
                                  reason: str = "manual context change via dashboard/API") -> dict:
        await worker.request_reload_context(n_ctx, reason)
        return {
            "status": "ok",
            "worker_id": worker.worker_id,
            "n_ctx": n_ctx,
        }

    async def reap_unreconnected_workers(self, grace_seconds: float, reason: str) -> List[str]:
        now = time.time()
        to_remove = [
            w for w in self.workers.values()
            if w.disconnected_at is not None
            and (now - w.disconnected_at) >= grace_seconds
        ]
        removed_ids: List[str] = []
        for worker in to_remove:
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
        finished = [j for j in worker.jobs.values() if j.done_event.is_set()]
        if len(finished) <= keep:
            return
        finished.sort(key=lambda j: j.created_at, reverse=True)
        for j in finished[keep:]:
            worker.jobs.pop(j.id, None)

    def prune_dead_workers(self, max_age: float = 24 * 3600) -> None:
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
# Routing & Job Execution Helpers
# --------------------------------------------------------------------------- #

def route_or_503(model: str,
                 affinity_worker_id: Optional[str] = None,
                 registry: Optional[WorkerRegistry] = None) -> WorkerState:
    """Find the best worker for `model`, or raise a clean 503."""
    reg = registry or REGISTRY
    worker = reg.route_request(model, affinity_worker_id)
    if worker is None:
        if affinity_worker_id:
            msg = f"Requested worker '{affinity_worker_id}' (via X-Worker-Id) is offline or not registered."
        else:
            known_anywhere = any(model in w.models for w in reg.all_workers())
            if known_anywhere:
                msg = (f"No inference server currently has model '{model}' "
                       f"online. It is configured on a worker that is not "
                       f"currently connected.")
            else:
                msg = f"No inference server currently has model '{model}' loaded."
        raise HTTPException(status_code=503, detail=openai_error(msg, "server_error"))
    return worker


async def run_job_and_wait(worker: WorkerState, kind: str, payload: dict,
                            request: Request,
                            registry: Optional[WorkerRegistry] = None) -> Tuple[Job, dict]:
    """Non-streaming (or poll-fallback) path: submit a job to a specific
    worker's queue and block until that worker returns the full result."""
    reg = registry or REGISTRY
    job = await reg.submit_job(worker, kind, payload, stream=False, request=request)
    try:
        result = await asyncio.wait_for(job.done_event.wait(), timeout=job.timeout)
        if job.error:
            raise job.error
        result = job.result
    except ClientDisconnected as e:
        # The caller aborted; nobody is waiting for a body, but the log must not
        # present a client-caused abort as a server error.
        raise HTTPException(status_code=499, detail=openai_error(
            f"Client disconnected before the response was ready: {e}",
            "client_disconnected"))
    except asyncio.TimeoutError:
        await reg.cancel_job_on_worker(worker, job, "request_timeout_seconds elapsed")
        raise HTTPException(status_code=504, detail=openai_error(
            "Timed out waiting for the inference worker to respond.",
            "server_error"))
    except RuntimeError as e:
        message = str(e)
        if "context_length_exceeded" in message:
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
    """True token streaming requires the persistent WebSocket transport."""
    return worker.is_online() and worker.transport == "ws"


def apply_worker_hello(worker: WorkerState, models: dict, transport: str) -> None:
    worker.models = models or {}
    worker.transport = transport
    worker.status = "idle"
    worker.touch()
    logger.info("Worker '%s' registered via %s. Models: %s",
                worker.worker_id, transport, list(worker.models.keys()))


async def replay_pending_worker_controls(worker: WorkerState) -> None:
    """Replay controls retained while a worker's prior connection failed."""
    if worker.transport != "ws" or worker.ws is None:
        return
    if worker.pending_reload_n_ctx is not None:
        try:
            async with worker.lock:
                await worker.ws.send_text(json.dumps({
                    "type": "reload_model", "n_ctx": worker.pending_reload_n_ctx,
                }))
            worker.requested_n_ctx = worker.pending_reload_n_ctx
            worker.pending_reload_n_ctx = None
        except Exception as e:
            logger.warning("Failed to replay reload_model for worker '%s': %s", worker.worker_id, e)
