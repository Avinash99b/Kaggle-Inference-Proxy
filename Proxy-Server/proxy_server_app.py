"""
proxy_server_app.py
================================================================================
FastAPI application factory, CORS middleware, background watchdog loop, and
server lifespan management.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import time
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from proxy_api import create_router
from proxy_config import CONFIG, logger
from proxy_workers import REGISTRY, WorkerRegistry, push_stream_sentinel


async def watchdog_loop(registry: Optional[WorkerRegistry] = None):
    reg = registry or REGISTRY
    reconnect_grace = CONFIG.get("worker_reconnect_grace_seconds", 30)
    stalled_stream_grace = CONFIG.get("stalled_stream_grace_seconds", 15)
    while True:
        await asyncio.sleep(5)
        now = time.time()
        for worker in reg.all_workers():
            for job in list(worker.jobs.values()):
                if job.done_event.is_set():
                    continue
                if job.delivered:
                    last_activity = job.last_activity_at or job.delivered_at or now
                    if (now - last_activity) > job.timeout:
                        await reg.requeue_or_fail(worker, job, "delivery watchdog timeout")
                        continue
                    if job.stream_response_active:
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
                            job.client_disconnect_detected_by = (
                                job.client_disconnect_detected_by or "stalled_stream")
                            if job.stream_queue is not None:
                                job.stream_done_event.set()
                                push_stream_sentinel(
                                    job.stream_queue,
                                    {"error": "stream generator stalled (no activity)"},
                                    job=job)
                                push_stream_sentinel(job.stream_queue, None, job=job)
                            try:
                                job.error = RuntimeError("stream generator stalled: no ping or "
                                                 "token activity for "
                                                 f"{stale_for:.0f}s")
                                job.done_event.set()
                                job.cancel_sentinels()
                            except asyncio.InvalidStateError:
                                pass
                            worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
                            await reg.cancel_job_on_worker(
                                worker, job, "stalled stream generator")
                elif (now - job.created_at) > job.timeout:
                    if job.stream_queue is not None:
                        job.stream_done_event.set()
                        push_stream_sentinel(job.stream_queue, {"error": "timed out waiting in queue"}, job=job)
                        push_stream_sentinel(job.stream_queue, None, job=job)
                    job.error = RuntimeError("timed out waiting in queue")
                    job.done_event.set()
                    job.cancel_sentinels()
                    worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
                    await reg.cancel_job_on_worker(worker, job, "timed out waiting in queue")

            if not worker.is_online() and worker.in_flight_jobs > 0:
                await reg.fail_in_flight_jobs_for_worker(
                    worker, "worker heartbeat expired")
                if worker.disconnected_at is None:
                    worker.disconnected_at = now

        await reg.reap_unreconnected_workers(
            reconnect_grace, "worker did not reconnect within the grace period")
        reg.cleanup()
        reg.prune_dead_workers()
        for worker in reg.all_workers():
            reg.prune_finished_jobs_for_worker(worker, keep=3)


def create_app(registry: Optional[WorkerRegistry] = None,
               config: Optional[dict] = None) -> FastAPI:
    cfg = config or CONFIG
    reg = registry or REGISTRY

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = reg
        app.state.config = cfg
        watchdog_task = asyncio.create_task(watchdog_loop(registry=reg))
        logger.info("Multi-worker proxy server started on %s:%s",
                    cfg["host"], cfg["port"])
        try:
            yield
        finally:
            watchdog_task.cancel()

    app = FastAPI(
        title="GGUF-Kaggle OpenAI-Compatible Multi-Worker Proxy",
        lifespan=lifespan,
    )

    if cfg["cors"].get("enabled"):
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg["cors"].get("allow_origins", ["*"]),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    router = create_router(registry=reg)
    app.include_router(router)

    return app
