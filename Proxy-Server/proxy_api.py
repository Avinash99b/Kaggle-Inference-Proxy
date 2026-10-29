"""
proxy_api.py
================================================================================
FastAPI routers and endpoint handlers for OpenAI-compatible client API,
worker control and health endpoints, and worker transport channels (WS & long-poll).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from proxy_config import (
    CONFIG,
    _coerce_ms,
    _validate_context_fits_or_400,
    check_client_key,
    clear_inference_logs,
    export_inference_logs,
    get_inference_logs,
    get_proxy_logs,
    get_proxy_runtime_settings,
    save_proxy_runtime_settings,
    log_proxy_request,
    logger,
    openai_error,
    require_proxy_shared_secret,
    verify_worker_auth,
)
from proxy_dashboard import handle_dashboard_request
from proxy_jobs import (
    affinity_worker_id,
    extract_conversation_id,
    extract_tool_call_fields,
    fake_sse_stream,
    finalize_usage,
    format_chat_completion,
    format_embeddings_response,
    format_systemone_response,
    format_text_completion,
    normalize_generation_params,
    real_stream_generator,
    resolve_usage,
    result_text_for_usage,
    tool_calls_text_for_usage,
    to_stream_chat_chunk,
    to_stream_text_chunk,
    validate_chat_messages,
)
from proxy_workers import (
    REGISTRY,
    SESSION_REFUSE,
    SESSION_TAKEOVER,
    WS_CLOSE_DUPLICATE_SESSION,
    WS_CLOSE_SESSION_TAKEOVER,
    WorkerRegistry,
    WorkerState,
    apply_worker_hello,
    evict_replaced_ws,
    push_stream_sentinel,
    replay_pending_worker_controls,
    resolve_session_action,
    route_or_503,
    run_job_and_wait,
    worker_supports_real_streaming,
)


def create_router(registry: Optional[WorkerRegistry] = None) -> APIRouter:
    router = APIRouter()
    reg = registry or REGISTRY

    # ----------------------------------------------------------------------- #
    # OpenAI-Compatible API Endpoints
    # ----------------------------------------------------------------------- #

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request, authorization: Optional[str] = Header(None)):
        t0 = time.perf_counter()
        body: dict = {}
        worker = None
        try:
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
            worker = route_or_503(model, affinity, reg)

            params = normalize_generation_params(body)
            conv_id = extract_conversation_id(request, body)
            _validate_context_fits_or_400(
                worker=worker,
                kind="chat",
                messages=messages,
                max_tokens=params.get("max_tokens"),
                tools=body.get("tools"),
                tool_choice=body.get("tool_choice"),
            )

            if stream and worker_supports_real_streaming(worker):
                payload = {
                    "kind": "chat", "model": model, "messages": messages, "stream": True,
                    "params": params,
                    "conversation_id": conv_id,
                    **extract_tool_call_fields(body),
                }
                job = await reg.submit_job(worker, "chat", payload, stream=True, request=request)
                # The streaming generator logs exactly one entry when it ends.
                return StreamingResponse(
                    real_stream_generator(job, model, "chat", request, worker, reg,
                                          request_body=body, request_t0=t0),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )

            payload = {
                "kind": "chat", "model": model, "messages": messages, "stream": False,
                "params": params,
                "conversation_id": conv_id,
                **extract_tool_call_fields(body),
            }
            job, result = await run_job_and_wait(worker, "chat", payload, request, reg)
            response_data = format_chat_completion(job.id, model, result)
            # Never answer (or log) a successful generation with 0/0/0 tokens.
            usage, usage_estimated = resolve_usage(
                "chat", body, result_text_for_usage(result),
                reported=(result.get("usage") if isinstance(result, dict) else None),
                tool_calls_text=tool_calls_text_for_usage(result),
            )
            response_data["usage"] = usage
            log_proxy_request(
                "/v1/chat/completions", "POST", body, response_data, 200,
                worker.worker_id if worker else None, stream=stream,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                usage_estimated=usage_estimated)
            if stream:
                return StreamingResponse(
                    fake_sse_stream(lambda: to_stream_chat_chunk(job.id, model, result)),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )
            return JSONResponse(response_data)
        except HTTPException as e:
            log_proxy_request(
                "/v1/chat/completions", "POST", body, {"error": e.detail},
                e.status_code, getattr(worker, "worker_id", None),
                stream=bool(body.get("stream", False)) if isinstance(body, dict) else False,
                duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise
        except Exception as e:
            log_proxy_request(
                "/v1/chat/completions", "POST", body, {"error": str(e)}, 500,
                getattr(worker, "worker_id", None),
                stream=bool(body.get("stream", False)) if isinstance(body, dict) else False,
                duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise

    @router.post("/v1/completions")
    async def completions(request: Request, authorization: Optional[str] = Header(None)):
        t0 = time.perf_counter()
        body: dict = {}
        worker = None
        try:
            check_client_key(authorization)
            body = await request.json()
            model = body.get("model")
            prompt = body.get("prompt")
            if not model or prompt is None:
                raise HTTPException(status_code=400, detail=openai_error(
                    "'model' and 'prompt' are required.", "invalid_request_error"))
            stream = bool(body.get("stream", False))

            affinity = affinity_worker_id(request)
            worker = route_or_503(model, affinity, reg)

            params = normalize_generation_params(body)
            conv_id = extract_conversation_id(request, body)
            _validate_context_fits_or_400(
                worker=worker,
                kind="completion",
                prompt=prompt,
                max_tokens=params.get("max_tokens"),
            )

            if stream and worker_supports_real_streaming(worker):
                payload = {
                    "kind": "completion", "model": model, "prompt": prompt, "stream": True,
                    "params": params,
                    "conversation_id": conv_id,
                }
                job = await reg.submit_job(worker, "completions", payload, stream=True, request=request)
                # The streaming generator logs exactly one entry when it ends.
                return StreamingResponse(
                    real_stream_generator(job, model, "completion", request, worker, reg,
                                          request_body=body, request_t0=t0),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )

            payload = {
                "kind": "completion", "model": model, "prompt": prompt, "stream": False,
                "params": params,
                "conversation_id": conv_id,
            }
            job, result = await run_job_and_wait(worker, "completions", payload, request, reg)
            response_data = format_text_completion(job.id, model, result)
            # Never answer (or log) a successful generation with 0/0/0 tokens.
            usage, usage_estimated = resolve_usage(
                "completion", body, result_text_for_usage(result),
                reported=(result.get("usage") if isinstance(result, dict) else None),
                tool_calls_text=tool_calls_text_for_usage(result),
            )
            response_data["usage"] = usage
            log_proxy_request(
                "/v1/completions", "POST", body, response_data, 200,
                worker.worker_id if worker else None, stream=stream,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                usage_estimated=usage_estimated)
            if stream:
                return StreamingResponse(
                    fake_sse_stream(lambda: to_stream_text_chunk(job.id, model, result)),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )
            return JSONResponse(response_data)
        except HTTPException as e:
            log_proxy_request(
                "/v1/completions", "POST", body, {"error": e.detail},
                e.status_code, getattr(worker, "worker_id", None),
                stream=bool(body.get("stream", False)) if isinstance(body, dict) else False,
                duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise
        except Exception as e:
            log_proxy_request(
                "/v1/completions", "POST", body, {"error": str(e)}, 500,
                getattr(worker, "worker_id", None),
                stream=bool(body.get("stream", False)) if isinstance(body, dict) else False,
                duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise

    @router.post("/v1/embeddings")
    async def embeddings(request: Request, authorization: Optional[str] = Header(None)):
        t0 = time.perf_counter()
        body: dict = {}
        worker = None
        try:
            check_client_key(authorization)
            body = await request.json()
            model = body.get("model")
            input_ = body.get("input")
            if not model or input_ is None:
                raise HTTPException(status_code=400, detail=openai_error(
                    "'model' and 'input' are required.", "invalid_request_error"))

            inputs = input_ if isinstance(input_, list) else [input_]

            affinity = affinity_worker_id(request)
            worker = route_or_503(model, affinity, reg)
            payload = {
                "kind": "embeddings",
                "model": model,
                "input": inputs,
                "encoding_format": body.get("encoding_format", "float"),
                "dimensions": body.get("dimensions"),
            }
            job, result = await run_job_and_wait(worker, "embeddings", payload, request, reg)
            response_data = format_embeddings_response(model, result)
            log_proxy_request(
                "/v1/embeddings", "POST", body, response_data, 200,
                worker.worker_id if worker else None, stream=False,
                duration_ms=(time.perf_counter() - t0) * 1000.0)
            return JSONResponse(response_data)
        except HTTPException as e:
            log_proxy_request(
                "/v1/embeddings", "POST", body, {"error": e.detail},
                e.status_code, getattr(worker, "worker_id", None),
                stream=False, duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise
        except Exception as e:
            log_proxy_request(
                "/v1/embeddings", "POST", body, {"error": str(e)}, 500,
                getattr(worker, "worker_id", None),
                stream=False, duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise

    @router.post("/v1/systemone")
    async def systemone(request: Request, authorization: Optional[str] = Header(None)):
        t0 = time.perf_counter()
        body: dict = {}
        worker = None
        try:
            check_client_key(authorization)
            body = await request.json()
            model = body.get("model")
            questions = body.get("questions")
            if not model or questions is None:
                raise HTTPException(status_code=400, detail=openai_error(
                    "'model' and 'questions' are required.", "invalid_request_error"))

            affinity = affinity_worker_id(request)
            worker = route_or_503(model, affinity, reg)
            payload = {
                "kind": "systemone",
                "model": model,
                "state": body.get("state"),
                "questions": questions,
            }
            if "images" in body:
                payload["images"] = body.get("images")
            if "files" in body:
                payload["files"] = body.get("files")
            job, result = await run_job_and_wait(worker, "systemone", payload, request, reg)
            response_data = format_systemone_response(model, result)
            log_proxy_request(
                "/v1/systemone", "POST", body, response_data, 200,
                worker.worker_id if worker else None, stream=False,
                duration_ms=(time.perf_counter() - t0) * 1000.0)
            return JSONResponse(response_data)
        except HTTPException as e:
            log_proxy_request(
                "/v1/systemone", "POST", body, {"error": e.detail},
                e.status_code, getattr(worker, "worker_id", None),
                stream=False, duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise
        except Exception as e:
            log_proxy_request(
                "/v1/systemone", "POST", body, {"error": str(e)}, 500,
                getattr(worker, "worker_id", None),
                stream=False, duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise

    @router.get("/v1/models")
    async def list_models(authorization: Optional[str] = Header(None)):
        t0 = time.perf_counter()
        try:
            check_client_key(authorization)
            now = int(time.time())
            data = [
                {
                    "id": alias,
                    "object": "model",
                    "created": now,
                    "owned_by": meta.get("worker_id", "kaggle-worker"),
                    "context_length": meta.get("context_length"),
                }
                for alias, meta in reg.all_known_models().items()
            ]
            response = {"object": "list", "data": data}
            if CONFIG.get("logging", {}).get("log_models_endpoint", False):
                log_proxy_request(
                    "/v1/models", "GET", {}, response, 200,
                    duration_ms=(time.perf_counter() - t0) * 1000.0)
            return response
        except HTTPException as e:
            if CONFIG.get("logging", {}).get("log_models_endpoint", False):
                log_proxy_request(
                    "/v1/models", "GET", {}, {"error": e.detail}, e.status_code,
                    duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise
        except Exception as e:
            if CONFIG.get("logging", {}).get("log_models_endpoint", False):
                log_proxy_request(
                    "/v1/models", "GET", {}, {"error": str(e)}, 500,
                    duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise

    @router.get("/v1/models/{model_id}")
    async def get_model(model_id: str, authorization: Optional[str] = Header(None)):
        t0 = time.perf_counter()
        try:
            check_client_key(authorization)
            meta = reg.all_known_models().get(model_id)
            if meta is None:
                raise HTTPException(status_code=404, detail=openai_error(
                    f"The model '{model_id}' does not exist or no worker is "
                    f"currently serving it.", "invalid_request_error"))
            response = {
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": meta.get("worker_id", "kaggle-worker"),
                "context_length": meta.get("context_length"),
                "repo": meta.get("repo"),
                "file": meta.get("file"),
                "supports_embeddings": meta.get("supports_embeddings", False),
                "supports_jev": meta.get("supports_jev", False),
            }
            if CONFIG.get("logging", {}).get("log_models_endpoint", False):
                log_proxy_request(
                    "/v1/models/" + model_id, "GET", {}, response, 200,
                    duration_ms=(time.perf_counter() - t0) * 1000.0)
            return response
        except HTTPException as e:
            if CONFIG.get("logging", {}).get("log_models_endpoint", False):
                log_proxy_request(
                    "/v1/models/" + model_id, "GET", {}, {"error": e.detail},
                    e.status_code, duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise
        except Exception as e:
            if CONFIG.get("logging", {}).get("log_models_endpoint", False):
                log_proxy_request(
                    "/v1/models/" + model_id, "GET", {}, {"error": str(e)}, 500,
                    duration_ms=(time.perf_counter() - t0) * 1000.0)
            raise

    # ----------------------------------------------------------------------- #
    # Control & Health Endpoints
    # ----------------------------------------------------------------------- #

    @router.get("/health")
    async def health():
        reg.cleanup()
        workers_snapshot = [w.snapshot() for w in reg.all_workers()]
        return {
            "status": "ok",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "workers": workers_snapshot,
            "queue_depth": reg.total_queue_depth(),
            "in_flight_jobs": reg.total_in_flight(),
        }

    @router.get("/kill-all", dependencies=[Depends(require_proxy_shared_secret)])
    async def kill_all():
        result = await reg.kill_all()
        logger.warning("kill-all invoked: %s", result)
        return result

    @router.get("/worker/{worker_id}/detail")
    async def worker_detail(worker_id: str):
        worker = reg.get(worker_id)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"unknown worker_id '{worker_id}'")
        reg.prune_finished_jobs_for_worker(worker, keep=3)
        jobs = sorted(worker.jobs.values(), key=lambda j: j.created_at, reverse=True)[:3]
        return {
            "worker": worker.snapshot(),
            "jobs": [j.diagnostic_snapshot() for j in jobs],
        }

    @router.post("/worker/{worker_id}/kill", dependencies=[Depends(require_proxy_shared_secret)])
    async def kill_worker(worker_id: str):
        worker = reg.get(worker_id)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"unknown worker_id '{worker_id}'")
        result = await reg.kill_worker(worker, reason=f"manual kill via dashboard/API for '{worker_id}'")
        logger.warning("Per-worker kill invoked for '%s': %s", worker_id, result)
        return result

    @router.post("/worker/{worker_id}/set-context", dependencies=[Depends(require_proxy_shared_secret)])
    async def set_worker_context(worker_id: str, request: Request):
        worker = reg.get(worker_id)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"unknown worker_id '{worker_id}'")
        body = await request.json()
        n_ctx = body.get("n_ctx")
        if not isinstance(n_ctx, int) or n_ctx <= 0:
            raise HTTPException(status_code=400, detail="n_ctx must be a positive integer")
        result = await reg.set_worker_context(worker, n_ctx)
        logger.warning("Context change requested for '%s': n_ctx=%d", worker_id, n_ctx)
        return result

    @router.get("/dashboard", response_class=HTMLResponse, dependencies=[Depends(require_proxy_shared_secret)])
    async def dashboard():
        return await handle_dashboard_request(reg)

    @router.get("/api/proxy-logs", dependencies=[Depends(require_proxy_shared_secret)])
    async def api_get_proxy_logs():
        logs = await asyncio.to_thread(get_proxy_logs)
        return {"logs": logs}

    @router.get("/api/inference-logs", dependencies=[Depends(require_proxy_shared_secret)])
    async def api_get_inference_logs(offset: int = 0, limit: int = 50,
                                     exclude_endpoint: Optional[str] = None):
        return await asyncio.to_thread(
            get_inference_logs,
            offset=offset,
            limit=limit,
            exclude_endpoint=exclude_endpoint,
        )

    @router.get("/api/inference-logs/export", dependencies=[Depends(require_proxy_shared_secret)])
    async def api_export_inference_logs():
        return await asyncio.to_thread(export_inference_logs)

    @router.post("/api/inference-logs/clear", dependencies=[Depends(require_proxy_shared_secret)])
    @router.delete("/api/inference-logs", dependencies=[Depends(require_proxy_shared_secret)])
    async def api_clear_inference_logs():
        return await asyncio.to_thread(clear_inference_logs)

    @router.get("/api/settings", dependencies=[Depends(require_proxy_shared_secret)])
    async def api_get_proxy_settings():
        return get_proxy_runtime_settings()

    @router.put("/api/settings", dependencies=[Depends(require_proxy_shared_secret)])
    async def api_update_proxy_settings(body: dict):
        return save_proxy_runtime_settings(body)

    # ----------------------------------------------------------------------- #
    # WebSocket Transport (Primary)
    # ----------------------------------------------------------------------- #

    @router.websocket("/worker/ws")
    async def worker_ws(websocket: WebSocket):
        await websocket.accept()
        authed = False
        worker_id = None
        worker: Optional[WorkerState] = None
        try:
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

            worker = await reg.get_or_create(worker_id)
            instance_id = str(hello.get("instance_id") or "").strip()[:64] or None
            action = resolve_session_action(worker, instance_id)

            if action == SESSION_REFUSE:
                # A live socket already owns this worker_id. Refuse the
                # newcomer instead of evicting the incumbent: two processes
                # sharing one WORKER_ID would otherwise close each other's
                # socket forever (the "session_takeover" ping-pong), killing
                # in-flight generations on every cycle.
                if worker.note_session_conflict():
                    logger.warning(
                        "[proxy] Refusing duplicate WS for worker '%s' (instance %s): the "
                        "active connection (instance %s) is still heartbeating (%.1fs ago, "
                        "%d conflict(s) so far). Not taking over.",
                        worker_id, instance_id or "unknown", worker.instance_id or "unknown",
                        time.time() - worker.last_heartbeat, worker.session_conflicts,
                    )
                try:
                    await websocket.send_text(json.dumps({
                        "type": "session_conflict",
                        "reason": "duplicate_session",
                        "worker_id": worker_id,
                        "detail": (
                            "another live connection owns this worker_id; "
                            "this instance must not connect"
                        ),
                    }))
                except Exception:
                    pass
                try:
                    await websocket.close(
                        code=WS_CLOSE_DUPLICATE_SESSION, reason="duplicate_session")
                except Exception:
                    pass
                return

            old_ws = None
            if action == SESSION_TAKEOVER:
                old_ws = worker.ws
                old_hb_age = time.time() - worker.last_heartbeat if worker.last_heartbeat > 0 else 0.0
                logger.warning(
                    "[proxy] Session takeover for worker '%s': evicting previous WS connection "
                    "(last heartbeat %.1fs ago, instance %s) and binding new authenticated WS "
                    "connection (instance %s).",
                    worker_id, old_hb_age, worker.instance_id or "unknown",
                    instance_id or "unknown",
                )

            # Claim the session with no await between the decision above and this
            # bind: concurrent handshakes for one worker_id can therefore never
            # both see "no incumbent" and bind. The dethroned socket is closed
            # in the background so a half-open peer cannot stall the newcomer.
            authed = True
            worker.ws = websocket
            worker.instance_id = instance_id
            if old_ws is not None:
                evict_replaced_ws(old_ws, worker_id)
            apply_worker_hello(worker, hello.get("models", {}), "ws")
            await websocket.send_text(json.dumps({"type": "hello_ack"}))
            await replay_pending_worker_controls(worker)

            heartbeat_timeout = CONFIG["websocket"]["heartbeat_timeout_seconds"]

            async def send(obj: dict) -> None:
                async with worker.lock:
                    await websocket.send_text(json.dumps(obj))

            async def dispatcher(w: WorkerState):
                while True:
                    job = await reg.wait_next_for_delivery(w, timeout=5)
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
                        await reg.requeue_or_fail(w, job, f"send failed: {e}")
                        return

                    while not job.done_event.is_set():
                        if not w.is_online() or w.ws is not websocket:
                            break
                        last_activity = job.last_activity_at or job.delivered_at or time.time()
                        elapsed = time.time() - last_activity
                        remaining = job.timeout - elapsed
                        if remaining <= 0:
                            break
                        try:
                            await asyncio.wait_for(job.done_event.wait(), timeout=min(remaining, 5.0))
                        except asyncio.TimeoutError:
                            pass
                    if not job.done_event.is_set():
                        await reg.requeue_or_fail(w, job, "worker did not respond in time")
                    w.status = "idle"

            dispatcher_task = asyncio.create_task(dispatcher(worker))
            worker.dispatcher_task = dispatcher_task

            ws_watchdog_task = None
            async def ws_watchdog():
                interval = max(1.0, heartbeat_timeout / 3.0)
                try:
                    while True:
                        await asyncio.sleep(interval)
                        if (time.time() - worker.last_heartbeat) > heartbeat_timeout:
                            logger.warning("Heartbeat timeout for worker '%s', closing WS", worker_id)
                            try:
                                await websocket.close(code=4008, reason="heartbeat_timeout")
                            except Exception:
                                pass
                            break
                except asyncio.CancelledError:
                    pass

            ws_watchdog_task = asyncio.create_task(ws_watchdog())

            try:
                while True:
                    raw = await websocket.receive_text()
                    msg = json.loads(raw)
                    mtype = msg.get("type")
                    if mtype == "heartbeat":
                        worker.touch()
                        worker.status = msg.get("status", worker.status)
                        worker.current_model = msg.get("current_model", worker.current_model)
                        if "n_ctx" in msg:
                            worker.n_ctx = msg.get("n_ctx")
                            if worker.requested_n_ctx is not None and worker.n_ctx == worker.requested_n_ctx:
                                worker.requested_n_ctx = None
                        gpu_stats = msg.get("gpu_stats")
                        if isinstance(gpu_stats, dict):
                            worker.gpu_stats = gpu_stats
                        await send({"type": "heartbeat_ack"})
                    elif mtype == "ack":
                        worker.touch()
                    elif mtype == "result":
                        worker.touch()
                        job_id = msg.get("job_id")
                        reg.complete(worker, job_id, msg.get("result"), msg.get("error"))
                    elif mtype == "stream_chunk":
                        worker.touch()
                        job_id = msg.get("job_id")
                        reg.mark_activity(worker, job_id)
                        job = worker.jobs.get(job_id)
                        if job is not None and job.stream_queue is not None:
                            if not (job.abandoned or job.done_event.is_set()):
                                chunk = {
                                    "delta": msg.get("delta", ""),
                                    "finish_reason": msg.get("finish_reason"),
                                }
                                if "tool_calls" in msg:
                                    chunk["tool_calls"] = msg["tool_calls"]
                                if msg.get("reasoning_content"):
                                    chunk["reasoning_content"] = msg["reasoning_content"]
                                if msg.get("usage") is not None:
                                    chunk["usage"] = msg["usage"]
                                try:
                                    # Bounded wait: never block the multiplexed WS receive loop
                                    await asyncio.wait_for(job.stream_queue.put(chunk), timeout=5.0)
                                except asyncio.TimeoutError:
                                    logger.warning(
                                        "Stream queue full for job %s on worker '%s'; slow client stalled. Abandoning job.",
                                        job.id, worker.worker_id)
                                    job.abandoned = True
                                    job.client_disconnect_detected_by = (
                                        job.client_disconnect_detected_by or "stream_queue_overflow")
                                    await reg.cancel_job_on_worker(
                                        worker, job, "client stream buffer overflow / stalled client")
                                    if not job.done_event.is_set():
                                        job.done_event.set()
                                        await worker.dec_in_flight()
                                        job.error = RuntimeError("client stalled: stream queue overflow")
                                    job.cancel_sentinels()
                                    job.stream_done_event.set()
                                    push_stream_sentinel(job.stream_queue, None, job=job)
                    elif mtype == "stream_done":
                        worker.touch()
                        job_id = msg.get("job_id")
                        job = worker.jobs.get(job_id)
                        result = msg.get("result", {}) or {}
                        # Record both worker-reported values *before* waking the
                        # stream generator (put(None)), so the generator's final
                        # log entry is race-free and always sees them. Reuse the
                        # log store's own sanitiser so a bogus (NaN/Inf/negative/
                        # non-numeric) reported TTFT can never reach either the
                        # in-memory Job diagnostics or the persisted entry.
                        if job is not None and isinstance(result, dict):
                            job.client_ttft_ms = _coerce_ms(result.get("ttft_ms"))
                        # Complete FIRST: the generator's final log entry reads
                        # job.result (e.g. the worker's usage fallback), so it
                        # must be assigned before the sentinel below wakes it.
                        reg.complete(worker, job_id, result, None)
                        if job is not None:
                            job.stream_done_event.set()
                            if job.stream_queue is not None:
                                push_stream_sentinel(job.stream_queue, None, job=job)
                    elif mtype == "error":
                        worker.touch()
                        job_id = msg.get("job_id")
                        job = worker.jobs.get(job_id)
                        if job is not None:
                            job.stream_done_event.set()
                            if job.stream_queue is not None:
                                push_stream_sentinel(job.stream_queue, {"error": msg.get("error", "unknown error")}, job=job)
                                push_stream_sentinel(job.stream_queue, None, job=job)
                        reg.complete(worker, job_id, None, msg.get("error", "unknown error"))
                    elif mtype == "models_update":
                        worker.models = msg.get("models", worker.models)
                    else:
                        logger.debug("Unknown WS message type from worker '%s': %s",
                                    worker_id, mtype)
            finally:
                if ws_watchdog_task is not None and not ws_watchdog_task.done():
                    ws_watchdog_task.cancel()
                dispatcher_task.cancel()

        except (WebSocketDisconnect, asyncio.TimeoutError):
            pass
        except Exception as e:
            logger.warning("Worker '%s' WS session error: %s", worker_id, e)
        finally:
            if authed and worker is not None and worker.ws is websocket:
                worker.ws = None
                worker.transport = None
                worker.mark_offline()
                logger.info("Worker '%s' disconnected from WebSocket.", worker_id)
                await reg.fail_in_flight_jobs_for_worker(
                    worker, "worker disconnected mid-request")

    # ----------------------------------------------------------------------- #
    # Long-poll Transport (Fallback)
    # ----------------------------------------------------------------------- #

    @router.post("/worker/register")
    async def worker_register(request: Request):
        body = await request.json()
        worker_id = body.get("worker_id")
        if not worker_id:
            raise HTTPException(status_code=400, detail="worker_id is required")
        if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
            raise HTTPException(status_code=401, detail="bad worker signature")

        worker = await reg.get_or_create(worker_id)
        if worker.is_online() and worker.transport == "ws":
            raise HTTPException(status_code=409, detail=(
                f"worker_id '{worker_id}' already has an active WebSocket connection"))
        apply_worker_hello(worker, body.get("models", {}), "poll")
        return {"status": "registered"}

    @router.get("/worker/poll")
    async def worker_poll(worker_id: str, timestamp: str, signature: str):
        if not verify_worker_auth(worker_id, timestamp, signature):
            raise HTTPException(status_code=401, detail="bad worker signature")
        worker = reg.get(worker_id)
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
        if worker.pending_cancel_job_ids:
            cancel_ids = list(worker.pending_cancel_job_ids)
            worker.pending_cancel_job_ids.clear()
            return {"job": None, "cancel_job_ids": cancel_ids, "cancel_job_id": cancel_ids[0]}
        job = await reg.wait_next_for_delivery(
            worker, timeout=CONFIG["long_poll_timeout_seconds"])
        if job is None:
            return {"job": None}
        worker.status = "busy"
        return {"job": {"job_id": job.id, "payload": job.payload}}

    @router.post("/worker/result")
    async def worker_result(request: Request):
        body = await request.json()
        worker_id = body.get("worker_id")
        if not worker_id:
            raise HTTPException(status_code=400, detail="worker_id is required")
        if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
            raise HTTPException(status_code=401, detail="bad worker signature")
        worker = reg.get(worker_id)
        if worker is None:
            raise HTTPException(status_code=404, detail="unknown worker_id")
        worker.touch()
        worker.status = "idle"
        job_id = body.get("job_id")
        ok = reg.complete(worker, job_id, body.get("result"), body.get("error"))
        return {"accepted": ok}

    @router.post("/worker/heartbeat")
    async def worker_heartbeat(request: Request):
        body = await request.json()
        worker_id = body.get("worker_id")
        if not worker_id:
            raise HTTPException(status_code=400, detail="worker_id is required")
        if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
            raise HTTPException(status_code=401, detail="bad worker signature")
        worker = reg.get(worker_id)
        if worker is None:
            raise HTTPException(status_code=404, detail=(
                "worker_id not registered -- call /worker/register first"))
        worker.touch()
        worker.status = body.get("status", worker.status)
        worker.current_model = body.get("current_model", worker.current_model)
        if "n_ctx" in body:
            worker.n_ctx = body.get("n_ctx")
            if worker.requested_n_ctx is not None and worker.n_ctx == worker.requested_n_ctx:
                worker.requested_n_ctx = None
                worker.pending_reload_n_ctx = None
        gpu_stats = body.get("gpu_stats")
        if isinstance(gpu_stats, dict):
            worker.gpu_stats = gpu_stats
        if "models" in body:
            worker.models = body["models"]

        response: Dict[str, Any] = {"status": "ok"}
        if worker.pending_cancel_job_ids:
            cancel_ids = list(worker.pending_cancel_job_ids)
            response["cancel_job_ids"] = cancel_ids
            response["cancel_job_id"] = cancel_ids[0]
            worker.pending_cancel_job_ids.clear()
        if worker.pending_kill_all:
            response["kill_all"] = True
            worker.pending_kill_all = False
        if worker.pending_reload_n_ctx is not None:
            response["reload_model"] = {"n_ctx": worker.pending_reload_n_ctx}
            worker.pending_reload_n_ctx = None
        return response

    @router.post("/worker/deregister")
    async def worker_deregister(request: Request):
        body = await request.json()
        worker_id = body.get("worker_id")
        if not worker_id:
            raise HTTPException(status_code=400, detail="worker_id is required")
        if not verify_worker_auth(worker_id, body.get("timestamp", ""), body.get("signature", "")):
            raise HTTPException(status_code=401, detail="bad worker signature")
        worker = reg.get(worker_id)
        if worker is not None:
            worker.ws = None
            worker.transport = None
            worker.mark_offline()
            logger.info("Worker '%s' explicitly deregistered.", worker_id)
            await reg.fail_in_flight_jobs_for_worker(worker, "worker deregistered")
        return {"status": "deregistered"}

    return router
