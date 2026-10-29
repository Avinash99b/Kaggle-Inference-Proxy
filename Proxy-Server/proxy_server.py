"""
proxy_server.py
================================================================================
Public-facing, OpenAI-compatible API proxy — MULTI-WORKER ROUTER.

Thin bootstrap entrypoint that initializes the FastAPI application, wires
modular components together, starts uvicorn, and re-exports all public
classes and helper functions for full backward compatibility.
"""

from __future__ import annotations

import uvicorn

# Configuration, logging, auth, and validation
from proxy_config import (
    CONFIG_PATH,
    CONFIG_ENV_VAR,
    DEFAULT_CONFIG,
    DEFAULT_RUNTIME_SETTINGS,
    CONFIG,
    get_proxy_runtime_settings,
    save_proxy_runtime_settings,
    _merge_config,
    load_config_from_env,
    load_or_create_config,
    logger,
    PROXY_LOGS_FILE,
    MAX_INFERENCE_LOG_ENTRIES,
    _load_proxy_logs,
    _save_proxy_logs,
    _sync_log_proxy_request,
    log_proxy_request,
    _coerce_ms,
    get_proxy_logs,
    get_inference_logs,
    export_inference_logs,
    clear_inference_logs,
    redact_images,
    sanitize_log_payload,
    _constant_time_eq,
    _get_orchestrator_api_secret_fallback,
    require_proxy_shared_secret,
    check_client_key,
    make_worker_signature,
    verify_worker_auth,
    openai_error,
    _estimate_tokens_from_chars,
    _estimate_chat_prompt_tokens,
    _validate_context_fits_or_400,
)

# Jobs, formatters, and request helpers
from proxy_jobs import (
    Job,
    format_chat_completion,
    format_text_completion,
    format_embeddings_response,
    format_systemone_response,
    finalize_usage,
    resolve_usage,
    result_text_for_usage,
    tool_calls_text_for_usage,
    fake_sse_stream,
    to_stream_chat_chunk,
    to_stream_text_chunk,
    real_stream_generator,
    extract_tool_call_fields,
    normalize_generation_params,
    affinity_worker_id,
    _VALID_CONTENT_BLOCK_TYPES,
    validate_chat_messages,
    extract_conversation_id,
)

# Workers, registry, and execution routing
from proxy_workers import (
    WorkerState,
    WorkerRegistry,
    REGISTRY,
    route_or_503,
    run_job_and_wait,
    worker_supports_real_streaming,
    apply_worker_hello,
    replay_pending_worker_controls,
)

# Dashboard
from proxy_dashboard import (
    render_dashboard_html,
    handle_dashboard_request,
)

# Server factory & watchdog
from proxy_server_app import (
    watchdog_loop,
    create_app,
)

# API router
from proxy_api import create_router

# Create the default application instance
app = create_app()

__all__ = [
    "CONFIG_PATH",
    "CONFIG_ENV_VAR",
    "DEFAULT_CONFIG",
    "DEFAULT_RUNTIME_SETTINGS",
    "CONFIG",
    "get_proxy_runtime_settings",
    "save_proxy_runtime_settings",
    "_merge_config",
    "load_config_from_env",
    "load_or_create_config",
    "logger",
    "PROXY_LOGS_FILE",
    "MAX_INFERENCE_LOG_ENTRIES",
    "_load_proxy_logs",
    "_save_proxy_logs",
    "_sync_log_proxy_request",
    "log_proxy_request",
    "_coerce_ms",
    "get_proxy_logs",
    "get_inference_logs",
    "export_inference_logs",
    "clear_inference_logs",
    "redact_images",
    "sanitize_log_payload",
    "_constant_time_eq",
    "_get_orchestrator_api_secret_fallback",
    "require_proxy_shared_secret",
    "check_client_key",
    "make_worker_signature",
    "verify_worker_auth",
    "openai_error",
    "_estimate_tokens_from_chars",
    "_estimate_chat_prompt_tokens",
    "_validate_context_fits_or_400",
    "Job",
    "format_chat_completion",
    "format_text_completion",
    "format_embeddings_response",
    "format_systemone_response",
    "finalize_usage",
    "resolve_usage",
    "result_text_for_usage",
    "tool_calls_text_for_usage",
    "fake_sse_stream",
    "to_stream_chat_chunk",
    "to_stream_text_chunk",
    "real_stream_generator",
    "extract_tool_call_fields",
    "normalize_generation_params",
    "affinity_worker_id",
    "_VALID_CONTENT_BLOCK_TYPES",
    "validate_chat_messages",
    "extract_conversation_id",
    "WorkerState",
    "WorkerRegistry",
    "REGISTRY",
    "route_or_503",
    "run_job_and_wait",
    "worker_supports_real_streaming",
    "apply_worker_hello",
    "replay_pending_worker_controls",
    "render_dashboard_html",
    "handle_dashboard_request",
    "watchdog_loop",
    "create_app",
    "create_router",
    "app",
]

if __name__ == "__main__":
    uvicorn.run(app, host=CONFIG["host"], port=CONFIG["port"], log_level="info")
