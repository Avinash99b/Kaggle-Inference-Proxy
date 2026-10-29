"""
Proxy-Server Package
================================================================================
Public package interface re-exporting core proxy components.
"""

from proxy_config import (
    CONFIG_PATH,
    CONFIG_ENV_VAR,
    DEFAULT_CONFIG,
    CONFIG,
    load_config_from_env,
    load_or_create_config,
    logger,
    require_proxy_shared_secret,
    check_client_key,
    make_worker_signature,
    verify_worker_auth,
    openai_error,
    _validate_context_fits_or_400,
)
from proxy_jobs import (
    Job,
    format_chat_completion,
    format_text_completion,
    format_embeddings_response,
    format_systemone_response,
    fake_sse_stream,
    to_stream_chat_chunk,
    to_stream_text_chunk,
    real_stream_generator,
    validate_chat_messages,
)
from proxy_workers import (
    WorkerState,
    WorkerRegistry,
    REGISTRY,
    route_or_503,
    run_job_and_wait,
    worker_supports_real_streaming,
)
from proxy_dashboard import (
    render_dashboard_html,
    handle_dashboard_request,
)
from proxy_server_app import (
    watchdog_loop,
    create_app,
)
from proxy_api import create_router

__all__ = [
    "CONFIG_PATH",
    "CONFIG_ENV_VAR",
    "DEFAULT_CONFIG",
    "CONFIG",
    "load_config_from_env",
    "load_or_create_config",
    "logger",
    "require_proxy_shared_secret",
    "check_client_key",
    "make_worker_signature",
    "verify_worker_auth",
    "openai_error",
    "_validate_context_fits_or_400",
    "Job",
    "format_chat_completion",
    "format_text_completion",
    "format_embeddings_response",
    "format_systemone_response",
    "fake_sse_stream",
    "to_stream_chat_chunk",
    "to_stream_text_chunk",
    "real_stream_generator",
    "validate_chat_messages",
    "WorkerState",
    "WorkerRegistry",
    "REGISTRY",
    "route_or_503",
    "run_job_and_wait",
    "worker_supports_real_streaming",
    "render_dashboard_html",
    "handle_dashboard_request",
    "watchdog_loop",
    "create_app",
    "create_router",
]
