"""
orchestrator.py

Bootstrap entry point and top-level re-exporter for Kaggle Inference Orchestrator.
Maintains 100% backwards-compatibility for existing tests, scripts, and runtime harnesses.
"""

from __future__ import annotations

import base64
import json
import os
import sys

# Alias in sys.modules for dual-import compatibility
if __name__ == "orchestrator":
    sys.modules.setdefault("Orchestrator.orchestrator", sys.modules["orchestrator"])
elif __name__ == "Orchestrator.orchestrator":
    sys.modules.setdefault("orchestrator", sys.modules["Orchestrator.orchestrator"])

import uvicorn

try:
    from Orchestrator.config import (
        CONFIG_ENV_VAR,
        SESSIONS_ENV_VAR,
        STATE_FILE,
        KERNELS_WORKDIR,
        NOTEBOOK_SLUG_PREFIX,
        VALID_MACHINE_SHAPES,
        WS_CLOSE_POLICY_VIOLATION,
        REAUTH_MIN_DAYS,
        REAUTH_MAX_DAYS,
        REDIS_KEY_SUFFIX,
        SESSION_REDIS_KEY_PREFIX,
        QUOTA_REDIS_KEY_PREFIX,
        SESSION_REDIS_TTL_SECONDS,
        QUOTA_REDIS_TTL_SECONDS,
        DEPLOYMENT_REDIS_TTL_SECONDS,
        DEPLOYMENT_REDIS_KEY_PREFIX,
        KAGGLE_HOMEPAGE_URL,
        KAGGLE_BASE,
        QUOTA_ENDPOINT,
        DeploymentState,
        AccountState,
        OrchestratorConfig,
        load_orchestrator_config,
        _json_safe_default,
        _normalize_status,
        canonical_notebook_status,
        _deployment_id_from_slug,
        _parse_iso8601,
        _load_source_file,
    )
    from Orchestrator.state import (
        RedisStore,
        StateManager,
    )
    from Orchestrator.deployment import (
        NotebookGenerator,
        HuggingFaceService,
        _lines_with_newlines,
    )
    from Orchestrator.kaggle_auth import (
        KaggleSessionError,
        KaggleSessionManager,
        KaggleService,
    )
    from Orchestrator.worker_pool import (
        WebSocketManager,
        Orchestrator,
    )
    from Orchestrator.server import (
        create_app,
        require_shared_secret,
        _websocket_secret_is_valid,
        _constant_time_eq,
        get_orchestrator,
        set_orchestrator,
        list_accounts,
        refresh_all_accounts,
        refresh_account,
        list_deployments,
        get_deployment,
        toggle_deployment_lock,
        get_settings,
        update_settings,
        get_orchestrator_settings,
        update_orchestrator_settings,
        get_orchestrator_accounts,
        create_orchestrator_account,
        update_orchestrator_account,
        delete_orchestrator_account,
        get_proxy_settings,
        update_proxy_settings,
        deploy,
        undeploy,
        delete_deployment,
        scale_deployments,
        refresh_status,
        list_model_files,
        health,
        dashboard_json,
        get_proxy_logs,
        websocket_endpoint,
    )
except (ImportError, ValueError):
    from config import (  # type: ignore
        CONFIG_ENV_VAR,
        SESSIONS_ENV_VAR,
        STATE_FILE,
        KERNELS_WORKDIR,
        NOTEBOOK_SLUG_PREFIX,
        VALID_MACHINE_SHAPES,
        WS_CLOSE_POLICY_VIOLATION,
        REAUTH_MIN_DAYS,
        REAUTH_MAX_DAYS,
        REDIS_KEY_SUFFIX,
        SESSION_REDIS_KEY_PREFIX,
        QUOTA_REDIS_KEY_PREFIX,
        SESSION_REDIS_TTL_SECONDS,
        QUOTA_REDIS_TTL_SECONDS,
        DEPLOYMENT_REDIS_TTL_SECONDS,
        DEPLOYMENT_REDIS_KEY_PREFIX,
        KAGGLE_HOMEPAGE_URL,
        KAGGLE_BASE,
        QUOTA_ENDPOINT,
        DeploymentState,
        AccountState,
        OrchestratorConfig,
        load_orchestrator_config,
        _json_safe_default,
        _normalize_status,
        canonical_notebook_status,
        _deployment_id_from_slug,
        _parse_iso8601,
        _load_source_file,
    )
    from state import (  # type: ignore
        RedisStore,
        StateManager,
    )
    from deployment import (  # type: ignore
        NotebookGenerator,
        HuggingFaceService,
        _lines_with_newlines,
    )
    from kaggle_auth import (  # type: ignore
        KaggleSessionError,
        KaggleSessionManager,
        KaggleService,
    )
    from worker_pool import (  # type: ignore
        WebSocketManager,
        Orchestrator,
    )
    from server import (  # type: ignore
        create_app,
        require_shared_secret,
        _websocket_secret_is_valid,
        _constant_time_eq,
        get_orchestrator,
        set_orchestrator,
        list_accounts,
        refresh_all_accounts,
        refresh_account,
        list_deployments,
        get_deployment,
        toggle_deployment_lock,
        get_settings,
        update_settings,
        get_orchestrator_settings,
        update_orchestrator_settings,
        get_orchestrator_accounts,
        create_orchestrator_account,
        update_orchestrator_account,
        delete_orchestrator_account,
        get_proxy_settings,
        update_proxy_settings,
        deploy,
        undeploy,
        delete_deployment,
        scale_deployments,
        refresh_status,
        list_model_files,
        health,
        dashboard_json,
        get_proxy_logs,
        websocket_endpoint,
    )


# Global instances wired together
orch = Orchestrator()
set_orchestrator(orch)
app = create_app(orch)


__all__ = [
    "CONFIG_ENV_VAR",
    "SESSIONS_ENV_VAR",
    "STATE_FILE",
    "KERNELS_WORKDIR",
    "NOTEBOOK_SLUG_PREFIX",
    "VALID_MACHINE_SHAPES",
    "WS_CLOSE_POLICY_VIOLATION",
    "REAUTH_MIN_DAYS",
    "REAUTH_MAX_DAYS",
    "REDIS_KEY_SUFFIX",
    "SESSION_REDIS_KEY_PREFIX",
    "QUOTA_REDIS_KEY_PREFIX",
    "SESSION_REDIS_TTL_SECONDS",
    "QUOTA_REDIS_TTL_SECONDS",
    "DEPLOYMENT_REDIS_TTL_SECONDS",
    "DEPLOYMENT_REDIS_KEY_PREFIX",
    "KAGGLE_HOMEPAGE_URL",
    "KAGGLE_BASE",
    "QUOTA_ENDPOINT",
    "DeploymentState",
    "AccountState",
    "OrchestratorConfig",
    "load_orchestrator_config",
    "_json_safe_default",
    "_normalize_status",
    "canonical_notebook_status",
    "_deployment_id_from_slug",
    "_parse_iso8601",
    "_load_source_file",
    "RedisStore",
    "StateManager",
    "NotebookGenerator",
    "HuggingFaceService",
    "_lines_with_newlines",
    "KaggleSessionError",
    "KaggleSessionManager",
    "KaggleService",
    "WebSocketManager",
    "Orchestrator",
    "create_app",
    "require_shared_secret",
    "_websocket_secret_is_valid",
    "_constant_time_eq",
    "get_orchestrator",
    "set_orchestrator",
    "list_accounts",
    "refresh_all_accounts",
    "refresh_account",
    "list_deployments",
    "get_deployment",
    "toggle_deployment_lock",
    "get_settings",
    "update_settings",
    "get_orchestrator_settings",
    "update_orchestrator_settings",
    "get_orchestrator_accounts",
    "create_orchestrator_account",
    "update_orchestrator_account",
    "delete_orchestrator_account",
    "get_proxy_settings",
    "update_proxy_settings",
    "deploy",
    "undeploy",
    "delete_deployment",
    "scale_deployments",
    "refresh_status",
    "list_model_files",
    "health",
    "dashboard_json",
    "get_proxy_logs",
    "websocket_endpoint",
    "orch",
    "app",
]


if __name__ == "__main__":
    try:
        raw_env_value = os.environ.get(CONFIG_ENV_VAR, "")
        config_dict = json.loads(base64.b64decode(raw_env_value).decode("utf-8")) if raw_env_value else {}
        port = config_dict.get("orchestrator_port", 5000)
    except Exception as e:
        print(f"Warning: Could not read {CONFIG_ENV_VAR}, using default port 5000: {e}")
        port = 5000

    print(f"Starting Kaggle Orchestrator on port {port}...")
    uvicorn.run(
        "orchestrator:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info"
    )
