"""
Orchestrator package.

Modular architecture:
- config: Constants, dataclasses (DeploymentState, AccountState, OrchestratorConfig), loading helpers.
- kaggle_auth: KaggleSessionManager, KaggleService, KaggleSessionError.
- deployment: NotebookGenerator, HuggingFaceService, newline splitting.
- state: RedisStore, StateManager.
- worker_pool: Orchestrator core service, WebSocketManager.
- server: FastAPI app factory, endpoints, and authentication middleware.
"""

from .config import (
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
    OrchestratorBootstrapConfig,
    OrchestratorRuntimeSettings,
    load_orchestrator_config,
    _json_safe_default,
    _normalize_status,
    canonical_notebook_status,
    _deployment_id_from_slug,
    _parse_iso8601,
    _load_source_file,
)

from .accounts import (
    AccountRepository,
    account_to_safe_dict,
    mask_secret,
)

from .state import (
    RedisStore,
    StateManager,
)

from .deployment import (
    NotebookGenerator,
    HuggingFaceService,
    _lines_with_newlines,
)

from .kaggle_auth import (
    KaggleSessionError,
    KaggleSessionManager,
    KaggleService,
)

from .worker_pool import (
    WebSocketManager,
    Orchestrator,
)

from .server import (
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

from .ui import (
    get_ui_dist_path,
    build_ui,
)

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
    "OrchestratorBootstrapConfig",
    "OrchestratorRuntimeSettings",
    "load_orchestrator_config",
    "AccountRepository",
    "account_to_safe_dict",
    "mask_secret",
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
    "get_ui_dist_path",
    "build_ui",
]
