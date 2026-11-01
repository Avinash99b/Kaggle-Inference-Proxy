"""
config.py

Configuration data models, constants, and loading utilities for Kaggle Inference Orchestrator.
"""

from __future__ import annotations

import base64
import binascii
import enum
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, List, Optional
from fastapi import HTTPException

# Alias in sys.modules for dual-import compatibility (Orchestrator.config vs config)
if __name__ == "config":
    sys.modules.setdefault("Orchestrator.config", sys.modules["config"])
elif __name__ == "Orchestrator.config":
    sys.modules.setdefault("config", sys.modules["Orchestrator.config"])

logger = logging.getLogger(__name__)

def configure_logging(level_name: str = "INFO") -> None:
    """Configures the root logger with timestamp, level, and component name."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s:%(name)s:%(message)s",
        force=True,
    )

configure_logging(os.environ.get("LOG_LEVEL", "INFO"))

###############################################################################
# Constants
###############################################################################

CONFIG_ENV_VAR = "ORCHESTRATOR_CONFIG"
STATE_FILE = "orchestrator_state.json"
KERNELS_WORKDIR = "/tmp/orchestrator_kernels"

NOTEBOOK_SLUG_PREFIX = "orchestrated-inference-"

VALID_MACHINE_SHAPES = {
    "NvidiaTeslaT4",
    "NvidiaTeslaP100",
    "NvidiaTpuVmV38",
    "None",
}

WS_CLOSE_POLICY_VIOLATION = 1008

DEFAULT_ROTATION_THRESHOLD_MINUTES = 45.0
DEFAULT_DRAIN_TIMEOUT_SECONDS = 300.0
ROTATION_LOCK_TTL_SECONDS = 1800

# Rotation statuses in which the rotation coordinator owns a persistent
# deployment's lifecycle. While a deployment (or a replacement it is
# provisioning) is in one of these states the auto-restart watchdog must stay
# out of the way — rotation is already respawning/handing over the session and a
# second concurrent restart would duplicate it.
ROTATION_ACTIVE_STATUSES = frozenset({
    "triggered",
    "provisioning",
    "validating",
    "handover",
    "draining",
    "retiring",
})

# A persistent deployment that has been rotated away from (its replacement took
# over) is deliberately retired; it must never be auto-restarted.
ROTATION_RETIRED_STATUS = "completed"

# Default cadence/ceiling for the persistent-deployment auto-restart watchdog.
# A restart attempt is never made more often than the base interval, and
# consecutive failures back off exponentially up to the ceiling.
DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS = 60.0
DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS = 900.0

# Upper bound for a caller-supplied rotation threshold. Rotation triggers when a
# session's remaining lifetime drops to/below the threshold, so a threshold
# larger than any real session lifetime is meaningless; the API rejects such
# values up-front (400) instead of silently persisting them.
MAX_ROTATION_THRESHOLD_MINUTES = 24 * 60.0  # 1440 minutes (24h)

WORKLOAD_TYPE_MODEL = "model"
WORKLOAD_TYPE_SCRIPT = "script"
WORKLOAD_TYPE_NOTEBOOK = "notebook"
VALID_WORKLOAD_TYPES = {
    WORKLOAD_TYPE_MODEL,
    WORKLOAD_TYPE_SCRIPT,
    WORKLOAD_TYPE_NOTEBOOK,
}

# Statuses that mean a deployment no longer occupies capacity on its account.
# Anything NOT in this set is considered active (creating/created/running/idle/
# unknown transitional states).
TERMINAL_DEPLOYMENT_STATUSES = frozenset({"stopped", "completed", "complete", "error"})

# Persistent auto-restart eligibility is defined in terms of this vocabulary: a
# *persistent* deployment is eligible for watchdog auto-restart exactly when
# ``is_terminal_deployment_status(status)`` is true AND ``user_stopped`` is
# false. Because ``is_terminal_deployment_status`` is ``not
# is_active_deployment_status``, the eligible set is every non-active status —
# the four named terminal statuses above ("stopped", "completed", "complete",
# "error") plus every cancel-family status (CANCEL_REQUESTED /
# CANCEL_ACKNOWLEDGED / ...), which is terminal for capacity. Unknown statuses
# are NOT eligible (they still look active). The only exclusions are an explicit
# user Stop (``user_stopped``) and a deleted record. See
# ``worker_pool.PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES`` for the explicit
# constant and ``Orchestrator._should_auto_restart`` for the enforcement.

# Default number of concurrent active deployments allowed per Kaggle account.
# 1 preserves the historical single-deployment-per-account behavior.
DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT = 1

# Bounds for the bulk deployment / bulk delete APIs. All enforced server-side.
MAX_BULK_DEPLOY_COUNT = 100
MAX_BULK_DELETE_COUNT = 500

# In-memory bulk-deployment job lifecycle. Jobs only need to survive a browser
# refresh (not a process restart), so they live on the Orchestrator instance.
JOB_STATUS_QUEUED = "queued"
JOB_STATUS_RUNNING = "running"
JOB_STATUS_COMPLETED = "completed"
JOB_STATUS_PARTIALLY_COMPLETED = "partially_completed"
JOB_STATUS_FAILED = "failed"
# Statuses that mean a bulk job has stopped making progress.
TERMINAL_BULK_JOB_STATUSES = frozenset({
    JOB_STATUS_COMPLETED,
    JOB_STATUS_PARTIALLY_COMPLETED,
    JOB_STATUS_FAILED,
})

# Reason reported when a bulk job cannot create everything it was asked for.
# Quota is deliberately NOT a reason: quota never filters or blocks deployments.
BULK_SHORTFALL_REASON = "insufficient eligible account capacity"


def is_active_deployment_status(status: Any) -> bool:
    """True when `status` represents an active (capacity-occupying) deployment."""
    if status is None:
        return True
    token = _status_token(status)
    if token in TERMINAL_DEPLOYMENT_STATUSES:
        return False
    # Any cancel-family state (CANCEL_REQUESTED / CANCEL_ACKNOWLEDGED / ...) is
    # terminal for capacity purposes: the notebook is going away and must not
    # keep occupying the account's deployment slot. Kaggle reports these as
    # kernel enum names such as "CANCEL_ACKNOWLEDGED", so relying on an exact
    # spelling match would leave an unrecognised form looking like a live worker
    # and block every further deploy on that account.
    return "cancel" not in token


def is_terminal_deployment_status(status: Any) -> bool:
    return not is_active_deployment_status(status)


def is_deployment_kill_protected(deployment: Any) -> bool:
    """True when a deployment must be excluded from *automatic* termination.

    Both explicit user protection mechanisms have the same effect on scheduled
    / automatic cleanup:

    - ``kill_locked``: the legacy deployment lock (toggled from the UI).
    - ``is_persistent``: a persistent deployment, which is continuously kept
      alive by blue-green session rotation and must never be killed by the
      scheduled auto-kill or any other automatic cleanup path.

    A protected deployment can still be stopped explicitly by the user (or by
    the rotation coordinator retiring the old session), but it must never be
    reaped by a timeout-driven lifecycle decision.
    """
    if deployment is None:
        return False
    return bool(
        getattr(deployment, "kill_locked", False)
        or getattr(deployment, "is_persistent", False)
    )


def coerce_max_deployments_per_account(value: Any, default: int = DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT) -> int:
    """Coerce a persisted/API value to a valid capacity (integer >= 1).

    Malformed values (None, "", non-numeric, < 1) fall back to `default` so a
    corrupt persisted setting can never disable deployments or crash startup.
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value if value >= 1 else default
    if isinstance(value, float):
        if value >= 1 and value.is_integer():
            return int(value)
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = int(text)
        except (TypeError, ValueError):
            return default
        return parsed if parsed >= 1 else default
    return default

ROTATION_STRATEGY_DRAIN = "drain"
ROTATION_STRATEGY_STOP_THEN_START = "stop_then_start"
VALID_ROTATION_STRATEGIES = {
    ROTATION_STRATEGY_DRAIN,
    ROTATION_STRATEGY_STOP_THEN_START,
}

REDIS_KEY_SUFFIX = os.environ.get("REDIS_KEY_SUFFIX", "llama-cpp")
QUOTA_REDIS_KEY_PREFIX = f"kaggle-quota-{REDIS_KEY_SUFFIX}"
QUOTA_REDIS_TTL_SECONDS = 7 * 24 * 3600
DEPLOYMENT_REDIS_TTL_SECONDS = 7 * 24 * 3600
DEPLOYMENT_REDIS_KEY_PREFIX = f"orchestrator-deployment-{REDIS_KEY_SUFFIX}"

KAGGLE_HOMEPAGE_URL = "https://www.kaggle.com/"
KAGGLE_BASE = "https://www.kaggle.com"
QUOTA_ENDPOINT = "/api/i/kernels.KernelsService/GetAcceleratorQuotaStatistics"


###############################################################################
# JSON & Serialization Helpers
###############################################################################

def _json_safe_default(obj: Any) -> Any:
    """
    Fallback encoder for json.dump(..., default=_json_safe_default).
    Coerces Enum to .value, and falls back to str(obj).
    """
    if isinstance(obj, enum.Enum):
        return obj.value
    return str(obj)


def _normalize_status(raw_status: Any) -> str:
    """
    Coerces whatever kernels_status() handed back into a plain string.
    """
    if raw_status is None:
        return "error"
    if isinstance(raw_status, enum.Enum):
        value = raw_status.value
        return value if isinstance(value, str) else raw_status.name
    return str(raw_status)


def _status_token(status: Any) -> str:
    """Fold any Kaggle status representation into a comparable token.

    Returns the stringified status lowercased with every non-alphanumeric
    character removed, so ``KernelWorkerStatus.CANCEL_ACKNOWLEDGED``,
    ``"CANCEL_ACKNOWLEDGED"``, ``"cancelAcknowledged"`` and
    ``"cancel-acknowledged"`` all collapse to the same key.
    """
    if isinstance(status, enum.Enum):
        value = status.value
        status = value if isinstance(value, str) else status.name
    return "".join(ch for ch in str(status or "").strip().lower() if ch.isalnum())


# Kaggle reports a kernel's state as the ``KernelWorkerStatus`` enum: QUEUED,
# RUNNING, COMPLETE, ERROR, CANCEL_REQUESTED, CANCEL_ACKNOWLEDGED, NEW_SCRIPT.
# Which spelling reaches us depends on the SDK/API version (a real enum, its
# ``.name``, the older camelCase string, or a human phrase), so every form is
# keyed by its folded token (:func:`_status_token`) rather than verbatim.
_NOTEBOOK_STATUS_ALIASES = {
    "queued": "idle",
    "pending": "idle",
    "running": "running",
    "busy": "running",
    "complete": "completed",
    "completed": "completed",
    "timeout": "completed",
    "timedout": "completed",
    "expired": "completed",
    "cancelled": "stopped",
    "canceled": "stopped",
    "cancelpending": "stopped",
    "cancelrequested": "stopped",
    "cancelacknowledged": "stopped",
    "stopped": "stopped",
    "draft": "stopped",
    "failed": "error",
    "error": "error",
}


def canonical_notebook_status(status: Any) -> str:
    """Map a raw Kaggle kernel status onto this orchestrator's vocabulary.

    Returns one of ``idle`` / ``running`` / ``completed`` / ``stopped`` /
    ``error``, or the original (stringified) status when it is unrecognised.
    Unknown statuses are deliberately left untouched so a brand-new Kaggle state
    stays visible instead of being silently coerced;
    :func:`is_active_deployment_status` decides what it means for capacity.
    """
    if status is None:
        return "error"
    mapped = _NOTEBOOK_STATUS_ALIASES.get(_status_token(status))
    return mapped if mapped else _normalize_status(status)


def _deployment_id_from_slug(slug: str) -> Optional[str]:
    """
    Extracts the deployment id from a notebook slug of the form
    `orchestrated-inference-<deployment_id>`.
    """
    if not slug or not slug.startswith(NOTEBOOK_SLUG_PREFIX):
        return None
    deployment_id = slug[len(NOTEBOOK_SLUG_PREFIX):]
    return deployment_id or None


def _parse_iso8601(value: Optional[str]) -> Optional[datetime]:
    """Best-effort ISO-8601 -> aware datetime parse. Returns None on any failure."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None


def _load_source_file(path: str, label: str) -> str:
    """
    Reads a worker script's full source text from a local file.
    Raises RuntimeError if the file cannot be read.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        raise RuntimeError(
            f"Failed to read {label} from {path}: {e}. The notebook embeds "
            f"worker sources via %%writefile cells, so the local files are "
            f"required -- there are no URLs anymore. Set 'inference_client_file' "
            f"and the 'llama_server_*_file' keys in the config to point at the "
            f"Proxy-Client sources."
        ) from e


###############################################################################
# Data Models / Dataclasses
###############################################################################

@dataclass
class DeploymentState:
    """Represents one deployment running on one Kaggle account."""

    deployment_id: str
    username: str = ""
    model_name: str = ""
    model_repo: str = ""
    model_file: str = ""
    notebook_id: str = ""
    notebook_url: str = ""
    notebook_status: str = "unknown"
    worker_id: str = ""
    created_at: float = field(default_factory=time.time)
    mmproj_file: Optional[str] = None
    started_at: Optional[float] = None
    last_status_check: float = field(default_factory=time.time)
    error_message: Optional[str] = None
    quota_reserved_seconds: int = 0
    config: Optional[dict] = None
    idle_since: Optional[float] = None
    kill_locked: bool = False
    failed_account_ids: List[str] = field(default_factory=list)
    workload_type: str = WORKLOAD_TYPE_MODEL
    workload_spec: Optional[dict] = None
    enable_gpu: bool = True
    keep_alive: bool = False
    is_persistent: bool = False
    is_public: bool = True
    rotation_status: str = "none"  # "none" | "active" | "triggered" | "provisioning" | "validating" | "handover" | "draining" | "retiring" | "completed" | "failed"
    rotation_target_id: Optional[str] = None
    rotation_parent_id: Optional[str] = None
    rotation_attempt: int = 0
    rotation_started_at: Optional[float] = None
    last_rotation_result: Optional[str] = None
    rotation_strategy: str = ROTATION_STRATEGY_DRAIN
    rotation_threshold_minutes: float = DEFAULT_ROTATION_THRESHOLD_MINUTES
    drain_timeout_seconds: float = DEFAULT_DRAIN_TIMEOUT_SECONDS
    draining_since: Optional[float] = None
    # --- Persistent auto-restart bookkeeping -------------------------------- #
    # Persistent deployments must never stay down: any terminal state that was
    # not explicitly requested by the user (Stop) or made impossible by a
    # deletion is repaired by the auto-restart watchdog.
    #
    # ``user_stopped`` is the ONLY user-intent signal: it is set when Stop is
    # pressed in the UI and cleared by anything that creates/restarts the
    # deployment. It is deliberately NOT set by internal stops (rotation
    # retirement, failover, cleanup).
    user_stopped: bool = False
    # Successful automatic restarts (in-place kernel re-push) for this record.
    auto_restart_count: int = 0
    auto_restart_last_at: Optional[float] = None
    # First observed RUNNING timestamp for the current continuous healthy window.
    auto_restart_running_since: Optional[float] = None
    # Earliest wall-clock time another restart attempt may be made. Carries both
    # the minimum interval between attempts and the exponential failure backoff.
    auto_restart_next_at: Optional[float] = None
    # Consecutive restart attempts without a sustained healthy running window.
    auto_restart_failures: int = 0
    auto_restart_last_error: Optional[str] = None
    # True while the session-rotation coordinator owns this record's lifecycle
    # (e.g. a rotation replacement that has not been handed over yet). The
    # auto-restart watchdog never touches a rotation-managed record.
    rotation_managed: bool = False
    # True for a record reconstructed from Kaggle alone: its local state was
    # lost/purged while the notebook still exists on Kaggle, so there is NO
    # workload spec to redeploy. Such a record keeps its real notebook identity
    # but is surfaced explicitly as recovered (and is never silently presented
    # as a normal, restartable deployment). ``model_repo``/``model_file`` stay
    # empty rather than being filled with the legacy "unknown" placeholder.
    recovered_from_kaggle: bool = False

    def __init__(
        self,
        deployment_id: str = "",
        username: str = "",
        model_name: str = "",
        model_repo: str = "",
        model_file: str = "",
        notebook_id: str = "",
        notebook_url: str = "",
        notebook_status: str = "unknown",
        worker_id: str = "",
        created_at: Optional[float] = None,
        mmproj_file: Optional[str] = None,
        started_at: Optional[float] = None,
        last_status_check: Optional[float] = None,
        error_message: Optional[str] = None,
        quota_reserved_seconds: int = 0,
        config: Optional[dict] = None,
        idle_since: Optional[float] = None,
        kill_locked: bool = False,
        failed_account_ids: Optional[List[str]] = None,
        workload_type: str = WORKLOAD_TYPE_MODEL,
        workload_spec: Optional[dict] = None,
        enable_gpu: bool = True,
        keep_alive: bool = False,
        is_persistent: bool = False,
        is_public: bool = True,
        rotation_status: str = "none",
        rotation_target_id: Optional[str] = None,
        rotation_parent_id: Optional[str] = None,
        rotation_attempt: int = 0,
        rotation_started_at: Optional[float] = None,
        last_rotation_result: Optional[str] = None,
        rotation_strategy: str = ROTATION_STRATEGY_DRAIN,
        rotation_threshold_minutes: float = DEFAULT_ROTATION_THRESHOLD_MINUTES,
        drain_timeout_seconds: float = DEFAULT_DRAIN_TIMEOUT_SECONDS,
        draining_since: Optional[float] = None,
        user_stopped: bool = False,
        auto_restart_count: int = 0,
        auto_restart_last_at: Optional[float] = None,
        auto_restart_running_since: Optional[float] = None,
        auto_restart_next_at: Optional[float] = None,
        auto_restart_failures: int = 0,
        auto_restart_last_error: Optional[str] = None,
        rotation_managed: bool = False,
        recovered_from_kaggle: bool = False,
        account_id: Optional[str] = None,
        **kwargs: Any,
    ):
        self.deployment_id = deployment_id
        self.username = username or account_id or ""
        self.model_name = model_name
        self.model_repo = model_repo
        self.model_file = model_file
        self.notebook_id = notebook_id
        self.notebook_url = notebook_url
        self.notebook_status = notebook_status
        # WORKER_ID must be unique per *deployment*, not per account: a Kaggle
        # account can run several deployments at once (rotation overlap,
        # redeploys with max_deployments_per_account >= 2). If they all used the
        # account name, every deployment would connect to the proxy with the
        # same worker_id and evict the others in an endless session_takeover
        # loop.
        self.worker_id = worker_id or (
            f"{self.username}-{deployment_id}" if deployment_id else self.username)
        self.created_at = created_at if created_at is not None else time.time()
        self.mmproj_file = mmproj_file
        self.started_at = started_at
        self.last_status_check = last_status_check if last_status_check is not None else time.time()
        self.error_message = error_message
        self.quota_reserved_seconds = quota_reserved_seconds
        self.config = config
        self.idle_since = idle_since
        self.kill_locked = kill_locked
        self.failed_account_ids = failed_account_ids if failed_account_ids is not None else []
        self.workload_type = workload_type
        self.workload_spec = workload_spec
        self.enable_gpu = enable_gpu
        self.keep_alive = keep_alive
        self.is_persistent = is_persistent
        self.is_public = is_public
        self.rotation_status = rotation_status
        self.rotation_target_id = rotation_target_id
        self.rotation_parent_id = rotation_parent_id
        self.rotation_attempt = rotation_attempt
        self.rotation_started_at = rotation_started_at
        self.last_rotation_result = last_rotation_result
        self.rotation_strategy = rotation_strategy
        self.rotation_threshold_minutes = rotation_threshold_minutes
        self.drain_timeout_seconds = drain_timeout_seconds
        self.draining_since = draining_since
        self.user_stopped = bool(user_stopped)
        self.auto_restart_count = int(auto_restart_count or 0)
        self.auto_restart_last_at = auto_restart_last_at
        self.auto_restart_running_since = auto_restart_running_since
        self.auto_restart_next_at = auto_restart_next_at
        self.auto_restart_failures = int(auto_restart_failures or 0)
        self.auto_restart_last_error = auto_restart_last_error
        self.rotation_managed = bool(rotation_managed)
        self.recovered_from_kaggle = bool(recovered_from_kaggle)

    @property
    def account_id(self) -> str:
        return self.username

    @account_id.setter
    def account_id(self, val: str):
        self.username = val


@dataclass
class AccountState:
    """Represents one Kaggle account with quota information."""

    username: str
    kaggle_api_token: str = ""
    gpu_quota_total_seconds: int = 0
    gpu_quota_used_seconds: int = 0
    gpu_quota_remaining_seconds: int = 0
    gpu_quota_refresh_time: str = ""
    last_quota_update: float = 0
    # ``deployment`` is retained for backward compatibility as the *primary*
    # active deployment pointer. It is NOT authoritative for capacity maths;
    # the Orchestrator's deployments registry (keyed by account + active
    # status) is the source of truth. See Orchestrator.active_deployments_for_account.
    deployment: Optional[DeploymentState] = None
    # All currently-active deployment ids for this account. Maintained by the
    # Orchestrator from the deployments registry; persisted for convenience and
    # used to derive active_deployment_id compatibility.
    active_deployment_ids: List[str] = field(default_factory=list)
    enabled: bool = True

    def __init__(
        self,
        username: str = "",
        kaggle_api_token: str = "",
        gpu_quota_total_seconds: int = 0,
        gpu_quota_used_seconds: int = 0,
        gpu_quota_remaining_seconds: int = 0,
        gpu_quota_refresh_time: str = "",
        last_quota_update: float = 0,
        deployment: Optional[DeploymentState] = None,
        active_deployment_ids: Optional[List[str]] = None,
        enabled: bool = True,
        account_id: Optional[str] = None,
        kaggle_username: Optional[str] = None,
        password: Optional[str] = None,
        **kwargs: Any,
    ):
        self.username = username or account_id or kaggle_username or ""
        self.kaggle_api_token = kaggle_api_token or ""
        self.gpu_quota_total_seconds = gpu_quota_total_seconds
        self.gpu_quota_used_seconds = gpu_quota_used_seconds
        self.gpu_quota_remaining_seconds = gpu_quota_remaining_seconds
        self.gpu_quota_refresh_time = gpu_quota_refresh_time
        self.last_quota_update = last_quota_update
        self.deployment = deployment
        # Legacy state may carry only ``deployment``; seed the id list from it.
        ids = list(active_deployment_ids) if active_deployment_ids else []
        if deployment is not None and getattr(deployment, "deployment_id", None):
            if deployment.deployment_id not in ids and is_active_deployment_status(
                getattr(deployment, "notebook_status", None)
            ):
                ids.append(deployment.deployment_id)
        self.active_deployment_ids = ids
        self.enabled = enabled

    @property
    def active_deployment_id(self) -> Optional[str]:
        """Compatibility accessor: primary active deployment id (or None)."""
        if self.deployment is not None and getattr(self.deployment, "deployment_id", None):
            return self.deployment.deployment_id
        return self.active_deployment_ids[0] if self.active_deployment_ids else None

    def has_active_deployment(self) -> bool:
        if self.active_deployment_ids:
            return True
        return self.deployment is not None and is_active_deployment_status(
            getattr(self.deployment, "notebook_status", None)
        )

    @property
    def account_id(self) -> str:
        return self.username

    @account_id.setter
    def account_id(self, val: str):
        self.username = val

    @property
    def kaggle_username(self) -> str:
        return self.username

    @kaggle_username.setter
    def kaggle_username(self, val: str):
        self.username = val


@dataclass
class OrchestratorBootstrapConfig:
    """Minimal bootstrap configuration required for Orchestrator to start."""

    proxy_url: str = "http://127.0.0.1:8000"
    proxy_shared_secret: str = ""
    orchestrator_api_shared_secret: str = ""
    orchestrator_port: int = 5000
    redis_url: Optional[str] = None
    inference_client_file: str = ""
    llama_server_binary_file: Optional[str] = None
    llama_server_client_file: Optional[str] = None
    llama_server_supervisor_file: Optional[str] = None


@dataclass
class OrchestratorRuntimeSettings:
    """Persistent and hot-reloadable runtime settings for Orchestrator."""

    hf_token: Optional[str] = None
    quota_refresh_interval_minutes: float = 10.0
    deployment_status_check_interval_seconds: int = 30
    deployment_reconcile_interval_seconds: int = 3600
    machine_shape: str = "NvidiaTeslaT4"
    enable_tpu: bool = False
    max_deployment_age_hours: float = 12.0
    completed_deployment_retention_days: float = 10.0
    scheduled_auto_kill_enabled: bool = False
    scheduled_auto_kill_time: str = "03:00"
    session_limit_hours: float = 11.0
    max_deployments_per_account: int = DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT
    default_deployment_is_public: bool = True
    logging_level: str = "INFO"
    # Persistent deployments must never stay down. When enabled, any persistent
    # deployment that reaches a terminal state without the user having stopped
    # it (and that was not deleted / retired by rotation) is automatically
    # restarted in place. Backoff is exponential: base * 2^(failures-1), capped.
    persistent_auto_restart_enabled: bool = True
    persistent_restart_backoff_seconds: float = DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS
    persistent_restart_max_backoff_seconds: float = DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS
    # Pinned native llama-server binary URL + SHA256, injected into every model
    # (LLM) deployment notebook. Empty SHA means "not configured yet", which
    # blocks starting any model deployment until it is set in Orchestrator
    # Settings (script/notebook workloads are unaffected).
    llama_server_binary_url: str = ""
    llama_server_binary_sha256: str = ""


@dataclass
class OrchestratorConfig:
    """
    Unified configuration representation.
    Holds bootstrap values, optional legacy accounts for migration, and active runtime settings.
    """

    proxy_url: str = "http://127.0.0.1:8000"
    proxy_shared_secret: str = ""
    orchestrator_port: int = 5000
    accounts: List[dict] = field(default_factory=list)
    hf_token: Optional[str] = None
    quota_refresh_interval_minutes: float = 10.0
    deployment_status_check_interval_seconds: int = 30
    redis_url: Optional[str] = None
    inference_client_file: str = ""
    llama_server_binary_file: Optional[str] = None
    llama_server_client_file: Optional[str] = None
    llama_server_supervisor_file: Optional[str] = None
    orchestrator_api_shared_secret: str = ""
    machine_shape: str = "NvidiaTeslaT4"
    enable_tpu: bool = False
    max_deployment_age_hours: float = 12.0
    completed_deployment_retention_days: float = 10.0
    deployment_reconcile_interval_seconds: int = 3600
    scheduled_auto_kill_enabled: bool = False
    scheduled_auto_kill_time: str = "03:00"
    session_limit_hours: float = 11.0
    max_deployments_per_account: int = DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT
    default_deployment_is_public: bool = True
    logging_level: str = "INFO"
    persistent_auto_restart_enabled: bool = True
    persistent_restart_backoff_seconds: float = DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS
    persistent_restart_max_backoff_seconds: float = DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS
    llama_server_binary_url: str = ""
    llama_server_binary_sha256: str = ""


###############################################################################
# Config Loading
###############################################################################

def load_orchestrator_config(config_env_var: str = CONFIG_ENV_VAR) -> OrchestratorConfig:
    """
    Loads config from the ORCHESTRATOR_CONFIG env var: base64-encoded
    JSON, decoded once here, or falls back to ORCHESTRATOR_CONFIG_PATH / file.
    Supports minimal bootstrap configuration where non-essential settings default safely.
    """
    raw_env_value = os.environ.get(config_env_var)
    config_dict = {}

    if raw_env_value:
        try:
            decoded_bytes = base64.b64decode(raw_env_value, validate=True)
        except (binascii.Error, ValueError) as e:
            logger.error(f"{config_env_var} is not valid base64: {e}")
            raise HTTPException(status_code=500, detail=f"{config_env_var} is not valid base64")

        try:
            config_dict = json.loads(decoded_bytes.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.error(f"{config_env_var} did not decode to valid JSON: {e}")
            raise HTTPException(status_code=500, detail=f"{config_env_var} did not decode to valid JSON")
    else:
        file_path = os.environ.get("ORCHESTRATOR_CONFIG_PATH", "/app/orchestrator_config.json")
        if not os.path.exists(file_path):
            if os.path.exists("orchestrator_config.json"):
                file_path = "orchestrator_config.json"
            elif os.path.exists("Orchestrator/orchestrator_config.json"):
                file_path = "Orchestrator/orchestrator_config.json"
            elif (
                os.environ.get("PROXY_SHARED_SECRET")
                or os.environ.get("ORCHESTRATOR_API_SHARED_SECRET")
                or os.environ.get("PROXY_URL")
            ):
                file_path = None
            else:
                file_path = None

        if file_path and os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    config_dict = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                logger.error(f"File {file_path} did not decode to valid JSON: {e}")
                raise HTTPException(status_code=500, detail=f"File {file_path} did not decode to valid JSON")
        else:
            logger.info("No static config file found; booting from environment variables and defaults.")

    try:
        # Fallbacks for bootstrap values from individual environment variables
        proxy_url = os.environ.get("PROXY_URL") or config_dict.get("proxy_url") or "http://127.0.0.1:8000"
        proxy_shared_secret = config_dict.get("proxy_shared_secret") or os.environ.get("PROXY_SHARED_SECRET", "")
        orchestrator_api_shared_secret = (
            config_dict.get("orchestrator_api_shared_secret")
            or os.environ.get("ORCHESTRATOR_API_SHARED_SECRET")
            or proxy_shared_secret
            or ""
        )
        orchestrator_port = config_dict.get("orchestrator_port") or int(os.environ.get("PORT", os.environ.get("ORCHESTRATOR_PORT", 5000)))
        redis_url = config_dict.get("redis_url") or os.environ.get("REDIS_URL")

        machine_shape = config_dict.get("machine_shape", "NvidiaTeslaT4")
        if machine_shape not in VALID_MACHINE_SHAPES:
            logger.warning(
                f"{config_env_var} machine_shape={machine_shape!r} is not one of "
                f"{sorted(VALID_MACHINE_SHAPES)}; using it as-is, but double-check "
                f"it matches what Kaggle expects."
            )

        _orchestrator_dir = Path(__file__).resolve().parent
        _proxy_client_dir = _orchestrator_dir.parent / "Proxy-Client"
        _default_client_file = str(_proxy_client_dir / "inferece_client.py")
        _default_binary_file = str(_proxy_client_dir / "llama_server_binary.py")
        _default_client_module_file = str(_proxy_client_dir / "llama_server_client.py")
        _default_supervisor_file = str(_proxy_client_dir / "llama_server_supervisor.py")

        return OrchestratorConfig(
            proxy_url=proxy_url,
            proxy_shared_secret=proxy_shared_secret,
            orchestrator_port=orchestrator_port,
            accounts=config_dict.get("accounts", []),
            hf_token=config_dict.get("hf_token"),
            inference_client_file=config_dict.get("inference_client_file") or _default_client_file,
            redis_url=redis_url,
            quota_refresh_interval_minutes=config_dict.get("quota_refresh_interval_minutes", 10),
            deployment_status_check_interval_seconds=config_dict.get("deployment_status_check_interval_seconds", 30),
            orchestrator_api_shared_secret=orchestrator_api_shared_secret,
            machine_shape=machine_shape,
            enable_tpu=config_dict.get("enable_tpu", False),
            llama_server_binary_file=config_dict.get("llama_server_binary_file") or _default_binary_file,
            llama_server_client_file=config_dict.get("llama_server_client_file") or _default_client_module_file,
            llama_server_supervisor_file=config_dict.get("llama_server_supervisor_file") or _default_supervisor_file,
            max_deployment_age_hours=float(config_dict.get("max_deployment_age_hours", 12.0)),
            completed_deployment_retention_days=float(config_dict.get("completed_deployment_retention_days", 10.0)),
            deployment_reconcile_interval_seconds=int(config_dict.get("deployment_reconcile_interval_seconds", 3600)),
            scheduled_auto_kill_enabled=bool(config_dict.get("scheduled_auto_kill_enabled", False)),
            scheduled_auto_kill_time=str(config_dict.get("scheduled_auto_kill_time", "03:00")),
            session_limit_hours=float(config_dict.get("session_limit_hours", 11.0)),
            max_deployments_per_account=coerce_max_deployments_per_account(
                config_dict.get("max_deployments_per_account")
            ),
            default_deployment_is_public=bool(config_dict.get("default_deployment_is_public", True)),
            logging_level=str(config_dict.get("logging_level", "INFO")),
            persistent_auto_restart_enabled=bool(config_dict.get("persistent_auto_restart_enabled", True)),
            persistent_restart_backoff_seconds=float(
                config_dict.get(
                    "persistent_restart_backoff_seconds",
                    DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS,
                )
            ),
            persistent_restart_max_backoff_seconds=float(
                config_dict.get(
                    "persistent_restart_max_backoff_seconds",
                    DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS,
                )
            ),
            llama_server_binary_url=str(config_dict.get("llama_server_binary_url", "") or ""),
            llama_server_binary_sha256=str(config_dict.get("llama_server_binary_sha256", "") or ""),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to parse config: {e}")
        raise HTTPException(status_code=500, detail="Config parse failed")
