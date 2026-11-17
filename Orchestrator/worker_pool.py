"""
worker_pool.py

Worker pool management, orchestration engine, and lifecycle loops for Kaggle workers:
- WebSocketManager: Client tracking and event broadcast.
- Orchestrator: Main orchestration service managing accounts, deployments, background reconciliation, quota refresh, and auto-failover loops.
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import asdict, fields
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid

from fastapi import HTTPException, WebSocket

# Alias in sys.modules for dual-import compatibility
if __name__ == "worker_pool":
    sys.modules.setdefault("Orchestrator.worker_pool", sys.modules["worker_pool"])
elif __name__ == "Orchestrator.worker_pool":
    sys.modules.setdefault("worker_pool", sys.modules["Orchestrator.worker_pool"])

try:
    from Orchestrator.config import (
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        OrchestratorRuntimeSettings,
        NOTEBOOK_SLUG_PREFIX,
        _deployment_id_from_slug,
        _load_source_file,
        canonical_notebook_status,
        load_orchestrator_config,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        VALID_WORKLOAD_TYPES,
        ROTATION_STRATEGY_DRAIN,
        VALID_ROTATION_STRATEGIES,
        DEFAULT_ROTATION_THRESHOLD_MINUTES,
        MAX_ROTATION_THRESHOLD_MINUTES,
        DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT,
        TERMINAL_DEPLOYMENT_STATUSES,
        KERNELS_WORKDIR,
        MAX_BULK_DEPLOY_COUNT,
        JOB_STATUS_QUEUED,
        JOB_STATUS_RUNNING,
        JOB_STATUS_COMPLETED,
        JOB_STATUS_PARTIALLY_COMPLETED,
        JOB_STATUS_FAILED,
        BULK_SHORTFALL_REASON,
        TERMINAL_BULK_JOB_STATUSES,
        ROTATION_ACTIVE_STATUSES,
        ROTATION_RETIRED_STATUS,
        DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS,
        DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS,
        coerce_max_deployments_per_account,
        is_active_deployment_status,
        is_deployment_kill_protected,
        is_terminal_deployment_status,
    )
    from Orchestrator.accounts import (
        AccountRepository,
        account_to_safe_dict,
        mask_secret,
    )
    from Orchestrator.deployment import HuggingFaceService, NotebookGenerator, validate_script_source, validate_notebook_json
    from Orchestrator.kaggle_auth import (
        KaggleAccountOperationError,
        KaggleClientSetupError,
        KaggleService,
    )
    from Orchestrator.state import RedisStore, StateManager
    from Orchestrator.rotation import SessionLifetimeCalculator, SessionRotationCoordinator
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        OrchestratorRuntimeSettings,
        NOTEBOOK_SLUG_PREFIX,
        _deployment_id_from_slug,
        _load_source_file,
        canonical_notebook_status,
        load_orchestrator_config,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        VALID_WORKLOAD_TYPES,
        ROTATION_STRATEGY_DRAIN,
        VALID_ROTATION_STRATEGIES,
        DEFAULT_ROTATION_THRESHOLD_MINUTES,
        MAX_ROTATION_THRESHOLD_MINUTES,
        DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT,
        TERMINAL_DEPLOYMENT_STATUSES,
        KERNELS_WORKDIR,
        MAX_BULK_DEPLOY_COUNT,
        JOB_STATUS_QUEUED,
        JOB_STATUS_RUNNING,
        JOB_STATUS_COMPLETED,
        JOB_STATUS_PARTIALLY_COMPLETED,
        JOB_STATUS_FAILED,
        BULK_SHORTFALL_REASON,
        TERMINAL_BULK_JOB_STATUSES,
        ROTATION_ACTIVE_STATUSES,
        ROTATION_RETIRED_STATUS,
        DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS,
        DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS,
        coerce_max_deployments_per_account,
        is_active_deployment_status,
        is_deployment_kill_protected,
        is_terminal_deployment_status,
    )
    from accounts import (  # type: ignore
        AccountRepository,
        account_to_safe_dict,
        mask_secret,
    )
    from deployment import HuggingFaceService, NotebookGenerator, validate_script_source, validate_notebook_json  # type: ignore
    from kaggle_auth import (  # type: ignore
        KaggleAccountOperationError,
        KaggleClientSetupError,
        KaggleService,
    )
    from state import RedisStore, StateManager  # type: ignore
    from rotation import SessionLifetimeCalculator, SessionRotationCoordinator  # type: ignore

logger = logging.getLogger(__name__)

# Last quota ``remaining`` value that was logged at INFO per account. Used to
# keep the per-cycle "Updated quota for X" line quiet when nothing meaningful
# changed. Module-level on purpose: it is process-local logging state, NOT a
# dataclass field, so it is never serialized with ``AccountState``.
_quota_remaining_last_logged: Dict[str, int] = {}


class AccountDeploymentError(HTTPException):
    """A deployment failure scoped to a single Kaggle account.

    Raised when an account-specific Kaggle operation (e.g. ``kernels_push``)
    fails. It deliberately subclasses :class:`HTTPException` with status 500 (or
    503 when lock acquisition timed out) so the single-deployment route reports
    the failure accurately, while the bulk runner can distinguish it from a
    genuinely orchestrator-wide fault and keep deploying on remaining accounts.
    """

    def __init__(
        self,
        detail: str,
        *,
        account_id: Optional[str] = None,
        status_code: int = 500,
        headers: Optional[dict] = None,
    ):
        super().__init__(status_code=status_code, detail=detail, headers=headers)
        self.account_id = account_id


class CapacityUnavailableError(HTTPException):
    """A per-account capacity rejection during a concurrent create race.

    Subclasses :class:`HTTPException` with status 400 so existing single-create
    callers keep their current semantics, but carries an explicit marker so the
    bulk runner can treat it as a lost race (recompute candidates) rather than
    an account deployment failure.
    """

    def __init__(self, detail: str, *, account_id: Optional[str] = None):
        super().__init__(status_code=400, detail=detail)
        self.account_id = account_id
        self.is_capacity_contention = True


class _SystemicBulkError(Exception):
    """Raised internally when a bulk deployment job hits a systemic failure."""


# Bounded retention for terminal bulk jobs. Only terminal jobs are ever pruned;
# queued/running jobs are always kept so a job cannot be evicted mid-flight.
MAX_RETAINED_BULK_JOBS = 100

# How many times a bulk job reconsiders accounts that lost a concurrent capacity
# race before giving up. A lost race means the slot was taken between the
# candidate check and the reservation; the slot may be released again shortly,
# so the account is retried in later passes — but only a bounded number of times
# so a permanently-full account can never spin forever.
MAX_CAPACITY_RECONSIDERATION_ROUNDS = 3

# Reason reported for a bulk job's remaining shortfall when the run aborted on a
# genuinely orchestrator-wide fault (never the capacity reason).
BULK_SYSTEMIC_SHORTFALL_REASON = "aborted by a systemic orchestrator failure"


# A RUNNING observation is not sufficient proof of health: crash-looping Kaggle
# kernels often stay up briefly before exiting. Require continuous RUNNING for
# this window before clearing the persistent-restart failure streak.
PERSISTENT_RESTART_HEALTHY_WINDOW_SECONDS = 300.0

# Explicit, documented eligible-status set for the persistent auto-restart
# watchdog. A *persistent* deployment is eligible for auto-restart exactly when
# it has reached a terminal state and the user has not explicitly stopped it:
#
#     is_terminal_deployment_status(status) and not user_stopped
#
# ``is_terminal_deployment_status`` is ``not is_active_deployment_status``, so
# the eligible set is every non-active status:
#   * the named terminal statuses in ``TERMINAL_DEPLOYMENT_STATUSES``
#     ("stopped", "completed", "complete", "error") — mirrored here so the
#     contract is a greppable constant that tests can assert on, and
#   * every cancel-family status (CANCEL_REQUESTED / CANCEL_ACKNOWLEDGED / ...),
#     which folds (via ``config._status_token``) to a token containing "cancel"
#     and is terminal for capacity purposes.
# Unknown/unrecognised statuses are deliberately NOT eligible: they still look
# active (`is_active_deployment_status` returns True), so the watchdog waits for
# the next poll instead of re-pushing a possibly-live worker.
# The ONLY exclusions are an explicit user Stop (``user_stopped``) and a deleted
# record (``purge_deployment`` removes it entirely).
PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES = TERMINAL_DEPLOYMENT_STATUSES

# Recorded on a deployment (and surfaced by the API/UI through the existing
# ``auto_restart_last_error`` field) when a persistent deployment reaches a
# terminal state but has no rebuildable workload definition. The watchdog
# deliberately does NOT re-push it — there is nothing to rebuild — but it must
# never abandon it *silently*.
PERSISTENT_RESTART_UNREBUILDABLE_REASON = (
    "cannot auto-restart: workload definition missing "
    "(recovered record without model/spec)"
)


class WebSocketManager:
    """Tracks and broadcasts to connected WebSocket clients."""

    def __init__(self):
        self.clients: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.clients.add(websocket)
        logger.info(f"WebSocket client connected. Total: {len(self.clients)}")

    async def disconnect(self, websocket: WebSocket):
        self.clients.discard(websocket)
        logger.info(f"WebSocket client disconnected. Total: {len(self.clients)}")

    async def broadcast(self, message: dict):
        """Broadcast message to all connected clients."""
        if not self.clients:
            return
        payload = json.dumps(message, default=str)
        disconnected = set()

        async def _send(client: WebSocket):
            try:
                await client.send_text(payload)
            except Exception as e:
                logger.warning(f"Failed to send to client: {e}")
                disconnected.add(client)

        await asyncio.gather(*[_send(c) for c in list(self.clients)], return_exceptions=True)
        for client in disconnected:
            self.clients.discard(client)


class Orchestrator:
    """Main orchestration and worker pool management service."""

    def __init__(self):
        self.config: Optional[OrchestratorConfig] = None
        self.runtime_settings: OrchestratorRuntimeSettings = OrchestratorRuntimeSettings()
        self.account_repo: AccountRepository = AccountRepository()
        self.accounts: Dict[str, AccountState] = {}
        self.deployments: Dict[str, DeploymentState] = {}
        self._account_deployments: Dict[str, Set[str]] = {}
        self._dirty: bool = True
        self._state_revision: int = 0
        self.http_client: Optional[Any] = None
        self.websocket = WebSocketManager()
        self.state = StateManager()
        self.kaggle = KaggleService()
        self.hf = HuggingFaceService()
        self.generator: Optional[NotebookGenerator] = None
        self.rotation_coordinator: SessionRotationCoordinator = SessionRotationCoordinator()
        self.background_tasks: List[asyncio.Task] = []
        # In-memory bulk-deployment jobs (keyed by job id). Jobs only need to
        # survive a browser refresh, not a process restart, so no persistence.
        self.deployment_jobs: Dict[str, dict] = {}
        # Directory where deployed notebooks are written during Kaggle upload.
        # Instance attribute (defaulting to the global constant) keeps notebook
        # downloads testable without touching the real /tmp workdir.
        self.kernels_workdir: str = KERNELS_WORKDIR
        self.scheduled_auto_kill_enabled: bool = False
        self.scheduled_auto_kill_time: str = "03:00"
        self.last_scheduled_kill_date: Optional[str] = None
        # Serialises capacity checks + deployment creation so two concurrent
        # creates cannot both pass the per-account limit check.
        self._capacity_lock: Optional[asyncio.Lock] = None
        self._pending_reservations: Dict[str, Set[str]] = {}
        # Transient guard: deployment ids whose explicit delete is currently in
        # flight. Reconciliation skips these so a list_notebooks() that races
        # the Kaggle delete cannot resurrect the record. This is NOT a permanent
        # blacklist — the id is removed as soon as the delete call returns
        # (success or failure), after which a still-existing notebook is
        # rediscovered normally.
        self._purging_deployment_ids: Set[str] = set()
        # Transient guard: persistent deployment ids whose auto-restart is
        # currently being attempted. Prevents an overlapping status-loop pass
        # from issuing a second concurrent re-push for the same deployment.
        self._restarting_deployment_ids: Set[str] = set()

    @property
    def redis(self) -> Optional[RedisStore]:
        """The app-wide RedisStore, shared by accounts, quota, and deployments.

        It lives on the KaggleService (the quota cache) so a single object is
        shared by every consumer; this property is the orchestrator-facing
        accessor and guarantees both stay in sync when the store is replaced
        at startup or injected in tests.
        """
        return self.kaggle.redis

    @redis.setter
    def redis(self, store: Optional[RedisStore]) -> None:
        self.kaggle.redis = store

    def _get_capacity_lock(self) -> asyncio.Lock:
        if self._capacity_lock is None:
            self._capacity_lock = asyncio.Lock()
        return self._capacity_lock

    def _index_deployment(self, deployment: DeploymentState):
        dep_account = getattr(deployment, "account_id", None) or getattr(deployment, "username", None)
        if dep_account:
            if not hasattr(self, "_account_deployments"):
                self._account_deployments = {}
            self._account_deployments.setdefault(dep_account, set()).add(deployment.deployment_id)

    def _unindex_deployment(self, deployment_id: str, account_id: Optional[str] = None):
        if not hasattr(self, "_account_deployments"):
            return
        if account_id and account_id in self._account_deployments:
            self._account_deployments[account_id].discard(deployment_id)
            if not self._account_deployments[account_id] and account_id not in self.accounts:
                self._account_deployments.pop(account_id, None)
        else:
            to_clean = []
            for acc, s in self._account_deployments.items():
                s.discard(deployment_id)
                if not s and acc not in self.accounts:
                    to_clean.append(acc)
            for acc in to_clean:
                self._account_deployments.pop(acc, None)

    def _rebuild_deployment_index(self):
        if not hasattr(self, "_account_deployments"):
            self._account_deployments = {}
        self._account_deployments.clear()
        for dep in self.deployments.values():
            self._index_deployment(dep)

    # ------------------------------------------------------------------ #
    # Capacity helpers (authoritative: the deployments registry)
    # ------------------------------------------------------------------ #

    def max_deployments_per_account(self) -> int:
        """Configured per-account active deployment limit (always >= 1)."""
        return coerce_max_deployments_per_account(
            getattr(self.runtime_settings, "max_deployments_per_account", None)
        )

    def active_deployments_for_account(
        self, account_id: str, exclude_deployment_ids: Optional[Set[str]] = None
    ) -> List[DeploymentState]:
        """Return every active (capacity-occupying) deployment for `account_id`.

        Derived from the indexed deployments registry, not from the
        single-value ``account.deployment`` field, so multiple concurrent
        deployments are handled correctly. Deployments in
        ``exclude_deployment_ids`` (e.g. one being drained during rotation) are
        omitted.
        """
        excluded = exclude_deployment_ids or set()
        dep_ids = getattr(self, "_account_deployments", {}).get(account_id)
        if dep_ids is not None:
            dep_candidates = [self.deployments[did] for did in dep_ids if did in self.deployments]
        else:
            dep_candidates = self.deployments.values()

        result = []
        for dep in dep_candidates:
            if dep.deployment_id in excluded:
                continue
            dep_account = getattr(dep, "account_id", None) or getattr(dep, "username", None)
            if dep_account != account_id:
                continue
            if is_active_deployment_status(getattr(dep, "notebook_status", None)):
                result.append(dep)
        result.sort(key=lambda d: d.created_at or 0, reverse=True)
        return result

    def account_has_capacity(
        self, account_id: str, exclude_deployment_ids: Optional[Set[str]] = None
    ) -> bool:
        """True when `account_id` has a free active-deployment slot."""
        excluded = exclude_deployment_ids or set()
        active = self.active_deployments_for_account(account_id, excluded)
        active_ids = {d.deployment_id for d in active}
        pending_ids = {
            pid for pid in self._pending_reservations.get(account_id, set())
            if pid not in excluded and pid not in active_ids
        }
        return (len(active_ids) + len(pending_ids)) < self.max_deployments_per_account()

    def account_capacity_snapshot(
        self, account_id: str, accounted_deployment_id: Optional[str] = None
    ) -> dict:
        """Return {active_deployment_count, max_deployments, at_capacity}.

        ``accounted_deployment_id`` is an *additional* deployment id (not yet
        in the registry, e.g. a replacement being provisioned) that should be
        counted toward the total.
        """
        active = self.active_deployments_for_account(account_id)
        active_ids = {d.deployment_id for d in active}
        pending_ids = {
            pid for pid in self._pending_reservations.get(account_id, set())
            if pid not in active_ids
        }
        all_occupied = active_ids | pending_ids
        if accounted_deployment_id:
            all_occupied.add(accounted_deployment_id)
        count = len(all_occupied)
        limit = self.max_deployments_per_account()
        return {
            "active_deployment_count": count,
            "max_deployments": limit,
            "at_capacity": count >= limit,
        }

    def _refresh_account_deployment_ids(self, account: AccountState) -> None:
        """Recompute account.active_deployment_ids from the registry."""
        active = self.active_deployments_for_account(account.username)
        # Consistent ordering: newest active first
        active.sort(key=lambda d: d.created_at or 0, reverse=True)
        account.active_deployment_ids = [d.deployment_id for d in active]
        # Keep the legacy primary pointer coherent (most recent active).
        if active:
            account.deployment = active[0]
        else:
            account.deployment = None

    def _refresh_all_account_deployment_ids(self) -> None:
        for account in self.accounts.values():
            self._refresh_account_deployment_ids(account)

    def save_state(self, force: bool = True):
        """Helper to save orchestrator state including accounts, deployments, and runtime settings."""
        if not getattr(self, "_dirty", True) and not force:
            return
        self._dirty = False

        if not hasattr(self, "_state_revision"):
            self._state_revision = 0
        self._state_revision += 1
        current_rev = self._state_revision

        # Keep per-account active_deployment_ids derived from the registry so
        # persisted compatibility fields never drift from the source of truth.
        self._refresh_all_account_deployment_ids()

        # Convert to plain, disconnected dicts on the event loop before offloading
        # to ensure the background thread never iterates over live mutating objects.
        accounts_data = {}
        for account_id, account in self.accounts.items():
            account_dict = asdict(account)
            if account.deployment:
                account_dict["deployment"] = asdict(account.deployment)
            accounts_data[account_id] = account_dict

        deployments_data = {
            dep_id: asdict(deployment)
            for dep_id, deployment in self.deployments.items()
        }

        settings_data = {
            "scheduled_auto_kill_enabled": self.scheduled_auto_kill_enabled,
            "scheduled_auto_kill_time": self.scheduled_auto_kill_time,
            "runtime_settings": asdict(self.runtime_settings),
        }

        def _do_save(rev: int):
            self.state.save_data(
                accounts_data,
                deployments_data,
                settings=settings_data,
                revision=rev,
            )
            if self.redis and self.redis.available:
                deployment_ttl = None
                try:
                    retention_days = float(
                        getattr(self.runtime_settings, "completed_deployment_retention_days", 0) or 0
                    )
                except (TypeError, ValueError):
                    retention_days = 0.0
                if retention_days > 0:
                    deployment_ttl = int((retention_days + 1) * 86400)
                try:
                    if hasattr(self.redis, "save_deployments_batch"):
                        self.redis.save_deployments_batch(
                            deployments_data, ttl=deployment_ttl
                        )
                    else:
                        for dep_id, dep_dict in deployments_data.items():
                            self.redis.save_deployment(
                                dep_id, dep_dict, ttl=deployment_ttl
                            )
                except Exception as e:
                    logger.warning(f"Failed to save deployment to Redis: {e}")
                try:
                    self.redis.set_json(
                        "orchestrator:config:settings",
                        settings_data["runtime_settings"],
                        ttl=None
                    )
                except Exception as e:
                    logger.warning(f"Failed to save runtime settings to Redis: {e}")

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            fut = loop.run_in_executor(None, _do_save, current_rev)
            self._last_save_future = fut
            return fut
        else:
            _do_save(current_rev)
            return None

    async def add_account(self, account_data: dict) -> AccountState:
        """Add a new account to the manager and save."""
        new_acc = self.account_repo.add_account(account_data, self.accounts)
        self._dirty = True
        self.save_state()
        await self.websocket.broadcast({
            "event": "account_added",
            "account": account_to_safe_dict(new_acc),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return new_acc

    async def update_account(self, account_id: str, update_data: dict) -> AccountState:
        """Update account credentials/status and save."""
        updated_acc = self.account_repo.update_account(account_id, update_data, self.accounts)
        self._dirty = True
        self.save_state()
        await self.websocket.broadcast({
            "event": "account_updated",
            "account": account_to_safe_dict(updated_acc),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return updated_acc

    async def delete_account(self, account_id: str) -> bool:
        """Delete account from manager and save."""
        res = self.account_repo.delete_account(
            account_id,
            self.accounts,
            self.deployments,
            account_deployments_index=self._account_deployments,
        )
        if hasattr(self, "_account_deployments"):
            self._account_deployments.pop(account_id, None)
        self._dirty = True
        self.save_state()
        await self.websocket.broadcast({
            "event": "account_deleted",
            "account_id": account_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return res

    def get_runtime_settings_dict(self) -> dict:
        """Return safe representation of orchestrator runtime settings."""
        has_hf_token = bool(self.runtime_settings.hf_token and self.runtime_settings.hf_token.strip())
        masked_hf = mask_secret(self.runtime_settings.hf_token, 5, 4) if has_hf_token else ""

        return {
            "general": {
                "session_limit_hours": self.runtime_settings.session_limit_hours,
                "max_deployment_age_hours": self.runtime_settings.max_deployment_age_hours,
                "completed_deployment_retention_days": self.runtime_settings.completed_deployment_retention_days,
            },
            "deployment": {
                "machine_shape": self.runtime_settings.machine_shape,
                "enable_tpu": self.runtime_settings.enable_tpu,
                "deployment_status_check_interval_seconds": self.runtime_settings.deployment_status_check_interval_seconds,
                "deployment_reconcile_interval_seconds": self.runtime_settings.deployment_reconcile_interval_seconds,
                "max_deployments_per_account": self.runtime_settings.max_deployments_per_account,
                "default_deployment_is_public": getattr(self.runtime_settings, "default_deployment_is_public", True),
                "persistent_auto_restart_enabled": bool(
                    getattr(self.runtime_settings, "persistent_auto_restart_enabled", True)
                ),
                "persistent_restart_backoff_seconds": getattr(
                    self.runtime_settings,
                    "persistent_restart_backoff_seconds",
                    DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS,
                ),
                "persistent_restart_max_backoff_seconds": getattr(
                    self.runtime_settings,
                    "persistent_restart_max_backoff_seconds",
                    DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS,
                ),
                "llama_server_binary_url": getattr(
                    self.runtime_settings, "llama_server_binary_url", ""
                ),
                "llama_server_binary_sha256": getattr(
                    self.runtime_settings, "llama_server_binary_sha256", ""
                ),
            },
            "quotas": {
                "quota_refresh_interval_minutes": self.runtime_settings.quota_refresh_interval_minutes,
            },
            "authentication": {
                "hf_token_configured": has_hf_token,
                "hf_token_masked": masked_hf,
            },
            "scheduler": {
                "scheduled_auto_kill_enabled": self.scheduled_auto_kill_enabled,
                "scheduled_auto_kill_time": self.scheduled_auto_kill_time,
                "timezone": "Asia/Kolkata (IST)",
            },
            "logging": {
                "level": self.runtime_settings.logging_level,
            },
            "_bootstrap": {
                "proxy_url": self.config.proxy_url if self.config else "",
                "proxy_shared_secret_configured": bool(self.config and self.config.proxy_shared_secret),
                "orchestrator_api_shared_secret_configured": bool(self.config and self.config.orchestrator_api_shared_secret),
                "orchestrator_port": self.config.orchestrator_port if self.config else 5000,
                "redis_url_configured": bool(self.config and self.config.redis_url),
                "redis_available": bool(self.redis and self.redis.available),
            },
        }

    async def update_runtime_settings(self, settings_update: dict) -> dict:
        """Update and hot-reload orchestrator runtime settings."""
        # Unpack nested structures if passed under category keys
        flat_updates = {}
        for k, v in settings_update.items():
            if isinstance(v, dict) and k in ("general", "deployment", "quotas", "authentication", "scheduler", "logging"):
                flat_updates.update(v)
            else:
                flat_updates[k] = v

        # llama-server binary pin: a 64-hex SHA256 (or empty to clear) and an
        # http(s) URL (or empty). Validate before applying anything so a
        # malformed payload can never partially persist.
        if "llama_server_binary_sha256" in flat_updates:
            sha_val = flat_updates["llama_server_binary_sha256"]
            sha_val = "" if sha_val is None else str(sha_val).strip()
            if sha_val and not re.fullmatch(r"[0-9a-fA-F]{64}", sha_val):
                raise HTTPException(
                    status_code=400,
                    detail="llama_server_binary_sha256 must be a 64-character hex SHA256 (or empty to clear).",
                )
            flat_updates["llama_server_binary_sha256"] = sha_val
        if "llama_server_binary_url" in flat_updates:
            url_val = flat_updates["llama_server_binary_url"]
            url_val = "" if url_val is None else str(url_val).strip()
            if url_val and not (url_val.startswith("http://") or url_val.startswith("https://")):
                raise HTTPException(
                    status_code=400,
                    detail="llama_server_binary_url must be an http(s) URL (or empty).",
                )
            flat_updates["llama_server_binary_url"] = url_val

        for k, v in flat_updates.items():
            if not hasattr(self.runtime_settings, k) or v is None:
                continue

            # Capacity limit must be a valid integer >= 1; reject malformed
            # values with a 400 instead of silently persisting garbage.
            if k == "max_deployments_per_account":
                coerced = coerce_max_deployments_per_account(v, default=0)
                if coerced < 1:
                    raise HTTPException(
                        status_code=400,
                        detail="max_deployments_per_account must be an integer >= 1.",
                    )
                self.runtime_settings.max_deployments_per_account = coerced
                continue

            curr = getattr(self.runtime_settings, k)
            if isinstance(curr, bool):
                setattr(self.runtime_settings, k, bool(v))
            elif isinstance(curr, int):
                setattr(self.runtime_settings, k, int(v))
            elif isinstance(curr, float):
                setattr(self.runtime_settings, k, float(v))
            else:
                setattr(self.runtime_settings, k, str(v))

        # Hot-reload components
        if "hf_token" in flat_updates:
            token = flat_updates["hf_token"]
            if token and token != "__UNCHANGED__" and "••••" not in str(token):
                self.runtime_settings.hf_token = str(token)
                if self.config:
                    self.config.hf_token = str(token)
                self.hf = HuggingFaceService(self.runtime_settings.hf_token)
            elif token == "":
                self.runtime_settings.hf_token = None
                if self.config:
                    self.config.hf_token = None
                self.hf = HuggingFaceService(None)

        if "machine_shape" in flat_updates and self.config:
            self.config.machine_shape = self.runtime_settings.machine_shape
        if "enable_tpu" in flat_updates and self.config:
            self.config.enable_tpu = self.runtime_settings.enable_tpu
        if "llama_server_binary_url" in flat_updates and self.config:
            self.config.llama_server_binary_url = getattr(
                self.runtime_settings, "llama_server_binary_url", ""
            )
        if "llama_server_binary_sha256" in flat_updates and self.config:
            self.config.llama_server_binary_sha256 = getattr(
                self.runtime_settings, "llama_server_binary_sha256", ""
            )
        if "scheduled_auto_kill_enabled" in flat_updates:
            self.scheduled_auto_kill_enabled = self.runtime_settings.scheduled_auto_kill_enabled
        if "scheduled_auto_kill_time" in flat_updates:
            self.scheduled_auto_kill_time = self.runtime_settings.scheduled_auto_kill_time

        self._dirty = True
        self.save_state()

        await self.websocket.broadcast({
            "event": "settings_updated",
            "settings": self.get_runtime_settings_dict(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        return self.get_runtime_settings_dict()

    def _load_config(self) -> OrchestratorConfig:
        """Loads configuration via config module."""
        return load_orchestrator_config()

    def _build_notebook_generator(self) -> NotebookGenerator:
        """
        Builds the NotebookGenerator from local file sources (never URLs).

        The native llama-server worker is composed of four sources embedded
        into the notebook via %%writefile cells, in dependency order:
        llama_server_binary.py, llama_server_supervisor.py,
        llama_server_client.py, then the worker entrypoint
        (inferece_client.py). The entrypoint is mandatory; the three
        support modules must also be present for a working notebook.
        """
        if not self.config:
            raise RuntimeError("Cannot build NotebookGenerator without config.")

        worker_source = _load_source_file(
            self.config.inference_client_file, "inference client script"
        )
        binary_source = None
        if self.config.llama_server_binary_file:
            binary_source = _load_source_file(
                self.config.llama_server_binary_file, "llama-server binary module"
            )
        supervisor_source = None
        if self.config.llama_server_supervisor_file:
            supervisor_source = _load_source_file(
                self.config.llama_server_supervisor_file, "llama-server supervisor module"
            )
        client_module_source = None
        if self.config.llama_server_client_file:
            client_module_source = _load_source_file(
                self.config.llama_server_client_file, "llama-server client module"
            )
        return NotebookGenerator(
            worker_source,
            llama_server_binary_source=binary_source,
            llama_server_supervisor_source=supervisor_source,
            llama_server_client_source=client_module_source,
        )

    def _load_quotas_from_redis(self) -> None:
        """
        Pre-populates each account's quota fields from the last snapshot
        persisted in Redis (when redis_url is configured).
        """
        if self.redis is None:
            return
        restored = 0
        for account in self.accounts.values():
            quota = self.redis.load_quota(account.username)
            if not quota:
                continue
            account.gpu_quota_total_seconds = quota.get("gpu_quota_total_seconds", 0) or 0
            account.gpu_quota_used_seconds = quota.get("gpu_quota_used_seconds", 0) or 0
            account.gpu_quota_remaining_seconds = quota.get("gpu_quota_remaining_seconds", 0) or 0
            account.gpu_quota_refresh_time = quota.get("gpu_quota_refresh_time", "") or ""
            account.last_quota_update = quota.get("last_quota_update", 0) or 0
            restored += 1
        if restored:
            logger.info(
                f"Restored quota snapshots for {restored}/{len(self.accounts)} "
                f"account(s) from Redis."
            )

    async def startup(self):
        """Initialize orchestrator on startup."""
        try:
            logger.info("Loading config from ORCHESTRATOR_CONFIG env var or config file...")
            self.config = self._load_config()

            if not self.config.orchestrator_api_shared_secret:
                raise RuntimeError(
                    "orchestrator_api_shared_secret is not set in the ORCHESTRATOR_CONFIG "
                    "payload. Refusing to start with the API unauthenticated."
                )

            # 1. Initialize Redis connection early
            self.redis = RedisStore(self.config.redis_url)
            self.account_repo = AccountRepository(self.redis)
            if self.redis.available:
                logger.info("Redis persistence enabled for quotas, accounts, and deployments.")
            else:
                logger.info(
                    "No usable redis_url configured (or Redis offline); running with in-memory / local state persistence."
                )

            # 2. Load saved state from local disk
            logger.info("Loading saved state...")
            accounts, deployments, settings = self.state.load()
            self.deployments = deployments
            self._rebuild_deployment_index()

            # 3. Initialize runtime settings (Redis -> local state -> config defaults)
            persisted_runtime_settings = None
            if self.redis and self.redis.available:
                try:
                    persisted_runtime_settings = self.redis.get_json("orchestrator:config:settings")
                except Exception as e:
                    logger.warning(f"Failed to load settings from Redis: {e}")

            if not persisted_runtime_settings and isinstance(settings.get("runtime_settings"), dict):
                persisted_runtime_settings = settings["runtime_settings"]

            # Initialize baseline runtime settings
            self.runtime_settings = OrchestratorRuntimeSettings(
                hf_token=self.config.hf_token,
                quota_refresh_interval_minutes=float(self.config.quota_refresh_interval_minutes),
                deployment_status_check_interval_seconds=int(self.config.deployment_status_check_interval_seconds),
                deployment_reconcile_interval_seconds=int(self.config.deployment_reconcile_interval_seconds),
                machine_shape=self.config.machine_shape,
                enable_tpu=bool(self.config.enable_tpu),
                max_deployment_age_hours=float(self.config.max_deployment_age_hours),
                completed_deployment_retention_days=float(self.config.completed_deployment_retention_days),
                scheduled_auto_kill_enabled=bool(settings.get("scheduled_auto_kill_enabled", self.config.scheduled_auto_kill_enabled)),
                scheduled_auto_kill_time=str(settings.get("scheduled_auto_kill_time", self.config.scheduled_auto_kill_time)),
                session_limit_hours=float(self.config.session_limit_hours),
                max_deployments_per_account=coerce_max_deployments_per_account(
                    self.config.max_deployments_per_account
                ),
                default_deployment_is_public=bool(self.config.default_deployment_is_public),
                logging_level=str(self.config.logging_level),
                persistent_auto_restart_enabled=bool(
                    getattr(self.config, "persistent_auto_restart_enabled", True)
                ),
                persistent_restart_backoff_seconds=float(
                    getattr(
                        self.config,
                        "persistent_restart_backoff_seconds",
                        DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS,
                    )
                ),
                persistent_restart_max_backoff_seconds=float(
                    getattr(
                        self.config,
                        "persistent_restart_max_backoff_seconds",
                        DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS,
                    )
                ),
                llama_server_binary_url=str(
                    getattr(self.config, "llama_server_binary_url", "") or ""
                ),
                llama_server_binary_sha256=str(
                    getattr(self.config, "llama_server_binary_sha256", "") or ""
                ),
            )

            # Apply persisted runtime settings overlay if present
            if persisted_runtime_settings and isinstance(persisted_runtime_settings, dict):
                for k, v in persisted_runtime_settings.items():
                    if not hasattr(self.runtime_settings, k) or v is None:
                        continue
                    if k == "max_deployments_per_account":
                        # Malformed persisted value falls back to the default.
                        self.runtime_settings.max_deployments_per_account = (
                            coerce_max_deployments_per_account(v)
                        )
                        continue
                    curr = getattr(self.runtime_settings, k)
                    if isinstance(curr, bool):
                        setattr(self.runtime_settings, k, bool(v))
                    elif isinstance(curr, int):
                        setattr(self.runtime_settings, k, int(v))
                    elif isinstance(curr, float):
                        setattr(self.runtime_settings, k, float(v))
                    else:
                        setattr(self.runtime_settings, k, str(v))

            self.scheduled_auto_kill_enabled = self.runtime_settings.scheduled_auto_kill_enabled
            self.scheduled_auto_kill_time = self.runtime_settings.scheduled_auto_kill_time
            self.config.machine_shape = self.runtime_settings.machine_shape
            self.config.enable_tpu = self.runtime_settings.enable_tpu
            self.config.hf_token = self.runtime_settings.hf_token
            self.config.llama_server_binary_url = getattr(
                self.runtime_settings, "llama_server_binary_url", ""
            )
            self.config.llama_server_binary_sha256 = getattr(
                self.runtime_settings, "llama_server_binary_sha256", ""
            )

            self.generator = self._build_notebook_generator()
            self.hf = HuggingFaceService(self.runtime_settings.hf_token)

            # 4. Restore accounts from Redis (or migrate legacy config if Redis has none, or fallback to saved accounts)
            logger.info("Restoring accounts from runtime repository...")
            self.accounts = self.account_repo.restore_and_sync(
                fallback_accounts=accounts,
                legacy_accounts_config=self.config.accounts
            )

            for account_id, account in self.accounts.items():
                token = account.kaggle_api_token
                if not token:
                    logger.warning(
                        f"Account {account_id} has no kaggle_api_token set. "
                        f"Kernel push/status calls will fail until it's added."
                    )
                elif not token.startswith("KGAT_"):
                    logger.warning(
                        f"Account {account_id}'s kaggle_api_token does not start with 'KGAT_' "
                        f"and may not authenticate correctly."
                    )

            self.save_state()

            self._load_quotas_from_redis()

            if self.redis and self.redis.available:
                redis_deployments = self.redis.load_all_deployments()
                if redis_deployments:
                    for dep_id, dep_data in redis_deployments.items():
                        try:
                            if "notebook_status" in dep_data:
                                # Canonicalise a persisted raw Kaggle status
                                # (e.g. "CANCEL_ACKNOWLEDGED") so it cannot pin
                                # the account's deployment slot.
                                dep_data["notebook_status"] = canonical_notebook_status(
                                    dep_data["notebook_status"])
                            deployment = DeploymentState(**dep_data)
                            self.deployments[dep_id] = deployment
                            self._index_deployment(deployment)
                        except Exception as e:
                            logger.warning(f"Failed to load deployment {dep_id} from Redis: {e}")
                    # Re-derive per-account active deployment tracking from the
                    # authoritative registry (handles legacy single-pointer state).
                    self._refresh_all_account_deployment_ids()
                    logger.info(f"Loaded {len(self.deployments)} deployment(s) from Redis.")

            logger.info("Starting background tasks (lazy quota refresh, status check, reconciliation)...")
            self.start_background_tasks()

            # Startup reconciliation: Kaggle is the source of truth. Rebuild the
            # in-memory deployment registry from live Kaggle state so records are
            # recovered after a restart / state loss (and retained history is not
            # discarded just because a terminal record is absent from Redis).
            try:
                await self.discover_existing_deployments()
            except Exception as e:
                logger.error(f"Startup discovery failed (continuing): {e}")

            logger.info(f"Orchestrator started (lazy): {len(self.accounts)} accounts, "
                       f"{len(self.deployments)} deployments loaded/rediscovered")

        except Exception as e:
            logger.error(f"Startup failed: {e}")
            raise

    def start_background_tasks(self):
        """Starts background tasks for quota refresh, status check, and reconcile."""
        task1 = asyncio.create_task(self.quota_refresh_loop())
        task2 = asyncio.create_task(self.deployment_status_loop())
        task3 = asyncio.create_task(self.deployment_reconcile_loop())
        asyncio.create_task(self._lazy_refresh_quotas())
        self.background_tasks = [task1, task2, task3]

    async def shutdown(self):
        """Cleanup on process shutdown (closes background tasks and Redis)."""
        # Ensure any pending asynchronous save finishes before shutdown
        if getattr(self, "_last_save_future", None) is not None:
            try:
                await asyncio.wrap_future(self._last_save_future)
            except Exception:
                pass
        # Iterate over a snapshot: bulk-job done callbacks mutate
        # self.background_tasks as tasks complete, and a task must never be
        # removed while this loop is walking the live list.
        for task in list(self.background_tasks):
            if not task.done():
                task.cancel()
        if self.background_tasks:
            await asyncio.gather(*list(self.background_tasks), return_exceptions=True)
        try:
            if self.redis is not None:
                self.redis.close()
        except Exception as e:
            logger.warning(f"Error during RedisStore shutdown: {e}")

    def _load_persisted_deployment(self, deployment_id: str) -> Optional[DeploymentState]:
        """Load a single deployment record from the persisted (Redis) store.

        Reconciliation uses this as a fallback when the in-memory registry has
        no record. A record that is merely absent from memory (startup ordering,
        state loss, or a create/rotate still in flight) must be restored with its
        REAL metadata rather than replaced by a reconstructed placeholder.
        Returns ``None`` when there is no persisted record (or Redis is
        unavailable).
        """
        store = self.redis
        if store is None or not getattr(store, "available", False):
            return None
        try:
            dep_data = store.load_deployment(deployment_id)
        except Exception as e:
            logger.warning(
                f"Reconciliation: failed to load persisted deployment "
                f"{deployment_id} from Redis: {e}"
            )
            return None
        if not dep_data:
            return None
        try:
            allowed = {f.name for f in fields(DeploymentState)}
            data = {k: v for k, v in dep_data.items() if k in allowed}
            if "notebook_status" in data:
                # Canonicalise a persisted raw Kaggle status (e.g.
                # "CANCEL_ACKNOWLEDGED") exactly like startup loading does.
                data["notebook_status"] = canonical_notebook_status(
                    data["notebook_status"]
                )
            return DeploymentState(**data)
        except Exception as e:
            logger.warning(
                f"Reconciliation: failed to deserialize persisted deployment "
                f"{deployment_id}: {e}"
            )
            return None

    async def _reconcile_account_deployment(
        self, account: AccountState, prune_terminal: bool = True
    ) -> List[str]:
        """
        Reconciles EVERY orchestrator-owned Kaggle kernel for `account` against
        local state (an account may now host multiple concurrent deployments).

        Kaggle is the source of truth: notebooks whose deployment id is missing
        from the in-memory registry are (re)created here, and existing records
        are refreshed with live status. This makes the operation idempotent —
        running it repeatedly never creates duplicates because the registry is
        keyed by deployment id.

        Invariant: a deployment record is NEVER removed merely because its
        Kaggle notebook is gone. The record is history whose lifetime is
        independent of the notebook. For a local record with no matching kernel
        this method only *reconciles its state* (an active record becomes
        completed); the record is dropped solely when ``prune_terminal`` is set
        AND it is past the configured completed-record retention window — i.e.
        only the retention timeout (or explicit user deletion) removes records.

        Reconciliation errors leave existing local state untouched.

        Returns the list of active deployment ids for the account.
        """
        if not account.kaggle_api_token:
            logger.info(
                f"Skipping reconciliation for account {account.username}: "
                f"no kaggle_api_token configured."
            )
            self._refresh_account_deployment_ids(account)
            return list(account.active_deployment_ids)

        try:
            notebooks = await self.kaggle.list_notebooks(account)
        except Exception as e:
            # ``list_notebooks`` already emitted the single ERROR line (with
            # HTTP status/body). This wrapper is DEBUG to avoid triplicating.
            logger.debug(
                f"Reconciliation: failed to list notebooks for account "
                f"{account.username}: {e}. Leaving existing local state untouched."
            )
            self._refresh_account_deployment_ids(account)
            return list(account.active_deployment_ids)

        matches = []
        for nb in notebooks:
            slug = nb.get("slug", "")
            if not slug.startswith(NOTEBOOK_SLUG_PREFIX):
                continue
            deployment_id = _deployment_id_from_slug(slug)
            if not deployment_id:
                continue
            matches.append((deployment_id, slug, nb))

        matched_ids: Set[str] = set()
        now = time.time()
        max_age_hours = self.runtime_settings.max_deployment_age_hours if self.runtime_settings else 12.0
        max_age_seconds = max_age_hours * 3600
        retention_days = (
            getattr(self.runtime_settings, "completed_deployment_retention_days", 10.0)
            if self.runtime_settings else 10.0
        )
        retention_seconds = retention_days * 86400 if retention_days and retention_days > 0 else None

        for deployment_id, slug, nb in matches:
            matched_ids.add(deployment_id)
            # A notebook whose deployment is being launched/restarted by THIS
            # instance right now must not be touched: the in-memory record may
            # not exist yet (create) or is mid-re-push (restart), and probing it
            # here would fabricate a placeholder that then clobbers the real
            # record installed microseconds later (the production race). We keep
            # the id in ``matched_ids`` so the later "no longer exists on Kaggle"
            # pass below cannot wrongly mark a live record completed.
            in_flight = (
                deployment_id in self._restarting_deployment_ids
                or any(
                    deployment_id in ids
                    for ids in self._pending_reservations.values()
                )
            )
            if in_flight:
                logger.info(
                    f"Reconciliation: skipping notebook {slug!r} on "
                    f"{account.username} (deployment {deployment_id} is being "
                    f"created/restarted by this instance; leaving it untouched)."
                )
                continue
            try:
                notebook_url = f"https://www.kaggle.com/code/{account.username}/{slug}"
                kaggle_last_run = nb.get("last_run_time")
                existing = self.deployments.get(deployment_id)
                if existing is None:
                    # The in-memory registry may be empty while the record is
                    # still persisted in Redis (startup ordering, a purged
                    # in-memory entry, or a record created by another pass).
                    # Always consult the persisted record BEFORE fabricating a
                    # placeholder so real workload metadata (type/repo/file/
                    # spec/is_persistent) is never silently lost.
                    existing = self._load_persisted_deployment(deployment_id)
                # Probe for status. When the record already exists, seed the
                # probe with its current status so a transient Kaggle API
                # failure preserves the known status instead of degrading it.
                probe = DeploymentState(
                    deployment_id=deployment_id,
                    account_id=account.username,
                    model_name="",
                    model_repo="",
                    model_file="",
                    notebook_id=slug,
                    notebook_url=notebook_url,
                    notebook_status=(
                        existing.notebook_status if existing is not None else "unknown"
                    ),
                    worker_id=f"{account.username}-{deployment_id}",
                    created_at=time.time(),
                    started_at=kaggle_last_run if kaggle_last_run is not None else time.time(),
                )
                live_status = await self.kaggle.get_notebook_status(probe, account)

                if deployment_id in self._purging_deployment_ids:
                    # An explicit delete is in flight; don't race it by
                    # resurrecting the record. Snapshot may be stale; a
                    # suppressed id is dropped once the delete call returns.
                    logger.info(
                        f"Reconciliation: skipping notebook {slug!r} on "
                        f"{account.username} (explicit delete in flight for "
                        f"{deployment_id})."
                    )
                    matched_ids.discard(deployment_id)
                    continue

                if (
                    existing is None
                    and retention_seconds is not None
                    and not is_active_deployment_status(live_status)
                    and kaggle_last_run is not None
                    and (now - kaggle_last_run) >= retention_seconds
                ):
                    # A truly finished notebook older than the retention window
                    # whose record has already been purged must not be
                    # resurrected on every cycle (that would be an endless
                    # purge/recreate loop for records the user can never age
                    # out). External existence of a live/active notebook still
                    # always wins.
                    logger.debug(
                        f"Reconciliation: finished notebook {slug!r} on "
                        f"{account.username} is past retention "
                        f"({retention_days}d); not recreating record."
                    )
                    matched_ids.discard(deployment_id)
                    continue

                # Capture the pre-sweep status so the "Reconciled deployment"
                # line can be INFO only on an actual transition (and DEBUG on a
                # routine no-op sweep).
                previous_status = existing.notebook_status if existing is not None else None

                if existing:
                    existing.notebook_id = slug
                    existing.notebook_url = notebook_url
                    existing.notebook_status = live_status
                    existing.account_id = account.username
                    existing.worker_id = existing.worker_id or (
                        f"{account.username}-{deployment_id}")
                    existing.last_status_check = time.time()
                    # Never move the session clock BACKWARDS: a just-restarted
                    # kernel can still report its previous run's last_run_time
                    # until Kaggle registers the new run. Only ever refine the
                    # start time forward.
                    if kaggle_last_run is not None and (
                        existing.started_at is None or kaggle_last_run > existing.started_at
                    ):
                        existing.started_at = kaggle_last_run
                    deployment = existing
                    # A concurrent create/rotate may have replaced the record
                    # since ``existing`` was captured. Never clobber the live
                    # record with our (stale) reference.
                    current = self.deployments.get(deployment_id)
                    if current is not None and current is not existing:
                        logger.info(
                            f"Reconciliation: deployment {deployment_id} was "
                            f"created/replaced concurrently; leaving the live "
                            f"record untouched."
                        )
                        continue
                else:
                    # No in-memory AND no persisted record. A create/rotate may
                    # still have installed a real record during the status probe;
                    # never overwrite it with a reconstructed placeholder.
                    if deployment_id in self.deployments:
                        logger.info(
                            f"Reconciliation: deployment {deployment_id} appeared "
                            f"in local state while probing; not fabricating a "
                            f"placeholder over it."
                        )
                        continue
                    logger.info(
                        f"Reconciliation: discovered orchestrator notebook {slug!r} on "
                        f"{account.username} missing from local state; reconstructing "
                        f"deployment {deployment_id}."
                    )
                    # The local record is gone (e.g. a purge removed it while the
                    # Kaggle delete failed with 403) but the notebook still
                    # exists. Rebuild an EXPLICIT, honest identity: keep the real
                    # notebook reference and never fabricate "unknown" metadata.
                    # There is no workload spec to redeploy, so this is flagged
                    # ``recovered_from_kaggle`` and the repo/file stay empty.
                    deployment = DeploymentState(
                        deployment_id=deployment_id,
                        account_id=account.username,
                        model_name=deployment_id,
                        model_repo="",
                        model_file="",
                        notebook_id=slug,
                        notebook_url=notebook_url,
                        notebook_status=live_status,
                        worker_id=f"{account.username}-{deployment_id}",
                        created_at=time.time(),
                        started_at=kaggle_last_run,
                        error_message=None,
                        quota_reserved_seconds=0,
                        recovered_from_kaggle=True,
                    )

                self.deployments[deployment_id] = deployment
                self._dirty = True
                self._index_deployment(deployment)
                self._note_persistent_health(deployment)

                start_ts = (
                    deployment.started_at if deployment.started_at is not None
                    else (kaggle_last_run if kaggle_last_run is not None else deployment.created_at)
                )
                if (
                    start_ts is not None
                    and (now - start_ts) >= max_age_seconds
                    and is_active_deployment_status(live_status)
                    and not is_deployment_kill_protected(deployment)
                ):
                    # Persistent / kill-locked deployments are exempt from the
                    # age timeout here too; they are kept alive by their own
                    # mechanisms (rotation / lock), never aged out.
                    logger.info(
                        f"Reconciliation: deployment {deployment_id} on {account.username} is {(now - start_ts)/3600:.1f}h old "
                        f"(>= limit {max_age_hours}h); marking completed/expired."
                    )
                    deployment.notebook_status = "completed"
                elif (
                    start_ts is not None
                    and (now - start_ts) >= max_age_seconds
                    and is_active_deployment_status(live_status)
                    and is_deployment_kill_protected(deployment)
                ):
                    logger.info(
                        f"Reconciliation: deployment {deployment_id} on {account.username} exceeds "
                        f"the {max_age_hours}h age limit but is protected (lock/persistent); keeping alive."
                    )

                if previous_status is not None and previous_status == deployment.notebook_status:
                    logger.debug(
                        f"Reconciled deployment: {deployment_id} "
                        f"(status={deployment.notebook_status}, unchanged)"
                    )
                else:
                    logger.info(
                        f"Reconciled deployment: {deployment_id} "
                        f"(status={deployment.notebook_status})"
                    )
            except Exception as e:
                logger.error(
                    f"Reconciliation: failed to recover deployment for notebook "
                    f"{slug!r} on account {account.username}: {e}. Leaving existing "
                    f"local state untouched."
                )

        # A deployment record is NEVER removed merely because its kernel
        # vanished. The record is application history whose lifetime is
        # independent of the Kaggle notebook's lifetime. It is removed only by:
        #   1. explicit user deletion (purge_deployment), or
        #   2. retention expiry (_purge_stale_deployment_records /
        #      prune_terminal here), never before the configured window.
        #
        # So for local records with no matching kernel we only *reconcile the
        # state*: an active record whose notebook is gone is marked completed
        # (the session ended externally) but is retained for history.
        retention_days = (
            getattr(self.runtime_settings, "completed_deployment_retention_days", 10.0)
            if self.runtime_settings else 10.0
        )
        terminal_cutoff = now - retention_days * 86400 if retention_days and retention_days > 0 else None

        for dep_id, dep in list(self.deployments.items()):
            dep_account = getattr(dep, "account_id", None) or getattr(dep, "username", None)
            if dep_account != account.username:
                continue

            status = getattr(dep, "notebook_status", None)

            if dep_id not in matched_ids:
                if is_active_deployment_status(status):
                    # Notebook is gone but the record is still active: the
                    # session ended externally. Mark it completed; do NOT drop
                    # the record.
                    dep.notebook_status = "completed"
                    dep.last_status_check = now
                    logger.info(
                        f"Reconciliation: active deployment {dep_id} on account "
                        f"{account.username} no longer exists on Kaggle; marked completed "
                        f"(record retained)."
                    )
                    continue
            else:
                # The notebook still exists. Refresh the record status.
                if is_active_deployment_status(status):
                    continue
                # A terminal record whose notebook still lingers on Kaggle
                # follows the same retention rule below.

            # Terminal/historical record. Removed only past its retention
            # window, and only on the prune-enabled (periodic) path.
            if not prune_terminal or terminal_cutoff is None:
                continue
            if self._is_watchdog_supervised(dep):
                # Persistent records the auto-restart watchdog must keep alive are
                # exempt from retention pruning regardless of age.
                continue
            created_at = dep.created_at if dep.created_at is not None else now
            if created_at < terminal_cutoff:
                self._remove_deployment_record(dep_id)
                logger.info(
                    f"Reconciliation: pruned completed record {dep_id} for account "
                    f"{account.username} (past retention of {retention_days}d)."
                )

        if not matches:
            logger.debug(f"Account {account.username} has no active deployments on Kaggle.")

        self._refresh_account_deployment_ids(account)
        return list(account.active_deployment_ids)

    async def reconcile_all_accounts(self, prune_terminal: bool = True) -> int:
        """Continuously search EVERY configured account for orchestrator notebooks.

        Kaggle is treated as the source of truth: notebooks present on Kaggle but
        missing from the in-memory registry are reconstructed, and local records
        are refreshed. Idempotent — repeatedly discovering the same notebook does
        not create duplicates (the registry is keyed by deployment id).

        Returns the number of accounts whose active deployment set changed.
        """
        if not self.accounts:
            return 0

        accounts = list(self.accounts.values())
        # Snapshot active sets BEFORE reconciliation so we can report changes.
        before = {acc.username: set(acc.active_deployment_ids or []) for acc in accounts}

        results = await asyncio.gather(
            *[
                self._reconcile_account_deployment(acc, prune_terminal=prune_terminal)
                for acc in accounts
            ],
            return_exceptions=True,
        )

        changed = 0
        for account, result in zip(accounts, results):
            if isinstance(result, BaseException):
                logger.error(
                    f"Reconciliation: account {account.username} raised {result!r}; "
                    f"leaving its local state untouched."
                )
                continue
            new_ids = set(result or [])
            if before.get(account.username, set()) != new_ids:
                changed += 1
        return changed

    async def discover_existing_deployments(self):
        """Startup reconciliation: rebuilds self.deployments from live Kaggle state.

        Searches every account, reconstructing missing in-memory deployments
        while preserving historical completed records. An active record whose
        kernel is genuinely absent is marked completed (not dropped), so the
        deployment history is retained; terminal records are never pruned here
        (retention does that).
        """
        changed = 0
        if self.accounts:
            changed = await self.reconcile_all_accounts(prune_terminal=False)

        self._refresh_all_account_deployment_ids()
        self.rotation_coordinator.recover_in_flight_rotations(self)

        logger.info(
            f"Startup reconciliation complete: {len(self.deployments)} deployment(s) "
            f"tracked across {len(self.accounts)} account(s), {changed} account(s) changed."
        )

    async def refresh_quotas(self) -> Dict[str, bool]:
        """Refresh GPU quotas for all accounts concurrently (live via Kaggle API with Redis fallback)."""
        results_map: Dict[str, bool] = {}

        async def _refresh_single(account: AccountState):
            user = account.username
            try:
                total, used, remaining, refresh_time = await self.kaggle.refresh_quota(account)

                account.gpu_quota_total_seconds = total
                account.gpu_quota_used_seconds = used
                account.gpu_quota_remaining_seconds = remaining
                account.gpu_quota_refresh_time = refresh_time
                account.last_quota_update = time.time()

                # The quota loop runs every ~10 min per account; logging the
                # same value every cycle was the single largest source of log
                # noise. INFO only when the value changed meaningfully (first
                # observation, >= 60s delta, or availability flipping), DEBUG
                # otherwise. The stored baseline is updated only on a meaningful
                # change so slow drift still crosses the threshold eventually.
                previous = _quota_remaining_last_logged.get(user)
                changed_meaningfully = (
                    previous is None
                    or abs(remaining - previous) >= 60
                    or (previous <= 0 < remaining)
                    or (previous > 0 and remaining <= 0)
                )
                if changed_meaningfully:
                    _quota_remaining_last_logged[user] = remaining
                    logger.info(
                        "Updated quota for %s: %ss remaining", user, remaining
                    )
                else:
                    logger.debug(
                        "Updated quota for %s: %ss remaining (unchanged)", user, remaining
                    )

                await self.websocket.broadcast({
                    "event": "quota_update",
                    "account_id": user,
                    "username": user,
                    "gpu_quota_remaining_seconds": account.gpu_quota_remaining_seconds,
                    "gpu_quota_total_seconds": account.gpu_quota_total_seconds,
                    "gpu_quota_used_seconds": account.gpu_quota_used_seconds,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                results_map[user] = True

            except Exception as e:
                logger.warning(f"Failed to refresh quota for {user}: {e}")
                results_map[user] = False

        if self.accounts:
            await asyncio.gather(*[_refresh_single(acc) for acc in self.accounts.values()])

        return results_map

    async def _lazy_refresh_quotas(self):
        """Background task: refresh quotas lazily after startup."""
        try:
            await asyncio.sleep(5)
            logger.info("Starting lazy quota refresh...")
            await self.refresh_quotas()
            self.save_state()
        except Exception as e:
            logger.error(f"Lazy quota refresh error: {e}")

    async def quota_refresh_loop(self):
        """Background task: refresh quotas periodically."""
        while True:
            try:
                interval = (self.runtime_settings.quota_refresh_interval_minutes * 60) if self.runtime_settings else 600
                await asyncio.sleep(interval)
                await self.refresh_quotas()
                self.save_state()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Quota refresh loop error: {e}")

    async def deployment_reconcile_loop(self):
        """Background task: re-check every account's live Kaggle kernels on schedule."""
        while True:
            try:
                interval = self.runtime_settings.deployment_reconcile_interval_seconds if self.runtime_settings else 3600
                if interval <= 0:
                    await asyncio.sleep(3600)
                    continue
                await asyncio.sleep(interval)

                # Continuously rediscover every account's orchestrator
                # notebooks; prune_terminal lets retention-bounded historical
                # records be removed here too (never before retention).
                changed = await self.reconcile_all_accounts(prune_terminal=True)

                if changed:
                    self.save_state()
            except Exception as e:
                logger.error(f"Deployment reconcile loop error: {e}")

    def _purge_stale_deployment_records(self) -> None:
        """Remove finished deployment records from self.deployments that exceed retention days.

        Records the persistent auto-restart watchdog is responsible for are never
        purged: a long-lived persistent deployment is *expected* to be older than
        the retention window, and dropping its record would leave the watchdog
        with nothing to bring back up. User-stopped, rotation-retired and
        non-persistent records follow the normal retention rule.
        """
        retention_days = (
            self.runtime_settings.completed_deployment_retention_days
            if self.runtime_settings else 10.0
        )
        if retention_days is None or retention_days <= 0:
            return

        cutoff = time.time() - retention_days * 86400

        stale_ids = [
            dep_id
            for dep_id, d in self.deployments.items()
            if is_terminal_deployment_status(d.notebook_status)
            and not self._is_watchdog_supervised(d)
            and d.created_at is not None
            and d.created_at < cutoff
        ]

        if not stale_ids:
            return

        for dep_id in stale_ids:
            deployment = self._remove_deployment_record(dep_id)
            if deployment is None:
                continue
            age_days = (time.time() - deployment.created_at) / 86400
            logger.info(
                "Purging stale deployment record %s (status=%s, age=%.1fd > retention=%.1fd)",
                dep_id, deployment.notebook_status, age_days, retention_days,
            )

        logger.info(
            "Stale deployment record purge complete: removed %d record(s) older than %.1f days.",
            len(stale_ids), retention_days,
        )

    async def _cleanup_expired_deployments(self):
        """Auto-clears any unprotected deployment older than max_deployment_age_hours.

        Deployments protected by a worker kill lock OR persistent deployment are
        excluded: they are kept alive regardless of the normal age timeout (a
        persistent deployment is continuously handed over via session rotation).
        """
        max_age_hours = self.runtime_settings.max_deployment_age_hours if self.runtime_settings else 12.0
        if max_age_hours is None or max_age_hours <= 0:
            return

        max_age_seconds = max_age_hours * 3600
        now = time.time()

        # Expiry is measured on the SESSION clock (``started_at``), which is
        # reset on every restart, with ``created_at`` only as a fallback when
        # ``started_at`` is unknown. Using ``created_at`` as an alternative
        # would immediately re-expire a deployment the user JUST restarted
        # (fresh started_at, old created_at) — and would then log a bogus
        # "0.0h old (limit 12.0h)".
        expired: List[tuple] = []
        for d in self.deployments.values():
            if not is_active_deployment_status(d.notebook_status):
                continue
            if is_deployment_kill_protected(d):
                continue
            effective_start = d.started_at if d.started_at is not None else d.created_at
            if effective_start is None:
                continue
            if (now - effective_start) >= max_age_seconds:
                expired.append((d.deployment_id, effective_start))

        for deployment_id, effective_start in expired:
            deployment = self.deployments.get(deployment_id)
            if deployment is None:
                continue
            age_hours = (now - effective_start) / 3600
            logger.info(
                f"Deployment {deployment_id} is {age_hours:.1f}h old "
                f"(limit {max_age_hours}h); auto-deleting."
            )
            try:
                await self.delete_deployment(deployment_id)
                await self.websocket.broadcast({
                    "event": "deployment_auto_expired",
                    "deployment_id": deployment_id,
                    "age_hours": age_hours,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            except Exception as e:
                logger.error(
                    f"Auto-cleanup: failed to delete expired deployment "
                    f"{deployment_id}: {e}. Will retry next cycle."
                )

    async def deployment_status_loop(self):
        """Background task: poll deployment status periodically and handle failover/expiration."""
        while True:
            try:
                interval = self.runtime_settings.deployment_status_check_interval_seconds if self.runtime_settings else 30
                await asyncio.sleep(interval)

                active_deployments = [
                    d for d in list(self.deployments.values())
                    if not is_terminal_deployment_status(d.notebook_status)
                ]

                sem = asyncio.Semaphore(10)

                async def _poll_deployment(deployment: DeploymentState):
                    async with sem:
                        try:
                            # Protected sessions (kill lock or persistent) are kept
                            # alive by their own mechanisms; poll their live status for
                            # display, but never fail them over or age them out here.
                            protected = is_deployment_kill_protected(deployment)

                            old_status = deployment.notebook_status
                            account = self.accounts.get(deployment.account_id)
                            deployment.notebook_status = await self.kaggle.get_notebook_status(deployment, account)
                            deployment.last_status_check = time.time()
                            # Persistent restart backoff clears only after a sustained
                            # RUNNING window (see _note_persistent_health).
                            self._note_persistent_health(deployment)

                            if old_status != deployment.notebook_status:
                                self._dirty = True
                                logger.info(f"Deployment {deployment.deployment_id} status changed: "
                                           f"{old_status} -> {deployment.notebook_status}")

                                if deployment.account_id in self.accounts:
                                    self._refresh_account_deployment_ids(self.accounts[deployment.account_id])

                                await self.websocket.broadcast({
                                    "event": "deployment_status_changed",
                                    "deployment_id": deployment.deployment_id,
                                    "status": deployment.notebook_status,
                                    "notebook_url": deployment.notebook_url,
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                })

                                if deployment.notebook_status == "error":
                                    await self.websocket.broadcast({
                                        "event": "deployment_error",
                                        "deployment_id": deployment.deployment_id,
                                        "error": deployment.error_message or "Unknown error",
                                        "timestamp": datetime.now(timezone.utc).isoformat(),
                                    })

                            if deployment.notebook_status == "idle" and not protected:
                                if deployment.idle_since is None:
                                    deployment.idle_since = deployment.started_at if deployment.started_at is not None else time.time()

                                idle_duration = time.time() - deployment.idle_since
                                if idle_duration >= 60:
                                    logger.warning(
                                        f"Deployment {deployment.deployment_id} on account {deployment.account_id} "
                                        f"has been idle/queued for {idle_duration:.1f}s (>60s). Initiating failover..."
                                    )
                                    await self._failover_idle_deployment(deployment)
                            elif not protected:
                                deployment.idle_since = None
                        except Exception as e:
                            logger.error(f"Error checking status for {deployment.deployment_id}: {e}")

                if active_deployments:
                    await asyncio.gather(*[_poll_deployment(d) for d in active_deployments], return_exceptions=True)

                await self._cleanup_expired_deployments()
                self._purge_stale_deployment_records()
                await self._check_scheduled_auto_kill()
                await self.rotation_coordinator.evaluate_deployments(self)
                # Last: repair any persistent deployment that fell over. Runs
                # after rotation so a rotation that just claimed a deployment is
                # already visible as rotation-managed.
                await self._auto_restart_persistent_deployments()

                self.save_state(force=False)

            except Exception as e:
                logger.error(f"Deployment status loop error: {e}")

    async def _check_scheduled_auto_kill(self):
        """Checks if the configured auto-kill time (IST Kolkata) has arrived.

        Deployments protected by a worker kill lock OR persistent deployment are
        skipped: a persistent deployment is protected exactly like a lock-locked
        one for this automatic cleanup decision.
        """
        if not self.scheduled_auto_kill_enabled or not self.scheduled_auto_kill_time:
            return

        ist_tz = timezone(timedelta(hours=5, minutes=30))
        now_ist = datetime.now(ist_tz)
        current_hhmm = now_ist.strftime("%H:%M")
        current_date_str = now_ist.strftime("%Y-%m-%d")

        if current_hhmm == self.scheduled_auto_kill_time and self.last_scheduled_kill_date != current_date_str:
            self.last_scheduled_kill_date = current_date_str
            logger.warning(
                f"Scheduled worker kill triggered at {current_hhmm} IST (Kolkata time zone). "
                f"Terminating active deployments that are neither kill-locked nor persistent..."
            )

            for deployment in list(self.deployments.values()):
                if is_terminal_deployment_status(deployment.notebook_status):
                    continue

                if is_deployment_kill_protected(deployment):
                    reason = (
                        "worker kill lock active"
                        if getattr(deployment, "kill_locked", False)
                        else "persistent deployment"
                    )
                    logger.info(
                        f"Scheduled auto-kill: skipping deployment {deployment.deployment_id} "
                        f"({reason})."
                    )
                    continue

                logger.info(
                    f"Scheduled auto-kill: terminating deployment {deployment.deployment_id} "
                    f"on account {deployment.account_id}..."
                )
                try:
                    await self.delete_deployment(deployment.deployment_id)
                except Exception as e:
                    logger.error(
                        f"Scheduled auto-kill: error stopping deployment {deployment.deployment_id}: {e}"
                    )

    async def _failover_idle_deployment(self, deployment: DeploymentState):
        """Handles auto-failover when a deployment is queued with status 'idle' for >60s.

        Failover terminates the original (idle) deployment, so protected
        deployments (kill lock or persistent) are left alone — persistent
        sessions are managed by the rotation coordinator instead.
        """
        if is_deployment_kill_protected(deployment):
            logger.info(
                f"Idle failover: skipping protected deployment {deployment.deployment_id} "
                f"(kill-locked or persistent)."
            )
            return

        old_dep_id = deployment.deployment_id

        previous_failed_accounts = set(deployment.failed_account_ids or [])
        previous_failed_accounts.add(deployment.account_id)

        candidate_accounts = [
            acc for acc in self.accounts.values()
            if acc.username not in previous_failed_accounts
            and acc.kaggle_api_token
            and getattr(acc, "enabled", True)
            and self.account_has_capacity(acc.username)
        ]
        candidate_accounts.sort(key=lambda a: a.gpu_quota_remaining_seconds, reverse=True)

        new_deployment: Optional[DeploymentState] = None

        for candidate_acc in candidate_accounts:
            try:
                await self._reconcile_account_deployment(candidate_acc)
                if not self.account_has_capacity(candidate_acc.username):
                    continue

                logger.info(
                    f"Duplicating idle deployment {old_dep_id} to account {candidate_acc.username} before termination..."
                )
                new_deployment = await self.create_deployment(
                    account_id=candidate_acc.username,
                    workload_type=getattr(deployment, "workload_type", WORKLOAD_TYPE_MODEL),
                    workload_spec=deployment.workload_spec,
                    model_repo=deployment.model_repo,
                    model_file=deployment.model_file,
                    model_name=deployment.model_name,
                    config=deployment.config,
                    mmproj_file=deployment.mmproj_file,
                    failed_account_ids=list(previous_failed_accounts),
                    enable_gpu=getattr(deployment, "enable_gpu", True),
                    keep_alive=getattr(deployment, "keep_alive", False),
                    is_persistent=getattr(deployment, "is_persistent", False),
                    is_public=getattr(deployment, "is_public", True),
                    rotation_strategy=getattr(deployment, "rotation_strategy", ROTATION_STRATEGY_DRAIN),
                    rotation_threshold_minutes=deployment.rotation_threshold_minutes,
                )
                logger.info(
                    f"Successfully duplicated deployment {old_dep_id} -> {new_deployment.deployment_id} on account {candidate_acc.username}"
                )
                break
            except Exception as e:
                logger.error(
                    f"Failover duplicate attempt for {old_dep_id} on account {candidate_acc.username} failed: {e}"
                )

        try:
            await self.delete_deployment(old_dep_id)
        except Exception as e:
            logger.error(f"Error stopping old idle deployment {old_dep_id}: {e}")

        if new_deployment is None:
            deployment.notebook_status = "error"
            deployment.error_message = "Idle timeout (>60s) in queue; failover to all candidate accounts failed"
            if deployment.account_id in self.accounts:
                self._refresh_account_deployment_ids(self.accounts[deployment.account_id])

            await self.websocket.broadcast({
                "event": "deployment_error",
                "deployment_id": old_dep_id,
                "error": deployment.error_message,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
        else:
            await self.websocket.broadcast({
                "event": "deployment_failover",
                "old_deployment_id": old_dep_id,
                "new_deployment_id": new_deployment.deployment_id,
                "new_account_id": new_deployment.account_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    def _require_llama_server_pin(self) -> None:
        """Refuse to start an LLM deployment until the binary pin is configured.

        The llama-server binary URL/SHA256 are runtime settings persisted in
        Redis. Without a pinned SHA256 the worker cannot verify the downloaded
        binary, so model deployments are blocked until an operator sets it in
        Orchestrator Settings. Script/notebook workloads never build this
        notebook and are unaffected.
        """
        sha = (getattr(self.runtime_settings, "llama_server_binary_sha256", "") or "").strip()
        if not sha:
            raise HTTPException(
                status_code=400,
                detail=(
                    "llama-server binary SHA256 is not set. Configure it in "
                    "Orchestrator Settings before starting a model deployment."
                ),
            )

    async def create_deployment(
        self,
        account_id: str,
        workload_type: str = WORKLOAD_TYPE_MODEL,
        workload_spec: Optional[dict] = None,
        model_repo: Optional[str] = None,
        model_file: Optional[str] = None,
        model_name: Optional[str] = None,
        estimated_hours: int = 1,
        config: Optional[dict] = None,
        mmproj_file: Optional[str] = None,
        failed_account_ids: Optional[List[str]] = None,
        enable_gpu: bool = True,
        keep_alive: bool = False,
        is_persistent: bool = False,
        is_public: Optional[bool] = None,
        rotation_strategy: str = ROTATION_STRATEGY_DRAIN,
        rotation_threshold_minutes: float = DEFAULT_ROTATION_THRESHOLD_MINUTES,
        rotation_parent_id: Optional[str] = None,
    ) -> DeploymentState:
        """Create and deploy a new workload (Model, Python Script, or Jupyter Notebook)."""

        if is_public is None:
            is_public = getattr(self.runtime_settings, "default_deployment_is_public", True)
        else:
            is_public = bool(is_public)

        if workload_type not in VALID_WORKLOAD_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid workload_type '{workload_type}'. Must be one of: {sorted(VALID_WORKLOAD_TYPES)}"
            )

        # Workload-specific validation and field normalization
        if workload_type == WORKLOAD_TYPE_MODEL:
            if workload_spec:
                model_repo = model_repo or workload_spec.get("model_repo")
                model_file = model_file or workload_spec.get("model_file")
                model_name = model_name or workload_spec.get("model_name") or model_file or "default-model"
                mmproj_file = mmproj_file or workload_spec.get("mmproj_file")
                config = config or workload_spec.get("config")

            if not model_repo or not model_file:
                raise HTTPException(
                    status_code=400,
                    detail="Missing required fields for model workload: model_repo, model_file"
                )
            self._require_llama_server_pin()
            model_name = model_name or model_file

            if mmproj_file:
                cfg = config or {}
                mtp_explicit = (
                    cfg.get("enable_mtp") in (True, "1", "true", "True") or
                    str(cfg.get("spec_type", "")).lower() in ("mtp", "draft-mtp")
                )
                if mtp_explicit:
                    raise HTTPException(
                        status_code=400,
                        detail="This model provides MTP/speculative decoding capabilities, which are incompatible with the configured vision projector (--mmproj). Disable MTP or deploy without --mmproj."
                    )
                if config is None:
                    config = {}
                config["enable_mtp"] = False

        elif workload_type == WORKLOAD_TYPE_SCRIPT:
            spec = workload_spec or {}
            script_src = spec.get("script_source") or spec.get("script")
            if not script_src:
                raise HTTPException(
                    status_code=400,
                    detail="Missing required field for python script workload: workload_spec.script_source"
                )
            validate_script_source(script_src)
            model_name = model_name or spec.get("name") or spec.get("entrypoint") or "python-script"
            model_repo = model_repo or "python-script"
            model_file = model_file or spec.get("entrypoint") or "main.py"
            keep_alive = keep_alive or bool(spec.get("keep_alive", False))

        elif workload_type == WORKLOAD_TYPE_NOTEBOOK:
            spec = workload_spec or {}
            nb_raw = spec.get("notebook_json") or spec.get("notebook")
            if not nb_raw:
                raise HTTPException(
                    status_code=400,
                    detail="Missing required field for notebook workload: workload_spec.notebook_json"
                )
            validate_notebook_json(nb_raw)
            model_name = model_name or spec.get("name") or spec.get("filename") or "jupyter-notebook"
            model_repo = model_repo or "jupyter-notebook"
            model_file = model_file or spec.get("filename") or "notebook.ipynb"
            keep_alive = keep_alive or bool(spec.get("keep_alive", False))

        if account_id not in self.accounts:
            raise HTTPException(status_code=404, detail="Account not found")

        account = self.accounts[account_id]

        if not account.kaggle_api_token:
            raise HTTPException(
                status_code=400,
                detail=f"Account {account_id} has no kaggle_api_token configured in config."
            )

        # NOTE: estimated_hours is accepted for backwards Python-call
        # compatibility but deliberately ignored. Quota never blocks or filters
        # a deployment; new records always reserve 0 seconds.
        _ = estimated_hours

        # Check capacity & reconcile if needed before reserving slot
        limit = self.max_deployments_per_account()
        active = self.active_deployments_for_account(account_id)
        if len(active) >= limit:
            await self._reconcile_account_deployment(account)

        deployment_id = f"dep-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        async with self._get_capacity_lock():
            active = self.active_deployments_for_account(account_id)
            active_ids = {d.deployment_id for d in active}
            pending_ids = {
                pid for pid in self._pending_reservations.get(account_id, set())
                if pid not in active_ids
            }
            if len(active_ids) + len(pending_ids) >= limit:
                if limit == 1:
                    active_id = next(iter(active_ids), account_id)
                    detail = f"Account already has active deployment: {active_id}"
                else:
                    detail = f"Account '{account_id}' has reached maximum deployment capacity ({len(active_ids)}/{limit} active deployments)."
                raise CapacityUnavailableError(detail, account_id=account_id)
            self._pending_reservations.setdefault(account_id, set()).add(deployment_id)

        try:
            deployment = DeploymentState(
                deployment_id=deployment_id,
                account_id=account_id,
                model_name=model_name or "workload",
                model_repo=model_repo or "repo",
                model_file=model_file or "file",
                mmproj_file=mmproj_file,
                notebook_id="",
                notebook_url="",
                notebook_status="creating",
                created_at=time.time(),
                quota_reserved_seconds=0,
                config=config,
                failed_account_ids=failed_account_ids or [],
                workload_type=workload_type,
                workload_spec=workload_spec,
                enable_gpu=enable_gpu,
                keep_alive=keep_alive,
                is_persistent=is_persistent,
                is_public=is_public,
                rotation_status="none",
                rotation_strategy=rotation_strategy,
                rotation_threshold_minutes=rotation_threshold_minutes,
                rotation_parent_id=rotation_parent_id,
                # A rotation replacement is owned by the rotation coordinator
                # until it is handed over (then ``rotation_managed`` is cleared
                # and the record becomes a normal, watchdog-protected persistent
                # deployment).
                rotation_managed=rotation_parent_id is not None,
            )

            logger.info(f"Generating notebook for {deployment_id} (type={workload_type})...")
            notebook_json = self.generator.generate(deployment, self.config)

            # The Kaggle upload / remote account-specific operations are isolated
            # so a failure scoped to this one account can be represented as an
            # AccountDeploymentError (still an HTTP 500 for the single route)
            # rather than a systemic orchestrator fault. Only typed, account-
            # scoped errors are translated: local disk/serialization faults and
            # shared client setup failures deliberately propagate as systemic.
            try:
                logger.info(f"Uploading notebook for {deployment_id}...")
                notebook_id, notebook_url = await self.kaggle.upload_notebook(
                    account, notebook_json, deployment, self.config
                )
            except KaggleAccountOperationError as e:
                err_msg = str(e).lower()
                if "timed out" in err_msg and "lock" in err_msg:
                    raise AccountDeploymentError(
                        f"Account '{account_id}' is temporarily busy with an existing operation; please retry shortly.",
                        account_id=account_id,
                        status_code=503,
                        headers={"Retry-After": "5"},
                    ) from e
                raise AccountDeploymentError(
                    f"Notebook upload failed on account '{account_id}': {getattr(e, 'detail', e)}",
                    account_id=account_id,
                ) from e
            except asyncio.CancelledError:
                raise
            except KaggleClientSetupError:
                # Shared client setup is orchestrator-wide, not account-scoped.
                raise
            except Exception as e:
                logger.error(f"Deployment upload failed systemically: {e}")
                raise

            deployment.notebook_id = notebook_id
            deployment.notebook_url = notebook_url
            deployment.notebook_status = "created"

            # Best-effort: an account-scoped Kaggle failure here must not fail an
            # upload that already succeeded (preserves current behavior).
            try:
                kaggle_last_run = await self.kaggle.get_notebook_last_run_time(notebook_id, account)
            except HTTPException as e:
                logger.warning(
                    f"get_notebook_last_run_time failed for {deployment_id} on "
                    f"account '{account_id}' (upload already succeeded): {e}"
                )
                kaggle_last_run = None
            deployment.started_at = kaggle_last_run if kaggle_last_run is not None else time.time()

            self.deployments[deployment_id] = deployment
            self._dirty = True
            self._index_deployment(deployment)
            self._refresh_account_deployment_ids(account)

            self.save_state()

            logger.info(f"Created deployment {deployment_id}: {notebook_url} (type={workload_type})")

            await self.websocket.broadcast({
                "event": "deployment_created",
                "deployment_id": deployment_id,
                "account_id": account_id,
                "workload_type": workload_type,
                "is_persistent": is_persistent,
                "is_public": is_public,
                "notebook_url": notebook_url,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

            return deployment

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Deployment creation failed: {e}")
            raise HTTPException(status_code=500, detail=f"Deployment failed: {e}")
        finally:
            async with self._get_capacity_lock():
                self._pending_reservations.get(account_id, set()).discard(deployment_id)

    async def delete_deployment(self, deployment_id: str):
        """Stop (delete the underlying Kaggle kernel) and remove a deployment from active tracking."""
        if deployment_id not in self.deployments:
            raise HTTPException(status_code=404, detail="Deployment not found")

        deployment = self.deployments[deployment_id]
        remote_error: Optional[Exception] = None

        try:
            account = self.accounts.get(deployment.account_id)
            await self.kaggle.stop_notebook(deployment, account)
        except Exception as e:
            remote_error = e
            logger.error(
                f"Failed to delete Kaggle kernel for deployment {deployment_id}: {e}. "
                f"Clearing local tracking anyway so the account isn't stuck; "
                f"verify manually on Kaggle if needed."
            )

        deployment.notebook_status = "stopped"
        self._dirty = True

        account = self.accounts.get(deployment.account_id)
        if account is not None:
            self._refresh_account_deployment_ids(account)

        self.save_state()

        await self.websocket.broadcast({
            "event": "deployment_stopped",
            "deployment_id": deployment_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        if remote_error is not None:
            raise HTTPException(
                status_code=500,
                detail=f"Local deployment cleared, but Kaggle kernel delete failed: {remote_error}"
            )

        logger.info(f"Stopped deployment {deployment_id}")

    def _remove_deployment_record(self, deployment_id: str) -> Optional[DeploymentState]:
        """Drop a deployment from every persistence layer (memory + Redis)."""
        deployment = self.deployments.pop(deployment_id, None)
        self._dirty = True
        self._unindex_deployment(deployment_id, getattr(deployment, "account_id", None) if deployment else None)
        try:
            if self.redis and self.redis.available:
                self.redis.delete_deployment(deployment_id)
        except Exception as e:
            logger.warning(f"Failed to delete deployment {deployment_id} from Redis: {e}")
        if deployment is not None:
            account = self.accounts.get(deployment.account_id)
            if account is not None:
                self._refresh_account_deployment_ids(account)
        return deployment

    async def purge_deployment(self, deployment_id: str):
        """Explicitly delete a deployment: remove it from memory AND delete the
        underlying Kaggle notebook.

        This is an intentional user deletion, distinct from Stop (which retains
        the completed history record for the retention period). If the notebook
        deletion fails (or a reconciliation races the delete), the deployment is
        NOT permanently suppressed: reconciliation will rediscover it if it
        still exists on Kaggle.
        """
        deployment = self.deployments.get(deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="Deployment not found")

        account = self.accounts.get(deployment.account_id)

        # Remove the record FIRST so the deployment is gone from application
        # memory/state immediately (a hanging/failed Kaggle call cannot leave
        # the record wedged), then attempt the external notebook deletion.
        self._remove_deployment_record(deployment_id)
        self.save_state()

        remote_error: Optional[Exception] = None
        # Suppress reconciliation while the delete is in flight so a
        # list_notebooks() that races the Kaggle delete cannot resurrect the
        # record. Transient only: removed in finally, so a surviving notebook is
        # still rediscovered afterwards.
        self._purging_deployment_ids.add(deployment_id)
        try:
            await self.kaggle.stop_notebook(deployment, account)
        except Exception as e:
            remote_error = e
            logger.error(
                f"purge_deployment: failed to delete Kaggle kernel for {deployment_id}: {e}. "
                f"The record was removed; reconciliation will rediscover it if it still exists."
            )
        finally:
            self._purging_deployment_ids.discard(deployment_id)

        await self.websocket.broadcast({
            "event": "deployment_deleted",
            "deployment_id": deployment_id,
            "kaggle_notebook_deleted": remote_error is None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # No permanent blacklist: if the notebook still exists, the next
        # reconciliation rediscovers it and re-adds the deployment.
        if remote_error is not None:
            raise HTTPException(
                status_code=500,
                detail=f"Deployment removed locally, but Kaggle notebook delete failed: {remote_error}",
            )

        logger.info(f"Purged deployment {deployment_id} (notebook deleted)")

    async def refresh_deployment(self, deployment_id: str):
        """Force a status check for a deployment."""
        if deployment_id not in self.deployments:
            raise HTTPException(status_code=404, detail="Deployment not found")

        deployment = self.deployments[deployment_id]
        old_status = deployment.notebook_status

        try:
            account = self.accounts.get(deployment.account_id)
            deployment.notebook_status = await self.kaggle.get_notebook_status(deployment, account)
            deployment.last_status_check = time.time()
            self._note_persistent_health(deployment)

            if deployment.account_id in self.accounts:
                self._refresh_account_deployment_ids(self.accounts[deployment.account_id])

            if old_status != deployment.notebook_status:
                await self.websocket.broadcast({
                    "event": "deployment_status_changed",
                    "deployment_id": deployment_id,
                    "status": deployment.notebook_status,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

            self.save_state()

        except Exception as e:
            logger.error(f"Failed to refresh deployment status: {e}")
            raise HTTPException(status_code=500, detail=f"Refresh failed: {e}")

    # ------------------------------------------------------------------ #
    # Persistent deployment lifecycle: Stop (user) vs. auto-restart
    # ------------------------------------------------------------------ #
    #
    # Core guarantee: a *persistent* deployment must never stay down. Any
    # terminal state it reaches — stopped, completed, cancelled, errored, or
    # anything else — is repaired by re-pushing the same kernel in place, so the
    # deployment id / worker id / model mapping never change.
    #
    # The two documented exceptions are:
    #   1. the user pressed Stop in the UI (latched on ``user_stopped``), and
    #   2. the record was deleted (``purge_deployment`` removes it entirely, so
    #      there is nothing left to restart).
    #
    # Internal stops (rotation retirement, idle failover, scheduled cleanup,
    # scale-down) go through ``delete_deployment`` and are NOT user intent, so a
    # persistent deployment stopped that way is brought back up.
    #
    # A restart also supports a deployment that is CURRENTLY RUNNING. Because the
    # kernel slug is deterministic, a running restart must first end the live
    # Kaggle session and only then re-push the same slug (see
    # ``_restart_deployment_in_place``): the new run is a brand-new Kaggle
    # session, so the session clock — and the 12h session limit window — starts
    # over. Stopping first is what makes that safe: both sessions would share one
    # WORKER_ID, and two live workers with the same id fight over the proxy
    # WebSocket and double GPU usage. The auto-restart watchdog is unaffected:
    # it only ever restarts terminal deployments, so it never performs the stop.

    async def stop_deployment(self, deployment_id: str) -> DeploymentState:
        """Stop a deployment *because the user asked for it* (UI Stop action).

        This is the only stop that opts a persistent deployment out of the
        auto-restart watchdog. ``is_persistent`` is intentionally left intact so
        a later redeploy of the same workload is still persistent; ``user_stopped``
        is the latched user intent that keeps it down.
        """
        deployment = self.deployments.get(deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="Deployment not found")

        deployment.user_stopped = True
        # A user stop cancels any pending auto-restart attempt/backoff.
        deployment.auto_restart_next_at = None
        deployment.auto_restart_failures = 0
        deployment.auto_restart_last_error = None
        self._dirty = True

        await self.delete_deployment(deployment_id)
        logger.info(
            f"Deployment {deployment_id} stopped by user"
            f"{' (persistent: auto-restart suppressed)' if getattr(deployment, 'is_persistent', False) else ''}"
        )
        return deployment

    @staticmethod
    def _can_rebuild_notebook(deployment: DeploymentState) -> bool:
        """Whether a restart has enough source material to regenerate the notebook.

        A record reconstructed from Kaggle alone (never deployed by this
        orchestrator) carries ``unknown`` placeholders and must not be restarted:
        it has no real workload definition to re-run.
        """
        workload_type = getattr(deployment, "workload_type", WORKLOAD_TYPE_MODEL) or WORKLOAD_TYPE_MODEL
        if workload_type == WORKLOAD_TYPE_MODEL:
            repo = (deployment.model_repo or "").strip()
            model_file = (deployment.model_file or "").strip()
            return bool(repo and model_file and repo != "unknown" and model_file != "unknown")
        spec = getattr(deployment, "workload_spec", None)
        if not isinstance(spec, dict):
            return False
        if workload_type == WORKLOAD_TYPE_SCRIPT:
            return bool(spec.get("script_source") or spec.get("script"))
        if workload_type == WORKLOAD_TYPE_NOTEBOOK:
            return bool(spec.get("notebook_json") or spec.get("notebook"))
        return False

    async def restart_deployment(
        self, deployment_id: str, clear_user_stop: bool = False
    ) -> DeploymentState:
        """Restart a deployment's Kaggle kernel *in place* (public entry point).

        The notebook slug is deterministic (``orchestrated-inference-<id>``), so
        re-pushing it starts a fresh run of the SAME kernel. The deployment id,
        worker id, account, model mapping and UI entry are all preserved — this
        is literally "spawn the same deployment again". Used by the persistent
        auto-restart watchdog and as an explicit operator action.

        ``clear_user_stop`` is only set by the explicit operator Restart action:
        an automatic restart must never silently discard a user Stop that raced
        with it (the watchdog detects that case and honours the stop).

        Works for a terminal deployment *and* for one that is currently RUNNING:
        a live Kaggle session is stopped first, then the same slug is re-pushed,
        so the new run is a brand-new session and the session limit window
        restarts (see ``_restart_deployment_in_place``).

        Restarting is claimed through ``_restarting_deployment_ids`` so a manual
        Restart and an automatic watchdog pass can never push the same kernel
        concurrently (they share the on-disk kernel directory and the slug).
        """
        if deployment_id in self._restarting_deployment_ids:
            raise HTTPException(
                status_code=409,
                detail=f"A restart is already in progress for deployment {deployment_id}.",
            )
        self._restarting_deployment_ids.add(deployment_id)
        try:
            return await self._restart_deployment_in_place(
                deployment_id, clear_user_stop=clear_user_stop
            )
        finally:
            self._restarting_deployment_ids.discard(deployment_id)

    async def _restart_deployment_in_place(
        self, deployment_id: str, clear_user_stop: bool = False
    ) -> DeploymentState:
        """Restart a deployment's Kaggle kernel in place.

        Callers must already hold this deployment's claim.

        A RUNNING (or otherwise active) deployment is supported: the live Kaggle
        session is stopped first and only then is the same kernel slug re-pushed.
        The order matters because the slug is deterministic
        (``orchestrated-inference-<id>``): a plain re-push would leave the
        previous session (and its worker) alive next to the new one, and both
        sessions would share one WORKER_ID (``<account>-<deployment_id>``), so
        they would fight over the proxy WebSocket and double GPU usage. Stopping
        first means the new session's worker is the only claimant (the proxy's
        ``websocket.takeover_guard_seconds``, default 12s, covers the brief
        residue of an unclean drop). The freshly pushed run is a genuinely new
        Kaggle session, so the session clock — and therefore the 12h session
        limit window — is reset.

        If the live session cannot be stopped the restart is aborted with a 502
        and NOTHING is pushed or mutated: a second session must never be started
        while the old one may still be running, and the deployment is left
        untouched so the operator can retry. The notebook is generated up-front
        for the same reason: a generation failure aborts before the live session
        is torn down.

        The persistent auto-restart watchdog is unaffected: it only ever restarts
        terminal deployments, so it never takes the stop path.
        """
        deployment = self.deployments.get(deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="Deployment not found")

        if self.config is None or self.generator is None:
            raise HTTPException(
                status_code=500,
                detail="Orchestrator is not fully initialized; cannot restart deployment.",
            )

        # A record reconstructed from Kaggle alone carries no workload definition
        # to regenerate; refuse rather than pushing an empty/invalid kernel.
        if not self._can_rebuild_notebook(deployment):
            raise HTTPException(
                status_code=400,
                detail=f"Deployment '{deployment_id}' has no rebuildable workload definition to restart.",
            )

        # A model restart re-injects the pinned llama-server binary, so the pin
        # must still be configured (script/notebook restarts are exempt).
        if (getattr(deployment, "workload_type", WORKLOAD_TYPE_MODEL) or WORKLOAD_TYPE_MODEL) == WORKLOAD_TYPE_MODEL:
            self._require_llama_server_pin()

        account = self.accounts.get(deployment.account_id)
        if account is None:
            raise HTTPException(
                status_code=400,
                detail=f"Account '{deployment.account_id}' is not configured; cannot restart deployment.",
            )
        if not account.kaggle_api_token:
            raise HTTPException(
                status_code=400,
                detail=f"Account '{deployment.account_id}' has no kaggle_api_token; cannot restart deployment.",
            )

        # Generate the notebook UP-FRONT, i.e. BEFORE the live session is torn
        # down. A generation failure must abort the restart while the running
        # session is still untouched, rather than stopping the session and then
        # dying with nothing re-pushed (which would leave the deployment dead).
        notebook_json = self.generator.generate(deployment, self.config)

        # A restart of a STILL-LIVE session must end that session before pushing
        # again. See this method's docstring: the slug is deterministic, so a
        # bare re-push would leave the old session running alongside the new one,
        # and both would claim the same WORKER_ID (WS fight + double GPU usage).
        # Stopping first is also what genuinely restarts the Kaggle session
        # clock (and its 12h session limit window).
        #
        # A failed stop aborts the restart (502) BEFORE anything is mutated:
        # never start a second session that would compete with the old one. This
        # is NOT a user stop — ``user_stopped`` is not latched and the recorded
        # status is left as-is.
        if deployment.notebook_id and is_active_deployment_status(deployment.notebook_status):
            try:
                await self.kaggle.stop_notebook(deployment, account)
            except Exception as e:
                reason = str(getattr(e, "detail", None) or e) or e.__class__.__name__
                logger.error(
                    f"restart_deployment: could not stop the live Kaggle session for "
                    f"deployment {deployment_id} (notebook {deployment.notebook_id}): "
                    f"{reason}. Not re-pushing; the deployment was left untouched."
                )
                raise HTTPException(
                    status_code=502,
                    detail=(
                        f"Could not stop the running Kaggle session for deployment "
                        f"'{deployment_id}' (notebook '{deployment.notebook_id}'): {reason}. "
                        f"The deployment was left untouched — it was not restarted; "
                        f"please retry."
                    ),
                )

        logger.info(
            f"Restarting deployment {deployment_id} on account {account.username} "
            f"(in-place kernel re-push)..."
        )
        restart_ts = time.time()

        notebook_id, notebook_url = await self.kaggle.upload_notebook(
            account, notebook_json, deployment, self.config
        )

        deployment.notebook_id = notebook_id
        deployment.notebook_url = notebook_url
        deployment.notebook_status = "created"
        deployment.error_message = None
        deployment.idle_since = None
        deployment.last_status_check = time.time()
        # An explicit operator restart is a "run it" signal that clears a latched
        # user stop; an automatic restart leaves the latch alone so a Stop that
        # raced with it is never lost.
        if clear_user_stop:
            deployment.user_stopped = False
            # An explicit restart also starts a clean slate: drop the accumulated
            # crash-loop backoff so neither the dashboard nor the watchdog keeps
            # carrying a stale "retrying in N minutes" window forward.
            deployment.auto_restart_failures = 0
            deployment.auto_restart_next_at = None
            deployment.auto_restart_last_error = None

        # IMPORTANT: the kernel slug already existed before this push, so
        # ``last_run_time`` may still describe the PREVIOUS run for a while after
        # kernels_push returns. Adopting that stale value would make the rotation
        # lifetime calculator believe the brand-new session is already expired and
        # trigger an immediate bogus rotation. Only accept a timestamp that is
        # plausibly the run we just started; otherwise start the session clock now.
        # (Reconciliation refines it forward once Kaggle reports the real run.)
        try:
            kaggle_last_run = await self.kaggle.get_notebook_last_run_time(notebook_id, account)
        except Exception as e:
            logger.warning(
                f"restart_deployment: get_notebook_last_run_time failed for "
                f"{deployment_id} (upload already succeeded): {e}"
            )
            kaggle_last_run = None
        if kaggle_last_run is not None and kaggle_last_run >= restart_ts - 60.0:
            deployment.started_at = kaggle_last_run
        else:
            if kaggle_last_run is not None:
                logger.info(
                    f"restart_deployment: ignoring stale last_run_time for "
                    f"{deployment_id} ({restart_ts - kaggle_last_run:.0f}s before the "
                    f"restart); starting the session clock now."
                )
            deployment.started_at = restart_ts

        # A restart is a brand-new session: reset rotation bookkeeping so the
        # fresh session gets a full lifetime window, can rotate again, and a
        # previously exhausted rotation ("failed") may retry from scratch.
        deployment.rotation_status = "none"
        deployment.rotation_target_id = None
        deployment.rotation_started_at = None
        deployment.rotation_attempt = 0
        deployment.draining_since = None
        deployment.failed_account_ids = []

        self._dirty = True
        self._index_deployment(deployment)
        self._refresh_account_deployment_ids(account)
        self.save_state()

        logger.info(f"Deployment {deployment_id} restarted: {notebook_url}")

        await self.websocket.broadcast({
            "event": "deployment_restarted",
            "deployment_id": deployment_id,
            "account_id": account.username,
            "notebook_url": notebook_url,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        return deployment

    def _note_persistent_health(self, deployment: DeploymentState) -> bool:
        """Reset restart backoff only after a sustained healthy running window.

        A successful ``kernels_push`` proves only that Kaggle accepted the upload,
        and a brief RUNNING state does not prove the workload stayed healthy. Track
        the first observed RUNNING time and clear the failure streak only after the
        deployment has remained RUNNING for the full stability window. Any non-
        running observation breaks that window, preserving crash-loop backoff.
        """
        if not getattr(deployment, "is_persistent", False):
            return False

        changed = False
        now = time.time()
        if deployment.notebook_status != "running":
            if getattr(deployment, "auto_restart_running_since", None) is not None:
                deployment.auto_restart_running_since = None
                self._dirty = True
                changed = True
            return changed

        running_since = getattr(deployment, "auto_restart_running_since", None)
        if running_since is None:
            deployment.auto_restart_running_since = now
            self._dirty = True
            return True

        if now - float(running_since) < PERSISTENT_RESTART_HEALTHY_WINDOW_SECONDS:
            return False

        if getattr(deployment, "auto_restart_failures", 0):
            deployment.auto_restart_failures = 0
            changed = True
        if getattr(deployment, "auto_restart_last_error", None):
            deployment.auto_restart_last_error = None
            changed = True
        if getattr(deployment, "auto_restart_next_at", None) is not None:
            deployment.auto_restart_next_at = None
            changed = True
        if changed:
            self._dirty = True
        return changed

    def _auto_restart_backoff_seconds(self, failures: int) -> float:
        """Exponential backoff between consecutive failed restart attempts."""
        try:
            base = float(getattr(
                self.runtime_settings,
                "persistent_restart_backoff_seconds",
                DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS,
            ))
        except (TypeError, ValueError):
            base = DEFAULT_PERSISTENT_RESTART_BACKOFF_SECONDS
        try:
            cap = float(getattr(
                self.runtime_settings,
                "persistent_restart_max_backoff_seconds",
                DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS,
            ))
        except (TypeError, ValueError):
            cap = DEFAULT_PERSISTENT_RESTART_MAX_BACKOFF_SECONDS
        base = max(base, 0.0)
        cap = max(cap, base)
        if base <= 0.0:
            return 0.0
        if failures <= 1:
            return min(base, cap)
        # Clamp the exponent: 2 ** 1000 would raise OverflowError on float().
        exponent = min(int(failures) - 1, 30)
        return min(base * (2 ** exponent), cap)

    def _is_rotation_managed(self, deployment: DeploymentState) -> bool:
        """True while the session-rotation coordinator owns this record.

        Rotation respawns and retires persistent sessions itself, so the
        auto-restart watchdog must never act on a record it owns — otherwise two
        concurrent respawns would race and duplicate the session.
        """
        if getattr(deployment, "rotation_managed", False):
            return True
        status = getattr(deployment, "rotation_status", "none")
        if status in ROTATION_ACTIVE_STATUSES:
            return True
        # The retired half of a completed rotation (its replacement took over)
        # must never be respawned.
        if status == ROTATION_RETIRED_STATUS and getattr(deployment, "rotation_target_id", None):
            return True
        # A replacement that some parent is still provisioning/validating is
        # rotation's responsibility, not the watchdog's.
        dep_id = deployment.deployment_id
        for other in self.deployments.values():
            if other is deployment:
                continue
            if getattr(other, "rotation_target_id", None) != dep_id:
                continue
            if getattr(other, "rotation_status", "none") in ROTATION_ACTIVE_STATUSES:
                return True
        return False

    def _is_watchdog_supervised(self, deployment: DeploymentState) -> bool:
        """True when the auto-restart watchdog is responsible for this record.

        These are the records that must never be aged out of the registry by the
        retention purge: they are persistent, the user has not stopped them, and
        rotation does not own them. Purging such a record would silently break
        the never-stay-down guarantee (the watchdog would have nothing to
        restart).
        """
        if not getattr(deployment, "is_persistent", False):
            return False
        if getattr(deployment, "user_stopped", False):
            return False
        # A record with no rebuildable workload definition can never be brought
        # back up, so it must not be exempted from retention either (otherwise it
        # would linger forever).
        if not self._can_rebuild_notebook(deployment):
            return False
        return not self._is_rotation_managed(deployment)

    def _should_auto_restart(self, deployment: DeploymentState, now: float) -> bool:
        """Whether the watchdog must bring this persistent deployment back up."""
        if not getattr(deployment, "is_persistent", False):
            return False
        # 1. The user stopped it from the UI: leave it down.
        if getattr(deployment, "user_stopped", False):
            return False
        dep_id = deployment.deployment_id
        # 2. It is being deleted, or a restart is already in flight.
        if dep_id in self._purging_deployment_ids or dep_id in self._restarting_deployment_ids:
            return False
        # 3. Only terminal states need repairing. This is the explicit eligible
        #    set: any non-active status (see PERSISTENT_AUTO_RESTART_ELIGIBLE_STATUSES)
        #    qualifies — including "completed"/"complete" — as long as the record
        #    still exists and the user has not stopped it.
        if not is_terminal_deployment_status(deployment.notebook_status):
            return False
        # 4. Rotation owns its own respawn/retire paths.
        if self._is_rotation_managed(deployment):
            return False
        # 5. Throttle / backoff window not yet elapsed.
        next_at = getattr(deployment, "auto_restart_next_at", None)
        if next_at is not None and now < float(next_at):
            return False
        # 6. Nothing to rebuild from (e.g. a record reconstructed from Kaggle).
        #    Keep it down (no spin/loop) but never silently: record an
        #    operator-visible reason and throttle the warning.
        if not self._can_rebuild_notebook(deployment):
            self._note_unrebuildable_terminal(deployment, now)
            return False
        return True

    def _note_unrebuildable_terminal(self, deployment: DeploymentState, now: float) -> None:
        """Record why an unrebuildable persistent record is *not* being restarted.

        A persistent deployment in a terminal state that has no rebuildable
        workload definition (e.g. a record recovered from Kaggle alone, or a
        rotation promotion cloned from placeholder metadata) can never be brought
        back. ``_should_auto_restart`` therefore keeps returning ``False`` for it
        — no spin/loop — but it must not abandon it silently. The existing
        ``auto_restart_last_error`` field is surfaced by the API/UI and carries
        the reason; ``auto_restart_next_at`` is pushed forward so the warning is
        throttled instead of emitted on every status cycle. The failure streak is
        deliberately NOT advanced: no restart was actually attempted.
        """
        reason = PERSISTENT_RESTART_UNREBUILDABLE_REASON
        changed = False
        if getattr(deployment, "auto_restart_last_error", None) != reason:
            deployment.auto_restart_last_error = reason
            changed = True
        backoff = self._auto_restart_backoff_seconds(1)
        next_at = now + max(backoff, 1.0)
        current_next = getattr(deployment, "auto_restart_next_at", None)
        if current_next is None or float(current_next) < next_at:
            deployment.auto_restart_next_at = next_at
            changed = True
        if changed:
            self._dirty = True
        logger.warning(
            f"[PERSISTENT_AUTORESTART] Deployment {deployment.deployment_id} "
            f"(account {deployment.account_id}) is {deployment.notebook_status!r} "
            f"but {reason}; not restarting."
        )

    async def _auto_restart_persistent_deployments(self) -> None:
        """Never-stay-down watchdog for persistent deployments.

        Runs once per status-loop pass. Every persistent deployment that reached
        a terminal state for any reason other than a user Stop or a deletion is
        restarted in place. Restarts are sequential (bounded Kaggle API pressure)
        and each deployment is throttled with exponential backoff on consecutive
        failures so a permanently broken account cannot spin.
        """
        if not getattr(self.runtime_settings, "persistent_auto_restart_enabled", True):
            return

        candidates = [
            d for d in list(self.deployments.values())
            if self._should_auto_restart(d, time.time())
        ]
        if not candidates:
            return

        # Deterministic, oldest-record-first order: a restart that has never been
        # attempted sorts first, then the least-recently-restarted. This keeps a
        # mass-failure recovery predictable (and avoids re-pushing in dict order).
        candidates.sort(
            key=lambda d: (
                d.auto_restart_last_at if d.auto_restart_last_at is not None else 0,
                d.created_at or 0,
            )
        )

        for deployment in candidates:
            dep_id = deployment.deployment_id
            if dep_id not in self.deployments or dep_id in self._restarting_deployment_ids:
                continue
            # Re-check: an earlier restart in this same pass may have changed state.
            if not self._should_auto_restart(deployment, time.time()):
                continue

            self._restarting_deployment_ids.add(dep_id)
            attempt_ts = time.time()
            deployment_account = self.accounts.get(deployment.account_id)
            # Every attempt counts toward the failure streak until the workload
            # remains RUNNING for the stability window. A successful upload or a
            # brief RUNNING observation must not erase crash-loop backoff.
            failures = int(deployment.auto_restart_failures or 0) + 1
            deployment.auto_restart_failures = failures
            backoff = self._auto_restart_backoff_seconds(failures)
            deployment.auto_restart_next_at = attempt_ts + max(backoff, 1.0)
            try:
                logger.warning(
                    f"[PERSISTENT_AUTORESTART] Deployment {dep_id} "
                    f"(account {deployment.account_id}) is "
                    f"{deployment.notebook_status!r}; restarting it in place "
                    f"(attempt {failures}, next attempt no sooner than {backoff:.0f}s)."
                )
                await self._restart_deployment_in_place(dep_id)
                if dep_id not in self.deployments:
                    # Deleted while the restart was in flight. The purge's own
                    # notebook delete may have raced our push, so make sure no
                    # untracked kernel is left running on Kaggle.
                    logger.warning(
                        f"[PERSISTENT_AUTORESTART] {dep_id} was deleted during its "
                        f"restart; cleaning up the freshly pushed kernel."
                    )
                    try:
                        await self.kaggle.stop_notebook(deployment, deployment_account)
                    except Exception as e:
                        logger.warning(
                            f"[PERSISTENT_AUTORESTART] Cleanup of untracked kernel for "
                            f"{dep_id} failed: {e}"
                        )
                    continue
                if getattr(deployment, "user_stopped", False):
                    # The user pressed Stop while the re-push was in flight: their
                    # intent wins. Tear the fresh run back down and leave the
                    # record down until an explicit restart/redeploy.
                    logger.info(
                        f"[PERSISTENT_AUTORESTART] {dep_id} was stopped by the user "
                        f"during its restart; honouring the stop."
                    )
                    deployment.auto_restart_failures = 0
                    deployment.auto_restart_next_at = None
                    try:
                        await self.delete_deployment(dep_id)
                    except Exception as e:
                        logger.warning(
                            f"[PERSISTENT_AUTORESTART] Failed to re-stop {dep_id} "
                            f"after a racing user stop: {e}"
                        )
                    continue
                deployment.auto_restart_count = int(deployment.auto_restart_count or 0) + 1
                deployment.auto_restart_last_at = attempt_ts
                deployment.auto_restart_last_error = None
                self._dirty = True
                self.save_state()
                await self.websocket.broadcast({
                    "event": "deployment_auto_restarted",
                    "deployment_id": dep_id,
                    "account_id": deployment.account_id,
                    "restart_count": deployment.auto_restart_count,
                    "failures": failures,
                    "retry_in_seconds": backoff,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            except asyncio.CancelledError:
                raise
            except Exception as e:
                deployment.auto_restart_last_error = str(
                    getattr(e, "detail", None) or e
                )
                self._dirty = True
                self.save_state()
                logger.error(
                    f"[PERSISTENT_AUTORESTART] Failed to restart {dep_id} "
                    f"(attempt {failures}, backoff {backoff:.0f}s): "
                    f"{deployment.auto_restart_last_error}"
                )
                await self.websocket.broadcast({
                    "event": "deployment_auto_restart_failed",
                    "deployment_id": dep_id,
                    "error": deployment.auto_restart_last_error,
                    "failures": failures,
                    "retry_in_seconds": backoff,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            finally:
                self._restarting_deployment_ids.discard(dep_id)

    # ------------------------------------------------------------------ #
    # Bulk deployment jobs (in-memory, survive browser refresh only)
    # ------------------------------------------------------------------ #

    def create_bulk_deployment_job(self, body: dict) -> dict:
        """Validate a bulk-deploy request and register a queued job.

        Returns the public job object (including ``job_id``). Raises HTTPException
        with a 400 for any invalid request. Validation is fully synchronous and
        strict: every field's *type* is checked before it is used, so a malformed
        nested option produces a clean 400 rather than a 500 (or a silently
        coerced ``bool("false") == True``). Workload validation reuses the exact
        same rules as the single-deploy path.
        """
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        raw_count = body.get("count")
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 1:
            raise HTTPException(
                status_code=400,
                detail="'count' must be a positive integer.",
            )
        if raw_count > MAX_BULK_DEPLOY_COUNT:
            raise HTTPException(
                status_code=400,
                detail=f"'count' must be at most {MAX_BULK_DEPLOY_COUNT}.",
            )

        raw_workload_type = body.get("workload_type")
        workload_type = WORKLOAD_TYPE_MODEL if raw_workload_type is None else raw_workload_type
        if not isinstance(workload_type, str) or workload_type not in VALID_WORKLOAD_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid workload_type '{workload_type}'. Must be one of: {sorted(VALID_WORKLOAD_TYPES)}",
            )

        # Validate the raw option types BEFORE any .get() on them. A non-dict
        # `config` must 400 (never AttributeError -> 500), so do this first.
        deploy_config = body.get("config")
        if deploy_config is not None and not isinstance(deploy_config, dict):
            raise HTTPException(
                status_code=400,
                detail="'config' must be a JSON object of worker/llama.cpp settings."
            )

        workload_spec = body.get("workload_spec")
        if workload_spec is not None and not isinstance(workload_spec, dict):
            raise HTTPException(
                status_code=400,
                detail="'workload_spec' must be a JSON object.",
            )

        # Boolean options must be actual JSON booleans when supplied. Accepting
        # truthy strings would turn "false" into True.
        for bool_key in ("enable_gpu", "keep_alive", "is_persistent", "is_public"):
            value = body.get(bool_key)
            if value is not None and not isinstance(value, bool):
                raise HTTPException(
                    status_code=400,
                    detail=f"'{bool_key}' must be a boolean.",
                )

        def _optional_string(container: dict, key: str, label: str) -> Optional[str]:
            value = container.get(key)
            if value is not None and not isinstance(value, str):
                raise HTTPException(status_code=400, detail=f"'{label}' must be a string or null.")
            return value

        def _number(value: Any, label: str, *, integer: bool = False) -> None:
            valid_type = isinstance(value, int) if integer else isinstance(value, (int, float))
            if isinstance(value, bool) or not valid_type or not math.isfinite(float(value)):
                expected = "an integer" if integer else "a finite number"
                raise HTTPException(status_code=400, detail=f"'{label}' must be {expected}.")

        def _validate_deployment_config(config: Optional[dict], label: str = "config") -> None:
            """Validate all documented DeploymentConfig fields before accepting a job."""
            if config is None:
                return
            if not isinstance(config, dict):
                raise HTTPException(status_code=400, detail=f"'{label}' must be a JSON object.")

            for key in ("enable_embeddings", "enable_jev"):
                if key in config and not isinstance(config[key], bool):
                    raise HTTPException(status_code=400, detail=f"'{label}.{key}' must be a boolean.")
            if config.get("enable_mtp") is not None and not isinstance(config["enable_mtp"], bool):
                raise HTTPException(status_code=400, detail=f"'{label}.enable_mtp' must be a boolean or null.")
            if config.get("spec_draft_n_max") is not None:
                _number(config["spec_draft_n_max"], f"{label}.spec_draft_n_max", integer=True)
            if config.get("mmproj_file") is not None and not isinstance(config["mmproj_file"], str):
                raise HTTPException(status_code=400, detail=f"'{label}.mmproj_file' must be a string or null.")

            gpu = config.get("gpu")
            if gpu is not None:
                if not isinstance(gpu, dict):
                    raise HTTPException(status_code=400, detail=f"'{label}.gpu' must be a JSON object.")
                if "split_mode" in gpu and gpu["split_mode"] not in ("none", "layer", "row"):
                    raise HTTPException(status_code=400, detail=f"'{label}.gpu.split_mode' is invalid.")
                tensor_split = gpu.get("tensor_split")
                if tensor_split is not None:
                    if not isinstance(tensor_split, list):
                        raise HTTPException(status_code=400, detail=f"'{label}.gpu.tensor_split' must be an array or null.")
                    for index, value in enumerate(tensor_split):
                        _number(value, f"{label}.gpu.tensor_split[{index}]")
                if "flash_attn" in gpu and not isinstance(gpu["flash_attn"], bool):
                    raise HTTPException(status_code=400, detail=f"'{label}.gpu.flash_attn' must be a boolean.")
                n_ctx = gpu.get("n_ctx")
                if n_ctx is not None and (
                    isinstance(n_ctx, bool) or not isinstance(n_ctx, (int, str))
                ):
                    raise HTTPException(status_code=400, detail=f"'{label}.gpu.n_ctx' must be an integer or string.")
                for key in ("n_batch", "n_ubatch", "n_threads", "n_gpu_layers", "parallel"):
                    if key in gpu:
                        _number(gpu[key], f"{label}.gpu.{key}", integer=True)
                for key in ("cache_type_k", "cache_type_v"):
                    if gpu.get(key) is not None and gpu[key] not in ("q8_0", "q4_0"):
                        raise HTTPException(status_code=400, detail=f"'{label}.gpu.{key}' is invalid.")

            vram = config.get("vram_management")
            if vram is not None:
                if not isinstance(vram, dict):
                    raise HTTPException(status_code=400, detail=f"'{label}.vram_management' must be a JSON object.")
                for key in ("headroom_fraction", "oom_shrink_factor"):
                    if key in vram:
                        _number(vram[key], f"{label}.vram_management.{key}")
                for key in ("min_n_ctx", "max_oom_retries", "max_auto_n_ctx"):
                    if key in vram:
                        _number(vram[key], f"{label}.vram_management.{key}", integer=True)

            generation = config.get("default_generation")
            if generation is not None:
                if not isinstance(generation, dict):
                    raise HTTPException(status_code=400, detail=f"'{label}.default_generation' must be a JSON object.")
                for key in ("temperature", "top_p"):
                    if key in generation:
                        _number(generation[key], f"{label}.default_generation.{key}")
                if generation.get("max_tokens") is not None:
                    _number(generation["max_tokens"], f"{label}.default_generation.max_tokens", integer=True)

        rotation_strategy = body.get("rotation_strategy")
        if rotation_strategy is not None:
            if not isinstance(rotation_strategy, str) or rotation_strategy not in VALID_ROTATION_STRATEGIES:
                raise HTTPException(
                    status_code=400,
                    detail=f"'rotation_strategy' must be one of: {sorted(VALID_ROTATION_STRATEGIES)}.",
                )

        rotation_threshold_minutes = body.get("rotation_threshold_minutes")
        if rotation_threshold_minutes is not None:
            if (
                isinstance(rotation_threshold_minutes, bool)
                or not isinstance(rotation_threshold_minutes, (int, float))
                or not math.isfinite(rotation_threshold_minutes)
                or rotation_threshold_minutes <= 0
                or rotation_threshold_minutes > MAX_ROTATION_THRESHOLD_MINUTES
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "'rotation_threshold_minutes' must be a finite number "
                        f"between 0 and {MAX_ROTATION_THRESHOLD_MINUTES} minutes."
                    ),
                )
            rotation_threshold_minutes = float(rotation_threshold_minutes)

        model_repo = _optional_string(body, "model_repo", "model_repo")
        model_file = _optional_string(body, "model_file", "model_file")
        model_name = _optional_string(body, "model_name", "model_name")
        explicit_mmproj = _optional_string(body, "mmproj_file", "mmproj_file")
        _validate_deployment_config(deploy_config)
        mmproj_file = explicit_mmproj or (deploy_config or {}).get("mmproj_file")

        # Workload-specific early validation (same rules as create_deployment).
        if workload_type == WORKLOAD_TYPE_MODEL:
            if workload_spec:
                spec_model_repo = _optional_string(workload_spec, "model_repo", "workload_spec.model_repo")
                spec_model_file = _optional_string(workload_spec, "model_file", "workload_spec.model_file")
                spec_model_name = _optional_string(workload_spec, "model_name", "workload_spec.model_name")
                spec_mmproj = _optional_string(workload_spec, "mmproj_file", "workload_spec.mmproj_file")
                model_repo = model_repo or spec_model_repo
                model_file = model_file or spec_model_file
                model_name = model_name or spec_model_name or model_file or "default-model"
                mmproj_file = mmproj_file or spec_mmproj
                deploy_config = deploy_config or workload_spec.get("config")
            if not model_repo or not model_file:
                raise HTTPException(
                    status_code=400,
                    detail="Missing required fields for model workload: model_repo, model_file"
                )
            self._require_llama_server_pin()
        elif workload_type == WORKLOAD_TYPE_SCRIPT:
            spec = workload_spec or {}
            script_src = spec.get("script_source") or spec.get("script")
            if not script_src:
                raise HTTPException(
                    status_code=400,
                    detail="Missing required field for python script workload: workload_spec.script_source"
                )
            validate_script_source(script_src)
        elif workload_type == WORKLOAD_TYPE_NOTEBOOK:
            spec = workload_spec or {}
            nb_raw = spec.get("notebook_json") or spec.get("notebook")
            if not nb_raw:
                raise HTTPException(
                    status_code=400,
                    detail="Missing required field for notebook workload: workload_spec.notebook_json"
                )
            validate_notebook_json(nb_raw)

        # A config sourced from workload_spec must itself be a mapping.
        if deploy_config is not None and not isinstance(deploy_config, dict):
            raise HTTPException(
                status_code=400,
                detail="'config' must be a JSON object of worker/llama.cpp settings."
            )
        _validate_deployment_config(deploy_config, "workload_spec.config" if body.get("config") is None else "config")

        job_id = f"bulk-{uuid.uuid4().hex}"
        now = time.time()
        job = {
            "job_id": job_id,
            "status": JOB_STATUS_QUEUED,
            "requested": raw_count,
            "created": 0,
            "failed": 0,
            "created_deployment_ids": [],
            "failures": [],
            "shortfall": 0,
            "shortfall_reason": None,
            "error": None,
            "workload_type": workload_type,
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            # Internal launch state — never serialized through get_deployment_job.
            "_payload": {
                "count": raw_count,
                "workload_type": workload_type,
                "workload_spec": workload_spec,
                "model_repo": model_repo,
                "model_file": model_file,
                "model_name": model_name,
                "mmproj_file": mmproj_file,
                "config": deploy_config,
                "enable_gpu": body.get("enable_gpu"),
                "keep_alive": body.get("keep_alive"),
                "is_persistent": body.get("is_persistent"),
                "is_public": body.get("is_public"),
                "rotation_strategy": rotation_strategy,
                "rotation_threshold_minutes": rotation_threshold_minutes,
            },
            "_excluded_accounts": set(),
        }
        self._prune_terminal_jobs()
        self.deployment_jobs[job_id] = job
        return self.get_deployment_job(job_id)

    def _prune_terminal_jobs(self) -> None:
        """Bound the in-memory job store by evicting the oldest terminal jobs.

        Only terminal jobs are eligible; queued/running jobs are never pruned
        (their ``_payload``/``_excluded_accounts`` must stay live until they
        finish). Keeps at most ``MAX_RETAINED_BULK_JOBS`` entries.
        """
        if len(self.deployment_jobs) < MAX_RETAINED_BULK_JOBS:
            return
        terminal = [
            (jid, job) for jid, job in self.deployment_jobs.items()
            if job.get("status") in TERMINAL_BULK_JOB_STATUSES
        ]
        # Oldest first (finished_at, then created_at, then job_id) — evict in
        # insertion order for jobs that never recorded a finish time.
        terminal.sort(
            key=lambda item: (
                item[1].get("finished_at") or item[1].get("created_at") or 0.0,
                item[0],
            )
        )
        overflow = len(self.deployment_jobs) - MAX_RETAINED_BULK_JOBS + 1
        for jid, _job in terminal[:overflow]:
            self.deployment_jobs.pop(jid, None)

    def get_deployment_job(self, job_id: str) -> Optional[dict]:
        """Return the public (stable, JSON-safe) view of a bulk job, or None."""
        job = self.deployment_jobs.get(job_id)
        if job is None:
            return None
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "requested": job["requested"],
            "created": job["created"],
            "failed": job["failed"],
            "created_deployment_ids": list(job["created_deployment_ids"]),
            "failures": [dict(f) for f in job["failures"]],
            "shortfall": job["shortfall"],
            "shortfall_reason": job["shortfall_reason"],
            "error": job["error"],
            "workload_type": job["workload_type"],
            "created_at": job["created_at"],
            "started_at": job["started_at"],
            "finished_at": job["finished_at"],
        }

    def _bulk_candidate_accounts(self, excluded: Set[str]) -> List[AccountState]:
        """Eligible candidate accounts for one bulk assignment, in exact order.

        Eligibility (only): enabled, has a kaggle_api_token, not previously
        failed in this job, and has capacity. Quota is NEVER an eligibility
        filter — it is only a *sort* key.
        """
        candidates = [
            acc for acc in self.accounts.values()
            if acc.username not in excluded
            and getattr(acc, "enabled", True)
            and acc.kaggle_api_token
            and self.account_has_capacity(acc.username)
        ]
        # Primary: remaining GPU quota desc; secondary: fewest active
        # deployments; tertiary: username asc (fully deterministic).
        candidates.sort(
            key=lambda a: (
                -int(a.gpu_quota_remaining_seconds or 0),
                len(self.active_deployments_for_account(a.username)),
                a.username,
            )
        )
        return candidates

    @staticmethod
    def _apply_bulk_payload(job: dict) -> dict:
        """Split an internal job payload into ``create_deployment`` kwargs."""
        payload = job["_payload"]
        kwargs: Dict[str, Any] = {
            "workload_type": payload["workload_type"],
            "workload_spec": payload["workload_spec"],
            "model_repo": payload["model_repo"],
            "model_file": payload["model_file"],
            "model_name": payload["model_name"],
            "mmproj_file": payload["mmproj_file"],
            "config": payload["config"],
        }
        for key in ("enable_gpu", "keep_alive", "is_persistent", "is_public"):
            value = payload.get(key)
            if value is not None:
                kwargs[key] = bool(value)
        rotation_strategy = payload.get("rotation_strategy")
        if rotation_strategy:
            kwargs["rotation_strategy"] = rotation_strategy
        rotation_threshold_minutes = payload.get("rotation_threshold_minutes")
        if rotation_threshold_minutes is not None:
            kwargs["rotation_threshold_minutes"] = float(rotation_threshold_minutes)
        return kwargs

    async def _bulk_broadcast(self, message: dict) -> None:
        """Broadcast a bulk-job event, never letting a send failure escape.

        A WebSocket broadcast error must not be able to undo a job's terminal
        state, so it is logged and swallowed here.
        """
        try:
            await self.websocket.broadcast(message)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"Bulk job broadcast failed (ignored): {e}")

    @staticmethod
    def _finalize_bulk_job(job: dict, *, exclude_internal: bool) -> None:
        """Mark a bulk job terminal, compute its shortfall, and drop internals.

        Idempotent: a status already terminal (set by a systemic/cancelled
        handler) is preserved, while ``shortfall``/``finished_at`` are always
        (re)computed so any escaping exception still leaves a coherent terminal
        job. When ``exclude_internal`` is set, the internal ``_payload`` and
        ``_excluded_accounts`` are removed so no request payload is retained
        once the job can no longer make progress.
        """
        requested = job.get("requested", 0) or 0
        created = job.get("created", 0) or 0
        if job.get("status") not in TERMINAL_BULK_JOB_STATUSES:
            if created >= requested:
                job["status"] = JOB_STATUS_COMPLETED
            elif created > 0:
                job["status"] = JOB_STATUS_PARTIALLY_COMPLETED
            else:
                job["status"] = JOB_STATUS_FAILED

        shortfall = max(0, requested - created)
        job["shortfall"] = shortfall
        if shortfall == 0:
            job["shortfall_reason"] = None
        elif job.get("shortfall_reason") is None:
            # Remaining shortfall with no fault recorded means candidates /
            # capacity were exhausted (quota is never a shortfall reason).
            job["shortfall_reason"] = BULK_SHORTFALL_REASON
        job["finished_at"] = time.time()

        if exclude_internal:
            job.pop("_payload", None)
            job.pop("_excluded_accounts", None)

    def _bulk_finished_event(self, job_id: str, job: dict) -> dict:
        return {
            "event": "bulk_deployment_finished",
            "job_id": job_id,
            "status": job["status"],
            "created": job["created"],
            "requested": job["requested"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    async def _run_bulk_deployment_loop(
        self, job_id: str, job: dict, requested: int, excluded: Set[str]
    ) -> None:
        """Drive one bulk job's assignment loop, recomputing candidates each pass.

        Raises ``_SystemicBulkError`` for orchestrator-wide faults and lets
        ``asyncio.CancelledError`` propagate; every account-scoped failure is
        recorded and the loop continues.
        """
        # Accounts that lost a concurrent capacity race. Tracked separately from
        # ``excluded`` (which means "failed this job") so a lost race neither
        # increments ``failed`` nor appends a failure entry. Such an account is
        # NOT excluded permanently: once the remaining candidates run out it is
        # reconsidered (the slot may have been released), but only for a bounded
        # number of passes so a permanently-full account cannot spin forever.
        capacity_blocked: Set[str] = set()
        reconsider_rounds = 0

        while job["created"] < requested:
            candidates = [
                acc for acc in self._bulk_candidate_accounts(excluded)
                if acc.username not in capacity_blocked
            ]
            if (
                not candidates
                and capacity_blocked
                and reconsider_rounds < MAX_CAPACITY_RECONSIDERATION_ROUNDS
            ):
                # All remaining candidates are capacity-deferred. Start one more
                # reconsideration round: a slot that was temporarily reserved and
                # then released becomes usable again. Bounded so a permanently
                # full account yields a capacity shortfall instead of looping.
                reconsider_rounds += 1
                capacity_blocked.clear()
                candidates = self._bulk_candidate_accounts(excluded)
            if not candidates:
                break

            account = candidates[0]
            try:
                kwargs = self._apply_bulk_payload(job)
                deployment = await self.create_deployment(account_id=account.username, **kwargs)
            except CapacityUnavailableError:
                # Capacity was consumed by a concurrent create between the
                # candidate check and the reservation. Not an account error:
                # defer the account and recompute candidates.
                capacity_blocked.add(account.username)
                logger.info(
                    f"[BULK:{job_id}] Capacity on account {account.username} was consumed "
                    f"concurrently; deferring it for reconsideration after other candidates."
                )
                continue
            except AccountDeploymentError as e:
                excluded.add(account.username)
                job["failed"] += 1
                job["failures"].append({
                    "account_id": account.username,
                    "error": str(getattr(e, "detail", e)),
                })
                logger.warning(
                    f"[BULK:{job_id}] Deployment on account {account.username} failed "
                    f"(account-scoped): {getattr(e, 'detail', e)}; excluding account and continuing."
                )
                continue
            except HTTPException as e:
                if getattr(e, "status_code", 500) >= 500:
                    raise _SystemicBulkError(
                        f"Systemic failure deploying on account '{account.username}': "
                        f"{getattr(e, 'detail', e)}"
                    )
                excluded.add(account.username)
                job["failed"] += 1
                job["failures"].append({
                    "account_id": account.username,
                    "error": str(getattr(e, "detail", e)),
                })
                logger.warning(
                    f"[BULK:{job_id}] Deployment on account {account.username} failed "
                    f"(non-systemic <500): {getattr(e, 'detail', e)}; excluding account and continuing."
                )
                continue
            except _SystemicBulkError:
                raise
            except Exception as e:
                raise _SystemicBulkError(
                    f"Systemic failure deploying on account '{account.username}': {e}"
                ) from e

            job["created"] += 1
            job["created_deployment_ids"].append(deployment.deployment_id)
            await self._bulk_broadcast({
                "event": "bulk_deployment_progress",
                "job_id": job_id,
                "created": job["created"],
                "requested": requested,
                "account_id": account.username,
                "deployment_id": deployment.deployment_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    async def run_bulk_deployment_job(self, job_id: str) -> None:
        """Background worker: assign one deployment per iteration, recomputing
        candidate order each time.

        Failure taxonomy:
        - ``AccountDeploymentError`` (an account-scoped Kaggle upload failure,
          still an HTTP 500 for the single route): recorded, account excluded,
          job continues.
        - ``CapacityUnavailableError`` (a concurrent create consumed the slot):
          not a failure; the account is deferred and reconsidered after the
          other candidates, for a bounded number of rounds.
        - Other ``HTTPException`` < 500: a per-account failure; recorded and the
          job continues.
        - ``HTTPException`` >= 500 or any other exception: systemic; the job
          stops and is marked failed.

        The entire lifecycle is wrapped so *every* escaping exception guarantees
        a terminal status with ``error`` populated, ``finished_at`` set, the
        shortfall computed, internal launch state dropped, and a final broadcast
        attempted (a broadcast failure can never undo the terminal state).
        """
        job = self.deployment_jobs.get(job_id)
        if job is None:
            return

        job["status"] = JOB_STATUS_RUNNING
        job["started_at"] = time.time()
        requested = job["requested"]
        excluded: Set[str] = job["_excluded_accounts"]

        try:
            await self._run_bulk_deployment_loop(job_id, job, requested, excluded)
        except _SystemicBulkError as e:
            job["status"] = JOB_STATUS_FAILED
            job["error"] = str(e)
            # Truthful systemic reason; never the capacity reason.
            job["shortfall_reason"] = BULK_SYSTEMIC_SHORTFALL_REASON
            logger.error(f"[BULK:{job_id}] Failed (systemic): {e}")
        except asyncio.CancelledError:
            # Shutdown / task cancellation: the job never finished. The schema
            # has no 'cancelled' status, so record a terminal FAILED state
            # (never falsely 'completed'); the finally below finalises it and
            # re-raises for cooperative cancellation.
            job["status"] = JOB_STATUS_FAILED
            if not job.get("error"):
                job["error"] = "Bulk deployment job was cancelled before completion."
            job["shortfall_reason"] = BULK_SYSTEMIC_SHORTFALL_REASON
            logger.warning(f"[BULK:{job_id}] Cancelled before completion.")
            raise
        except Exception as e:
            job["status"] = JOB_STATUS_FAILED
            job["error"] = str(e) or repr(e)
            job["shortfall_reason"] = BULK_SYSTEMIC_SHORTFALL_REASON
            logger.exception(f"[BULK:{job_id}] Unexpected failure: {e}")
        finally:
            # Guarantees a terminal, pollable job even if the loop/error handler
            # above raised for any reason.
            try:
                self._finalize_bulk_job(job, exclude_internal=True)
            except Exception as fe:  # pragma: no cover - defensive
                logger.error(f"[BULK:{job_id}] Finalization error (ignored): {fe}")
            try:
                logger.info(
                    f"[BULK:{job_id}] Finished status={job.get('status')} "
                    f"created={job.get('created')}/{requested} failed={job.get('failed')} "
                    f"shortfall={job.get('shortfall')}"
                )
            except Exception:  # pragma: no cover - defensive
                pass
            # Attempted last so a failing broadcast (or cancellation mid-send)
            # cannot undo the terminal state written above.
            await self._bulk_broadcast(self._bulk_finished_event(job_id, job))

    async def bulk_delete_deployments(self, deployment_ids: List[str]) -> dict:
        """Delete multiple deployments, reporting per-id outcomes.

        Contract:
        - Valid ids are normalized (stripped) and de-duplicated, preserving
          first-occurrence order; a duplicate produces no second result.
        - Invalid (non-string/empty) entries are reported with status
          ``invalid`` (and count toward ``failed``).
        - ``requested`` equals the number of reported/distinct operations, so it
          reconciles exactly with ``deleted + failed + not_found`` (a duplicate
          never inflates it).
        - A failing purge never rolls back already-succeeded deletions.
        """
        results: List[dict] = []
        seen: Set[str] = set()
        deleted = 0
        failed = 0
        not_found = 0

        for raw_id in deployment_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, str) or not raw_id.strip():
                failed += 1
                results.append({
                    "deployment_id": raw_id if isinstance(raw_id, str) else str(raw_id),
                    "status": "invalid",
                    "error": "Invalid deployment id",
                })
                continue

            deployment_id = raw_id.strip()
            if deployment_id in seen:
                # Dedupe preserving first occurrence; do not double count and
                # emit no second result.
                continue
            seen.add(deployment_id)

            if deployment_id not in self.deployments:
                not_found += 1
                results.append({
                    "deployment_id": deployment_id,
                    "status": "not_found",
                    "error": "Deployment not found",
                })
                continue

            try:
                await self.purge_deployment(deployment_id)
                deleted += 1
                results.append({
                    "deployment_id": deployment_id,
                    "status": "deleted",
                    "error": None,
                })
            except Exception as e:
                failed += 1
                results.append({
                    "deployment_id": deployment_id,
                    "status": "failed",
                    "error": str(e),
                })

        return {
            "requested": len(results),
            "deleted": deleted,
            "failed": failed,
            "not_found": not_found,
            "results": results,
        }

    # ------------------------------------------------------------------ #
    # Bulk redeploy (existing deployments -> new deployments)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _redeploy_kwargs(dep: DeploymentState, overrides: Optional[dict]) -> dict:
        """Build ``create_deployment`` kwargs from an existing deployment.

        ``config`` and ``workload_spec`` are deep-copied so the original
        deployment is never mutated (neither by the redeploy itself nor by
        ``create_deployment``'s in-place normalization). Source overrides are
        applied per workload type:

        - ``script_source`` / ``script_entrypoint`` for script deployments;
        - ``notebook_json`` / ``notebook_filename`` for notebook deployments.

        ``model_name`` (and, for model deployments, repo/file/mmproj/config) are
        carried over from the original so the new deployment matches it.
        """
        overrides = overrides or {}
        workload_type = getattr(dep, "workload_type", WORKLOAD_TYPE_MODEL) or WORKLOAD_TYPE_MODEL

        workload_spec = copy.deepcopy(dep.workload_spec) if dep.workload_spec is not None else None

        if workload_type == WORKLOAD_TYPE_SCRIPT:
            if workload_spec is None:
                workload_spec = {}
            if overrides.get("script_source") is not None:
                workload_spec["script_source"] = overrides["script_source"]
            if overrides.get("script_entrypoint") is not None:
                workload_spec["entrypoint"] = overrides["script_entrypoint"]
        elif workload_type == WORKLOAD_TYPE_NOTEBOOK:
            if workload_spec is None:
                workload_spec = {}
            if overrides.get("notebook_json") is not None:
                workload_spec["notebook_json"] = copy.deepcopy(overrides["notebook_json"])
            if overrides.get("notebook_filename") is not None:
                workload_spec["filename"] = overrides["notebook_filename"]

        return {
            "workload_type": workload_type,
            "workload_spec": workload_spec,
            "model_repo": dep.model_repo,
            "model_file": dep.model_file,
            "model_name": dep.model_name,
            "mmproj_file": dep.mmproj_file,
            "config": copy.deepcopy(dep.config) if dep.config is not None else None,
            "enable_gpu": getattr(dep, "enable_gpu", True),
            "keep_alive": getattr(dep, "keep_alive", False),
            "is_persistent": getattr(dep, "is_persistent", False),
            "is_public": getattr(dep, "is_public", True),
            "rotation_strategy": getattr(dep, "rotation_strategy", ROTATION_STRATEGY_DRAIN),
            "rotation_threshold_minutes": getattr(
                dep, "rotation_threshold_minutes", DEFAULT_ROTATION_THRESHOLD_MINUTES
            ),
        }

    async def bulk_redeploy_deployments(
        self, deployment_ids: List[str], overrides: Optional[dict] = None
    ) -> dict:
        """Create a new deployment for each existing deployment id.

        Contract:
        - ids are de-duplicated preserving first-occurrence order; a duplicate
          produces no second result.
        - An unknown id is reported with status ``not_found``.
        - Each known id copies the original's workload settings (deep-copied
          mutable values) and may override the notebook/script source via
          ``overrides``.
        - The target account prefers the original, then falls back to the first
          candidate account with capacity, then back to the original so
          ``create_deployment`` raises ``CapacityUnavailableError``.
        - A failure for one id (capacity/HTTP/any exception) is recorded and the
          batch continues; it never aborts the whole request.
        """
        overrides = overrides or {}
        results: List[dict] = []
        seen: Set[str] = set()
        created = 0
        failed = 0
        not_found = 0

        for raw_id in deployment_ids:
            deployment_id = raw_id.strip() if isinstance(raw_id, str) else raw_id

            if deployment_id in seen:
                # Dedupe preserving first occurrence; emit no second result.
                continue
            seen.add(deployment_id)

            dep = self.deployments.get(deployment_id) if isinstance(deployment_id, str) else None
            if dep is None:
                not_found += 1
                results.append({"deployment_id": deployment_id, "status": "not_found"})
                continue

            kwargs = self._redeploy_kwargs(dep, overrides)

            # Prefer the original account when it still has a free slot;
            # otherwise use the first candidate with capacity, falling back to
            # the original so create_deployment surfaces the capacity error.
            account_id = dep.account_id
            if not self.account_has_capacity(account_id):
                candidates = self._bulk_candidate_accounts(set())
                account_id = candidates[0].username if candidates else dep.account_id

            try:
                new_dep = await self.create_deployment(account_id=account_id, **kwargs)
            except Exception as e:
                failed += 1
                detail = getattr(e, "detail", None)
                results.append({
                    "deployment_id": deployment_id,
                    "status": "failed",
                    "error": detail if detail is not None else str(e),
                })
                continue

            created += 1
            results.append({
                "deployment_id": deployment_id,
                "status": "created",
                "account_id": new_dep.account_id,
                "new_deployment_id": new_dep.deployment_id,
            })

        return {
            "requested": len(deployment_ids),
            "created": created,
            "failed": failed,
            "not_found": not_found,
            "results": results,
        }

    # ------------------------------------------------------------------ #
    # Notebook download
    # ------------------------------------------------------------------ #

    @staticmethod
    def _sanitize_notebook_filename(name: str) -> str:
        """Turn an arbitrary model_name/deployment_id into a safe .ipynb filename."""
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip())
        cleaned = cleaned.strip("._-")
        if not cleaned:
            return "notebook.ipynb"
        if cleaned.lower().endswith(".ipynb"):
            return cleaned
        return f"{cleaned}.ipynb"

    def get_notebook_download(self, deployment: DeploymentState) -> Tuple[str, bytes]:
        """Return ``(filename, notebook_json_bytes)`` for a deployment's notebook.

        Resolution order:
          1. The exact on-disk notebook written during the Kaggle upload — this
             is byte-for-byte what was deployed.
          2. Regenerate via the current generator/config, which applies the same
             deploy transform (injected env / requirements / keep-alive cells)
             as a fresh deployment.
          3. The raw ``workload_spec`` notebook as a last-resort recovery only
             (used when regeneration is unavailable or fails). This is the
             *pre-transform* source and omits the orchestrator-injected cells,
             so it is not the deployed form.

        Raises HTTPException(404) only when all three sources fail.
        """
        deployment_id = deployment.deployment_id
        filename = self._sanitize_notebook_filename(deployment.model_name or deployment_id)
        candidates = []
        if deployment.notebook_id:
            candidates.append(str(deployment.notebook_id))
        candidates.append(f"{NOTEBOOK_SLUG_PREFIX}{deployment_id}")

        base = Path(getattr(self, "kernels_workdir", KERNELS_WORKDIR))
        for slug in candidates:
            path = base / deployment_id / f"{slug}.ipynb"
            try:
                if path.is_file():
                    with open(path, "rb") as f:
                        return filename, f.read()
            except OSError as e:
                logger.warning(f"Failed to read on-disk notebook {path}: {e}")

        # Preferred fallback: regenerate the deployed-form notebook.
        try:
            if self.generator is not None and self.config is not None:
                notebook_json = self.generator.generate(deployment, self.config)
                payload = json.dumps(notebook_json, indent=1).encode("utf-8")
                return filename, payload
        except Exception as e:
            logger.error(
                f"Notebook regeneration failed for deployment {deployment_id}: {e}; "
                f"falling back to the raw workload_spec notebook."
            )

        # Last-resort recovery: the raw (pre-transform) workload_spec notebook.
        spec = getattr(deployment, "workload_spec", None)
        if isinstance(spec, dict):
            nb_raw = spec.get("notebook_json") or spec.get("notebook")
            if nb_raw:
                try:
                    if isinstance(nb_raw, str):
                        parsed = json.loads(nb_raw)
                    else:
                        parsed = nb_raw
                    payload = json.dumps(parsed, indent=1).encode("utf-8")
                    return filename, payload
                except Exception as e:
                    logger.warning(f"Failed to use workload_spec notebook for {deployment_id}: {e}")

        raise HTTPException(status_code=404, detail="Notebook file is not available for this deployment")

    async def get_notebook_download_async(self, deployment: DeploymentState) -> Tuple[str, bytes]:
        """Like :meth:`get_notebook_download`, but prefers the *executed* notebook.

        For a terminal deployment (completed/errored/stopped/cancelled) the user
        wants to see what the run produced, so the authentic executed notebook
        (every original cell/output preserved, plus one diagnostic cell carrying
        the complete raw Kaggle run log) is fetched from Kaggle first. Any
        failure to obtain it (missing account/token, permission denied, no
        artifact, malformed notebook, timeout, or a stale/mismatched run) warns
        clearly and falls back to the local source/regenerated notebook, so the
        endpoint contract is unchanged.

        A successful fetch is returned even when only the run log was missing —
        ``download_notebook_output`` appends an explicit log-unavailable note in
        that case instead of pretending the notebook is logless.
        """
        if is_terminal_deployment_status(deployment.notebook_status):
            account = self.accounts.get(deployment.account_id)
            payload: Optional[bytes] = None
            try:
                payload = await self.kaggle.download_notebook_output(deployment, account)
            except Exception as e:
                # ``download_notebook_output`` already swallows expected failures;
                # this guards against anything unforeseen so the download never
                # 500s when the local source is still available.
                logger.warning(
                    f"Kaggle notebook output fetch failed for deployment "
                    f"{deployment.deployment_id}: {e}; falling back to local notebook."
                )
            if payload:
                filename = self._sanitize_notebook_filename(
                    deployment.model_name or deployment.deployment_id
                )
                return filename, payload
            logger.warning(
                f"Kaggle executed notebook unavailable for terminal deployment "
                f"{deployment.deployment_id} (status={deployment.notebook_status!r}); "
                f"serving the local source/regenerated notebook instead."
            )

        return self.get_notebook_download(deployment)
