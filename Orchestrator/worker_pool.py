"""
worker_pool.py

Worker pool management, orchestration engine, and lifecycle loops for Kaggle workers:
- WebSocketManager: Client tracking and event broadcast.
- Orchestrator: Main orchestration service managing accounts, deployments, background reconciliation, quota refresh, and auto-failover loops.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set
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
        SESSIONS_ENV_VAR,
        _deployment_id_from_slug,
        _load_source_file,
        _normalize_status,
        load_orchestrator_config,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        VALID_WORKLOAD_TYPES,
        ROTATION_STRATEGY_DRAIN,
        DEFAULT_ROTATION_THRESHOLD_MINUTES,
        DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT,
        TERMINAL_DEPLOYMENT_STATUSES,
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
    from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager
    from Orchestrator.state import RedisStore, StateManager
    from Orchestrator.rotation import SessionLifetimeCalculator, SessionRotationCoordinator
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        OrchestratorRuntimeSettings,
        NOTEBOOK_SLUG_PREFIX,
        SESSIONS_ENV_VAR,
        _deployment_id_from_slug,
        _load_source_file,
        _normalize_status,
        load_orchestrator_config,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        VALID_WORKLOAD_TYPES,
        ROTATION_STRATEGY_DRAIN,
        DEFAULT_ROTATION_THRESHOLD_MINUTES,
        DEFAULT_MAX_DEPLOYMENTS_PER_ACCOUNT,
        TERMINAL_DEPLOYMENT_STATUSES,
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
    from kaggle_auth import KaggleService, KaggleSessionManager  # type: ignore
    from state import RedisStore, StateManager  # type: ignore
    from rotation import SessionLifetimeCalculator, SessionRotationCoordinator  # type: ignore

logger = logging.getLogger(__name__)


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
        disconnected = set()
        for client in self.clients:
            try:
                await client.send_json(message)
            except Exception as e:
                logger.warning(f"Failed to send to client: {e}")
                disconnected.add(client)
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
        self.websocket = WebSocketManager()
        self.state = StateManager()
        self.sessions = KaggleSessionManager()
        self.kaggle = KaggleService(session_manager=self.sessions)
        self.hf = HuggingFaceService()
        self.generator: Optional[NotebookGenerator] = None
        self.rotation_coordinator: SessionRotationCoordinator = SessionRotationCoordinator()
        self.background_tasks: List[asyncio.Task] = []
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

    def _get_capacity_lock(self) -> asyncio.Lock:
        if self._capacity_lock is None:
            self._capacity_lock = asyncio.Lock()
        return self._capacity_lock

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

        Derived from the authoritative deployments registry, not from the
        single-value ``account.deployment`` field, so multiple concurrent
        deployments are handled correctly. Deployments in
        ``exclude_deployment_ids`` (e.g. one being drained during rotation) are
        omitted.
        """
        excluded = exclude_deployment_ids or set()
        result = []
        for dep in self.deployments.values():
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

    def save_state(self):
        """Helper to save orchestrator state including accounts, deployments, and runtime settings."""
        # Keep per-account active_deployment_ids derived from the registry so
        # persisted compatibility fields never drift from the source of truth.
        self._refresh_all_account_deployment_ids()
        self.state.save(
            self.accounts,
            self.deployments,
            settings={
                "scheduled_auto_kill_enabled": self.scheduled_auto_kill_enabled,
                "scheduled_auto_kill_time": self.scheduled_auto_kill_time,
                "runtime_settings": asdict(self.runtime_settings),
            }
        )
        # Also persist deployments and settings to Redis if available.
        # Completed-record history must outlive the base Redis TTL when the
        # configured retention window is longer, or an orchestrator restart
        # could lose a still-retained record. Give records a TTL that covers
        # the retention window (plus a margin).
        if self.sessions.redis and self.sessions.redis.available:
            deployment_ttl = None
            try:
                retention_days = float(
                    getattr(self.runtime_settings, "completed_deployment_retention_days", 0) or 0
                )
            except (TypeError, ValueError):
                retention_days = 0.0
            if retention_days > 0:
                deployment_ttl = int((retention_days + 1) * 86400)
            for dep_id, deployment in self.deployments.items():
                try:
                    self.sessions.redis.save_deployment(
                        dep_id, asdict(deployment), ttl=deployment_ttl
                    )
                except Exception as e:
                    logger.warning(f"Failed to save deployment {dep_id} to Redis: {e}")
            try:
                self.sessions.redis.set_json(
                    "orchestrator:config:settings",
                    asdict(self.runtime_settings),
                    ttl=None
                )
            except Exception as e:
                logger.warning(f"Failed to save runtime settings to Redis: {e}")

    async def add_account(self, account_data: dict) -> AccountState:
        """Add a new account to the manager and save."""
        new_acc = self.account_repo.add_account(account_data, self.accounts)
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
        self.save_state()
        await self.websocket.broadcast({
            "event": "account_updated",
            "account": account_to_safe_dict(updated_acc),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return updated_acc

    async def delete_account(self, account_id: str) -> bool:
        """Delete account from manager and save."""
        res = self.account_repo.delete_account(account_id, self.accounts, self.deployments)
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
                "redis_available": bool(self.sessions.redis and self.sessions.redis.available),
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
        if "scheduled_auto_kill_enabled" in flat_updates:
            self.scheduled_auto_kill_enabled = self.runtime_settings.scheduled_auto_kill_enabled
        if "scheduled_auto_kill_time" in flat_updates:
            self.scheduled_auto_kill_time = self.runtime_settings.scheduled_auto_kill_time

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
        if self.sessions.redis is None:
            return
        restored = 0
        for account in self.accounts.values():
            quota = self.sessions.redis.load_quota(account.username)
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
            self.sessions.redis = RedisStore(self.config.redis_url)
            self.account_repo = AccountRepository(self.sessions.redis)
            if self.sessions.redis.available:
                logger.info("Redis persistence enabled for Kaggle sessions, quotas, and accounts.")
            else:
                logger.info(
                    "No usable redis_url configured (or Redis offline); running with in-memory / local state persistence."
                )

            # 2. Load saved state from local disk
            logger.info("Loading saved state...")
            accounts, deployments, settings = self.state.load()
            self.deployments = deployments

            # 3. Initialize runtime settings (Redis -> local state -> config defaults)
            persisted_runtime_settings = None
            if self.sessions.redis and self.sessions.redis.available:
                try:
                    persisted_runtime_settings = self.sessions.redis.get_json("orchestrator:config:settings")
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

            redis_loaded = self.sessions.load_sessions_from_redis(set(self.accounts.keys()))
            missing = set(self.accounts.keys()) - redis_loaded
            if missing:
                fallback_loaded = self.sessions.load_fallback_for_missing(missing)
                missing = missing - fallback_loaded

            if missing:
                logger.warning(
                    f"{len(missing)} account(s) have no cached session: {sorted(missing)}. "
                    f"Session login in orchestrator is disabled; seed sessions into Redis "
                    f"via generate_kaggle_sessions_env.py (or add them through the GUI)."
                )
                for missing_acc in missing:
                    self.sessions._mark_expired(missing_acc, "No cached session found on startup")
            else:
                logger.info(
                    f"All {len(self.accounts)} account session(s) restored from storage/fallback; "
                    f"no startup login needed."
                )

            self._load_quotas_from_redis()

            if self.sessions.redis and self.sessions.redis.available:
                redis_deployments = self.sessions.redis.load_all_deployments()
                if redis_deployments:
                    for dep_id, dep_data in redis_deployments.items():
                        try:
                            if "notebook_status" in dep_data:
                                dep_data["notebook_status"] = _normalize_status(dep_data["notebook_status"])
                            deployment = DeploymentState(**dep_data)
                            self.deployments[dep_id] = deployment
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
        """Cleanup on process shutdown (closes background tasks, sessions, Redis)."""
        for task in self.background_tasks:
            if not task.done():
                task.cancel()
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        try:
            self.sessions.close()
        except Exception as e:
            logger.warning(f"Error during KaggleSessionManager shutdown: {e}")
        try:
            if self.sessions.redis is not None:
                self.sessions.redis.close()
        except Exception as e:
            logger.warning(f"Error during RedisStore shutdown: {e}")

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
            logger.error(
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
            try:
                notebook_url = f"https://www.kaggle.com/code/{account.username}/{slug}"
                kaggle_last_run = nb.get("last_run_time")
                existing = self.deployments.get(deployment_id)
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
                    worker_id=account.username,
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
                    logger.info(
                        f"Reconciliation: finished notebook {slug!r} on "
                        f"{account.username} is past retention "
                        f"({retention_days}d); not recreating record."
                    )
                    matched_ids.discard(deployment_id)
                    continue

                if existing:
                    existing.notebook_id = slug
                    existing.notebook_url = notebook_url
                    existing.notebook_status = live_status
                    existing.account_id = account.username
                    existing.worker_id = existing.worker_id or account.username
                    existing.last_status_check = time.time()
                    if kaggle_last_run is not None:
                        existing.started_at = kaggle_last_run
                    deployment = existing
                else:
                    logger.info(
                        f"Reconciliation: discovered orchestrator notebook {slug!r} on "
                        f"{account.username} missing from local state; reconstructing "
                        f"deployment {deployment_id}."
                    )
                    deployment = DeploymentState(
                        deployment_id=deployment_id,
                        account_id=account.username,
                        model_name="unknown",
                        model_repo="unknown",
                        model_file="unknown",
                        notebook_id=slug,
                        notebook_url=notebook_url,
                        notebook_status=live_status,
                        worker_id=account.username,
                        created_at=time.time(),
                        started_at=kaggle_last_run,
                        error_message=None,
                        quota_reserved_seconds=0,
                    )

                self.deployments[deployment_id] = deployment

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

                logger.info(f"Reconciled deployment: {deployment_id} (status={deployment.notebook_status})")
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
            created_at = dep.created_at if dep.created_at is not None else now
            if created_at < terminal_cutoff:
                self._remove_deployment_record(dep_id)
                logger.info(
                    f"Reconciliation: pruned completed record {dep_id} for account "
                    f"{account.username} (past retention of {retention_days}d)."
                )

        if not matches:
            logger.info(f"Account {account.username} has no active deployments on Kaggle.")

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

    async def refresh_quotas(
        self,
        force_login: bool = False,
        manual_refresh: bool = False,
    ) -> Dict[str, bool]:
        """Refresh GPU quotas for all accounts concurrently (live via Kaggle API with Redis fallback)."""
        results_map: Dict[str, bool] = {}

        async def _refresh_single(account: AccountState):
            user = account.username
            try:
                total, used, remaining, refresh_time = await self.kaggle.refresh_quota(
                    account, force_login=force_login, manual_refresh=manual_refresh
                )

                account.gpu_quota_total_seconds = total
                account.gpu_quota_used_seconds = used
                account.gpu_quota_remaining_seconds = remaining
                account.gpu_quota_refresh_time = refresh_time
                account.last_quota_update = time.time()

                snapshot = self.sessions.get_status_snapshot(user)
                account.session_status = snapshot.get("status", account.session_status)
                account.session_last_verified = snapshot.get("last_verified", account.session_last_verified)
                account.session_next_reauth_after = snapshot.get("next_reauth_after", account.session_next_reauth_after)
                account.session_last_auth_failure = snapshot.get("last_auth_failure", account.session_last_auth_failure)

                logger.info(f"Updated quota for {user}: {account.gpu_quota_remaining_seconds}s remaining")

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
        """Remove finished deployment records from self.deployments that exceed retention days."""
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

        expired_ids = [
            d.deployment_id
            for d in self.deployments.values()
            if is_active_deployment_status(d.notebook_status)
            and not is_deployment_kill_protected(d)
            and (
                (d.started_at is not None and (now - d.started_at) >= max_age_seconds)
                or (d.created_at is not None and (now - d.created_at) >= max_age_seconds)
            )
        ]

        for deployment_id in expired_ids:
            deployment = self.deployments.get(deployment_id)
            if deployment is None:
                continue
            effective_start = deployment.started_at if deployment.started_at is not None else deployment.created_at
            age_hours = (now - effective_start) / 3600 if effective_start else max_age_hours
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

                for deployment in list(self.deployments.values()):
                    if is_terminal_deployment_status(deployment.notebook_status):
                        continue

                    # Protected sessions (kill lock or persistent) are kept
                    # alive by their own mechanisms; poll their live status for
                    # display, but never fail them over or age them out here.
                    protected = is_deployment_kill_protected(deployment)

                    old_status = deployment.notebook_status
                    account = self.accounts.get(deployment.account_id)
                    deployment.notebook_status = await self.kaggle.get_notebook_status(deployment, account)
                    deployment.last_status_check = time.time()

                    if old_status != deployment.notebook_status:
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

                await self._cleanup_expired_deployments()
                self._purge_stale_deployment_records()
                await self._check_scheduled_auto_kill()
                await self.rotation_coordinator.evaluate_deployments(self)

                self.save_state()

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
        quota_needed = deployment.quota_reserved_seconds or 3600
        estimated_hours = max(1, math.ceil(quota_needed / 3600)) if isinstance(quota_needed, (int, float)) else 1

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
                    estimated_hours=estimated_hours,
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

        quota_needed = estimated_hours * 3600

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
                raise HTTPException(
                    status_code=400,
                    detail=detail
                )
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
                worker_id=account_id,
                created_at=time.time(),
                quota_reserved_seconds=quota_needed,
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
            )

            logger.info(f"Generating notebook for {deployment_id} (type={workload_type})...")
            notebook_json = self.generator.generate(deployment, self.config)

            logger.info(f"Uploading notebook for {deployment_id}...")
            notebook_id, notebook_url = await self.kaggle.upload_notebook(
                account, notebook_json, deployment, self.config
            )

            deployment.notebook_id = notebook_id
            deployment.notebook_url = notebook_url
            deployment.notebook_status = "created"

            kaggle_last_run = await self.kaggle.get_notebook_last_run_time(notebook_id, account)
            deployment.started_at = kaggle_last_run if kaggle_last_run is not None else time.time()

            self.deployments[deployment_id] = deployment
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
        try:
            if self.sessions.redis and self.sessions.redis.available:
                self.sessions.redis.delete_deployment(deployment_id)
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
