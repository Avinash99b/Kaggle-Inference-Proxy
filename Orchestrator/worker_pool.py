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
        NOTEBOOK_SLUG_PREFIX,
        SESSIONS_ENV_VAR,
        _deployment_id_from_slug,
        _load_source_file,
        _normalize_status,
        load_orchestrator_config,
    )
    from Orchestrator.deployment import HuggingFaceService, NotebookGenerator
    from Orchestrator.kaggle_auth import KaggleService, KaggleSessionManager
    from Orchestrator.state import RedisStore, StateManager
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        NOTEBOOK_SLUG_PREFIX,
        SESSIONS_ENV_VAR,
        _deployment_id_from_slug,
        _load_source_file,
        _normalize_status,
        load_orchestrator_config,
    )
    from deployment import HuggingFaceService, NotebookGenerator  # type: ignore
    from kaggle_auth import KaggleService, KaggleSessionManager  # type: ignore
    from state import RedisStore, StateManager  # type: ignore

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
        self.accounts: Dict[str, AccountState] = {}
        self.deployments: Dict[str, DeploymentState] = {}
        self.websocket = WebSocketManager()
        self.state = StateManager()
        self.sessions = KaggleSessionManager()
        self.kaggle = KaggleService(session_manager=self.sessions)
        self.hf = HuggingFaceService()
        self.generator: Optional[NotebookGenerator] = None
        self.background_tasks: List[asyncio.Task] = []
        self.scheduled_auto_kill_enabled: bool = False
        self.scheduled_auto_kill_time: str = "03:00"
        self.last_scheduled_kill_date: Optional[str] = None

    def save_state(self):
        """Helper to save orchestrator state including accounts, deployments, and settings."""
        self.state.save(
            self.accounts,
            self.deployments,
            settings={
                "scheduled_auto_kill_enabled": self.scheduled_auto_kill_enabled,
                "scheduled_auto_kill_time": self.scheduled_auto_kill_time,
            }
        )
        # Also persist deployments to Redis if available
        if self.sessions.redis and self.sessions.redis.available:
            for dep_id, deployment in self.deployments.items():
                try:
                    self.sessions.redis.save_deployment(dep_id, asdict(deployment))
                except Exception as e:
                    logger.warning(f"Failed to save deployment {dep_id} to Redis: {e}")

    def _load_config(self) -> OrchestratorConfig:
        """Loads configuration via config module."""
        return load_orchestrator_config()

    def _build_notebook_generator(self) -> NotebookGenerator:
        """
        Builds the NotebookGenerator from local file sources (never URLs):
        the inference client source is mandatory; the subprocess runner
        source and ssm checkpoint manager source are embedded too.
        """
        if not self.config:
            raise RuntimeError("Cannot build NotebookGenerator without config.")

        worker_source = _load_source_file(
            self.config.inference_client_file, "inference client script"
        )
        subprocess_source = None
        if self.config.inference_subprocess_file:
            subprocess_source = _load_source_file(
                self.config.inference_subprocess_file, "inference subprocess script"
            )
        _orchestrator_dir = Path(__file__).resolve().parent
        caps_file = self.config.model_capabilities_file or str(_orchestrator_dir.parent / "Proxy-Client" / "model_capabilities.py")
        caps_source = None
        if caps_file and os.path.exists(caps_file):
            caps_source = _load_source_file(caps_file, "model capabilities script")
        ssm_file = self.config.ssm_checkpoint_manager_file or str(_orchestrator_dir.parent / "Proxy-Client" / "ssm_checkpoint_manager.py")
        ssm_source = None
        if ssm_file and os.path.exists(ssm_file):
            ssm_source = _load_source_file(ssm_file, "ssm checkpoint manager script")
        return NotebookGenerator(worker_source, subprocess_source, ssm_source, caps_source)

    def _load_quotas_from_redis(self) -> None:
        """
        Pre-populates each account's quota fields from the last snapshot
        persisted in Redis (when redis_url is configured).
        """
        if self.sessions.redis is None:
            return
        restored = 0
        for account in self.accounts.values():
            quota = self.sessions.redis.load_quota(account.account_id)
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

            self.generator = self._build_notebook_generator()
            self.hf = HuggingFaceService(self.config.hf_token)

            logger.info("Loading saved state...")
            accounts, deployments, settings = self.state.load()
            self.accounts = accounts
            self.deployments = deployments
            self.scheduled_auto_kill_enabled = bool(settings.get("scheduled_auto_kill_enabled", False))
            self.scheduled_auto_kill_time = str(settings.get("scheduled_auto_kill_time", "03:00"))

            logger.info("Initializing accounts...")
            for account_config in self.config.accounts:
                account_id = account_config.get("kaggle_username")

                if account_id not in self.accounts:
                    self.accounts[account_id] = AccountState(
                        account_id=account_id,
                        username=account_config.get("username"),
                        password=account_config.get("password"),
                        kaggle_username=account_config.get("kaggle_username"),
                        kaggle_api_token=account_config.get("kaggle_api_token", ""),
                        gpu_quota_total_seconds=0,
                        gpu_quota_used_seconds=0,
                        gpu_quota_remaining_seconds=0,
                        gpu_quota_refresh_time="",
                        last_quota_update=0,
                    )
                else:
                    existing = self.accounts[account_id]
                    existing.username = account_config.get("username", existing.username)
                    existing.password = account_config.get("password", existing.password)
                    existing.kaggle_username = account_config.get("kaggle_username", existing.kaggle_username)
                    existing.kaggle_api_token = account_config.get("kaggle_api_token", existing.kaggle_api_token)

                token = self.accounts[account_id].kaggle_api_token
                if not token:
                    logger.warning(
                        f"Account {account_id} has no kaggle_api_token set in config. "
                        f"Kernel push/status calls will fail until it's added."
                    )
                elif not token.startswith("KGAT_"):
                    logger.warning(
                        f"Account {account_id}'s kaggle_api_token does not start with 'KGAT_' "
                        f"and may not authenticate correctly."
                    )

            self.sessions.redis = RedisStore(self.config.redis_url)
            if self.sessions.redis.available:
                logger.info("Redis persistence enabled for Kaggle sessions and quota snapshots.")
                account_creds_payload = [
                    {
                        "account_id": acc.account_id,
                        "username": acc.username,
                        "password": acc.password,
                        "kaggle_username": acc.kaggle_username,
                        "kaggle_api_token": acc.kaggle_api_token,
                    }
                    for acc in self.accounts.values()
                ]
                self.sessions.redis.save_account_creds(account_creds_payload)
                logger.info(
                    f"Seeded 'account_creds' key into Redis ({len(account_creds_payload)} account(s))."
                )
            else:
                logger.info(
                    "No usable redis_url configured; running with in-memory sessions only "
                    "(startup login per restart)."
                )

            redis_loaded = self.sessions.load_sessions_from_redis(set(self.accounts.keys()))
            missing = set(self.accounts.keys()) - redis_loaded
            logged_in: Set[str] = set()
            if missing:
                logger.info(
                    f"Logging into {len(missing)} Kaggle account(s) headlessly (no "
                    f"Redis session for them: {sorted(missing)})..."
                )
                logged_in = self.sessions.login_all_accounts(
                    [self.accounts[a] for a in missing]
                )
                logger.info(
                    f"Startup login: {len(logged_in)}/{len(missing)} of the missing "
                    f"account(s) succeeded directly."
                )
            else:
                logger.info(
                    f"All {len(self.accounts)} account session(s) restored from Redis; "
                    f"no startup login needed."
                )

            still_missing = missing - logged_in
            if still_missing:
                logger.info(
                    f"Attempting {SESSIONS_ENV_VAR}/fallback-file session for "
                    f"{len(still_missing)} account(s) that failed startup login: "
                    f"{sorted(still_missing)}"
                )
                self.sessions.load_fallback_for_missing(still_missing)

            for account_id in self.accounts:
                if not self.sessions.has_session(account_id):
                    logger.warning(
                        f"Account {account_id} has no Kaggle session at all (no Redis "
                        f"entry, startup login failed, and no fallback entry exists); "
                        f"quota refresh will be skipped for this account until the "
                        f"next reauth attempt or a fallback session is provided."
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
                            acc_id = deployment.account_id
                            if acc_id in self.accounts:
                                self.accounts[acc_id].deployment = deployment
                        except Exception as e:
                            logger.warning(f"Failed to load deployment {dep_id} from Redis: {e}")
                    logger.info(f"Loaded {len(self.deployments)} deployment(s) from Redis.")

            logger.info("Starting background tasks (lazy quota refresh & deployment reconciliation)...")
            task1 = asyncio.create_task(self.quota_refresh_loop())
            task2 = asyncio.create_task(self.deployment_status_loop())
            task3 = asyncio.create_task(self.deployment_reconcile_loop())
            asyncio.create_task(self._lazy_refresh_quotas())
            self.background_tasks = [task1, task2, task3]

            logger.info(f"Orchestrator started (lazy): {len(self.accounts)} accounts, "
                       f"{len(self.deployments)} deployments loaded from Redis")

        except Exception as e:
            logger.error(f"Startup failed: {e}")
            raise

    async def shutdown(self):
        """Cleanup on process shutdown (closes the shared Playwright driver, if started)."""
        try:
            self.sessions.close()
        except Exception as e:
            logger.warning(f"Error during KaggleSessionManager shutdown: {e}")
        try:
            if self.sessions.redis is not None:
                self.sessions.redis.close()
        except Exception as e:
            logger.warning(f"Error during RedisStore shutdown: {e}")

    async def _reconcile_account_deployment(self, account: AccountState) -> Optional[str]:
        """
        Single-account version of the startup reconciliation logic:
        lists `account`'s live Kaggle kernels, finds the orchestrator-owned kernel
        and reconciles local state with Kaggle.
        """
        if not account.kaggle_api_token:
            logger.info(
                f"Skipping reconciliation for account {account.account_id}: "
                f"no kaggle_api_token configured."
            )
            return account.deployment.deployment_id if account.deployment else None

        try:
            notebooks = await self.kaggle.list_notebooks(account)
        except Exception as e:
            logger.error(
                f"Reconciliation: failed to list notebooks for account "
                f"{account.account_id}: {e}. Leaving existing local state untouched."
            )
            return account.deployment.deployment_id if account.deployment else None

        matches = []
        for nb in notebooks:
            slug = nb.get("slug", "")
            if not slug.startswith(NOTEBOOK_SLUG_PREFIX):
                continue
            deployment_id = _deployment_id_from_slug(slug)
            if not deployment_id:
                continue
            matches.append((deployment_id, slug, nb))

        if not matches:
            logger.info(f"Account {account.account_id} has no active deployments on Kaggle.")
            if account.deployment:
                stale_id = account.deployment.deployment_id
                self.deployments.pop(stale_id, None)
                account.deployment = None
                logger.info(
                    f"Cleared stale local deployment {stale_id} for account "
                    f"{account.account_id}: no matching kernel found on Kaggle."
                )
            return None

        if len(matches) > 1:
            logger.warning(
                f"Account {account.account_id} has {len(matches)} orchestrator "
                f"notebooks ({[m[1] for m in matches]}); an account should have "
                f"at most one. Choosing the most recently updated and ignoring "
                f"the others."
            )

        deployment_id, slug, nb = max(
            matches, key=lambda m: (m[2].get("last_run_time") or 0)
        )

        try:
            notebook_url = f"https://www.kaggle.com/code/{account.kaggle_username}/{slug}"
            kaggle_last_run = nb.get("last_run_time")
            probe = DeploymentState(
                deployment_id=deployment_id,
                account_id=account.account_id,
                model_name="",
                model_repo="",
                model_file="",
                notebook_id=slug,
                notebook_url=notebook_url,
                notebook_status="unknown",
                worker_id=account.account_id,
                created_at=time.time(),
                started_at=kaggle_last_run if kaggle_last_run is not None else time.time(),
            )
            live_status = await self.kaggle.get_notebook_status(probe, account)

            existing = self.deployments.get(deployment_id) or (
                account.deployment if account.deployment and account.deployment.deployment_id == deployment_id
                else None
            )

            if existing:
                existing.notebook_id = slug
                existing.notebook_url = notebook_url
                existing.notebook_status = live_status
                existing.account_id = account.account_id
                existing.worker_id = existing.worker_id or account.account_id
                existing.last_status_check = time.time()
                if kaggle_last_run is not None:
                    existing.started_at = kaggle_last_run
                deployment = existing
            else:
                deployment = DeploymentState(
                    deployment_id=deployment_id,
                    account_id=account.account_id,
                    model_name="unknown",
                    model_repo="unknown",
                    model_file="unknown",
                    notebook_id=slug,
                    notebook_url=notebook_url,
                    notebook_status=live_status,
                    worker_id=account.account_id,
                    created_at=time.time(),
                    started_at=kaggle_last_run,
                    error_message=None,
                    quota_reserved_seconds=0,
                )

            if (
                account.deployment
                and account.deployment.deployment_id != deployment_id
                and account.deployment.deployment_id in self.deployments
            ):
                stale_id = account.deployment.deployment_id
                self.deployments.pop(stale_id, None)
                logger.info(
                    f"Cleared stale local deployment {stale_id} for account "
                    f"{account.account_id}: superseded by live kernel {slug}."
                )

            self.deployments[deployment_id] = deployment
            account.deployment = deployment

            logger.info(f"Reconciled deployment: {deployment_id} (status={live_status})")
            return deployment_id

        except Exception as e:
            logger.error(
                f"Reconciliation: failed to recover deployment for notebook "
                f"{slug!r} on account {account.account_id}: {e}. Leaving existing "
                f"local state untouched."
            )
            return account.deployment.deployment_id if account.deployment else None

    async def discover_existing_deployments(self):
        """Startup reconciliation: rebuilds self.deployments from live Kaggle state."""
        restored_count = 0
        stale_removed_count = 0
        confirmed_deployment_ids: Set[str] = set()

        if self.accounts:
            results = await asyncio.gather(
                *[self._reconcile_account_deployment(acc) for acc in self.accounts.values()],
                return_exceptions=True
            )
            for res in results:
                if isinstance(res, str) and res:
                    confirmed_deployment_ids.add(res)
                    restored_count += 1

        stale_ids = [
            dep_id for dep_id in list(self.deployments.keys())
            if dep_id not in confirmed_deployment_ids
        ]
        for dep_id in stale_ids:
            stale = self.deployments.pop(dep_id, None)
            if stale is not None:
                account = self.accounts.get(stale.account_id)
                if account is not None and account.deployment and account.deployment.deployment_id == dep_id:
                    account.deployment = None
                logger.info(f"Removed stale deployment: {dep_id}")
                stale_removed_count += 1

        for account in self.accounts.values():
            if account.deployment and account.deployment.deployment_id not in confirmed_deployment_ids:
                account.deployment = None

        logger.info(
            f"Startup reconciliation complete: {restored_count} deployments restored, "
            f"{stale_removed_count} stale deployments removed"
        )

    async def refresh_quotas(
        self,
        force_login: bool = False,
        manual_refresh: bool = False,
    ) -> Dict[str, bool]:
        """Refresh GPU quotas for all accounts concurrently using stored Playwright sessions."""
        results_map: Dict[str, bool] = {}

        async def _refresh_single(account: AccountState):
            account_id = account.account_id
            try:
                result = await self.kaggle.refresh_quota(
                    account,
                    force_login=force_login,
                    manual_refresh=manual_refresh,
                )

                snapshot = self.sessions.get_status_snapshot(account_id)
                account.session_status = snapshot["status"]
                account.session_last_verified = snapshot["last_verified"]
                account.session_next_reauth_after = snapshot["next_reauth_after"]
                account.session_last_auth_failure = snapshot["last_auth_failure"]

                if result is None:
                    logger.info(
                        f"Skipping quota update for {account_id} this cycle "
                        f"(session unavailable/expired; status={account.session_status})."
                    )
                    results_map[account_id] = False
                    return

                total, used, remaining, refresh_time = result
                account.gpu_quota_total_seconds = total
                account.gpu_quota_used_seconds = used
                account.gpu_quota_remaining_seconds = remaining
                account.gpu_quota_refresh_time = refresh_time
                account.last_quota_update = time.time()

                if self.sessions.redis is not None:
                    try:
                        self.sessions.redis.save_quota(account_id, {
                            "gpu_quota_total_seconds": total,
                            "gpu_quota_used_seconds": used,
                            "gpu_quota_remaining_seconds": remaining,
                            "gpu_quota_refresh_time": refresh_time,
                            "last_quota_update": time.time(),
                        })
                        logger.info(f"[QUOTA_PERSIST] account={account_id} result=success")
                    except Exception as e:
                        logger.error(f"[QUOTA_PERSIST] account={account_id} result=failure: {e}")

                logger.info(f"Updated quota for {account_id}: {remaining}s remaining")

                await self.websocket.broadcast({
                    "event": "quota_update",
                    "account_id": account_id,
                    "gpu_quota_remaining_seconds": remaining,
                    "gpu_quota_total_seconds": total,
                    "gpu_quota_used_seconds": used,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                results_map[account_id] = True

            except Exception as e:
                logger.warning(f"Failed to refresh quota for {account_id}: {e}")
                results_map[account_id] = False

        if self.accounts:
            await asyncio.gather(*[_refresh_single(acc) for acc in self.accounts.values()])

        return results_map

    async def _lazy_refresh_quotas(self):
        """Background task: refresh quotas lazily after startup."""
        try:
            await asyncio.sleep(5)
            logger.info("Starting lazy quota refresh...")
            await self.refresh_quotas()
            self.state.save(self.accounts, self.deployments)
        except Exception as e:
            logger.error(f"Lazy quota refresh error: {e}")

    async def quota_refresh_loop(self):
        """Background task: refresh quotas periodically."""
        interval = (self.config.quota_refresh_interval_minutes * 60) if self.config else 600

        while True:
            try:
                await asyncio.sleep(interval)
                await self.refresh_quotas()
                self.state.save(self.accounts, self.deployments)
            except Exception as e:
                logger.error(f"Quota refresh loop error: {e}")

    async def deployment_reconcile_loop(self):
        """Background task: re-check every account's live Kaggle kernels on schedule."""
        interval = self.config.deployment_reconcile_interval_seconds if self.config else 300
        if interval <= 0:
            logger.info("Deployment reconcile loop disabled (interval <= 0).")
            return

        while True:
            try:
                await asyncio.sleep(interval)

                changed = 0
                for account in self.accounts.values():
                    old_deployment_id = account.deployment.deployment_id if account.deployment else None
                    deployment_id = await self._reconcile_account_deployment(account)
                    if old_deployment_id != deployment_id:
                        changed += 1
                        if deployment_id:
                            logger.info(
                                f"Reconciled deployment for {account.account_id}: "
                                f"{old_deployment_id} -> {deployment_id}"
                            )
                        elif old_deployment_id:
                            logger.info(
                                f"Reconciled account {account.account_id}: deployment "
                                f"{old_deployment_id} is no longer live on Kaggle; "
                                f"cleared local state (has_deployment=false)."
                            )

                if changed:
                    self.state.save(self.accounts, self.deployments)
            except Exception as e:
                logger.error(f"Deployment reconcile loop error: {e}")

    def _purge_stale_deployment_records(self) -> None:
        """Remove finished deployment records from self.deployments that exceed retention days."""
        retention_days = (
            self.config.completed_deployment_retention_days
            if self.config else 10.0
        )
        if retention_days is None or retention_days <= 0:
            return

        cutoff = time.time() - retention_days * 86400
        finished_statuses = {"stopped", "completed", "error"}

        stale_ids = [
            dep_id
            for dep_id, d in self.deployments.items()
            if d.notebook_status in finished_statuses
            and d.created_at is not None
            and d.created_at < cutoff
        ]

        if not stale_ids:
            return

        for dep_id in stale_ids:
            deployment = self.deployments.pop(dep_id, None)
            if deployment is None:
                continue
            age_days = (time.time() - deployment.created_at) / 86400
            logger.info(
                "Purging stale deployment record %s (status=%s, age=%.1fd > retention=%.1fd)",
                dep_id, deployment.notebook_status, age_days, retention_days,
            )
            account = self.accounts.get(deployment.account_id)
            if (
                account is not None
                and account.deployment is not None
                and account.deployment.deployment_id == dep_id
            ):
                account.deployment = None

        logger.info(
            "Stale deployment record purge complete: removed %d record(s) older than %.1f days.",
            len(stale_ids), retention_days,
        )

    async def _cleanup_expired_deployments(self):
        """Auto-clears any deployment older than max_deployment_age_hours."""
        max_age_hours = self.config.max_deployment_age_hours if self.config else 24.0
        if max_age_hours is None or max_age_hours <= 0:
            return

        max_age_seconds = max_age_hours * 3600
        now = time.time()

        expired_ids = [
            d.deployment_id
            for d in self.deployments.values()
            if d.notebook_status not in ("stopped", "completed", "error")
            and d.created_at is not None
            and (now - d.created_at) >= max_age_seconds
        ]

        for deployment_id in expired_ids:
            deployment = self.deployments.get(deployment_id)
            if deployment is None:
                continue
            age_hours = (now - deployment.created_at) / 3600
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
        interval = self.config.deployment_status_check_interval_seconds if self.config else 30

        while True:
            try:
                await asyncio.sleep(interval)

                for deployment in list(self.deployments.values()):
                    if deployment.notebook_status in ["completed", "error", "stopped"]:
                        continue

                    old_status = deployment.notebook_status
                    account = self.accounts.get(deployment.account_id)
                    deployment.notebook_status = await self.kaggle.get_notebook_status(deployment, account)
                    deployment.last_status_check = time.time()

                    if old_status != deployment.notebook_status:
                        logger.info(f"Deployment {deployment.deployment_id} status changed: "
                                   f"{old_status} -> {deployment.notebook_status}")

                        if deployment.account_id in self.accounts:
                            self.accounts[deployment.account_id].deployment = deployment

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

                    if deployment.notebook_status == "idle":
                        if deployment.idle_since is None:
                            deployment.idle_since = deployment.started_at if deployment.started_at is not None else time.time()

                        idle_duration = time.time() - deployment.idle_since
                        if idle_duration >= 60:
                            logger.warning(
                                f"Deployment {deployment.deployment_id} on account {deployment.account_id} "
                                f"has been idle/queued for {idle_duration:.1f}s (>60s). Initiating failover..."
                            )
                            await self._failover_idle_deployment(deployment)
                    else:
                        deployment.idle_since = None

                await self._cleanup_expired_deployments()
                self._purge_stale_deployment_records()
                await self._check_scheduled_auto_kill()

                self.save_state()

            except Exception as e:
                logger.error(f"Deployment status loop error: {e}")

    async def _check_scheduled_auto_kill(self):
        """Checks if the configured auto-kill time (IST Kolkata) has arrived."""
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
                f"Terminating active deployments without kill lock..."
            )

            for deployment in list(self.deployments.values()):
                if deployment.notebook_status in ["completed", "error", "stopped"]:
                    continue

                if deployment.kill_locked:
                    logger.info(
                        f"Scheduled auto-kill: skipping deployment {deployment.deployment_id} "
                        f"(worker kill lock active)."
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
        """Handles auto-failover when a deployment is queued with status 'idle' for >60s."""
        old_dep_id = deployment.deployment_id
        quota_needed = deployment.quota_reserved_seconds or 3600
        estimated_hours = max(1, math.ceil(quota_needed / 3600)) if isinstance(quota_needed, (int, float)) else 1

        previous_failed_accounts = set(deployment.failed_account_ids or [])
        previous_failed_accounts.add(deployment.account_id)

        candidate_accounts = [
            acc for acc in self.accounts.values()
            if acc.account_id not in previous_failed_accounts
            and acc.kaggle_api_token
            and acc.gpu_quota_remaining_seconds >= quota_needed
        ]
        candidate_accounts.sort(key=lambda a: a.gpu_quota_remaining_seconds, reverse=True)

        new_deployment: Optional[DeploymentState] = None

        for candidate_acc in candidate_accounts:
            try:
                live_dep_id = await self._reconcile_account_deployment(candidate_acc)
                if live_dep_id or candidate_acc.deployment is not None:
                    continue

                logger.info(
                    f"Duplicating idle deployment {old_dep_id} to account {candidate_acc.account_id} before termination..."
                )
                new_deployment = await self.create_deployment(
                    account_id=candidate_acc.account_id,
                    model_repo=deployment.model_repo,
                    model_file=deployment.model_file,
                    model_name=deployment.model_name,
                    estimated_hours=estimated_hours,
                    config=deployment.config,
                    mmproj_file=deployment.mmproj_file,
                    failed_account_ids=list(previous_failed_accounts),
                )
                logger.info(
                    f"Successfully duplicated deployment {old_dep_id} -> {new_deployment.deployment_id} on account {candidate_acc.account_id}"
                )
                break
            except Exception as e:
                logger.error(
                    f"Failover duplicate attempt for {old_dep_id} on account {candidate_acc.account_id} failed: {e}"
                )

        try:
            await self.delete_deployment(old_dep_id)
        except Exception as e:
            logger.error(f"Error stopping old idle deployment {old_dep_id}: {e}")

        if new_deployment is None:
            deployment.notebook_status = "error"
            deployment.error_message = "Idle timeout (>60s) in queue; failover to all candidate accounts failed"
            if deployment.account_id in self.accounts and self.accounts[deployment.account_id].deployment == deployment:
                self.accounts[deployment.account_id].deployment = None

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
        model_repo: str,
        model_file: str,
        model_name: str,
        estimated_hours: int,
        config: Optional[dict] = None,
        mmproj_file: Optional[str] = None,
        failed_account_ids: Optional[List[str]] = None,
    ) -> DeploymentState:
        """Create and deploy a new inference server."""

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

        if account_id not in self.accounts:
            raise HTTPException(status_code=404, detail="Account not found")

        account = self.accounts[account_id]

        if not account.kaggle_api_token:
            raise HTTPException(
                status_code=400,
                detail=f"Account {account_id} has no kaggle_api_token configured in config."
            )

        quota_needed = estimated_hours * 3600
        if account.gpu_quota_remaining_seconds < quota_needed:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient quota. Need {quota_needed}s, have {account.gpu_quota_remaining_seconds}s"
            )

        if account.deployment:
            live_deployment_id = await self._reconcile_account_deployment(account)
            if live_deployment_id and account.deployment:
                raise HTTPException(
                    status_code=400,
                    detail=f"Account already has active deployment: {account.deployment.deployment_id}"
                )

        try:
            deployment_id = f"dep-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

            deployment = DeploymentState(
                deployment_id=deployment_id,
                account_id=account_id,
                model_name=model_name,
                model_repo=model_repo,
                model_file=model_file,
                mmproj_file=mmproj_file,
                notebook_id="",
                notebook_url="",
                notebook_status="creating",
                worker_id=account_id,
                created_at=time.time(),
                quota_reserved_seconds=quota_needed,
                config=config,
                failed_account_ids=failed_account_ids or [],
            )

            logger.info(f"Generating notebook for {deployment_id}...")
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
            account.deployment = deployment

            self.state.save(self.accounts, self.deployments)

            logger.info(f"Created deployment {deployment_id}: {notebook_url}")

            await self.websocket.broadcast({
                "event": "deployment_created",
                "deployment_id": deployment_id,
                "account_id": account_id,
                "notebook_url": notebook_url,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

            return deployment

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Deployment creation failed: {e}")
            raise HTTPException(status_code=500, detail=f"Deployment failed: {e}")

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

        if deployment.account_id in self.accounts:
            self.accounts[deployment.account_id].deployment = None

        deployment.notebook_status = "stopped"

        self.state.save(self.accounts, self.deployments)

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

        logger.info(f"Deleted deployment {deployment_id}")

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

            if old_status != deployment.notebook_status:
                await self.websocket.broadcast({
                    "event": "deployment_status_changed",
                    "deployment_id": deployment_id,
                    "status": deployment.notebook_status,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

            self.state.save(self.accounts, self.deployments)

        except Exception as e:
            logger.error(f"Failed to refresh deployment status: {e}")
            raise HTTPException(status_code=500, detail=f"Refresh failed: {e}")
