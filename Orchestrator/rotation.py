"""
rotation.py

Session lifetime calculation and Blue-Green session rotation coordinator
for Persistent Deployments on Kaggle.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# Alias in sys.modules for dual-import compatibility
if __name__ == "rotation":
    sys.modules.setdefault("Orchestrator.rotation", sys.modules["rotation"])
elif __name__ == "Orchestrator.rotation":
    sys.modules.setdefault("rotation", sys.modules["Orchestrator.rotation"])

try:
    from Orchestrator.config import (
        AccountState,
        DeploymentState,
        DEFAULT_DRAIN_TIMEOUT_SECONDS,
        DEFAULT_ROTATION_THRESHOLD_MINUTES,
        ROTATION_LOCK_TTL_SECONDS,
        ROTATION_STRATEGY_DRAIN,
        ROTATION_STRATEGY_STOP_THEN_START,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        is_active_deployment_status,
        is_terminal_deployment_status,
    )
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        DEFAULT_DRAIN_TIMEOUT_SECONDS,
        DEFAULT_ROTATION_THRESHOLD_MINUTES,
        ROTATION_LOCK_TTL_SECONDS,
        ROTATION_STRATEGY_DRAIN,
        ROTATION_STRATEGY_STOP_THEN_START,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        is_active_deployment_status,
        is_terminal_deployment_status,
    )

logger = logging.getLogger(__name__)

MAX_ROTATION_ATTEMPTS = 3
PROVISIONING_TIMEOUT_SECONDS = 900.0  # 15 minutes


def workload_is_rebuildable(deployment: Any) -> bool:
    """Whether ``deployment`` has enough source material to rebuild its notebook.

    This is a deliberately small, pure duplicate of
    ``Orchestrator.worker_pool.Orchestrator._can_rebuild_notebook`` (importing
    worker_pool here would be a circular import). A rotation replacement is
    *cloned from its parent* — same model repo/file or workload spec — so a
    parent that cannot be rebuilt can only ever produce a replacement that the
    auto-restart watchdog must abandon once it reaches a terminal state. The
    rotation coordinator uses this to refuse to rotate/promote such a parent.
    """
    workload_type = getattr(deployment, "workload_type", WORKLOAD_TYPE_MODEL) or WORKLOAD_TYPE_MODEL
    if workload_type == WORKLOAD_TYPE_MODEL:
        repo = (getattr(deployment, "model_repo", "") or "").strip()
        model_file = (getattr(deployment, "model_file", "") or "").strip()
        return bool(repo and model_file and repo != "unknown" and model_file != "unknown")
    spec = getattr(deployment, "workload_spec", None)
    if not isinstance(spec, dict):
        return False
    if workload_type == WORKLOAD_TYPE_SCRIPT:
        return bool(spec.get("script_source") or spec.get("script"))
    if workload_type == WORKLOAD_TYPE_NOTEBOOK:
        return bool(spec.get("notebook_json") or spec.get("notebook"))
    return False


def _rotation_rebuild_checker(orchestrator: Any) -> Callable[[Any], bool]:
    """Prefer the orchestrator's rebuildability notion, fall back to the pure copy."""
    checker = getattr(orchestrator, "_can_rebuild_notebook", None)
    return checker if callable(checker) else workload_is_rebuildable


class SessionLifetimeCalculator:
    """
    Pure and testable calculation of remaining execution lifetime and rotation eligibility.
    Accounts for wall-clock limits, account GPU quota, queue delays, and runtime limits.
    """

    @staticmethod
    def calculate_remaining_seconds(
        deployment: DeploymentState,
        account: Optional[AccountState] = None,
        now: Optional[float] = None,
        session_limit_hours: float = 11.0,
    ) -> float:
        """
        Calculates the true effective remaining runtime in seconds.
        Effective Remaining = min(Session Ceiling - Elapsed, Account Remaining Quota)
        """
        now_ts = now if now is not None else time.time()
        start_time = deployment.started_at if deployment.started_at is not None else deployment.created_at
        if start_time is None:
            start_time = now_ts

        elapsed = max(0.0, now_ts - start_time)
        session_max_seconds = max(3600.0, float(session_limit_hours) * 3600.0)
        time_based_remaining = max(0.0, session_max_seconds - elapsed)

        if account is not None:
            quota_remaining = getattr(account, "gpu_quota_remaining_seconds", None)
            if quota_remaining is not None and quota_remaining > 0:
                return min(time_based_remaining, float(quota_remaining))

        return time_based_remaining

    @staticmethod
    def is_rotation_due(
        deployment: DeploymentState,
        account: Optional[AccountState] = None,
        now: Optional[float] = None,
        session_limit_hours: float = 11.0,
        can_rebuild: Optional[Callable[[Any], bool]] = None,
    ) -> bool:
        """
        Determines whether a persistent deployment should initiate session rotation.

        ``can_rebuild`` is the caller's rebuildability predicate (normally the
        orchestrator's ``_can_rebuild_notebook``). When provided, an
        unrebuildable parent is never rotated: its replacement is cloned from it
        and would be a canonical persistent record the auto-restart watchdog has
        to abandon. The rotation coordinator always supplies this predicate;
        callers that omit it (e.g. pure lifetime calculations) get the lifetime
        answer only. Pass ``can_rebuild=lambda _d: True`` to test lifetime
        eligibility alone, or ``workload_is_rebuildable`` for the pure check.
        """
        if not getattr(deployment, "is_persistent", False):
            return False

        if not is_active_deployment_status(deployment.notebook_status):
            return False

        active_rotating_states = {
            "triggered",
            "provisioning",
            "validating",
            "handover",
            "draining",
            "retiring",
        }
        if getattr(deployment, "rotation_status", "none") in active_rotating_states:
            return False

        remaining = SessionLifetimeCalculator.calculate_remaining_seconds(
            deployment=deployment,
            account=account,
            now=now,
            session_limit_hours=session_limit_hours,
        )

        threshold_mins = deployment.rotation_threshold_minutes or DEFAULT_ROTATION_THRESHOLD_MINUTES
        threshold_seconds = threshold_mins * 60.0

        if remaining > threshold_seconds:
            return False

        # The session is due for rotation — but never rotate a parent that has no
        # workload definition to clone. Doing so would create a canonical
        # persistent record the watchdog could never respawn.
        if can_rebuild is not None and not can_rebuild(deployment):
            logger.warning(
                f"[PERSISTENT_ROTATION] Rotation is due for deployment "
                f"{deployment.deployment_id} but its workload definition is "
                f"missing (unrebuildable); skipping rotation so no canonical "
                f"record is created that the watchdog cannot respawn."
            )
            return False

        return True


class SessionRotationCoordinator:
    """
    Coordinates Blue-Green session rotations for persistent workloads across Kaggle accounts.
    Manages state persistence, candidate account selection, pre-flight validation,
    traffic handover, connection draining, and old-session retirement.
    """

    def __init__(self):
        self._local_locks: Set[str] = set()
        self._evaluating = False

    def _acquire_rotation_lock(self, deployment_id: str, orchestrator: Any) -> bool:
        """Acquires a distributed rotation lock via Redis or fallback local set."""
        if deployment_id in self._local_locks:
            return False

        if orchestrator.redis and orchestrator.redis.available:
            try:
                lock_key = f"lock:rotation:{deployment_id}"
                client = orchestrator.redis._connect()
                if client is not None:
                    acquired = client.set(lock_key, str(time.time()), nx=True, ex=ROTATION_LOCK_TTL_SECONDS)
                    if not acquired:
                        return False
            except Exception as e:
                logger.warning(f"Failed to acquire Redis rotation lock for {deployment_id}: {e}")

        self._local_locks.add(deployment_id)
        return True

    def _release_rotation_lock(self, deployment_id: str, orchestrator: Any) -> None:
        """Releases the rotation lock."""
        self._local_locks.discard(deployment_id)
        if orchestrator.redis and orchestrator.redis.available:
            try:
                lock_key = f"lock:rotation:{deployment_id}"
                orchestrator.redis.delete(lock_key)
            except Exception as e:
                logger.warning(f"Failed to delete Redis rotation lock for {deployment_id}: {e}")

    def select_candidate_account(
        self,
        orchestrator: Any,
        current_account_id: str,
        excluded_account_ids: Optional[Set[str]] = None,
        estimated_hours: int = 1,
        enable_gpu: bool = True,
        exclude_deployment_ids: Optional[Set[str]] = None,
    ) -> Optional[AccountState]:
        """
        Selects the optimal target account for a replacement session.

        Candidate eligibility is based ONLY on a valid API token, the account
        being enabled, and having capacity under max_deployments_per_account.
        GPU quota NEVER excludes an account (quota must not block deployments);
        it is used purely as the descending sort key. ``estimated_hours`` is
        accepted for backwards Python-call compatibility and ignored.
        """
        excluded = set(excluded_account_ids or [])

        # Candidate pool: accounts with API tokens, enabled, not excluded, and with capacity.
        candidates = [
            acc for acc in orchestrator.accounts.values()
            if acc.username not in excluded
            and acc.kaggle_api_token
            and getattr(acc, "enabled", True)
            and orchestrator.account_has_capacity(acc.username, exclude_deployment_ids=exclude_deployment_ids)
        ]

        if not candidates:
            # Fallback: if multi-account candidates are unavailable, check if current account is eligible and has capacity
            if (
                current_account_id not in excluded
                and current_account_id in orchestrator.accounts
            ):
                curr_acc = orchestrator.accounts[current_account_id]
                if (
                    curr_acc.kaggle_api_token
                    and getattr(curr_acc, "enabled", True)
                    and orchestrator.account_has_capacity(current_account_id, exclude_deployment_ids=exclude_deployment_ids)
                ):
                    return curr_acc
            return None

        # Sort by remaining GPU quota descending (quota orders, never filters).
        candidates.sort(key=lambda a: a.gpu_quota_remaining_seconds, reverse=True)
        return candidates[0]

    async def evaluate_deployments(self, orchestrator: Any) -> None:
        """
        Periodic evaluation loop called by deployment_status_loop.
        Checks expiration thresholds and executes blue-green state machine transitions.
        """
        if self._evaluating:
            return
        self._evaluating = True

        try:
            session_limit_hours = (
                orchestrator.runtime_settings.session_limit_hours
                if orchestrator.runtime_settings else 11.0
            )
            now = time.time()

            for deployment in list(orchestrator.deployments.values()):
                if not getattr(deployment, "is_persistent", False):
                    continue

                account = orchestrator.accounts.get(deployment.account_id)
                status = getattr(deployment, "rotation_status", "none")

                # Phase 1: Trigger Rotation when threshold reached. The
                # orchestrator's rebuildability notion is threaded through so a
                # parent that can never be rebuilt (and would therefore produce a
                # canonical record the watchdog must abandon) is never rotated.
                if status in ("none", "active") and SessionLifetimeCalculator.is_rotation_due(
                    deployment=deployment,
                    account=account,
                    now=now,
                    session_limit_hours=session_limit_hours,
                    can_rebuild=_rotation_rebuild_checker(orchestrator),
                ):
                    if self._acquire_rotation_lock(deployment.deployment_id, orchestrator):
                        await self._start_rotation(deployment, orchestrator)

                # Phase 2: Validate Provisioning / Handover
                elif status in ("triggered", "provisioning", "validating"):
                    await self._monitor_replacement(deployment, orchestrator)

                # Phase 3: Drain & Retirement
                elif status == "draining":
                    await self._handle_draining(deployment, orchestrator)

        except Exception as e:
            logger.error(f"Error in SessionRotationCoordinator.evaluate_deployments: {e}", exc_info=True)
        finally:
            self._evaluating = False

    async def _start_rotation(self, deployment: DeploymentState, orchestrator: Any) -> None:
        """Initiates a new rotation cycle for the given deployment."""
        deployment_id = deployment.deployment_id

        # Defensive guard: never promote an unrebuildable parent into a canonical
        # persistent record. ``is_rotation_due`` already refuses this in the
        # normal path; this covers any direct caller and releases the lock
        # acquired before we were entered.
        if not _rotation_rebuild_checker(orchestrator)(deployment):
            logger.warning(
                f"[PERSISTENT_ROTATION] Refusing to start rotation for "
                f"{deployment_id}: its workload definition is missing "
                f"(unrebuildable), so the promoted clone could never be "
                f"respawned by the watchdog."
            )
            self._release_rotation_lock(deployment_id, orchestrator)
            return

        deployment.rotation_status = "triggered"
        deployment.rotation_started_at = time.time()
        deployment.rotation_attempt += 1

        logger.info(
            f"[PERSISTENT_ROTATION] Triggered rotation for deployment {deployment_id} "
            f"(attempt {deployment.rotation_attempt}/{MAX_ROTATION_ATTEMPTS})"
        )

        await orchestrator.websocket.broadcast({
            "event": "persistent_rotation_triggered",
            "deployment_id": deployment_id,
            "account_id": deployment.account_id,
            "attempt": deployment.rotation_attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # Select candidate account
        failed_accounts = set(deployment.failed_account_ids or [])
        failed_accounts.add(deployment.username)  # Prefer alternate account for blue-green
        is_gpu = getattr(deployment, "enable_gpu", True)
        strategy = getattr(deployment, "rotation_strategy", ROTATION_STRATEGY_DRAIN)
        exclude_dep_ids = {deployment.deployment_id} if strategy == ROTATION_STRATEGY_STOP_THEN_START else None

        candidate_acc = self.select_candidate_account(
            orchestrator=orchestrator,
            current_account_id=deployment.username,
            excluded_account_ids=failed_accounts,
            enable_gpu=is_gpu,
            exclude_deployment_ids=exclude_dep_ids,
        )

        if candidate_acc is None:
            # Try allowing current account if alternate accounts are unavailable
            candidate_acc = self.select_candidate_account(
                orchestrator=orchestrator,
                current_account_id=deployment.username,
                excluded_account_ids=set(deployment.failed_account_ids or []),
                enable_gpu=is_gpu,
                exclude_deployment_ids=exclude_dep_ids,
            )

        if candidate_acc is None:
            logger.warning(
                f"[PERSISTENT_ROTATION] No candidate account available for {deployment_id}. "
                f"Holding current session active until retry or expiration."
            )
            if deployment.rotation_attempt >= MAX_ROTATION_ATTEMPTS:
                deployment.rotation_status = "failed"
                deployment.last_rotation_result = "Exhausted all available accounts"
                self._release_rotation_lock(deployment_id, orchestrator)
                await orchestrator.websocket.broadcast({
                    "event": "persistent_rotation_failed",
                    "deployment_id": deployment_id,
                    "error": "No enabled account with credentials and available deployment capacity",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            else:
                deployment.rotation_status = "active"
                self._release_rotation_lock(deployment_id, orchestrator)
            orchestrator.save_state()
            return

        # Provision replacement session
        try:
            deployment.rotation_status = "provisioning"
            strategy = getattr(deployment, "rotation_strategy", ROTATION_STRATEGY_DRAIN)

            if strategy == ROTATION_STRATEGY_STOP_THEN_START:
                logger.info(f"[PERSISTENT_ROTATION] Strategy=stop_then_start: Terminating old session {deployment_id} first...")
                try:
                    await orchestrator.delete_deployment(deployment_id)
                except Exception as e:
                    logger.warning(f"Error stopping old deployment before start: {e}")

            logger.info(
                f"[PERSISTENT_ROTATION] Provisioning replacement for {deployment_id} on account {candidate_acc.username}..."
            )

            new_deployment = await orchestrator.create_deployment(
                account_id=candidate_acc.username,
                workload_type=getattr(deployment, "workload_type", WORKLOAD_TYPE_MODEL),
                workload_spec=deployment.workload_spec,
                model_repo=deployment.model_repo,
                model_file=deployment.model_file,
                model_name=deployment.model_name,
                mmproj_file=deployment.mmproj_file,
                config=deployment.config,
                enable_gpu=getattr(deployment, "enable_gpu", True),
                keep_alive=getattr(deployment, "keep_alive", False),
                is_persistent=True,
                is_public=getattr(deployment, "is_public", True),
                rotation_strategy=strategy,
                rotation_threshold_minutes=deployment.rotation_threshold_minutes,
                rotation_parent_id=deployment_id,
                failed_account_ids=list(failed_accounts),
            )

            deployment.rotation_target_id = new_deployment.deployment_id
            deployment.rotation_status = "validating"
            orchestrator.save_state()

            logger.info(
                f"[PERSISTENT_ROTATION] Replacement deployed: {new_deployment.deployment_id} "
                f"on {candidate_acc.username}. Validating health..."
            )

            await orchestrator.websocket.broadcast({
                "event": "persistent_rotation_started",
                "old_deployment_id": deployment_id,
                "new_deployment_id": new_deployment.deployment_id,
                "target_account_id": candidate_acc.username,
                "strategy": strategy,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        except Exception as e:
            logger.error(f"[PERSISTENT_ROTATION] Failed to launch replacement session for {deployment_id}: {e}")
            failed_list = list(deployment.failed_account_ids or [])
            failed_list.append(candidate_acc.account_id)
            deployment.failed_account_ids = failed_list

            if deployment.rotation_attempt >= MAX_ROTATION_ATTEMPTS:
                deployment.rotation_status = "failed"
                deployment.last_rotation_result = f"Failed to provision replacement: {e}"
                self._release_rotation_lock(deployment_id, orchestrator)
                await orchestrator.websocket.broadcast({
                    "event": "persistent_rotation_failed",
                    "deployment_id": deployment_id,
                    "error": str(e),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            else:
                deployment.rotation_status = "active"
                self._release_rotation_lock(deployment_id, orchestrator)
            orchestrator.save_state()

    async def _monitor_replacement(self, deployment: DeploymentState, orchestrator: Any) -> None:
        """Monitors replacement deployment health and performs handover when healthy."""
        target_id = deployment.rotation_target_id
        if not target_id or target_id not in orchestrator.deployments:
            logger.warning(f"[PERSISTENT_ROTATION] Replacement {target_id} disappeared. Resetting rotation state.")
            deployment.rotation_status = "active"
            deployment.rotation_target_id = None
            self._release_rotation_lock(deployment.deployment_id, orchestrator)
            orchestrator.save_state()
            return

        target_dep = orchestrator.deployments[target_id]
        status = target_dep.notebook_status

        # Check for timeout
        elapsed_provisioning = time.time() - (deployment.rotation_started_at or time.time())
        if elapsed_provisioning > PROVISIONING_TIMEOUT_SECONDS and status != "running":
            logger.warning(
                f"[PERSISTENT_ROTATION] Replacement {target_id} provisioning timed out ({elapsed_provisioning:.0f}s > {PROVISIONING_TIMEOUT_SECONDS}s)."
            )
            status = "error"
            target_dep.notebook_status = "error"
            target_dep.error_message = "Provisioning timed out before healthy startup"

        if status == "running":
            logger.info(
                f"[PERSISTENT_ROTATION] Replacement {target_id} is healthy & RUNNING! Executing handover..."
            )
            deployment.rotation_status = "handover"
            strategy = getattr(deployment, "rotation_strategy", ROTATION_STRATEGY_DRAIN)

            if strategy == ROTATION_STRATEGY_DRAIN:
                deployment.rotation_status = "draining"
                deployment.draining_since = time.time()
                logger.info(
                    f"[PERSISTENT_ROTATION] Old session {deployment.deployment_id} entering draining state "
                    f"(timeout={deployment.drain_timeout_seconds}s)..."
                )
            else:
                # Immediate retirement
                deployment.rotation_status = "retiring"
                await self._retire_old_deployment(deployment, orchestrator)

            target_dep.rotation_status = "none"
            target_dep.is_persistent = True
            # The replacement is now the canonical live session: hand it over to
            # the persistent auto-restart watchdog (it is no longer owned by
            # rotation).
            target_dep.rotation_managed = False
            orchestrator.save_state()

            await orchestrator.websocket.broadcast({
                "event": "persistent_rotation_handover",
                "old_deployment_id": deployment.deployment_id,
                "new_deployment_id": target_id,
                "strategy": strategy,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        elif status in ("error", "stopped", "completed"):
            logger.warning(
                f"[PERSISTENT_ROTATION] Replacement {target_id} failed with status {status}: {target_dep.error_message}"
            )
            failed_list = list(deployment.failed_account_ids or [])
            failed_list.append(target_dep.account_id)
            deployment.failed_account_ids = failed_list

            try:
                await orchestrator.delete_deployment(target_id)
            except Exception as e:
                logger.warning(f"Error cleaning up failed replacement {target_id}: {e}")

            deployment.rotation_target_id = None
            if deployment.rotation_attempt >= MAX_ROTATION_ATTEMPTS:
                deployment.rotation_status = "failed"
                deployment.last_rotation_result = f"Candidate {target_id} failed with {status}"
                self._release_rotation_lock(deployment.deployment_id, orchestrator)
                await orchestrator.websocket.broadcast({
                    "event": "persistent_rotation_failed",
                    "deployment_id": deployment.deployment_id,
                    "error": target_dep.error_message or f"Replacement failed with status {status}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            else:
                deployment.rotation_status = "active"
                self._release_rotation_lock(deployment.deployment_id, orchestrator)

            orchestrator.save_state()

    async def _handle_draining(self, deployment: DeploymentState, orchestrator: Any) -> None:
        """Handles graceful draining of in-flight work before deleting old kernel."""
        draining_elapsed = time.time() - (deployment.draining_since or time.time())
        drain_limit = deployment.drain_timeout_seconds or DEFAULT_DRAIN_TIMEOUT_SECONDS

        if draining_elapsed >= drain_limit or is_terminal_deployment_status(deployment.notebook_status):
            logger.info(
                f"[PERSISTENT_ROTATION] Draining complete for {deployment.deployment_id} "
                f"({draining_elapsed:.1f}s elapsed). Retiring session..."
            )
            deployment.rotation_status = "retiring"
            await self._retire_old_deployment(deployment, orchestrator)

    async def _retire_old_deployment(self, deployment: DeploymentState, orchestrator: Any) -> None:
        """Retires the old session and finalizes rotation."""
        dep_id = deployment.deployment_id
        target_id = deployment.rotation_target_id

        try:
            await orchestrator.delete_deployment(dep_id)
        except Exception as e:
            logger.warning(f"[PERSISTENT_ROTATION] Error stopping old kernel for {dep_id}: {e}")

        deployment.rotation_status = "completed"
        deployment.last_rotation_result = f"Successfully rotated to {target_id}"
        self._release_rotation_lock(dep_id, orchestrator)
        orchestrator.save_state()

        logger.info(f"[PERSISTENT_ROTATION] Rotation cycle completed: {dep_id} -> {target_id}")

        await orchestrator.websocket.broadcast({
            "event": "persistent_rotation_completed",
            "old_deployment_id": dep_id,
            "new_deployment_id": target_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    def recover_in_flight_rotations(self, orchestrator: Any) -> None:
        """
        Startup reconciliation: resumes tracking of rotations that were in-flight
        prior to orchestrator restart.
        """
        for deployment in orchestrator.deployments.values():
            if not getattr(deployment, "is_persistent", False):
                continue

            status = getattr(deployment, "rotation_status", "none")
            if status in ("triggered", "provisioning", "validating", "draining", "handover"):
                logger.info(
                    f"[PERSISTENT_ROTATION] Recovered in-flight rotation for deployment {deployment.deployment_id} "
                    f"(status={status}, target={deployment.rotation_target_id})"
                )
                self._acquire_rotation_lock(deployment.deployment_id, orchestrator)
