"""
accounts.py

Dedicated account management repository and service for Kaggle Inference Orchestrator.
Handles Redis-backed persistence, startup restoration, legacy configuration migration,
runtime synchronization, and secret masking for Kaggle accounts.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Set

from fastapi import HTTPException, status

# Alias in sys.modules for dual-import compatibility
if __name__ == "accounts":
    sys.modules.setdefault("Orchestrator.accounts", sys.modules["accounts"])
elif __name__ == "Orchestrator.accounts":
    sys.modules.setdefault("accounts", sys.modules["Orchestrator.accounts"])

try:
    from Orchestrator.config import (
        AccountState,
        DeploymentState,
        is_active_deployment_status,
    )
    from Orchestrator.state import RedisStore
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        is_active_deployment_status,
    )
    from state import RedisStore  # type: ignore

logger = logging.getLogger(__name__)


def mask_secret(secret: Optional[str], show_prefix: int = 5, show_suffix: int = 4) -> str:
    """Mask a secret string for safe display in logs and GUI."""
    if not secret:
        return ""
    if len(secret) <= (show_prefix + show_suffix):
        return "••••••••"
    return f"{secret[:show_prefix]}••••{secret[-show_suffix:]}"


def account_to_safe_dict(
    account: AccountState,
    orchestrator: Optional[Any] = None,
    max_deployments: Optional[int] = None,
) -> dict:
    """
    Converts an AccountState to a safe dictionary suitable for client responses.
    Never exposes raw API tokens.
    Exposes active_deployment_count, max_deployments, and at_capacity.
    """
    has_token = bool(account.kaggle_api_token and account.kaggle_api_token.strip())

    if orchestrator is not None:
        snap = orchestrator.account_capacity_snapshot(account.username)
        active_count = snap["active_deployment_count"]
        max_limit = snap["max_deployments"]
        at_capacity = snap["at_capacity"]
        active_deps = orchestrator.active_deployments_for_account(account.username)
        active_ids = [d.deployment_id for d in active_deps]
        primary_id = active_ids[0] if active_ids else None
    else:
        active_ids = list(getattr(account, "active_deployment_ids", []))
        if not active_ids and account.deployment is not None:
            if is_active_deployment_status(getattr(account.deployment, "notebook_status", None)):
                active_ids = [account.deployment.deployment_id]
        active_count = len(active_ids)
        max_limit = max_deployments if max_deployments is not None else 1
        at_capacity = active_count >= max_limit
        primary_id = account.active_deployment_id

    has_active = active_count > 0

    return {
        "username": account.username,
        "account_id": account.username,
        "kaggle_username": account.username,
        "has_api_token": has_token,
        "kaggle_token_configured": has_token,
        "masked_kaggle_api_token": mask_secret(account.kaggle_api_token, 5, 4) if has_token else "",
        "enabled": getattr(account, "enabled", True),
        "gpu_quota_total_seconds": getattr(account, "gpu_quota_total_seconds", 0) or 0,
        "gpu_quota_used_seconds": getattr(account, "gpu_quota_used_seconds", 0) or 0,
        "gpu_quota_remaining_seconds": getattr(account, "gpu_quota_remaining_seconds", 0) or 0,
        "gpu_quota_refresh_time": getattr(account, "gpu_quota_refresh_time", "") or "",
        "last_quota_update": getattr(account, "last_quota_update", 0) or 0,
        "session_status": getattr(account, "session_status", "unknown"),
        "session_last_verified": getattr(account, "session_last_verified", None),
        "session_next_reauth_after": getattr(account, "session_next_reauth_after", None),
        "session_last_auth_failure": getattr(account, "session_last_auth_failure", None),
        "has_deployment": has_active,
        "deployment_id": primary_id,
        "active_deployment_id": primary_id,
        "active_deployment_count": active_count,
        "max_deployments": max_limit,
        "at_capacity": at_capacity,
        "active_deployment_ids": active_ids,
    }


class AccountRepository:
    """
    Source of truth and storage manager for Orchestrator accounts.
    Backed by Redis with fallback to local persistent state.
    """

    def __init__(self, redis_store: Optional[RedisStore] = None):
        self.redis: Optional[RedisStore] = redis_store

    def serialize_accounts(self, accounts: Dict[str, AccountState]) -> List[dict]:
        """Convert AccountState map to serializable credential dicts."""
        result = []
        for acc in accounts.values():
            result.append({
                "username": acc.username,
                "kaggle_api_token": acc.kaggle_api_token or "",
                "enabled": getattr(acc, "enabled", True),
            })
        return result

    def persist_to_redis(self, accounts: Dict[str, AccountState]) -> bool:
        """Persist current accounts to Redis."""
        if not self.redis or not self.redis.available:
            logger.debug("Redis not available; skipping Redis account save.")
            return False
        try:
            payload = self.serialize_accounts(accounts)
            saved = self.redis.save_accounts(payload)
            if saved:
                logger.info(f"Persisted {len(payload)} account(s) to Redis.")
            else:
                logger.warning("Failed to persist accounts to Redis.")
            return saved
        except Exception as e:
            logger.error(f"Error persisting accounts to Redis: {e}")
            return False

    def load_from_redis(self) -> Optional[List[dict]]:
        """Load account credentials from Redis."""
        if not self.redis or not self.redis.available:
            return None
        try:
            data = self.redis.load_accounts()
            if data and isinstance(data, list):
                return data
        except Exception as e:
            logger.warning(f"Error loading accounts from Redis: {e}")
        return None

    def migrate_legacy_accounts_if_needed(
        self,
        legacy_accounts: List[dict],
        existing_redis_accounts: Optional[List[dict]] = None
    ) -> List[dict]:
        """
        Idempotently migrate accounts from legacy static config into Redis.
        If accounts already exist in Redis, preserves them and does NOT overwrite.
        """
        if not legacy_accounts:
            return existing_redis_accounts or []

        # Validate legacy structure
        validated_legacy: List[dict] = []
        for item in legacy_accounts:
            if not isinstance(item, dict):
                continue
            k_user = item.get("kaggle_username") or item.get("username") or item.get("account_id")
            if not k_user:
                continue
            username = str(k_user)
            validated_legacy.append({
                "username": username,
                "kaggle_api_token": str(item.get("kaggle_api_token") or ""),
                "enabled": bool(item.get("enabled", True)),
            })

        if not validated_legacy:
            return existing_redis_accounts or []

        # Check if Redis already has accounts
        if existing_redis_accounts:
            existing_ids = {a.get("username") for a in existing_redis_accounts}
            logger.info(
                f"Redis already contains {len(existing_redis_accounts)} account(s). "
                f"Preserving existing Redis accounts; no duplicate migration."
            )
            # Idempotently check if any legacy account is completely missing from Redis
            new_accounts = [a for a in validated_legacy if a.get("username") not in existing_ids]
            if new_accounts:
                logger.info(f"Adding {len(new_accounts)} previously unmigrated account(s) to Redis.")
                merged = list(existing_redis_accounts) + new_accounts
                if self.redis and self.redis.available:
                    self.redis.save_accounts(merged)
                return merged
            return existing_redis_accounts

        # Redis has no accounts, perform first-time migration
        logger.info(
            f"Migrating {len(validated_legacy)} account(s) from legacy configuration into Redis..."
        )
        if self.redis and self.redis.available:
            self.redis.save_accounts(validated_legacy)
            logger.info("Legacy accounts successfully migrated to Redis.")
        return validated_legacy

    def restore_and_sync(
        self,
        fallback_accounts: Optional[Dict[str, AccountState]] = None,
        legacy_accounts_config: Optional[List[dict]] = None,
    ) -> Dict[str, AccountState]:
        """
        Restores accounts on startup according to the hierarchy:
        1. Redis accounts (primary source of truth)
        2. Idempotent legacy config migration (if Redis was empty)
        3. Fallback to state manager in-memory / disk cache (if Redis unavailable)
        """
        redis_accounts = self.load_from_redis()

        # Handle legacy migration if needed
        active_creds_list: List[dict] = []
        if legacy_accounts_config:
            active_creds_list = self.migrate_legacy_accounts_if_needed(
                legacy_accounts_config, redis_accounts
            )
        elif redis_accounts is not None:
            active_creds_list = redis_accounts

        accounts: Dict[str, AccountState] = {}

        if active_creds_list:
            logger.info(f"Restoring {len(active_creds_list)} account(s) from runtime storage...")
            for item in active_creds_list:
                user = item.get("username") or item.get("kaggle_username") or item.get("account_id")
                if not user:
                    continue

                # Preserve quota/session info from fallback if present
                existing = (fallback_accounts or {}).get(user)
                accounts[user] = AccountState(
                    username=user,
                    kaggle_api_token=item.get("kaggle_api_token") or (existing.kaggle_api_token if existing else ""),
                    gpu_quota_total_seconds=existing.gpu_quota_total_seconds if existing else 0,
                    gpu_quota_used_seconds=existing.gpu_quota_used_seconds if existing else 0,
                    gpu_quota_remaining_seconds=existing.gpu_quota_remaining_seconds if existing else 0,
                    gpu_quota_refresh_time=existing.gpu_quota_refresh_time if existing else "",
                    last_quota_update=existing.last_quota_update if existing else 0,
                    deployment=existing.deployment if (existing and existing.deployment and is_active_deployment_status(getattr(existing.deployment, "notebook_status", None))) else None,
                    active_deployment_ids=list(existing.active_deployment_ids) if existing else None,
                    session_status=existing.session_status if existing else "unknown",
                    session_last_verified=existing.session_last_verified if existing else None,
                    session_next_reauth_after=existing.session_next_reauth_after if existing else None,
                    session_last_auth_failure=existing.session_last_auth_failure if existing else None,
                    enabled=bool(item.get("enabled", getattr(existing, "enabled", True) if existing else True)),
                )
            logger.info(f"Successfully restored {len(accounts)} account(s).")
        elif fallback_accounts:
            logger.info(
                f"No Redis accounts found. Using {len(fallback_accounts)} account(s) from local state."
            )
            accounts = dict(fallback_accounts)
            if self.redis and self.redis.available:
                self.persist_to_redis(accounts)
        else:
            logger.info("No existing accounts found; starting with empty accounts list.")

        return accounts

    def add_account(
        self,
        account_data: dict,
        current_accounts: Dict[str, AccountState]
    ) -> AccountState:
        """Add a new account with username (Kaggle username) and API token and persist."""
        user = (account_data.get("username") or account_data.get("kaggle_username") or account_data.get("account_id") or "").strip()
        token = (account_data.get("kaggle_api_token") or account_data.get("token") or "").strip()
        enabled = bool(account_data.get("enabled", True))

        if not user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Kaggle username is required."
            )

        if user in current_accounts:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Account '{user}' already exists."
            )

        new_account = AccountState(
            username=user,
            kaggle_api_token=token,
            gpu_quota_total_seconds=0,
            gpu_quota_used_seconds=0,
            gpu_quota_remaining_seconds=0,
            gpu_quota_refresh_time="",
            last_quota_update=0,
            enabled=enabled,
        )

        current_accounts[user] = new_account
        self.persist_to_redis(current_accounts)
        return new_account

    def update_account(
        self,
        username: str,
        update_data: dict,
        current_accounts: Dict[str, AccountState]
    ) -> AccountState:
        """Update an existing account's token or status and persist."""
        if username not in current_accounts:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Account '{username}' not found."
            )

        account = current_accounts[username]

        if "username" in update_data and update_data["username"] is not None:
            new_name = str(update_data["username"]).strip()
            if new_name and new_name != username:
                old_name = username
                del current_accounts[old_name]
                account.username = new_name
                current_accounts[new_name] = account
                username = new_name
                # Clean up legacy Redis session/quota keys for the old name
                if self.redis and self.redis.available:
                    try:
                        self.redis.delete_session(old_name)
                        self.redis.delete_quota(old_name)
                    except Exception as e:
                        logger.warning(f"Failed to clean up old Redis session/quota for {old_name}: {e}")

        # Only update API token if a new non-empty value different from the unchanged sentinel is provided
        if "kaggle_api_token" in update_data:
            tok = update_data["kaggle_api_token"]
            if tok is not None and tok != "" and tok != "__UNCHANGED__":
                account.kaggle_api_token = str(tok).strip()

        if "enabled" in update_data and update_data["enabled"] is not None:
            account.enabled = bool(update_data["enabled"])

        self.persist_to_redis(current_accounts)
        return account

    def delete_account(
        self,
        username: str,
        current_accounts: Dict[str, AccountState],
        current_deployments: Optional[Dict[str, DeploymentState]] = None,
        account_deployments_index: Optional[Dict[str, Set[str]]] = None,
    ) -> bool:
        """Delete an account from the manager and persist."""
        if username not in current_accounts:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Account '{username}' not found."
            )

        # Check if account has an active deployment
        if current_deployments:
            for dep in current_deployments.values():
                dep_account = getattr(dep, "account_id", None) or getattr(dep, "username", None)
                if dep_account == username and is_active_deployment_status(getattr(dep, "notebook_status", None)):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Cannot delete account '{username}' while deployment '{dep.deployment_id}' is active. Stop the deployment first."
                    )

        del current_accounts[username]
        if account_deployments_index is not None:
            account_deployments_index.pop(username, None)
        self.persist_to_redis(current_accounts)

        # Clean up Redis session and quota if available
        if self.redis and self.redis.available:
            try:
                self.redis.delete_session(username)
                self.redis.delete_quota(username)
            except Exception as e:
                logger.warning(f"Failed to delete session/quota for {username} from Redis: {e}")

        return True
