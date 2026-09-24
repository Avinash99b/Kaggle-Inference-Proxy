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
    from Orchestrator.config import AccountState, DeploymentState
    from Orchestrator.state import RedisStore
except (ImportError, ValueError):
    from config import AccountState, DeploymentState  # type: ignore
    from state import RedisStore  # type: ignore

logger = logging.getLogger(__name__)


def mask_secret(secret: Optional[str], show_prefix: int = 5, show_suffix: int = 4) -> str:
    """Mask a secret string for safe display in logs and GUI."""
    if not secret:
        return ""
    if len(secret) <= (show_prefix + show_suffix):
        return "••••••••"
    return f"{secret[:show_prefix]}••••{secret[-show_suffix:]}"


def account_to_safe_dict(account: AccountState) -> dict:
    """
    Converts an AccountState to a safe dictionary suitable for client responses.
    Never exposes raw passwords or raw API tokens.
    """
    has_password = bool(account.password and account.password.strip())
    has_token = bool(account.kaggle_api_token and account.kaggle_api_token.strip())
    has_active = account.deployment is not None and getattr(account.deployment, "notebook_status", "") not in ("stopped", "completed", "complete", "error")

    return {
        "account_id": account.account_id,
        "username": account.username or "",
        "password_configured": has_password,
        "masked_password": "••••••••" if has_password else "",
        "kaggle_username": account.kaggle_username or "",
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
                "account_id": acc.account_id,
                "username": acc.username or "",
                "password": acc.password or "",
                "kaggle_username": acc.kaggle_username or acc.account_id,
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
            k_user = item.get("kaggle_username") or item.get("username")
            if not k_user:
                continue
            account_id = str(k_user)
            validated_legacy.append({
                "account_id": account_id,
                "username": str(item.get("username") or ""),
                "password": str(item.get("password") or ""),
                "kaggle_username": account_id,
                "kaggle_api_token": str(item.get("kaggle_api_token") or ""),
                "enabled": bool(item.get("enabled", True)),
            })

        if not validated_legacy:
            return existing_redis_accounts or []

        # Check if Redis already has accounts
        if existing_redis_accounts:
            existing_ids = {a.get("account_id") for a in existing_redis_accounts}
            logger.info(
                f"Redis already contains {len(existing_redis_accounts)} account(s). "
                f"Preserving existing Redis accounts; no duplicate migration."
            )
            # Idempotently check if any legacy account is completely missing from Redis
            new_accounts = [a for a in validated_legacy if a.get("account_id") not in existing_ids]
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
                acc_id = item.get("account_id") or item.get("kaggle_username") or item.get("username")
                if not acc_id:
                    continue

                # Preserve quota/session info from fallback if present
                existing = (fallback_accounts or {}).get(acc_id)
                accounts[acc_id] = AccountState(
                    account_id=acc_id,
                    username=item.get("username") or (existing.username if existing else ""),
                    password=item.get("password") or (existing.password if existing else ""),
                    kaggle_username=item.get("kaggle_username") or acc_id,
                    kaggle_api_token=item.get("kaggle_api_token") or (existing.kaggle_api_token if existing else ""),
                    gpu_quota_total_seconds=existing.gpu_quota_total_seconds if existing else 0,
                    gpu_quota_used_seconds=existing.gpu_quota_used_seconds if existing else 0,
                    gpu_quota_remaining_seconds=existing.gpu_quota_remaining_seconds if existing else 0,
                    gpu_quota_refresh_time=existing.gpu_quota_refresh_time if existing else "",
                    last_quota_update=existing.last_quota_update if existing else 0,
                    deployment=existing.deployment if (existing and existing.deployment and getattr(existing.deployment, "notebook_status", "") not in ("stopped", "completed", "complete", "error")) else None,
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
        """Add a new account to the manager and persist."""
        k_user = (account_data.get("kaggle_username") or "").strip()
        user = (account_data.get("username") or "").strip()
        pwd = account_data.get("password") or ""
        token = (account_data.get("kaggle_api_token") or "").strip()
        enabled = bool(account_data.get("enabled", True))

        account_id = (account_data.get("account_id") or k_user or user).strip()
        if not account_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Account ID or kaggle_username is required."
            )
        if not user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Login username is required."
            )
        if not k_user:
            k_user = account_id

        if account_id in current_accounts:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Account with ID '{account_id}' already exists."
            )

        new_account = AccountState(
            account_id=account_id,
            username=user,
            password=pwd,
            kaggle_username=k_user,
            kaggle_api_token=token,
            gpu_quota_total_seconds=0,
            gpu_quota_used_seconds=0,
            gpu_quota_remaining_seconds=0,
            gpu_quota_refresh_time="",
            last_quota_update=0,
            enabled=enabled,
        )

        current_accounts[account_id] = new_account
        self.persist_to_redis(current_accounts)
        return new_account

    def update_account(
        self,
        account_id: str,
        update_data: dict,
        current_accounts: Dict[str, AccountState]
    ) -> AccountState:
        """Update an existing account's credentials or status and persist."""
        if account_id not in current_accounts:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Account '{account_id}' not found."
            )

        account = current_accounts[account_id]

        if "username" in update_data and update_data["username"] is not None:
            account.username = str(update_data["username"]).strip()

        if "kaggle_username" in update_data and update_data["kaggle_username"] is not None:
            account.kaggle_username = str(update_data["kaggle_username"]).strip()

        # Only update password if a new non-empty value different from the unchanged sentinel is provided
        if "password" in update_data:
            pwd = update_data["password"]
            if pwd is not None and pwd != "" and pwd != "__UNCHANGED__":
                account.password = str(pwd)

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
        account_id: str,
        current_accounts: Dict[str, AccountState],
        current_deployments: Optional[Dict[str, DeploymentState]] = None,
    ) -> bool:
        """Delete an account from the manager and persist."""
        if account_id not in current_accounts:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Account '{account_id}' not found."
            )

        # Check if account has an active deployment
        if current_deployments:
            for dep in current_deployments.values():
                if dep.account_id == account_id and dep.notebook_status in ("running", "created", "creating", "idle"):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Cannot delete account '{account_id}' while deployment '{dep.deployment_id}' is active. Stop the deployment first."
                    )

        del current_accounts[account_id]
        self.persist_to_redis(current_accounts)

        # Clean up Redis session and quota if available
        if self.redis and self.redis.available:
            try:
                self.redis.delete_session(account_id)
                self.redis.delete_quota(account_id)
            except Exception as e:
                logger.warning(f"Failed to delete session/quota for {account_id} from Redis: {e}")

        return True
