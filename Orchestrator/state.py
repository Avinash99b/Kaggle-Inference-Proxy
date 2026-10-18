"""
state.py

Persistence layer for Kaggle Inference Orchestrator:
- RedisStore: Redis-backed session, quota, and deployment cache.
- StateManager: Local orchestrator_state.json persistence.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Alias in sys.modules for dual-import compatibility
if __name__ == "state":
    sys.modules.setdefault("Orchestrator.state", sys.modules["state"])
elif __name__ == "Orchestrator.state":
    sys.modules.setdefault("state", sys.modules["Orchestrator.state"])

try:
    from Orchestrator.config import (
        AccountState,
        DeploymentState,
        DEPLOYMENT_REDIS_KEY_PREFIX,
        DEPLOYMENT_REDIS_TTL_SECONDS,
        QUOTA_REDIS_KEY_PREFIX,
        QUOTA_REDIS_TTL_SECONDS,
        SESSION_REDIS_KEY_PREFIX,
        SESSION_REDIS_TTL_SECONDS,
        REDIS_KEY_SUFFIX,
        STATE_FILE,
        _json_safe_default,
        canonical_notebook_status,
        is_active_deployment_status,
    )
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        DEPLOYMENT_REDIS_KEY_PREFIX,
        DEPLOYMENT_REDIS_TTL_SECONDS,
        QUOTA_REDIS_KEY_PREFIX,
        QUOTA_REDIS_TTL_SECONDS,
        SESSION_REDIS_KEY_PREFIX,
        SESSION_REDIS_TTL_SECONDS,
        REDIS_KEY_SUFFIX,
        STATE_FILE,
        _json_safe_default,
        canonical_notebook_status,
        is_active_deployment_status,
    )

logger = logging.getLogger(__name__)


class RedisStore:
    """
    Minimal Redis-backed JSON key/value store for Kaggle login sessions
    (Playwright storage_state) and quota snapshots, so a restarted
    orchestrator reuses its last known sessions instead of logging into
    every account headlessly again.

    Fully optional: when no `redis_url` is configured (or Redis is
    unreachable/absent) every operation is a graceful no-op and the
    orchestrator falls back to the in-memory startup-login model.
    """

    def __init__(self, url: Optional[str] = None):
        self.url = url or None
        self._client = None
        self._disabled = False
        self._lock = threading.Lock()

    def _connect(self):
        """Lazily creates the redis client on first use. Never raises."""
        if self._client is not None or self._disabled:
            return self._client
        if not self.url:
            self._disabled = True
            return None
        try:
            import redis as redis_lib

            with self._lock:
                if self._client is None and not self._disabled:
                    client = redis_lib.Redis.from_url(
                        self.url,
                        decode_responses=True,
                        socket_connect_timeout=5,
                        socket_timeout=5,
                    )
                    client.ping()
                    self._client = client
        except Exception as e:
            logger.warning(f"RedisStore: disabled (could not connect to {self.url}): {e}")
            self._client = None
            self._disabled = True
        return self._client

    @property
    def available(self) -> bool:
        return self._connect() is not None

    # -- key namespaces ---------------------------------------------------

    @staticmethod
    def session_key(account_id: str) -> str:
        return f"{SESSION_REDIS_KEY_PREFIX}:{account_id}"

    @staticmethod
    def quota_key(account_id: str) -> str:
        return f"{QUOTA_REDIS_KEY_PREFIX}:{account_id}"

    @staticmethod
    def deployment_key(deployment_id: str) -> str:
        return f"{DEPLOYMENT_REDIS_KEY_PREFIX}:{deployment_id}"

    # -- low-level JSON get/set -------------------------------------------

    def get(self, key: str) -> Optional[str]:
        client = self._connect()
        if client is None:
            return None
        try:
            val = client.get(key)
            if val is None:
                return None
            if isinstance(val, bytes):
                return val.decode("utf-8")
            return str(val)
        except Exception as e:
            logger.warning(f"RedisStore: get {key} failed: {e}")
            return None

    def set(self, key: str, value: str, ttl: Optional[int] = None) -> bool:
        client = self._connect()
        if client is None:
            return False
        try:
            kwargs = {}
            if ttl is not None:
                kwargs["ex"] = ttl
            client.set(key, value, **kwargs)
            return True
        except Exception as e:
            logger.warning(f"RedisStore: set {key} failed: {e}")
            return False

    def get_json(self, key: str) -> Optional[Any]:
        client = self._connect()
        if client is None:
            return None
        try:
            raw = client.get(key)
            if not raw:
                return None
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"RedisStore: get {key} failed: {e}")
            return None

    def set_json(self, key: str, value: Any, ttl: Optional[int] = SESSION_REDIS_TTL_SECONDS) -> bool:
        client = self._connect()
        if client is None:
            return False
        try:
            kwargs = {}
            if ttl is not None:
                kwargs["ex"] = ttl
            client.set(key, json.dumps(value, default=_json_safe_default), **kwargs)
            return True
        except Exception as e:
            logger.warning(f"RedisStore: set {key} failed: {e}")
            return False

    def delete(self, key: str) -> bool:
        client = self._connect()
        if client is None:
            return False
        try:
            client.delete(key)
            return True
        except Exception as e:
            logger.warning(f"RedisStore: delete {key} failed: {e}")
            return False

    # -- account creds ------------------------------------------------------

    @staticmethod
    def accounts_key() -> str:
        return f"orchestrator-accounts-{REDIS_KEY_SUFFIX}"

    def save_account_creds(self, creds: Any) -> bool:
        """Seeds account credentials list into Redis key 'account_creds' (no TTL)."""
        return self.set_json("account_creds", creds, ttl=None)

    def load_account_creds(self) -> Optional[Any]:
        """Loads account credentials from Redis key 'account_creds'."""
        return self.get_json("account_creds")

    def save_accounts(self, accounts: List[dict]) -> bool:
        """Saves account credentials list into Redis under both primary key and legacy account_creds (no TTL)."""
        ok1 = self.set_json(self.accounts_key(), accounts, ttl=None)
        ok2 = self.set_json("account_creds", accounts, ttl=None)
        return ok1 or ok2

    def load_accounts(self) -> Optional[List[dict]]:
        """Loads account credentials list from Redis, checking primary key first then account_creds."""
        data = self.get_json(self.accounts_key())
        if data is None:
            data = self.get_json("account_creds")
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            return list(data.values())
        return None

    # -- sessions ----------------------------------------------------------

    def load_session(self, account_id: str) -> Optional[dict]:
        return self.get_json(self.session_key(account_id))

    def save_session(self, account_id: str, session: dict) -> bool:
        return self.set_json(self.session_key(account_id), session)

    def delete_session(self, account_id: str) -> bool:
        return self.delete(self.session_key(account_id))

    # -- quotas -------------------------------------------------------------

    def load_quota(self, account_id: str) -> Optional[dict]:
        return self.get_json(self.quota_key(account_id))

    def save_quota(self, account_id: str, quota: dict) -> bool:
        return self.set_json(self.quota_key(account_id), quota, ttl=QUOTA_REDIS_TTL_SECONDS)

    def delete_quota(self, account_id: str) -> bool:
        return self.delete(self.quota_key(account_id))

    # -- deployments ----------------------------------------------------------

    def save_deployment(
        self, deployment_id: str, deployment: dict, ttl: Optional[int] = None
    ) -> bool:
        return self.set_json(
            self.deployment_key(deployment_id),
            deployment,
            ttl=ttl if ttl is not None else DEPLOYMENT_REDIS_TTL_SECONDS,
        )

    def load_deployment(self, deployment_id: str) -> Optional[dict]:
        return self.get_json(self.deployment_key(deployment_id))

    def delete_deployment(self, deployment_id: str) -> bool:
        return self.delete(self.deployment_key(deployment_id))

    def load_all_deployments(self) -> Dict[str, dict]:
        """Load all deployments from Redis by scanning the prefix."""
        if self._client is None:
            return {}
        try:
            prefix = f"{DEPLOYMENT_REDIS_KEY_PREFIX}:*"
            keys = self._client.keys(prefix)
            if not keys:
                return {}
            deployments = {}
            for key in keys:
                raw = self._client.get(key)
                if raw:
                    try:
                        dep_data = json.loads(raw)
                        dep_id = dep_data.get("deployment_id") or key.split(":")[-1]
                        deployments[dep_id] = dep_data
                    except Exception:
                        pass
            return deployments
        except Exception as e:
            logger.warning(f"RedisStore: load_all_deployments failed: {e}")
            return {}

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        self._disabled = True


class StateManager:
    """Manages orchestrator_state.json persistence."""

    def __init__(self, state_file: str = STATE_FILE):
        self.state_file = Path(state_file)

    def load(self) -> Tuple[Dict[str, AccountState], Dict[str, DeploymentState], dict]:
        """Loads state; quota fields are always reset, never trusted from disk."""
        if not self.state_file.exists():
            return {}, {}, {}

        try:
            with open(self.state_file, 'r') as f:
                data = json.load(f)

            accounts: Dict[str, AccountState] = {}
            deployments: Dict[str, DeploymentState] = {}

            for account_id, account_data in data.get("accounts", {}).items():
                deployment_data = account_data.pop("deployment", None)

                account_data["username"] = account_data.get("username") or account_data.get("kaggle_username") or account_data.get("account_id") or account_id
                account_data["gpu_quota_total_seconds"] = 0
                account_data["gpu_quota_used_seconds"] = 0
                account_data["gpu_quota_remaining_seconds"] = 0
                account_data["gpu_quota_refresh_time"] = ""
                account_data["last_quota_update"] = 0
                account_data.setdefault("kaggle_api_token", "")
                account_data.setdefault("enabled", True)
                account_data["session_status"] = "unknown"
                account_data["session_last_verified"] = None
                account_data["session_next_reauth_after"] = None
                account_data["session_last_auth_failure"] = None

                account_fields = {f.name for f in fields(AccountState)}
                dep_fields = {f.name for f in fields(DeploymentState)}

                filtered_acc_data = {k: v for k, v in account_data.items() if k in account_fields}
                account = AccountState(**filtered_acc_data)

                if deployment_data:
                    if "notebook_status" in deployment_data:
                        # Canonicalise on load so a record persisted with a raw
                        # Kaggle status (e.g. "CANCEL_ACKNOWLEDGED") stops
                        # occupying its account's deployment slot immediately,
                        # without waiting for the next Kaggle status poll.
                        deployment_data["notebook_status"] = canonical_notebook_status(
                            deployment_data["notebook_status"]
                        )
                    filtered_dep_data = {k: v for k, v in deployment_data.items() if k in dep_fields}
                    loaded_dep = DeploymentState(**filtered_dep_data)
                    if is_active_deployment_status(loaded_dep.notebook_status):
                        account.deployment = loaded_dep
                        if loaded_dep.deployment_id not in account.active_deployment_ids:
                            account.active_deployment_ids.append(loaded_dep.deployment_id)
                    else:
                        account.deployment = None

                accounts[account_id] = account

            for dep_id, dep_data in data.get("deployments", {}).items():
                if "notebook_status" in dep_data:
                    # Same healing as the file-backed load: a persisted raw
                    # Kaggle status must not pin the account's slot.
                    dep_data["notebook_status"] = canonical_notebook_status(dep_data["notebook_status"])
                dep_fields = {f.name for f in fields(DeploymentState)}
                filtered_dep_data = {k: v for k, v in dep_data.items() if k in dep_fields}
                deployments[dep_id] = DeploymentState(**filtered_dep_data)

            settings = data.get("settings", {})
            if not isinstance(settings, dict):
                settings = {}
            logger.info(f"Loaded state: {len(accounts)} accounts, {len(deployments)} deployments")
            return accounts, deployments, settings

        except Exception as e:
            logger.warning(f"Failed to load state: {e}. Starting fresh.")
            return {}, {}, {}

    def save(
        self,
        accounts: Dict[str, AccountState],
        deployments: Dict[str, DeploymentState],
        settings: Optional[dict] = None
    ) -> None:
        """Save state to file."""
        try:
            data = {
                "last_updated": time.time(),
                "accounts": {},
                "deployments": {},
                "settings": settings or {},
            }

            for account_id, account in accounts.items():
                account_dict = asdict(account)
                if account.deployment:
                    account_dict["deployment"] = asdict(account.deployment)
                data["accounts"][account_id] = account_dict

            for dep_id, deployment in deployments.items():
                data["deployments"][dep_id] = asdict(deployment)

            with open(self.state_file, 'w') as f:
                json.dump(data, f, indent=2, default=_json_safe_default)

            logger.debug(f"State saved to {self.state_file}")

        except Exception as e:
            logger.error(f"Failed to save state: {e}")
