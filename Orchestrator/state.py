"""
state.py

Persistence layer for Kaggle Inference Orchestrator:
- RedisStore: Redis-backed quota and deployment cache.
- StateManager: Local orchestrator_state.json persistence.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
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
        REDIS_KEY_SUFFIX,
        STATE_FILE,
        _json_safe_default,
        canonical_notebook_status,
        is_active_deployment_status,
    )

logger = logging.getLogger(__name__)


class RedisStore:
    """
    Minimal Redis-backed JSON key/value store for Kaggle quota snapshots,
    accounts, and deployment records, so a restarted orchestrator reuses its
    last known state instead of starting cold.

    Fully optional: when no `redis_url` is configured (or Redis is
    unreachable/absent) every operation is a graceful no-op and the
    orchestrator falls back to local state persistence.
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

    def set_json(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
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

    @staticmethod
    def accounts_initialized_key() -> str:
        """Key holding the one-way 'accounts seeded into Redis' marker (no TTL)."""
        return f"orchestrator-accounts-initialized-{REDIS_KEY_SUFFIX}"

    def accounts_key_exists(self) -> bool:
        """True when an accounts list is actually present in Redis.

        Checks the primary key and the legacy ``account_creds`` key. An empty
        list counts as present: it is the persisted result of deleting every
        account and must not be confused with "never initialized".
        """
        if self.get(self.accounts_key()) is not None:
            return True
        return self.get("account_creds") is not None

    def accounts_initialized(self) -> bool:
        """True once accounts have been seeded into Redis at least once.

        The explicit marker is preferred, but the mere presence of an accounts
        key (even storing an empty list) is also treated as initialization so
        the first start after this change does not re-import the legacy config
        even though the marker was written by a previous version.
        """
        if self.get(self.accounts_initialized_key()) is not None:
            return True
        return self.accounts_key_exists()

    def mark_accounts_initialized(self) -> None:
        """Records that accounts have been initialized in Redis (no TTL)."""
        self.set(self.accounts_initialized_key(), "1", ttl=None)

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
        if ok1 or ok2:
            # Recording the accounts list is itself proof of initialization:
            # from now on the legacy static config must never be re-imported.
            self.mark_accounts_initialized()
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

    def save_deployments_batch(
        self, deployments: Dict[str, dict], ttl: Optional[int] = None
    ) -> bool:
        """Saves multiple deployments to Redis using pipelining in a single round-trip."""
        if self._client is None or self._disabled:
            return False
        effective_ttl = ttl if ttl is not None else DEPLOYMENT_REDIS_TTL_SECONDS
        try:
            if hasattr(self._client, "pipeline"):
                pipe = self._client.pipeline(transaction=False)
                for dep_id, deployment in deployments.items():
                    key = self.deployment_key(dep_id)
                    val = json.dumps(deployment, default=_json_safe_default)
                    if effective_ttl:
                        pipe.set(key, val, ex=effective_ttl)
                    else:
                        pipe.set(key, val)
                pipe.execute()
                return True
            else:
                for dep_id, deployment in deployments.items():
                    self.save_deployment(dep_id, deployment, ttl=effective_ttl)
                return True
        except Exception as e:
            logger.warning(f"RedisStore: save_deployments_batch failed: {e}")
            return False

    def load_deployment(self, deployment_id: str) -> Optional[dict]:
        return self.get_json(self.deployment_key(deployment_id))

    def delete_deployment(self, deployment_id: str) -> bool:
        return self.delete(self.deployment_key(deployment_id))

    def load_all_deployments(self) -> Dict[str, dict]:
        """Load all deployments from Redis using scan_iter and mget batch fetching."""
        if self._client is None or self._disabled:
            return {}
        try:
            prefix = f"{DEPLOYMENT_REDIS_KEY_PREFIX}:*"
            if hasattr(self._client, "scan_iter"):
                keys = list(self._client.scan_iter(match=prefix, count=100))
            else:
                keys = self._client.keys(prefix)
            if not keys:
                return {}
            deployments = {}
            if hasattr(self._client, "mget"):
                raw_list = self._client.mget(keys)
                for key, raw in zip(keys, raw_list):
                    if raw:
                        key_str = key.decode("utf-8") if isinstance(key, bytes) else str(key)
                        try:
                            dep_data = json.loads(raw)
                            dep_id = dep_data.get("deployment_id") or key_str.split(":")[-1]
                            deployments[dep_id] = dep_data
                        except Exception as e:
                            # Corrupt record: skip it, but name the key so the
                            # problem is diagnosable. Never print the raw value
                            # (it could carry secrets).
                            logger.warning(
                                f"RedisStore: skipping corrupt deployment record "
                                f"at {key_str}: {e}"
                            )
            else:
                for key in keys:
                    raw = self._client.get(key)
                    if raw:
                        key_str = key.decode("utf-8") if isinstance(key, bytes) else str(key)
                        try:
                            dep_data = json.loads(raw)
                            dep_id = dep_data.get("deployment_id") or key_str.split(":")[-1]
                            deployments[dep_id] = dep_data
                        except Exception as e:
                            logger.warning(
                                f"RedisStore: skipping corrupt deployment record "
                                f"at {key_str}: {e}"
                            )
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
        self._save_lock = threading.Lock()
        self._last_written_revision: int = 0

    def load(self) -> Tuple[Optional[Dict[str, AccountState]], Dict[str, DeploymentState], dict]:
        """Loads state; quota fields are always reset, never trusted from disk.

        The accounts component is ``None`` when no local state file exists, so
        callers can distinguish "no local state at all" from "the state file
        exists but every account was deleted" (an empty dict). Deployments and
        settings always come back as dicts.
        """
        if not self.state_file.exists():
            return None, {}, {}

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
        settings: Optional[dict] = None,
        indent: Optional[int] = None,
        revision: Optional[int] = None,
    ) -> bool:
        """Save state to file atomically without indent serialization overhead."""
        accounts_data = {}
        for account_id, account in accounts.items():
            account_dict = asdict(account)
            if account.deployment:
                account_dict["deployment"] = asdict(account.deployment)
            accounts_data[account_id] = account_dict

        deployments_data = {
            dep_id: asdict(deployment)
            for dep_id, deployment in deployments.items()
        }
        return self.save_data(accounts_data, deployments_data, settings=settings, indent=indent, revision=revision)

    def save_data(
        self,
        accounts_data: Dict[str, dict],
        deployments_data: Dict[str, dict],
        settings: Optional[dict] = None,
        indent: Optional[int] = None,
        revision: Optional[int] = None,
    ) -> bool:
        """Saves pre-serialized data dictionaries to disk atomically with unique temp files.

        Guards against out-of-order overwrites: drops any write whose revision is older
        than the most recent revision written to disk.
        """
        try:
            with self._save_lock:
                if revision is not None and revision < self._last_written_revision:
                    logger.debug(
                        f"Dropping stale state save (rev {revision} < last written {self._last_written_revision})"
                    )
                    return False

                data = {
                    "last_updated": time.time(),
                    "revision": revision,
                    "accounts": accounts_data,
                    "deployments": deployments_data,
                    "settings": settings or {},
                }

                state_path = str(self.state_file)
                state_dir = os.path.dirname(os.path.abspath(state_path))
                os.makedirs(state_dir, exist_ok=True)
                temp_file = os.path.join(state_dir, f".state_{uuid.uuid4().hex}.tmp")
                try:
                    with open(temp_file, 'w') as f:
                        if indent is not None:
                            json.dump(data, f, indent=indent, default=_json_safe_default)
                        else:
                            json.dump(data, f, separators=(',', ':'), default=_json_safe_default)
                    os.replace(temp_file, state_path)
                    if revision is not None:
                        self._last_written_revision = max(self._last_written_revision, revision)
                    else:
                        self._last_written_revision += 1
                except Exception:
                    if os.path.exists(temp_file):
                        try:
                            os.remove(temp_file)
                        except OSError:
                            pass
                    raise

            logger.debug(f"State saved to {self.state_file} (rev {revision})")
            return True

        except Exception as e:
            logger.error(f"Failed to save state: {e}")
            return False
