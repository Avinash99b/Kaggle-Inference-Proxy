"""
kaggle_auth.py

Kaggle authentication and API integration:
- KaggleService: Official Kaggle API client (kernel push/status/delete/list) with lazy per-call auth.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime
import json
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

# Alias in sys.modules for dual-import compatibility
if __name__ == "kaggle_auth":
    sys.modules.setdefault("Orchestrator.kaggle_auth", sys.modules["kaggle_auth"])
elif __name__ == "Orchestrator.kaggle_auth":
    sys.modules.setdefault("kaggle_auth", sys.modules["Orchestrator.kaggle_auth"])

try:
    from Orchestrator.config import (
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        KERNELS_WORKDIR,
        NOTEBOOK_SLUG_PREFIX,
        VALID_MACHINE_SHAPES,
        canonical_notebook_status,
    )
    from Orchestrator.state import RedisStore
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        KERNELS_WORKDIR,
        NOTEBOOK_SLUG_PREFIX,
        VALID_MACHINE_SHAPES,
        canonical_notebook_status,
    )
    from state import RedisStore  # type: ignore

logger = logging.getLogger(__name__)


class KaggleClientSetupError(RuntimeError):
    """Raised when the *shared* Kaggle client cannot be imported/constructed.

    This is a systemic (orchestrator-wide) fault, not scoped to a single
    account: every account would fail identically. Callers must let it
    propagate so a bulk job aborts instead of retrying it on every account.
    """


class KaggleAccountOperationError(Exception):
    """Raised when a Kaggle operation fails for one *specific* account.

    Covers account-scoped conditions only:

    - the account has no usable credentials / Kaggle rejects authentication;
    - the Kaggle API rejects the push (``kernels_push``)
      or reports an error for the kernel.

    It deliberately does NOT cover local filesystem writes, JSON
    serialization, or shared client setup — those remain systemic so callers
    (notably the bulk runner) can distinguish "this account is bad" from "the
    orchestrator is bad".
    """

    def __init__(self, detail: str, *, account_id: Optional[str] = None):
        super().__init__(detail)
        self.detail = detail
        self.account_id = account_id


class KaggleService:
    """
    Kaggle API integration, lazy-loaded per call.
    """

    _KAGGLE_MODULE_PREFIXES = ("kaggle", "kagglesdk")

    def __init__(self, redis_store: Optional[RedisStore] = None):
        self._kaggle_env_lock = threading.Lock()
        self._account_locks: Dict[str, threading.Lock] = {}
        self._account_locks_guard = threading.Lock()
        self._client_cache: Dict[str, tuple[str, Any]] = {}
        # The app-wide RedisStore, used only as a cache for live quota snapshots
        # (and their fallback on API failure). None means "no Redis configured".
        self.redis = redis_store

    def _get_account_lock(self, username: str) -> threading.Lock:
        with self._account_locks_guard:
            if username not in self._account_locks:
                self._account_locks[username] = threading.Lock()
            return self._account_locks[username]

    @staticmethod
    def _parse_seconds(s: Any) -> int:
        """Normalizes a quota value to whole seconds."""
        if isinstance(s, str):
            stripped = s.strip()
            if stripped.endswith("s"):
                return int(float(stripped[:-1]))
            return int(round(float(stripped) * 3600))
        return int(round(float(s) * 3600))

    @staticmethod
    def _log_http_error_detail(e: Exception, context: str):
        """Logs the response body, since requests' default HTTPError str hides it."""
        response = getattr(e, "response", None)
        if response is not None:
            try:
                logger.error(f"{context}: HTTP {response.status_code} body: {response.text[:2000]}")
            except Exception:
                logger.error(f"{context}: HTTP error but response body could not be read")
        else:
            logger.error(f"{context}: {e!r} (no .response attribute)")

    def _purge_kaggle_modules(self):
        """Drops cached kaggle/kagglesdk modules and cached API clients."""
        with self._kaggle_env_lock:
            self._client_cache.clear()
            for name in list(sys.modules):
                if name.startswith(self._KAGGLE_MODULE_PREFIXES):
                    del sys.modules[name]

    @contextmanager
    def _authenticated_api(self, account: AccountState):
        """Yields a KaggleApi authenticated as `account`.

        Uses account-specific API client instances with per-account concurrency locking
        and bounded lock timeouts so that operations across different accounts never
        block each other, and SDK module purging is removed from the hot path.

        Failure taxonomy (typed, never message-string based):

        - missing account credentials / Kaggle rejects operation:
          :class:`KaggleAccountOperationError` (account-scoped);
        - the shared ``kaggle`` client cannot be imported/constructed:
          :class:`KaggleClientSetupError` (systemic, orchestrator-wide).
        """
        if not account.kaggle_api_token:
            raise KaggleAccountOperationError(
                f"Account {account.username} has no kaggle_api_token configured. "
                f"Generate one at kaggle.com/settings/api -> 'Generate New Token'.",
                account_id=account.username,
            )

        if not account.kaggle_api_token.startswith("KGAT_"):
            logger.warning(
                f"Account {account.username}'s kaggle_api_token does not start with "
                f"'KGAT_' -- may not be a valid new-style token."
            )

        acc_lock = self._get_account_lock(account.username)
        if not acc_lock.acquire(timeout=30.0):
            raise KaggleAccountOperationError(
                f"Operation timed out waiting for account lock for {account.username}",
                account_id=account.username,
            )

        try:
            cached = self._client_cache.get(account.username)
            if cached is not None and cached[0] == account.kaggle_api_token:
                api = cached[1]
            else:
                if not self._kaggle_env_lock.acquire(timeout=5.0):
                    raise KaggleAccountOperationError(
                        f"Timed out acquiring Kaggle setup lock for account {account.username}",
                        account_id=account.username,
                    )
                try:
                    try:
                        import kaggle  # noqa: F401
                        from kaggle.api.kaggle_api_extended import KaggleApi
                    except Exception as e:
                        raise KaggleClientSetupError(
                            f"Failed to import the Kaggle client library: {e}"
                        ) from e

                    try:
                        api = KaggleApi()
                    except Exception as e:
                        raise KaggleClientSetupError(
                            f"Failed to construct the Kaggle API client: {e}"
                        ) from e

                    api.config_values = {
                        api.CONFIG_NAME_TOKEN: account.kaggle_api_token,
                        api.CONFIG_NAME_USER: account.username,
                        api.CONFIG_NAME_AUTH_METHOD: "access_token",
                    }
                    api._authenticated = True
                    self._client_cache[account.username] = (account.kaggle_api_token, api)
                finally:
                    self._kaggle_env_lock.release()

            yield api
        finally:
            acc_lock.release()

    async def refresh_quota(
        self,
        account: AccountState,
    ) -> tuple[int, int, int, str]:
        """
        Fetches live GPU quota directly from Kaggle API using api.quota_view(),
        falling back to Redis snapshot or account state on failure.
        Returns: (total_seconds, used_seconds, remaining_seconds, refresh_time_iso)
        """
        def _to_sec(v: Any) -> int:
            if v is None:
                return 0
            if hasattr(v, "total_seconds"):
                return int(round(v.total_seconds()))
            if isinstance(v, (int, float)):
                return int(round(v))
            if isinstance(v, str):
                stripped = v.strip()
                if stripped.endswith("s"):
                    try:
                        return int(float(stripped[:-1]))
                    except ValueError:
                        return 0
                try:
                    return int(round(float(stripped) * 3600))
                except ValueError:
                    return 0
            return 0

        # 1. Try live API call if account has kaggle_api_token configured
        if account.kaggle_api_token:
            def _fetch_live():
                with self._authenticated_api(account) as api:
                    if hasattr(api, "quota_view"):
                        return api.quota_view()
                    return None

            try:
                quota_resp = await asyncio.get_event_loop().run_in_executor(None, _fetch_live)
                if quota_resp is not None:
                    gpu_quota = getattr(quota_resp, "gpu_quota", None) or getattr(quota_resp, "gpuQuota", None)
                    if gpu_quota is not None:
                        total_sec = _to_sec(
                            getattr(gpu_quota, "total_time_allowed", None)
                            or getattr(gpu_quota, "totalTimeAllowed", None)
                            or 0
                        )
                        used_sec = _to_sec(
                            getattr(gpu_quota, "time_used", None)
                            or getattr(gpu_quota, "timeUsed", None)
                            or 0
                        )
                        remaining_sec = max(0, total_sec - used_sec)
                        ref_time = getattr(quota_resp, "quota_refresh_time", None) or getattr(quota_resp, "quotaRefreshTime", None)
                        ref_time_str = ref_time.isoformat() if hasattr(ref_time, "isoformat") else str(ref_time or "")

                        logger.info(
                            f"[QUOTA_VIEW] Live quota for {account.username}: "
                            f"total={total_sec}s, used={used_sec}s, remaining={remaining_sec}s, refreshAt={ref_time_str}"
                        )

                        # Update Redis cache if available
                        if self.redis and self.redis.available:
                            try:
                                self.redis.save_quota(account.username, {
                                    "gpu_quota_total_seconds": total_sec,
                                    "gpu_quota_used_seconds": used_sec,
                                    "gpu_quota_remaining_seconds": remaining_sec,
                                    "gpu_quota_refresh_time": ref_time_str,
                                    "last_quota_update": time.time(),
                                })
                            except Exception as e:
                                logger.warning(f"Failed to persist live quota to Redis for {account.username}: {e}")

                        return total_sec, used_sec, remaining_sec, ref_time_str
            except Exception as e:
                logger.info(f"Direct Kaggle quota_view for account {account.username} not available or failed: {e}. Falling back to cached snapshot.")

        # 2. Fallback to Redis snapshot
        if self.redis and self.redis.available:
            try:
                quota = self.redis.load_quota(account.username)
                if isinstance(quota, dict):
                    total = _to_sec(quota.get("gpu_quota_total_seconds", 0))
                    used = _to_sec(quota.get("gpu_quota_used_seconds", 0))
                    remaining = _to_sec(quota.get("gpu_quota_remaining_seconds", total - used))
                    refresh_time = str(quota.get("gpu_quota_refresh_time") or "")
                    return total, used, remaining, refresh_time
            except Exception as e:
                logger.warning(f"refresh_quota: failed to read quota from Redis for {account.username}: {e}")

        total = getattr(account, "gpu_quota_total_seconds", 0) or 0
        used = getattr(account, "gpu_quota_used_seconds", 0) or 0
        remaining = getattr(account, "gpu_quota_remaining_seconds", 0) or 0
        refresh_time = getattr(account, "gpu_quota_refresh_time", "") or ""
        return total, used, remaining, refresh_time

    async def upload_notebook(
        self,
        account: AccountState,
        notebook_json: dict,
        deployment: DeploymentState,
        config: OrchestratorConfig,
    ) -> tuple:
        """Pushes a notebook (kernel) to Kaggle via kernels_push, returns (notebook_id, notebook_url).

        Failure taxonomy:

        - local filesystem / JSON serialization failures (writing the kernel
          directory and metadata) propagate unchanged — they are systemic, not
          account-scoped;
        - shared client setup failures propagate as :class:`KaggleClientSetupError`;
        - account credentials / authentication and Kaggle push rejections raise
          :class:`KaggleAccountOperationError` (account-scoped), which the caller
          may retry on another account.
        """

        def _push():
            notebook_slug = f"{NOTEBOOK_SLUG_PREFIX}{deployment.deployment_id}"
            kernel_id = f"{account.username}/{notebook_slug}"

            kernel_dir = os.path.join(KERNELS_WORKDIR, deployment.deployment_id)
            os.makedirs(kernel_dir, exist_ok=True)

            notebook_filename = f"{notebook_slug}.ipynb"
            notebook_path = os.path.join(kernel_dir, notebook_filename)
            with open(notebook_path, "w") as f:
                json.dump(notebook_json, f, indent=1)

            enable_gpu = getattr(deployment, "enable_gpu", True)
            if not enable_gpu:
                machine_shape = "None"
            else:
                machine_shape = config.machine_shape or "NvidiaTeslaT4"
                if machine_shape not in VALID_MACHINE_SHAPES:
                    logger.warning(
                        f"machine_shape {machine_shape!r} is not a recognized shape "
                        f"({sorted(VALID_MACHINE_SHAPES)}); sending it through as-is."
                    )

            is_public = getattr(deployment, "is_public", True)
            metadata = {
                "id": kernel_id,
                "title": notebook_slug,
                "code_file": notebook_filename,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": not bool(is_public),
                "enable_gpu": bool(enable_gpu),
                "enable_tpu": bool(config.enable_tpu) if enable_gpu else False,
                "enable_internet": True,
                "dataset_sources": [],
                "machine_shape": machine_shape,
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            }
            metadata_path = os.path.join(kernel_dir, "kernel-metadata.json")
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            token_len = len(account.kaggle_api_token or "")
            logger.info(
                f"kernels_push: authenticating as username="
                f"{account.username!r} (token length={token_len}), "
                f"machine_shape={machine_shape!r} for deployment {deployment.deployment_id}"
            )

            # Account-scoped remote operation. ``_authenticated_api`` already
            # raises typed errors for missing credentials / auth rejection and
            # shared client setup; only the push itself needs translating here.
            with self._authenticated_api(account) as api:
                try:
                    push_result = api.kernels_push(kernel_dir)
                except Exception as e:
                    self._log_http_error_detail(e, f"kernels_push failed for {kernel_id}")
                    raise KaggleAccountOperationError(
                        f"kernels_push failed for {kernel_id}: {e}",
                        account_id=account.username,
                    ) from e

                logger.info(f"kernels_push result for {kernel_id}: {push_result!r}")

                push_error = getattr(push_result, "error", None)
                if push_error:
                    raise KaggleAccountOperationError(
                        f"kernels_push reported an error for {kernel_id}: {push_error}",
                        account_id=account.username,
                    )

            notebook_url = f"https://www.kaggle.com/code/{account.username}/{notebook_slug}"
            return notebook_slug, notebook_url

        return await asyncio.get_event_loop().run_in_executor(None, _push)

    async def get_notebook_last_run_time(
        self, notebook_slug: str, account: AccountState
    ) -> Optional[float]:
        """Looks up `notebook_slug`'s last_run_time (epoch seconds) directly from Kaggle.

        Best-effort: a Kaggle listing failure must not fail deployment creation.
        """
        try:
            notebooks = await self.list_notebooks(account)
        except Exception as e:
            logger.warning(
                f"get_notebook_last_run_time: listing failed for {account.username}: {e}"
            )
            return None
        for nb in notebooks:
            if nb.get("slug") == notebook_slug:
                return nb.get("last_run_time")
        return None

    async def get_notebook_status(self, deployment: DeploymentState, account: Optional[AccountState] = None) -> str:
        """Queries kernels_status; falls back to a timing-based mock if no account is available."""
        if not deployment.notebook_id or account is None:
            if deployment.started_at is None:
                return "idle"
            elapsed = time.time() - deployment.started_at
            return "running" if elapsed < 5 else "completed"

        def _status():
            kernel_ref = f"{account.username}/{deployment.notebook_id}"
            with self._authenticated_api(account) as api:
                result = api.kernels_status(kernel_ref)
                raw_status = getattr(result, "status", None)
                if raw_status is None and isinstance(result, dict):
                    raw_status = result.get("status")
                return raw_status

        try:
            raw_status = await asyncio.get_event_loop().run_in_executor(None, _status)
        except Exception as e:
            self._log_http_error_detail(e, f"kernels_status failed for {deployment.notebook_id}")
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code == 404 or "not found" in str(e).lower() or "404" in str(e):
                # The kernel genuinely does not exist anymore.
                return "stopped"
            # Transient API failure: do NOT report "error" (a terminal status) —
            # that would evict a healthy worker from active tracking. Preserve
            # the last known status and let the next poll retry.
            logger.warning(
                f"Failed to get notebook status for {deployment.notebook_id}: {e}. "
                f"Keeping last known status {deployment.notebook_status!r}."
            )
            return deployment.notebook_status

        # A transient API failure above returns the last known status; only a
        # successfully probed status is canonicalised here. Kaggle hands back the
        # KernelWorkerStatus enum (or its name), whose cancel states
        # (CANCEL_ACKNOWLEDGED / CANCEL_REQUESTED) must map to "stopped" — an
        # unmapped spelling would keep occupying the account's deploy slot.
        return canonical_notebook_status(raw_status)

    async def stop_notebook(self, deployment: DeploymentState, account: Optional[AccountState] = None):
        """Deletes the kernel (Kaggle has no separate stop endpoint)."""
        if not deployment.notebook_id:
            logger.info(
                f"stop_notebook: deployment {deployment.deployment_id} has no notebook_id; nothing to delete remotely."
            )
            return

        if account is None:
            logger.warning(
                f"stop_notebook: no account credentials for deployment {deployment.deployment_id}; "
                f"marking stopped locally only."
            )
            return

        kernel_ref = f"{account.username}/{deployment.notebook_id}"

        def _delete():
            with self._authenticated_api(account) as api:
                api.kernels_delete(kernel_ref, no_confirm=True)

        try:
            await asyncio.get_event_loop().run_in_executor(None, _delete)
            logger.info(f"Deleted kernel {kernel_ref} for deployment {deployment.deployment_id}")
        except HTTPException:
            raise
        except Exception as e:
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code == 404 or "not found" in str(e).lower() or "404" in str(e):
                logger.info(
                    f"Kernel {kernel_ref} for deployment {deployment.deployment_id} "
                    f"was already gone on Kaggle; treating delete as successful."
                )
                return
            self._log_http_error_detail(e, f"kernels_delete failed for {kernel_ref}")
            logger.error(
                f"Failed to delete kernel {kernel_ref} for deployment {deployment.deployment_id}: {e}. "
                f"May still be running on Kaggle; delete manually if needed."
            )
            raise

    async def list_notebooks(self, account: AccountState) -> List[dict]:
        """Lists kernels/notebooks owned by `account` via kernels_list."""
        def _get(obj, *names, default=None):
            for name in names:
                if isinstance(obj, dict):
                    if name in obj:
                        return obj[name]
                else:
                    if hasattr(obj, name):
                        return getattr(obj, name)
            return default

        def _list():
            with self._authenticated_api(account) as api:
                raw_kernels = api.kernels_list(mine=True, page_size=200)

            notebooks = []
            for k in raw_kernels or []:
                ref = _get(k, "ref", "kernelSlug", default="") or ""
                slug = ref.split("/")[-1] if "/" in ref else ref
                if not slug:
                    slug = _get(k, "slug", default="") or ""

                title = _get(k, "title", default=slug) or slug

                last_run = _get(k, "lastRunTime", "last_run_time", "lastRunAt")
                last_run_epoch = None
                if last_run:
                    try:
                        if isinstance(last_run, (int, float)):
                            last_run_epoch = float(last_run)
                        else:
                            parsed = datetime.fromisoformat(str(last_run).replace("Z", "+00:00"))
                            last_run_epoch = parsed.timestamp()
                    except Exception:
                        last_run_epoch = None

                notebooks.append({
                    "ref": ref or f"{account.username}/{slug}",
                    "slug": slug,
                    "title": title,
                    "last_run_time": last_run_epoch,
                })

            return notebooks

        try:
            return await asyncio.get_event_loop().run_in_executor(None, _list)
        except Exception as e:
            # Re-raise rather than returning an empty list: callers (notably
            # reconciliation) must be able to distinguish "the account has no
            # notebooks" from "the Kaggle API call failed" — treating a failure
            # as emptiness could wrongly reap valid deployment state.
            self._log_http_error_detail(e, f"kernels_list failed for account {account.username}")
            logger.error(f"Failed to list notebooks for account {account.username}: {e}")
            raise
