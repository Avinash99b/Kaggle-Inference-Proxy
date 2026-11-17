"""
kaggle_auth.py

Kaggle authentication and API integration:
- KaggleService: Official Kaggle API client (kernel push/status/delete/list) with lazy per-call auth.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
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
        is_active_deployment_status,
    )
    from Orchestrator.notebook_diagnostics import (
        build_executed_notebook_bytes,
        is_diagnostic_cell,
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
        is_active_deployment_status,
    )
    from notebook_diagnostics import (  # type: ignore
        build_executed_notebook_bytes,
        is_diagnostic_cell,
    )
    from state import RedisStore  # type: ignore

logger = logging.getLogger(__name__)

# Bound on every Kaggle SDK HTTP call made by the executed-notebook download.
# The SDK's own ``requests`` session carries NO default timeout, so an
# unbounded call could hang the worker thread forever; the download path scopes
# this finite timeout onto the SDK session's ``send`` for the duration of the
# fetch (see ``_scope_sdk_session_timeout``).
NOTEBOOK_DOWNLOAD_HTTP_TIMEOUT_SECONDS = 120.0

# Hidden artifact name Kaggle uses for the executed notebook inside a kernel's
# session output bundle (as opposed to the *source* returned by ``kernels_pull``,
# which carries no outputs).
NOTEBOOK_OUTPUT_ARTIFACT = "__notebook__.ipynb"

# Per-account throttle state for the "live quota_view failed, falling back to
# cache" message. Keyed by username -> (last_warned_monotonic, error_text).
# Module-level (NOT a dataclass field) so it is never serialized with the
# account state; it is process-local logging state only.
_QUOTA_FALLBACK_WARN_INTERVAL_SECONDS = 1800.0
_quota_fallback_last_warned: Dict[str, tuple] = {}


def _log_quota_fallback(username: str, error: Exception) -> None:
    """Logs the quota-view fallback once per account.

    A bad/expired token would otherwise print this every quota poll (~10 min)
    forever. Warn at most once per ``_QUOTA_FALLBACK_WARN_INTERVAL_SECONDS``,
    or immediately when the error text changes (a new failure mode); everything
    else is DEBUG. The token itself is never logged.
    """
    now = time.monotonic()
    err_text = str(error)
    prev = _quota_fallback_last_warned.get(username)
    if (
        prev is None
        or prev[1] != err_text
        or (now - prev[0]) >= _QUOTA_FALLBACK_WARN_INTERVAL_SECONDS
    ):
        _quota_fallback_last_warned[username] = (now, err_text)
        logger.warning(
            "Direct Kaggle quota_view for account %s not available or failed: %s. "
            "Falling back to cached snapshot.",
            username,
            err_text,
        )
    else:
        logger.debug(
            "Direct Kaggle quota_view for account %s still failing; falling back "
            "to cached snapshot.",
            username,
        )


def _scope_sdk_session_timeout(http_client: Any, timeout: float):
    """Scope a finite ``requests`` timeout onto an SDK client's HTTP session.

    The Kaggle SDK builds its own ``requests.Session`` and never sets a timeout,
    so ``Session.send`` would otherwise block forever. This installs a
    per-*instance* ``send`` wrapper on that session (NOT a global monkeypatch of
    ``requests``) that injects ``timeout`` only when the caller did not already
    supply one, and returns a restore callable.

    The finite timeout is a hard requirement on this path. If the SDK session
    cannot be located (an SDK/SDK-session surface mismatch), this raises
    :class:`KaggleClientSetupError` **before any HTTP request is made** rather
    than silently proceeding unbounded.
    """
    session = getattr(http_client, "_session", None)
    if session is None:
        init = getattr(http_client, "_init_session", None)
        if callable(init):
            try:
                init()
            except Exception as e:
                raise KaggleClientSetupError(
                    "Kaggle SDK HTTP session could not be initialized; refusing to "
                    "make an unbounded notebook-download request."
                ) from e
            session = getattr(http_client, "_session", None)

    if session is None or not hasattr(session, "send"):
        raise KaggleClientSetupError(
            "Kaggle SDK HTTP session is not available; cannot bound the "
            "notebook-download request timeout."
        )

    original_send = session.send
    had_instance_send = "send" in getattr(session, "__dict__", {})
    previous_instance_send = getattr(session, "__dict__", {}).get("send")

    def _send_with_timeout(request, **kwargs):
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = timeout
        return original_send(request, **kwargs)

    try:
        session.send = _send_with_timeout
    except Exception as e:  # pragma: no cover - defensive (unsettable session)
        raise KaggleClientSetupError(
            "Kaggle SDK HTTP session timeout could not be installed; refusing to "
            "make an unbounded notebook-download request."
        ) from e

    def _restore():
        try:
            if getattr(session, "send", None) is not _send_with_timeout:
                return
            if had_instance_send:
                session.send = previous_instance_send
            else:
                del session.send
        except Exception:  # pragma: no cover - defensive
            pass

    return _restore


def _read_and_close_response(response: Any) -> bytes:
    """Consume a streamed SDK download response and always close it.

    ``download_kernel_output`` returns a streamed ``requests.Response``; the
    body is read fully and the socket released on success, error, or an
    invalid/empty body alike.
    """
    try:
        body = getattr(response, "content", None)
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - defensive
                pass
    if body is None:
        return b""
    return body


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
    def _log_http_error_detail(e: Exception, context: str, level: int = logging.ERROR):
        """Logs the response body, since requests' default HTTPError str hides it."""
        response = getattr(e, "response", None)
        if response is not None:
            try:
                logger.log(level, f"{context}: HTTP {response.status_code} body: {response.text[:2000]}")
            except Exception:
                logger.log(level, f"{context}: HTTP error but response body could not be read")
        else:
            logger.log(level, f"{context}: {e!r} (no .response attribute)")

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

                        logger.debug(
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
                _log_quota_fallback(account.username, e)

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

    async def download_notebook_output(
        self,
        deployment: DeploymentState,
        account: Optional[AccountState] = None,
    ) -> Optional[bytes]:
        """Fetches a deployment's *authentic executed* notebook from Kaggle.

        The on-disk notebook written during upload is the *source* form and
        carries no cell outputs. For a terminal deployment the user wants to see
        what the run produced, so the notebook is downloaded exactly as Kaggle
        executed it — every original cell, its ``source``, ``metadata``,
        ``attachments``, ``execution_count`` and ``outputs`` preserved verbatim
        — with exactly one appended diagnostic cell carrying the complete raw
        Kaggle run log.

        Token auth only (no browser cookies). Inside the account's authenticated
        client:

        1. ``GetKernel`` pins the kernel's ``current_version_number`` (N) once.
        2. ``DownloadKernelOutput`` fetches the hidden ``__notebook__.ipynb``
           artifact for that exact version N (the *source* form returned by
           ``kernels_pull`` has NO outputs and is never used here).
        3. ``ListKernelSessionOutput`` (a single page, version label ``v{N}``)
           returns the complete raw run log; listed files are never downloaded.

        Caching: the assembled notebook is cached under
        ``<KERNELS_WORKDIR>/<deployment_id>/kaggle_output/`` keyed by
        owner+slug+version+session-start, so a restart/rotation never reuses an
        older run's download. Only a fully successful fetch (authentic notebook
        AND run log) is cached.

        Best-effort: returns ``None`` (never raises) when the executed notebook
        cannot be retrieved (missing ``notebook_id``/account token, Kaggle
        denial, no artifact, malformed notebook, timeout) so the caller can fall
        back to the local source/regenerated notebook. If the authentic notebook
        is fetched but the run log is not, the authentic notebook is still
        returned (with an explicit log-unavailable note) and is deliberately NOT
        cached, so the next click retries the log.
        """
        notebook_id = getattr(deployment, "notebook_id", None)
        if not notebook_id:
            return None
        if account is None or not getattr(account, "kaggle_api_token", None):
            return None

        # Snapshot every input the fetch depends on BEFORE any await: a
        # concurrent status poll / restart must not change which run we fetch or
        # which cache key receives the result. The snapshot is re-checked after
        # the await (see ``_session_change_reason``) so a restart/rotation that
        # lands mid-fetch can never be served as if it were the current run.
        deployment_id = deployment.deployment_id
        owner = account.username
        slug = os.path.basename(str(notebook_id)) or str(notebook_id)
        session_started_at = getattr(deployment, "started_at", None)
        snapshot_status = getattr(deployment, "notebook_status", None)

        def _fetch():
            return self._fetch_executed_notebook(
                account, owner, slug, deployment_id, session_started_at
            )

        try:
            payload, from_cache, log_available = await asyncio.get_event_loop().run_in_executor(
                None, _fetch
            )
        except Exception as e:
            # Never leak the response body / any signed URL: log only the
            # exception class + HTTP status.
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            logger.warning(
                "download_notebook_output: could not fetch the executed notebook for "
                "deployment %s (owner=%s slug=%s, HTTP %s, %s); "
                "falling back to the local notebook.",
                deployment_id, owner, slug, status_code, type(e).__name__,
            )
            return None

        if payload is None:
            logger.warning(
                "download_notebook_output: Kaggle returned no usable executed notebook "
                "for deployment %s (owner=%s slug=%s); falling back to the local notebook.",
                deployment_id, owner, slug,
            )
            return None

        # The fetch pinned a run from the pre-await snapshot. If the deployment
        # was restarted/rotated/re-pointed while the fetch was queued, the
        # fetched notebook belongs to a run that is no longer current: refuse to
        # serve it as the current run (the old keyed cache entry, if any, is
        # historical and is never served under the new run's key).
        change_reason = self._session_change_reason(
            deployment, owner, slug, session_started_at, snapshot_status
        )
        if change_reason is not None:
            logger.warning(
                "download_notebook_output: deployment %s changed during the executed-"
                "notebook fetch (%s); refusing to serve a possibly-stale notebook as "
                "the current run. Falling back to the local notebook.",
                deployment_id, change_reason,
            )
            return None

        if from_cache:
            logger.info(
                "download_notebook_output: served cached executed notebook for "
                "deployment %s (owner=%s slug=%s).",
                deployment_id, owner, slug,
            )
        elif log_available:
            logger.info(
                "download_notebook_output: served executed notebook for deployment %s "
                "(owner=%s slug=%s) with the complete run log.",
                deployment_id, owner, slug,
            )
        else:
            logger.warning(
                "download_notebook_output: executed notebook for deployment %s "
                "(owner=%s slug=%s) was fetched but its run log could not be retrieved; "
                "serving the authentic notebook with a log-unavailable note and NOT "
                "caching it (a later download will retry).",
                deployment_id, owner, slug,
            )
        return payload

    @staticmethod
    def _session_change_reason(
        deployment: DeploymentState,
        owner: str,
        slug: str,
        session_started_at: Optional[float],
        snapshot_status: Any,
    ) -> Optional[str]:
        """Why the live deployment no longer matches the fetch snapshot, or ``None``.

        The executed notebook and its pinned version come from a snapshot taken
        *before* the (bounded, possibly queued) fetch. If the deployment was
        restarted/rotated, re-pointed at another account, or given another
        notebook while the fetch was in flight, the fetched result belongs to a
        run that is no longer the current one and must not be served (or treated)
        as the current run.

        A status change between two *terminal* states (e.g. completed -> error)
        is the same session and is accepted; only a deployment that was terminal
        at snapshot time and became *active* again (a restart) is rejected.
        """
        current_owner = getattr(deployment, "account_id", None) or getattr(
            deployment, "username", None
        )
        if current_owner != owner:
            return "account changed"

        current_notebook_id = getattr(deployment, "notebook_id", None)
        current_slug = (
            os.path.basename(str(current_notebook_id)) if current_notebook_id else ""
        )
        if current_slug != slug:
            return "notebook changed"

        if getattr(deployment, "started_at", None) != session_started_at:
            return "session restarted"

        if not is_active_deployment_status(snapshot_status) and is_active_deployment_status(
            getattr(deployment, "notebook_status", None)
        ):
            return "deployment became active"
        return None

    def _fetch_executed_notebook(
        self,
        account: AccountState,
        owner: str,
        slug: str,
        deployment_id: str,
        session_started_at: Optional[float],
    ) -> tuple:
        """Fetch + assemble one run's executed notebook (runs in the executor).

        Returns ``(assembled_bytes, from_cache, log_available)``. Raises on an
        executed-notebook retrieval/validation failure; a run-log failure is
        reported via ``log_available=False`` (the authentic notebook is still
        returned, deliberately uncached).
        """
        with self._authenticated_api(account) as api:
            with api.build_kaggle_client() as client:
                # Lazy import: the SDK is never required at module load, and
                # _authenticated_api owns the account-auth / kaggle-module
                # lifecycle (it purges/reimports kaggle/kagglesdk per account).
                from kagglesdk.kernels.types.kernels_api_service import (
                    ApiDownloadKernelOutputRequest,
                    ApiGetKernelRequest,
                    ApiListKernelSessionOutputRequest,
                )

                kernels = client.kernels.kernels_api_client

                http_client = None
                http_client_getter = getattr(client, "http_client", None)
                if callable(http_client_getter):
                    try:
                        http_client = http_client_getter()
                    except Exception:  # pragma: no cover - defensive
                        http_client = None
                restore_timeout = _scope_sdk_session_timeout(
                    http_client, NOTEBOOK_DOWNLOAD_HTTP_TIMEOUT_SECONDS
                )
                try:
                    # 1. Pin the version ONCE. The notebook artifact and the log
                    #    are then requested at this exact version so a concurrent
                    #    re-run can never mix two versions into one download.
                    get_req = ApiGetKernelRequest()
                    get_req.user_name = owner
                    get_req.kernel_slug = slug
                    metadata = kernels.get_kernel(get_req).metadata
                    version = self._coerce_positive_version(
                        getattr(metadata, "current_version_number", None)
                    )
                    if version is None:
                        raise KaggleAccountOperationError(
                            f"Kaggle reported no valid current version for {owner}/{slug}; "
                            f"cannot download the executed notebook."
                        )

                    cache_path = self._notebook_output_cache_path(
                        deployment_id, owner, slug, version, session_started_at
                    )
                    cached = self._read_cached_notebook(cache_path)
                    if cached is not None:
                        return cached, True, True

                    # 2. The executed notebook is a hidden artifact inside the
                    #    version's output bundle. download_kernel_output returns a
                    #    streamed requests.Response which MUST be consumed+closed.
                    dl_req = ApiDownloadKernelOutputRequest()
                    dl_req.owner_slug = owner
                    dl_req.kernel_slug = slug
                    dl_req.version_number = version
                    dl_req.file_path = NOTEBOOK_OUTPUT_ARTIFACT
                    notebook_bytes = _read_and_close_response(
                        kernels.download_kernel_output(dl_req)
                    )

                    # 3. The complete raw run log: ONE listing page (the whole
                    #    raw log is returned in a single response); never
                    #    paginate and never download any listed file.
                    log_text = None
                    log_available = False
                    try:
                        log_req = ApiListKernelSessionOutputRequest()
                        log_req.user_name = owner
                        log_req.kernel_slug = slug
                        log_req.version_label = f"v{version}"
                        log_req.page_size = 1
                        log_resp = kernels.list_kernel_session_output(log_req)
                        log_text = getattr(log_resp, "log", None)
                        log_available = True
                    except Exception as e:
                        logger.warning(
                            "download_notebook_output: run log unavailable for %s/%s "
                            "v%s (%s); serving the notebook with a log-unavailable note.",
                            owner, slug, version, type(e).__name__,
                        )
                finally:
                    restore_timeout()

        assembled = build_executed_notebook_bytes(
            notebook_bytes, log_text, log_available=log_available
        )
        if assembled is None:
            raise KaggleAccountOperationError(
                f"Kaggle executed notebook for {owner}/{slug} v{version} is malformed."
            )

        if log_available and cache_path is not None:
            try:
                self._write_notebook_output_cache(cache_path, assembled)
            except OSError as e:
                # A cache write failure must not lose a good download.
                logger.warning(
                    "download_notebook_output: failed to cache the executed notebook "
                    "for deployment %s (%s).",
                    deployment_id, type(e).__name__,
                )
        return assembled, False, log_available

    @staticmethod
    def _coerce_positive_version(value: Any) -> Optional[int]:
        """Return a strictly positive kernel version number, or ``None``.

        Only a positive integer (or an all-digit string, kept for SDK-version
        compatibility) is accepted: ``bool``/``0``/negative/non-numeric values
        are invalid rather than being coerced into a bogus version.
        """
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if value > 0 else None
        if isinstance(value, str):
            text = value.strip()
            if text.isdigit():
                parsed = int(text)
                return parsed if parsed > 0 else None
        return None

    @staticmethod
    def _safe_path_component(value: Any) -> str:
        """Reduce an arbitrary value to a safe single path component."""
        cleaned = re.sub(
            r"[^A-Za-z0-9._-]+", "_", str(value if value is not None else "")
        ).strip("._-")
        return cleaned or "na"

    @classmethod
    def _notebook_output_cache_path(
        cls,
        deployment_id: str,
        owner: str,
        slug: str,
        version: Any,
        session_started_at: Optional[float],
    ) -> str:
        """Safe cache path keyed by owner+slug+version+session-start.

        The session-start hash is what keeps a restarted/rotated run from
        reusing (or overwriting) an older run's cached download. When a record
        has no session clock (``started_at`` is None — e.g. a legacy record
        recovered from Kaggle alone) the key falls back to a sentinel, so the
        documented limitation is that such a record can only ever have one cache
        entry per version.
        """
        run_seed = "no-start-time" if session_started_at is None else str(session_started_at)
        run_key = hashlib.sha256(run_seed.encode("utf-8")).hexdigest()[:16]
        filename = (
            f"{cls._safe_path_component(owner)}__{cls._safe_path_component(slug)}"
            f"__v{cls._safe_path_component(version)}__{run_key}.ipynb"
        )
        return os.path.join(
            KERNELS_WORKDIR,
            cls._safe_path_component(deployment_id),
            "kaggle_output",
            filename,
        )

    @staticmethod
    def _read_cached_notebook(path: str) -> Optional[bytes]:
        """Read a previously cached *complete* assembled notebook, or ``None``.

        Only a fully successful download (authentic notebook AND run log) is ever
        cached, so a cache entry that does not carry exactly one managed
        diagnostic cell whose metadata records the log as available (with a valid
        stdout stream output) is treated as invalid and re-fetched rather than
        served. Corrupt/partial entries are also rejected.
        """
        try:
            with open(path, "rb") as f:
                payload = f.read()
        except OSError:
            return None
        if not KaggleService._is_complete_cached_notebook(payload):
            return None
        return payload

    @staticmethod
    def _is_complete_cached_notebook(payload: bytes) -> bool:
        """True only for a complete cached download (valid JSON + full log cell)."""
        if not payload:
            return False
        try:
            parsed = json.loads(payload.decode("utf-8"))
        except Exception:
            return False
        if not isinstance(parsed, dict) or not isinstance(parsed.get("cells"), list):
            return False

        diagnostics = [cell for cell in parsed["cells"] if is_diagnostic_cell(cell)]
        if len(diagnostics) != 1:
            return False
        diagnostic = diagnostics[0]
        metadata = diagnostic.get("metadata")
        orchestrator_meta = metadata.get("orchestrator") if isinstance(metadata, dict) else None
        if not isinstance(orchestrator_meta, dict):
            return False
        if orchestrator_meta.get("diagnostic") is not True:
            return False
        if orchestrator_meta.get("log_available") is not True:
            return False

        outputs = diagnostic.get("outputs")
        if not isinstance(outputs, list) or len(outputs) != 1:
            return False
        output = outputs[0]
        if not isinstance(output, dict):
            return False
        if output.get("output_type") != "stream" or output.get("name") != "stdout":
            return False
        return isinstance(output.get("text"), str)

    @staticmethod
    def _write_notebook_output_cache(path: str, payload: bytes) -> None:
        """Atomically write the assembled notebook to its cache path."""
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=directory, prefix=".tmp-notebook-", suffix=".ipynb"
        )
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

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
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code == 404 or "not found" in str(e).lower() or "404" in str(e):
                # The kernel genuinely does not exist anymore. This is an
                # *expected* outcome (deleted/expired kernels), so it must not
                # be logged as an error with the HTTP-body detail dump — a
                # single info line records the transition to "stopped".
                logger.info(
                    f"Notebook {deployment.notebook_id} is gone on Kaggle "
                    f"(HTTP {status_code}); treating status as stopped."
                )
                return "stopped"
            # Transient API failure: do NOT report "error" (a terminal status) —
            # that would evict a healthy worker from active tracking. Preserve
            # the last known status and let the next poll retry. The HTTP body
            # detail stays available at DEBUG; the warning is the single
            # operator-visible line.
            self._log_http_error_detail(
                e,
                f"kernels_status failed for {deployment.notebook_id}",
                level=logging.DEBUG,
            )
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
            #
            # Exactly ONE error line is emitted here (with HTTP status/body via
            # ``_log_http_error_detail``); the summary and the reconciliation
            # caller's wrapper are DEBUG so a single failure is not logged 3x.
            self._log_http_error_detail(e, f"kernels_list failed for account {account.username}")
            logger.debug(f"Failed to list notebooks for account {account.username}: {e}")
            raise
