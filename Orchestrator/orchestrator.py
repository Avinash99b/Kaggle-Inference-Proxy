"""
orchestrator.py

Multi-account Kaggle deployment orchestrator: manages GPU quotas, deploys
inference servers, tracks deployment status via REST API + WebSocket.

AUTH DESIGN (Kaggle, kernel push/status/delete): kaggle==2.2.3
(kagglesdk-backed) authenticates via a single KGAT_-prefixed token
through the KAGGLE_API_TOKEN env var. Rather than seeding a placeholder
at import time, this file never imports `kaggle` at module load. Each
authenticated call sets KAGGLE_API_TOKEN to that account's real token,
then (re)imports the kaggle module tree fresh, so kagglesdk's eager
credential check always sees a valid token and no account's credentials
or cached client state can leak into another account's call.

AUTH DESIGN (Kaggle, GPU quota scraping): quota is scraped from
Kaggle's web UI (there is no quota field in the official kaggle API).
As of this revision, the orchestrator logs into every configured
account itself, headlessly, via Playwright, once at process startup
(see `KaggleSessionManager.login_all_accounts`) -- there is no
build-time or offline step required. Each account's resulting
`storage_state` is kept in memory only (never written to disk or
persisted anywhere) for the life of the process, and used to open an
already-authenticated browser context per quota check, exactly as
before.

Because this login happens headlessly with no human present, an
account can fail to log in at startup (bad/rotated credentials, or --
plausible on many server/cloud IPs -- a CAPTCHA or bot-detection
challenge Kaggle decides to show). A failure is logged clearly and
that account is simply skipped rather than aborting startup for
everyone else. As a fallback for exactly those accounts,
KAGGLE_SESSIONS_JSON (or an on-disk sessions file -- see
`generate_kaggle_sessions_env.py`, still available as a manual/offline
tool) is optionally consulted to fill in a pre-generated session for
whichever accounts didn't get one from the live startup login. An
account left with no session at all (startup login failed and no
fallback entry exists) simply has its quota refresh skipped until the
next reauth attempt.

After startup, Playwright login (username/password) remains a rare
*reauth* fallback path during normal operation too, only ever attempted
when an account's own randomized reauth window has elapsed *and* the
in-memory session has actually stopped working -- never on a fixed
schedule, never on every refresh.

AUTH DESIGN (Orchestrator API): every REST endpoint under /api and the
/ws WebSocket endpoint require the orchestrator's own shared secret
(`orchestrator_api_shared_secret` in config). REST calls send it as a
standard `Authorization: Bearer <secret>` header, checked by the
`require_shared_secret` FastAPI dependency using a constant-time
comparison. Native WebSocket clients can't set arbitrary headers during
the handshake in a browser, so the same secret is instead accepted as a
`?secret=` (or `?token=`) query parameter on the `/ws` connection URL;
the connection is accepted only if it matches, and closed immediately
(policy-violation close code) otherwise.

CONFIG LOADING: orchestrator_config.json is no longer read from disk.
The full config JSON is instead read from the `ORCHESTRATOR_CONFIG`
environment variable, base64-encoded, and decoded once at startup (see
`_load_config`). This keeps secrets (Kaggle tokens, the shared secret
itself, HF token, proxy shared secret, account passwords) out of any
file on disk.

SESSIONS LOADING: sessions are now primarily acquired live, at process
startup, by logging into every configured account headlessly (see
"AUTH DESIGN (Kaggle, GPU quota scraping)" above). A second, optional
env var, KAGGLE_SESSIONS_JSON, can still hold a base64-encoded JSON
blob of pre-generated Playwright storage states (one per Kaggle
account, produced offline by the sibling script
`generate_kaggle_sessions_env.py`, or an on-disk file at
KAGGLE_SESSIONS_PATH) -- this is consulted at most once at startup
(see `KaggleSessionManager.load_fallback_for_missing`) purely to fill
in whichever accounts the live startup login failed for. Nothing here
is ever re-read after startup; everything lives in memory only for the
lifetime of the process. Startup does NOT fail if neither the live
login nor the fallback produces a session for some account -- that
account's quota refresh is simply skipped (see the health/`/api/accounts`
surfacing of `session_status`) until a later reauth attempt succeeds.

REDIS PERSISTENCE: login sessions (Playwright storage_state) and the
latest quota snapshot are persisted to Redis whenever `redis_url` is
present in the orchestrator config, so a restarted orchestrator reuses
its last known sessions instead of logging into every Kaggle account
headlessly again. All keys are namespaced with "-llama-cpp" (see
`SESSION_REDIS_KEY_PREFIX` / `QUOTA_REDIS_KEY_PREFIX`) so several
orchestrator deployments can share one Redis instance without
colliding. Redis is entirely optional and degrades gracefully: if no
`redis_url` is configured (or Redis is unreachable) every store call is
a no-op and behavior falls back to the in-memory startup-login model.
Sessions acquired via startup login or reauthentication are written
back to Redis; quota refreshes write the latest snapshot back as well.

NOTEBOOK FORMAT: the generated notebook embeds the worker scripts
directly as IPython `%%writefile` cell magics -- there are no external
URLs to fetch from, so no `notebook_template_url` / download step is
needed:
  1. a config cell that sets env vars,
  2. a `%%writefile inference_server_kaggle.py` cell carrying the full
     inference client source,
  3. an optional `%%writefile inference_runner_proc.py` cell carrying
     the subprocess runner source (when `inference_subprocess_file` is
     configured),
  4. a single `!python inference_server_kaggle.py` cell that starts the
     worker.
The worker source text is read from local files once at startup (see
`inference_client_file` / `inference_subprocess_file` in the config),
never fetched over the network. Cell `source` is always stored as a
list of lines, each ending in `\n` (the standard nbformat convention)
except the last line -- never as a single flattened string -- since
Kaggle/Jupyter do not insert missing newlines between list elements
themselves.

STATUS SERIALIZATION: kaggle's kernels_status() can return a
KernelWorkerStatus enum (not a plain string) on its `.status` attribute.
That enum is normalized to a plain string the moment it's read out of
the SDK response (see KaggleService.get_notebook_status), and
StateManager.save() also runs everything through a JSON-safe default
encoder as a second line of defense, so a future SDK change that
reintroduces a non-serializable status can never again crash the
deployment_status_loop / crash state persistence.

STARTUP RECONCILIATION: orchestrator_state.json is treated as a cache,
not a source of truth. On startup, after quotas are refreshed, the
orchestrator queries every configured Kaggle account directly (via
KaggleService.list_notebooks) and rebuilds self.deployments /
account.deployment from whatever `orchestrated-inference-<id>` kernels
actually exist on Kaggle right now (see
Orchestrator.discover_existing_deployments). Local state that no longer
matches a live Kaggle kernel is dropped; local state that matches is
refreshed with live status/url/id but keeps its saved model metadata.
This is the single per-account defense against split-brain state (e.g.
the orchestrator process restarting after a crash mid-deployment, or
being redeployed against a fresh/empty orchestrator_state.json while
Kaggle notebooks are still running).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import enum
import hmac
import json
import logging
import math
import os
import random
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.utils import get_authorization_scheme_param
import uvicorn

###############################################################################
# Constants
###############################################################################

# The config used to be read from this file on disk; it is now read from
# the ORCHESTRATOR_CONFIG env var (base64-encoded JSON) instead. The
# constant is kept only as a label for error messages.
CONFIG_ENV_VAR = "ORCHESTRATOR_CONFIG"

# Base64-encoded JSON blob of pre-generated Playwright storage states,
# one per Kaggle account. Produced offline by
# generate_kaggle_sessions_env.py. Decoded exactly once at startup by
# KaggleSessionManager.load_from_env and kept in memory -- never
# re-read from the env var afterwards. See module docstring
# "SESSIONS LOADING" section above.
SESSIONS_ENV_VAR = "KAGGLE_SESSIONS_JSON"

STATE_FILE = "orchestrator_state.json"
KERNELS_WORKDIR = "/tmp/orchestrator_kernels"

# Prefix used for every notebook/kernel slug this orchestrator creates.
# Startup reconciliation uses this prefix to recognize which of an
# account's Kaggle kernels belong to this orchestrator (see
# Orchestrator.discover_existing_deployments) -- any kernel whose slug
# doesn't start with this is left alone and never touched.
NOTEBOOK_SLUG_PREFIX = "orchestrated-inference-"

# Valid Kaggle kernel-metadata "machine_shape" values. This is what
# actually selects the GPU type Kaggle attaches to the kernel (T4 x2,
# P100, etc). "enable_gpu": true alone just requests *some* accelerator;
# machine_shape pins the specific one.
VALID_MACHINE_SHAPES = {
    "NvidiaTeslaT4",
    "NvidiaTeslaP100",
    "NvidiaTpuVmV38",
    "None",
}

# WebSocket close code for auth failures (policy violation).
WS_CLOSE_POLICY_VIOLATION = 1008

# Reauthentication window: each account is given its own random interval
# in this range (in days) for how long its stored Playwright session is
# trusted before the orchestrator is even willing to consider a fresh
# Playwright login. This is intentionally randomized per-account (see
# KaggleSessionManager._random_reauth_interval) so accounts don't all
# attempt reauthentication in lockstep.
REAUTH_MIN_DAYS = 2.0
REAUTH_MAX_DAYS = 5.0

# Redis-backed session/quota persistence. Login sessions (Playwright
# storage_state) and the latest quota snapshot are stored in Redis so a
# restart doesn't force a fresh headless login for every account. Keys
# are namespaced with "-llama-cpp" so multiple orchestrator deployments
# can share one Redis instance without colliding (override the suffix
# via the REDIS_KEY_SUFFIX env var if you want a different namespace).
REDIS_KEY_SUFFIX = os.environ.get("REDIS_KEY_SUFFIX", "llama-cpp")
SESSION_REDIS_KEY_PREFIX = f"kaggle-session-{REDIS_KEY_SUFFIX}"
QUOTA_REDIS_KEY_PREFIX = f"kaggle-quota-{REDIS_KEY_SUFFIX}"
# TTL for persisted keys. Session reauth windows are 2-5 days, so a
# week-long TTL keeps them available as long as they're trusted without
# letting stale keys accumulate forever; quotas refresh weekly on Kaggle.
SESSION_REDIS_TTL_SECONDS = 7 * 24 * 3600
QUOTA_REDIS_TTL_SECONDS = 7 * 24 * 3600
DEPLOYMENT_REDIS_TTL_SECONDS = 7 * 24 * 3600
DEPLOYMENT_REDIS_KEY_PREFIX = f"orchestrator-deployment-{REDIS_KEY_SUFFIX}"

# Kaggle homepage used purely as an "are we actually logged in" probe
# after loading a storage_state into a fresh browser context, and to
# get a live page context to read the XSRF cookie from, before calling
# the real quota endpoint.
KAGGLE_HOMEPAGE_URL = "https://www.kaggle.com/"

# Kaggle's actual internal quota RPC (there is no public REST quota
# endpoint). Matches the original KaggleQuotaProvider exactly: POST
# with a JSON body of "{}" and an x-xsrf-token header sourced from the
# session's own XSRF/CSRF cookie.
KAGGLE_BASE = "https://www.kaggle.com"
QUOTA_ENDPOINT = "/api/i/kernels.KernelsService/GetAcceleratorQuotaStatistics"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

###############################################################################
# JSON helpers
###############################################################################


def _json_safe_default(obj):
    """
    Fallback encoder for json.dump(..., default=_json_safe_default).

    Handles enum members (e.g. kagglesdk's KernelWorkerStatus) by
    reducing to their .value, and falls back to str() for anything else
    that isn't natively serializable, so a status field or similar can
    never again take down state persistence.
    """
    if isinstance(obj, enum.Enum):
        return obj.value
    return str(obj)


def _normalize_status(raw_status) -> str:
    """
    Coerces whatever kernels_status() handed back into a plain string.

    kagglesdk has, in some versions, returned a KernelWorkerStatus enum
    member directly on `.status` instead of a string. str(enum_member)
    would render as "KernelWorkerStatus.RUNNING", which is why we prefer
    `.value` / `.name` first and only fall back to raw str() for
    already-plain values.
    """
    if raw_status is None:
        return "error"
    if isinstance(raw_status, enum.Enum):
        # Prefer the enum's value (usually already the lowercase kaggle
        # status string); fall back to its name if value isn't a string.
        value = raw_status.value
        return value if isinstance(value, str) else raw_status.name
    return str(raw_status)


def _deployment_id_from_slug(slug: str) -> Optional[str]:
    """
    Extracts the deployment id from a notebook slug of the form
    `orchestrated-inference-<deployment_id>`, e.g.
    "orchestrated-inference-dep-20260718-123456-abcd12" ->
    "dep-20260718-123456-abcd12".

    Returns None if the slug doesn't carry the expected prefix (callers
    should already have filtered on this, but it's re-checked here so
    this helper is safe to call standalone).
    """
    if not slug or not slug.startswith(NOTEBOOK_SLUG_PREFIX):
        return None
    deployment_id = slug[len(NOTEBOOK_SLUG_PREFIX):]
    return deployment_id or None


def _parse_iso8601(value: Optional[str]) -> Optional[datetime]:
    """Best-effort ISO-8601 -> aware datetime parse. Returns None on any failure."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None


###############################################################################
# Dataclasses
###############################################################################


@dataclass
class DeploymentState:
    """Represents one deployment running on one Kaggle account."""

    deployment_id: str
    account_id: str
    model_name: str
    model_repo: str
    model_file: str
    notebook_id: str
    notebook_url: str
    notebook_status: str
    worker_id: str
    created_at: float
    mmproj_file: Optional[str] = None
    started_at: Optional[float] = None
    last_status_check: float = field(default_factory=time.time)
    error_message: Optional[str] = None
    quota_reserved_seconds: int = 0
    # Optional per-deployment llama.cpp/worker config override, merged over
    # the worker's DEFAULT_CONFIG at notebook run time (see the worker's
    # load_or_create_config()). Nested dict sections are merged key-by-key,
    # so a partial override like {"gpu": {"split_mode": "tensor"}} works.
    config: Optional[dict] = None
    idle_since: Optional[float] = None
    kill_locked: bool = False
    failed_account_ids: List[str] = field(default_factory=list)


@dataclass
class AccountState:
    """Represents one Kaggle account with quota information."""

    account_id: str
    username: str
    password: str
    kaggle_username: str
    # KGAT_-prefixed token from kaggle.com/settings/api -> "Generate New
    # Token". Authenticated via KAGGLE_API_TOKEN, set fresh per call.
    # (Used only for the official kaggle API -- kernel push/status/
    # delete -- never for quota scraping.)
    kaggle_api_token: str
    gpu_quota_total_seconds: int
    gpu_quota_used_seconds: int
    gpu_quota_remaining_seconds: int
    gpu_quota_refresh_time: str
    last_quota_update: float
    deployment: Optional[DeploymentState] = None
    # Playwright-session-based quota auth bookkeeping. None of this is
    # persisted to orchestrator_state.json's schema in a way that's load
    # bearing -- KaggleSessionManager is the source of truth for
    # storage_state/next_reauth_after in memory; these fields just mirror
    # the account's current session status for API visibility
    # (/api/accounts) and logging.
    session_status: str = "unknown"  # "ok" | "SESSION_EXPIRED" | "unknown"
    session_last_verified: Optional[str] = None
    session_next_reauth_after: Optional[str] = None
    session_last_auth_failure: Optional[str] = None


@dataclass
class OrchestratorConfig:
    """Loaded from the base64-encoded JSON in the ORCHESTRATOR_CONFIG env var."""

    proxy_url: str
    proxy_shared_secret: str
    orchestrator_port: int
    accounts: List[dict]
    hf_token: Optional[str]
    quota_refresh_interval_minutes: int
    deployment_status_check_interval_seconds: int
    # Optional redis:// URL used to persist Kaggle login sessions and the
    # latest quota snapshot (see REDIS PERSISTENCE in the module docstring).
    # When unset/None, everything runs in-memory only (startup login per
    # restart). Keys are namespaced with "-llama-cpp".
    redis_url: Optional[str] = None
    # Local path to the inference client script (inferece_client.py) whose
    # source is embedded into every generated notebook via a `%%writefile`
    # cell -- no URL is needed anymore. Defaults to
    # <repo>/Proxy-Client/inferece_client.py relative to this file.
    inference_client_file: str = ""
    # Optional local path to the inference subprocess runner script
    # (inference_runner_proc.py); when set, its source is embedded into
    # the notebook alongside the main inference script. Defaults to
    # <repo>/Proxy-Client/inference_runner_proc.py relative to this file.
    inference_subprocess_file: Optional[str] = None
    ssm_checkpoint_manager_file: Optional[str] = None
    model_capabilities_file: Optional[str] = None
    # Shared secret required to call any /api/* endpoint (as
    # `Authorization: Bearer <secret>`) or open the /ws WebSocket (as
    # `?secret=<secret>`, since browsers can't set custom headers on
    # the WebSocket handshake). Required -- the orchestrator refuses to
    # start without it, since running the API unauthenticated would
    # expose Kaggle tokens, HF token, and the proxy shared secret.
    orchestrator_api_shared_secret: str = ""
    # GPU shape requested on kernel push. Must be one of
    # VALID_MACHINE_SHAPES. Defaults to a T4 (the shape used by the
    # known-working reference config).
    machine_shape: str = "NvidiaTeslaT4"
    enable_tpu: bool = False
    # Deployments older than this (measured from DeploymentState.created_at)
    # are automatically torn down (Kaggle kernel deleted + local state
    # cleared) by deployment_status_loop's periodic sweep. Default is one
    # day. Set to 0 or a negative value to disable the sweep entirely.
    max_deployment_age_hours: float = 24.0
    # Finished deployment records (notebook_status in stopped/completed/error)
    # older than this many days are evicted from self.deployments (and from
    # account.deployment if they still point at the same record) to prevent
    # the state DB growing unboundedly over time. No Kaggle API calls are
    # made — this is pure local history cleanup. Default is 10 days.
    # Set to 0 or a negative value to disable.
    completed_deployment_retention_days: float = 10.0
    # How often (seconds) the deployment_reconcile_loop re-checks every
    # account against Kaggle's live kernel list. Kaggle is the source of
    # truth: if an orchestrator-owned kernel has disappeared out-of-band
    # (deleted manually, rejected with a wrong slug, "failed" and cleaned
    # up by Kaggle, etc.) the account's local deployment pointer -- and
    # hence /api/accounts' `has_deployment` -- is corrected to match.
    # Default is 300 (5 minutes), per account.
    deployment_reconcile_interval_seconds: int = 300


###############################################################################
# Auth helpers (Orchestrator REST/WS API)
###############################################################################


def _constant_time_eq(a: str, b: str) -> bool:
    """Constant-time string comparison to avoid timing side-channels on secret checks."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def require_shared_secret(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    """
    FastAPI dependency enforcing shared secret authentication across /api/*
    and /dashboard endpoints. Supports Bearer token, Basic Auth, '?secret=' query param,
    and 'orch_secret' cookie.
    """
    configured_secret = orch.config.orchestrator_api_shared_secret if orch.config else ""

    if not configured_secret:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")

    # 1. Check Authorization header (Bearer or Basic)
    if authorization:
        scheme, credentials = get_authorization_scheme_param(authorization)
        if scheme.lower() == "bearer" and credentials:
            if _constant_time_eq(credentials, configured_secret):
                return
        elif scheme.lower() == "basic" and credentials:
            try:
                decoded = base64.b64decode(credentials).decode("utf-8")
                pass_part = decoded.split(":", 1)[-1] if ":" in decoded else decoded
                if _constant_time_eq(pass_part, configured_secret):
                    return
            except Exception:
                pass

    # 2. Check query parameter '?secret=' or '?token='
    query_secret = request.query_params.get("secret") or request.query_params.get("token")
    if query_secret and _constant_time_eq(query_secret, configured_secret):
        return

    # 3. Check cookie 'orch_secret' or 'proxy_secret'
    cookie_secret = request.cookies.get("orch_secret") or request.cookies.get("proxy_secret")
    if cookie_secret:
        import urllib.parse
        unquoted = urllib.parse.unquote(cookie_secret)
        if _constant_time_eq(unquoted, configured_secret):
            return

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _websocket_secret_is_valid(websocket: WebSocket) -> bool:
    """
    Checks the `secret` (or `token`) query parameter on a WebSocket
    connection against orchestrator_api_shared_secret. Browsers cannot
    set arbitrary headers during the WS handshake, so the secret travels
    as a query param here instead of an Authorization header.
    """
    configured_secret = orch.config.orchestrator_api_shared_secret if orch.config else ""
    if not configured_secret:
        logger.error("_websocket_secret_is_valid: no orchestrator_api_shared_secret configured; denying connection.")
        return False

    provided = websocket.query_params.get("secret") or websocket.query_params.get("token")
    if not provided:
        return False

    return _constant_time_eq(provided, configured_secret)


###############################################################################
# Redis Store (persistent login sessions + quota snapshots)
###############################################################################


class RedisStore:
    """
    Minimal Redis-backed JSON key/value store for Kaggle login sessions
    (Playwright storage_state) and quota snapshots, so a restarted
    orchestrator reuses its last known sessions instead of logging into
    every account headlessly again.

    Fully optional: when no `redis_url` is configured (or Redis is
    unreachable/absent) every operation is a graceful no-op and the
    orchestrator falls back to the in-memory startup-login model. Keys
    are namespaced with "-llama-cpp" (see SESSION_REDIS_KEY_PREFIX /
    QUOTA_REDIS_KEY_PREFIX) so several deployments can share one Redis
    instance without collisions.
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
            logger.warning(
                f"RedisStore: disabled (could not connect to {self.url}): {e}"
            )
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

    # -- low-level JSON get/set -------------------------------------------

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

    def save_account_creds(self, creds: Any) -> bool:
        """Seeds account credentials list into Redis key 'account_creds' (no TTL)."""
        return self.set_json("account_creds", creds, ttl=None)

    def load_account_creds(self) -> Optional[Any]:
        """Loads account credentials from Redis key 'account_creds'."""
        return self.get_json("account_creds")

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

    @staticmethod
    def deployment_key(deployment_id: str) -> str:
        return f"{DEPLOYMENT_REDIS_KEY_PREFIX}:{deployment_id}"

    def save_deployment(self, deployment_id: str, deployment: dict) -> bool:
        return self.set_json(self.deployment_key(deployment_id), deployment, ttl=DEPLOYMENT_REDIS_TTL_SECONDS)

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


###############################################################################
# Kaggle Session Manager (Playwright storage-state based quota auth)
###############################################################################


class KaggleSessionError(Exception):
    """Raised internally for session-auth problems; always caught and handled."""


class KaggleSessionManager:
    """
    Owns every account's Playwright `storage_state` in memory. Primary
    acquisition path is a live, headless Playwright login for every
    configured account, run once at process startup by
    `login_all_accounts` (called from Orchestrator.startup) -- there is
    no build-time or offline step. Accounts that fail that live login
    (bad credentials, or a CAPTCHA/bot-detection challenge -- plausible
    with no human present) are optionally filled in from
    KAGGLE_SESSIONS_JSON / an on-disk sessions file via
    `load_fallback_for_missing`, which only touches accounts still
    missing a session. Everything lives in memory only, for the life of
    the process:

        Orchestrator startup -> headless login per account -> keep
        successes in memory -> fill in failures from the optional
        fallback source -> per quota refresh, open a browser context
        from the stored storage_state (no login page, no password
        field, no CAPTCHA) -> call the quota endpoint -> done.

    Reauthentication (an actual Playwright login with username/
    password) during normal operation is a rare fallback, gated by BOTH
    of:
      1. wall-clock time has passed this account's own randomized
         `next_reauth_after` (2-5 days out, different per account -- see
         `_random_reauth_interval`), AND
      2. the stored session has been tried and has actually failed.

    Neither condition alone triggers a login. An expired-but-still-
    working session is left alone; a failing-but-not-yet-expired
    session is marked SESSION_EXPIRED and simply skipped (quota refresh
    for that account is skipped) until its window opens -- Kaggle is
    never hammered with repeated login attempts.
    """

    def __init__(self):
        self._lock = threading.Lock()
        # account_id (kaggle_username) -> session dict:
        #   {
        #     "storage_state": {...},
        #     "generated_at": "...",
        #     "last_verified": "...",
        #     "next_reauth_after": "...",  (ISO-8601)
        #     "last_auth_failure": None | "...",
        #     "status": "ok" | "SESSION_EXPIRED",
        #   }
        self._sessions: Dict[str, dict] = {}
        self._loaded = False
        self._playwright = None  # lazily started, shared across calls
        # Optional RedisStore for persisting sessions/quota across
        # restarts (see the REDIS PERSISTENCE docstring). Set by
        # Orchestrator.startup from config.redis_url; None means
        # in-memory only.
        self.redis: Optional["RedisStore"] = None

        # CRITICAL: Playwright's sync API is greenlet-based and binds its
        # internal dispatch loop to whichever OS thread called
        # sync_playwright().start(). asyncio's default executor
        # (run_in_executor(None, ...)) is a ThreadPoolExecutor that can
        # (and, under any concurrent load, will) run different calls on
        # different worker threads -- the moment a *second* Playwright
        # call lands on a thread other than the one that started the
        # driver, you get
        #   greenlet.error: Cannot switch to a different thread
        # which looks exactly like an auth failure from the caller's
        # point of view (get_quota's except-Exception catches it) and
        # was incorrectly marking healthy sessions as SESSION_EXPIRED.
        #
        # Fix: every single Playwright call in this class -- driver
        # start, browser launch, quota fetch, login -- is funneled
        # through this dedicated ONE-worker executor, so it's always
        # literally the same thread. Never pass this thread pool's
        # worker count as anything but 1.
        import concurrent.futures
        self._pw_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kaggle-playwright"
        )

    def _run_on_playwright_thread(self, fn, *args, **kwargs):
        """
        Runs `fn(*args, **kwargs)` on this manager's single dedicated
        Playwright thread and blocks (from the calling thread) until it
        completes. This is a plain concurrent.futures call, not asyncio
        -- callers awaiting this from async code should wrap it in
        `await loop.run_in_executor(None, self._run_on_playwright_thread, fn, ...)`
        is WRONG (that reintroduces the multi-thread problem); instead
        use `await asyncio.wrap_future(self._pw_executor.submit(fn, *args, **kwargs))`,
        which is exactly what get_quota does below.
        """
        future = self._pw_executor.submit(fn, *args, **kwargs)
        return future.result()

    # -- Loading -------------------------------------------------------

    def load_from_env(self) -> None:
        """
        Decodes KAGGLE_SESSIONS_JSON (or the on-disk fallback file) and
        fully replaces self._sessions with its contents. This is no
        longer called by Orchestrator.startup -- the live/headless
        `login_all_accounts` + `load_fallback_for_missing` pair is used
        there instead, since it only fills in gaps rather than requiring
        every account to already have a pre-generated session. This
        method is kept as a standalone, all-or-nothing loader for manual
        use (e.g. a debug script or REPL session), and still raises
        RuntimeError with a clear message on any problem (missing env
        var/file, bad base64, bad JSON, bad schema).
        """
        raw_env_value = os.environ.get(SESSIONS_ENV_VAR)

        if raw_env_value:
            try:
                decoded_bytes = base64.b64decode(raw_env_value, validate=True)
            except (binascii.Error, ValueError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} is not valid base64: {e}")

            try:
                payload = json.loads(decoded_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} did not decode to valid JSON: {e}")
        else:
            file_path = os.environ.get("KAGGLE_SESSIONS_PATH", "/app/kaggle_sessions.json")
            if not os.path.exists(file_path):
                raise RuntimeError(
                    f"Neither {SESSIONS_ENV_VAR} env var nor file {file_path} is set. Generate it locally with "
                    f"generate_kaggle_sessions_env.py and set it before starting the "
                    f"orchestrator -- the server no longer logs into Kaggle on its own "
                    f"for quota refreshes."
                )
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"File {file_path} did not decode to valid JSON: {e}")

        if not isinstance(payload, dict):
            raise RuntimeError(f"{SESSIONS_ENV_VAR} must decode to a JSON object.")

        accounts = payload.get("accounts")
        if not isinstance(accounts, dict) or not accounts:
            raise RuntimeError(
                f"{SESSIONS_ENV_VAR} is missing a non-empty 'accounts' object."
            )

        sessions: Dict[str, dict] = {}
        for account_id, entry in accounts.items():
            if not isinstance(entry, dict) or "storage_state" not in entry:
                raise RuntimeError(
                    f"{SESSIONS_ENV_VAR}.accounts[{account_id!r}] is missing "
                    f"required field 'storage_state'."
                )
            storage_state = entry["storage_state"]
            if not isinstance(storage_state, dict):
                raise RuntimeError(
                    f"{SESSIONS_ENV_VAR}.accounts[{account_id!r}].storage_state "
                    f"must be a JSON object (a Playwright storage_state)."
                )

            next_reauth_after = entry.get("next_reauth_after") or self._format_iso(
                self._random_reauth_deadline()
            )

            sessions[account_id] = {
                "storage_state": storage_state,
                "generated_at": entry.get("generated_at"),
                "last_verified": entry.get("last_verified"),
                "next_reauth_after": next_reauth_after,
                "last_auth_failure": entry.get("last_auth_failure"),
                "status": "ok",
            }

        with self._lock:
            self._sessions = sessions
            self._loaded = True

        logger.info(
            f"KaggleSessionManager: loaded {len(sessions)} account session(s) from "
            f"{SESSIONS_ENV_VAR} (decoded once; kept in memory only)."
        )

    def load_sessions_from_redis(self, account_ids: Set[str]) -> Set[str]:
        """
        Loads persisted sessions for `account_ids` from Redis (if a
        RedisStore is configured), so a restarted orchestrator reuses its
        last known Kaggle sessions instead of logging in headlessly again.

        Returns the set of account_ids successfully restored. Only
        accounts the caller still needs a session for should be passed
        in; accounts already holding an in-memory session are left
        untouched. A missing/invalid entry (no storage_state) is simply
        skipped -- it just means that account will need a fresh login.
        """
        if self.redis is None:
            return set()

        restored: Set[str] = set()
        for account_id in account_ids:
            entry = self.redis.load_session(account_id)
            if not isinstance(entry, dict) or "storage_state" not in entry:
                continue
            storage_state = entry["storage_state"]
            if not isinstance(storage_state, dict):
                continue
            with self._lock:
                self._sessions[account_id] = {
                    "storage_state": storage_state,
                    "generated_at": entry.get("generated_at"),
                    "last_verified": entry.get("last_verified"),
                    "next_reauth_after": entry.get("next_reauth_after")
                    or self._format_iso(self._random_reauth_deadline()),
                    "last_auth_failure": entry.get("last_auth_failure"),
                    "status": entry.get("status", "ok"),
                }
                self._loaded = True
            restored.add(account_id)

        if restored:
            logger.info(
                f"KaggleSessionManager: restored {len(restored)} session(s) from Redis: "
                f"{sorted(restored)}"
            )
        return restored

    def _persist_session(self, account_id: str) -> None:
        """Writes the current in-memory session for `account_id` back to
        Redis (no-op when no RedisStore is configured)."""
        if self.redis is None:
            return
        with self._lock:
            entry = self._sessions.get(account_id)
            if entry is None:
                return
            session_copy = dict(entry)
        self.redis.save_session(account_id, session_copy)

    @property
    def loaded(self) -> bool:
        return self._loaded

    def has_session(self, account_id: str) -> bool:
        with self._lock:
            return account_id in self._sessions

    def get_status_snapshot(self, account_id: str) -> dict:
        """Read-only snapshot for API/logging surfaces; never mutated by the caller."""
        with self._lock:
            entry = self._sessions.get(account_id)
            if not entry:
                return {
                    "status": "unknown",
                    "last_verified": None,
                    "next_reauth_after": None,
                    "last_auth_failure": None,
                }
            return {
                "status": entry.get("status", "unknown"),
                "last_verified": entry.get("last_verified"),
                "next_reauth_after": entry.get("next_reauth_after"),
                "last_auth_failure": entry.get("last_auth_failure"),
            }

    # -- Random reauth scheduling ---------------------------------------

    @staticmethod
    def _random_reauth_deadline(now: Optional[datetime] = None) -> datetime:
        """
        Picks a fresh random 2-5 day deadline from `now` (default: now),
        independently per call -- this is what gives each account its
        own different interval (e.g. 2.3 days, 4.8 days, 3.1 days)
        rather than every account expiring in lockstep.
        """
        now = now or datetime.now(timezone.utc)
        days = random.uniform(REAUTH_MIN_DAYS, REAUTH_MAX_DAYS)
        return now + timedelta(days=days)

    @staticmethod
    def _format_iso(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).isoformat()

    def _reauth_window_open(self, entry: dict) -> bool:
        """True only if wall-clock time is past this account's next_reauth_after."""
        deadline = _parse_iso8601(entry.get("next_reauth_after"))
        if deadline is None:
            # No parseable deadline -- treat conservatively as "not yet
            # open" rather than reauthenticating immediately/erroneously.
            return False
        return datetime.now(timezone.utc) > deadline

    # -- Playwright plumbing ---------------------------------------------

    def _ensure_playwright(self):
        """
        Lazily starts a single shared Playwright driver, reused across
        calls. MUST only ever be called from within a function submitted
        to self._pw_executor (the one dedicated Playwright thread) --
        never directly from an asyncio task or a general-purpose
        executor thread, or you'll hit the greenlet cross-thread error
        this class exists to avoid.
        """
        if self._playwright is None:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
        return self._playwright

    def close(self):
        """
        Cleanup on process shutdown. Stopping Playwright must happen on
        the same dedicated thread it was started on (same greenlet
        constraint as everything else in this class), so this is
        submitted to _pw_executor rather than calling
        self._playwright.stop() directly from whatever thread close()
        happens to be called from.
        """
        if self._playwright is not None:
            def _stop():
                try:
                    self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None

            try:
                self._pw_executor.submit(_stop).result(timeout=10)
            except Exception:
                pass

        self._pw_executor.shutdown(wait=False, cancel_futures=True)

    @contextmanager
    def _browser_context(self, storage_state: Optional[dict]):
        """
        Yields a Playwright browser context, optionally pre-loaded with
        `storage_state` (skips the login page entirely when provided).
        Guarantees the browser and context are always closed, even on
        exceptions raised inside the `with` block.
        """
        pw = self._ensure_playwright()
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context(storage_state=storage_state) if storage_state else browser.new_context()
            try:
                yield context
            finally:
                context.close()
        finally:
            browser.close()

    # -- Quota scraping using a stored session ---------------------------

    @staticmethod
    def _get_xsrf_token(page) -> str:
        """
        Reads the XSRF/CSRF token out of the page's own cookies via a
        page.evaluate call (i.e. from inside the authenticated browser
        context), exactly the way the original KaggleQuotaProvider did
        it -- this is required by GetAcceleratorQuotaStatistics, which
        401s without a matching x-xsrf-token header even with valid
        session cookies present.
        """
        token = page.evaluate(
            """
            () => {
            const cookies = document.cookie.split(';').map(c => c.trim());
            const pick = (name) => {
                const hit = cookies.find(c => c.startsWith(name + '='));
                return hit ? hit.slice(name.length + 1) : '';
            };
            return pick('XSRF-TOKEN') || pick('CSRF-TOKEN') || pick('__Host-XSRF-TOKEN');
            }
            """
        )
        if not token:
            return ""
        try:
            return unquote(token)
        except Exception:
            return token

    def _try_quota_with_storage_state(self, storage_state: dict) -> dict:
        """
        Opens an authenticated context from `storage_state`, visits the
        Kaggle homepage (to obtain a live page whose cookies we can read
        the XSRF token from, and as a liveness probe for the session
        itself), then calls Kaggle's real internal quota RPC --
        POST {KAGGLE_BASE}{QUOTA_ENDPOINT}
        ("/api/i/kernels.KernelsService/GetAcceleratorQuotaStatistics")
        -- the same endpoint and calling convention
        (fetch() from page.evaluate, credentials: 'include', JSON body
        "{}", x-xsrf-token header) used by the original
        KaggleQuotaProvider.scrape_usage. There is no public REST quota
        endpoint; this internal RPC is the only source for it.

        Raises KaggleSessionError if anything indicates the session is
        no longer authenticated (redirected to login, non-2xx from the
        quota RPC, or an unparseable response).

        Returns the raw quota JSON (matching KaggleQuotas.from_api_response's
        expected shape: quotaRefreshTime / tpuQuota / gpuQuota) on success.
        """
        with self._browser_context(storage_state) as context:
            page = context.new_page()
            try:
                response = page.goto(KAGGLE_HOMEPAGE_URL, wait_until="commit", timeout=30_000)
                if response is None:
                    raise KaggleSessionError("No response loading Kaggle homepage.")

                final_url = page.url or ""
                if "/account/login" in final_url or "/account/sign-in" in final_url:
                    raise KaggleSessionError(
                        "Redirected to Kaggle login page -- stored session is no longer authenticated."
                    )

                xsrf = self._get_xsrf_token(page)
                if not xsrf:
                    logger.warning(
                        "No XSRF token found in cookies for quota check; proceeding without "
                        "it (endpoint may reject the request)."
                    )

                try:
                    quota_json = page.evaluate(
                        """
                        async ({ endpoint, xsrf }) => {
                        const res = await fetch(endpoint, {
                            method: 'POST',
                            headers: {
                            'content-type': 'application/json',
                            ...(xsrf ? { 'x-xsrf-token': xsrf } : {})
                            },
                            credentials: 'include',
                            body: '{}'
                        });

                        const text = await res.text();
                        if (!res.ok) {
                            throw new Error(`HTTP ${res.status}: ${text}`);
                        }

                        try {
                            return JSON.parse(text);
                        } catch (e) {
                            throw new Error(`Failed to parse JSON: ${text}`);
                        }
                        }
                        """,
                        {"endpoint": f"{KAGGLE_BASE}{QUOTA_ENDPOINT}", "xsrf": xsrf},
                    )
                except Exception as e:
                    message = str(e)
                    if "HTTP 401" in message or "HTTP 403" in message:
                        raise KaggleSessionError(
                            f"Quota endpoint rejected the request -- session no longer "
                            f"authenticated: {message}"
                        )
                    raise KaggleSessionError(f"Quota endpoint call failed: {message}")

                if not isinstance(quota_json, dict):
                    raise KaggleSessionError(
                        f"Quota endpoint returned unexpected shape (not a JSON object): {quota_json!r}"
                    )

                return quota_json
            finally:
                page.close()

    def reload_session_from_sources(self, account_id: str) -> bool:
        """
        Attempts to reload a fresh storage_state for `account_id` from
        persistent sources (Redis first, then fallback file / env var).
        Returns True if a session was found and loaded into memory.
        """
        # 1. Try Redis
        if self.redis and self.redis.available:
            try:
                redis_entry = self.redis.load_session(account_id)
                if isinstance(redis_entry, dict) and "storage_state" in redis_entry:
                    storage_state = redis_entry["storage_state"]
                    if isinstance(storage_state, dict):
                        with self._lock:
                            curr = self._sessions.get(account_id)
                            # Load if not present, or if redis has a different/newer timestamp or ok status
                            if (
                                not curr
                                or redis_entry.get("generated_at") != curr.get("generated_at")
                                or (redis_entry.get("status") == "ok" and curr.get("status") != "ok")
                                or curr.get("status") == "SESSION_EXPIRED"
                            ):
                                self._sessions[account_id] = {
                                    "storage_state": storage_state,
                                    "generated_at": redis_entry.get("generated_at"),
                                    "last_verified": redis_entry.get("last_verified"),
                                    "next_reauth_after": redis_entry.get("next_reauth_after")
                                    or self._format_iso(self._random_reauth_deadline()),
                                    "last_auth_failure": redis_entry.get("last_auth_failure"),
                                    "status": redis_entry.get("status", "ok"),
                                }
                                self._loaded = True
                                logger.info(f"[SESSION_RELOAD] account={account_id} source=redis result=found")
                                return True
            except Exception as e:
                logger.warning(f"Failed reloading session for {account_id} from Redis: {e}")

        # 2. Try Fallback file / env var
        raw_env_value = os.environ.get(SESSIONS_ENV_VAR)
        file_path = os.environ.get("KAGGLE_SESSIONS_PATH", "/app/kaggle_sessions.json")
        payload = None
        source_label = None

        if raw_env_value:
            try:
                decoded_bytes = base64.b64decode(raw_env_value, validate=True)
                payload = json.loads(decoded_bytes.decode("utf-8"))
                source_label = "environment"
            except Exception:
                pass
        elif os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                source_label = "fallback_file"
            except Exception:
                pass

        if isinstance(payload, dict) and "accounts" in payload:
            accounts_dict = payload.get("accounts", {})
            if isinstance(accounts_dict, dict) and account_id in accounts_dict:
                entry = accounts_dict[account_id]
                if isinstance(entry, dict) and "storage_state" in entry:
                    storage_state = entry["storage_state"]
                    if isinstance(storage_state, dict):
                        with self._lock:
                            curr = self._sessions.get(account_id)
                            if (
                                not curr
                                or entry.get("generated_at") != curr.get("generated_at")
                                or curr.get("status") == "SESSION_EXPIRED"
                            ):
                                next_reauth_after = entry.get("next_reauth_after") or self._format_iso(
                                    self._random_reauth_deadline()
                                )
                                self._sessions[account_id] = {
                                    "storage_state": storage_state,
                                    "generated_at": entry.get("generated_at"),
                                    "last_verified": entry.get("last_verified"),
                                    "next_reauth_after": next_reauth_after,
                                    "last_auth_failure": entry.get("last_auth_failure"),
                                    "status": "ok",
                                }
                                self._loaded = True
                        self._persist_session(account_id)
                        logger.info(f"[SESSION_RELOAD] account={account_id} source={source_label} result=found")
                        return True

        logger.info(f"[SESSION_RELOAD] account={account_id} source=none result=not_found")
        return False

    def get_quota(
        self,
        account: "AccountState",
        force_login: bool = False,
        manual_refresh: bool = False,
    ) -> dict:
        """
        Main entry point used by KaggleService.refresh_quota. Returns
        the raw quota JSON dict on success.

        Recovery Hierarchy:
          1. Load latest available session state (Redis / memory / fallback).
          2. Try quota using current storage_state (fast path).
          3. If 401/403: reload latest session from Redis/fallback storage and retry quota.
          4. If no usable session exists or session remains invalid:
             perform Playwright reauthentication if manual_refresh or reauth window is open.
          5. Capture newly authenticated storage_state, retry quota, persist state, and mark healthy.
        """
        account_id = account.account_id
        logger.info(f"[REFRESH_REQUEST] account={account_id} force_login={force_login} manual={manual_refresh}")

        # Check if Redis has an updated session first
        if self.redis and self.redis.available:
            self.reload_session_from_sources(account_id)

        with self._lock:
            entry = self._sessions.get(account_id)

        # If no session at all, attempt loading from fallback sources
        if entry is None:
            self.reload_session_from_sources(account_id)
            with self._lock:
                entry = self._sessions.get(account_id)

        storage_state = entry.get("storage_state") if (entry and isinstance(entry, dict)) else None
        last_error: Optional[Exception] = None

        # 1. Session-first: test current storage_state unless force_login explicitly requested a bypass
        if storage_state and not force_login:
            logger.info(f"[SESSION_LOAD] account={account_id} source=in_memory")
            for attempt in (1, 2):
                try:
                    logger.info(f"[QUOTA_REQUEST] account={account_id} attempt={attempt}")
                    quota_json = self._try_quota_with_storage_state(storage_state)
                    logger.info(f"[SESSION_VALIDATION] account={account_id} result=valid")
                    logger.info(f"[QUOTA_RESULT] account={account_id} result=success")
                    self._mark_verified(account_id)
                    return quota_json
                except KaggleSessionError as e:
                    last_error = e
                    logger.warning(f"[SESSION_VALIDATION] account={account_id} attempt={attempt}/2 result=error: {e}")
                except Exception as e:
                    last_error = e
                    logger.warning(f"[SESSION_VALIDATION] account={account_id} attempt={attempt}/2 unexpected: {e}")

            # Both attempts with current storage_state failed (e.g. HTTP 401).
            # Attempt dynamic reload from persistent sources (Redis, fallback file, env var).
            logger.info(f"[SESSION_VALIDATION] account={account_id} result=invalid -- attempting reload from storage")
            reloaded = self.reload_session_from_sources(account_id)
            if reloaded:
                with self._lock:
                    entry = self._sessions.get(account_id)
                new_storage_state = entry.get("storage_state") if entry else None
                if new_storage_state and new_storage_state != storage_state:
                    try:
                        logger.info(f"[QUOTA_REQUEST] account={account_id} with_reloaded_session")
                        quota_json = self._try_quota_with_storage_state(new_storage_state)
                        logger.info(f"[SESSION_VALIDATION] account={account_id} reloaded_result=valid")
                        logger.info(f"[QUOTA_RESULT] account={account_id} result=success")
                        self._mark_verified(account_id)
                        return quota_json
                    except Exception as e:
                        last_error = e
                        logger.warning(f"[SESSION_VALIDATION] account={account_id} reloaded_result=failed: {e}")

        # If we reach here, storage_state was absent, force_login was requested, or all session attempts failed.
        # Check if reauthentication is allowed:
        # Allowed if manual_refresh or force_login is True, or if the account's reauth deadline has passed.
        reauth_open = (
            manual_refresh
            or force_login
            or (entry is None)
            or self._reauth_window_open(entry)
        )

        if not reauth_open:
            self._mark_expired(account_id, str(last_error) if last_error else "Session invalid and reauth window closed")
            raise KaggleSessionError(
                f"Stored session for {account_id} failed and reauth window is "
                f"not yet open (next_reauth_after={entry.get('next_reauth_after') if entry else 'none'}); "
                f"skipping quota refresh for this account without logging in."
            )

        logger.info(f"[REAUTH] account={account_id} started")
        try:
            new_storage_state = self._login_and_capture_storage_state(account)
            logger.info(f"[REAUTH] account={account_id} result=success")
        except Exception as e:
            logger.error(f"[REAUTH] account={account_id} result=failure error={e}")
            self._mark_expired(account_id, str(e))
            raise KaggleSessionError(f"Reauthentication failed for {account_id}: {e}")

        now_iso = self._format_iso(datetime.now(timezone.utc))
        new_deadline = self._format_iso(self._random_reauth_deadline())
        with self._lock:
            self._sessions[account_id] = {
                "storage_state": new_storage_state,
                "generated_at": now_iso,
                "last_verified": now_iso,
                "next_reauth_after": new_deadline,
                "last_auth_failure": None,
                "status": "ok",
            }
        self._persist_session(account_id)
        logger.info(
            f"KaggleSessionManager: session refreshed via Playwright login for "
            f"{account_id}; next_reauth_after={new_deadline}"
        )

        try:
            logger.info(f"[QUOTA_REQUEST] account={account_id} post_reauth")
            quota_json = self._try_quota_with_storage_state(new_storage_state)
            logger.info(f"[QUOTA_RESULT] account={account_id} post_reauth result=success")
            self._mark_verified(account_id)
            return quota_json
        except Exception as e:
            logger.error(f"[QUOTA_RESULT] account={account_id} post_reauth result=error: {e}")
            self._mark_expired(account_id, str(e))
            raise KaggleSessionError(
                f"Quota check failed even immediately after a successful reauth for "
                f"{account_id}: {e}"
            )

    # -- Bulk login at process startup ------------------------------------

    def login_all_accounts(self, accounts: List["AccountState"]) -> Set[str]:
        """
        Runs a headless Playwright login for every account in `accounts`
        at process startup, storing a fresh storage_state for each
        success directly into self._sessions (same in-memory structure
        `load_from_env` populates). This is the new primary path for
        acquiring sessions -- KAGGLE_SESSIONS_JSON / the on-disk sessions
        file becomes a fallback, used only to fill in accounts that fail
        here (see load_fallback_for_missing below).

        An account failing to log in (bad credentials, or -- likely on
        a server IP with no human present -- a CAPTCHA/bot-detection
        challenge) is logged clearly and skipped; it does not abort
        startup for the other accounts, matching the reauth fallback's
        existing per-account failure handling.

        Returns the set of account_ids that logged in successfully here.
        Runs on this manager's dedicated Playwright thread, same as
        every other Playwright call in this class.
        """
        def _do_login_all() -> Set[str]:
            succeeded: Set[str] = set()

            def _login_single(account: AccountState) -> Optional[str]:
                account_id = account.account_id
                if not account.username or not account.password:
                    logger.warning(
                        f"KaggleSessionManager: skipping startup login for "
                        f"{account_id} -- no username/password configured."
                    )
                    return None

                logger.info(f"KaggleSessionManager: logging into {account_id} at startup...")
                try:
                    storage_state = self._login_and_capture_storage_state(account)
                except Exception as e:
                    logger.error(
                        f"KaggleSessionManager: startup login failed for {account_id} "
                        f"(will fall back to a stored session if one is available): {e}"
                    )
                    return None

                now_iso = self._format_iso(datetime.now(timezone.utc))
                deadline = self._format_iso(self._random_reauth_deadline())
                with self._lock:
                    self._sessions[account_id] = {
                        "storage_state": storage_state,
                        "generated_at": now_iso,
                        "last_verified": now_iso,
                        "next_reauth_after": deadline,
                        "last_auth_failure": None,
                        "status": "ok",
                    }
                    self._loaded = True
                self._persist_session(account_id)
                logger.info(f"KaggleSessionManager: startup login succeeded for {account_id}.")
                return account_id

            if not accounts:
                return succeeded

            for acc in accounts:
                res = _login_single(acc)
                if res:
                    succeeded.add(res)

            return succeeded

        future = self._pw_executor.submit(_do_login_all)
        return future.result()

    def load_fallback_for_missing(self, missing_account_ids: Set[str]) -> Set[str]:
        """
        Loads KAGGLE_SESSIONS_JSON (or the on-disk sessions file) and
        merges in only the entries for `missing_account_ids` -- i.e.
        accounts that startup login (login_all_accounts) failed or was
        skipped for. Accounts that already have a session from a
        successful startup login are left untouched.

        Unlike load_from_env, this never raises if the env var/file is
        entirely absent -- that's expected once startup login is doing
        most of the work, and simply means no fallback is available for
        whatever's still missing. It only raises if the source exists
        but is malformed, so a genuinely broken fallback blob doesn't
        fail silently.

        Returns the set of account_ids successfully filled in from the
        fallback source.
        """
        if not missing_account_ids:
            return set()

        raw_env_value = os.environ.get(SESSIONS_ENV_VAR)
        file_path = os.environ.get("KAGGLE_SESSIONS_PATH", "/app/kaggle_sessions.json")

        if raw_env_value:
            source_label = f"{SESSIONS_ENV_VAR} env var"
            try:
                decoded_bytes = base64.b64decode(raw_env_value, validate=True)
            except (binascii.Error, ValueError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} is not valid base64: {e}")
            try:
                payload = json.loads(decoded_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} did not decode to valid JSON: {e}")
        elif os.path.exists(file_path):
            source_label = f"file {file_path}"
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"File {file_path} did not decode to valid JSON: {e}")
        else:
            logger.info(
                f"KaggleSessionManager: no {SESSIONS_ENV_VAR} env var or fallback file "
                f"found; {len(missing_account_ids)} account(s) without a startup-login "
                f"session will have no session at all: {sorted(missing_account_ids)}"
            )
            return set()

        if not isinstance(payload, dict):
            raise RuntimeError(f"{source_label} must decode to a JSON object.")

        accounts = payload.get("accounts")
        if not isinstance(accounts, dict) or not accounts:
            raise RuntimeError(f"{source_label} is missing a non-empty 'accounts' object.")

        filled: Set[str] = set()
        with self._lock:
            for account_id in missing_account_ids:
                entry = accounts.get(account_id)
                if not isinstance(entry, dict) or "storage_state" not in entry:
                    continue
                storage_state = entry["storage_state"]
                if not isinstance(storage_state, dict):
                    continue

                next_reauth_after = entry.get("next_reauth_after") or self._format_iso(
                    self._random_reauth_deadline()
                )
                self._sessions[account_id] = {
                    "storage_state": storage_state,
                    "generated_at": entry.get("generated_at"),
                    "last_verified": entry.get("last_verified"),
                    "next_reauth_after": next_reauth_after,
                    "last_auth_failure": entry.get("last_auth_failure"),
                    "status": "ok",
                }
                self._loaded = True
                filled.add(account_id)

        if filled:
            logger.info(
                f"KaggleSessionManager: filled in {len(filled)} account(s) from "
                f"{source_label} fallback: {sorted(filled)}"
            )
        still_missing = missing_account_ids - filled
        if still_missing:
            logger.warning(
                f"KaggleSessionManager: {len(still_missing)} account(s) have no session "
                f"at all (startup login failed/skipped and no fallback entry exists): "
                f"{sorted(still_missing)}"
            )
        return filled

    def _login_and_capture_storage_state(self, account: "AccountState") -> dict:
        """
        The one and only place password material is used at server
        runtime. Performs an interactive Playwright login using
        account.username / account.password, waits for confirmation of
        an authenticated state, and returns the resulting storage_state
        dict. Headless -- this runtime path assumes credentials alone
        are sufficient (no CAPTCHA-solving here); if Kaggle presents a
        CAPTCHA at runtime, this will fail and the account is correctly
        marked SESSION_EXPIRED rather than hanging the server waiting
        for manual input. (Manual CAPTCHA-assisted login is supported
        only in the offline generate_kaggle_sessions_env.py helper,
        which runs headed/interactively for exactly this reason.)
        """
        account_id = account.account_id
        if not account.username or not account.password:
            raise KaggleSessionError(
                f"Account {account_id} has no username/password configured; "
                f"cannot reauthenticate."
            )

        pw = self._ensure_playwright()
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context()
            try:
                page = context.new_page()
                logger.info(f"[REAUTH_NAVIGATION] account={account_id} navigating to login page")
                try:
                    response = page.goto(
                        "https://www.kaggle.com/account/login?phase=emailSignIn",
                        wait_until="commit",
                        timeout=30_000,
                    )
                    if response is None:
                        logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=network_error (no response)")
                        raise KaggleSessionError("No response received while loading Kaggle login page.")
                except Exception as e:
                    logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=timeout_or_error: {e}")
                    raise KaggleSessionError(f"Failed to navigate to Kaggle login page: {e}")

                # Check for bot challenge or block before looking for form
                content = page.content() or ""
                if "cf-challenge" in content or "Just a moment..." in content or "Verify you are human" in content:
                    logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=challenge (Cloudflare/Bot protection detected)")
                    raise KaggleSessionError("Cloudflare / Bot protection challenge encountered on login page.")

                # Explicitly wait for the email input field to appear in DOM
                try:
                    page.wait_for_selector('input[name="email"]', timeout=15_000)
                except Exception:
                    curr_url = page.url or ""
                    curr_content = page.content() or ""
                    if "challenge" in curr_content.lower() or "captcha" in curr_content.lower() or "verify" in curr_content.lower():
                        logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=challenge (CAPTCHA/Challenge detected on {curr_url})")
                        raise KaggleSessionError(f"Login form not found; bot verification/challenge present on page ({curr_url})")
                    logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=timeout (login form not rendered on {curr_url})")
                    raise KaggleSessionError(f"Login form element 'input[name=\"email\"]' did not appear within 15s on {curr_url}")

                # Fill credentials and submit
                try:
                    page.fill('input[name="email"]', account.username, timeout=10_000)
                    page.fill('input[name="password"]', account.password, timeout=10_000)
                    page.click('button[type="submit"]', timeout=10_000)
                except Exception as e:
                    raise KaggleSessionError(f"Failed to fill/submit login form: {e}")

                # Wait for navigation away from login page
                try:
                    page.wait_for_url(lambda url: "/account/login" not in url, timeout=30_000)
                except Exception:
                    final_url = page.url or ""
                    post_content = page.content() or ""
                    if "challenge" in post_content.lower() or "captcha" in post_content.lower() or "two-step" in post_content.lower() or "2fa" in post_content.lower():
                        raise KaggleSessionError(f"Interactive CAPTCHA or 2FA challenge presented after submitting login form on {final_url}")
                    raise KaggleSessionError(f"Timed out waiting for post-login redirect (current url: {final_url})")

                final_url = page.url or ""
                if "/account/login" in final_url:
                    raise KaggleSessionError(f"Still on login page after submit -- credentials rejected or CAPTCHA required (url: {final_url})")

                logger.info(f"[REAUTH_NAVIGATION] account={account_id} result=success url={final_url}")
                return context.storage_state()
            finally:
                context.close()
        finally:
            browser.close()

    def _mark_verified(self, account_id: str) -> None:
        with self._lock:
            entry = self._sessions.get(account_id)
            if entry is not None:
                old_status = entry.get("status")
                entry["status"] = "ok"
                entry["last_verified"] = self._format_iso(datetime.now(timezone.utc))
                entry["last_auth_failure"] = None
                if old_status != "ok":
                    logger.info(f"[ACCOUNT_STATE] account={account_id} old={old_status} new=ACTIVE")
        self._persist_session(account_id)

    def _mark_expired(self, account_id: str, error_detail: str) -> None:
        with self._lock:
            entry = self._sessions.get(account_id)
            orig_gen_at = entry.get("generated_at") if entry is not None else None
            if entry is not None:
                old_status = entry.get("status")
                entry["status"] = "SESSION_EXPIRED"
                entry["last_auth_failure"] = self._format_iso(datetime.now(timezone.utc))
                if old_status != "SESSION_EXPIRED":
                    logger.warning(f"[ACCOUNT_STATE] account={account_id} old={old_status} new=SESSION_EXPIRED")

        skip_persist = False
        if self.redis and self.redis.available:
            redis_entry = self.redis.load_session(account_id)
            if isinstance(redis_entry, dict):
                if redis_entry.get("status") == "ok" and redis_entry.get("generated_at") != orig_gen_at:
                    skip_persist = True

        if not skip_persist:
            self._persist_session(account_id)
        logger.error(f"KaggleSessionManager: marking {account_id} SESSION_EXPIRED: {error_detail}")


###############################################################################
# WebSocket Manager
###############################################################################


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


###############################################################################
# Notebook Generator
###############################################################################


def _lines_with_newlines(text: str) -> List[str]:
    """
    Splits `text` into the nbformat-conventional cell `source` shape:
    a list of lines, each ending in '\n' except the final one.

    This is the piece that was previously broken -- cells were built
    from `text.split('\n')`, which drops the newline characters
    entirely. Jupyter/Kaggle do NOT insert newlines between `source`
    list elements when there isn't one already present, so a plain
    `.split('\n')` collapses the whole cell onto one line when
    re-rendered (exactly what showed up in the uploaded
    orchestrated-inference-*.ipynb: "import osTARGET_MODEL_REPO=...").
    """
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


class NotebookGenerator:
    """Generates the multi-cell Kaggle inference notebook.

    Embeds the inference client (and optional subprocess runner) source
    directly into the notebook via `%%writefile` cell magics -- nothing
    is fetched from a URL at run time:
      cell 0: config / env-var setup
      cell 1: `%%writefile model_capabilities.py` (if present)
      cell 2: `%%writefile ssm_checkpoint_manager.py` (if present)
      cell 3: `%%writefile inference_runner_proc.py` (if present)
      cell 4: `%%writefile inference_server_kaggle.py` + worker source
      cell 5: `!python inference_server_kaggle.py`
    """

    def __init__(
        self,
        worker_script_source: str,
        inference_subprocess_file_source: Optional[str] = None,
        ssm_manager_file_source: Optional[str] = None,
        model_capabilities_file_source: Optional[str] = None,
    ):
        self.worker_script_source = worker_script_source
        self.inference_subprocess_file_source = inference_subprocess_file_source

        _orchestrator_dir = Path(__file__).resolve().parent
        if ssm_manager_file_source is None:
            _default_ssm = _orchestrator_dir.parent / "Proxy-Client" / "ssm_checkpoint_manager.py"
            if _default_ssm.exists():
                try:
                    with open(_default_ssm, "r", encoding="utf-8") as f:
                        ssm_manager_file_source = f.read()
                except Exception:
                    pass
        self.ssm_manager_file_source = ssm_manager_file_source

        if model_capabilities_file_source is None:
            _default_caps = _orchestrator_dir.parent / "Proxy-Client" / "model_capabilities.py"
            if _default_caps.exists():
                try:
                    with open(_default_caps, "r", encoding="utf-8") as f:
                        model_capabilities_file_source = f.read()
                except Exception:
                    pass
        self.model_capabilities_file_source = model_capabilities_file_source

    def generate(
        self,
        deployment: "DeploymentState",
        config: "OrchestratorConfig",
    ) -> dict:
        """Generate notebook with placeholders replaced."""

        if not self.worker_script_source:
            raise RuntimeError(
                "NotebookGenerator has no inference client source to embed; "
                "cannot generate a notebook without it."
            )

        enable_emb = "1" if (deployment.config and deployment.config.get("enable_embeddings")) else "0"
        gpu_cfg = (deployment.config or {}).get("gpu", {})
        force_cublas = "0" if (isinstance(gpu_cfg, dict) and gpu_cfg.get("force_cublas") is False) else "1"

        enable_mtp_env = ""
        if deployment.config:
            if deployment.config.get("enable_mtp") is False:
                enable_mtp_env = "0"
            elif deployment.config.get("enable_mtp") is True:
                enable_mtp_env = "1"

        config_cell_text = (
            "import os\n"
            f"TARGET_MODEL_REPO = \"{deployment.model_repo}\"\n"
            f"FILE_NAME = \"{deployment.model_file}\"\n"
            f"MMPROJ_FILE = \"{deployment.mmproj_file or ''}\"\n"
            f"PROXY_URL = \"{config.proxy_url}\"\n"
            f"WORKER_ID = \"{deployment.worker_id}\"\n"
            f"WORKER_SECRET = \"{config.proxy_shared_secret}\"\n"
            f"HF_TOKEN = \"{config.hf_token or ''}\"\n"
            f"ENABLE_EMBEDDINGS = \"{enable_emb}\"\n"
            f"GGML_CUDA_FORCE_CUBLAS = \"{force_cublas}\"\n"
            f"ENABLE_MTP = \"{enable_mtp_env}\"\n"
            "os.environ.update({\n"
            "    \"TARGET_MODEL_REPO\": TARGET_MODEL_REPO,\n"
            "    \"PROXY_URL\": PROXY_URL,\n"
            "    \"FILE_NAME\": FILE_NAME,\n"
            "    \"MMPROJ_FILE\": MMPROJ_FILE,\n"
            "    \"WORKER_ID\": WORKER_ID,\n"
            "    \"WORKER_SECRET\": WORKER_SECRET,\n"
            "    \"HUGGINGFACE_TOKEN\": HF_TOKEN,\n"
            "    \"ENABLE_EMBEDDINGS\": ENABLE_EMBEDDINGS,\n"
            "    \"GGML_CUDA_FORCE_CUBLAS\": GGML_CUDA_FORCE_CUBLAS,\n"
            "    \"ENABLE_MTP\": ENABLE_MTP,\n"
            "})"
        )

        cells = [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "config-cell",
                "metadata": {},
                "outputs": [],
                "source": _lines_with_newlines(config_cell_text),
            },
        ]

        # Optional per-deployment llama.cpp/worker config override. Written as
        # a partial inference_server_config.json; the worker merges it over its
        # own DEFAULT_CONFIG at startup (load_or_create_config merges dict
        # sections key-by-key), so only the keys the dashboard set need to be
        # present here.
        if deployment.config:
            config_json = json.dumps(deployment.config, indent=2)
            config_write_text = (
                "import json\n"
                f"config_override = json.loads({config_json!r})\n"
                "with open('inference_server_config.json', 'w') as f:\n"
                "    json.dump(config_override, f, indent=2)\n"
                "print('[worker] Wrote per-deployment inference_server_config.json override: ')\n"
                "print(json.dumps(config_override, indent=2))"
            )
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-config-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(config_write_text),
                }
            )

        if self.model_capabilities_file_source:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-model-capabilities-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(
                        f"%%writefile model_capabilities.py\n{self.model_capabilities_file_source}"
                    ),
                }
            )

        if self.ssm_manager_file_source:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-ssm-manager-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(
                        f"%%writefile ssm_checkpoint_manager.py\n{self.ssm_manager_file_source}"
                    ),
                }
            )

        if self.inference_subprocess_file_source:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-runner-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(
                        f"%%writefile inference_runner_proc.py\n{self.inference_subprocess_file_source}"
                    ),
                }
            )

        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "write-worker-cell",
                "metadata": {},
                "outputs": [],
                # %%writefile persists the whole cell body (everything
                # after the first line) verbatim to inference_server_kaggle.py,
                # so the worker never needs to be downloaded from a URL.
                "source": _lines_with_newlines(
                    f"%%writefile inference_server_kaggle.py\n{self.worker_script_source}"
                ),
            }
        )

        # Run the worker as an in-cell shell command (not subprocess.Popen,
        # which backgrounds the process and returns immediately -- the
        # kernel would then be considered "complete" by Kaggle with the
        # worker never having actually run).
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "run-cell",
                "metadata": {},
                "outputs": [],
                "source": _lines_with_newlines("!python inference_server_kaggle.py"),
            }
        )

        notebook = {
            "cells": cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                    "version": "3.10.0",
                },
                "kaggle": {
                    "accelerator": "gpu",
                    "dataSources": [],
                    "isInternetEnabled": True,
                    "language": "python",
                    "sourceType": "notebook",
                    "isGpuEnabled": True,
                },
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }

        return notebook


###############################################################################
# HuggingFace Service
###############################################################################


class HuggingFaceService:
    """HuggingFace Hub integration with caching."""

    def __init__(self, hf_token: Optional[str] = None):
        self.hf_token = hf_token
        self._cache: Dict[str, tuple] = {}
        self.cache_ttl = 3600

    async def list_repo_files(self, repo: str) -> List[str]:
        """List GGUF files in HF repo (cached)."""
        if repo in self._cache:
            files, timestamp = self._cache[repo]
            if time.time() - timestamp < self.cache_ttl:
                return files

        try:
            headers = {}
            if self.hf_token:
                headers["Authorization"] = f"Bearer {self.hf_token}"

            async with httpx.AsyncClient() as client:
                url = f"https://huggingface.co/api/models/{repo}/tree/main"
                response = await client.get(url, headers=headers, timeout=30)
                response.raise_for_status()

                data = response.json()
                files = [
                    item.get("path", "")
                    for item in data.get("siblings", [])
                    if item.get("path", "").endswith(".gguf")
                ]

                self._cache[repo] = (files, time.time())
                return files

        except Exception as e:
            logger.error(f"Failed to list HF repo files for {repo}: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to list repo: {e}")


###############################################################################
# Kaggle Service
###############################################################################


class KaggleService:
    """
    Kaggle API integration, lazy-loaded per call.

    `kaggle` is never imported at module load or in __init__. Each call
    sets KAGGLE_API_TOKEN to the target account's real token, then
    (re)imports kaggle/kagglesdk fresh via importlib, so kagglesdk's
    eager credential check always sees a valid token and no state from a
    previous account's call can leak into this one.

    Kernel push/status/delete go through api.kernels_push /
    api.kernels_status / api.kernels_delete(kernel, no_confirm=True).
    kernel-metadata `title` is always set to the tracked slug itself so
    Kaggle's title-derived slug can never diverge from what this
    orchestrator tracks. no_confirm=True is required on delete since the
    default path blocks on stdin, which doesn't exist in this executor
    thread.

    kernels_list is used by startup reconciliation
    (Orchestrator.discover_existing_deployments) to enumerate an
    account's existing kernels so orchestrator-created notebooks can be
    recognized by slug prefix even if orchestrator_state.json is stale,
    missing, or was wiped.

    GPU QUOTA: unlike kernel push/status/delete (which use the official
    KAGGLE_API_TOKEN-based kaggle API), quota has no such endpoint and
    is fetched via KaggleSessionManager, which uses a pre-generated
    Playwright storage_state instead of logging in on every call. See
    `refresh_quota` below and the KaggleSessionManager docstring.
    """

    # Modules to purge on each call so a fresh `import kaggle` re-runs its
    # credential resolution against the newly-set env var instead of
    # returning a cached client bound to a different account.
    _KAGGLE_MODULE_PREFIXES = ("kaggle", "kagglesdk")

    def __init__(self, session_manager: Optional["KaggleSessionManager"] = None):
        # Guards the env-var + reimport window below; os.environ and
        # sys.modules are both process-global, and calls run on a shared
        # thread pool executor.
        self._kaggle_env_lock = threading.Lock()
        # Owns Playwright storage-state-based quota auth. Injected by
        # Orchestrator.startup after KaggleSessionManager has logged into
        # accounts (login_all_accounts) and/or filled in any fallback
        # sessions (load_fallback_for_missing); refresh_quota requires
        # this to be set.
        self.session_manager = session_manager

    @staticmethod
    def _parse_seconds(s) -> int:
        """
        Normalizes a quota value to whole seconds.

        Two shapes have been observed from Kaggle's quota JSON:
          - "3600s"  -- a duration-string with a trailing "s", already
            in seconds (protobuf Duration JSON mapping style).
          - "18.896" -- a bare decimal with NO unit suffix, which is
            hours (matches what Kaggle's own quota UI shows, e.g.
            "18.9 / 30 hrs"). This is what triggered a crash historically:
            code that assumed every string had a trailing "s" and called
            int() directly on "18.896", which isn't a valid int literal.

        Bare ints/floats (no trailing "s") are treated the same as the
        decimal-hours case, since that's what a non-string numeric
        timeUsed/totalTimeAllowed has been observed to represent.
        """
        if isinstance(s, str):
            stripped = s.strip()
            if stripped.endswith("s"):
                # "3600s" style -- already seconds.
                return int(float(stripped[:-1]))
            # "18.896" style -- decimal hours, no unit suffix.
            return int(round(float(stripped) * 3600))
        # Non-string numeric: same decimal-hours assumption.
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
        """Drops cached kaggle/kagglesdk modules so the next import is fresh."""
        for name in list(sys.modules):
            if name.startswith(self._KAGGLE_MODULE_PREFIXES):
                del sys.modules[name]

    @contextmanager
    def _authenticated_api(self, account: "AccountState"):
        """
        Yields a KaggleApi authenticated as `account`. Sets KAGGLE_API_TOKEN,
        purges any cached kaggle/kagglesdk modules, imports fresh, builds
        and authenticates the client -- all inside the lock, and the
        caller's actual kernels_* call must happen inside this `with`
        block too, since kagglesdk resolves credentials lazily rather
        than caching them at authenticate() time. Env vars and modules
        are restored/purged again on exit so the next call starts clean.

        (This is the official-kaggle-API path for kernel push/status/
        delete -- unrelated to quota scraping, which never touches this
        method.)
        """
        if not account.kaggle_api_token:
            raise HTTPException(
                status_code=400,
                detail=f"Account {account.account_id} has no kaggle_api_token configured. "
                       f"Generate one at kaggle.com/settings/api -> 'Generate New Token'."
            )

        if not account.kaggle_api_token.startswith("KGAT_"):
            logger.warning(
                f"Account {account.account_id}'s kaggle_api_token does not start with "
                f"'KGAT_' -- may not be a valid new-style token."
            )

        with self._kaggle_env_lock:
            previous_token = os.environ.get("KAGGLE_API_TOKEN")
            previous_username = os.environ.get("KAGGLE_USERNAME")
            previous_key = os.environ.get("KAGGLE_KEY")

            os.environ["KAGGLE_API_TOKEN"] = account.kaggle_api_token
            os.environ.pop("KAGGLE_USERNAME", None)
            os.environ.pop("KAGGLE_KEY", None)

            self._purge_kaggle_modules()

            try:
                import kaggle  # noqa: F401
                from kaggle.api.kaggle_api_extended import KaggleApi

                api = KaggleApi()
                api.authenticate()
                yield api
            finally:
                def _restore(var, previous):
                    if previous is not None:
                        os.environ[var] = previous
                    else:
                        os.environ.pop(var, None)

                _restore("KAGGLE_API_TOKEN", previous_token)
                _restore("KAGGLE_USERNAME", previous_username)
                _restore("KAGGLE_KEY", previous_key)

                self._purge_kaggle_modules()

    async def refresh_quota(
        self,
        account: AccountState,
        force_login: bool = False,
        manual_refresh: bool = False,
    ) -> Optional[tuple]:
        """
        Fetches GPU quota for `account` using Playwright via KaggleSessionManager.
        Follows the recovery hierarchy (stored session -> reload from sources -> reauth fallback).
        Returns (total, used, remaining, refresh_time) on success, or None on failure.
        """
        if self.session_manager is None:
            logger.error(
                f"refresh_quota: KaggleSessionManager not initialized; cannot fetch quota for {account.account_id}."
            )
            return None

        # IMPORTANT: this must run on KaggleSessionManager's own
        # dedicated single-worker executor (_pw_executor), NOT on
        # asyncio's default run_in_executor(None, ...) pool.
        future = self.session_manager._pw_executor.submit(
            self.session_manager.get_quota,
            account,
            force_login,
            manual_refresh,
        )

        try:
            quota = await asyncio.wrap_future(future)
        except KaggleSessionError as e:
            logger.warning(f"refresh_quota: skipping {account.account_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"refresh_quota: unexpected error for {account.account_id}: {e}", exc_info=True)
            return None

        try:
            # Real Kaggle response shape:
            # GPU quota fields nested under top-level "gpuQuota" object
            gpu_quota = quota["gpuQuota"]
            total = self._parse_seconds(gpu_quota["totalTimeAllowed"])
            used = self._parse_seconds(gpu_quota["timeUsed"])
            remaining = total - used
            refresh_time = quota.get("quotaRefreshTime") or ""
            return total, used, remaining, refresh_time
        except Exception as e:
            logger.error(
                f"refresh_quota: quota JSON for {account.account_id} had unexpected "
                f"shape: {e}. Raw: {quota!r}"
            )
            return None

    async def upload_notebook(
        self,
        account: AccountState,
        notebook_json: dict,
        deployment: DeploymentState,
        config: OrchestratorConfig,
    ) -> tuple:
        """Pushes a notebook (kernel) to Kaggle via kernels_push, returns (notebook_id, notebook_url)."""

        def _push():
            notebook_slug = f"{NOTEBOOK_SLUG_PREFIX}{deployment.deployment_id}"
            kernel_id = f"{account.kaggle_username}/{notebook_slug}"

            kernel_dir = os.path.join(KERNELS_WORKDIR, deployment.deployment_id)
            os.makedirs(kernel_dir, exist_ok=True)

            notebook_filename = f"{notebook_slug}.ipynb"
            notebook_path = os.path.join(kernel_dir, notebook_filename)
            with open(notebook_path, "w") as f:
                json.dump(notebook_json, f, indent=1)

            machine_shape = config.machine_shape or "NvidiaTeslaT4"
            if machine_shape not in VALID_MACHINE_SHAPES:
                logger.warning(
                    f"machine_shape {machine_shape!r} is not a recognized shape "
                    f"({sorted(VALID_MACHINE_SHAPES)}); sending it through as-is."
                )

            # title == notebook_slug so Kaggle's title-derived slug always
            # matches the id and what this orchestrator tracks.
            # machine_shape is what actually selects the GPU type (e.g.
            # T4 x2); enable_gpu alone only requests *some* accelerator.
            metadata = {
                "id": kernel_id,
                "title": notebook_slug,
                "code_file": notebook_filename,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": bool(config.enable_tpu),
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
                f"kernels_push: authenticating as kaggle_username="
                f"{account.kaggle_username!r} (token length={token_len}), "
                f"machine_shape={machine_shape!r} for deployment {deployment.deployment_id}"
            )

            try:
                with self._authenticated_api(account) as api:
                    push_result = api.kernels_push(kernel_dir)
                    logger.info(f"kernels_push result for {kernel_id}: {push_result!r}")

                    push_error = getattr(push_result, "error", None)
                    if push_error:
                        raise RuntimeError(f"kernels_push reported an error: {push_error}")
            except Exception as e:
                self._log_http_error_detail(e, f"kernels_push failed for {kernel_id}")
                raise

            notebook_url = f"https://www.kaggle.com/code/{account.kaggle_username}/{notebook_slug}"
            return notebook_slug, notebook_url

        try:
            notebook_id, notebook_url = await asyncio.get_event_loop().run_in_executor(None, _push)
            return notebook_id, notebook_url
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to upload notebook: {e}")
            raise HTTPException(status_code=500, detail=f"Notebook upload failed: {e}")

    async def get_notebook_last_run_time(
        self, notebook_slug: str, account: AccountState
    ) -> Optional[float]:
        """
        Looks up `notebook_slug`'s last_run_time (epoch seconds) directly
        from Kaggle via list_notebooks, so callers can set/refresh
        DeploymentState.started_at from Kaggle's own clock instead of
        the orchestrator's local time.time() -- which only reflects when
        *this process* happened to push/notice the kernel, not when it
        actually started running on Kaggle.

        Returns None if the kernel isn't found or list_notebooks itself
        fails (already logged there); never raises.
        """
        notebooks = await self.list_notebooks(account)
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
            kernel_ref = f"{account.kaggle_username}/{deployment.notebook_id}"
            with self._authenticated_api(account) as api:
                result = api.kernels_status(kernel_ref)
                raw_status = getattr(result, "status", None)
                if raw_status is None and isinstance(result, dict):
                    raw_status = result.get("status")
                # Normalize immediately -- kagglesdk can hand back a
                # KernelWorkerStatus enum member here rather than a
                # plain string, and that enum must never be allowed to
                # travel any further (it isn't JSON serializable and
                # str(enum_member) renders as "KernelWorkerStatus.X").
                return _normalize_status(raw_status)

        try:
            raw_status = await asyncio.get_event_loop().run_in_executor(None, _status)
        except Exception as e:
            self._log_http_error_detail(e, f"kernels_status failed for {deployment.notebook_id}")
            logger.error(f"Failed to get notebook status: {e}")
            return "error"

        mapping = {
            "complete": "completed",
            "cancelacknowledged": "stopped",
            "cancelAcknowledged": "stopped",
            "error": "error",
            "running": "running",
            "queued": "idle",
        }
        return mapping.get(raw_status, mapping.get(raw_status.lower(), raw_status))

    async def stop_notebook(self, deployment: DeploymentState, account: Optional[AccountState] = None):
        """Deletes the kernel (Kaggle has no separate stop endpoint), falls back to local-only bookkeeping if unavailable."""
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

        kernel_ref = f"{account.kaggle_username}/{deployment.notebook_id}"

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
                # The notebook is already gone on Kaggle's side (deleted
                # out-of-band, or it simply disappeared -- this is the
                # exact scenario that originally caused delete_deployment
                # to think it needed to keep retrying / left stale
                # account.deployment state around). Nothing left to
                # delete is a successful outcome, not a failure: log at
                # info and let the caller proceed to clear local state.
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
        """
        Lists kernels/notebooks owned by `account` via kernels_list, and
        normalizes each into a plain dict with the fields startup
        reconciliation needs:

            {"ref": "<owner>/<slug>", "slug": "<slug>",
             "title": "<title>", "last_run_time": <float epoch or None>}

        kagglesdk's kernels_list can return either plain dicts or SDK
        model objects depending on version, so field access below tries
        attribute access first and falls back to dict-style access.
        Kernels this orchestrator doesn't recognize (i.e. whose slug
        doesn't start with NOTEBOOK_SLUG_PREFIX) are still included here
        -- filtering by prefix is the caller's job
        (Orchestrator.discover_existing_deployments) -- this method's
        only job is faithfully listing what Kaggle has.

        Returns [] (never raises) if kernels_list itself fails or isn't
        available on this kagglesdk version, so one account's listing
        failure can never abort reconciliation for the rest.
        """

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
                # mine=True restricts to kernels owned by the
                # authenticated account, which is exactly the set we
                # need -- avoids pulling in public/other users' kernels.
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
                    "ref": ref or f"{account.kaggle_username}/{slug}",
                    "slug": slug,
                    "title": title,
                    "last_run_time": last_run_epoch,
                })

            return notebooks

        try:
            return await asyncio.get_event_loop().run_in_executor(None, _list)
        except Exception as e:
            self._log_http_error_detail(e, f"kernels_list failed for account {account.account_id}")
            logger.error(f"Failed to list notebooks for account {account.account_id}: {e}")
            return []


###############################################################################
# State Manager
###############################################################################


class StateManager:
    """Manages orchestrator_state.json persistence."""

    def __init__(self, state_file: str = STATE_FILE):
        self.state_file = Path(state_file)

    def load(self) -> tuple:
        """Loads state; quota fields are always reset, never trusted from disk."""
        if not self.state_file.exists():
            return {}, {}, {}

        try:
            with open(self.state_file, 'r') as f:
                data = json.load(f)

            accounts = {}
            deployments = {}

            for account_id, account_data in data.get("accounts", {}).items():
                deployment_data = account_data.pop("deployment", None)

                account_data["gpu_quota_total_seconds"] = 0
                account_data["gpu_quota_used_seconds"] = 0
                account_data["gpu_quota_remaining_seconds"] = 0
                account_data["gpu_quota_refresh_time"] = ""
                account_data["last_quota_update"] = 0
                account_data.setdefault("kaggle_api_token", "")
                # Session-status fields are informational mirrors of
                # KaggleSessionManager's in-memory state; never trusted
                # from disk either -- reset and let the session manager
                # (re)populate them as quota checks happen.
                account_data["session_status"] = "unknown"
                account_data["session_last_verified"] = None
                account_data["session_next_reauth_after"] = None
                account_data["session_last_auth_failure"] = None

                account_fields = {f.name for f in fields(AccountState)}
                dep_fields = {f.name for f in fields(DeploymentState)}

                filtered_acc_data = {k: v for k, v in account_data.items() if k in account_fields}
                account = AccountState(**filtered_acc_data)

                if deployment_data:
                    # notebook_status may have been written by an older,
                    # buggy build as the str() of an enum
                    # ("KernelWorkerStatus.RUNNING"); normalize on load
                    # too so old state files don't keep resurfacing it.
                    if "notebook_status" in deployment_data:
                        deployment_data["notebook_status"] = _normalize_status(
                            deployment_data["notebook_status"]
                        )
                    filtered_dep_data = {k: v for k, v in deployment_data.items() if k in dep_fields}
                    account.deployment = DeploymentState(**filtered_dep_data)

                accounts[account_id] = account

            for dep_id, dep_data in data.get("deployments", {}).items():
                if "notebook_status" in dep_data:
                    dep_data["notebook_status"] = _normalize_status(dep_data["notebook_status"])
                filtered_dep_data = {k: v for k, v in dep_data.items() if k in dep_fields}
                deployments[dep_id] = DeploymentState(**filtered_dep_data)

            settings = data.get("settings", {})
            logger.info(f"Loaded state: {len(accounts)} accounts, {len(deployments)} deployments")
            return accounts, deployments, settings

        except Exception as e:
            logger.warning(f"Failed to load state: {e}. Starting fresh.")
            return {}, {}, {}

    def save(self, accounts: Dict[str, AccountState], deployments: Dict[str, DeploymentState], settings: Optional[dict] = None):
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
                # `default=_json_safe_default` is the safety net: even if
                # a non-serializable value (e.g. a status enum) makes it
                # this far, it's coerced to a plain string instead of
                # crashing the whole save and silently dropping state.
                json.dump(data, f, indent=2, default=_json_safe_default)

            logger.debug(f"State saved to {self.state_file}")

        except Exception as e:
            logger.error(f"Failed to save state: {e}")


###############################################################################
# Orchestrator
###############################################################################


class Orchestrator:
    """Main orchestration service."""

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

    async def startup(self):
        """Initialize orchestrator on startup."""
        try:
            logger.info(f"Loading config from {CONFIG_ENV_VAR} env var...")
            self.config = self._load_config()

            if not self.config.orchestrator_api_shared_secret:
                # Fail closed: refuse to serve an unauthenticated API
                # rather than silently starting with auth disabled.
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
                        f"Account {account_id} has no kaggle_api_token set in {CONFIG_ENV_VAR}. "
                        f"Kernel push/status calls will fail until it's added."
                    )
                elif not token.startswith("KGAT_"):
                    logger.warning(
                        f"Account {account_id}'s kaggle_api_token does not start with 'KGAT_' "
                        f"and may not authenticate correctly."
                    )

            # SESSIONS: primary path is now a live, headless Playwright
            # login for every account that doesn't already have a session
            # persisted in Redis (when redis_url is configured). Sessions
            # are reused across restarts via Redis; only accounts still
            # missing a session after that get a live login, and those
            # logins (plus any reauth) are written back to Redis.
            #
            # Because startup login runs headless with no human present,
            # some or all accounts may hit a CAPTCHA/bot-detection
            # challenge and fail -- that's expected on many server IPs.
            # Each failure is logged and skipped (never aborts startup);
            # KAGGLE_SESSIONS_JSON (or the on-disk sessions file) is then
            # consulted, but only to fill in whichever accounts still have
            # no session at all.
            self.sessions.redis = RedisStore(self.config.redis_url)
            if self.sessions.redis.available:
                logger.info("Redis persistence enabled for Kaggle sessions and quota snapshots.")
                # Seed account credentials into Redis key 'account_creds'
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

            # LAZY STARTUP: Load deployments from Redis first, then start background
            # tasks to lazily reconcile against live Kaggle state. This allows the
            # server to start quickly without waiting for slow Kaggle API calls.
            if self.sessions.redis and self.sessions.redis.available:
                redis_deployments = self.sessions.redis.load_all_deployments()
                if redis_deployments:
                    for dep_id, dep_data in redis_deployments.items():
                        try:
                            # Normalize notebook_status if needed
                            if "notebook_status" in dep_data:
                                dep_data["notebook_status"] = _normalize_status(dep_data["notebook_status"])
                            deployment = DeploymentState(**dep_data)
                            self.deployments[dep_id] = deployment
                            # Also link to account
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
            # Start lazy quota refresh in background (non-blocking)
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

    async def _reconcile_account_deployment(self, account: "AccountState") -> Optional[str]:
        """
        Single-account version of the startup reconciliation logic:
        lists `account`'s live Kaggle kernels, finds the (at most one)
        orchestrator-owned kernel that should represent its current
        deployment, and updates self.deployments / account.deployment
        to match Kaggle's live state -- Kaggle is always the source of
        truth here, never local memory/orchestrator_state.json.

        This is the single place both startup reconciliation
        (discover_existing_deployments, all accounts) and any
        on-demand/pre-deploy reconciliation (create_deployment, one
        account) go through, so "trust local state" can never
        silently diverge between the two call sites again.

        Returns the confirmed deployment_id if this account currently
        has a live orchestrator kernel on Kaggle, or None if it has
        none (in which case any local account.deployment /
        self.deployments entry for this account is cleared, since a
        local record with no matching live kernel is stale -- this is
        exactly the case that caused the "Account already has active
        deployment" false-positive when a kernel had actually already
        disappeared on Kaggle's side).

        Never raises: a failure listing or querying this account is
        logged and treated as "unable to confirm anything changed" --
        existing local state for this account is left untouched rather
        than guessed at, so a transient Kaggle/network hiccup can't
        wipe out a deployment that's actually still fine.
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

        # Most-recently-updated wins; treat missing last_run_time as
        # oldest (0) rather than erroring, so accounts/kernels without
        # that field don't crash the sort.
        deployment_id, slug, nb = max(
            matches, key=lambda m: (m[2].get("last_run_time") or 0)
        )

        try:
            notebook_url = f"https://www.kaggle.com/code/{account.kaggle_username}/{slug}"

            # Build a throwaway DeploymentState just to drive the
            # existing get_notebook_status() call, which only needs
            # notebook_id + started_at off the object it's given.
            # started_at is seeded from Kaggle's own last_run_time
            # (already fetched above as part of `nb`) rather than
            # local time.time(), so uptime reflects when Kaggle
            # itself last ran the kernel, not when this process
            # happened to notice it.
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

            # Merge with whatever we already know locally about this
            # deployment_id, preferring live Kaggle fields but keeping
            # saved model metadata when present.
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

            # If local state was tracking a *different* deployment_id
            # for this account than what Kaggle now shows as live,
            # drop the stale one -- an account can only ever have one
            # live orchestrator deployment.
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
        """
        Startup reconciliation: rebuilds self.deployments / account.deployment
        from what's actually running on Kaggle, using orchestrator_state.json
        only as a source of model metadata (model_name/model_repo/model_file)
        to merge in where possible -- never as the source of truth for
        whether a deployment exists or what its live status/url/id are.

        Delegates the actual per-account work to
        _reconcile_account_deployment (see its docstring for the full
        per-account algorithm); this method just loops over every
        configured account and then does one final global sweep to
        drop any self.deployments entry that no account confirmed as
        live this run.

        A failure reconciling one account is logged and skipped by
        _reconcile_account_deployment itself; it never aborts startup
        or affects other accounts.
        """
        restored_count = 0
        stale_removed_count = 0

        # deployment_ids we positively confirmed are still live on Kaggle
        # this run, across all accounts -- anything in self.deployments
        # NOT in this set afterwards gets dropped as stale.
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

        # Drop anything local that we didn't just confirm is still live.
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

        # Also clear any account.deployment reference that points at a
        # deployment_id no longer present at all (defensive -- covers the
        # case where account.deployment was set but self.deployments
        # never had a matching entry to begin with).
        for account in self.accounts.values():
            if account.deployment and account.deployment.deployment_id not in confirmed_deployment_ids:
                account.deployment = None

        logger.info(
            f"Startup reconciliation complete: {restored_count} deployments restored, "
            f"{stale_removed_count} stale deployments removed"
        )

    def _load_source_file(self, path: str, label: str) -> str:
        """
        Reads a worker script's full source text from a local file.

        The generated notebook embeds worker sources directly via
        `%%writefile` cells, so the local files are required -- there are
        no URLs anymore. Raises a clear RuntimeError if the file cannot be
        read so a misconfigured deployment fails loudly at startup instead
        of silently shipping a broken notebook.
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            raise RuntimeError(
                f"Failed to read {label} from {path}: {e}. The notebook embeds "
                f"worker sources via %%writefile cells, so the local files are "
                f"required -- there are no URLs anymore. Set 'inference_client_file' "
                f"in the config to point at the inference client script."
            ) from e

    def _build_notebook_generator(self) -> NotebookGenerator:
        """
        Builds the NotebookGenerator from local file sources (never URLs):
        the inference client source is mandatory; the subprocess runner
        source and ssm checkpoint manager source are embedded too.
        """
        worker_source = self._load_source_file(
            self.config.inference_client_file, "inference client script"
        )
        subprocess_source = None
        if self.config.inference_subprocess_file:
            subprocess_source = self._load_source_file(
                self.config.inference_subprocess_file, "inference subprocess script"
            )
        _orchestrator_dir = Path(__file__).resolve().parent
        caps_file = self.config.model_capabilities_file or str(_orchestrator_dir.parent / "Proxy-Client" / "model_capabilities.py")
        caps_source = None
        if caps_file and os.path.exists(caps_file):
            caps_source = self._load_source_file(caps_file, "model capabilities script")
        ssm_file = self.config.ssm_checkpoint_manager_file or str(_orchestrator_dir.parent / "Proxy-Client" / "ssm_checkpoint_manager.py")
        ssm_source = None
        if ssm_file and os.path.exists(ssm_file):
            ssm_source = self._load_source_file(ssm_file, "ssm checkpoint manager script")
        return NotebookGenerator(worker_source, subprocess_source, ssm_source, caps_source)

    def _load_quotas_from_redis(self) -> None:
        """
        Pre-populates each account's quota fields from the last snapshot
        persisted in Redis (when redis_url is configured), so a restart
        shows the previous quota immediately instead of zeros until the
        first live refresh lands. A missing snapshot for an account is
        simply skipped -- the startup refresh will fill it in.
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

    def _load_config(self) -> OrchestratorConfig:
        """
        Loads config from the ORCHESTRATOR_CONFIG env var: base64-encoded
        JSON, decoded once here. orchestrator_api_shared_secret must be
        set; kaggle_api_token must be a KGAT_ token per account.
        """
        raw_env_value = os.environ.get(CONFIG_ENV_VAR)

        if raw_env_value:
            try:
                decoded_bytes = base64.b64decode(raw_env_value, validate=True)
            except (binascii.Error, ValueError) as e:
                logger.error(f"{CONFIG_ENV_VAR} is not valid base64: {e}")
                raise HTTPException(status_code=500, detail=f"{CONFIG_ENV_VAR} is not valid base64")

            try:
                config_dict = json.loads(decoded_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                logger.error(f"{CONFIG_ENV_VAR} did not decode to valid JSON: {e}")
                raise HTTPException(status_code=500, detail=f"{CONFIG_ENV_VAR} did not decode to valid JSON")
        else:
            file_path = os.environ.get("ORCHESTRATOR_CONFIG_PATH", "/app/orchestrator_config.json")
            if not os.path.exists(file_path):
                logger.error(f"Neither {CONFIG_ENV_VAR} env var nor file {file_path} is set.")
                raise HTTPException(status_code=500, detail=f"Neither {CONFIG_ENV_VAR} env var nor file {file_path} is set.")
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    config_dict = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                logger.error(f"File {file_path} did not decode to valid JSON: {e}")
                raise HTTPException(status_code=500, detail=f"File {file_path} did not decode to valid JSON: {e}")

        try:
            machine_shape = config_dict.get("machine_shape", "NvidiaTeslaT4")
            if machine_shape not in VALID_MACHINE_SHAPES:
                logger.warning(
                    f"{CONFIG_ENV_VAR} machine_shape={machine_shape!r} is not one of "
                    f"{sorted(VALID_MACHINE_SHAPES)}; using it as-is, but double-check "
                    f"it matches what Kaggle expects."
                )

            # Worker sources are embedded into generated notebooks via
            # %%writefile cells, so only local paths are needed -- never
            # URLs. Default to the sibling Proxy-Client/ directory next to
            # this file (which the Dockerfile also copies into the image).
            _orchestrator_dir = Path(__file__).resolve().parent
            _default_client_file = str(_orchestrator_dir.parent / "Proxy-Client" / "inferece_client.py")
            _default_subprocess_file = str(_orchestrator_dir.parent / "Proxy-Client" / "inference_runner_proc.py")
            _default_ssm_file = str(_orchestrator_dir.parent / "Proxy-Client" / "ssm_checkpoint_manager.py")
            _default_caps_file = str(_orchestrator_dir.parent / "Proxy-Client" / "model_capabilities.py")

            return OrchestratorConfig(
                proxy_url=config_dict.get("proxy_url", ""),
                proxy_shared_secret=config_dict.get("proxy_shared_secret", ""),
                orchestrator_port=config_dict.get("orchestrator_port", 5000),
                accounts=config_dict.get("accounts", []),
                hf_token=config_dict.get("hf_token"),
                inference_client_file=config_dict.get("inference_client_file") or _default_client_file,
                redis_url=config_dict.get("redis_url"),
                quota_refresh_interval_minutes=config_dict.get("quota_refresh_interval_minutes", 10),
                deployment_status_check_interval_seconds=config_dict.get("deployment_status_check_interval_seconds", 30),
                orchestrator_api_shared_secret=config_dict.get("orchestrator_api_shared_secret", ""),
                machine_shape=machine_shape,
                enable_tpu=config_dict.get("enable_tpu", False),
                inference_subprocess_file=config_dict.get("inference_subprocess_file") or _default_subprocess_file,
                ssm_checkpoint_manager_file=config_dict.get("ssm_checkpoint_manager_file") or _default_ssm_file,
                model_capabilities_file=config_dict.get("model_capabilities_file") or _default_caps_file,
                max_deployment_age_hours=config_dict.get("max_deployment_age_hours", 24.0),
                completed_deployment_retention_days=config_dict.get("completed_deployment_retention_days", 10.0),
                deployment_reconcile_interval_seconds=config_dict.get(
                    "deployment_reconcile_interval_seconds", 300
                ),
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to parse config: {e}")
            raise HTTPException(status_code=500, detail="Config parse failed")

    async def refresh_quotas(
        self,
        force_login: bool = False,
        manual_refresh: bool = False,
    ) -> Dict[str, bool]:
        """
        Refresh GPU quotas for all accounts concurrently using stored Playwright
        sessions (KaggleSessionManager) rather than logging into Kaggle sequentially.
        Returns a dict mapping account_id -> bool (success).
        """
        results_map: Dict[str, bool] = {}

        async def _refresh_single(account: AccountState):
            account_id = account.account_id
            try:
                result = await self.kaggle.refresh_quota(
                    account,
                    force_login=force_login,
                    manual_refresh=manual_refresh,
                )

                # Mirror the session manager's current view of this
                # account into AccountState, purely for /api/accounts
                # visibility and operator debugging.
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
        """Background task: refresh quotas lazily after startup without blocking server start."""
        try:
            # Small delay to let server fully start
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
        """
        Background task: re-check every account's live Kaggle kernels on
        a fixed schedule (config.deployment_reconcile_interval_seconds,
        default 5 minutes per account) and reconcile local deployment
        state to match -- Kaggle is the source of truth.

        A kernel can disappear on Kaggle's side without the orchestrator
        ever getting a clean delete/status signal: a notebook rejected at
        push time ("wrong slug"), a kernel that transitioned to "error"
        and was cleaned up, an out-of-band manual delete, or a transient
        Kaggle-side failure after push. In all those cases
        _reconcile_account_deployment (the same per-account logic startup
        reconciliation uses) lists the account's kernels, and if no
        orchestrator-owned kernel is found it clears account.deployment /
        self.deployments -- which is exactly what flips /api/accounts'
        `has_deployment` back to false and frees the account for a new
        deploy.

        Never raises: a failure reconciling one account is logged and
        skipped by _reconcile_account_deployment itself, and never aborts
        the rest of the accounts or the loop.
        """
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
        """Remove finished deployment records from self.deployments that are
        older than config.completed_deployment_retention_days (default 10 days).

        Only evicts records whose notebook_status is already one of
        stopped / completed / error — active deployments are never touched here
        (the live-kernel teardown path is _cleanup_expired_deployments).

        Also clears account.deployment for any account that still points at an
        evicted record, so has_deployment flips back to False cleanly.

        No Kaggle API calls are made. Never raises.
        """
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
            # Also clear account.deployment if it still references this record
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
        """
        Auto-clears any deployment older than
        config.max_deployment_age_hours (default 24h / one day),
        measured from DeploymentState.created_at. For each expired
        deployment this deletes the underlying Kaggle kernel (via the
        same delete_deployment path the DELETE /api/deployments/{id}
        endpoint uses) and removes it from local tracking, so long-
        running/forgotten deployments can't silently burn GPU quota
        or occupy an account's "one deployment at a time" slot
        forever.

        A no-op if max_deployment_age_hours is 0 or negative (feature
        disabled). Never raises: failure to clean up one deployment is
        logged and the sweep continues with the rest -- a stuck/failed
        cleanup this cycle just gets retried next cycle.
        """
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
        """Background task: poll deployment status periodically, and
        auto-expire deployments past config.max_deployment_age_hours."""
        interval = self.config.deployment_status_check_interval_seconds if self.config else 30

        while True:
            try:
                await asyncio.sleep(interval)

                for deployment in list(self.deployments.values()):
                    if deployment.notebook_status in ["completed", "error", "stopped"]:
                        continue

                    old_status = deployment.notebook_status
                    account = self.accounts.get(deployment.account_id)
                    # get_notebook_status already normalizes any enum
                    # into a plain string before returning it, so this
                    # assignment is always JSON-safe.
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
        """
        Checks if the configured auto-kill time (Kolkata time zone / IST, UTC+5:30)
        has arrived. If so, automatically stops and deletes all active deployments
        EXCEPT those with worker kill lock enabled (kill_locked == True).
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
        """
        Handles auto-failover when a deployment is queued with status 'idle' for >60s.
        Duplicates the deployment to another available account and starts it before
        terminating the old deployment. If failover to all candidate accounts fails,
        marks the deployment as failed ('error').
        """
        old_dep_id = deployment.deployment_id
        quota_needed = deployment.quota_reserved_seconds or 3600
        estimated_hours = max(1, math.ceil(quota_needed / 3600)) if isinstance(quota_needed, (int, float)) else 1

        # Track all previously failed/attempted account IDs for this deployment chain to prevent loops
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

        # Automatically stop and delete the old idle notebook
        try:
            await self.delete_deployment(old_dep_id)
        except Exception as e:
            logger.error(f"Error stopping old idle deployment {old_dep_id}: {e}")

        if new_deployment is None:
            # Mark deployment as failed if all candidate failovers failed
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

        # Early validation: Prevent combining vision projector (--mmproj) with MTP speculative decoding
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
            # In auto mode, if mmproj is provided and MTP is not explicitly forced True,
            # automatically disable MTP in deployment config so the vision model runs cleanly without crashing.
            if config is None:
                config = {}
            config["enable_mtp"] = False

        if account_id not in self.accounts:
            raise HTTPException(status_code=404, detail="Account not found")

        account = self.accounts[account_id]

        if not account.kaggle_api_token:
            raise HTTPException(
                status_code=400,
                detail=f"Account {account_id} has no kaggle_api_token configured in {CONFIG_ENV_VAR}."
            )

        quota_needed = estimated_hours * 3600
        if account.gpu_quota_remaining_seconds < quota_needed:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient quota. Need {quota_needed}s, have {account.gpu_quota_remaining_seconds}s"
            )

        if account.deployment:
            # Local state says this account is busy, but local state is
            # a cache, not the source of truth (see module docstring,
            # "STARTUP RECONCILIATION"). Before rejecting the request,
            # re-check what's actually live on Kaggle right now -- this
            # is exactly the case that produced the false-positive
            # "Account already has active deployment" error when the
            # notebook had already disappeared on Kaggle's side (e.g.
            # deleted out-of-band, or a Kaggle-side bug) but the
            # orchestrator process never got a chance to notice, so
            # account.deployment was left pointing at a dead deployment.
            live_deployment_id = await self._reconcile_account_deployment(account)
            if live_deployment_id and account.deployment:
                raise HTTPException(
                    status_code=400,
                    detail=f"Account already has active deployment: {account.deployment.deployment_id}"
                )
            # else: reconciliation found nothing live on Kaggle (or
            # confirmed the previous one is gone) and has already
            # cleared account.deployment itself -- fall through and
            # allow this deployment to proceed.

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

            # Prefer Kaggle's own last_run_time as the source of truth for
            # "when did this notebook actually start running" -- a fresh
            # push may not have a last_run_time yet (Kaggle hasn't
            # started executing it), in which case local time.time() is
            # used only as a placeholder until the next status/reconcile
            # pass picks up the real value.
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
        """
        Stop (delete the underlying Kaggle kernel) and remove a
        deployment from local tracking.

        Local tracking (self.deployments / account.deployment) is
        always cleared, even if the remote Kaggle delete call itself
        fails -- a transient Kaggle-side error deleting the kernel
        must never leave the account permanently stuck "occupied" by
        a deployment that create_deployment then refuses to replace.
        The next reconciliation pass (or the next deploy attempt,
        which now reconciles first -- see create_deployment) will
        confirm against Kaggle's live state regardless. The remote
        failure is still surfaced to the caller as a 500 so it isn't
        silently hidden.
        """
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

        # Clear the account's "active deployment" pointer unconditionally
        # (this is what actually frees the account up to accept a new
        # deployment). The record itself is kept in self.deployments,
        # marked "stopped", matching the existing convention elsewhere
        # (deployment_status_loop skips "stopped"/"completed"/"error"
        # deployments rather than expecting them removed) -- so deployment
        # history stays visible via GET /api/deployments.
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


###############################################################################
# FastAPI App
###############################################################################

app = FastAPI(title="Kaggle Orchestrator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

orch = Orchestrator()


@app.on_event("startup")
async def startup():
    await orch.startup()


@app.on_event("shutdown")
async def shutdown():
    await orch.shutdown()


###############################################################################
# Accounts Endpoints
###############################################################################


@app.get("/api/accounts", dependencies=[Depends(require_shared_secret)])
async def list_accounts():
    """Return all accounts sorted by remaining quota (ascending)."""
    accounts_list = sorted(
        orch.accounts.values(),
        key=lambda a: a.gpu_quota_remaining_seconds
    )

    return {
        "accounts": [
            {
                "account_id": a.account_id,
                "username": a.username,
                "kaggle_username": a.kaggle_username,
                "has_api_token": bool(a.kaggle_api_token),
                "gpu_quota_total_seconds": a.gpu_quota_total_seconds,
                "gpu_quota_used_seconds": a.gpu_quota_used_seconds,
                "gpu_quota_remaining_seconds": a.gpu_quota_remaining_seconds,
                "gpu_quota_refresh_time": a.gpu_quota_refresh_time,
                "last_quota_update": a.last_quota_update,
                "has_deployment": a.deployment is not None,
                "deployment_id": a.deployment.deployment_id if a.deployment else None,
                "session_status": a.session_status,
                "session_last_verified": a.session_last_verified,
                "session_next_reauth_after": a.session_next_reauth_after,
                "session_last_auth_failure": a.session_last_auth_failure,
            }
            for a in accounts_list
        ]
    }



@app.post("/api/accounts/refresh", dependencies=[Depends(require_shared_secret)])
async def refresh_all_accounts():
    """Refresh quotas and sessions for all accounts (recovering from SESSION_EXPIRED when fresh sessions exist)."""
    results_map = await orch.refresh_quotas(manual_refresh=True)
    orch.state.save(orch.accounts, orch.deployments)
    succeeded = [acc for acc, ok in results_map.items() if ok]
    failed = [acc for acc, ok in results_map.items() if not ok]
    logger.info(f"[REFRESH_COMPLETE] all_accounts succeeded={len(succeeded)} failed={len(failed)}")
    return {
        "status": "completed",
        "succeeded": succeeded,
        "failed": failed,
    }

@app.post("/api/accounts/{account_id}/refresh", dependencies=[Depends(require_shared_secret)])
async def refresh_account(account_id: str):
    """
    Refresh quota and session for a single account.
    Follows the recovery hierarchy (session test -> reload fallback/Redis -> reauth fallback).
    Raises HTTPException 502 if refresh fails, avoiding false success reporting.
    """
    if account_id not in orch.accounts:
        raise HTTPException(status_code=404, detail="Account not found")

    account = orch.accounts[account_id]
    result = await orch.kaggle.refresh_quota(account, manual_refresh=True)

    # Mirror current session state into AccountState
    snapshot = orch.sessions.get_status_snapshot(account.account_id)
    account.session_status = snapshot["status"]
    account.session_last_verified = snapshot["last_verified"]
    account.session_next_reauth_after = snapshot["next_reauth_after"]
    account.session_last_auth_failure = snapshot["last_auth_failure"]

    if result is None:
        orch.state.save(orch.accounts, orch.deployments)
        logger.error(f"[REFRESH_COMPLETE] account={account_id} result=failure status={account.session_status}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to refresh quota for account {account_id}: session expired or reauthentication failed (status={account.session_status})"
        )

    total, used, remaining, refresh_time = result
    account.gpu_quota_total_seconds = total
    account.gpu_quota_used_seconds = used
    account.gpu_quota_remaining_seconds = remaining
    account.gpu_quota_refresh_time = refresh_time
    account.last_quota_update = time.time()

    if orch.sessions.redis is not None:
        try:
            orch.sessions.redis.save_quota(account.account_id, {
                "gpu_quota_total_seconds": total,
                "gpu_quota_used_seconds": used,
                "gpu_quota_remaining_seconds": remaining,
                "gpu_quota_refresh_time": refresh_time,
                "last_quota_update": time.time(),
            })
            logger.info(f"[QUOTA_PERSIST] account={account_id} result=success")
        except Exception as e:
            logger.error(f"[QUOTA_PERSIST] account={account_id} result=failure: {e}")

    logger.info(f"Updated quota for {account.account_id}: {remaining}s remaining")

    await orch.websocket.broadcast({
        "event": "quota_update",
        "account_id": account.account_id,
        "gpu_quota_remaining_seconds": remaining,
        "gpu_quota_total_seconds": total,
        "gpu_quota_used_seconds": used,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    orch.state.save(orch.accounts, orch.deployments)
    logger.info(f"[REFRESH_COMPLETE] account={account_id} result=success remaining={remaining}s")

    return {
        "status": "success",
        "account_id": account.account_id,
        "gpu_quota_remaining_seconds": remaining,
        "gpu_quota_total_seconds": total,
        "gpu_quota_used_seconds": used,
    }

###############################################################################
# Deployments Endpoints
###############################################################################


@app.get("/api/deployments", dependencies=[Depends(require_shared_secret)])
async def list_deployments():
    """Return all deployments."""
    return {
        "deployments": [
            {
                "deployment_id": d.deployment_id,
                "account_id": d.account_id,
                "model_name": d.model_name,
                "model_repo": d.model_repo,
                "model_file": d.model_file,
                "mmproj_file": d.mmproj_file,
                "notebook_id": d.notebook_id,
                "notebook_url": d.notebook_url,
                "notebook_status": d.notebook_status,
                "worker_id": d.worker_id,
                "created_at": d.created_at,
                "started_at": d.started_at,
                "last_status_check": d.last_status_check,
                "error_message": d.error_message,
                "quota_reserved_seconds": d.quota_reserved_seconds,
                "kill_locked": d.kill_locked,
                "config": d.config,
            }
            for d in orch.deployments.values()
        ]
    }


@app.get("/api/deployments/{deployment_id}", dependencies=[Depends(require_shared_secret)])
async def get_deployment(deployment_id: str):
    """Get single deployment status."""
    if deployment_id not in orch.deployments:
        raise HTTPException(status_code=404, detail="Deployment not found")

    d = orch.deployments[deployment_id]
    return {
        "deployment_id": d.deployment_id,
        "account_id": d.account_id,
        "model_name": d.model_name,
        "model_repo": d.model_repo,
        "model_file": d.model_file,
        "mmproj_file": d.mmproj_file,
        "notebook_id": d.notebook_id,
        "notebook_url": d.notebook_url,
        "notebook_status": d.notebook_status,
        "worker_id": d.worker_id,
        "created_at": d.created_at,
        "started_at": d.started_at,
        "last_status_check": d.last_status_check,
        "error_message": d.error_message,
        "quota_reserved_seconds": d.quota_reserved_seconds,
        "kill_locked": d.kill_locked,
        "config": d.config,
    }


@app.post("/api/deployments/{deployment_id}/toggle-lock", dependencies=[Depends(require_shared_secret)])
async def toggle_deployment_lock(deployment_id: str):
    """Toggle worker kill lock for a deployment."""
    if deployment_id not in orch.deployments:
        raise HTTPException(status_code=404, detail="Deployment not found")

    deployment = orch.deployments[deployment_id]
    deployment.kill_locked = not deployment.kill_locked
    orch.save_state()

    await orch.websocket.broadcast({
        "event": "deployment_lock_changed",
        "deployment_id": deployment_id,
        "kill_locked": deployment.kill_locked,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    return {
        "deployment_id": deployment_id,
        "kill_locked": deployment.kill_locked,
    }


###############################################################################
# Settings Endpoints
###############################################################################


@app.get("/api/settings", dependencies=[Depends(require_shared_secret)])
async def get_settings():
    """Get orchestrator settings."""
    return {
        "scheduled_auto_kill_enabled": orch.scheduled_auto_kill_enabled,
        "scheduled_auto_kill_time": orch.scheduled_auto_kill_time,
        "timezone": "Asia/Kolkata (IST)",
    }


@app.post("/api/settings", dependencies=[Depends(require_shared_secret)])
async def update_settings(body: dict):
    """Update orchestrator settings."""
    if "scheduled_auto_kill_enabled" in body:
        orch.scheduled_auto_kill_enabled = bool(body["scheduled_auto_kill_enabled"])
    if "scheduled_auto_kill_time" in body:
        time_str = str(body["scheduled_auto_kill_time"]).strip()
        try:
            parts = time_str.split(":")
            if len(parts) == 2 and 0 <= int(parts[0]) <= 23 and 0 <= int(parts[1]) <= 59:
                orch.scheduled_auto_kill_time = f"{int(parts[0]):02d}:{int(parts[1]):02d}"
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid time format. Expected HH:MM")

    orch.save_state()
    return {
        "scheduled_auto_kill_enabled": orch.scheduled_auto_kill_enabled,
        "scheduled_auto_kill_time": orch.scheduled_auto_kill_time,
        "timezone": "Asia/Kolkata (IST)",
    }


@app.post("/api/deployments", dependencies=[Depends(require_shared_secret)])
async def deploy(body: dict):
    """Create new deployment."""
    try:
        account_id = body.get("account_id")
        model_repo = body.get("model_repo")
        model_file = body.get("model_file")
        mmproj_file = body.get("mmproj_file") or (body.get("config", {}) or {}).get("mmproj_file")
        model_name = body.get("model_name")
        estimated_hours = body.get("estimated_quota_hours", 1)
        deploy_config = body.get("config")

        if not all([account_id, model_repo, model_file, model_name]):
            raise HTTPException(
                status_code=400,
                detail="Missing required fields: account_id, model_repo, model_file, model_name"
            )

        if deploy_config is not None and not isinstance(deploy_config, dict):
            raise HTTPException(
                status_code=400,
                detail="'config' must be a JSON object of worker/llama.cpp settings."
            )

        deployment = await orch.create_deployment(
            account_id=account_id,
            model_repo=model_repo,
            model_file=model_file,
            model_name=model_name,
            estimated_hours=estimated_hours,
            config=deploy_config,
            mmproj_file=mmproj_file,
        )

        return {
            "deployment_id": deployment.deployment_id,
            "account_id": deployment.account_id,
            "notebook_url": deployment.notebook_url,
            "status": deployment.notebook_status,
            "worker_id": deployment.worker_id,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Deploy endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/deployments/{deployment_id}", dependencies=[Depends(require_shared_secret)])
async def undeploy(deployment_id: str):
    """Stop deployment (deletes the underlying Kaggle kernel)."""
    await orch.delete_deployment(deployment_id)
    return {"status": "stopped"}


@app.post("/api/deployments/{deployment_id}/refresh-status", dependencies=[Depends(require_shared_secret)])
async def refresh_status(deployment_id: str):
    """Force status refresh."""
    await orch.refresh_deployment(deployment_id)
    return {"status": "refreshed"}


###############################################################################
# Models Endpoints
###############################################################################


@app.get("/api/models/list-files", dependencies=[Depends(require_shared_secret)])
async def list_model_files(repo: str):
    """List GGUF files in HuggingFace repo."""
    try:
        files = await orch.hf.list_repo_files(repo)
        return {"repo": repo, "files": files}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list model files: {e}")
        raise HTTPException(status_code=500, detail=str(e))


###############################################################################
# Health Endpoint
###############################################################################


@app.get("/api/health", dependencies=[Depends(require_shared_secret)])
async def health():
    """Orchestrator health status."""
    deployments_running = sum(
        1 for d in orch.deployments.values()
        if d.notebook_status == "running"
    )
    deployments_idle = sum(
        1 for d in orch.deployments.values()
        if d.notebook_status == "idle"
    )
    sessions_expired = sum(
        1 for a in orch.accounts.values()
        if a.session_status == "SESSION_EXPIRED"
    )

    return {
        "status": "ok",
        "accounts_online": len(orch.accounts),
        "deployments_running": deployments_running,
        "deployments_idle": deployments_idle,
        "total_deployments": len(orch.deployments),
        "sessions_expired": sessions_expired,
    }


###############################################################################
# Dashboard Endpoint - Returns JSON status
###############################################################################

@app.get("/dashboard", dependencies=[Depends(require_shared_secret)])
async def dashboard_json():
    """Dashboard endpoint - returns deployment status JSON."""
    # Return comprehensive status for dashboard
    accounts_data = []
    for a in orch.accounts.values():
        accounts_data.append({
            "account_id": a.account_id,
            "username": a.username,
            "kaggle_username": a.kaggle_username,
            "has_api_token": bool(a.kaggle_api_token),
            "gpu_quota_total_seconds": a.gpu_quota_total_seconds,
            "gpu_quota_used_seconds": a.gpu_quota_used_seconds,
            "gpu_quota_remaining_seconds": a.gpu_quota_remaining_seconds,
            "gpu_quota_refresh_time": a.gpu_quota_refresh_time,
            "last_quota_update": a.last_quota_update,
            "has_deployment": a.deployment is not None,
            "deployment_id": a.deployment.deployment_id if a.deployment else None,
            "session_status": a.session_status,
            "session_last_verified": a.session_last_verified,
            "session_next_reauth_after": a.session_next_reauth_after,
            "session_last_auth_failure": a.session_last_auth_failure,
        })

    deployments_data = []
    for d in orch.deployments.values():
        deployments_data.append({
            "deployment_id": d.deployment_id,
            "account_id": d.account_id,
            "model_name": d.model_name,
            "model_repo": d.model_repo,
            "model_file": d.model_file,
            "notebook_id": d.notebook_id,
            "notebook_url": d.notebook_url,
            "notebook_status": d.notebook_status,
            "worker_id": d.worker_id,
            "created_at": d.created_at,
            "started_at": d.started_at,
            "last_status_check": d.last_status_check,
            "error_message": d.error_message,
            "quota_reserved_seconds": d.quota_reserved_seconds,
            "kill_locked": d.kill_locked,
            "config": d.config,
        })

    return {
        "accounts": accounts_data,
        "deployments": deployments_data,
        "summary": {
            "total_accounts": len(orch.accounts),
            "total_deployments": len(orch.deployments),
            "running_deployments": sum(1 for d in orch.deployments.values() if d.notebook_status == "running"),
            "idle_deployments": sum(1 for d in orch.deployments.values() if d.notebook_status == "idle"),
            "sessions_expired": sum(1 for a in orch.accounts.values() if a.session_status == "SESSION_EXPIRED"),
        }
    }


###############################################################################
# Proxy Request Logs Endpoint (Basic Auth)
###############################################################################

@app.get("/api/proxy-logs", dependencies=[Depends(require_shared_secret)])
async def get_proxy_logs():
    """Get proxy request logs (last 3 per model) from the shared proxy log file or proxy server."""
    log_file = os.environ.get("PROXY_LOGS_FILE", "/app/proxy_request_logs.json")
    if not os.path.exists(log_file) and os.path.exists("proxy_request_logs.json"):
        log_file = "proxy_request_logs.json"

    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    all_entries = []
                    for model_entries in data.values():
                        if isinstance(model_entries, list):
                            all_entries.extend(model_entries)
                    all_entries.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
                    return {"logs": all_entries[:30]}
        except Exception as e:
            logger.warning(f"Failed to read proxy log file '{log_file}': {e}")

    try:
        secret = orch.config.proxy_shared_secret if orch.config else ""
        headers = {"Authorization": f"Bearer {secret}"} if secret else {}
        async with httpx.AsyncClient(timeout=3.0) as client:
            res = await client.get("http://127.0.0.1:8000/api/proxy-logs", headers=headers)
            if res.status_code == 200:
                return res.json()
    except Exception as e:
        logger.warning(f"Failed to fetch logs from proxy server: {e}")

    return {"logs": []}


###############################################################################
# WebSocket Endpoint
###############################################################################


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time updates.

    Auth: browsers can't attach an Authorization header to a WebSocket
    handshake, so the client must instead connect with the shared secret
    as a query parameter, e.g. `wss://host/ws?secret=<orchestrator_api_shared_secret>`.
    The connection is rejected (closed with policy-violation code 1008)
    before being added to the broadcast set if the secret is missing or
    wrong.
    """
    if not _websocket_secret_is_valid(websocket):
        await websocket.close(code=WS_CLOSE_POLICY_VIOLATION)
        logger.warning("WebSocket connection rejected: missing or invalid secret query param.")
        return

    await orch.websocket.connect(websocket)

    try:
        while True:
            data = await websocket.receive_text()
            logger.debug(f"WebSocket received: {data}")
    except WebSocketDisconnect:
        await orch.websocket.disconnect(websocket)
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await orch.websocket.disconnect(websocket)


###############################################################################
# Main
###############################################################################

if __name__ == "__main__":
    try:
        raw_env_value = os.environ.get(CONFIG_ENV_VAR, "")
        config_dict = json.loads(base64.b64decode(raw_env_value).decode("utf-8")) if raw_env_value else {}
        port = config_dict.get("orchestrator_port", 5000)
    except Exception as e:
        print(f"Warning: Could not read {CONFIG_ENV_VAR}, using default port 5000: {e}")
        port = 5000

    print(f"Starting Kaggle Orchestrator on port {port}...")
    uvicorn.run(
        "orchestrator:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info"
    )