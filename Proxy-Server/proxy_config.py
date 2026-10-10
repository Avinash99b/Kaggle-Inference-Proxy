"""
proxy_config.py
================================================================================
Configuration models, loading, constants, token auth, request logging, and
context window validation for the OpenAI-compatible proxy server.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import Header, HTTPException, Request
from fastapi.security.utils import get_authorization_scheme_param
from starlette import status


# --------------------------------------------------------------------------- #
# Constants & Defaults
# --------------------------------------------------------------------------- #

CONFIG_PATH = os.environ.get("PROXY_CONFIG_PATH", "proxy_server_config.json")
CONFIG_ENV_VAR = "PROXY_SERVER_CONFIG"
PROXY_SETTINGS_PATH = os.environ.get("PROXY_SETTINGS_PATH", "proxy_settings.json")

DEFAULT_RUNTIME_SETTINGS: Dict[str, Any] = {
    "client_api_keys": ["sk-your-api-key-here"],
    "max_queue_size_per_worker": 100,
    "request_timeout_seconds": 300,
    "long_poll_timeout_seconds": 40,
    "job_delivery_ack_timeout_seconds": 15,
    "worker_offline_after_seconds": 90,
    "worker_reconnect_grace_seconds": 30,
    "auth_timestamp_skew_seconds": 300,
    "client_disconnect_check_interval_seconds": 1.0,
    "stream_ping_interval_seconds": 1.0,
    "stalled_stream_grace_seconds": 15,
    "websocket": {
        "heartbeat_interval_seconds": 20,
        "heartbeat_timeout_seconds": 60,
    },
    "retry": {
        "max_job_retries": 1,
    },
    "routing": {
        "prefer_least_busy_gpu": True,
        "fallback_to_round_robin": True,
        "affinity_header": "X-Worker-Id",
    },
    "logging": {
        "level": "INFO",
        "file": "proxy_server.log",
    },
    "dashboard": {
        "enabled": True,
        "refresh_seconds": 5,
    },
    "cors": {
        "enabled": True,
        "allow_origins": ["*"],
    },
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "host": "0.0.0.0",
    "port": 8000,
    "worker_shared_secret": "change-me-worker-secret",
    "orchestrator_api_shared_secret": "",
    **DEFAULT_RUNTIME_SETTINGS,
}


# --------------------------------------------------------------------------- #
# Config Loading
# --------------------------------------------------------------------------- #

def _merge_config(defaults: dict, overlay: dict) -> dict:
    """Deep-merge `overlay` onto `defaults` (one level of nested dicts, which
    is all this config shape uses), without mutating either input."""
    merged = json.loads(json.dumps(defaults))
    merged.update(overlay)
    for k, v in defaults.items():
        if isinstance(v, dict) and isinstance(overlay.get(k), dict):
            merged[k] = {**v, **overlay[k]}
    return merged


def load_config_from_env(var_name: str, defaults: dict) -> Optional[dict]:
    """If `var_name` is set, decode it as base64-encoded JSON and merge it
    onto `defaults`. Returns None if the env var isn't set, so the caller
    can fall back to file-based config. Raises a clear error if the env var
    is set but malformed, rather than silently ignoring it."""
    raw = os.environ.get(var_name)
    if raw is None or raw.strip() == "":
        return None
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as e:
        raise RuntimeError(
            f"Environment variable {var_name} is set but is not valid "
            f"base64: {e}") from e
    try:
        parsed = json.loads(decoded.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise RuntimeError(
            f"Environment variable {var_name} decoded from base64 but is "
            f"not valid JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Environment variable {var_name} must decode to a JSON object, "
            f"got {type(parsed).__name__}.")
    print(f"[proxy_server_multi] Loaded config from ${var_name} "
          f"(base64-encoded JSON env var); ignoring '{CONFIG_PATH}'.")
    return _merge_config(defaults, parsed)


def _load_persisted_settings(path: str) -> dict:
    """Loads runtime settings from persistent JSON file if it exists."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[proxy_server_multi] Warning: Failed to read {path}: {e}")
    return {}


def load_or_create_config(path: str, defaults: dict) -> dict:
    """Load config with the following precedence:

    1. PROXY_SERVER_CONFIG env var (base64-encoded JSON) if set -- no file
       is read or written in this case.
    2. JSON config file at `path`, backfilling any missing keys from
       persisted runtime settings and `defaults` without clobbering user edits.
    3. If neither is present, write out a default bootstrap config file to `path` and
       use the defaults.
    """
    persisted_settings = _load_persisted_settings(PROXY_SETTINGS_PATH)
    base_defaults = _merge_config(defaults, persisted_settings)

    from_env = load_config_from_env(CONFIG_ENV_VAR, base_defaults)
    if from_env is not None:
        return from_env

    if not os.path.exists(path):
        # Write minimal bootstrap config template if no file exists
        minimal_bootstrap = {
            "host": "0.0.0.0",
            "port": 8000,
            "worker_shared_secret": "change-me-worker-secret",
            "orchestrator_api_shared_secret": "",
        }
        try:
            with open(path, "w") as f:
                json.dump(minimal_bootstrap, f, indent=2)
            print(f"[proxy_server_multi] Created minimal bootstrap config at '{path}'.")
        except Exception:
            pass
        return json.loads(json.dumps(base_defaults))

    with open(path, "r") as f:
        cfg = json.load(f)
    return _merge_config(base_defaults, cfg)


CONFIG = load_or_create_config(CONFIG_PATH, DEFAULT_CONFIG)


def get_proxy_runtime_settings() -> dict:
    """Return dictionary of current proxy runtime settings (safe for UI/API)."""
    settings = {}
    for k, v in DEFAULT_RUNTIME_SETTINGS.items():
        val = CONFIG.get(k)
        if isinstance(v, dict) and isinstance(val, dict):
            settings[k] = {**v, **val}
        elif val is not None:
            settings[k] = val
        else:
            settings[k] = v

    settings["_bootstrap"] = {
        "host": CONFIG.get("host", "0.0.0.0"),
        "port": CONFIG.get("port", 8000),
        "worker_secret_configured": bool(CONFIG.get("worker_shared_secret")),
        "orchestrator_secret_configured": bool(CONFIG.get("orchestrator_api_shared_secret")),
    }
    return settings


def save_proxy_runtime_settings(settings: dict, path: str = PROXY_SETTINGS_PATH) -> dict:
    """Save runtime settings to proxy_settings.json and hot-reload in CONFIG."""
    global CONFIG
    # Deep merge into CONFIG
    merged = _merge_config(CONFIG, settings)
    CONFIG.clear()
    CONFIG.update(merged)

    # Persist runtime settings
    try:
        to_save = {}
        for k in DEFAULT_RUNTIME_SETTINGS:
            if k in CONFIG:
                to_save[k] = CONFIG[k]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2)
        logger.info(f"Saved proxy runtime settings to {path}")
    except Exception as e:
        logger.warning(f"Failed to save proxy runtime settings to {path}: {e}")

    # Hot reload logging level if present
    if "logging" in settings and isinstance(settings["logging"], dict):
        lvl_name = settings["logging"].get("level")
        if lvl_name:
            lvl = getattr(logging, str(lvl_name).upper(), logging.INFO)
            logger.setLevel(lvl)

    return get_proxy_runtime_settings()


# --------------------------------------------------------------------------- #
# Logging Setup
# --------------------------------------------------------------------------- #

log_level = getattr(logging, CONFIG["logging"].get("level", "INFO").upper(), logging.INFO)
logging.basicConfig(
    level=log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(CONFIG["logging"].get("file", "proxy_server.log")),
    ],
)
logger = logging.getLogger("proxy_server_multi")


# --------------------------------------------------------------------------- #
# Request/Response Logging (last 3 requests per model, persisted to file)
# --------------------------------------------------------------------------- #

PROXY_LOGS_FILE = Path(os.environ.get("PROXY_LOGS_FILE", "/app/proxy_request_logs.json"))

# Cache of the parsed log file keyed by (mtime_ns, size); see _load_proxy_logs.
_PROXY_LOGS_CACHE: Optional[tuple] = None
# Serialises read-modify-write of the log file. log_proxy_request() dispatches
# _sync_log_proxy_request on executor threads, so two requests finishing
# concurrently could otherwise clobber each other's entries (lost updates) or
# interleave writes and corrupt the file.
_PROXY_LOGS_LOCK = threading.RLock()


def _load_proxy_logs() -> Dict[str, List[dict]]:
    """Load per-model logs from JSON file.

    Cached by (mtime_ns, size) so repeated dashboard polls do not re-parse the
    whole file on every request. The file is small (a bounded number of models
    x last-3 entries) but re-reading/parsing it synchronously on the event loop
    for every poll added avoidable latency.
    """
    global _PROXY_LOGS_CACHE
    try:
        stat = PROXY_LOGS_FILE.stat()
        cache_key = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {}
    with _PROXY_LOGS_LOCK:
        cached = _PROXY_LOGS_CACHE
        if cached is not None and cached[0] == cache_key:
            return cached[1]
    try:
        with open(PROXY_LOGS_FILE, "r") as f:
            logs = json.load(f)
    except Exception:
        return {}
    with _PROXY_LOGS_LOCK:
        _PROXY_LOGS_CACHE = (cache_key, logs)
    return logs


def _save_proxy_logs(logs: Dict[str, List[dict]]) -> None:
    """Save per-model logs to JSON file."""
    global _PROXY_LOGS_CACHE
    try:
        with open(PROXY_LOGS_FILE, "w") as f:
            json.dump(logs, f)
        # Written logs differ from whatever is cached; drop it so the next read
        # reflects the file (the mtime/size key would also catch this, but
        # invalidating explicitly avoids aliasing the caller's mutated dict).
        with _PROXY_LOGS_LOCK:
            _PROXY_LOGS_CACHE = None
    except Exception as e:
        logger.warning(f"Failed to save proxy logs: {e}")


def _sync_log_proxy_request(endpoint: str, method: str, request_body: dict,
                            response_body: dict, status_code: int,
                            worker_id: Optional[str] = None):
    """Log request/response with token counts, grouped by model, last 3 per model (synchronous helper)."""
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    model = request_body.get("model") if isinstance(request_body, dict) else None
    if not model:
        model = "unknown"

    if response_body and isinstance(response_body, dict):
        usage = response_body.get("usage", {})
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens", 0) or 0
            completion_tokens = usage.get("completion_tokens", 0) or 0
            total_tokens = usage.get("total_tokens", 0) or (prompt_tokens + completion_tokens)

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "method": method,
        "worker_id": worker_id,
        "status_code": status_code,
        "request": request_body if isinstance(request_body, dict) else {},
        "response": response_body if isinstance(response_body, dict) else {},
    }

    # Hold the lock across the whole read-modify-write so concurrent executor
    # threads cannot lose entries or interleave partial writes.
    with _PROXY_LOGS_LOCK:
        logs = _load_proxy_logs()
        if model not in logs:
            logs[model] = []
        logs[model].insert(0, log_entry)
        logs[model] = logs[model][:3]  # keep only last 3 per model
        _save_proxy_logs(logs)

    logger.info(f"Request logged: {method} {endpoint} | Tokens: {prompt_tokens}+{completion_tokens}={total_tokens} | Worker: {worker_id} | Model: {model}")


def log_proxy_request(endpoint: str, method: str, request_body: dict,
                      response_body: dict, status_code: int,
                      worker_id: Optional[str] = None):
    """Non-blocking wrapper around _sync_log_proxy_request to avoid event-loop disk I/O."""
    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _sync_log_proxy_request, endpoint, method,
                             request_body, response_body, status_code, worker_id)
    except RuntimeError:
        _sync_log_proxy_request(endpoint, method, request_body, response_body,
                                status_code, worker_id)


def get_proxy_logs() -> List[dict]:
    """Get all request logs across all models (newest first, max 3 per model)."""
    logs = _load_proxy_logs()
    all_entries = []
    for model_entries in logs.values():
        all_entries.extend(model_entries)
    all_entries.sort(key=lambda x: x["timestamp"], reverse=True)
    return all_entries[:30]


# --------------------------------------------------------------------------- #
# Bearer Token Auth (like orchestrator) - uses worker_shared_secret
# --------------------------------------------------------------------------- #

def _constant_time_eq(a: str, b: str) -> bool:
    """Constant-time string comparison to avoid timing side-channels on secret checks."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _get_orchestrator_api_secret_fallback() -> str:
    """Helper to load orchestrator_api_shared_secret from environment or config file if present."""
    raw_env = os.environ.get("ORCHESTRATOR_CONFIG")
    if raw_env:
        try:
            decoded = base64.b64decode(raw_env, validate=True).decode("utf-8")
            data = json.loads(decoded)
            secret = data.get("orchestrator_api_shared_secret")
            if secret:
                return secret
        except Exception:
            pass

    candidate_paths = [
        os.environ.get("ORCHESTRATOR_CONFIG_PATH"),
        "/app/orchestrator_config.json",
        "orchestrator_config.json",
        "Orchestrator/orchestrator_config.json",
        "../Orchestrator/orchestrator_config.json",
    ]
    for p in candidate_paths:
        if p and os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    secret = data.get("orchestrator_api_shared_secret")
                    if secret:
                        return secret
            except Exception:
                pass
    return ""


def require_proxy_shared_secret(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    """
    FastAPI dependency enforcing shared secret or client API key authentication
    on dashboard and admin endpoints (/kill-all, /worker/.../kill, /worker/.../set-context, etc.).
    Supports Bearer token, Basic Auth, '?secret=' query param, and 'orch_secret' cookie.
    Accepts orchestrator_api_shared_secret as well as worker_shared_secret.
    """
    worker_secret = CONFIG.get("worker_shared_secret", "")
    orch_secret = CONFIG.get("orchestrator_api_shared_secret", "")
    if not orch_secret:
        orch_secret = _get_orchestrator_api_secret_fallback()

    client_keys = CONFIG.get("client_api_keys", [])

    valid_secrets = set()
    if orch_secret:
        valid_secrets.add(orch_secret)
    if worker_secret:
        valid_secrets.add(worker_secret)
    for k in client_keys:
        if k:
            valid_secrets.add(k)

    if not valid_secrets:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")

    def _is_valid(token: str) -> bool:
        return any(_constant_time_eq(token, s) for s in valid_secrets)

    # 1. Check Authorization header (Bearer or Basic)
    if authorization:
        scheme, credentials = get_authorization_scheme_param(authorization)
        if scheme.lower() == "bearer" and credentials:
            if _is_valid(credentials):
                return
        elif scheme.lower() == "basic" and credentials:
            try:
                decoded = base64.b64decode(credentials).decode("utf-8")
                pass_part = decoded.split(":", 1)[-1] if ":" in decoded else decoded
                if _is_valid(pass_part):
                    return
            except Exception:
                pass

    # 2. Check query parameter '?secret=' or '?token='
    query_secret = request.query_params.get("secret") or request.query_params.get("token")
    if query_secret and _is_valid(query_secret):
        return

    # 3. Check cookie 'orch_secret' or 'proxy_secret'
    cookie_secret = request.cookies.get("orch_secret") or request.cookies.get("proxy_secret")
    if cookie_secret:
        import urllib.parse
        unquoted = urllib.parse.unquote(cookie_secret)
        if _is_valid(unquoted):
            return

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


# --------------------------------------------------------------------------- #
# Auth helpers
# --------------------------------------------------------------------------- #

def openai_error(message: str, err_type: str = "server_error", code: Optional[str] = None,
                 status: Optional[int] = None) -> dict:
    return {
        "error": {
            "message": message,
            "type": err_type,
            "param": None,
            "code": code,
        }
    }


def check_client_key(authorization: Optional[str]) -> None:
    """Client -> Proxy auth: simple bearer token, like a real OpenAI API key."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail=openai_error(
            "Missing or malformed Authorization header.", "invalid_request_error"))
    token = authorization[len("Bearer "):].strip()
    worker_secret = CONFIG.get("worker_shared_secret", "")
    valid_keys = set(CONFIG.get("client_api_keys", []))
    if worker_secret:
        valid_keys.add(worker_secret)
    if token not in valid_keys:
        raise HTTPException(status_code=401, detail=openai_error(
            "Invalid API key.", "invalid_request_error"))


def make_worker_signature(worker_id: str, timestamp: str, secret: str) -> str:
    msg = f"{worker_id}:{timestamp}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


def verify_worker_auth(worker_id: str, timestamp: str, signature: str) -> bool:
    """Worker -> Proxy auth: HMAC over worker_id+timestamp with shared secret,
    with a timestamp freshness check to reduce replay risk."""
    try:
        ts = float(timestamp)
    except (TypeError, ValueError):
        return False
    skew = CONFIG.get("auth_timestamp_skew_seconds", 300)
    if abs(time.time() - ts) > skew:
        return False
    expected = make_worker_signature(worker_id, timestamp, CONFIG["worker_shared_secret"])
    return hmac.compare_digest(expected, signature or "")


# --------------------------------------------------------------------------- #
# Token Estimation & Context Validation
# --------------------------------------------------------------------------- #

def _estimate_tokens_from_chars(text: str) -> int:
    if not text:
        return 0
    return max(0, len(str(text)) // 4)


def _estimate_chat_prompt_tokens(messages: list, tools: Optional[list] = None,
                                 tool_choice: Any = None) -> int:
    """Estimate prompt tokens for chat messages, including tool schemas and
    tool-call metadata (which llama-server adds to the rendered prompt).

    This is deliberately a conservative-but-not-pessimistic heuristic used only
    to reject requests that clearly cannot fit; it must not reject a valid
    ~32k prompt on an n_ctx=128k worker.
    """
    total_tokens = 0
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        # Per-message role/formatting overhead in the rendered chat template.
        total_tokens += 4
        content = m.get("content")
        if isinstance(content, str):
            total_tokens += max(0, len(content) // 4)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        total_tokens += max(0, len(str(part.get("text") or "")) // 4)
                    elif part.get("type") in ("image_url", "image", "video") or "image_url" in part or "image" in part:
                        total_tokens += 2048
                    else:
                        total_tokens += max(0, len(str(part)) // 4)
                elif isinstance(part, str):
                    total_tokens += max(0, len(part) // 4)
        elif content is not None:
            total_tokens += max(0, len(str(content)) // 4)

        # Assistant -> tool-call requests carry function names/arguments that
        # are rendered into the prompt; tool results carry the call id.
        tool_calls = m.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        total_tokens += max(0, len(str(fn.get("name") or "")) // 4)
                        total_tokens += max(0, len(str(fn.get("arguments") or "")) // 4)
                    total_tokens += 8
        if m.get("tool_call_id"):
            total_tokens += 4
        if m.get("name"):
            total_tokens += max(0, len(str(m["name"])) // 4)

    # Tool schemas are injected into the system prompt by the chat template.
    if isinstance(tools, list) and tools:
        total_tokens += max(0, len(json.dumps(tools)) // 4)
    if tool_choice is not None and not isinstance(tool_choice, (str, type(None))):
        total_tokens += max(0, len(json.dumps(tool_choice)) // 4)
    return total_tokens


def _validate_context_fits_or_400(*, worker: Any, kind: str,
                                  messages: Optional[list] = None,
                                  prompt: Optional[str] = None,
                                  max_tokens: Optional[int] = None,
                                  tools: Optional[list] = None,
                                  tool_choice: Any = None) -> None:
    """Reject requests that can't fit into the worker's loaded n_ctx."""
    n_ctx = getattr(worker, "effective_n_ctx", getattr(worker, "n_ctx", None))
    if not n_ctx:
        return

    if kind == "chat":
        prompt_tokens = _estimate_chat_prompt_tokens(
            messages or [], tools=tools, tool_choice=tool_choice)
    elif kind == "completion":
        prompt_tokens = _estimate_tokens_from_chars(prompt or "")
    else:
        return

    if max_tokens is None:
        # No explicit cap: generation may use whatever remains. A request only
        # fails here if the prompt itself already exceeds the context.
        gen_budget = max(0, n_ctx - prompt_tokens)
    else:
        gen_budget = max_tokens

    total = prompt_tokens + gen_budget
    if prompt_tokens >= n_ctx or total > n_ctx:
        raise HTTPException(
            status_code=400,
            detail=openai_error(
                (
                    "This model's maximum context length is "
                    f"{n_ctx} tokens. "
                    f"However, your request was approximately {total} tokens "
                    "(prompt + max_tokens). Please reduce the prompt length "
                    "or decrease max_tokens."
                ),
                "invalid_request_error",
                code="context_length_exceeded",
            ),
        )
