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
from collections import deque
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid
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
    "client_disconnect_check_interval_seconds": 0.5,
    "stream_ping_interval_seconds": 1.0,
    "stalled_stream_grace_seconds": 15,
    "websocket": {
        # Informational: the proxy itself does not poll; workers drive
        # liveness by sending heartbeats every few seconds (5s in the worker's
        # transport.heartbeat_interval_seconds).
        "heartbeat_interval_seconds": 20,
        "heartbeat_timeout_seconds": 60,
        # Keep a bound socket's worker_id for this long after its last
        # heartbeat before a *different* process may evict it. Set well above
        # the worker's 5s heartbeat interval and below heartbeat_timeout.
        "takeover_guard_seconds": 12,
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
        "inference_log_retention_days": 3.0,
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
# Inference Request/Response Logging
#
# All OpenAI-compatible requests (streaming and non-streaming) are recorded in
# an append-only JSON Lines (JSONL) file — one compact JSON object per line,
# written oldest-first so the newest entry is the last line. Appends are O(1);
# the file is only fully rewritten (pruned + capped + atomically replaced)
# periodically or when it grows past a size threshold. Reads are bounded by a
# retention window (CONFIG["logging"]["inference_log_retention_days"], default
# 3 days) plus a hard entry cap (MAX_INFERENCE_LOG_ENTRIES). Image payloads in
# logged requests/responses are redacted to the literal string "<Image>".
#
# Each entry also records prefill latency (time-to-first-token) twice:
#   * ``ttft_ms``        -- measured by THIS proxy: from the client request
#                           arriving to the first generated token being sent.
#   * ``client_ttft_ms`` -- measured by the inference worker (the "inference
#                           client") and reported back over the worker channel.
# The two together separate backend prefill cost from transport/queue overhead.
# Both are ``None`` for non-streaming requests, where no separate first-token
# event exists (the whole response arrives at once). See _coerce_ms.
# --------------------------------------------------------------------------- #

PROXY_LOGS_FILE = Path(os.environ.get("PROXY_LOGS_FILE", "/app/proxy_request_logs.json"))

# Hard upper bound on the number of retained entries, so a runaway client or a
# huge retention window cannot grow the file (and the in-memory ring buffer) unbounded.
# Memory Footprint Justification:
# All payloads in _PROXY_LOGS_CACHE are pre-sanitized by sanitize_log_payload()
# prior to persistence and caching: image/video blobs are replaced with literal "<Image>"
# (8 bytes) and embedding vectors are truncated from thousands of floats to a 4-float
# preview (~40 bytes). Typical chat completion entries average ~2-4 KB. Caching up to
# 10,000 sanitized records in memory occupies ~20-40 MB of heap (well below standard
# 1-2 GB container limits), entirely avoiding disk re-reads and JSON parsing overhead
# on the serving path while guaranteeing O(1) pagination across the full retention window.
MAX_INFERENCE_LOG_ENTRIES = 10000

# Compaction policy: after this many appends (or once the JSONL file grows past
# MAX_LOG_FILE_BYTES) the store is pruned + capped + atomically rewritten.
# Between compactions each request costs a single O(1) line append instead of a
# full re-read/re-serialize of every retained entry.
COMPACT_EVERY_APPENDS = 200
MAX_LOG_FILE_BYTES = 16 * 1024 * 1024

# Content-block types whose payloads are images/videos and must be redacted.
_IMAGE_BLOCK_TYPES = {"image_url", "image", "input_image", "video", "video_url"}
# Keys inside an image content block that carry the (potentially huge) payload.
_IMAGE_PAYLOAD_KEYS = (
    "image_url", "image", "input_image", "video_url", "data", "b64_json", "url",
    "source",
)
# Keys whose *string* value may itself be an inline image (data URI / long blob).
_IMAGE_STRING_KEYS = ("image_url", "image", "input_image")

# Cache of the parsed log file keyed by (mtime_ns, size); see _load_proxy_logs.
_PROXY_LOGS_CACHE: Optional[tuple] = None
# Number of appends since the last compaction; reset by _compact_log_store().
_LOG_APPENDS_SINCE_COMPACT = 0

# Keys that identify a single log-entry dict (vs a legacy model->list mapping).
_ENTRY_KEYS = frozenset({"endpoint", "id", "timestamp", "timestamp_ms", "status_code"})
# Serialises read-modify-write of the log file. log_proxy_request() dispatches
# _sync_log_proxy_request on executor threads, so two requests finishing
# concurrently could otherwise clobber each other's entries (lost updates) or
# interleave writes and corrupt the file.
_PROXY_LOGS_LOCK = threading.RLock()


def _looks_like_inline_image_string(val: str) -> bool:
    """Heuristic: a string is likely an inline image (data URI or long blob)."""
    if not isinstance(val, str):
        return False
    if val.strip().lower().startswith("data:"):
        return True
    return len(val) > 256


def _redact_images(value: Any) -> Any:
    """Recursively redact image/video payloads. Never raises on odd shapes."""
    if isinstance(value, dict):
        is_image_block = (
            isinstance(value.get("type"), str)
            and value["type"].lower() in _IMAGE_BLOCK_TYPES
        )
        out: Dict[str, Any] = {}
        for key, val in value.items():
            if is_image_block and key in _IMAGE_PAYLOAD_KEYS:
                out[key] = "<Image>"
            elif key in ("images", "files") and isinstance(val, list):
                # /v1/systemone sends top-level `images`/`files` arrays of
                # inline data-URL strings; redact each inline image string and
                # recurse into anything else so multi-MB blobs are never stored.
                out[key] = [
                    "<Image>" if isinstance(item, str)
                    and _looks_like_inline_image_string(item)
                    else _redact_images(item)
                    for item in val
                ]
            elif key == "image_url" and isinstance(val, dict):
                out[key] = "<Image>"
            elif key in _IMAGE_STRING_KEYS and isinstance(val, str) \
                    and _looks_like_inline_image_string(val):
                out[key] = "<Image>"
            else:
                out[key] = _redact_images(val)
        return out
    if isinstance(value, list):
        return [_redact_images(item) for item in value]
    return value


def redact_images(obj: Any) -> Any:
    """Public deep-copy redaction of image/video payloads to "<Image>"."""
    try:
        return _redact_images(obj)
    except Exception:
        # Redaction must never break logging; fall back to the original object.
        return obj


# --------------------------------------------------------------------------- #
# Embedding vectors are enormous (one float per dimension, per input) and are
# useless to store verbatim — a single batched 4096-dim response can be many
# megabytes. Persisting them unbounded is what OOMs the proxy, so any embedding
# vector is replaced with a tiny numeric preview: [first 2, "..", last 2].
# --------------------------------------------------------------------------- #

EMBEDDING_PREVIEW_HEAD = 2
EMBEDDING_PREVIEW_TAIL = 2
# Any longer all-numeric array in a payload is treated as a vector and previewed,
# even when it is not under a recognised "embedding" key.
_LONG_NUMERIC_ARRAY = 64
_EMBEDDING_KEYS = ("embedding", "embeddings")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _preview_vector(vec: Any) -> Any:
    """Return ``[first 2, "..", last 2]`` for a long numeric vector."""
    if len(vec) <= EMBEDDING_PREVIEW_HEAD + EMBEDDING_PREVIEW_TAIL:
        return list(vec)
    return (
        list(vec[:EMBEDDING_PREVIEW_HEAD])
        + [".."]
        + list(vec[-EMBEDDING_PREVIEW_TAIL:])
    )


def _truncate_embedding_value(val: Any) -> Any:
    """Preview a single vector, a list of vectors, or recurse into a mapping."""
    if isinstance(val, list):
        if val and all(isinstance(x, list) for x in val):
            # list of vectors (e.g. the raw `embeddings` field)
            return [
                _preview_vector(x) if all(_is_number(v) for v in x)
                else _truncate_embeddings(x)
                for x in val
            ]
        if all(_is_number(x) for x in val):
            return _preview_vector(val)
        return _truncate_embeddings(val)
    if isinstance(val, dict):
        return _truncate_embeddings(val)
    return val


def _truncate_embeddings(value: Any) -> Any:
    """Recursively replace embedding vectors with a small preview. Never raises."""
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, val in value.items():
            if key in _EMBEDDING_KEYS:
                out[key] = _truncate_embedding_value(val)
            else:
                out[key] = _truncate_embeddings(val)
        return out
    if isinstance(value, list):
        if value and len(value) > _LONG_NUMERIC_ARRAY and all(_is_number(x) for x in value):
            return _preview_vector(value)
        return [_truncate_embeddings(item) for item in value]
    return value


def sanitize_log_payload(obj: Any) -> Any:
    """Deep-copy a request/response for logging.

    Redacts image/video payloads to ``"<Image>"`` and replaces embedding vectors
    with a ``[first 2, "..", last 2]`` preview so full float arrays are never
    persisted. Always returns something loggable (never raises).
    """
    try:
        return redact_images(_truncate_embeddings(obj))
    except Exception:
        try:
            return _truncate_embeddings(obj)
        except Exception:
            return obj


def _retention_days() -> float:
    try:
        return float(
            CONFIG.get("logging", {}).get("inference_log_retention_days", 3.0))
    except (TypeError, ValueError):
        return 3.0


def _entry_timestamp_ms(entry: Any) -> Optional[int]:
    """Best-effort epoch-ms for an entry, or None when it can't be determined."""
    if not isinstance(entry, dict):
        return None
    raw = entry.get("timestamp_ms")
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    ts = entry.get("timestamp")
    if isinstance(ts, str) and ts:
        try:
            parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return int(parsed.timestamp() * 1000)
        except (ValueError, TypeError):
            return None
    return None


def _entry_sort_key(entry: Any) -> int:
    ts_ms = _entry_timestamp_ms(entry)
    return ts_ms if ts_ms is not None else 0


def _prune_logs(logs: List[dict]) -> List[dict]:
    """Drop entries older than the retention window and enforce the hard cap."""
    retention = _retention_days()
    cutoff_ms = int((time.time() - retention * 86400) * 1000)
    kept: List[dict] = []
    for entry in logs:
        if not isinstance(entry, dict):
            continue
        ts_ms = _entry_timestamp_ms(entry)
        if ts_ms is None or ts_ms >= cutoff_ms:
            # Entries with no determinable timestamp are kept (never silently
            # discard data we cannot reason about).
            kept.append(entry)
    return kept[:MAX_INFERENCE_LOG_ENTRIES]


def _flatten_logs(data: Any) -> List[dict]:
    """Normalise a parsed log payload into a flat list of dict entries.

    Accepts the current on-disk shape (a list, newest first) as well as the
    legacy grouped shape ({model: [entries, ...]}).
    """
    entries: List[dict] = []
    if isinstance(data, list):
        entries = [e for e in data if isinstance(e, dict)]
    elif isinstance(data, dict):
        for model_entries in data.values():
            if isinstance(model_entries, list):
                entries.extend(e for e in model_entries if isinstance(e, dict))
    return entries


def _write_jsonl_atomic(entries_newest_first: List[dict]) -> None:
    """Atomically write entries as JSON Lines, oldest-first (newest last).

    Uses a temp file in the same directory plus ``os.replace`` so a crash
    mid-write can never leave a partially-written/corrupt log file.
    """
    parent = PROXY_LOGS_FILE.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    content = "".join(
        json.dumps(entry, separators=(",", ":")) + "\n"
        for entry in reversed(entries_newest_first)
    )
    fd, tmp_path = tempfile.mkstemp(
        dir=str(parent), prefix=PROXY_LOGS_FILE.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, PROXY_LOGS_FILE)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _log_file_size() -> int:
    try:
        return PROXY_LOGS_FILE.stat().st_size
    except OSError:
        return 0


def _is_entry_dict(obj: Any) -> bool:
    """True if ``obj`` looks like a single JSONL log-entry dict."""
    return isinstance(obj, dict) and bool(_ENTRY_KEYS & set(obj.keys()))


def _looks_like_whole_document() -> bool:
    """Cheaply detect a legacy whole-document JSON file (array / dict-of-lists).

    Reads only the first line, so it never re-reads a large JSONL log file.
    """
    try:
        with open(PROXY_LOGS_FILE, "r", encoding="utf-8") as f:
            first = f.readline()
    except Exception:
        return False
    stripped = first.lstrip()
    if not stripped:
        return False
    if stripped[0] == "[":
        return True
    if stripped[0] != "{":
        return True
    try:
        obj = json.loads(stripped)
    except Exception:
        # e.g. an indented object ("{" alone on the first line).
        return True
    # A JSONL line is a single log entry; a legacy dict-of-lists maps model->list.
    return not _is_entry_dict(obj)


def _append_log_entry(entry: dict) -> None:
    """Append one entry as a compact JSONL line. Never reads the whole file."""
    global _PROXY_LOGS_CACHE, _LOG_APPENDS_SINCE_COMPACT
    # If the file is still a legacy whole-document JSON blob, migrate it to
    # JSONL first so a plain append cannot corrupt it.
    if _PROXY_LOGS_CACHE is None and _looks_like_whole_document():
        _compact_log_store()
    parent = PROXY_LOGS_FILE.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    line = json.dumps(entry, separators=(",", ":")) + "\n"
    try:
        with open(PROXY_LOGS_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError as e:
        logger.warning("Failed to append to proxy log file %s: %s", PROXY_LOGS_FILE, e)
        return
    with _PROXY_LOGS_LOCK:
        _LOG_APPENDS_SINCE_COMPACT += 1
        if _PROXY_LOGS_CACHE is not None:
            entries_deque = _PROXY_LOGS_CACHE[1]
            entries_deque.appendleft(entry)
            try:
                st = PROXY_LOGS_FILE.stat()
                _PROXY_LOGS_CACHE = ((st.st_mtime_ns, st.st_size), entries_deque)
            except OSError:
                _PROXY_LOGS_CACHE = None
        else:
            try:
                _load_proxy_logs()
            except Exception:
                pass


def _compact_log_store(entries: Optional[List[dict]] = None) -> None:
    """Prune + cap + atomically rewrite the store as JSONL (newest last).

    When ``entries`` is None the store is re-read freshly (cache reset first so
    a stale cache cannot resurrect already-pruned data).
    """
    global _PROXY_LOGS_CACHE, _LOG_APPENDS_SINCE_COMPACT
    with _PROXY_LOGS_LOCK:
        if entries is None:
            entries = _load_proxy_logs()
        pruned = _prune_logs(entries)
        pruned.sort(key=_entry_sort_key, reverse=True)
        try:
            _write_jsonl_atomic(pruned)
            try:
                st = PROXY_LOGS_FILE.stat()
                _PROXY_LOGS_CACHE = ((st.st_mtime_ns, st.st_size), deque(pruned, maxlen=MAX_INFERENCE_LOG_ENTRIES))
            except OSError:
                _PROXY_LOGS_CACHE = None
        except Exception:
            _PROXY_LOGS_CACHE = None
            raise
        finally:
            _LOG_APPENDS_SINCE_COMPACT = 0


def _load_proxy_logs() -> List[dict]:
    """Load request logs from the JSONL file as a flat list (newest-first).

    Cached by (mtime_ns, size). Legacy whole-document files (a JSON array or a
    dict-of-lists) are flattened and transparently migrated to JSONL. Malformed
    JSONL lines are ignored.
    """
    global _PROXY_LOGS_CACHE
    try:
        stat = PROXY_LOGS_FILE.stat()
        cache_key = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return []
    with _PROXY_LOGS_LOCK:
        cached = _PROXY_LOGS_CACHE
        if cached is not None and cached[0] == cache_key:
            return list(cached[1])
    try:
        text = PROXY_LOGS_FILE.read_text(encoding="utf-8")
    except Exception:
        return []

    stripped = text.lstrip()
    if not stripped:
        logs: List[dict] = []
        with _PROXY_LOGS_LOCK:
            _PROXY_LOGS_CACHE = (cache_key, deque(logs, maxlen=MAX_INFERENCE_LOG_ENTRIES))
        return logs

    if stripped[0] in "[{":
        parsed = None
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
        # A whole-document legacy file is a JSON array, or a dict-of-lists that
        # is NOT a single log entry (a one-line JSONL file also parses as one
        # JSON object, so we must not misclassify it as legacy).
        is_legacy = parsed is not None and (
            isinstance(parsed, list)
            or (isinstance(parsed, dict) and not _is_entry_dict(parsed))
        )
        if is_legacy:
            logs = _flatten_logs(parsed)
            logs.sort(key=_entry_sort_key, reverse=True)
            try:
                _compact_log_store(logs)
            except Exception as e:
                logger.warning(f"Failed to migrate legacy proxy logs: {e}")
            # Cache the (compat) flattened view under the post-compaction file
            # key so an immediate repeat read is served from cache. Retention is
            # still enforced on every read by _prune_and_sort().
            try:
                st = PROXY_LOGS_FILE.stat()
                new_key = (st.st_mtime_ns, st.st_size)
            except OSError:
                new_key = None
            if new_key is not None:
                with _PROXY_LOGS_LOCK:
                    _PROXY_LOGS_CACHE = (new_key, deque(logs, maxlen=MAX_INFERENCE_LOG_ENTRIES))
            return logs

    # JSON Lines: parse each non-empty line, ignoring malformed ones.
    logs = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            logs.append(obj)
    logs.sort(key=_entry_sort_key, reverse=True)
    with _PROXY_LOGS_LOCK:
        try:
            current_stat = PROXY_LOGS_FILE.stat()
            current_key = (current_stat.st_mtime_ns, current_stat.st_size)
        except OSError:
            current_key = cache_key

        if _PROXY_LOGS_CACHE is not None and _PROXY_LOGS_CACHE[0] != cache_key:
            # Re-check under lock: a concurrent append occurred while we read/parsed!
            # Merge any newly appended entries into logs (newest first).
            existing_ids = {e["id"] for e in logs if isinstance(e, dict) and "id" in e}
            for entry in reversed(_PROXY_LOGS_CACHE[1]):
                if isinstance(entry, dict) and entry.get("id") not in existing_ids:
                    logs.insert(0, entry)
                    existing_ids.add(entry["id"])

        _PROXY_LOGS_CACHE = (current_key, deque(logs, maxlen=MAX_INFERENCE_LOG_ENTRIES))
    return list(_PROXY_LOGS_CACHE[1])


def _save_proxy_logs(logs: List[dict]) -> None:
    """Atomically save the flat log list as JSONL (oldest-first on disk)."""
    global _PROXY_LOGS_CACHE
    try:
        _write_jsonl_atomic(logs)
        try:
            st = PROXY_LOGS_FILE.stat()
            _PROXY_LOGS_CACHE = ((st.st_mtime_ns, st.st_size), deque(logs, maxlen=MAX_INFERENCE_LOG_ENTRIES))
        except OSError:
            _PROXY_LOGS_CACHE = None
    except Exception as e:
        logger.warning(f"Failed to save proxy logs: {e}")


def _coerce_ms(value: Any) -> Optional[float]:
    """Normalise a millisecond measurement for logging.

    Returns the value rounded to 3 decimals, or ``None`` when it is not a real,
    finite number (so a bogus client-reported TTFT can never corrupt the store).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    # A latency cannot be negative; NaN/Inf are unserialisable (and NaN would
    # emit non-standard JSON), so none of them may reach the log store.
    if math.isnan(number) or math.isinf(number) or number < 0.0:
        return None
    return round(number, 3)


def _usage_token_value(usage: Any, primary: str, fallback: str) -> Any:
    """Read a token count from a usage block, falling back to an alias key.

    System One / Jev decision models report ``input_tokens``/``output_tokens``
    instead of ``prompt_tokens``/``completion_tokens``; mapping them keeps jev
    requests from being persisted with an all-zero usage. The standard key wins
    whenever it is present and non-zero, so chat/completion/embeddings usage is
    completely unchanged. Returns ``0`` and never raises on odd shapes.
    """
    if not isinstance(usage, dict):
        return 0
    try:
        value = usage.get(primary)
        if not value:
            value = usage.get(fallback)
    except Exception:
        value = None
    return value or 0


def _sync_log_proxy_request(endpoint: str, method: str, request_body: dict,
                            response_body: dict, status_code: int,
                            worker_id: Optional[str] = None,
                            stream: bool = False,
                            duration_ms: Optional[float] = None,
                            ttft_ms: Optional[float] = None,
                            client_ttft_ms: Optional[float] = None,
                            usage_estimated: Optional[bool] = None) -> None:
    """Build, redact, persist and prune a single inference log entry.

    ``ttft_ms`` is the proxy-observed time-to-first-token and ``client_ttft_ms``
    is the time-to-first-token measured by the inference worker and reported
    back; both are millisecond floats (or ``None`` when not applicable).
    ``usage_estimated`` marks the ``usage`` numbers as guessed from text length
    rather than reported by the backend.
    """
    now = datetime.now(timezone.utc)

    if not isinstance(request_body, dict):
        request_body = {}
    if not isinstance(response_body, dict):
        response_body = {}
    if not stream:
        # A batch response arrives as one piece, so there is no separate
        # first-token event: TTFT is undefined and must never be persisted.
        ttft_ms = None
        client_ttft_ms = None

    model = request_body.get("model")
    if not model:
        model = "unknown"

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    usage = response_body.get("usage", {})
    if isinstance(usage, dict):
        # Standard OpenAI keys first; fall back to the System One aliases
        # (input_tokens/output_tokens) so a /v1/systemone response is not logged
        # as an all-zero usage.
        prompt_tokens = _usage_token_value(usage, "prompt_tokens", "input_tokens")
        completion_tokens = _usage_token_value(usage, "completion_tokens", "output_tokens")
        try:
            total_tokens = usage.get("total_tokens", 0) or (prompt_tokens + completion_tokens)
        except Exception:
            total_tokens = 0

    log_entry = {
        "id": uuid.uuid4().hex,
        "timestamp": now.isoformat(),
        "timestamp_ms": int(now.timestamp() * 1000),
        "endpoint": endpoint,
        "method": method,
        "model": model,
        "worker_id": worker_id,
        "status_code": status_code,
        "stream": bool(stream),
        "duration_ms": duration_ms,
        "ttft_ms": _coerce_ms(ttft_ms),
        "client_ttft_ms": _coerce_ms(client_ttft_ms),
        # True when the usage numbers below had to be estimated (the backend and
        # worker both stayed silent), so a guess is never mistaken for telemetry.
        "usage_estimated": bool(usage_estimated),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        "request": sanitize_log_payload(request_body),
        "response": sanitize_log_payload(response_body),
    }

    # Hold the lock across the append + optional compaction so concurrent
    # executor threads cannot interleave partial lines or race compactions.
    with _PROXY_LOGS_LOCK:
        _append_log_entry(log_entry)
        if (_LOG_APPENDS_SINCE_COMPACT >= COMPACT_EVERY_APPENDS
                or _log_file_size() > MAX_LOG_FILE_BYTES):
            _compact_log_store()

    logger.info(f"Request logged: {method} {endpoint} | Tokens: {prompt_tokens}+{completion_tokens}={total_tokens} | Worker: {worker_id} | Model: {model}")


def log_proxy_request(endpoint: str, method: str, request_body: dict,
                      response_body: dict, status_code: int,
                      worker_id: Optional[str] = None,
                      stream: bool = False,
                      duration_ms: Optional[float] = None,
                      ttft_ms: Optional[float] = None,
                      client_ttft_ms: Optional[float] = None,
                      usage_estimated: Optional[bool] = None) -> None:
    """Non-blocking wrapper around _sync_log_proxy_request to avoid event-loop disk I/O."""
    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _sync_log_proxy_request, endpoint, method,
                             request_body, response_body, status_code, worker_id,
                             stream, duration_ms, ttft_ms, client_ttft_ms,
                             usage_estimated)
    except RuntimeError:
        _sync_log_proxy_request(endpoint, method, request_body, response_body,
                                status_code, worker_id, stream, duration_ms,
                                ttft_ms, client_ttft_ms, usage_estimated)


def get_proxy_logs() -> List[dict]:
    """Get request logs (newest first, max 30) for legacy dashboard/endpoint use."""
    logs = _load_proxy_logs()
    all_entries = [e for e in logs if isinstance(e, dict)]
    all_entries.sort(key=_entry_sort_key, reverse=True)
    return all_entries[:30]


def _prune_and_sort(logs: List[dict], persist: bool = True) -> List[dict]:
    """Prune by retention, truncate to the cap, and sort newest-first."""
    pruned = _prune_logs(logs)
    pruned.sort(key=_entry_sort_key, reverse=True)
    if persist and len(pruned) != len(logs):
        _save_proxy_logs(pruned)
    return pruned


def _apply_endpoint_exclusion(logs: List[dict],
                              exclude_endpoint: Optional[str]) -> List[dict]:
    """Drop entries whose endpoint contains ``exclude_endpoint`` (case-insensitive).

    Used by the dashboard's "Ignore /models" toggle so noisy endpoint-listing
    calls can be excluded while keeping server-side pagination correct.
    """
    if not exclude_endpoint:
        return logs
    needle = str(exclude_endpoint).lower()
    return [
        entry for entry in logs
        if not (
            isinstance(entry.get("endpoint"), str)
            and needle in entry["endpoint"].lower()
        )
    ]


def get_inference_logs(offset: int = 0, limit: int = 50,
                       exclude_endpoint: Optional[str] = None) -> dict:
    """Return a newest-first page of retained inference logs.

    ``exclude_endpoint`` (optional) removes entries whose endpoint contains the
    given substring (case-insensitive) before pagination, so ``total`` reflects
    the filtered count.
    """
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 50
    try:
        offset = int(offset)
    except (TypeError, ValueError):
        offset = 0
    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    with _PROXY_LOGS_LOCK:
        logs = _prune_and_sort(_load_proxy_logs())
        logs = _apply_endpoint_exclusion(logs, exclude_endpoint)
        total = len(logs)
        page = logs[offset:offset + limit]
    return {"logs": page, "total": total, "offset": offset, "limit": limit}


def export_inference_logs() -> dict:
    """Return ALL retained inference logs plus export metadata (newest first)."""
    with _PROXY_LOGS_LOCK:
        logs = _prune_and_sort(_load_proxy_logs())
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total": len(logs),
        "retention_days": _retention_days(),
        "logs": logs,
    }


def clear_inference_logs() -> dict:
    """Clear the whole inference log store (atomic truncate to empty JSONL)."""
    global _PROXY_LOGS_CACHE, _LOG_APPENDS_SINCE_COMPACT
    with _PROXY_LOGS_LOCK:
        existing = [e for e in _load_proxy_logs() if isinstance(e, dict)]
        cleared = len(existing)
        _write_jsonl_atomic([])
        try:
            st = PROXY_LOGS_FILE.stat()
            _PROXY_LOGS_CACHE = ((st.st_mtime_ns, st.st_size), deque(maxlen=MAX_INFERENCE_LOG_ENTRIES))
        except OSError:
            _PROXY_LOGS_CACHE = None
        _LOG_APPENDS_SINCE_COMPACT = 0
    return {"status": "cleared", "cleared": cleared}


# --------------------------------------------------------------------------- #
# Bearer Token Auth (like orchestrator) - uses worker_shared_secret
# --------------------------------------------------------------------------- #

def _constant_time_eq(a: str, b: str) -> bool:
    """Constant-time string comparison to avoid timing side-channels on secret checks."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


_ORCH_API_SECRET_CACHED: Optional[str] = None
_ORCH_API_SECRET_CACHE_KEY: Optional[tuple] = None


def _get_orchestrator_api_secret_fallback() -> str:
    """Helper to load orchestrator_api_shared_secret from environment or config file if present."""
    global _ORCH_API_SECRET_CACHED, _ORCH_API_SECRET_CACHE_KEY
    raw_env = os.environ.get("ORCHESTRATOR_CONFIG")
    raw_path = os.environ.get("ORCHESTRATOR_CONFIG_PATH")
    cache_key = (raw_env, raw_path)
    if _ORCH_API_SECRET_CACHED is not None and cache_key == _ORCH_API_SECRET_CACHE_KEY:
        return _ORCH_API_SECRET_CACHED

    secret = ""
    if raw_env:
        try:
            decoded = base64.b64decode(raw_env, validate=True).decode("utf-8")
            data = json.loads(decoded)
            secret = data.get("orchestrator_api_shared_secret", "")
        except Exception:
            pass

    if not secret:
        candidate_paths = [
            raw_path,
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
                        secret = data.get("orchestrator_api_shared_secret", "")
                        if secret:
                            break
                except Exception:
                    pass

    _ORCH_API_SECRET_CACHED = secret or ""
    _ORCH_API_SECRET_CACHE_KEY = cache_key
    return _ORCH_API_SECRET_CACHED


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
