"""
inferece_client.py
================================================================================
Kaggle notebook inference worker -- llama-server cutover.

This is the outbound worker and orchestration entrypoint deployed into Kaggle
notebooks. It:

  1. Consolidates Hugging Face's cache into our tracked cache dir.
  2. Downloads the target GGUF model (and optional multimodal projector) with
     safe, disk-aware caching.
  3. Acquires and verifies the native ``llama-server`` binary
     (llama_server_binary.py).
  4. Starts and supervises ``llama-server`` on loopback
     (llama_server_supervisor.py).
  5. Connects OUTBOUND to the proxy over WebSocket (HMAC hello/heartbeat) and
     forwards jobs to the local llama-server HTTP API
     (llama_server_client.py), translating responses back into the worker's
     existing wire frames.

There is NO llama-cpp-python inference path and NO fallback: all generation,
tool calling, multimodal projection, embeddings and speculative decoding are
performed by the native llama-server process. The Python side never touches
tokens or KV caches directly.

The module is intentionally kept importable and testable: importing it does
not download models or start a server. All that happens under ``main()`` /
``ProxyClient``.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import ctypes
import hashlib
import hmac
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

from llama_server_binary import (
    DEFAULT_BINARY_SHA256,
    DEFAULT_BINARY_URL,
    BinaryError,
    LlamaServerBinaryManager,
    build_binary_manager_from_config,
    sha256_file,
)
from llama_server_client import BackendCancelled, BackendError, LlamaServerClient
from llama_server_supervisor import (
    LlamaServerStartupError,
    LlamaServerSupervisor,
    build_supervisor_from_config,
    find_free_port,
)

# --------------------------------------------------------------------------- #
# Step -1: consolidate Hugging Face's cache into our tracked cache dir.
# --------------------------------------------------------------------------- #
_DEFAULT_MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "/tmp/gguf_models")
os.environ.setdefault("HF_HOME", os.path.join(_DEFAULT_MODEL_CACHE_DIR, ".hf_cache"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_DEFAULT_MODEL_CACHE_DIR, ".hf_cache", "hub"))
os.makedirs(os.environ["HF_HUB_CACHE"], exist_ok=True)


def _pip_install(*packages: str) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *packages]
    subprocess.run(cmd, check=True, env=os.environ.copy())


def ensure_base_dependencies() -> None:
    needed = {
        "websockets": "websockets",
        "requests": "requests",
        "huggingface_hub": "huggingface_hub",
    }
    for module_name, pip_name in needed.items():
        try:
            __import__(module_name)
        except ImportError:
            print(f"[worker] Installing missing dependency: {pip_name}")
            _pip_install(pip_name)


ensure_base_dependencies()

import requests  # noqa: E402
import websockets  # noqa: E402
from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata  # noqa: E402

# --------------------------------------------------------------------------- #
# Step 1: configuration
# --------------------------------------------------------------------------- #

CONFIG_PATH = os.environ.get("WORKER_CONFIG_PATH", "inference_server_config.json")

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_cache_dir": _DEFAULT_MODEL_CACHE_DIR,
    "default_generation": {"temperature": 0.8, "top_p": 0.95, "max_tokens": None},
    # WebSocket is the only transport implemented by this worker; there is no
    # long-poll fallback. Keys left over from the old dual-transport design
    # (prefer_websocket / poll_interval / long_poll_wait / poll_fallback
    # threshold) are intentionally absent.
    "transport": {
        "ws_path": "/worker/ws",
        "heartbeat_interval_seconds": 5,
        "ws_ping_interval_seconds": 30,
        "ws_ping_timeout_seconds": 45,
        "reconnect_initial_backoff_seconds": 2,
        "reconnect_max_backoff_seconds": 60,
        # A duplicate instance sharing this WORKER_ID is refused by the proxy
        # while the real worker is alive. Back off politely (and long) instead
        # of hammering the proxy every 2s.
        "session_conflict_initial_backoff_seconds": 15,
        "session_conflict_max_backoff_seconds": 60,
        "reconnect_jitter_ratio": 0.2,
        "stream_token_stall_timeout_seconds": 300,
    },
    "download": {"max_retries": 4, "retry_backoff_seconds": 5},
    "disk_management": {
        "enabled": True,
        "safety_margin_gb": 2,
        "min_free_space_gb": 5,
        "monitor_interval_seconds": 30,
    },
    "vram_management": {
        "headroom_fraction": 0.05,
        "min_n_ctx": 256,
        "oom_shrink_factor": 0.75,
        "max_oom_retries": 4,
        "max_auto_n_ctx": 32768,
    },
    "gpu": {
        "n_ctx": "max",
        "n_batch": 1024,
        "n_ubatch": 512,
        "n_threads": 0,
        "n_gpu_layers": -1,
        # "layer" is the safe default: Turing (T4) does not support
        # --split-mode row ("device does not support split buffers").
        "split_mode": "layer",
        "tensor_split": None,
        "parallel": 1,
        "flash_attn": True,
        "cache_type_k": None,
        "cache_type_v": None,
    },
    "cancellation": {
        "graceful_term_timeout_seconds": 2.0,
        "job_lock_wait_timeout_seconds": 30,
    },
    "llama_server": {
        "binary_url": DEFAULT_BINARY_URL,
        "binary_sha256": DEFAULT_BINARY_SHA256,
        "binary_dir": None,
        "binary_path": None,
        "host": "127.0.0.1",
        "port": 0,
        # flash attention is controlled by gpu.flash_attn (structured), not here.
        "build_flags": [
            "--jinja",
            "--cont-batching",
        ],
        "startup_timeout_seconds": 300,
        "stop_timeout_seconds": 10,
        "port_bind_retries": 3,
        "parent_death_signal": True,
        "stream_include_usage": False,
        "request_timeout_seconds": None,
        "ctx_size": None,
        "embeddings": False,
        "jev": False,
        "enable_mtp": False,
        "mmproj": None,
    },
    "logging": {"level": "INFO", "file": "/tmp/inference_server.log"},
}


def load_or_create_config(path: str, defaults: dict) -> dict:
    abs_path = os.path.abspath(path)
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(defaults, f, indent=2)
        print(f"[worker] No config found at '{abs_path}'. Created a default config there.")
        return json.loads(json.dumps(defaults))
    with open(path, "r") as f:
        cfg = json.load(f)
    merged = json.loads(json.dumps(defaults))
    merged.update(cfg)
    for k, v in defaults.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            merged[k] = {**v, **cfg[k]}
    return merged


CONFIG = load_or_create_config(CONFIG_PATH, DEFAULT_CONFIG)

# --- Env-var overrides (set by the orchestrator/dashboard config cell) --- #
TARGET_MODEL_REPO = os.environ.get("TARGET_MODEL_REPO")
FILE_NAME = os.environ.get("FILE_NAME")
MMPROJ_FILE = os.environ.get("MMPROJ_FILE", "").strip() or CONFIG["llama_server"].get("mmproj") or None
PROXY_URL = os.environ.get("PROXY_URL", "http://0.0.0.0:8000")
WORKER_ID = os.environ.get("WORKER_ID", "kaggle-worker-1")
WORKER_SECRET = os.environ.get("WORKER_SECRET", "change-me-worker-secret")
HUGGINGFACE_TOKEN = os.environ.get("HUGGINGFACE_TOKEN", "")
WORKER_LOG_LEVEL = os.environ.get("WORKER_LOG_LEVEL", CONFIG["logging"].get("level", "INFO"))
ENABLE_EMBEDDINGS = os.environ.get("ENABLE_EMBEDDINGS", "").strip().lower() in ("1", "true", "yes")
ENABLE_JEV = os.environ.get("ENABLE_JEV", "").strip().lower() in ("1", "true", "yes")
ENABLE_MTP_ENV = os.environ.get("ENABLE_MTP", "").strip().lower()

if not TARGET_MODEL_REPO or not FILE_NAME:
    print("[worker] FATAL: TARGET_MODEL_REPO and FILE_NAME environment variables are required.")
    sys.exit(1)

TARGET_MODEL_ID = f"{TARGET_MODEL_REPO}/{FILE_NAME}"

CONFIG["worker_id"] = WORKER_ID
CONFIG["worker_shared_secret"] = WORKER_SECRET
CONFIG["proxy_url"] = PROXY_URL
CONFIG["huggingface_token"] = HUGGINGFACE_TOKEN
CONFIG["logging"]["level"] = WORKER_LOG_LEVEL

if CONFIG["model_cache_dir"] != _DEFAULT_MODEL_CACHE_DIR:
    _hf_cache = os.path.join(CONFIG["model_cache_dir"], ".hf_cache", "hub")
    os.makedirs(_hf_cache, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = _hf_cache
    import huggingface_hub.constants as _hf_constants
    _hf_constants.HF_HUB_CACHE = _hf_cache
    _hf_constants.HUGGINGFACE_HUB_CACHE = _hf_cache

_log_file = CONFIG["logging"].get("file", "/tmp/inference_server.log")
_log_max_bytes = int(CONFIG["logging"].get("max_bytes", 20 * 1024 * 1024))
_log_backup_count = int(CONFIG["logging"].get("backup_count", 2))
_rotating_handler = RotatingFileHandler(
    _log_file, maxBytes=_log_max_bytes, backupCount=_log_backup_count)

logging.basicConfig(
    level=getattr(logging, CONFIG["logging"].get("level", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), _rotating_handler],
)
logger = logging.getLogger("worker")
if _rotating_handler not in logger.handlers and _rotating_handler not in logging.getLogger().handlers:
    logger.addHandler(_rotating_handler)

os.makedirs(CONFIG["model_cache_dir"], exist_ok=True)

logger.info("Starting inference worker '%s' -> proxy %s (model: %s, mmproj: %s)",
            WORKER_ID, PROXY_URL, TARGET_MODEL_ID, MMPROJ_FILE or "none")


# --------------------------------------------------------------------------- #
# Step 2: GPU detection + heartbeat stats
# --------------------------------------------------------------------------- #


class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NVMLUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NVMLTracker:
    """Zero-fork NVML C-FFI monitor for dynamic GPU memory and utilization.

    Avoids subprocess.run(['nvidia-smi', ...]) forks on the heartbeat loop,
    eliminating driver lock contention and inter-token latency spikes.
    """

    def __init__(self):
        self.available = False
        self.device_count = 0
        self._lib = None
        self._handles = []
        self._static_info = []
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            for lib_name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
                try:
                    self._lib = ctypes.CDLL(lib_name)
                    break
                except Exception:
                    continue
            if self._lib is None:
                return

            init_fn = getattr(self._lib, "nvmlInit_v2", getattr(self._lib, "nvmlInit", None))
            if init_fn is None or init_fn() != 0:
                return

            count = ctypes.c_uint()
            count_fn = getattr(self._lib, "nvmlDeviceGetCount_v2",
                               getattr(self._lib, "nvmlDeviceGetCount", None))
            if count_fn is None or count_fn(ctypes.byref(count)) != 0:
                return

            self.device_count = count.value
            get_handle = getattr(self._lib, "nvmlDeviceGetHandleByIndex_v2",
                                 getattr(self._lib, "nvmlDeviceGetHandleByIndex", None))
            get_name = getattr(self._lib, "nvmlDeviceGetName", None)
            get_mem = getattr(self._lib, "nvmlDeviceGetMemoryInfo", None)

            if not (get_handle and get_mem):
                return

            for i in range(self.device_count):
                h = ctypes.c_void_p()
                if get_handle(i, ctypes.byref(h)) != 0:
                    return
                self._handles.append(h)

                gpu_name = f"GPU {i}"
                if get_name:
                    buf = ctypes.create_string_buffer(96)
                    if get_name(h, buf, 96) == 0:
                        gpu_name = buf.value.decode("utf-8", "replace").strip()

                total_mb = 0
                mem = _NVMLMemory()
                if get_mem(h, ctypes.byref(mem)) == 0:
                    total_mb = int(mem.total // (1024 * 1024))

                self._static_info.append({"index": i, "gpu_name": gpu_name, "total_mb": total_mb})

            self.available = True
        except Exception as e:
            logger.debug("NVML initialization failed: %s", e)
            self.available = False

    def query_stats(self) -> list:
        if not self.available:
            return []
        try:
            stats = []
            get_mem = getattr(self._lib, "nvmlDeviceGetMemoryInfo", None)
            get_util = getattr(self._lib, "nvmlDeviceGetUtilizationRates", None)

            for i, h in enumerate(self._handles):
                static = self._static_info[i]
                mem = _NVMLMemory()
                used_mb = 0
                free_mb = 0
                total_mb = static["total_mb"]
                if get_mem and get_mem(h, ctypes.byref(mem)) == 0:
                    used_mb = int(mem.used // (1024 * 1024))
                    free_mb = int(mem.free // (1024 * 1024))
                    if not total_mb:
                        total_mb = int(mem.total // (1024 * 1024))

                util_percent = 0
                if get_util:
                    util = _NVMLUtilization()
                    if get_util(h, ctypes.byref(util)) == 0:
                        util_percent = int(util.gpu)

                stats.append({
                    "index": i,
                    "total_mb": total_mb,
                    "used_mb": used_mb,
                    "free_mb": free_mb,
                    "utilization_percent": util_percent,
                    "gpu_name": static["gpu_name"],
                })
            return stats
        except Exception as e:
            logger.debug("NVML query failed: %s", e)
            return []


_NVML = _NVMLTracker()


def detect_gpus() -> int:
    if _NVML is not None and _NVML.available:
        return _NVML.device_count
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            lines = [l for l in out.stdout.splitlines() if l.strip().startswith("GPU")]
            if lines:
                return len(lines)
    except Exception:
        pass
    return 0


GPU_COUNT = detect_gpus()
logger.info("Detected %d GPU(s).", GPU_COUNT)


def query_gpu_memory() -> list:
    if _NVML is not None and _NVML.available:
        stats = _NVML.query_stats()
        if stats:
            return stats
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu,gpu_name",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return []
        stats = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            idx, total, used, free, util = parts[:5]
            gpu_name = parts[5] if len(parts) >= 6 else "GPU"
            stats.append({
                "index": int(idx), "total_mb": int(total), "used_mb": int(used),
                "free_mb": int(free), "utilization_percent": int(util),
                "gpu_name": gpu_name,
            })
        return stats
    except Exception as e:
        logger.debug("nvidia-smi memory query failed: %s", e)
        return []


def aggregate_gpu_stats() -> dict:
    stats = query_gpu_memory()
    if not stats:
        return {"total_mb": 0, "used_mb": 0, "free_mb": 0, "utilization_percent": 0,
                "gpu_name": None, "gpu_util": 0, "gpu_mem_used": 0, "gpu_mem_total": 0}
    total = sum(s["total_mb"] for s in stats)
    used = sum(s["used_mb"] for s in stats)
    free = sum(s["free_mb"] for s in stats)
    avg_util = int(sum(s["utilization_percent"] for s in stats) / len(stats))
    names = [s["gpu_name"] for s in stats if s.get("gpu_name")]
    if len(names) > 1 and len(set(names)) == 1:
        gpu_name = f"{len(names)}x {names[0]}"
    elif names:
        gpu_name = ", ".join(names)
    else:
        gpu_name = "GPU"
    return {"total_mb": total, "used_mb": used, "free_mb": free,
            "utilization_percent": avg_util, "gpu_name": gpu_name,
            "gpu_util": avg_util, "gpu_mem_used": used, "gpu_mem_total": total}


# --------------------------------------------------------------------------- #
# Step 3: disk cache + HF model download (retained from the old worker)
# --------------------------------------------------------------------------- #


class DiskCacheManager:
    def __init__(self, cache_dir: str, config: dict):
        self.cache_dir = cache_dir
        self.config = config
        self.metadata_path = os.path.join(cache_dir, "cache_metadata.json")
        self._lock = threading.Lock()
        self.entries: Dict[str, dict] = self._load_metadata()
        self._reconcile_with_disk()

    def _load_metadata(self) -> Dict[str, dict]:
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "r") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_metadata(self) -> None:
        try:
            with self._lock:
                with open(self.metadata_path, "w") as f:
                    json.dump(self.entries, f, indent=2)
        except Exception as e:
            logger.debug("Could not persist cache metadata: %s", e)

    def _reconcile_with_disk(self) -> None:
        for key in list(self.entries.keys()):
            path = self.entries[key].get("path")
            if not path or not os.path.exists(path):
                del self.entries[key]
        self._save_metadata()

    @staticmethod
    def free_space_bytes(path: str) -> int:
        try:
            return os.statvfs(path).f_bavail * os.statvfs(path).f_frsize
        except Exception:
            return 0

    def touch(self, cache_key: str, local_path: str, size_bytes: int) -> None:
        self.entries[cache_key] = {"path": local_path, "size_bytes": size_bytes,
                                   "last_used": time.time()}
        self._save_metadata()

    def ensure_space_for(self, required_bytes: int, protect_paths: Optional[set] = None) -> bool:
        protect_paths = protect_paths or set()
        cfg = self.config.get("disk_management", {})
        safety = int(cfg.get("safety_margin_gb", 2)) * (1024 ** 3)
        if self.free_space_bytes(self.cache_dir) >= required_bytes + safety:
            return True
        evictable = [
            (k, v) for k, v in self.entries.items()
            if v.get("path") not in protect_paths and os.path.exists(v.get("path", ""))
        ]
        evictable.sort(key=lambda kv: kv[1].get("last_used", 0))
        for key, entry in evictable:
            try:
                os.remove(entry["path"])
            except Exception:
                continue
            self.entries.pop(key, None)
            self._save_metadata()
            if self.free_space_bytes(self.cache_dir) >= required_bytes + safety:
                return True
        return self.free_space_bytes(self.cache_dir) >= required_bytes + safety


# GGUF split-file naming convention: ``NAME-00001-of-00002.gguf``. HuggingFace
# repos that group a model into a subfolder (one directory per quantization)
# increasingly ship large models as multiple shards. llama.cpp loads every
# shard, deriving the sibling paths from the shard it is given, so ALL parts must
# be present in the same directory before the server starts.
_SPLIT_GGUF_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d+)-of-(?P<total>\d+)\.gguf$", re.IGNORECASE
)


def split_gguf_part_names(filename: str) -> List[str]:
    """Return the ordered shard filenames for a split GGUF (or ``[filename]``).

    The sibling names are derived deterministically from the canonical
    ``NAME-00001-of-00002.gguf`` pattern, so resolving them needs no extra
    HuggingFace listing call. A non-split filename (including an empty value) is
    returned unchanged as a single-element list.
    """
    match = _SPLIT_GGUF_RE.match(filename or "")
    if not match:
        return [filename]
    total_str = match.group("total")
    total = int(total_str)
    if total <= 1:
        return [filename]
    width = len(match.group("index"))
    prefix = match.group("prefix")
    # Preserve the original zero-padding width of BOTH the index and the total,
    # e.g. "...-00001-of-00002.gguf" -> "...-00002-of-00002.gguf".
    return [
        f"{prefix}-{i:0{width}d}-of-{total_str}.gguf" for i in range(1, total + 1)
    ]


class ModelManager:
    """Downloads the target GGUF (and optional mmproj) to the local cache."""

    def __init__(self, config: dict, target_repo: str, file_name: str,
                 mmproj_file: Optional[str] = None):
        self.config = config
        self.target_repo = target_repo
        self.file_name = file_name
        self.mmproj_file = mmproj_file
        self.target_model_id = f"{target_repo}/{file_name}"
        self.cache_dir = config["model_cache_dir"]
        self.current_local_path: Optional[str] = None
        self.current_mmproj_path: Optional[str] = None
        self.status: str = "loading_model"  # "loading_model" | "idle" | "busy"
        self.disk_cache = DiskCacheManager(self.cache_dir, config)
        self.n_ctx: Optional[int] = None
        self._load_lock = threading.Lock()

    def _remote_file_size(self, repo: str, filename: str, token: Optional[str]) -> Optional[int]:
        try:
            url = hf_hub_url(repo_id=repo, filename=filename)
            meta = get_hf_file_metadata(url, token=token)
            return getattr(meta, "size", None)
        except Exception as e:
            logger.warning("Could not fetch remote size for %s/%s: %s", repo, filename, e)
            return None

    def _download_hf_file(self, filename: str, desc: str = "model",
                          protect_paths: Optional[set] = None) -> str:
        repo = self.target_repo
        cache_key = f"{repo}/{filename}"
        token = self.config.get("huggingface_token") or None
        dl_cfg = self.config.get("download", {})
        max_retries = dl_cfg.get("max_retries", 4)
        backoff = dl_cfg.get("retry_backoff_seconds", 5)
        protect_paths = protect_paths or set()

        already_cached = cache_key in self.disk_cache.entries and \
            os.path.exists(self.disk_cache.entries[cache_key]["path"])
        if already_cached:
            cached_path = self.disk_cache.entries[cache_key]["path"]
            if os.path.isfile(cached_path) and os.path.getsize(cached_path) > 0:
                logger.info("%s '%s' already cached at %s, bypassing remote check.",
                            desc.capitalize(), filename, cached_path)
                self.disk_cache.touch(cache_key, cached_path, os.path.getsize(cached_path))
                return cached_path

        disk_cfg = self.config.get("disk_management", {})
        if disk_cfg.get("enabled", True):
            remote_size = self._remote_file_size(repo, filename, token)
            if remote_size:
                if not self.disk_cache.ensure_space_for(remote_size, protect_paths=protect_paths):
                    raise RuntimeError(
                        f"Not enough disk space to download {desc} '{repo}/{filename}'.")
            else:
                logger.info("Proceeding without a pre-download space check for %s '%s/%s'.",
                            desc, repo, filename)

        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                logger.info("Resolving %s '%s' from %s (attempt %d/%d)...",
                            desc, filename, repo, attempt, max_retries)
                path = hf_hub_download(repo_id=repo, filename=filename,
                                       cache_dir=self.cache_dir, token=token)
                logger.info("%s resolved at %s", desc.capitalize(), path)
                size = os.path.getsize(path)
                self.disk_cache.touch(cache_key, path, size)
                return path
            except Exception as e:
                last_err = e
                logger.warning("Download attempt %d for %s '%s' failed: %s",
                               attempt, desc, filename, e)
                if self.config.get("disk_management", {}).get("enabled", True):
                    remote_size = self._remote_file_size(repo, filename, token)
                    if remote_size:
                        self.disk_cache.ensure_space_for(remote_size, protect_paths=protect_paths)
                time.sleep(backoff * attempt)
        raise RuntimeError(
            f"Failed to download {desc} '{repo}/{filename}' after {max_retries} "
            f"attempts: {last_err}")

    def _resolve_local_path(self) -> str:
        """Resolve the target model to a local path, downloading every shard.

        A repo that groups GGUFs into per-quantization folders often ships each
        large model as several shards (``NAME-00001-of-00002.gguf``). All parts
        are downloaded into the same cache directory and the FIRST shard's path
        is returned, because that is what llama-server expects: it derives the
        remaining shard paths from the first file.
        """
        parts = split_gguf_part_names(self.file_name)
        if len(parts) == 1:
            return self._download_hf_file(self.file_name, desc="model")

        logger.info(
            "Model '%s' is a split GGUF with %d shards; downloading every part.",
            self.file_name, len(parts),
        )
        protect: set = set()
        first_path: Optional[str] = None
        for index, part in enumerate(parts, start=1):
            path = self._download_hf_file(
                part,
                desc=f"model shard {index}/{len(parts)}",
                protect_paths=protect,
            )
            protect.add(path)
            if first_path is None:
                first_path = path
        return first_path or self._download_hf_file(self.file_name, desc="model")

    def _resolve_mmproj_path(self) -> Optional[str]:
        if not self.mmproj_file:
            return None
        return self._download_hf_file(self.mmproj_file, desc="multimodal projector")

    def download_model(self) -> None:
        with self._load_lock:
            self.status = "loading_model"
            self.current_local_path = self._resolve_local_path()
            if self.mmproj_file:
                self.current_mmproj_path = self._resolve_mmproj_path()
            self.status = "idle"

    def unload(self) -> None:
        self.current_local_path = None
        self.current_mmproj_path = None
        self.status = "idle"


MODELS = ModelManager(CONFIG, TARGET_MODEL_REPO, FILE_NAME, MMPROJ_FILE)


# --------------------------------------------------------------------------- #
# Step 4: MTP / native speculative decoding mapping
# --------------------------------------------------------------------------- #

def resolve_enable_mtp(config: dict) -> bool:
    """Explicit-only MTP: no stats/detection. Env ENABLE_MTP wins, else config."""
    env_value = os.environ.get("ENABLE_MTP", ENABLE_MTP_ENV).strip().lower()
    if env_value in ("1", "true", "yes"):
        return True
    if env_value in ("0", "false", "no"):
        return False
    return bool(config.get("llama_server", {}).get("enable_mtp", False))


def build_llama_server_build_flags(config: dict) -> list:
    """Compose the final build_flags list for llama-server.

    Native MTP is mapped to ``--spec-type draft-mtp`` only when explicitly
    enabled. All other flags come straight from config; we never inject old
    llama-cpp-python internals (no context-shift, no MTP monkeypatch stats).
    """
    section = dict(config.get("llama_server") or {})
    flags = list(section.get("build_flags") or [])
    if resolve_enable_mtp(config):
        if "--spec-type" not in flags:
            flags += ["--spec-type", "draft-mtp"]
        # Add --spec-draft-n-max if specified
        spec_draft_n_max = config.get("spec_draft_n_max")
        if spec_draft_n_max is not None and "--spec-draft-n-max" not in flags:
            flags += ["--spec-draft-n-max", str(int(spec_draft_n_max))]
    return flags


# --------------------------------------------------------------------------- #
# Step 5: backend manager -- owns binary + supervisor + HTTP client
# --------------------------------------------------------------------------- #


class BackendManager:
    """Owns the llama-server lifecycle and the loopback HTTP client.

    Thread-safety: a single re-entrant lock serialises (re)start/stop/reload.
    HTTP job execution itself runs outside the lock (on the executor), so a
    long generation never blocks a reload from acquiring the lock; the reload
    only needs the lock while tearing down and respawning the supervisor.
    """

    def __init__(self, config: dict, model_alias: str):
        self.config = config
        self.model_alias = model_alias
        self.binary_manager: LlamaServerBinaryManager = build_binary_manager_from_config(config)
        self.supervisor: Optional[LlamaServerSupervisor] = None
        self.client: Optional[LlamaServerClient] = None
        self._n_ctx: Optional[int] = None
        self._lock = threading.RLock()
        self._ready = False

    def _build_supervisor(self) -> LlamaServerSupervisor:
        binary_path = self.binary_manager.ensure_binary()
        supervisor = build_supervisor_from_config(
            self.config, binary_path, MODELS.current_local_path,
            model_alias=self.model_alias, mmproj_path=MODELS.current_mmproj_path)
        supervisor.build_flags = build_llama_server_build_flags(self.config)
        supervisor.embeddings = ENABLE_EMBEDDINGS or bool(
            self.config.get("llama_server", {}).get("embeddings", False))
        return supervisor

    def _make_client(self) -> LlamaServerClient:
        section = self.config.get("llama_server", {})
        return LlamaServerClient(
            self.supervisor.base_url(),
            request_timeout=section.get("request_timeout_seconds"),
            stream_include_usage=bool(section.get("stream_include_usage", False)),
        )

    def start(self) -> None:
        with self._lock:
            if self._ready and self.supervisor is not None and self.supervisor.is_alive():
                return
            self.supervisor = self._build_supervisor()
            self.supervisor.start_with_oom_retries()
            # Record the context size actually used (after any OOM shrink).
            self._n_ctx = self.supervisor.n_ctx
            MODELS.n_ctx = self.supervisor.n_ctx
            self.client = self._make_client()
            self._ready = True
            logger.info("Backend ready: %s (n_ctx=%s)", self.supervisor.base_url(), MODELS.n_ctx)

    @property
    def ready(self) -> bool:
        return self._ready and self.supervisor is not None and self.supervisor.is_alive()

    def ensure_ready(self) -> None:
        """Guarantee a live backend, recovering from a crashed process.

        A stale ``_ready`` flag (process died after startup) must not block a
        restart: if the supervisor is gone or dead we relaunch it before
        letting a job proceed.
        """
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            logger.warning("Backend not ready (stale process?); attempting recovery restart.")
            # Drop stale client/supervisor before rebuilding.
            if self.client is not None:
                try:
                    self.client.close()
                except Exception:
                    pass
                self.client = None
            if self.supervisor is not None:
                try:
                    self.supervisor.stop()
                except Exception:
                    pass
                self.supervisor = None
            self._ready = False
            self.start()
        if not self.ready:
            raise RuntimeError("backend_not_ready: llama-server could not be recovered")

    def get_client(self) -> LlamaServerClient:
        """Return the active backend client, recovering the backend if needed.

        Guards against a reload/restart leaving ``client`` momentarily None:
        callers must obtain the client through here rather than reading
        ``self.client`` directly.
        """
        self.ensure_ready()
        client = self.client
        if client is None:
            raise RuntimeError("backend_not_ready: backend client is unavailable")
        return client

    def cancel(self, job_id: Optional[str] = None) -> bool:
        """Abort the backend request, scoped to ``job_id`` when given.

        A cancel for a job that is not the one currently on the wire is recorded
        but must never abort the request in flight (see LlamaServerClient.cancel).
        """
        client = self.client
        return client.cancel(job_id) if client else False

    def reload(self, n_ctx: int) -> bool:
        """Restart with a new context size (dashboard reload_model).

        Uses OOM retries for the new context and, if the requested context
        cannot start, restores the previously working context/backend so the
        worker stays serviceable. Returns True on success.
        """
        with self._lock:
            if self.supervisor is None:
                return False
            if self._n_ctx == n_ctx:
                logger.info("Context size already %d; skipping reload.", n_ctx)
                return True

            previous_ctx = self._n_ctx
            logger.warning("Reloading llama-server with n_ctx=%d (was %s).", n_ctx, previous_ctx)
            if self.client is not None:
                self.client.close()
                self.client = None
            try:
                self.supervisor.stop()
            except Exception as e:
                logger.warning("Error stopping supervisor during reload: %s", e)

            try:
                self.supervisor.n_ctx = n_ctx
                self.supervisor.start_with_oom_retries()
                self._n_ctx = self.supervisor.n_ctx
                MODELS.n_ctx = self.supervisor.n_ctx
                self.client = self._make_client()
                self._ready = True
                logger.info("Reload complete: n_ctx=%s", MODELS.n_ctx)
                return True
            except Exception as e:
                logger.error("Reload to n_ctx=%d failed: %s. Restoring previous context.", n_ctx, e)
                self._ready = False
                try:
                    if previous_ctx is not None:
                        self.supervisor.n_ctx = previous_ctx
                        self.supervisor.start_with_oom_retries()
                        self._n_ctx = self.supervisor.n_ctx
                        MODELS.n_ctx = self.supervisor.n_ctx
                        self.client = self._make_client()
                        self._ready = True
                        logger.warning("Restored llama-server at previous n_ctx=%s", MODELS.n_ctx)
                    else:
                        self.start()
                except Exception as restore_err:
                    logger.error("Failed to restore backend after reload failure: %s", restore_err)
                    self._ready = False
                return False

    def kill_all(self) -> None:
        """Emergency reset: stop, then restart from scratch."""
        with self._lock:
            logger.warning("kill_all: stopping and restarting llama-server.")
            if self.client is not None:
                self.client.close()
                self.client = None
            if self.supervisor is not None:
                self.supervisor.stop()
                self.supervisor = None
            self._ready = False
        self.start()

    def stop(self) -> None:
        with self._lock:
            if self.client is not None:
                try:
                    self.client.close()
                except Exception:
                    pass
                self.client = None
            if self.supervisor is not None:
                self.supervisor.stop()
            self._ready = False


BACKEND = BackendManager(CONFIG, TARGET_MODEL_ID)


# --------------------------------------------------------------------------- #
# Step 6: job execution -- translate and forward
# --------------------------------------------------------------------------- #


def _coerce_worker_error(e: Exception) -> str:
    message = str(e)
    if any(message.startswith(code) for code in (
            "inference_error:", "context_length_exceeded:", "cuda_out_of_memory:",
            "cancelled:", "model_not_available:", "model_load_failed:",
            "backend_error:", "backend_not_ready:", "timeout:")):
        return message
    return f"inference_error: {message}"


def _is_cancellation_error(e: BaseException) -> bool:
    """True when an exception is an intentional local cancellation.

    Cancelling a job closes the loopback socket underneath the reader, so the
    backend client surfaces a ``BackendCancelled`` (rendered as ``cancelled:``).
    Those must never be logged as inference failures.
    """
    return isinstance(e, BackendCancelled) or str(e).startswith("cancelled:")


def _classify_backend_error(e: BackendError) -> str:
    low = (e.body_text or "").lower()
    if e.status_code == 400 and any(k in low for k in ("context", "too long", "exceed")):
        return f"context_length_exceeded: {e}"
    if any(k in low for k in ("out of memory", "oom", "failed to allocate")):
        return f"cuda_out_of_memory: {e}"
    return str(e)


def _log_completion_tokens(result: Any) -> Optional[int]:
    """Best-effort completion-token count for the job-completion log line.

    Works for every job kind:

    * chat/completion/embeddings results carry a top-level ``usage``;
    * a ``systemone`` result wraps the raw backend JSON as
      ``{"systemone": {...}}``, and that decision-model usage block uses
      ``input_tokens``/``output_tokens`` instead of
      ``prompt_tokens``/``completion_tokens``.

    Never raises (the log path must not be able to fail a job) and never
    returns a spurious ``None`` when the nested result carries a usable count.
    Returns ``None`` only when no count is available.
    """
    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        nested = result.get("systemone") if isinstance(result, dict) else None
        usage = nested.get("usage") if isinstance(nested, dict) else None
    if not isinstance(usage, dict):
        return None
    tokens = usage.get("completion_tokens")
    if tokens is None:
        # System One reports output_tokens; fall back so the log never prints
        # a spurious None for a decision-model job.
        tokens = usage.get("output_tokens")
    return tokens


def run_job(payload: dict, job_id: str) -> dict:
    """Non-streaming job: forward to llama-server and return worker result."""
    requested_model = str(payload.get("model", MODELS.target_model_id))
    allowed_models = {MODELS.target_model_id, MODELS.target_repo, MODELS.file_name}
    if requested_model not in allowed_models:
        return {"error": f"model_not_available: this worker only serves "
                         f"'{MODELS.target_model_id}' (requested '{requested_model}')"}

    MODELS.status = "busy"
    start = time.time()
    try:
        result = BACKEND.get_client().run_job(payload, job_id)
        elapsed = time.time() - start
        completion_tokens = _log_completion_tokens(result)
        logger.info("Job %s (%s) completed in %.2fs (completion_tokens=%s).",
                    job_id, payload.get("kind"), elapsed, completion_tokens)
        return {"result": result}
    except BackendCancelled as e:
        # A local cancellation is not a failure: report it as such so the proxy
        # (or a still-waiting caller) sees a clean cancel, not an inference bug.
        logger.info("Job %s cancelled.", job_id)
        return {"error": f"cancelled: {e}"}
    except BackendError as e:
        logger.error("Job %s backend error: %s", job_id, e)
        return {"error": _classify_backend_error(e)}
    except Exception as e:
        logger.error("Unexpected error running job %s: %s\n%s", job_id, e, traceback.format_exc())
        return {"error": _coerce_worker_error(e)}
    finally:
        MODELS.status = "idle"


def run_job_streaming(payload: dict, job_id: str, on_chunk) -> dict:
    """Streaming job: forward to llama-server, emit chunks via ``on_chunk``.

    ``on_chunk(delta_text, finish_reason, tool_calls, usage, reasoning=None)``.

    The returned result carries the client-measured prefill latency as
    ``ttft_ms`` (when a token was produced); ``process_stream_job`` forwards it
    to the proxy in the ``stream_done`` frame.
    """
    requested_model = str(payload.get("model", MODELS.target_model_id))
    allowed_models = {MODELS.target_model_id, MODELS.target_repo, MODELS.file_name}
    if requested_model not in allowed_models:
        raise RuntimeError(
            f"model_not_available: this worker only serves '{MODELS.target_model_id}'")

    MODELS.status = "busy"
    start = time.time()
    try:
        result = BACKEND.get_client().run_job_streaming(payload, on_chunk, job_id)
        ttft = result.get("ttft_ms")
        logger.info("Streaming job %s completed in %.2fs%s.", job_id,
                    time.time() - start,
                    f" (ttft={ttft:.0f}ms)" if isinstance(ttft, (int, float)) else "")
        return result
    except BackendCancelled as e:
        raise RuntimeError(f"cancelled: {e}") from e
    except BackendError as e:
        raise RuntimeError(_classify_backend_error(e)) from e
    finally:
        MODELS.status = "idle"


# --------------------------------------------------------------------------- #
# Step 7: transport -- outbound WebSocket
# --------------------------------------------------------------------------- #

_STREAM_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="inference_stream")

# Close codes the proxy uses when a worker_id is already owned elsewhere:
# 4000 = this (now silent) socket was evicted, 4009 = the proxy refused us.
SESSION_CONFLICT_CLOSE_CODES = (4000, 4009)


class SessionConflictError(ConnectionError):
    """Another live worker instance owns this WORKER_ID on the proxy."""


def _is_session_conflict(exc: BaseException) -> bool:
    if isinstance(exc, SessionConflictError):
        return True
    return getattr(exc, "code", None) in SESSION_CONFLICT_CLOSE_CODES


class ProxyClient:
    def __init__(self, config: dict, target_model_id: str, target_repo: str,
                 file_name: str, mmproj_file: Optional[str] = None):
        self.config = config
        self.target_model_id = target_model_id
        self.target_repo = target_repo
        self.file_name = file_name
        self.mmproj_file = mmproj_file
        self.proxy_url = config["proxy_url"].rstrip("/")
        self.ws_url = self.proxy_url.replace("http://", "ws://").replace(
            "https://", "wss://") + config["transport"]["ws_path"]
        self.worker_id = config["worker_id"]
        # Identifies this process in proxy logs so duplicate WORKER_IDs can be
        # told apart ("who is the other instance?"). Advisory only: the proxy
        # decides session ownership from it *after* the HMAC hello is verified,
        # so it is never trusted from an unauthenticated peer, and it is not
        # persisted (a restarted process is always a new instance).
        self.instance_id = uuid.uuid4().hex[:12]
        self.secret = config["worker_shared_secret"]
        self.seen_job_ids = collections.OrderedDict()
        self.ws_failures = 0
        # The event loop is resolved lazily from the running loop when
        # coroutines execute; constructing ProxyClient must not require an
        # active loop (e.g. in tests or during import).
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._gpu_stats_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gpu-stats")
        self.active_job_tasks: Dict[str, asyncio.Task] = {}
        self._reload_seq = 0
        self._reload_lock = threading.Lock()
        self.current_ws = None
        # Send lock is created once per active connection/loop (see
        # run_websocket_forever). Guarded by _lock_init so it is never
        # half-initialized if a send races connection setup.
        self._send_lock: Optional[asyncio.Lock] = None
        self._lock_init = threading.Lock()

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.get_running_loop()
        return self._loop

    def _ensure_send_lock(self) -> asyncio.Lock:
        """Return the send lock for the current running loop, creating it once.

        websockets does not serialise concurrent ``send()`` calls, so every
        frame must go through a single lock. The lock must belong to the loop
        that is actually running; if the loop changed (e.g. a fresh
        reconnect on a new loop) a new lock is created.
        """
        running = asyncio.get_running_loop()
        with self._lock_init:
            if self._send_lock is None or getattr(self._send_lock, "_loop", None) is not running:
                self._send_lock = asyncio.Lock()
        return self._send_lock

    async def _ws_send(self, ws, payload: dict) -> None:
        lock = self._send_lock
        if lock is None:
            lock = self._ensure_send_lock()
        async with lock:
            await ws.send(json.dumps(payload))

    def _sign(self) -> Dict[str, str]:
        ts = str(time.time())
        sig = hmac.new(self.secret.encode(), f"{self.worker_id}:{ts}".encode(),
                       hashlib.sha256).hexdigest()
        return {"worker_id": self.worker_id, "timestamp": ts, "signature": sig}

    def _worker_model_payload(self) -> dict:
        return {
            "repo": self.target_repo,
            "file": self.file_name,
            "mmproj_file": self.mmproj_file,
            "supports_vision": bool(MODELS.current_mmproj_path),
            "supports_embeddings": ENABLE_EMBEDDINGS,
            "supports_jev": ENABLE_JEV or bool(self.config.get("llama_server", {}).get("jev", False)),
            "supports_mtp": resolve_enable_mtp(self.config),
            "mtp_enabled": resolve_enable_mtp(self.config),
        }

    async def _heartbeat_payload(self) -> dict:
        gpu_stats = await self.loop.run_in_executor(self._gpu_stats_executor, aggregate_gpu_stats)
        return {
            "type": "heartbeat",
            "worker_id": self.worker_id,
            "timestamp": str(time.time()),
            "gpu_stats": gpu_stats,
            "current_model": self.target_model_id,
            "status": MODELS.status,
            "n_ctx": MODELS.n_ctx,
        }

    def _check_and_mark_duplicate(self, job_id: str) -> bool:
        if job_id in self.seen_job_ids:
            logger.info("Duplicate delivery of job %s ignored.", job_id)
            return True
        self.seen_job_ids[job_id] = True
        while len(self.seen_job_ids) > 10000:
            self.seen_job_ids.popitem(last=False)
        return False

    async def process_job(self, job_id: str, payload: dict) -> dict:
        if self._check_and_mark_duplicate(job_id):
            return {"job_id": job_id, "duplicate": True}
        result = await self.loop.run_in_executor(None, run_job, payload, job_id)
        return {"job_id": job_id, **result}

    async def _run_and_send_job(self, ws, job_id: str, payload: dict) -> None:
        try:
            result = await self.process_job(job_id, payload)
            await self._ws_send(ws, {"type": "result", **result})
        except Exception as e:
            logger.warning("Could not deliver result for job %s: %s", job_id, e)

    async def process_stream_job(self, ws, job_id: str, payload: dict) -> None:
        if self._check_and_mark_duplicate(job_id):
            await self._ws_send(ws, {"type": "stream_done", "job_id": job_id,
                                     "result": {"duplicate": True}})
            return

        queue: "asyncio.Queue" = asyncio.Queue()
        loop = self.loop
        stall_timeout = self.config["transport"].get("stream_token_stall_timeout_seconds", 300)

        chunk_buffer = collections.deque()
        buffer_lock = threading.Lock()
        flush_scheduled = False
        stop_watchdog = asyncio.Event()

        def _flush_buffer() -> None:
            nonlocal flush_scheduled
            with buffer_lock:
                items = list(chunk_buffer)
                chunk_buffer.clear()
                flush_scheduled = False
            for it in items:
                queue.put_nowait(it)

        def _schedule_flush() -> None:
            nonlocal flush_scheduled
            if not flush_scheduled:
                flush_scheduled = True
                if not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(_flush_buffer)
                    except RuntimeError:
                        flush_scheduled = False

        def on_chunk(delta: Optional[str], finish_reason: Optional[str],
                     tool_calls: Optional[list], usage: Optional[dict],
                     reasoning: Optional[str] = None) -> None:
            # Real backpressure: if total pending items (queue + buffer) back up,
            # throttle the worker thread to pause reading from llama-server.
            while (queue.qsize() + len(chunk_buffer)) >= 64:
                if loop.is_closed() or stop_watchdog.is_set():
                    break
                time.sleep(0.005)

            item = {"delta": delta or "", "finish_reason": finish_reason}
            if tool_calls is not None:
                item["tool_calls"] = tool_calls
            if usage is not None:
                item["usage"] = usage
            if reasoning:
                item["reasoning_content"] = reasoning

            with buffer_lock:
                chunk_buffer.append(item)
                _schedule_flush()

        def worker_thread() -> None:
            try:
                final_result = run_job_streaming(payload, job_id, on_chunk)
                with buffer_lock:
                    chunk_buffer.append({"__done__": True, "final_result": final_result})
                    _schedule_flush()
            except Exception as e:
                if _is_cancellation_error(e):
                    # Cancelling closes the socket underneath the reader, so it
                    # surfaces as a low-level error. It is not a failure: report
                    # it (so a still-waiting loop cannot hang until the stall
                    # timeout) but never as an error traceback.
                    logger.info("Streaming job %s cancelled: %s", job_id, e)
                else:
                    logger.error("Streaming inference error for job %s: %s\n%s",
                                 job_id, e, traceback.format_exc())
                with buffer_lock:
                    chunk_buffer.append({"__error__": _coerce_worker_error(e)})
                    _schedule_flush()

        _STREAM_EXECUTOR.submit(worker_thread)

        last_activity = time.monotonic()

        async def watchdog():
            check_interval = max(0.01, min(1.0, stall_timeout / 4.0)) if stall_timeout > 0 else 1.0
            while not stop_watchdog.is_set():
                try:
                    await asyncio.sleep(check_interval)
                except asyncio.CancelledError:
                    break
                if stop_watchdog.is_set():
                    break
                if time.monotonic() - last_activity > stall_timeout:
                    logger.warning("Streaming job %s produced no output for %ss; treating as stalled.",
                                   job_id, stall_timeout)
                    await self._cancel_active(job_id)
                    queue.put_nowait({
                        "__error__": f"inference_error: no output for {stall_timeout}s, job stalled"
                    })
                    break

        watchdog_task = asyncio.create_task(watchdog())

        completion_tokens = 0
        pending_item = None
        try:
            while True:
                if pending_item is not None:
                    item = pending_item
                    pending_item = None
                else:
                    item = await queue.get()
                last_activity = time.monotonic()

                if item.get("__done__"):
                    final_result = item.get("final_result") or {}
                    done_result: Dict[str, Any] = {"usage": final_result.get(
                        "usage", {"completion_tokens": completion_tokens})}
                    # Always carry the final text/reasoning trace so the proxy can
                    # reconstruct the full assistant message even if a client
                    # missed individual chunks.
                    done_result["text"] = final_result.get("text", "")
                    done_result["finish_reason"] = final_result.get(
                        "finish_reason", "stop")
                    # Forward the client-measured prefill latency so the proxy can
                    # log it alongside its own proxy-observed TTFT.
                    if final_result.get("ttft_ms") is not None:
                        done_result["ttft_ms"] = final_result["ttft_ms"]
                    if final_result.get("reasoning_content"):
                        done_result["reasoning_content"] = final_result["reasoning_content"]
                    if final_result.get("tool_calls"):
                        done_result["tool_calls"] = final_result["tool_calls"]
                    await self._ws_send(ws, {"type": "stream_done", "job_id": job_id,
                                             "result": done_result})
                    return

                if "__error__" in item:
                    await self._ws_send(ws, {"type": "error", "job_id": job_id,
                                             "error": item["__error__"]})
                    return

                is_content = bool(item.get("delta")) and not bool(item.get("reasoning_content"))
                is_reasoning = bool(item.get("reasoning_content")) and not bool(item.get("delta"))

                deltas = [item.get("delta", "")]
                reasonings = [item["reasoning_content"]] if "reasoning_content" in item else []
                tool_calls = item.get("tool_calls")
                finish_reason = item.get("finish_reason")
                usage = item.get("usage")
                chunk_tokens = 1 if item.get("delta") else 0

                # Coalesce additional pending chunk items from the queue if safe:
                # strictly coalesce content-with-content or reasoning-with-reasoning,
                # never mixing content and reasoning in a single frame.
                can_coalesce = (is_content or is_reasoning) and finish_reason is None and tool_calls is None and usage is None
                while can_coalesce and not queue.empty():
                    try:
                        next_item = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if (next_item.get("__done__")
                            or "__error__" in next_item
                            or next_item.get("tool_calls") is not None
                            or next_item.get("usage") is not None):
                        pending_item = next_item
                        break

                    next_is_content = bool(next_item.get("delta")) and not bool(next_item.get("reasoning_content"))
                    next_is_reasoning = bool(next_item.get("reasoning_content")) and not bool(next_item.get("delta"))

                    # Stop coalescing when the next queued item switches between reasoning and content
                    if is_content and not next_is_content:
                        pending_item = next_item
                        break
                    if is_reasoning and not next_is_reasoning:
                        pending_item = next_item
                        break

                    if next_is_content:
                        deltas.append(next_item["delta"])
                        chunk_tokens += 1
                    elif next_is_reasoning:
                        reasonings.append(next_item["reasoning_content"])

                    if next_item.get("finish_reason"):
                        finish_reason = next_item["finish_reason"]
                        break

                completion_tokens += chunk_tokens
                combined_delta = "".join(deltas)
                combined_reasoning = "".join(reasonings) if reasonings else None

                has_delta = bool(combined_delta)
                has_tool_calls = tool_calls is not None
                has_finish_reason = bool(finish_reason)
                has_reasoning = combined_reasoning is not None
                has_usage = usage is not None

                if has_delta or has_tool_calls or has_finish_reason or has_reasoning or has_usage:
                    chunk = {"type": "stream_chunk", "job_id": job_id,
                             "delta": combined_delta,
                             "finish_reason": finish_reason}
                    if has_tool_calls:
                        chunk["tool_calls"] = tool_calls
                    if has_reasoning:
                        chunk["reasoning_content"] = combined_reasoning
                    if has_usage:
                        chunk["usage"] = usage
                    await self._ws_send(ws, chunk)
        except Exception as e:
            logger.warning("Lost connection while streaming job %s: %s", job_id, e)
        finally:
            stop_watchdog.set()
            watchdog_task.cancel()
            try:
                await watchdog_task
            except (asyncio.CancelledError, Exception):
                pass

    async def _cancel_active(self, job_id: Optional[str] = None) -> bool:
        """Abort the backend request for `job_id` (its socket is closed, so
        llama-server stops generating that request; the server itself is left
        running). Returns True when a request was actually aborted."""
        return await self.loop.run_in_executor(None, BACKEND.cancel, job_id)

    async def run_websocket_forever(self):
        t_cfg = self.config["transport"]
        backoff = float(t_cfg.get("reconnect_initial_backoff_seconds", 2))
        max_backoff = float(t_cfg.get("reconnect_max_backoff_seconds", 60))
        conflict_backoff = float(
            t_cfg.get("session_conflict_initial_backoff_seconds", 15))
        conflict_max = float(t_cfg.get("session_conflict_max_backoff_seconds", 60))
        jitter_ratio = max(0.0, float(t_cfg.get("reconnect_jitter_ratio", 0.2)))

        def _jittered(delay: float) -> float:
            # Small jitter so multiple workers never reconnect in lockstep.
            return delay * (1.0 + random.random() * jitter_ratio)

        while True:
            try:
                self._ensure_send_lock()
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=t_cfg.get("ws_ping_interval_seconds", 30),
                    ping_timeout=t_cfg.get("ws_ping_timeout_seconds", 45),
                ) as ws:
                    hello = {"type": "hello",
                             "instance_id": self.instance_id,
                             "models": {self.target_model_id: self._worker_model_payload()},
                             **self._sign()}
                    await self._ws_send(ws, hello)
                    ack_raw = await asyncio.wait_for(ws.recv(), timeout=15)
                    ack = json.loads(ack_raw)
                    if ack.get("type") == "session_conflict":
                        raise SessionConflictError(
                            ack.get("detail") or ack.get("reason") or "duplicate session")
                    if ack.get("type") != "hello_ack":
                        raise ConnectionError(f"Handshake rejected: {ack}")

                    self.current_ws = ws
                    logger.info("WebSocket connected and authenticated with proxy.")
                    logger.info("Ready to serve inference requests.")
                    self.ws_failures = 0
                    backoff = float(t_cfg.get("reconnect_initial_backoff_seconds", 2))
                    conflict_backoff = float(
                        t_cfg.get("session_conflict_initial_backoff_seconds", 15))

                    heartbeat_task = asyncio.create_task(self._ws_heartbeat_loop(ws))
                    try:
                        async for raw in ws:
                            msg = json.loads(raw)
                            mtype = msg.get("type")
                            if mtype == "job":
                                job_id = msg["job_id"]
                                payload = msg["payload"]
                                await self._ws_send(ws, {"type": "ack", "job_id": job_id})
                                if payload.get("stream"):
                                    task = asyncio.create_task(
                                        self.process_stream_job(ws, job_id, payload))
                                else:
                                    task = asyncio.create_task(
                                        self._run_and_send_job(ws, job_id, payload))
                                self.active_job_tasks[job_id] = task
                                task.add_done_callback(
                                    lambda t, jid=job_id: self.active_job_tasks.pop(jid, None))
                            elif mtype == "cancel":
                                job_id = msg.get("job_id")
                                if job_id:
                                    # Abort exactly this job's llama-server
                                    # request (socket close, not a process kill).
                                    # A cancel that arrives for a job which is no
                                    # longer active is ignored rather than
                                    # aborting whatever is on the wire now.
                                    aborted = await self._cancel_active(job_id)
                                    logger.info("Cancel for job %s: backend request %s.",
                                                job_id,
                                                "aborted" if aborted else "not active (ignored)")
                                    task = self.active_job_tasks.get(job_id)
                                    if task is not None and not task.done():
                                        task.cancel()
                            elif mtype == "kill_all":
                                await self._handle_kill_all()
                            elif mtype == "reload_model":
                                n_ctx = msg.get("n_ctx")
                                if n_ctx is not None:
                                    asyncio.create_task(self._handle_reload_model(n_ctx))
                            elif mtype == "heartbeat_ack":
                                pass
                            else:
                                logger.debug("Unhandled WS message: %s", msg)
                    finally:
                        heartbeat_task.cancel()
                        # On disconnect, cancel any in-flight backend op so a
                        # generation nobody can receive does not keep holding
                        # the GPU, then drop the stale socket reference.
                        await self._cancel_active()
                        if self.current_ws is ws:
                            self.current_ws = None
                        for task in list(self.active_job_tasks.values()):
                            if not task.done():
                                task.cancel()

            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.ws_failures += 1
                if _is_session_conflict(e):
                    # Someone else is already serving as this WORKER_ID (a
                    # second notebook/process, usually left over from a previous
                    # run or from two deployments on the same Kaggle account).
                    # Stay in standby and back off long instead of fighting for
                    # the session, which would kill inference on every cycle.
                    delay = _jittered(conflict_backoff)
                    conflict_backoff = min(conflict_max, conflict_backoff * 2)
                    logger.warning(
                        "Duplicate WORKER_ID conflict (%s): another live worker instance owns "
                        "worker_id=%r on the proxy. This instance stays idle and retries in %.0fs. "
                        "Stop the duplicate notebook/process, or give each worker a unique "
                        "WORKER_ID.", e, self.worker_id, delay)
                    await asyncio.sleep(delay)
                    continue
                delay = _jittered(backoff)
                logger.warning(
                    "WebSocket connection failed/dropped (%s). Reconnecting in %.1fs... "
                    "(failures=%d)", e, delay, self.ws_failures)
                await asyncio.sleep(delay)
                backoff = min(max_backoff, backoff * 2)

    async def _ws_heartbeat_loop(self, ws):
        interval = self.config["transport"].get("heartbeat_interval_seconds", 5)
        while True:
            await asyncio.sleep(interval)
            try:
                payload = await self._heartbeat_payload()
                await self._ws_send(ws, payload)
            except Exception:
                return

    async def _handle_kill_all(self) -> None:
        logger.warning("kill_all received: cancelling jobs and restarting llama-server.")
        for jid, task in list(self.active_job_tasks.items()):
            if not task.done():
                task.cancel()
        await self.loop.run_in_executor(None, BACKEND.kill_all)
        self.seen_job_ids.clear()

    async def _handle_reload_model(self, n_ctx: int) -> None:
        with self._reload_lock:
            self._reload_seq += 1
            seq = self._reload_seq
        logger.warning("reload_model received: n_ctx=%d (seq=%d)", n_ctx, seq)
        await self.loop.run_in_executor(None, self._safe_reload_model_sync, n_ctx, seq)

    def _safe_reload_model_sync(self, n_ctx: int, seq: int) -> None:
        with self._reload_lock:
            if seq < self._reload_seq:
                logger.info("Skipping stale reload request (seq=%d < %d).", seq, self._reload_seq)
                return
        try:
            BACKEND.reload(n_ctx)
        except Exception as e:
            logger.error("reload_model failed (n_ctx=%d): %s", n_ctx, e)

    async def deregister(self):
        try:
            await self.loop.run_in_executor(
                None,
                lambda: requests.post(f"{self.proxy_url}/worker/deregister",
                                      json=self._sign(), timeout=10))
            logger.info("Deregistered from proxy.")
        except Exception as e:
            logger.warning("Deregistration failed: %s", e)

    async def run_forever(self):
        while True:
            try:
                await self.run_websocket_forever()
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception as e:
                logger.error("WebSocket loop crashed: %s. Retrying in 3s...", e)
            await asyncio.sleep(3)


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #


def _install_signal_handlers(loop, shutdown_event: "asyncio.Event"):
    """Wire SIGTERM/SIGINT to set ``shutdown_event``.

    SIGTERM is how supervisors (and Kaggle) stop the notebook process; we must
    run our own teardown so llama-server is never orphaned. Returns the list of
    signals actually installed.
    """
    installed = []

    def _request_shutdown(signum, _frame=None):
        logger.warning("Received signal %s; initiating graceful shutdown.", signum)
        loop.call_soon_threadsafe(shutdown_event.set)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_shutdown, sig)
            installed.append(sig)
        except (NotImplementedError, ValueError, RuntimeError):
            try:
                signal.signal(sig, _request_shutdown)
                installed.append(sig)
            except Exception:
                pass
    return installed


async def _run_worker_until_shutdown(client: "ProxyClient", shutdown_event: "asyncio.Event"):
    """Run the worker loop until it fails or a shutdown is requested."""
    worker_task = asyncio.ensure_future(client.run_forever())
    shutdown_task = asyncio.ensure_future(shutdown_event.wait())
    try:
        done, _pending = await asyncio.wait(
            {worker_task, shutdown_task}, return_when=asyncio.FIRST_COMPLETED)
        if shutdown_task in done and not worker_task.done():
            logger.info("Shutdown requested; stopping worker.")
            worker_task.cancel()
            try:
                await worker_task
            except (asyncio.CancelledError, Exception):
                pass
        else:
            exc = worker_task.exception() if worker_task.done() and not worker_task.cancelled() else None
            if exc is not None:
                logger.error("Worker loop exited unexpectedly: %s", exc)
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Shutting down worker (interrupt).")
    finally:
        shutdown_task.cancel()


async def main():
    loop = asyncio.get_running_loop()
    shutdown_event = asyncio.Event()
    _install_signal_handlers(loop, shutdown_event)

    try:
        await loop.run_in_executor(None, MODELS.download_model)
    except Exception as e:
        logger.error("FATAL: could not download target model '%s': %s\n%s",
                     TARGET_MODEL_ID, e, traceback.format_exc())
        BACKEND.stop()
        sys.exit(1)

    try:
        await loop.run_in_executor(None, BACKEND.start)
    except (BinaryError, LlamaServerStartupError) as e:
        category = getattr(e, "category", "binary")
        logger.error("FATAL: could not start llama-server (%s): %s", category, e)
        BACKEND.stop()
        sys.exit(1)
    except Exception as e:
        logger.error("FATAL: backend startup crashed: %s\n%s", e, traceback.format_exc())
        BACKEND.stop()
        sys.exit(1)

    client = ProxyClient(CONFIG, MODELS.target_model_id, TARGET_MODEL_REPO, FILE_NAME, MMPROJ_FILE)
    try:
        await _run_worker_until_shutdown(client, shutdown_event)
    finally:
        try:
            await client.deregister()
        except Exception:
            pass
        BACKEND.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        BACKEND.stop()