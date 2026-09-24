"""
inference_client.py
================================================================================
Single-model Kaggle notebook inference worker.

Adapted from `run_model_with_proxy.py` for SINGLE-MODEL mode: loads exactly
one GGUF model at startup (selected via TARGET_MODEL_REPO and FILE_NAME env vars), connects
outbound to a proxy (WebSocket first, HTTP long-poll fallback), serves
chat/text completion jobs (including token streaming) and, optionally,
embeddings jobs, reports GPU utilization every 5 seconds via heartbeat, and
shuts down cleanly on KeyboardInterrupt (unloading the model and
deregistering from the proxy).

EMBEDDINGS
-------------------------------------------------------------------------------
Set ENABLE_EMBEDDINGS=1 to load the target model with llama.cpp's
embedding output enabled, which lets this worker also serve "embeddings"
jobs (routed from the proxy's POST /v1/embeddings) against the SAME loaded
model, alongside its normal chat/completion jobs. This is off by default:
it costs a bit of extra VRAM/load time, and if all you want is embeddings,
a dedicated embedding GGUF (nomic-embed-text, bge-*, etc.) run as its own
worker will generally give better embedding quality than repurposing a
chat model's hidden states.

max_tokens / generation length
-------------------------------------------------------------------------------
This worker no longer imposes its own default cap (previously 512) on
chat/completion jobs that don't specify a max_tokens. The proxy's
normalize_generation_params() resolves whichever max-tokens field a
client sent (max_tokens / max_completion_tokens / max_new_tokens /
max_output_tokens) down to a single canonical value, or None if the
client wants unlimited generation -- this worker forwards that straight
through to llama-cpp-python, which itself treats None (or <=0) as
"generate until EOS/stop/context limit" rather than requiring an explicit
cap. Set default_generation.max_tokens in inference_server_config.json if
you want this specific worker to default to a fixed cap when a payload
somehow arrives without a "params" object at all (bypassing the proxy).

There is no model-switching in this build: once the target model is loaded it
stays loaded for the lifetime of the process. If you need a different
model, restart the notebook cell with a different TARGET_MODEL_REPO/FILE_NAME pair.

CANCELLATION / HARD-KILL
-------------------------------------------------------------------------------
Each inference call (chat/completion, streaming or not) runs in a dedicated
child process (see inference_runner_proc.py), not in-process. This is what
makes cancellation actually work: llama.cpp's generation call is a blocking
native call with no cooperative-cancel hook, so the only reliable way to
stop a job that the client no longer wants (disconnected, or the proxy's
request_timeout_seconds elapsed) is to SIGKILL the process running it. The
proxy signals this by sending a `{"type": "cancel", "job_id": ...}` message
over the worker's WebSocket connection the moment the client disconnects or
the job times out server-side; this worker kills the matching subprocess
immediately, frees the GPU context, reports a cancellation error for that
job, and is ready for the next job right away -- instead of sitting there
for however long the orphaned generation would otherwise have taken.

Run this in a Kaggle notebook (ideally with the "GPU T4 x2" accelerator
enabled):

    export TARGET_MODEL_REPO="Qwen/Qwen3-8B-GGUF"
    export FILE_NAME="Qwen3-8B-Q8_0.gguf"
    export PROXY_URL="https://kaggle-inference-proxy.onrender.com"
    export WORKER_ID="kaggle-account-1"
    export WORKER_SECRET="shared-secret-key"
    export ENABLE_EMBEDDINGS="0"   # set to "1" to also serve /v1/embeddings
    python inference_client.py
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import copy
import gc
import hashlib
import hmac
import json
import logging
import os
import select
import shutil
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Set

# --------------------------------------------------------------------------- #
# Step -1: consolidate Hugging Face's own cache into our tracked cache dir.
#
# Same fix as the multi-model reference: HF's default cache
# (~/.cache/huggingface) lives on the same disk quota as everything else on
# Kaggle. Point HF_HOME/HF_HUB_CACHE at our own cache dir *before*
# huggingface_hub is imported (it reads these env vars once at import time),
# and never pass local_dir=... to hf_hub_download, so there is only ever one
# copy of each model blob on disk, and our eviction logic (LRU) can actually
# find and free it.
# --------------------------------------------------------------------------- #
_DEFAULT_MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "/tmp/gguf_models")
os.environ.setdefault("HF_HOME", os.path.join(_DEFAULT_MODEL_CACHE_DIR, ".hf_cache"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_DEFAULT_MODEL_CACHE_DIR, ".hf_cache", "hub"))
os.makedirs(os.environ["HF_HUB_CACHE"], exist_ok=True)


def _pip_install(*packages: str, extra_index: Optional[str] = None, env: Optional[dict] = None) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *packages]
    if extra_index:
        cmd += ["--extra-index-url", extra_index]
    subprocess.run(cmd, check=True, env={**os.environ, **(env or {})})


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
#
# Single-model mode reads its target repo/file directly from environment
# variables (set by the orchestrator/dashboard). Everything else
# (VRAM/disk/transport tuning) still comes from a local JSON config file,
# same as the reference script, so operators can tune it without touching
# code.
# --------------------------------------------------------------------------- #

CONFIG_PATH = os.environ.get("WORKER_CONFIG_PATH", "inference_server_config.json")

DEFAULT_CONFIG = {
    "model_cache_dir": _DEFAULT_MODEL_CACHE_DIR,
    "default_generation": {"temperature": 0.8, "top_p": 0.95, "max_tokens": None},  # None = unlimited
    "transport": {
        "prefer_websocket": True,
        "ws_path": "/worker/ws",
        "heartbeat_interval_seconds": 5,
        # websockets' own low-level ping/pong keepalive (separate from the
        # app-level "heartbeat" message sent every heartbeat_interval_seconds
        # above). Bumped up from the library default of 20/20: on Kaggle's
        # outbound network path, brief jitter/latency spikes under sustained
        # GPU load can delay a single pong past 20s even with no blocking
        # bug in this process, which was causing false-positive "keepalive
        # ping timeout" disconnects mid-stream. A larger window trades a
        # slightly slower detection of a genuinely dead connection for
        # tolerance of that jitter.
        "ws_ping_interval_seconds": 30,
        "ws_ping_timeout_seconds": 45,
        "reconnect_initial_backoff_seconds": 2,
        "reconnect_max_backoff_seconds": 60,
        "ws_failure_threshold_before_poll_fallback": 3,
        "poll_interval_seconds": 2,
        "long_poll_wait_seconds": 40,
        # Belt-and-suspenders local watchdog for a single streaming job: if
        # no token (and no done/error) arrives from the runner subprocess
        # for this long, the job is treated as stalled and force-cancelled
        # locally rather than waiting indefinitely for the proxy's own
        # request_timeout_seconds cancel to arrive. This matters because,
        # after the run_websocket_forever fix below, an in-flight job no
        # longer blocks the WS receive loop -- but without this timeout a
        # single wedged job could still sit forever waiting on its own
        # queue if a cancel frame were somehow lost.
        "stream_token_stall_timeout_seconds": 120,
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
    "backend_build": {
        "prefer_prebuilt_wheel": True,
        "cmake_cuda_args": "-DGGML_CUDA=on",
    },
    "gpu": {
        "attempt_dual_gpu_split": True,
        "split_mode": "tensor",
        "tensor_split": None,
        "flash_attn": True,
        "n_ctx": "max",
        "n_batch": 1024,
        "n_threads": 0,
        "n_gpu_layers": -1,
        "force_cublas": True,
        "offload_kqv": True,
        "use_mmap": True,
        # TurboQuant KV cache quantization: None = disabled (uses default
        # FP16 KV cache).  When set, both type_k and type_v are passed
        # directly to llama-cpp-python's Llama() constructor, which accepts
        # GGML type enum ints.  Common useful values on Turing (T4) GPUs:
        #   None  → FP16 (default, best TPS, highest VRAM)
        #   "q8_0" → 8-bit quantised KV (saves ~50% KV VRAM but -26% TPS on T4)
        #   "q4_0" → 4-bit quantised KV (saves ~75% KV VRAM, only -4% TPS on T4)
        # See Phase 4 of the Qwen 3.6 35B benchmark for the micro-
        # architectural explanation of why Q4_0 beats Q8_0 on Turing GPUs.
        "cache_type_k": None,
        "cache_type_v": None,
    },
    "cancellation": {
        # How long to wait for a subprocess to exit gracefully (SIGTERM)
        # before escalating to SIGKILL when a job is cancelled.
        "graceful_term_timeout_seconds": 2.0,
        # See PersistentRunner.job_lock_wait_timeout_seconds for why this
        # exists: a bound on how long a new job will wait to acquire the
        # runner's job_lock before treating whoever's holding it as wedged
        # and forcing an unconditional reset.
        "job_lock_wait_timeout_seconds": 30,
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

# --- Env-var overrides (these are what the orchestrator/dashboard sets) --- #
TARGET_MODEL_REPO = os.environ.get("TARGET_MODEL_REPO")
FILE_NAME = os.environ.get("FILE_NAME")
MMPROJ_FILE = os.environ.get("MMPROJ_FILE", "").strip() or None
PROXY_URL = os.environ.get("PROXY_URL", "http://0.0.0.0:8000")
WORKER_ID = os.environ.get("WORKER_ID", "kaggle-worker-1")
WORKER_SECRET = os.environ.get("WORKER_SECRET", "change-me-worker-secret")
HUGGINGFACE_TOKEN = os.environ.get("HUGGINGFACE_TOKEN", "")
WORKER_LOG_LEVEL = os.environ.get("WORKER_LOG_LEVEL", CONFIG["logging"].get("level", "INFO"))
# When set truthy, the target model is loaded with embedding=True (llama.cpp
# needs this at load time to build an embedding-capable compute graph), which
# enables serving "embeddings"-kind jobs against it in addition to normal
# chat/completion jobs. Off by default: enabling it on a large generation
# model wastes a bit of VRAM/load time for a capability most deployments
# won't use, and dedicated embedding GGUFs (e.g. nomic-embed-text, bge-*)
# give meaningfully better embedding quality than a chat model's hidden
# states repurposed as embeddings anyway.
ENABLE_EMBEDDINGS = os.environ.get("ENABLE_EMBEDDINGS", "").strip().lower() in ("1", "true", "yes")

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

logging.basicConfig(
    level=getattr(logging, CONFIG["logging"].get("level", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(CONFIG["logging"].get("file", "/tmp/inference_server.log"))],
)
logger = logging.getLogger("worker")

os.makedirs(CONFIG["model_cache_dir"], exist_ok=True)

logger.info("Starting inference server worker '%s' -> proxy %s (target model: %s, mmproj: %s)",
            WORKER_ID, PROXY_URL, TARGET_MODEL_ID, MMPROJ_FILE or "none")

# --------------------------------------------------------------------------- #
# Step 2: GPU detection
# --------------------------------------------------------------------------- #


def detect_gpus() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            lines = [l for l in out.stdout.splitlines() if l.strip().startswith("GPU")]
            if lines:
                return len(lines)
    except Exception:
        pass
    try:
        import torch  # noqa
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except Exception:
        pass
    return 0


GPU_COUNT = detect_gpus()
logger.info("Detected %d GPU(s).", GPU_COUNT)


def query_gpu_memory() -> List[dict]:
    """Per-GPU memory + utilization stats via nvidia-smi. [] if unavailable."""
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
                "index": int(idx),
                "total_mb": int(total),
                "used_mb": int(used),
                "free_mb": int(free),
                "utilization_percent": int(util),
                "gpu_name": gpu_name,
            })
        return stats
    except Exception as e:
        logger.debug("nvidia-smi memory query failed: %s", e)
        return []


def aggregate_gpu_stats() -> dict:
    """Summed/averaged GPU stats across all detected GPUs, for heartbeat
    reporting. Returns zeros if no GPU is present or nvidia-smi is unavailable."""
    stats = query_gpu_memory()
    if not stats:
        return {
            "total_mb": 0,
            "used_mb": 0,
            "free_mb": 0,
            "utilization_percent": 0,
            "gpu_name": None,
            "gpu_util": 0,
            "gpu_mem_used": 0,
            "gpu_mem_total": 0,
        }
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
    return {
        "total_mb": total,
        "used_mb": used,
        "free_mb": free,
        "utilization_percent": avg_util,
        "gpu_name": gpu_name,
        "gpu_util": avg_util,
        "gpu_mem_used": used,
        "gpu_mem_total": total,
    }


class VramManager:
    """Tracks free VRAM to size context windows and keep a safety headroom."""

    def __init__(self, config: dict):
        self.config = config

    def relevant_gpu_indices(self) -> List[int]:
        gpu_cfg = self.config.get("gpu", {})
        if GPU_COUNT >= 2 and gpu_cfg.get("attempt_dual_gpu_split", True):
            return list(range(GPU_COUNT))
        elif GPU_COUNT >= 1:
            return [0]
        return []

    def totals(self) -> Dict[str, int]:
        indices = set(self.relevant_gpu_indices())
        if not indices:
            return {"total_bytes": 0, "free_bytes": 0, "used_bytes": 0}
        stats = query_gpu_memory()
        total = used = free = 0
        for s in stats:
            if s["index"] in indices:
                total += s["total_mb"] * (1024 ** 2)
                used += s["used_mb"] * (1024 ** 2)
                free += s["free_mb"] * (1024 ** 2)
        return {"total_bytes": total, "free_bytes": free, "used_bytes": used}

    def headroom_bytes(self) -> int:
        frac = self.config.get("vram_management", {}).get("headroom_fraction", 0.05)
        return int(self.totals()["total_bytes"] * frac)

    def usable_free_bytes(self) -> int:
        totals = self.totals()
        return max(totals["free_bytes"] - self.headroom_bytes(), 0)


# --------------------------------------------------------------------------- #
# Step 3: install/build the CUDA-enabled llama.cpp backend
# --------------------------------------------------------------------------- #


def _llama_cpp_has_gpu_support() -> bool:
    """A successful `import llama_cpp` proves nothing about GPU support --
    a CPU-only build imports fine too. Always verify via the actual
    offload-support query before trusting an install."""
    try:
        import llama_cpp
        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception as e:
        logger.debug("Could not query llama_cpp GPU offload support: %s", e)
        return False


def ensure_llama_cpp_backend():
    if os.environ.get("SKIP_BACKEND_INSTALL"):
        return
    """Installs llama-cpp-python with CUDA support when a GPU is present.
    Every install path is followed by an explicit GPU-offload check and
    falls through to a more forceful strategy if that check fails --
    `import` succeeding is never treated as "done" on its own, since pip can
    silently fall back to a CPU-only source build if a CUDA wheel index
    doesn't have a match for the resolved version."""
    if GPU_COUNT == 0:
        logger.info("No GPU detected; installing CPU-only llama-cpp-python.")
        try:
            import llama_cpp  # noqa
            return
        except ImportError:
            pass
        _pip_install("llama-cpp-python")
        return

    try:
        import llama_cpp  # noqa
        if _llama_cpp_has_gpu_support():
            logger.info("llama-cpp-python already importable with CUDA support.")
            return
        logger.warning("llama-cpp-python is importable but was NOT built with CUDA "
                        "support even though %d GPU(s) are present; reinstalling.", GPU_COUNT)
    except ImportError:
        pass

    cfg = CONFIG["backend_build"]

    if cfg.get("prefer_prebuilt_wheel", True):
        try:
            logger.info("Attempting prebuilt CUDA wheel for llama-cpp-python...")
            _pip_install(
                "llama-cpp-python", "--force-reinstall", "--no-cache-dir",
                extra_index="https://abetlen.github.io/llama-cpp-python/whl/cu121",
            )
            if _llama_cpp_has_gpu_support():
                logger.info("Installed prebuilt CUDA llama-cpp-python wheel (verified GPU offload).")
                return
            logger.warning("Prebuilt-wheel install completed but GPU offload is NOT available; "
                            "trying an explicit CUDA source build instead.")
        except Exception as e:
            logger.warning("Prebuilt CUDA wheel install failed (%s); will try source build.", e)

    try:
        logger.info("Building llama-cpp-python from source with CUDA (%s)...",
                    cfg.get("cmake_cuda_args"))
        _pip_install(
            "llama-cpp-python", "--force-reinstall", "--no-cache-dir",
            env={"CMAKE_ARGS": cfg.get("cmake_cuda_args", "-DGGML_CUDA=on"),
                 "FORCE_CMAKE": "1"},
        )
        if _llama_cpp_has_gpu_support():
            logger.info("Built CUDA-enabled llama-cpp-python from source (verified GPU offload).")
            return
        logger.error("CUDA source build completed but GPU offload is still NOT available. "
                     "Falling back to CPU-only inference.")
    except Exception as e:
        logger.error("CUDA source build failed (%s). Falling back to CPU-only llama-cpp-python.", e)

    import llama_cpp  # noqa


ensure_llama_cpp_backend()
try:
    from llama_cpp import Llama  # noqa: E402
    try:
        from model_capabilities import patch_llama_eval_and_scores_safe
        patch_llama_eval_and_scores_safe()
    except Exception as e:
        logger.debug("Could not patch safe eval/scores on import: %s", e)
except ImportError:
    Llama = None

try:
    from llama_cpp import LLAMA_SPLIT_MODE_TENSOR, LLAMA_SPLIT_MODE_LAYER  # type: ignore
except ImportError:  # older llama-cpp-python wheels may not export these
    LLAMA_SPLIT_MODE_TENSOR = 3
    LLAMA_SPLIT_MODE_LAYER = 1

# --------------------------------------------------------------------------- #
# Step 4: disk cache manager (LRU eviction)
#
# Single-model mode still needs this: the target model has to be downloaded
# (and old, no-longer-needed cached blobs from a previous target model run
# in this same notebook instance may need to be evicted to make room), but
# there is no "switch models while running" case anymore, so entries are
# never protected mid-run except the one model currently loaded.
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
                logger.warning("Could not read cache metadata at %s, starting fresh.",
                                self.metadata_path)
        return {}

    def _save_metadata(self) -> None:
        try:
            tmp_path = self.metadata_path + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(self.entries, f, indent=2)
            os.replace(tmp_path, self.metadata_path)
        except Exception as e:
            logger.warning("Could not persist cache metadata: %s", e)

    def _reconcile_with_disk(self) -> None:
        with self._lock:
            missing = [k for k, v in self.entries.items()
                       if not os.path.exists(v.get("path", ""))]
            for k in missing:
                del self.entries[k]
            if missing:
                self._save_metadata()

    @staticmethod
    def free_space_bytes(path: str) -> int:
        return shutil.disk_usage(path).free

    def touch(self, cache_key: str, local_path: str, size_bytes: int) -> None:
        with self._lock:
            self.entries[cache_key] = {
                "path": local_path,
                "size_bytes": size_bytes,
                "last_used": time.time(),
            }
            self._save_metadata()

    def remove(self, cache_key: str) -> None:
        with self._lock:
            entry = self.entries.pop(cache_key, None)
            self._save_metadata()
        if entry is None:
            return
        path = entry["path"]
        real_path = os.path.realpath(path) if os.path.islink(path) else path
        for p in {path, real_path}:
            try:
                if os.path.exists(p) or os.path.islink(p):
                    os.remove(p)
            except Exception as e:
                logger.warning("Failed to remove cached file '%s' for '%s': %s", p, cache_key, e)
        logger.info("Evicted cached model '%s' (%.2f GB) to free disk space.",
                    cache_key, entry.get("size_bytes", 0) / (1024 ** 3))
        parent = os.path.dirname(path)
        try:
            if os.path.isdir(parent) and not os.listdir(parent):
                os.rmdir(parent)
        except Exception:
            pass

    def ensure_space_for(self, required_bytes: int, protect_paths: Optional[Set[str]] = None) -> bool:
        protect_paths = protect_paths or set()
        disk_cfg = self.config.get("disk_management", {})
        margin_bytes = int(disk_cfg.get("safety_margin_gb", 2) * (1024 ** 3))
        target = required_bytes + margin_bytes

        free = self.free_space_bytes(self.cache_dir)
        if free >= target:
            return True

        logger.info("Low disk space: %.2f GB free, need %.2f GB. Evicting LRU cached models...",
                    free / (1024 ** 3), target / (1024 ** 3))

        with self._lock:
            candidates = sorted(
                (k for k, v in self.entries.items() if v.get("path") not in protect_paths),
                key=lambda k: self.entries[k]["last_used"],
            )

        for cache_key in candidates:
            if free >= target:
                break
            self.remove(cache_key)
            free = self.free_space_bytes(self.cache_dir)

        if free < target:
            logger.warning(
                "Only %.2f GB free after evicting everything evictable (%.2f GB requested "
                "including margin). Proceeding only if the raw file itself still fits.",
                free / (1024 ** 3), target / (1024 ** 3))
            return free >= required_bytes
        return True


# --------------------------------------------------------------------------- #
# Step 5: GGUF header introspection (for VRAM/KV-cache estimation)
# --------------------------------------------------------------------------- #


def probe_gguf_hyperparams(model_path: str) -> Optional[dict]:
    try:
        probe = Llama(model_path=model_path, vocab_only=True, n_ctx=8,
                       n_gpu_layers=0, verbose=False)
    except Exception as e:
        logger.warning("Could not probe GGUF header for %s: %s", model_path, e)
        return None
    try:
        meta = getattr(probe, "metadata", {}) or {}

        def meta_int(*keys):
            for k in keys:
                v = meta.get(k)
                if v is not None:
                    try:
                        return int(v)
                    except (TypeError, ValueError):
                        continue
            return None

        arch = meta.get("general.architecture", "")
        n_layer = meta_int(f"{arch}.block_count")
        n_embd = meta_int(f"{arch}.embedding_length")
        n_head = meta_int(f"{arch}.attention.head_count")
        n_head_kv = meta_int(f"{arch}.attention.head_count_kv") or n_head
        n_ctx_train = meta_int(f"{arch}.context_length")

        if not n_ctx_train:
            try:
                n_ctx_train = probe.n_ctx_train()
            except Exception:
                pass

        if not n_layer or not n_embd or not n_head:
            logger.info("GGUF header for %s didn't expose full hyperparameters "
                        "(arch=%r); using a coarser VRAM estimate.", model_path, arch)
            return None

        return {
            "architecture": arch,
            "n_layer": n_layer,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_head_kv": n_head_kv,
            "n_ctx_train": n_ctx_train,
        }
    except Exception as e:
        logger.warning("Failed to parse GGUF header metadata for %s: %s", model_path, e)
        return None
    finally:
        del probe
        gc.collect()


_KV_CACHE_TYPE_BYTES: dict = {
    # Maps llama.cpp cache type name → effective bytes-per-element.
    # FP16 is the default when cache_type_k / cache_type_v is None.
    None: 2.0, "f16": 2.0, "fp16": 2.0,
    "q8_0": 1.0,
    "q4_0": 0.5, "q4_1": 0.5,
}


def _kv_bytes_per_element(cache_type: Optional[str]) -> float:
    """Return per-element byte width for a KV cache quantization type."""
    if cache_type is None:
        return 2.0  # FP16 default
    return _KV_CACHE_TYPE_BYTES.get(cache_type.lower().strip(), 2.0)


def estimate_kv_bytes_per_token(hyper: dict, kv_dtype_bytes: int = 2,
                                 cache_type_k: Optional[str] = None,
                                 cache_type_v: Optional[str] = None) -> int:
    n_layer = hyper["n_layer"]
    n_embd = hyper["n_embd"]
    n_head = hyper["n_head"]
    n_head_kv = hyper.get("n_head_kv") or n_head
    head_dim = n_embd / n_head
    kv_embd = head_dim * n_head_kv
    # When TurboQuant cache types are specified, use their effective byte
    # widths instead of the legacy kv_dtype_bytes parameter.
    k_bytes = _kv_bytes_per_element(cache_type_k) if cache_type_k else kv_dtype_bytes
    v_bytes = _kv_bytes_per_element(cache_type_v) if cache_type_v else kv_dtype_bytes
    return int(n_layer * kv_embd * (k_bytes + v_bytes))


def resolve_desired_n_ctx(configured: Any, hyper: Optional[dict],
                           fallback_max: int = 32768) -> int:
    if isinstance(configured, str) and configured.strip().lower() == "max":
        if hyper and hyper.get("n_ctx_train"):
            return int(hyper["n_ctx_train"])
        logger.info("Could not read the model's trained max context from its GGUF header; "
                    "falling back to n_ctx=%d before VRAM sizing.", fallback_max)
        return fallback_max
    return int(configured)


def compute_dynamic_n_ctx(model_path: str, desired_n_ctx: int, n_gpu_layers: int,
                           n_batch: int, vram: VramManager, config: dict,
                           hyper: Optional[dict] = None,
                           cache_type_k: Optional[str] = None,
                           cache_type_v: Optional[str] = None,
                           clip_model_path: Optional[str] = None) -> int:
    if not vram.relevant_gpu_indices():
        return desired_n_ctx

    vram_cfg = config.get("vram_management", {})
    min_ctx = vram_cfg.get("min_n_ctx", 256)

    if hyper is None:
        hyper = probe_gguf_hyperparams(model_path)
    usable_free = vram.usable_free_bytes()
    file_size = os.path.getsize(model_path)

    if hyper:
        n_layer = hyper["n_layer"]
        gpu_layers_used = n_layer if n_gpu_layers < 0 else min(n_gpu_layers, n_layer)
        weight_bytes = int(file_size * (gpu_layers_used / n_layer)) if n_layer else file_size
        kv_per_token = estimate_kv_bytes_per_token(hyper, cache_type_k=cache_type_k,
                                                    cache_type_v=cache_type_v)
        n_ctx_cap = hyper.get("n_ctx_train") or desired_n_ctx
    else:
        weight_bytes = file_size
        kv_per_token = 128 * 1024
        n_ctx_cap = desired_n_ctx

    # Multimodal projector overhead: model weights + vision compute graph buffer (~256MB)
    mmproj_overhead = 0
    if clip_model_path and os.path.exists(clip_model_path):
        mmproj_size = os.path.getsize(clip_model_path)
        mmproj_overhead = mmproj_size + 256 * 1024 * 1024
        logger.info("Accounting for multimodal vision projector in VRAM: %.2f GB (weights=%.2f GB + 256MB buffer)",
                    mmproj_overhead / (1024 ** 3), mmproj_size / (1024 ** 3))

    flat_overhead = max(512 * 1024 ** 2, n_batch * 1024 * 1024)
    per_token_compute_overhead = 2 * 1024  # ~2KB/token, conservative estimate
    available_for_kv = usable_free - weight_bytes - mmproj_overhead - flat_overhead

    if available_for_kv <= 0:
        max_ctx_by_vram = 0
    else:
        max_ctx_by_vram = int(available_for_kv // max(kv_per_token + per_token_compute_overhead, 1))

    final_ctx = min(desired_n_ctx, n_ctx_cap or desired_n_ctx)

    max_auto_n_ctx = vram_cfg.get("max_auto_n_ctx")
    if max_auto_n_ctx:
        final_ctx = min(final_ctx, int(max_auto_n_ctx))

    if max_ctx_by_vram > 0:
        final_ctx = min(final_ctx, max_ctx_by_vram)
    else:
        final_ctx = min(final_ctx, min_ctx)
    final_ctx = max(final_ctx, min_ctx)

    if final_ctx < desired_n_ctx:
        logger.info(
            "Sizing context for VRAM/safety headroom: requested n_ctx=%d, using n_ctx=%d "
            "(usable free VRAM=%.2f GB, est. weight VRAM=%.2f GB, est. KV/token=%d bytes).",
            desired_n_ctx, final_ctx, usable_free / (1024 ** 3),
            weight_bytes / (1024 ** 3), kv_per_token)
    return final_ctx


def is_cuda_oom_error(e: Exception) -> bool:
    msg = str(e).lower()
    return "out of memory" in msg or ("cuda" in msg and "memory" in msg)


def _stderr_has_cuda_oom(stderr_text: str) -> bool:
    """Detect a native llama.cpp CUDA OOM in runner stderr.

    llama.cpp aborts the process outright on CUDA OOM (ggml_abort, no
    Python exception), so the runner's Python-level OOM detection never
    runs. The stderr carries the tell-tale signatures instead: the
    "CUDA error: out of memory" banner plus the ggml-cuda.cu frame.
    """
    if not stderr_text:
        return False
    lowered = stderr_text.lower()
    if "cuda error: out of memory" in lowered or "cuda out of memory" in lowered:
        return True
    if "out of memory" in lowered and "ggml-cuda" in lowered:
        return True
    if "out of memory" in lowered and "cuMemCreate" in lowered:
        return True
    return False


def create_vision_chat_handler(
    clip_model_path: str,
    model_path: Optional[str] = None,
    chat_format: Optional[str] = None,
    verbose: bool = False,
    enable_mtp_config: Optional[bool] = None,
):
    """Instantiate the appropriate multimodal vision chat handler for llama-cpp-python."""
    if not clip_model_path or not os.path.exists(clip_model_path):
        raise FileNotFoundError(f"Multimodal projector file not found on disk: {clip_model_path}")

    # If enable_mtp_config is not explicitly provided, resolve from environment
    if enable_mtp_config is None:
        try:
            from model_capabilities import resolve_enable_mtp_from_env
            enable_mtp_config = resolve_enable_mtp_from_env()
        except ImportError:
            pass

    # If MTP is explicitly disabled (e.g. for vision deployment), allow vision to proceed
    if enable_mtp_config is False:
        pass
    elif (
        os.environ.get("SPEC_TYPE", "").lower() in ("mtp", "draft-mtp")
        or os.environ.get("ENABLE_MTP", "").lower() in ("1", "true", "yes")
        or enable_mtp_config is True
    ):
        raise RuntimeError(
            "llama.cpp multimodal vision (--mmproj) is currently incompatible with MTP speculative decoding. "
            "Please disable MTP to run vision models with an mmproj projector."
        )
    elif model_path and os.path.exists(model_path):
        try:
            from model_capabilities import (
                detect_model_capabilities,
                validate_deployment_compatibility,
            )
            caps = detect_model_capabilities(model_path)
            validate_deployment_compatibility(
                capabilities=caps,
                clip_model_path=clip_model_path,
                enable_mtp_config=enable_mtp_config,
            )
        except (ImportError, RuntimeError, ValueError) as e:
            if isinstance(e, (RuntimeError, ValueError)):
                raise

    try:
        from llama_cpp import llama_chat_format
    except ImportError as e:
        raise RuntimeError(f"Cannot import llama_cpp.llama_chat_format to initialize vision support: {e}")

    model_name_lower = os.path.basename(model_path or "").lower()
    format_lower = (chat_format or "").lower()

    # Prioritized handler selection
    selected_cls = None

    # MTMDChatHandler is the modern, unified native MTMD handler in llama-cpp-python (0.3.x+)
    # It delegates multimodal prompt templating to the GGUF's embedded tokenizer chat template
    # and handles Qwen3.5, Qwen3.8, Qwen2.5-VL, LLaVA, etc. natively via mtmd_cpp without hardcoded template bugs.
    if hasattr(llama_chat_format, "MTMDChatHandler"):
        selected_cls = getattr(llama_chat_format, "MTMDChatHandler")
    elif "qwen" in model_name_lower or "qwen" in format_lower:
        if hasattr(llama_chat_format, "Qwen25VLChatHandler"):
            selected_cls = getattr(llama_chat_format, "Qwen25VLChatHandler")
    elif "llava-1.6" in model_name_lower or "llava-1.6" in format_lower or "llava16" in format_lower:
        if hasattr(llama_chat_format, "Llava16ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Llava16ChatHandler")
    elif "llava" in model_name_lower or "llava" in format_lower:
        if hasattr(llama_chat_format, "Llava15ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Llava15ChatHandler")
    elif "minicpm" in model_name_lower or "minicpm" in format_lower:
        if hasattr(llama_chat_format, "MiniCPMv26ChatHandler"):
            selected_cls = getattr(llama_chat_format, "MiniCPMv26ChatHandler")
    elif "moondream" in model_name_lower or "moondream" in format_lower:
        if hasattr(llama_chat_format, "MoondreamChatHandler"):
            selected_cls = getattr(llama_chat_format, "MoondreamChatHandler")
    elif "nanollava" in model_name_lower or "nanollava" in format_lower:
        if hasattr(llama_chat_format, "NanoLlavaChatHandler"):
            selected_cls = getattr(llama_chat_format, "NanoLlavaChatHandler")
    elif "gemma" in model_name_lower or "gemma" in format_lower:
        if hasattr(llama_chat_format, "Gemma4ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Gemma4ChatHandler")

    # If no family-specific match, fall back to Llava15ChatHandler
    if selected_cls is None:
        if hasattr(llama_chat_format, "Llava15ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Llava15ChatHandler")

    if selected_cls is None:
        raise RuntimeError("No suitable multimodal vision chat handler found in llama-cpp-python.")

    cls_name = getattr(selected_cls, "__name__", str(selected_cls))
    logger.info("Initializing vision chat handler %s with projector %s", cls_name, clip_model_path)
    try:
        import inspect
        sig = inspect.signature(selected_cls.__init__)
        init_kwargs = {"clip_model_path": clip_model_path}
        if "verbose" in sig.parameters:
            init_kwargs["verbose"] = verbose
        return selected_cls(**init_kwargs)
    except Exception as e:
        logger.error("Failed to initialize vision chat handler %s: %s", cls_name, e)
        raise RuntimeError(f"Vision projector initialization failed with {cls_name}: {e}")


# --------------------------------------------------------------------------- #
# Step 6: single-model manager (download/load ONE model at startup)
#
# No `ensure_loaded(alias)` / model-switching here. `load_startup_model()`
# resolves + downloads + probe-loads the target model exactly once, to
# determine the final n_ctx/n_gpu_layers/tensor_split settings. Actual
# inference then runs on a single persistent CHILD PROCESS (see
# PersistentRunner below) that loads the model once and serves jobs one
# at a time, so a stuck/orphaned job can be hard-killed (and the process
# respawned) without reloading the model on every normal request.
# --------------------------------------------------------------------------- #


class ModelManager:
    def __init__(self, config: dict, target_repo: str, file_name: str, mmproj_file: Optional[str] = None):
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
        self.vram = VramManager(config)
        self._load_lock = threading.Lock()

        # Resolved load parameters, computed once in load_startup_model()
        # and then reused whenever PersistentRunner (re)spawns its
        # subprocess. n_ctx is also what gets reported on the dashboard
        # via heartbeat.
        self.n_ctx: Optional[int] = None
        self.n_gpu_layers: Optional[int] = None
        self.n_batch: Optional[int] = None
        self.n_threads: Optional[int] = None
        self.tensor_split: Optional[List[float]] = None
        self.split_mode: Optional[int] = None
        self.flash_attn: bool = True
        self.force_cublas: bool = True
        self.offload_kqv: bool = True
        self.use_mmap: bool = True

    def _remote_file_size(self, repo: str, filename: str, token: Optional[str]) -> Optional[int]:
        try:
            url = hf_hub_url(repo_id=repo, filename=filename)
            meta = get_hf_file_metadata(url, token=token)
            return getattr(meta, "size", None)
        except Exception as e:
            logger.warning("Could not fetch remote size for %s/%s: %s", repo, filename, e)
            return None

    def _download_hf_file(self, filename: str, desc: str = "model") -> str:
        repo = self.target_repo
        cache_key = f"{repo}/{filename}"
        token = self.config.get("huggingface_token") or None

        dl_cfg = self.config.get("download", {})
        max_retries = dl_cfg.get("max_retries", 4)
        backoff = dl_cfg.get("retry_backoff_seconds", 5)

        already_cached = cache_key in self.disk_cache.entries and \
            os.path.exists(self.disk_cache.entries[cache_key]["path"])
        if not already_cached:
            disk_cfg = self.config.get("disk_management", {})
            if disk_cfg.get("enabled", True):
                remote_size = self._remote_file_size(repo, filename, token)
                if remote_size:
                    ok = self.disk_cache.ensure_space_for(remote_size)
                    if not ok:
                        free_gb = self.disk_cache.free_space_bytes(self.cache_dir) / (1024 ** 3)
                        raise RuntimeError(
                            f"Not enough disk space to download {desc} '{repo}/{filename}' "
                            f"({remote_size / (1024 ** 3):.2f} GB needed, only "
                            f"{free_gb:.2f} GB free even after evicting all evictable cached models).")
                else:
                    logger.info("Proceeding without a pre-download space check for %s '%s/%s' "
                                "(remote size unknown).", desc, repo, filename)

        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                logger.info("Resolving %s '%s' from %s (attempt %d/%d)...", desc, filename, repo, attempt, max_retries)
                path = hf_hub_download(repo_id=repo, filename=filename, cache_dir=self.cache_dir, token=token)
                logger.info("%s resolved at %s", desc.capitalize(), path)
                size = os.path.getsize(path)
                self.disk_cache.touch(cache_key, path, size)
                return path
            except Exception as e:
                last_err = e
                logger.warning("Download attempt %d for %s '%s' failed: %s", attempt, desc, filename, e)
                disk_cfg = self.config.get("disk_management", {})
                if disk_cfg.get("enabled", True):
                    remote_size = self._remote_file_size(repo, filename, token)
                    if remote_size:
                        self.disk_cache.ensure_space_for(remote_size)
                time.sleep(backoff * attempt)
        raise RuntimeError(f"Failed to download {desc} '{repo}/{filename}' after {max_retries} attempts: {last_err}")

    def _resolve_local_path(self) -> str:
        return self._download_hf_file(self.file_name, desc="model")

    def _resolve_mmproj_path(self) -> Optional[str]:
        if not self.mmproj_file:
            return None
        return self._download_hf_file(self.mmproj_file, desc="multimodal projector")

    def _try_load_probe(self, n_ctx: int, n_gpu_layers: int, n_batch: int,
                         n_threads: int, attempt_dual: bool,
                         preferred_split_mode: Optional[int] = None,
                         flash_attn: bool = True,
                         tensor_split: Optional[List[float]] = None,
                         offload_kqv: bool = True,
                         use_mmap: bool = True,
                         cache_type_k: Optional[str] = None,
                         cache_type_v: Optional[str] = None,
                         clip_model_path: Optional[str] = None) -> None:
        """Loads the model in-process JUST to validate that these settings
        actually work (VRAM fits, no OOM), then immediately releases it.
        The real inference calls happen in a persistent child process via
        PersistentRunner,
        which re-load the model fresh every job -- this probe only exists
        to run the existing OOM-shrink retry loop once at startup instead
        of duplicating that logic in every child process."""
        kwargs = dict(
            model_path=self.current_local_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
            offload_kqv=offload_kqv,
            use_mmap=use_mmap,
            # Match whatever the real per-job runner subprocess will load
            # with (see PersistentRunner.start()'s load_req) -- embedding
            # output changes the compute graph enough that a probe done
            # without this flag isn't a reliable predictor of whether the
            # real load will fit in VRAM.
            embedding=ENABLE_EMBEDDINGS,
            verbose=False,
        )
        # TurboQuant KV cache quantization: pass type_k/type_v to
        # llama-cpp-python so the probe allocates the exact same KV cache
        # layout that the real runner subprocess will use.
        if cache_type_k is not None:
            kwargs["type_k"] = cache_type_k
        if cache_type_v is not None:
            kwargs["type_v"] = cache_type_v
        if clip_model_path:
            chat_handler = create_vision_chat_handler(
                clip_model_path=clip_model_path,
                model_path=self.current_local_path,
                verbose=False,
                enable_mtp_config=getattr(self, "mtp_enabled", False),
            )
            kwargs["chat_handler"] = chat_handler

        if getattr(self, "mtp_enabled", False):
            try:
                from model_capabilities import patch_llama_for_mtp_if_needed
                patch_llama_for_mtp_if_needed(load_mtp=True, n_rs_seq=8)
            except Exception as e:
                logger.debug("Could not patch llama for MTP in probe: %s", e)

        llm = None
        draft_probe = None
        try:
            if attempt_dual:
                split = tensor_split or ([1.0 / GPU_COUNT] * GPU_COUNT)
                modes = [LLAMA_SPLIT_MODE_TENSOR, LLAMA_SPLIT_MODE_LAYER]
                if preferred_split_mode is not None:
                    modes.remove(preferred_split_mode)
                    modes.insert(0, preferred_split_mode)
                for mode in modes:
                    try:
                        llm = Llama(split_mode=mode, tensor_split=split, **kwargs)
                        if getattr(self, "mtp_enabled", False):
                            from model_capabilities import attach_mtp_draft_model
                            draft_probe = attach_mtp_draft_model(llm)
                        self.tensor_split = split
                        self.split_mode = mode
                        break
                    except Exception as e:
                        if is_cuda_oom_error(e):
                            raise
                        logger.warning(
                            "Dual-GPU split mode %s failed/did not help (%s); "
                            "trying next split mode.",
                            mode, e)
                        if draft_probe is not None:
                            del draft_probe
                            draft_probe = None
                        if llm is not None:
                            del llm
                            llm = None
                else:
                    logger.warning("All dual-GPU split modes failed; falling back to single-GPU.")
                    llm = Llama(**kwargs)
                    if getattr(self, "mtp_enabled", False):
                        from model_capabilities import attach_mtp_draft_model
                        draft_probe = attach_mtp_draft_model(llm)
                    self.tensor_split = None
                    self.split_mode = None
            else:
                llm = Llama(**kwargs)
                if getattr(self, "mtp_enabled", False):
                    from model_capabilities import attach_mtp_draft_model
                    draft_probe = attach_mtp_draft_model(llm)
                self.tensor_split = None
                self.split_mode = None
        finally:
            if draft_probe is not None:
                del draft_probe
                draft_probe = None
            if llm is not None:
                del llm
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def load_startup_model(self) -> None:
        """
        Downloads (if needed) the target model and PROBES that it loads
        successfully with some (n_ctx, n_gpu_layers, ...) configuration,
        handling VRAM constraints, OOM errors, and gracefully degrading
        context size along the way. The resolved settings are stored on
        self (n_ctx, n_gpu_layers, n_batch, n_threads, tensor_split) and
        reused whenever PersistentRunner (re)spawns its subprocess -- there
        is no persistent in-process Llama object anymore; instead a single
        long-lived, killable child process handles all inference calls.
        """
        with self._load_lock:
            self.status = "loading_model"
            model_path = self._resolve_local_path()
            self.current_local_path = model_path

            mmproj_path = None
            if self.mmproj_file:
                logger.info("Resolving multimodal projector '%s' from repo '%s'...", self.mmproj_file, self.target_repo)
                mmproj_path = self._resolve_mmproj_path()
                self.current_mmproj_path = mmproj_path
                logger.info("Multimodal projector resolved at %s", mmproj_path)

            from model_capabilities import (
                detect_model_capabilities,
                validate_deployment_compatibility,
                resolve_enable_mtp_from_env,
                patch_llama_for_mtp_if_needed,
            )

            capabilities = detect_model_capabilities(model_path)
            enable_mtp_cfg = self.config.get("enable_mtp")
            if enable_mtp_cfg is not None:
                enable_mtp_env = bool(enable_mtp_cfg)
            else:
                enable_mtp_env = resolve_enable_mtp_from_env()

            mtp_enabled, mtp_mech = validate_deployment_compatibility(
                capabilities=capabilities,
                clip_model_path=mmproj_path,
                enable_mtp_config=enable_mtp_env,
            )
            self.supports_mtp = capabilities.supports_mtp
            self.mtp_enabled = mtp_enabled
            self.mtp_mechanism = mtp_mech

            logger.info(
                "Model capabilities: MTP detected=%s (layers=%d), vision=%s, recurrent=%s",
                capabilities.supports_mtp, capabilities.n_mtp_layers, capabilities.supports_vision, capabilities.is_recurrent,
            )
            logger.info(
                "Deployment configuration: MTP enabled=%s, mechanism=%s, clip_projector=%s",
                mtp_enabled, mtp_mech, bool(mmproj_path),
            )
            if mtp_enabled:
                patch_llama_for_mtp_if_needed(load_mtp=True, n_rs_seq=8)

            gpu_cfg = self.config.get("gpu", {})
            configured_n_ctx = gpu_cfg.get("n_ctx", "max")
            n_gpu_layers = gpu_cfg.get("n_gpu_layers", -1) if GPU_COUNT > 0 else 0
            n_batch = gpu_cfg.get("n_batch", 1024)
            n_threads = gpu_cfg.get("n_threads", 0) or os.cpu_count() or 4
            flash_attn = bool(gpu_cfg.get("flash_attn", True))
            force_cublas = bool(gpu_cfg.get("force_cublas", True))
            offload_kqv = bool(gpu_cfg.get("offload_kqv", True))
            use_mmap = bool(gpu_cfg.get("use_mmap", True))
            # TurboQuant KV cache quantization: None = disabled (FP16 default).
            cache_type_k = gpu_cfg.get("cache_type_k") or None
            cache_type_v = gpu_cfg.get("cache_type_v") or None
            if cache_type_k or cache_type_v:
                logger.info("TurboQuant KV cache enabled: type_k=%s, type_v=%s",
                            cache_type_k, cache_type_v)
            if force_cublas:
                os.environ["GGML_CUDA_FORCE_CUBLAS"] = "1"
            else:
                os.environ["GGML_CUDA_FORCE_CUBLAS"] = "0"
            configured_tensor_split = gpu_cfg.get("tensor_split")

            # Probe GGUF metadata
            hyper = probe_gguf_hyperparams(model_path)
            desired_n_ctx = resolve_desired_n_ctx(configured_n_ctx, hyper)

            logger.info(
                "Context resolution for '%s': configured n_ctx=%r, GGUF n_ctx_train=%s, "
                "resolved desired_n_ctx=%d (before VRAM/safety shrinking).",
                self.target_model_id, configured_n_ctx,
                hyper.get("n_ctx_train") if hyper else "unknown", desired_n_ctx)
            if hyper:
                logger.info("GGUF header: n_ctx_train=%s, n_layer=%s, n_embd=%s",
                            hyper.get("n_ctx_train"), hyper.get("n_layer"), hyper.get("n_embd"))

            # Compute initial context size with VRAM constraints
            n_ctx = desired_n_ctx
            if GPU_COUNT > 0:
                n_ctx = compute_dynamic_n_ctx(model_path, desired_n_ctx, n_gpu_layers,
                                            n_batch, self.vram, self.config, hyper=hyper,
                                            cache_type_k=cache_type_k,
                                            cache_type_v=cache_type_v,
                                            clip_model_path=mmproj_path)

            # GPU split configuration
            attempt_dual = GPU_COUNT >= 2 and gpu_cfg.get("attempt_dual_gpu_split", True)
            configured_split_mode = gpu_cfg.get("split_mode")
            if isinstance(configured_split_mode, str):
                configured_split_mode = configured_split_mode.lower()
                _SPLIT_MODES_BY_NAME = {
                    "tensor": LLAMA_SPLIT_MODE_TENSOR,
                    "layer": LLAMA_SPLIT_MODE_LAYER,
                    "auto": None,
                }
                configured_split_mode = _SPLIT_MODES_BY_NAME.get(configured_split_mode)
            if configured_split_mode is not None:
                logger.info("GPU split mode override from config: %r", configured_split_mode)

            # VRAM management: be conservative on small GPUs
            vram_cfg = self.config.get("vram_management", {})
            total_vram_mb = self.vram.usable_free_bytes()/1024/1024

            # Adjust shrink factor and min context based on available VRAM
            if total_vram_mb < 4096:  # Less than 4GB
                shrink_factor = vram_cfg.get("oom_shrink_factor", 0.6)  # More aggressive
                min_ctx = vram_cfg.get("min_n_ctx", 128)  # Lower floor
            else:
                shrink_factor = vram_cfg.get("oom_shrink_factor", 0.75)
                min_ctx = vram_cfg.get("min_n_ctx", 256)

            max_retries = vram_cfg.get("max_oom_retries", 6)  # More retries for safety

            # **Preemptive sizing**: If we detect we're pushing it, start lower
            if GPU_COUNT > 0 and n_ctx > 8192 and total_vram_mb < 6000:
                preemptive_n_ctx = max(min_ctx, int(n_ctx * 0.5))
                logger.warning(
                    "Preemptive context reduction: starting with n_ctx=%d (was %d) "
                    "due to low VRAM (%.1f GB available). Attempting dual_gpu=%s",
                    preemptive_n_ctx, n_ctx, total_vram_mb / 1024, attempt_dual)
                n_ctx = preemptive_n_ctx

            attempts = 0
            last_exception = None

            while True:
                attempts += 1
                try:
                    logger.info("Probe-loading '%s' (attempt %d/%d, n_ctx=%d, n_gpu_layers=%s)...",
                                self.target_model_id, attempts, max_retries + 1,
                                n_ctx, n_gpu_layers)

                    self._try_load_probe(n_ctx, n_gpu_layers, n_batch, n_threads,
                                         attempt_dual, configured_split_mode,
                                         flash_attn, configured_tensor_split,
                                         offload_kqv, use_mmap,
                                         cache_type_k, cache_type_v,
                                         clip_model_path=mmproj_path)

                    # Success! Store resolved settings for per-job runners.
                    self.n_ctx = n_ctx
                    self.n_gpu_layers = n_gpu_layers
                    self.n_batch = n_batch
                    self.n_threads = n_threads
                    self.flash_attn = flash_attn
                    self.force_cublas = force_cublas
                    self.offload_kqv = offload_kqv
                    self.use_mmap = use_mmap
                    self.cache_type_k = cache_type_k
                    self.cache_type_v = cache_type_v
                    self.status = "idle"
                    gpu_stats = aggregate_gpu_stats()
                    logger.info("✓ Verified '%s' loads with n_ctx=%d. GPU: %.1f/%.1f GB used "
                                "(probe released; per-job runner processes will reload as needed).",
                                self.target_model_id, n_ctx,
                                gpu_stats["used_mb"] / 1024, gpu_stats["total_mb"] / 1024)
                    return

                except Exception as e:
                    last_exception = e
                    error_str = str(e).lower()
                    is_oom = is_cuda_oom_error(e) or "context" in error_str or "memory" in error_str

                    logger.error("Load attempt %d/%d failed: %s", attempts, max_retries + 1, type(e).__name__)

                    # **Condition 1: Max retries exceeded**
                    if attempts >= max_retries + 1:
                        logger.error("✗ Exceeded max retries (%d). Giving up.", max_retries + 1)
                        self.status = "failed"
                        raise RuntimeError(
                            f"Failed to load model after {max_retries + 1} attempts. "
                            f"Last error: {e}") from e

                    # **Condition 2: Non-OOM error (can't recover)**
                    if not is_oom:
                        logger.error("✗ Non-recoverable error: %s", e)
                        self.status = "failed"
                        raise RuntimeError(f"Failed to load model (non-recoverable): {e}") from e

                    # **Condition 3: Already at minimum context**
                    if n_ctx <= min_ctx:
                        logger.error("✗ Reached minimum context (n_ctx=%d). Cannot shrink further.", min_ctx)
                        self.status = "failed"
                        raise RuntimeError(
                            f"OOM even at minimum context (n_ctx={min_ctx}). "
                            f"GPU may be insufficient for this model. "
                            f"Try: reduce n_gpu_layers, lower min_n_ctx, or use a smaller model.") from e

                    # **Recoverable OOM: Shrink and retry**
                    new_ctx = max(min_ctx, int(n_ctx * shrink_factor))
                    logger.warning(
                        "OOM at n_ctx=%d. Shrinking to n_ctx=%d (%.0f%%) and retrying (%d/%d)...",
                        n_ctx, new_ctx, (new_ctx / n_ctx) * 100, attempts, max_retries + 1)

                    # Clear GPU cache aggressively
                    self._clear_gpu_memory()
                    time.sleep(0.5)

                    n_ctx = new_ctx

    @staticmethod
    def _clear_gpu_memory():
        """Clear GPU memory caches across different libraries."""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.debug("Cleared PyTorch GPU cache")
        except Exception as e:
            logger.debug("PyTorch cache clear failed: %s", e)

        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            logger.debug("Cleared CuPy GPU cache")
        except Exception as e:
            logger.debug("CuPy cache clear failed: %s", e)

    def unload(self):
        """Called once, on shutdown. No persistent in-process model to
        release (the persistent runner subprocess cleans up its own GPU
        memory on exit), but we still clear whatever cache we can from
        this process."""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


MODELS = ModelManager(CONFIG, TARGET_MODEL_REPO, FILE_NAME, MMPROJ_FILE)

# Path to the child-process entrypoint script, expected alongside this file.
_RUNNER_SCRIPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference_runner_proc.py")


class RunnerStartupCancelledError(RuntimeError):
    """Raised when runner startup / model loading is cancelled."""
    pass


class PersistentRunner:
    """Owns ONE long-lived subprocess running inference_runner_proc.py, which
    loads the model once and then serves jobs one at a time in a loop. This
    is what avoids paying a multi-GB model reload on every single request:
    the same warm process is reused across jobs, and is only killed +
    respawned when a job actually needs to be force-cancelled (client
    disconnected / proxy-side request_timeout_seconds elapsed) -- the NEXT
    job after that pays one reload, but every other job doesn't.

    Only one job may run at a time (job_lock), matching the underlying
    single GGUF execution context -- this mirrors the previous in-process
    behavior, just routed through a killable subprocess instead of a
    killable-in-name-only blocking call.
    """

    def __init__(self, gpu_id: Optional[int] = None):
        self.gpu_id = gpu_id
        self.proc: Optional[subprocess.Popen] = None
        self._current_job_id: Optional[str] = None
        self._kill_flag = False
        self._state_lock = threading.Lock()   # guards proc/_current_job_id/_kill_flag/_cancelled_job_ids
        self.job_lock = threading.Lock()       # serializes job execution (one at a time)
        self._cancelled_job_ids: set = set()
        self._last_runner_activity_time = time.time()
        self.job_lock_wait_timeout_seconds = max(300, int(CONFIG.get("request_timeout_seconds", 300)))
        self._stderr_buffer: collections.deque = collections.deque(maxlen=1000)
        self._stderr_thread: Optional[threading.Thread] = None

    def touch_activity(self) -> None:
        self._last_runner_activity_time = time.time()

    def start(self, job_id: Optional[str] = None) -> None:
        """(Re)spawns the subprocess and blocks until it reports the model
        loaded (or failed to load). Raises RuntimeError on load failure."""
        with self._state_lock:
            env = dict(os.environ)
            if self.gpu_id is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
            self.proc = subprocess.Popen(
                [sys.executable, _RUNNER_SCRIPT_PATH],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
            self._kill_flag = False
            self._current_job_id = job_id
            proc = self.proc
            self._stderr_buffer = collections.deque(maxlen=1000)
            buffer = self._stderr_buffer

            def _drain_stderr(stderr_pipe, buf, prefix):
                try:
                    for line in stderr_pipe:
                        buf.append(line.rstrip())
                        logger.info(f"[{prefix}] %s", line.rstrip())
                except Exception:
                    pass

            prefix = f"runner-gpu{self.gpu_id}-stderr" if self.gpu_id is not None else "runner-stderr"
            self._stderr_thread = threading.Thread(
                target=_drain_stderr, args=(proc.stderr, buffer, prefix), daemon=True
            )
            self._stderr_thread.start()

        with self._state_lock:
            if (job_id and job_id in self._cancelled_job_ids) or self._kill_flag or self.proc is not proc:
                raise RunnerStartupCancelledError("runner startup cancelled")

        vram_cfg = CONFIG.get("vram_management", {})
        load_req = {
            "type": "load",
            "model_path": MODELS.current_local_path,
            "clip_model_path": MODELS.current_mmproj_path,
            "n_ctx": MODELS.n_ctx,
            "n_batch": MODELS.n_batch,
            "n_threads": MODELS.n_threads,
            "n_gpu_layers": MODELS.n_gpu_layers,
            "tensor_split": [1.0] if self.gpu_id is not None else MODELS.tensor_split,
            "split_mode": MODELS.split_mode,
            "flash_attn": MODELS.flash_attn,
            "force_cublas": getattr(MODELS, "force_cublas", True),
            "offload_kqv": getattr(MODELS, "offload_kqv", True),
            "use_mmap": getattr(MODELS, "use_mmap", True),
            "cache_type_k": getattr(MODELS, "cache_type_k", None),
            "cache_type_v": getattr(MODELS, "cache_type_v", None),
            "embedding": ENABLE_EMBEDDINGS,
            "enable_mtp": getattr(MODELS, "mtp_enabled", False),
            "mtp_enabled": getattr(MODELS, "mtp_enabled", False),
            # The startup probe's n_ctx can go stale by the time a per-job
            # runner actually allocates its own llama_context (VRAM
            # fragmentation, other processes claiming memory between probe
            # time and now). Let the runner itself retry at a smaller
            # n_ctx on load failure instead of treating the parent's
            # single cached value as gospel.
            "min_ctx": vram_cfg.get("min_n_ctx", 256),
            "oom_shrink_factor": vram_cfg.get("oom_shrink_factor", 0.75),
            "max_load_retries": vram_cfg.get("max_oom_retries", 4),
        }
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(load_req) + "\n")
            proc.stdin.flush()

            startup_timeout = max(
                60.0,
                float(CONFIG.get("request_timeout_seconds", 300)),
            )
            deadline = time.monotonic() + startup_timeout
            line = ""
            try:
                stdout_fd = proc.stdout.fileno()
                if not isinstance(stdout_fd, int):
                    raise TypeError("fileno() returned a non-integer")
            except (AttributeError, OSError, ValueError, TypeError):
                # Test doubles and unusual file-like wrappers may not expose
                # a selectable descriptor; retain their normal readline path.
                line = proc.stdout.readline()
            else:
                while time.monotonic() < deadline:
                    with self._state_lock:
                        if ((job_id and job_id in self._cancelled_job_ids)
                                or self._kill_flag or self.proc is not proc):
                            raise RunnerStartupCancelledError("runner startup cancelled")
                    remaining = max(0.0, deadline - time.monotonic())
                    ready, _, _ = select.select([proc.stdout], [], [], min(1.0, remaining))
                    if ready:
                        line = proc.stdout.readline()
                        break
            if not line and time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Runner subprocess did not report loaded within {startup_timeout:.0f}s")
        except Exception as e:
            with self._state_lock:
                if (job_id and job_id in self._cancelled_job_ids) or self._kill_flag or self.proc is not proc:
                    raise RunnerStartupCancelledError("runner startup cancelled") from e
            raise

        if not line:
            with self._state_lock:
                if (job_id and job_id in self._cancelled_job_ids) or self._kill_flag or self.proc is not proc:
                    raise RunnerStartupCancelledError("runner startup cancelled")
            # stderr is consumed by the dedicated drain thread; reading the
            # same pipe here can block or steal bytes from that thread.
            stderr_tail = "\n".join(list(self._stderr_buffer)[-20:])
            raise RuntimeError(f"Runner subprocess exited during model load. stderr: {stderr_tail}")
        try:
            event = json.loads(line)
        except Exception as e:
            with self._state_lock:
                if (job_id and job_id in self._cancelled_job_ids) or self._kill_flag or self.proc is not proc:
                    raise RunnerStartupCancelledError("runner startup cancelled") from e
            raise
        if event.get("type") == "load_error":
            raise RuntimeError(f"Runner subprocess failed to load model: {event.get('error')}")
        if event.get("type") != "loaded":
            raise RuntimeError(f"Runner subprocess sent unexpected startup event: {event}")
        actual_n_ctx = event.get("n_ctx")
        if actual_n_ctx and actual_n_ctx != MODELS.n_ctx:
            logger.warning(
                "Runner subprocess loaded with n_ctx=%d after shrinking from the cached "
                "n_ctx=%d; adopting the smaller value for future respawns.",
                actual_n_ctx, MODELS.n_ctx)
            MODELS.n_ctx = actual_n_ctx
        if "mtp_attached" in event:
            MODELS.mtp_enabled = bool(event["mtp_attached"])
        logger.info("Persistent runner subprocess loaded and ready (pid=%s, mtp_enabled=%s).", proc.pid, getattr(MODELS, "mtp_enabled", False))

    def _teardown(self, reason: str) -> None:
        """Hard-kill the current subprocess (SIGTERM then SIGKILL). Safe to
        call even if it's already dead. Does NOT touch job_lock -- callers
        that need to coordinate with an in-progress run_job() call do that
        separately (see force_reset(), which is safe to call even while
        another thread holds job_lock, and cancel_current_job())."""
        with self._state_lock:
            proc = self.proc
            self.proc = None
        if proc is None:
            return
        logger.warning("Killing runner subprocess (%s): pid=%s", reason, proc.pid)
        graceful_timeout = CONFIG.get("cancellation", {}).get("graceful_term_timeout_seconds", 2.0)
        try:
            # Terminate the child before closing its Python pipe wrappers.
            # A run_job reader or stderr-drain thread may currently own one
            # of those wrappers; closing it first can block teardown before
            # SIGTERM/SIGKILL is delivered, leaving the GPU child alive.
            proc.terminate()
            try:
                proc.wait(timeout=graceful_timeout)
            except subprocess.TimeoutExpired:
                logger.warning("Runner subprocess did not exit after SIGTERM; sending SIGKILL.")
                proc.kill()
                proc.wait(timeout=5)
        except Exception as e:
            logger.warning("Error while killing runner subprocess: %s", e)
        finally:
            for pipe in (proc.stdout, proc.stderr, proc.stdin):
                if pipe:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        self._hard_gpu_reset()

    @staticmethod
    def _hard_gpu_reset() -> None:
        """Scrub EVERYTHING GPU-related this process can reach, so a kill
        leaves zero residual CUDA/llama.cpp state behind (model weights,
        KV cache, compute buffers, allocator pools). The runner subprocess's
        death already releases its own CUDA context, but the parent can
        still be holding cached blocks from the startup probe, and CUDA
        IPC handles from the dead child need collecting too."""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                for device in range(torch.cuda.device_count()):
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                logger.info("Hard GPU reset: emptied caches and collected IPC "
                            "handles on %d CUDA device(s).", torch.cuda.device_count())
        except Exception as e:
            logger.warning("Hard GPU reset: PyTorch cache clear failed: %s", e)

        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass

        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                logger.info("VRAM after kill: %s", out.stdout.strip().replace("\n", " | "))
        except Exception:
            pass

    def cancel_current_job(self, job_id: str) -> bool:
        """Called from a different thread than the one running run_job().
        Kills the subprocess right away if it's currently working on
        job_id. If job_id isn't the current job -- e.g. it's still queued
        behind job_lock waiting for an earlier job to finish tearing down
        -- it's recorded in _cancelled_job_ids instead, so run_job() bails
        out for it the moment it's about to start rather than letting a
        job we were explicitly told to abandon run to completion anyway.
        Returns True if either action was taken (subprocess killed now, or
        the job was marked so it never runs)."""
        with self._state_lock:
            was_known = (
                self._current_job_id == job_id
                or job_id in self._cancelled_job_ids
            )
            self._cancelled_job_ids.add(job_id)
            if len(self._cancelled_job_ids) > 10000:
                self._cancelled_job_ids = set(list(self._cancelled_job_ids)[-2000:])
            is_current = self._current_job_id == job_id and self.proc is not None
            if is_current:
                self._kill_flag = True
        if is_current:
            self._teardown(reason=f"cancelled job {job_id}")
        return is_current or not was_known

    def force_reset(self, reason: str) -> None:
        """Unconditionally kills whatever subprocess exists and clears all
        per-job bookkeeping, regardless of which job_id (if any) currently
        "owns" it. This is the escape hatch for the two situations where
        the normal job_id-matching cancel path can't be trusted to reach
        whatever is actually stuck:

          1. /kill-all -- an explicit operator-issued reset.
          2. run_job()'s own job_lock-wait timeout below, when a previous
             job's teardown appears to be wedged (subprocess not dying
             even to SIGKILL/wait()) and every job after it has been
             silently queuing up behind job_lock with no way for a
             job_id-keyed cancel to ever reach it.

        Deliberately does not acquire job_lock -- it must be safe to call
        while another thread is blocked holding it (that's the whole
        point). Killing self.proc from here still reaches the same OS
        process that thread's run_job() call is reading from, so its
        `for raw_line in proc.stdout:` loop observes EOF and that thread
        exits its own with-job_lock block on its own shortly after."""
        with self._state_lock:
            self._kill_flag = True
            self._current_job_id = None
            self._cancelled_job_ids.clear()
        self._teardown(reason=reason)

    def run_job(self, job_id: str, job_dict: dict, on_token=None) -> dict:
        """Runs exactly one job on the persistent subprocess, blocking until
        it completes, errors, or is cancelled. If the subprocess isn't
        currently alive (first call, or a previous cancel killed it), it is
        (re)spawned first -- this is the only point where job latency can
        include a model-load cost, and only for the job immediately
        following a cancellation.

        Returns {"result": {...}} or {"error": "..."}. Streaming jobs also
        invoke on_token(delta, finish_reason) as tokens arrive.
        """
        # Fast path: don't even wait for job_lock if this job was already
        # cancelled before its turn came up.
        with self._state_lock:
            if job_id in self._cancelled_job_ids:
                self._cancelled_job_ids.discard(job_id)
                return {"error": "cancelled: job was cancelled before it started running here"}

        # Loop-acquire job_lock while verifying process liveness & activity.
        # This prevents network reconnect delays or long generations (e.g. 70k prompt tokens)
        # from prematurely force-resetting a healthy runner process.
        start_wait = time.time()
        timeout = self.job_lock_wait_timeout_seconds
        acquired = False
        while time.time() - start_wait < timeout:
            if self.job_lock.acquire(timeout=2.0):
                acquired = True
                break
            with self._state_lock:
                runner_alive = self.proc is not None and self.proc.poll() is None
                activity_age = time.time() - self._last_runner_activity_time
            if runner_alive and activity_age < 60.0:
                # Runner is alive and actively producing output for current job; keep waiting.
                continue

        if not acquired:
            logger.error(
                "Timed out after %ss waiting for job_lock to run job %s (activity age=%.1fs); "
                "forcing a reset.", timeout, job_id, time.time() - self._last_runner_activity_time)
            self.force_reset(reason=f"job_lock acquisition timed out (blocked job {job_id})")
            return {"error": "inference_error: runner was stuck and has been force-reset; please retry"}

        try:
            with self._state_lock:
                if job_id in self._cancelled_job_ids:
                    self._cancelled_job_ids.discard(job_id)
                    return {"error": "cancelled: job was cancelled before it started running here"}
                need_start = self.proc is None
            if need_start:
                try:
                    self.start(job_id=job_id)
                except Exception as e:
                    with self._state_lock:
                        was_cancelled = (
                            isinstance(e, RunnerStartupCancelledError)
                            or (job_id is not None and job_id in self._cancelled_job_ids)
                            or self._kill_flag
                            or "runner startup cancelled" in str(e)
                        )
                        if job_id:
                            self._cancelled_job_ids.discard(job_id)
                    # start() may have spawned a subprocess that then failed
                    # to load the model or was cancelled. It is
                    # still referenced by self.proc, so unless we tear it
                    # down here every later job sees `self.proc is not None`,
                    # skips respawn, writes to the dead pipe and fails with
                    # "Broken pipe" forever -- the exact failure cascade seen
                    # when a large-context request blew the runner's model
                    # load. Tear it down so the next job respawns fresh.
                    self._teardown(reason=f"model load {'cancelled' if was_cancelled else 'failed'} ({e})")
                    if was_cancelled:
                        return {"error": "cancelled: job was cancelled during model load"}
                    return {"error": f"model_load_failed: {e}"}

            with self._state_lock:
                # Re-check immediately before we commit to running this
                # job: a cancel for job_id may have arrived after the
                # first check above (line ~1201, before self.start()) but
                # before this point -- e.g. while self.start() was
                # spawning/loading the subprocess, or simply in the
                # scheduling gap between acquiring job_lock and getting
                # here. Until _current_job_id is actually set to job_id,
                # cancel_current_job() has no live subprocess to kill for
                # this job and can only record it in _cancelled_job_ids;
                # without this second check that recorded cancellation
                # would never be consulted again and the job would be
                # dispatched anyway. This closes that window.
                if job_id in self._cancelled_job_ids:
                    self._cancelled_job_ids.discard(job_id)
                    return {"error": "cancelled: job was cancelled before it started running here"}
                self._current_job_id = job_id
                self._kill_flag = False
                proc = self.proc

            if proc is None:
                return {"error": "model_load_failed: runner process unavailable"}

            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps({"type": "job", "job_id": job_id, "job": job_dict}) + "\n")
                proc.stdin.flush()
            except Exception as e:
                with self._state_lock:
                    was_killed = self._kill_flag
                if was_killed:
                    return {"error": "cancelled: job was cancelled (client disconnected or request timed out)"}
                # A write failure (typically BrokenPipeError) means the
                # runner subprocess is dead or wedged. Leave self.proc set
                # and every subsequent job will re-hit this exact broken
                # pipe instead of ever respawning. Tear it down so the next
                # job gets a fresh runner.
                logger.error(
                    "Failed to send job %s to runner subprocess (pid=%s): %s; "
                    "tearing down so the next job respawns it.",
                    job_id, getattr(proc, "pid", "?"), e)
                self._teardown(reason=f"failed to send job {job_id} (pipe broken)")
                return {"error": f"inference_error: failed to send job to runner: {e}"}

            result: Optional[dict] = None
            error: Optional[str] = None
            try:
                for raw_line in proc.stdout:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    self.touch_activity()
                    event = json.loads(raw_line)
                    etype = event.get("type")
                    if etype == "token" and on_token is not None:
                        on_token(event.get("delta", "") or "", event.get("finish_reason"), event.get("tool_calls"))
                    elif etype == "done":
                        result = event.get("result", {})
                        break
                    elif etype == "error":
                        error = event.get("error")
                        break
                else:
                    # EOF without a done/error event -- either we killed it
                    # (cancellation) or it crashed unexpectedly.
                    pass
            except Exception as e:
                error = f"lost connection to runner subprocess: {e}"
            finally:
                with self._state_lock:
                    self._current_job_id = None
                    was_killed = self._kill_flag

            if was_killed:
                return {"error": "cancelled: job was cancelled (client disconnected or request timed out)"}

            if result is not None:
                return {"result": result}
            if error is not None:
                return {"error": _coerce_worker_error(error)}

            # Subprocess died without reporting anything and we didn't kill
            # it ourselves -- treat as a crash, tear down so the next job
            # gets a fresh (working) process instead of reusing a dead pipe.
            exit_code = proc.poll()
            if exit_code is None:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                    exit_code = proc.returncode
                except Exception:
                    pass

            signal_name = ""
            if exit_code is not None and exit_code < 0:
                import signal
                try:
                    signal_name = signal.Signals(-exit_code).name
                except Exception:
                    signal_name = f"SIG{-exit_code}"

            gpu_stats = aggregate_gpu_stats()
            err_output = "\n".join(self._stderr_buffer)
            logger.error(
                "\nRunner crashed.\n\nWorker: %s\nPID: %s\nExit code: %s\nSignal: %s\nCurrent model: %s\nCurrent request: %s\nGPU: %.2f/%.2f GB used\nRuntime: %.2fs\nPeak memory: N/A\nstderr:\n%s\nstdout:\n\nPython traceback:\nRestart scheduled: yes",
                CONFIG["worker_id"], proc.pid, exit_code, signal_name, MODELS.target_model_id, job_id,
                gpu_stats["used_mb"] / 1024, gpu_stats["total_mb"] / 1024,
                0.0, err_output
            )
            self._teardown(reason="crashed")

            # llama.cpp's CUDA OOM is a NATIVE abort (ggml_abort) -- it kills
            # the subprocess outright, so the runner's Python-level OOM-shrink
            # retry loop never gets a chance to run. Detect the signature in
            # the drained stderr and recover here: shrink n_ctx and reload the
            # runner at the smaller context so the worker stays up and serves
            # subsequent requests, instead of just erroring on every job.
            if _stderr_has_cuda_oom(err_output):
                vram_cfg = CONFIG.get("vram_management", {})
                shrink = vram_cfg.get("oom_shrink_factor", 0.75)
                min_ctx = vram_cfg.get("min_n_ctx", 256)
                old_ctx = MODELS.n_ctx
                if old_ctx:
                    new_ctx = max(min_ctx, int(old_ctx * shrink))
                    MODELS.n_ctx = new_ctx
                    logger.error(
                        "CUDA OOM crash detected; shrinking n_ctx %d -> %d and reloading "
                        "so the worker keeps serving at a smaller context.",
                        old_ctx, new_ctx)
                else:
                    new_ctx = None
                    logger.error("CUDA OOM crash detected; n_ctx unknown, reloading.")
                try:
                    self.start()
                    reloaded = True
                except Exception as reload_exc:
                    reloaded = False
                    logger.error(
                        "Reload after OOM shrink failed: %s\n%s",
                        reload_exc, traceback.format_exc())
                    self._teardown(reason="reload after OOM shrink failed")
                shrink_msg = (
                    f" (worker auto-shrunk n_ctx {old_ctx} -> {new_ctx} and reloaded)"
                    if reloaded and new_ctx else
                    " (worker attempted to shrink n_ctx and reload)"
                    if reloaded else
                    " (worker's shrink-and-reload also failed)"
                )
                return {
                    "error": f"cuda_out_of_memory: the model ran out of GPU memory for "
                             f"this request{shrink_msg}"
                }
            return {"error": "inference_error: runner process crashed unexpectedly"}
        finally:
            self.job_lock.release()


class MultiJobLock:
    """Admission lock covering every runner in a multi-GPU pool.

    Pool-level embedding jobs hold this lock while their individual runner
    jobs execute. Reloads use the same lock before tearing down the pool.
    """

    def __init__(self, locks=None):
        # Individual runner locks remain owned by PersistentRunner. This
        # separate gate coordinates whole-pool operations such as reloads.
        self._lock = threading.Lock()

    def acquire(self, timeout=None) -> bool:
        if timeout is None:
            return self._lock.acquire()
        return self._lock.acquire(timeout=timeout)

    def release(self) -> None:
        self._lock.release()


class DualGpuEmbeddingPool:
    """Manages parallel embedding runners across multiple GPUs (GPU 0 & GPU 1).
    Used when ENABLE_EMBEDDINGS=1 and GPU_COUNT >= 2."""

    def __init__(self, gpu_count: int = 2):
        self.gpu_count = max(1, gpu_count)
        self.runners = [PersistentRunner(gpu_id=i) for i in range(self.gpu_count)]
        self.job_lock = MultiJobLock([r.job_lock for r in self.runners])

    def start(self) -> None:
        def _start_runner(r: PersistentRunner):
            r.start()

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.gpu_count) as executor:
            futures = [executor.submit(_start_runner, r) for r in self.runners]
            for f in concurrent.futures.as_completed(futures):
                f.result()

    def run_job(self, job_id: str, job_dict: dict, on_token=None) -> dict:
        acquired = self.job_lock.acquire(timeout=None)
        if not acquired:
            return {"error": "inference_error: embedding pool is unavailable"}
        try:
            return self._run_job_unlocked(job_id, job_dict, on_token=on_token)
        finally:
            self.job_lock.release()

    def _run_job_unlocked(self, job_id: str, job_dict: dict, on_token=None) -> dict:
        if job_dict.get("kind") != "embeddings":
            return self.runners[0].run_job(job_id, job_dict, on_token=on_token)

        raw_inputs = job_dict.get("input") or []
        inputs = [raw_inputs] if isinstance(raw_inputs, str) else list(raw_inputs)
        N = len(inputs)

        if N == 0:
            return {"result": {"embeddings": [], "usage": {"prompt_tokens": 0, "total_tokens": 0}}}

        if N == 1 or self.gpu_count == 1:
            return self.runners[0].run_job(job_id, job_dict, on_token=on_token)

        # Partition inputs across active GPU runners
        partitions = [[] for _ in range(self.gpu_count)]
        for i, inp in enumerate(inputs):
            partitions[i % self.gpu_count].append(inp)

        def _run_part(runner_idx: int, part_inputs: list):
            if not part_inputs:
                return {"result": {"embeddings": [], "usage": {"prompt_tokens": 0}}}
            part_dict = {**job_dict, "input": part_inputs}
            part_job_id = f"{job_id}-gpu{runner_idx}"
            return self.runners[runner_idx].run_job(part_job_id, part_dict, on_token=on_token)

        # Hold pool admission while every partition is active. This makes
        # reload_model mutually exclusive with the complete embedding job,
        # rather than only with whichever individual runner it happens to
        # acquire first.
        outcomes = [None] * self.gpu_count
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.gpu_count) as executor:
            futures = {
                executor.submit(_run_part, i, partitions[i]): i
                for i in range(self.gpu_count)
                if partitions[i]
            }
            for f in concurrent.futures.as_completed(futures):
                idx = futures[f]
                try:
                    outcomes[idx] = f.result()
                except Exception as exc:
                    # Stop sibling partitions before returning. A native
                    # runner failure must not leave another GPU processing a
                    # request whose result is already unusable.
                    for sibling_idx, sibling_inputs in enumerate(partitions):
                        if sibling_inputs:
                            self.runners[sibling_idx].cancel_current_job(
                                f"{job_id}-gpu{sibling_idx}")
                    return {
                        "error": f"inference_error: dual-gpu partition {idx} failed: {exc}"
                    }
                if isinstance(outcomes[idx], dict) and "error" in outcomes[idx]:
                    for sibling_idx, sibling_inputs in enumerate(partitions):
                        if sibling_inputs and sibling_idx != idx:
                            self.runners[sibling_idx].cancel_current_job(
                                f"{job_id}-gpu{sibling_idx}")

        for outcome in outcomes:
            if outcome and "error" in outcome:
                return outcome

        for i in range(self.gpu_count):
            if partitions[i]:
                outcome = outcomes[i]
                if not outcome:
                    return {"error": f"inference_error: dual-gpu partition {i} returned no outcome"}
                res = outcome.get("result")
                if not isinstance(res, dict) or "embeddings" not in res or not isinstance(res["embeddings"], list):
                    return {"error": f"inference_error: dual-gpu partition {i} returned invalid embeddings shape"}
                if len(res["embeddings"]) != len(partitions[i]):
                    return {
                        "error": f"inference_error: dual-gpu partition {i} returned {len(res['embeddings'])} "
                                 f"vectors for {len(partitions[i])} inputs"
                    }

        part_vectors = [outcomes[i]["result"]["embeddings"] if partitions[i] else [] for i in range(self.gpu_count)]
        part_pointers = [0] * self.gpu_count

        combined_vectors = []
        total_prompt_tokens = 0

        for outcome in outcomes:
            if outcome:
                usage = outcome.get("result", {}).get("usage", {})
                total_prompt_tokens += usage.get("prompt_tokens", usage.get("total_tokens", 0))

        for i in range(N):
            part_idx = i % self.gpu_count
            vec = part_vectors[part_idx][part_pointers[part_idx]]
            part_pointers[part_idx] += 1
            combined_vectors.append(vec)

        return {
            "result": {
                "embeddings": combined_vectors,
                "usage": {
                    "prompt_tokens": total_prompt_tokens,
                    "total_tokens": total_prompt_tokens,
                },
            }
        }

    def cancel_current_job(self, job_id: str) -> bool:
        cancelled = False
        for r in self.runners:
            cancelled = r.cancel_current_job(job_id) or cancelled
            for suffix in range(self.gpu_count):
                cancelled = r.cancel_current_job(f"{job_id}-gpu{suffix}") or cancelled
        return cancelled

    def force_reset(self, reason: str = "force_reset") -> None:
        for r in self.runners:
            r.force_reset(reason)


if ENABLE_EMBEDDINGS and GPU_COUNT >= 2:
    RUNNER = DualGpuEmbeddingPool(gpu_count=min(GPU_COUNT, 2))
else:
    RUNNER = PersistentRunner()


def cancel_job(job_id: str) -> bool:
    """Entrypoint used by the WS/long-poll message handler when the proxy
    signals that a job's result is no longer wanted (client disconnected,
    or the proxy's request_timeout_seconds elapsed). Hard-kills the
    persistent runner subprocess immediately if it is currently working on
    job_id; otherwise (e.g. job_id is still queued behind job_lock waiting
    for an earlier job to finish tearing down) it's recorded so run_job()
    refuses to start it at all once its turn comes up. The subprocess is
    respawned (paying one model-load) lazily on the next job that actually
    runs."""
    found = RUNNER.cancel_current_job(job_id)
    if found:
        logger.info("Cancelled job %s on request from proxy (subprocess killed "
                     "if it was the one currently running).", job_id)
    return found



async def disk_monitor_loop():
    """Periodically evicts LRU cached models (other than the currently
    loaded one's backing file) if free space drops below the configured
    minimum."""
    disk_cfg = CONFIG.get("disk_management", {})
    if not disk_cfg.get("enabled", True):
        return
    interval = disk_cfg.get("monitor_interval_seconds", 30)
    min_free_bytes = int(disk_cfg.get("min_free_space_gb", 5) * (1024 ** 3))
    loop = asyncio.get_event_loop()

    def _check_and_evict() -> None:
        free = MODELS.disk_cache.free_space_bytes(MODELS.cache_dir)
        if free < min_free_bytes:
            protect = {MODELS.current_local_path} if MODELS.current_local_path else set()
            logger.info("Disk monitor: %.2f GB free < %.2f GB minimum; evicting LRU cached models.",
                        free / (1024 ** 3), min_free_bytes / (1024 ** 3))
            MODELS.disk_cache.ensure_space_for(min_free_bytes, protect_paths=protect)

    while True:
        await asyncio.sleep(interval)
        try:
            # free_space_bytes() alone is normally a cheap syscall, but
            # ensure_space_for() can synchronously os.remove() multi-GB
            # cached model files and rewrite cache metadata under a lock.
            # Both are pushed to the executor so a slow/networked disk
            # can never stall the event loop that also owns the worker's
            # WebSocket connection (a stall here reads as a missed
            # ping/pong and kills the connection with "keepalive ping
            # timeout", exactly like the earlier nvidia-smi issue).
            await loop.run_in_executor(None, _check_and_evict)
        except Exception as e:
            logger.warning("Disk monitor loop error: %s", e)

# --------------------------------------------------------------------------- #
# Step 7: inference execution
#
# Both run_inference() and run_inference_streaming() delegate to the single
# persistent RUNNER (a long-lived subprocess) instead of calling a Llama
# object in-process. This is what enables hard cancellation: cancel_job()
# (defined above, next to PersistentRunner) can kill that subprocess at any
# point during execution, immediately freeing the GPU instead of letting an
# orphaned generation run to completion and block every job queued behind
# it.
# --------------------------------------------------------------------------- #


def build_chat_prompt_messages(messages: list) -> list:
    # `content` is passed through as-is (string OR a list of OpenAI-style
    # content blocks, e.g. [{"type": "text", ...}, {"type": "image_url",
    # "image_url": {"url": "data:image/..."}}]). This function only
    # normalizes role/content presence; it does not need to understand
    # multimodal content itself -- llama-cpp-python's chat handler is
    # responsible for that, and only actually uses the image blocks if the
    # loaded model + chat_format support vision (e.g. llava/qwen-vl style
    # GGUFs with a --clip_model_path/mmproj file). A text-only model will
    # typically just ignore or error on image blocks, same as any other
    # OpenAI-compatible server given a model that doesn't support vision.
    ret = []
    for m in messages:
        msg = {"role": m.get("role", "user")}
        if "content" in m:
            msg["content"] = m["content"]
        if "tool_calls" in m:
            msg["tool_calls"] = m["tool_calls"]
        if "tool_call_id" in m:
            msg["tool_call_id"] = m["tool_call_id"]
        if "name" in m:
            msg["name"] = m["name"]
        ret.append(msg)
    return ret


def build_gen_kwargs(payload: dict) -> dict:
    params = payload.get("params", {})
    defaults = CONFIG.get("default_generation", {})
    # max_tokens: None here means UNLIMITED, not "use some fallback
    # number". The proxy's normalize_generation_params() already resolved
    # whichever of max_tokens/max_completion_tokens/max_new_tokens/
    # max_output_tokens the client sent down to a single canonical
    # "max_tokens" (or None if the client wants unlimited generation), so
    # this worker just needs to forward it -- it must NOT invent its own
    # default of 512 here, or every "unlimited" request would silently get
    # capped again at the worker. default_generation.max_tokens in this
    # worker's own config file is only consulted as a last resort, for the
    # rare case a payload arrives with no "params" object at all (e.g.
    # driven directly rather than via the proxy); it also defaults to None
    # (unlimited) unless the operator sets it explicitly in
    # inference_server_config.json.
    gen_kwargs = dict(
        temperature=params.get("temperature", defaults.get("temperature", 0.8)),
        top_p=params.get("top_p", defaults.get("top_p", 0.95)),
        max_tokens=params.get("max_tokens", defaults.get("max_tokens")),
        stop=params.get("stop"),
        presence_penalty=params.get("presence_penalty", 0.0),
        frequency_penalty=params.get("frequency_penalty", 0.0),
        reasoning_effort=params.get("reasoning_effort", "none"),
        enable_thinking=params.get("enable_thinking", False),
    )
    if params.get("seed") is not None:
        gen_kwargs["seed"] = params["seed"]
    if params.get("tools") is not None:
        gen_kwargs["tools"] = params["tools"]
    if params.get("tool_choice") is not None:
        gen_kwargs["tool_choice"] = params["tool_choice"]
    if params.get("parallel_tool_calls") is not None:
        gen_kwargs["parallel_tool_calls"] = params["parallel_tool_calls"]
    return gen_kwargs


def _build_runner_job_dict(payload: dict, gen_kwargs: dict) -> dict:
    """Flattens payload + gen_kwargs into the shape inference_runner_proc.py
    expects for its "job" field (see that script's docstring).

    Note: gen_kwargs (temperature/top_p/max_tokens/...) is only meaningful
    for chat/completion jobs -- it's still merged in unconditionally for
    embeddings jobs for simplicity, but inference_runner_proc.py's
    run_embeddings_job() ignores all of it and only reads job["input"]."""
    job = {
        "kind": payload["kind"],
        "stream": bool(payload.get("stream", False)),
        **gen_kwargs,
    }
    if "conversation_id" in payload:
        job["conversation_id"] = payload["conversation_id"]
    elif "session_id" in payload:
        job["conversation_id"] = payload["session_id"]
    elif "user" in payload:
        job["user"] = payload["user"]
    if "model" in payload:
        job["model"] = payload["model"]

    if payload["kind"] == "chat":
        job["messages"] = build_chat_prompt_messages(payload["messages"])
    elif payload["kind"] == "embeddings":
        job["input"] = payload["input"]
    else:
        job["prompt"] = payload["prompt"]
    return job


def _coerce_worker_error(e: Exception) -> str:
    """Turn an exception into a single-prefix worker error string.

    Errors raised by the runner subprocess are already normalized (they
    come back through run_job()'s outcome as e.g. "inference_error: ...",
    "context_length_exceeded: ...", "cuda_out_of_memory: ..."). Wrapping
    them again here produced "inference_error: inference_error: ...".
    Only prefix with "inference_error:" when the message doesn't already
    carry a recognized error code.
    """
    message = str(e)
    if any(message.startswith(code) for code in (
        "inference_error:", "context_length_exceeded:", "cuda_out_of_memory:",
        "cancelled:", "model_not_available:", "model_load_failed:",
        "runner_stuck:", "timeout:",
    )):
        return message
    return f"inference_error: {message}"


def _attach_runner_stderr_tail(error: str, job_id: str) -> str:
    """Append the tail of the runner subprocess's stderr to an error string.

    The runner normalizes exceptions down to a single line
    (inference_runner_proc.py::_normalize_runner_error) and swallows the
    traceback, which makes diagnosing a runner-side crash (e.g. a
    TypeError on a streamed content list) hard from the client side. The
    runner's stderr still carries the full traceback -- it's drained into
    PersistentRunner._stderr_buffer -- so include its last few lines here.
    """
    if error.startswith(("inference_error:", "cuda_out_of_memory:", "runner_stuck:")):
        try:
            tail = list(RUNNER._stderr_buffer)[-8:]
        except Exception:
            tail = []
        if tail:
            return f"{error} [runner stderr tail: {' | '.join(line.strip() for line in tail)}]"
    return error


def run_inference(payload: dict, job_id: str) -> dict:
    """Non-streaming path: blocking, called via run_in_executor. Runs on the
    persistent runner subprocess, which can be hard-killed by cancel_job()
    if a cancel arrives (client disconnected / job timed out on the proxy)
    before it finishes."""
    requested_model = str(payload.get("model", MODELS.target_model_id))
    allowed_models = {MODELS.target_model_id, MODELS.target_repo, MODELS.file_name}
    if requested_model not in allowed_models:
        return {"error": f"model_not_available: this worker only serves '{MODELS.target_model_id}' "
                          f"(requested '{requested_model}')"}

    gen_kwargs = build_gen_kwargs(payload)
    job_dict = _build_runner_job_dict(payload, gen_kwargs)

    logger.info(
        "Job %s (%s, stream=%s, tools=%s, reasoning_effort=%s, enable_thinking=%s, max_tokens=%s, temp=%s, top_p=%s) starting for '%s'",
        job_id,
        payload.get("kind"),
        payload.get("stream"),
        bool(gen_kwargs.get("tools")),
        gen_kwargs.get("reasoning_effort", "unspecified"),
        gen_kwargs.get("enable_thinking", "default"),
        gen_kwargs.get("max_tokens", "unlimited"),
        gen_kwargs.get("temperature", 0.8),
        gen_kwargs.get("top_p", 0.95),
        requested_model,
    )

    MODELS.status = "busy"
    start = time.time()
    try:
        outcome = RUNNER.run_job(job_id, job_dict)
        if "error" in outcome:
            if not outcome["error"].startswith("cancelled:"):
                logger.error("Job %s failed: %s", job_id, outcome["error"])
            return {"error": _attach_runner_stderr_tail(outcome["error"], job_id)}

        result = outcome["result"]
        elapsed = time.time() - start
        usage = result.get("usage", {})
        logger.info("Job %s for '%s' completed in %.2fs (completion_tokens=%s).",
                    job_id, requested_model, elapsed, usage.get("completion_tokens"))
        return {"result": result}
    except Exception as e:
        logger.error("Unexpected error running job %s: %s\n%s", job_id, e, traceback.format_exc())
        return {"error": _coerce_worker_error(e)}
    finally:
        MODELS.status = "idle"


def run_inference_streaming(payload: dict, job_id: str, on_token) -> dict:
    """Token-by-token streaming path (blocking; run in a background thread).
    Calls on_token(delta_text, finish_reason) as tokens are produced by the
    persistent runner subprocess. If the job is cancelled mid-stream, that
    subprocess is killed and this function raises so the caller can surface
    an error to the (still-connected, if any) SSE consumer; if nobody is
    listening anymore that's fine too -- the point of killing is to free
    the GPU immediately regardless of who's still watching.

    Returns the runner's final "result" dict. For an ordinary token-by-
    token job this is just {"usage": {...}} (the tokens themselves already
    went out via on_token as they arrived) -- but when tool calling was
    requested, the runner internally collapses generation into a single
    non-streaming pass (see inference_runner_proc.py's TOOL CALLING
    section) and on_token is never actually called; the whole normalized
    {"text"/"content", "tool_calls", "finish_reason", "usage"} result only
    ever comes back through this return value. Callers that only care
    about plain streamed text can ignore the return value; process_stream_job
    below uses it to still deliver tool_calls correctly even though the
    client's request asked for stream=True."""
    if payload.get("kind") == "embeddings":
        # Defensive only -- the proxy never submits embeddings jobs with
        # stream=True (there's no token-by-token output for a single
        # embedding vector call), so this path should be unreachable in
        # practice. Guarding it explicitly turns a would-be confusing
        # KeyError (job_dict has no "prompt"/"messages") into a clear error.
        raise RuntimeError("embeddings jobs do not support streaming")
    requested_model = str(payload.get("model", MODELS.target_model_id))
    allowed_models = {MODELS.target_model_id, MODELS.target_repo, MODELS.file_name}
    if requested_model not in allowed_models:
        raise RuntimeError(f"model_not_available: this worker only serves '{MODELS.target_model_id}'")
    if MODELS.current_local_path is None or MODELS.n_ctx is None:
        raise RuntimeError("model_load_failed: model is not loaded")

    gen_kwargs = build_gen_kwargs(payload)
    job_dict = _build_runner_job_dict(payload, gen_kwargs)

    MODELS.status = "busy"
    start = time.time()
    token_count = 0

    def _on_token(delta: str, finish_reason: Optional[str], tool_calls: Optional[list] = None) -> None:
        nonlocal token_count
        if delta:
            token_count += 1
        on_token(delta, finish_reason, tool_calls)

    try:
        outcome = RUNNER.run_job(job_id, job_dict, on_token=_on_token)
        if "error" in outcome:
            raise RuntimeError(_attach_runner_stderr_tail(outcome["error"], job_id))

        logger.info("Streaming job %s for '%s' completed in %.2fs (~%d tokens).",
                    job_id, requested_model, time.time() - start, token_count)
        return outcome.get("result", {})
    finally:
        MODELS.status = "idle"


# --------------------------------------------------------------------------- #
# Step 8: transport layer -- WebSocket primary, long-poll fallback
# --------------------------------------------------------------------------- #



class ProxyClient:
    def __init__(self, config: dict, target_model_id: str, target_repo: str, file_name: str, mmproj_file: Optional[str] = None):
        self.config = config
        self.target_model_id = target_model_id
        self.target_repo = target_repo
        self.file_name = file_name
        self.mmproj_file = mmproj_file
        self.proxy_url = config["proxy_url"].rstrip("/")
        self.ws_url = self.proxy_url.replace("http://", "ws://").replace("https://", "wss://")             + config["transport"]["ws_path"]
        self.worker_id = config["worker_id"]
        self.secret = config["worker_shared_secret"]
        self.seen_job_ids: dict = {}
        self.ws_failures = 0
        self.loop = asyncio.get_event_loop()
        # Dedicated single-thread executor for aggregate_gpu_stats(), kept
        # separate from the default run_in_executor(None, ...) pool used by
        # job execution (run_inference / process_job). Sharing one pool
        # meant a heartbeat's nvidia-smi call could queue up behind (or
        # alongside) job-execution work, delaying heartbeat frames right
        # when a job is busy -- the opposite of what a keepalive is for.
        self._gpu_stats_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gpu-stats")
        # job_id -> asyncio.Task for every job currently being handled on
        # the active WS connection (streaming or not). Tracked so that an
        # incoming "cancel" frame can also cancel the *task* awaiting the
        # result, not just the underlying subprocess -- and so a dropped
        # connection can clean up cleanly instead of leaking task refs
        # across reconnects.
        self.active_job_tasks: Dict[str, asyncio.Task] = {}
        self._reload_seq = 0
        self._reload_lock = threading.Lock()

    async def _ws_send(self, ws, payload: dict) -> None:
        """The only way any code in this class should write to `ws`. Takes
        self._send_lock so that concurrent writers can never interleave frames."""
        async with self._send_lock:
            try:
                await ws.send(json.dumps(payload))
            except Exception as e:
                # If target socket failed, attempt sending over current reconnected socket if present
                cur_ws = getattr(self, "current_ws", None)
                if cur_ws is not None and cur_ws != ws:
                    try:
                        await cur_ws.send(json.dumps(payload))
                        return
                    except Exception:
                        pass
                raise

    def _sign(self) -> Dict[str, str]:
        ts = str(time.time())
        sig = hmac.new(self.secret.encode(), f"{self.worker_id}:{ts}".encode(),
                        hashlib.sha256).hexdigest()
        return {"worker_id": self.worker_id, "timestamp": ts, "signature": sig}

    def _worker_model_payload(self) -> dict:
        # The proxy routes purely by "is this model id a key in
        # worker.models" -- it doesn't currently read capability flags out
        # of this metadata dict for routing decisions. "supports_embeddings"
        # and "supports_vision" are included for dashboard/operator visibility.
        return {
            "repo": self.target_repo,
            "file": self.file_name,
            "mmproj_file": self.mmproj_file,
            "supports_vision": bool(getattr(MODELS, "current_mmproj_path", None)),
            "supports_embeddings": ENABLE_EMBEDDINGS,
            "supports_mtp": bool(getattr(MODELS, "supports_mtp", False)),
            "mtp_enabled": bool(getattr(MODELS, "mtp_enabled", False)),
        }

    async def _heartbeat_payload(self) -> dict:
        # aggregate_gpu_stats() shells out to nvidia-smi via a *blocking*
        # subprocess.run() call (with its own 10s timeout, and real-world
        # latency spikes under GPU load). Calling it directly from a
        # coroutine would stall the single-threaded event loop that also
        # owns this worker's WebSocket connection -- while stalled, the
        # `websockets` library can't process incoming pong frames / service
        # its own ping/pong bookkeeping, so a slow nvidia-smi call during a
        # busy generation can silently blow through ping_timeout and get
        # the connection killed with "keepalive ping timeout", right when
        # a job is in flight. Always run it in the executor instead --
        # specifically the dedicated single-thread self._gpu_stats_executor
        # (not the shared default pool), so this call can never queue up
        # behind job-execution work on the default executor (see the
        # comment where that executor is created in __init__).
        gpu_stats = await self.loop.run_in_executor(self._gpu_stats_executor, aggregate_gpu_stats)
        return {
            "type": "heartbeat",
            "worker_id": self.worker_id,
            "timestamp": str(time.time()),
            "gpu_stats": gpu_stats,
            "current_model": self.target_model_id,
            "status": MODELS.status,
            # Loaded context size, shown on the proxy dashboard. None until
            # load_startup_model() has resolved it.
            "n_ctx": MODELS.n_ctx,
        }

    def _check_and_mark_duplicate(self, job_id: str) -> bool:
        if job_id in self.seen_job_ids:
            logger.info("Duplicate delivery of job %s ignored.", job_id)
            return True
        self.seen_job_ids[job_id] = True
        if len(self.seen_job_ids) > 10000:
            for k in list(self.seen_job_ids.keys())[:-2000]:
                del self.seen_job_ids[k]
        return False

    async def process_job(self, job_id: str, payload: dict) -> dict:
        if self._check_and_mark_duplicate(job_id):
            return {"job_id": job_id, "duplicate": True}
        result = await self.loop.run_in_executor(None, run_inference, payload, job_id)
        return {"job_id": job_id, **result}

    async def _run_and_send_job(self, ws, job_id: str, payload: dict) -> None:
        """Wrapper used to run a non-streaming job as its own asyncio task
        (see run_websocket_forever) instead of being awaited inline in the
        WS receive loop. Sends the result itself once process_job resolves.
        Swallows send failures (e.g. the connection dropped while the job
        was running) since there's nothing useful left to do with a result
        nobody can receive -- the proxy's own watchdog/reconnect handling
        takes it from there."""
        try:
            result = await self.process_job(job_id, payload)
            await self._ws_send(ws, {"type": "result", **result})
        except Exception as e:
            logger.warning("Could not deliver result for job %s: %s", job_id, e)

    async def process_stream_job(self, ws, job_id: str, payload: dict) -> None:
        if self._check_and_mark_duplicate(job_id):
            await self._ws_send(ws, {
                "type": "stream_done", "job_id": job_id, "result": {"duplicate": True},
            })
            return

        queue: "asyncio.Queue" = asyncio.Queue()
        loop = self.loop
        stall_timeout = self.config["transport"].get("stream_token_stall_timeout_seconds", 120)

        def on_token(delta: str, finish_reason: Optional[str], tool_calls: Optional[list] = None) -> None:
            item = {"delta": delta, "finish_reason": finish_reason}
            if tool_calls is not None:
                item["tool_calls"] = tool_calls
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def worker_thread() -> None:
            try:
                final_result = run_inference_streaming(payload, job_id, on_token)
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"__done__": True, "final_result": final_result})
            except RuntimeError as e:
                if is_cuda_oom_error(e):
                    recover_from_oom(self.target_model_id, e)
                    err = "cuda_out_of_memory: the model ran out of GPU memory for this request"
                elif str(e).startswith("cancelled:"):
                    err = str(e)
                elif "context_length_exceeded:" in str(e):
                    err = str(e)
                    logger.info("Job %s: %s", job_id, err)
                else:
                    logger.error("Runtime error during streaming inference: %s\n%s",
                                  e, traceback.format_exc())
                    err = _coerce_worker_error(e)
                loop.call_soon_threadsafe(queue.put_nowait, {"__error__": err})
            except Exception as e:
                logger.error("Unexpected error during streaming inference: %s\n%s",
                              e, traceback.format_exc())
                loop.call_soon_threadsafe(queue.put_nowait, {"__error__": _coerce_worker_error(e)})

        threading.Thread(target=worker_thread, daemon=True).start()

        completion_tokens = 0
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=stall_timeout)
                except asyncio.TimeoutError:
                    # No token, done, or error event for stall_timeout
                    # seconds -- the runner subprocess is wedged (or its
                    # pipe is). Don't wait forever on a queue nothing will
                    # ever fill: hard-kill the subprocess ourselves (same
                    # action a proxy-issued "cancel" would trigger) and
                    # report the failure, freeing this connection to serve
                    # the next job instead of sitting stuck indefinitely.
                    logger.warning(
                        "Streaming job %s produced no output for %ss; treating as stalled.",
                        job_id, stall_timeout)
                    await self.loop.run_in_executor(None, cancel_job, job_id)
                    await self._ws_send(ws, {
                        "type": "error", "job_id": job_id,
                        "error": f"inference_error: no output for {stall_timeout}s, job stalled",
                    })
                    return
                if item.get("__done__"):
                    final_result = item.get("final_result") or {}
                    done_result = {"usage": final_result.get(
                        "usage", {"completion_tokens": completion_tokens})}
                    if final_result.get("tool_calls"):
                        done_result["tool_calls"] = final_result["tool_calls"]
                        done_result["finish_reason"] = final_result.get("finish_reason", "tool_calls")
                        done_result["text"] = final_result.get("text", "")
                    await self._ws_send(ws, {
                        "type": "stream_done", "job_id": job_id,
                        "result": done_result,
                    })
                    return
                if "__error__" in item:
                    await self._ws_send(ws, {
                        "type": "error", "job_id": job_id, "error": item["__error__"],
                    })
                    return
                has_delta = bool(item.get("delta"))
                has_tool_calls = "tool_calls" in item
                has_finish_reason = bool(item.get("finish_reason"))
                if has_delta:
                    completion_tokens += 1
                if has_delta or has_tool_calls or has_finish_reason:
                    chunk = {
                        "type": "stream_chunk", "job_id": job_id,
                        "delta": item.get("delta", ""), "finish_reason": item.get("finish_reason"),
                    }
                    if has_tool_calls:
                        chunk["tool_calls"] = item["tool_calls"]
                    await self._ws_send(ws, chunk)
        except Exception as e:
            logger.warning("Lost connection while streaming job %s: %s", job_id, e)

    async def run_websocket_forever(self):
        t_cfg = self.config["transport"]
        backoff = t_cfg["reconnect_initial_backoff_seconds"]
        max_backoff = t_cfg["reconnect_max_backoff_seconds"]

        while True:
            try:
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=t_cfg.get("ws_ping_interval_seconds", 30),
                    ping_timeout=t_cfg.get("ws_ping_timeout_seconds", 45),
                ) as ws:
                    # Guards every ws.send() for the lifetime of this
                    # connection. The heartbeat loop (its own asyncio task)
                    # and this recv loop (which itself calls process_stream_job,
                    # sending one frame per generated token) both write to the
                    # SAME connection concurrently. websockets does not
                    # serialize concurrent send() calls for you -- two
                    # coroutines writing at once can interleave partial
                    # frames on the wire, corrupting the protocol stream.
                    # That corruption is what was actually causing the
                    # intermittent "keepalive ping timeout" disconnects during
                    # streaming (the heartbeat firing mid-stream), not real
                    # network jitter -- so every send must go through this
                    # lock instead of calling ws.send() directly.
                    self._send_lock = asyncio.Lock()

                    hello = {
                        "type": "hello",
                        "models": {self.target_model_id: self._worker_model_payload()},
                        **self._sign(),
                    }
                    await self._ws_send(ws, hello)
                    ack_raw = await asyncio.wait_for(ws.recv(), timeout=15)
                    ack = json.loads(ack_raw)
                    if ack.get("type") != "hello_ack":
                        raise ConnectionError(f"Handshake rejected: {ack}")

                    self.current_ws = ws
                    logger.info("WebSocket connected and authenticated with proxy (session takeover active).")
                    logger.info("Ready to serve inference requests.")
                    self.ws_failures = 0
                    backoff = t_cfg["reconnect_initial_backoff_seconds"]

                    heartbeat_task = asyncio.create_task(self._ws_heartbeat_loop(ws))
                    try:
                        async for raw in ws:
                            msg = json.loads(raw)
                            mtype = msg.get("type")
                            if mtype == "job":
                                job_id = msg["job_id"]
                                payload = msg["payload"]
                                await self._ws_send(ws, {"type": "ack", "job_id": job_id})
                                # Dispatched as its own task rather than
                                # awaited here. PersistentRunner.run_job()
                                # still serializes actual GPU work one job
                                # at a time (job_lock), so this doesn't
                                # change execution order -- it only keeps
                                # this receive loop free to keep reading
                                # incoming frames (a "cancel" for this same
                                # job, or anything else) and free for the
                                # `websockets` library to service its own
                                # ping/pong bookkeeping, instead of being
                                # blocked awaiting the job for however long
                                # it takes. That decoupling is what fixes
                                # the "keepalive ping timeout" disconnects:
                                # previously, if a job ever stalled, this
                                # loop could never read the proxy's cancel
                                # frame because it was stuck waiting on the
                                # very job it needed to be told to cancel.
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
                                # Client disconnected or the job timed out on
                                # the proxy side -- the eventual result is
                                # useless, so hard-kill the subprocess doing
                                # the work right now instead of letting it
                                # run to completion and block the next job.
                                job_id = msg.get("job_id")
                                if job_id:
                                    await self.loop.run_in_executor(None, cancel_job, job_id)
                                    # Also cancel the asyncio task itself, in
                                    # case it's awaiting something other than
                                    # the subprocess pipe (belt-and-suspenders
                                    # alongside cancel_job() above).
                                    task = self.active_job_tasks.get(job_id)
                                    if task is not None and not task.done():
                                        task.cancel()
                            elif mtype == "kill_all":
                                # Emergency reset from the proxy's /kill-all
                                # endpoint: unconditionally hard-kill and
                                # reset the local runner, regardless of
                                # which job_id it currently thinks it owns.
                                # This exists specifically for the case
                                # where the normal job_id-keyed cancel above
                                # has stopped working -- e.g. a wedged
                                # subprocess that never released job_lock,
                                # so later jobs just queue up behind it
                                # forever with no job_id match possible.
                                await self._handle_kill_all()
                            elif mtype == "reload_model":
                                n_ctx = msg.get("n_ctx")
                                if n_ctx is not None:
                                    # We do NOT await this here so we don't block the receive loop
                                    asyncio.create_task(self._handle_reload_model(n_ctx))
                            elif mtype == "heartbeat_ack":
                                pass
                            else:
                                logger.debug("Unhandled WS message: %s", msg)
                    finally:
                        heartbeat_task.cancel()

            except (asyncio.CancelledError,):
                raise
            except Exception as e:
                self.ws_failures += 1
                logger.warning("WebSocket connection failed/dropped (%s). Retrying in 3 seconds... (failure count=%d)",
                                e, self.ws_failures)
                await asyncio.sleep(3)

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
        """Shared kill_all handler for both transports: cancels every
        locally tracked job task and unconditionally force-resets the
        runner subprocess. See the "kill_all" WS message handler in
        run_websocket_forever for the full rationale."""
        logger.warning("Received kill_all from proxy: cancelling all local job tasks "
                        "and force-resetting the runner subprocess.")
        for jid, task in list(self.active_job_tasks.items()):
            if not task.done():
                task.cancel()
        await self.loop.run_in_executor(None, RUNNER.force_reset, "kill_all received from proxy")
        self.seen_job_ids.clear()

    def _safe_reload_model_sync(self, n_ctx: int, seq: int) -> None:
        """Acquires the job lock to wait for any currently running job to finish,
        then updates the context size and resets the runner subprocess so the next
        job loads with the new size."""
        logger.info("Waiting for current job (if any) to finish before reloading model with n_ctx=%d (seq=%d)...", n_ctx, seq)
        # We use a long timeout here since we want to wait for the current job to finish normally.
        # If it takes more than 10 minutes, something is probably wrong anyway.
        acquired = RUNNER.job_lock.acquire(timeout=600)
        if not acquired:
            logger.error("Timed out waiting for job_lock for reload_model (n_ctx=%d, seq=%d); aborting reload.", n_ctx, seq)
            return

        try:
            with self._reload_lock:
                if seq < self._reload_seq:
                    logger.info("Skipping stale reload request (n_ctx=%d, seq=%d) as newer reload request (seq=%d) is pending.",
                                n_ctx, seq, self._reload_seq)
                    return
            if MODELS.n_ctx == n_ctx:
                logger.info("Model context size is already %d; skipping runner reset.", n_ctx)
                return
            MODELS.n_ctx = n_ctx
            logger.info("Context size updated to %d. Resetting runner subprocess to apply changes on next job.", n_ctx)
            RUNNER.force_reset("context size updated via dashboard")
        finally:
            RUNNER.job_lock.release()

    async def _handle_reload_model(self, n_ctx: int) -> None:
        """Schedules a safe teardown of the runner after the current job finishes,
        to reload the model with a new context size."""
        with self._reload_lock:
            self._reload_seq += 1
            seq = self._reload_seq
        logger.warning("Received reload_model from proxy: scheduling safe reload with n_ctx=%d (seq=%d).", n_ctx, seq)
        # Run in executor to avoid blocking the event loop while waiting for the job lock
        await self.loop.run_in_executor(None, self._safe_reload_model_sync, n_ctx, seq)

    async def deregister(self):
        """Tells the proxy we're going away so it stops waiting on us."""
        try:
            await self.loop.run_in_executor(
                None,
                lambda: requests.post(f"{self.proxy_url}/worker/deregister",
                                       json=self._sign(), timeout=10),
            )
            logger.info("Deregistered from proxy.")
        except Exception as e:
            logger.warning("Deregistration call failed (proxy may already consider us offline): %s", e)

    async def run_forever(self):
        """Connects via WebSocket and keeps retrying every 3 seconds if disconnected."""
        while True:
            try:
                await self.run_websocket_forever()
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception as e:
                logger.error("WebSocket loop crashed: %s. Retrying in 3 seconds...", e)
            await asyncio.sleep(3)


def recover_from_oom(model_alias: str, e: Exception) -> None:
    """Free what CUDA cache we can in THIS (parent) process after a job's
    child process reported an OOM. The child process itself already exited
    (taking its own CUDA context with it), so there's no reload to do here
    -- just surface the error for that one request."""
    logger.error("CUDA OOM while running '%s': %s", model_alias, e)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #


def _warm_up_runner() -> None:
    """Load the model in the persistent runner subprocess right after the
    worker starts, by submitting a trivial "hi" chat job to ourselves.

    The model is NOT actually loaded by load_startup_model() -- that only
    probe-loads to validate (n_ctx, n_gpu_layers, ...), then releases it.
    The real load happens lazily inside PersistentRunner's subprocess the
    first time a job runs, which means the very first real request pays a
    full model-load latency (~15-30s). Submitting a trivial one-token job
    here forces that load to happen immediately so the model is hot (and
    any load-time OOM is caught and shrunk) before the first client
    request arrives.
    """
    if MODELS.current_local_path is None or MODELS.n_ctx is None:
        logger.warning("Warm-up skipped: model not loaded yet (load failed earlier?).")
        return
    if ENABLE_EMBEDDINGS:
        payload = {
            "kind": "embeddings",
            "input": ["hi"],
        }
    else:
        payload = {
            "kind": "chat",
            "messages": [{"role": "user", "content": "hi"}],
            "params": {"max_tokens": 1, "temperature": 0.0},
        }
    job_id = f"warmup-{int(time.time())}"
    try:
        outcome = run_inference(payload, job_id)
        if "error" in outcome:
            logger.warning("Warm-up job %s failed: %s", job_id, outcome["error"])
        else:
            logger.info("Warm-up job %s completed; model is loaded and ready.", job_id)
    except Exception as e:
        logger.warning("Warm-up job %s raised: %s\n%s", job_id, e, traceback.format_exc())


async def main():
    # Step 1/2: download + verify-load the single target model BEFORE
    # connecting to the proxy, so the worker never advertises itself as
    # ready until it actually knows a working (n_ctx, n_gpu_layers, ...)
    # configuration for per-job runner processes to use.
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(None, MODELS.load_startup_model)
    except Exception as e:
        logger.error("FATAL: could not load target model '%s': %s\n%s",
                     f"{TARGET_MODEL_REPO}/{FILE_NAME}", e, traceback.format_exc())
        sys.exit(1)

    # Step 1.5: kick off a warm-up "hi" job in the background so the model
    # loads in the persistent runner subprocess right away instead of on the
    # first real request. Runs detached so it doesn't block connecting to the
    # proxy (and any load-time OOM gets shrunk gracefully by the crash path).
    threading.Thread(target=_warm_up_runner, daemon=True, name="warmup").start()

    client = ProxyClient(CONFIG, MODELS.target_model_id, TARGET_MODEL_REPO, FILE_NAME, MMPROJ_FILE)
    monitor_task = asyncio.create_task(disk_monitor_loop())
    try:
        while True:
            try:
                await client.run_forever()
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.error("Top-level worker loop crashed, restarting in 5s: %s\n%s",
                              e, traceback.format_exc())
                await asyncio.sleep(5)
    except KeyboardInterrupt:
        logger.info("Shutting down worker (KeyboardInterrupt).")
        await client.deregister()
        MODELS.unload()
        return
    finally:
        monitor_task.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        MODELS.unload()
        print("[worker] Stopped.")
