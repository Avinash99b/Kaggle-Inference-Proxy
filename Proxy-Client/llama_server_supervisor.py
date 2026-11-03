"""
llama_server_supervisor.py
================================================================================
Supervises a single ``llama-server`` child process (the native llama.cpp HTTP
server) on behalf of the Kaggle worker.

Design constraints:
  * Shell-free: the command line is an argv list built from config; no
    ``shell=True`` anywhere and no string interpolation into a shell.
  * Always binds a loopback address -- the backend must never be reachable
    from outside the notebook. IPv4 ``127.0.0.1`` is the default; IPv6
    ``::1`` is supported. Any other host is forced back to loopback.
  * If the configured port is 0, a safe free loopback port is chosen; if a
    dynamic port loses a bind race, a new port is picked and startup retried.
  * The child is started in its own process group (``start_new_session`` on
    POSIX) so shutdown can signal the whole group. On Linux we also request
    ``PR_SET_PDEATHSIG`` so the backend is signalled if the worker dies
    abruptly (SIGKILL) and cannot run its own cleanup.
  * Logs are drained from stdout/stderr by bounded background threads so a
    chatty backend can never deadlock on a full pipe buffer.
  * Readiness requires the process to still be alive AND the HTTP endpoint
    to answer AND ``/v1/models`` to return a model list.
  * Startup failures are classified (binary/port/oom/model error/timeout/...)
    so the worker can report something actionable.
  * ``stop()`` terminates the group then escalates to kill and always reaps.
  * ``restart()`` / context reload re-launches with new flags.
  * OOM context-shrink retries: on a detected OOM, retry with a smaller
    ``--ctx-size`` up to ``max_oom_retries``.
"""

from __future__ import annotations

import collections
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

# The binary manager is embedded into the worker before this module, so the
# import normally succeeds; fall back to the inherited environment so the
# supervisor stays usable standalone.
try:
    from llama_server_binary import build_runtime_env
except Exception:  # pragma: no cover - standalone use
    def build_runtime_env(base_env=None):
        return dict(os.environ if base_env is None else base_env)

logger = logging.getLogger("worker.llama_server_supervisor")

LOOPBACK = "127.0.0.1"
LOOPBACK_V6 = "::1"
_LOOPBACK_HOSTS = (LOOPBACK, "localhost", LOOPBACK_V6)

# Linux PR_SET_PDEATHSIG constant (from <linux/prctl.h>).
_PR_SET_PDEATHSIG = 1


class LlamaServerError(RuntimeError):
    """Base class for supervisor errors."""


class LlamaServerStartupError(LlamaServerError):
    """Raised when the backend fails to become ready.

    ``category`` is one of a small fixed set so callers can decide policy:
    ``binary_missing``, ``port_bind``, ``oom``, ``model_load``,
    ``timeout``, ``crash``, ``unknown``.
    """

    def __init__(self, message: str, category: str = "unknown", stderr_tail: str = ""):
        super().__init__(message)
        self.category = category
        self.stderr_tail = stderr_tail


def is_loopback_host(host: str) -> bool:
    return (host or "").strip() in _LOOPBACK_HOSTS


def _host_for_socket(host: str):
    """Return (family, bind_host) for a loopback host."""
    if host == LOOPBACK_V6:
        return socket.AF_INET6, LOOPBACK_V6
    return socket.AF_INET, LOOPBACK


def format_host_url(host: str) -> str:
    """Bracket IPv6 literals for use in URLs; IPv4 stays as-is."""
    if ":" in host:
        return f"[{host}]"
    return host


def find_free_port(bind_host: str = LOOPBACK) -> int:
    """Ask the OS for a free ephemeral loopback port and return it."""
    family, host = _host_for_socket(bind_host)
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


# -- parent-death signal ---------------------------------------------------- #
def make_parent_death_preexec(ppid: int):
    """Return a preexec_fn that requests SIGTERM on parent death (Linux only).

    ``PR_SET_PDEATHSIG`` ensures the backend is signalled even if the worker
    is SIGKILLed and cannot run its own teardown. This is deliberately
    minimal: the preexec callback only performs two ``prctl`` syscalls and
    closes nothing, avoiding the broad, unsafe work that the Python docs warn
    about for ``preexec_fn``. It is only installed on Linux; on other
    platforms this returns ``None`` and normal process-group teardown is used.
    """
    if sys.platform != "linux":
        return None

    def _preexec() -> None:  # pragma: no cover - runs in the forked child
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
            # Re-check the parent: if it died between fork and prctl, the
            # signal was never delivered, so self-terminate now.
            if os.getppid() != ppid:
                os.kill(os.getpid(), signal.SIGTERM)
        except Exception:
            pass

    return _preexec


def classify_startup_failure(stderr_text: str, exit_code: Optional[int], timed_out: bool) -> str:
    """Map backend output/exit status to a coarse failure category."""
    if timed_out:
        return "timeout"
    low = (stderr_text or "").lower()
    if any(k in low for k in ("out of memory", "outofmemory", "cuda_error_out_of_memory",
                              "failed to allocate", "cublas", "cuda malloc")):
        return "oom"
    if any(k in low for k in ("failed to bind", "address already in use", "bind error",
                              "couldn't bind", "cannot bind")):
        return "port_bind"
    if any(k in low for k in ("failed to load model", "error loading model", "model load",
                              "unknown model architecture", "invalid model")):
        return "model_load"
    if any(k in low for k in ("no such file", "not found", "permission denied", "cannot execute")):
        return "binary_missing"
    if exit_code not in (None, 0):
        return "crash"
    return "unknown"


class LlamaServerSupervisor:
    """Owns exactly one llama-server process at a time."""

    def __init__(
        self,
        binary_path: str,
        model_path: str,
        build_flags: Optional[List[str]] = None,
        host: str = LOOPBACK,
        port: int = 0,
        startup_timeout: float = 300.0,
        log_buffer_lines: int = 400,
        stop_timeout: float = 10.0,
        readiness_poll_interval: float = 0.5,
        n_ctx: Optional[int] = None,
        n_batch: Optional[int] = None,
        n_ubatch: Optional[int] = None,
        n_threads: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        split_mode: Optional[str] = None,
        tensor_split: Optional[List[float]] = None,
        parallel: Optional[int] = None,
        cache_type_k: Optional[str] = None,
        cache_type_v: Optional[str] = None,
        flash_attn: Optional[bool] = None,
        mmproj_path: Optional[str] = None,
        embeddings: bool = False,
        model_alias: Optional[str] = None,
        oom_shrink_factor: float = 0.75,
        max_oom_retries: int = 4,
        min_ctx: int = 256,
        env: Optional[Dict[str, str]] = None,
        port_bind_retries: int = 3,
        parent_death_signal: bool = True,
    ):
        self.binary_path = binary_path
        self.model_path = model_path
        self.build_flags = list(build_flags) if build_flags else []
        self.host = (host or LOOPBACK).strip()
        # Never let a misconfiguration expose the backend beyond loopback.
        if not is_loopback_host(self.host):
            logger.warning("llama-server host %r is not loopback; forcing 127.0.0.1", self.host)
            self.host = LOOPBACK
        self.configured_port = int(port or 0)
        self.startup_timeout = float(startup_timeout)
        self.log_buffer_lines = int(log_buffer_lines)
        self.stop_timeout = float(stop_timeout)
        self.readiness_poll_interval = float(readiness_poll_interval)
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.n_ubatch = n_ubatch
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers
        self.split_mode = split_mode
        self.tensor_split = tensor_split
        self.parallel = parallel
        self.cache_type_k = cache_type_k
        self.cache_type_v = cache_type_v
        self.flash_attn = flash_attn
        self.mmproj_path = mmproj_path
        self.embeddings = bool(embeddings)
        self.model_alias = model_alias
        self.oom_shrink_factor = float(oom_shrink_factor)
        self.max_oom_retries = int(max_oom_retries)
        self.min_ctx = int(min_ctx)
        self.env = env
        self.port_bind_retries = max(0, int(port_bind_retries))
        self.parent_death_signal = bool(parent_death_signal)

        self.proc: Optional[subprocess.Popen] = None
        self.port: Optional[int] = None
        self._log_buffer: "collections.deque[str]" = collections.deque(maxlen=self.log_buffer_lines)
        self._log_threads: List[threading.Thread] = []
        self._stop_requested = False

        self._base_url: Optional[str] = None
        self._session: Optional[Any] = None

    # -- argv --------------------------------------------------------------
    # Flags whose value is supplied by a structured supervisor field. For
    # these, the structured value is authoritative and any occurrence in
    # ``build_flags`` is removed so exactly one (correct) instance remains.
    _STRUCTURED_VALUE_FLAGS = {
        "--alias", "--mmproj", "--ctx-size", "--batch-size", "--ubatch-size",
        "--threads", "--n-gpu-layers", "--split-mode", "--tensor-split",
        "--cache-type-k", "--cache-type-v",
    }
    # Valued flags we know how to skip a value for while deduplicating. Any
    # unknown flag is treated as a lone flag (safe default).
    _KNOWN_VALUE_FLAGS = _STRUCTURED_VALUE_FLAGS | {
        "--host", "--port", "--model", "--parallel", "--spec-type",
        "--flash-attn", "--spec-draft-n-max",
    }

    def _normalize_build_flags(self, flags: List[str]) -> List[str]:
        """Deterministically dedupe user build_flags.

        For each known valued flag, keep only its LAST occurrence (matching
        llama-server's last-wins behavior) so duplicate flags resolve to a
        single, predictable instance. Structured values are then applied by
        ``build_argv`` and will override any user copy.
        """
        cleaned: List[str] = []
        i = 0
        n = len(flags)
        # First pass: for known valued flags keep last occurrence.
        last_index: Dict[str, int] = {}
        while i < n:
            token = flags[i]
            if token in self._KNOWN_VALUE_FLAGS:
                last_index[token] = i
                i += 2 if i + 1 < n else 1
            else:
                i += 1
        i = 0
        while i < n:
            token = flags[i]
            if token in self._KNOWN_VALUE_FLAGS:
                has_value = i + 1 < n
                if last_index.get(token) == i:
                    cleaned.append(token)
                    if has_value:
                        cleaned.append(flags[i + 1])
                i += 2 if has_value else 1
            else:
                cleaned.append(token)
                i += 1
        return cleaned

    def build_argv(self) -> List[str]:
        """Build a shell-free argv for llama-server.

        ``build_flags`` (from config ``llama_server.build_flags``) are
        inserted verbatim as individual argv tokens -- they are NEVER passed
        through a shell. Duplicate flags are normalized deterministically
        (last occurrence wins), and structured supervisor fields
        (n_gpu_layers/n_ctx/n_batch/n_threads/mmproj/alias) are authoritative:
        if a user build_flag duplicates one, the user copy is removed so the
        structured value is the single source of truth.
        """
        flags = self._normalize_build_flags(list(self.build_flags))
        structured: List[str] = []

        def add(flag: str, value: str) -> None:
            structured.extend([flag, value])

        # Only a structured field that is actually SET overrides its
        # build_flags counterpart. If unset, a user-supplied flag is preserved.
        tensor_split = None
        if self.tensor_split:
            tensor_split = ",".join(str(float(x)) for x in self.tensor_split)
        structured_sources = [
            ("--alias", self.model_alias),
            ("--mmproj", self.mmproj_path),
            ("--ctx-size", self.n_ctx),
            ("--batch-size", self.n_batch),
            ("--ubatch-size", self.n_ubatch),
            ("--threads", self.n_threads if (self.n_threads is not None
                                             and int(self.n_threads) > 0) else None),
            ("--n-gpu-layers", self.n_gpu_layers),
            ("--split-mode", self.split_mode),
            ("--tensor-split", tensor_split),
            ("--cache-type-k", self.cache_type_k),
            ("--cache-type-v", self.cache_type_v),
        ]
        for sflag, value in structured_sources:
            if value is None:
                continue
            add(sflag, str(value))
            flags = self._drop_flag(flags, sflag)
        if self.embeddings and "--embeddings" not in flags:
            structured.append("--embeddings")
        # flash_attn is authoritative when explicitly configured: drop any
        # user-supplied --flash-attn and emit on/off from the structured value.
        if self.flash_attn is not None:
            flags = self._drop_flag(flags, "--flash-attn")
            structured += ["--flash-attn", "on" if self.flash_attn else "off"]

        # --parallel is always worker-controlled (single structured value) so a
        # stray user copy can never cause concurrent-slot ambiguity.
        flags = self._drop_flag(flags, "--parallel")
        parallel = int(self.parallel) if self.parallel is not None else 1
        argv: List[str] = [self.binary_path,
                           "--host", self.host,
                           "--port", str(self.port if self.port is not None
                                         else self.configured_port),
                           "--model", self.model_path,
                           "--parallel", str(parallel)]
        argv += structured
        argv += flags
        return argv

    def _drop_flag(self, flags: List[str], flag: str) -> List[str]:
        """Return ``flags`` with all occurrences of valued ``flag`` removed."""
        out: List[str] = []
        i = 0
        n = len(flags)
        while i < n:
            token = flags[i]
            if token in self._KNOWN_VALUE_FLAGS:
                has_value = i + 1 < n
                if token == flag:
                    i += 2 if has_value else 1
                    continue
                out.append(token)
                if has_value:
                    out.append(flags[i + 1])
                i += 2 if has_value else 1
            else:
                out.append(token)
                i += 1
        return out

    def base_url(self) -> str:
        if self._base_url:
            return self._base_url
        port = self.port if self.port is not None else self.configured_port
        return f"http://{format_host_url(self.host)}:{port}"

    # -- log draining ------------------------------------------------------
    def _drain_stream(self, stream, prefix: str) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip("\n")
                self._log_buffer.append(f"[{prefix}] {line}")
                logger.debug("llama-server %s: %s", prefix, line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _start_log_drainers(self) -> None:
        for stream, prefix in ((self.proc.stdout, "stdout"), (self.proc.stderr, "stderr")):
            if stream is None:
                continue
            t = threading.Thread(
                target=self._drain_stream, args=(stream, prefix),
                daemon=True, name=f"llama-server-{prefix}")
            t.start()
            self._log_threads.append(t)

    def stderr_tail(self, lines: int = 10) -> str:
        tail = list(self._log_buffer)[-lines:]
        return " | ".join(tail)

    # -- lifecycle ---------------------------------------------------------
    def _spawn(self) -> None:
        """Pick a port, spawn the child, and start draining its logs."""
        if self.configured_port == 0:
            self.port = find_free_port(self.host)
        else:
            self.port = self.configured_port
        self._base_url = f"http://{format_host_url(self.host)}:{self.port}"

        argv = self.build_argv()
        logger.info("Starting llama-server: %s", " ".join(argv))
        self._log_buffer.clear()
        self._stop_requested = False
        # Discovered CUDA runtime dirs (pip nvidia/*/lib) go on LD_LIBRARY_PATH
        # so the CUDA-12-linked binary can load libcudart/libcublas. Explicit
        # self.env still wins (e.g. an operator-supplied override).
        env = build_runtime_env()
        if self.env:
            env.update(self.env)

        preexec = None
        if self.parent_death_signal:
            preexec = make_parent_death_preexec(os.getpid())
        try:
            self.proc = subprocess.Popen(
                argv,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                start_new_session=True,  # own process group
                preexec_fn=preexec,
            )
        except OSError as e:
            self.proc = None
            raise LlamaServerStartupError(
                f"failed to execute llama-server: {e}", category="binary_missing") from e
        self._start_log_drainers()

    def start(self) -> None:
        """Launch llama-server and wait until it is ready to serve.

        A dynamic port (configured 0) is retried on bind races; a fixed port
        bind failure is reported as-is.
        """
        if self.proc is not None and self.proc.poll() is None:
            raise LlamaServerError("llama-server is already running")
        if not self.binary_path or not os.path.isfile(self.binary_path):
            raise LlamaServerStartupError(
                f"llama-server binary not found at {self.binary_path!r}",
                category="binary_missing")
        if not self.model_path:
            raise LlamaServerStartupError(
                "model file path is empty/None; a resolved GGUF path is required",
                category="model_load")
        if not os.path.isfile(self.model_path):
            raise LlamaServerStartupError(
                f"model file not found at {self.model_path}", category="model_load")

        attempts = self.port_bind_retries if self.configured_port == 0 else 0
        last_error: Optional[LlamaServerStartupError] = None
        for attempt in range(attempts + 1):
            self._spawn()
            try:
                self._wait_ready()
                return
            except LlamaServerStartupError as e:
                last_error = e
                # Always reap the failed child before retrying.
                self._reap_proc()
                if e.category != "port_bind" or attempt >= attempts:
                    raise
                logger.warning(
                    "llama-server port bind race on port %s; retrying with a new port "
                    "(%d/%d)", self.port, attempt + 1, attempts)
        if last_error is not None:  # pragma: no cover - loop always raises above
            raise last_error

    def _http_get(self, path: str, timeout: float = 2.0):
        if requests is None:
            raise LlamaServerError("requests is not available")
        if self._session is None:
            self._session = requests.Session()
        return self._session.get(f"{self.base_url()}{path}", timeout=timeout)

    def _backend_ready(self) -> bool:
        """Process alive AND /health (or root) answers AND /v1/models lists a model."""
        if self.proc is None or self.proc.poll() is not None:
            return False
        try:
            # llama-server exposes /health with {"status":"ok"} once loaded.
            resp = self._http_get("/health", timeout=2.0)
            if resp.status_code >= 500:
                return False
            if resp.status_code == 200:
                try:
                    body = resp.json()
                    if isinstance(body, dict) and str(body.get("status", "")).lower() not in (
                            "", "ok", "ready"):
                        return False
                except Exception:
                    pass
            elif resp.status_code not in (200, 404):
                return False
        except Exception:
            return False

        try:
            resp = self._http_get("/v1/models", timeout=2.0)
            if resp.status_code != 200:
                return False
            body = resp.json()
            data = body.get("data") if isinstance(body, dict) else None
            if not isinstance(data, list) or len(data) == 0:
                return False
            return True
        except Exception:
            return False

    def _wait_ready(self) -> None:
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.proc is None:
                break
            rc = self.proc.poll()
            if rc is not None:
                text = self.stderr_tail(20)
                category = classify_startup_failure(text, rc, timed_out=False)
                self._reap_proc()
                raise LlamaServerStartupError(
                    f"llama-server exited during startup (code {rc}): {text}",
                    category=category, stderr_tail=text)
            if self._stop_requested:
                raise LlamaServerStartupError("startup aborted by stop()", category="crash")
            if self._backend_ready():
                logger.info("llama-server ready at %s", self.base_url())
                return
            time.sleep(self.readiness_poll_interval)

        text = self.stderr_tail(20)
        category = classify_startup_failure(text, None, timed_out=True)
        self.stop()
        raise LlamaServerStartupError(
            f"llama-server did not become ready within {self.startup_timeout}s: {text}",
            category=category, stderr_tail=text)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _cleanup_proc_handles(self) -> None:
        """Close pipes so no file descriptor is leaked when the proc died."""
        if self.proc is not None:
            for stream in (self.proc.stdout, self.proc.stderr, self.proc.stdin):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
        self._log_threads.clear()

    def _reap_proc(self) -> None:
        """Reap a dead/terminated child and drop its handles. Idempotent."""
        proc = self.proc
        if proc is not None:
            try:
                proc.wait(timeout=0)
            except Exception:
                pass
        self._cleanup_proc_handles()
        self.proc = None

    def _signal_group(self, sig: int) -> None:
        if self.proc is None:
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            # Fall back to signalling the process itself.
            try:
                self.proc.send_signal(sig)
            except Exception:
                pass

    def stop(self) -> None:
        """Terminate the process group, escalating to SIGKILL. Idempotent."""
        self._stop_requested = True
        try:
            proc = self.proc
            if proc is not None and proc.poll() is None:
                logger.info("Stopping llama-server (pid=%s)", proc.pid)
                self._signal_group(signal.SIGTERM)
                try:
                    proc.wait(timeout=self.stop_timeout)
                except subprocess.TimeoutExpired:
                    logger.warning("llama-server did not exit after SIGTERM; sending SIGKILL")
                    self._signal_group(signal.SIGKILL)
                    try:
                        proc.wait(timeout=self.stop_timeout)
                    except subprocess.TimeoutExpired:
                        logger.error("llama-server pid=%s still alive after SIGKILL", proc.pid)
            self._reap_proc()
            self.port = None
        finally:
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
                self._session = None

    def restart(self, **overrides) -> None:
        """Stop the current backend and start a fresh one.

        ``overrides`` may update any constructor-level attribute (e.g.
        ``n_ctx``, ``build_flags``) before restart -- used by context reload
        and OOM shrink (which uses ``start_with_oom_retries`` instead).
        """
        self.stop()
        for key, value in overrides.items():
            if not hasattr(self, key):
                raise LlamaServerError(f"unknown supervisor option: {key}")
            setattr(self, key, value)
        time.sleep(0.2)
        self.start()

    # -- OOM-aware startup -------------------------------------------------
    def start_with_oom_retries(self, shrink_factor: Optional[float] = None,
                               max_retries: Optional[int] = None) -> None:
        """Start the backend, retrying with a smaller ``--ctx-size`` on OOM.

        Each retry multiplies the context size by ``oom_shrink_factor`` and
        never goes below ``min_ctx``. Non-OOM startup failures propagate
        immediately (shrinking context would not help).
        """
        factor = self.oom_shrink_factor if shrink_factor is None else float(shrink_factor)
        retries = self.max_oom_retries if max_retries is None else int(max_retries)
        attempt = 0
        while True:
            try:
                self.start()
                return
            except LlamaServerStartupError as e:
                if e.category != "oom" or attempt >= retries or self.n_ctx is None:
                    raise
                new_ctx = max(self.min_ctx, int(self.n_ctx * factor))
                if new_ctx >= self.n_ctx:
                    raise
                logger.warning(
                    "llama-server OOM at ctx=%d; retrying with ctx=%d (%d/%d)",
                    self.n_ctx, new_ctx, attempt + 1, retries)
                self.n_ctx = new_ctx
                attempt += 1
                time.sleep(0.5)


def build_supervisor_from_config(config: dict, binary_path: str, model_path: str,
                                 model_alias: Optional[str] = None,
                                 mmproj_path: Optional[str] = None) -> LlamaServerSupervisor:
    """Construct a supervisor from the merged worker config.

    Precedence for context size: ``llama_server.ctx_size`` wins; if it is
    ``None``/``"max"`` we fall back to ``vram_management.max_auto_n_ctx`` (so
    OOM shrink has a concrete starting point) and finally to
    ``gpu.n_ctx`` when it is an int. GPU build fields are mapped from
    ``gpu.*`` and can be overridden by ``llama_server.*``.
    """
    section = dict(config.get("llama_server") or {})
    vram = config.get("vram_management", {}) or {}
    gpu = config.get("gpu", {}) or {}

    def _int_or_none(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return None
        return None

    # Context precedence:
    #   1. explicit llama_server.ctx_size (int)
    #   2. explicit gpu.n_ctx (int; NOT "max"/null)
    #   3. vram_management.max_auto_n_ctx (when max/unset) so OOM shrink has a
    #      concrete starting point.
    # gpu.n_ctx of "max"/null means "auto", so it falls through to (3).
    def _explicit_positive_int(value):
        parsed = _int_or_none(value)
        if parsed is None or parsed <= 0:
            return None
        return parsed

    n_ctx = _explicit_positive_int(section.get("ctx_size"))
    if n_ctx is None:
        n_ctx = _explicit_positive_int(gpu.get("n_ctx"))
    if n_ctx is None:
        n_ctx = _explicit_positive_int(vram.get("max_auto_n_ctx"))

    def _pick(key: str, gpu_key: str):
        if key in section and section.get(key) is not None:
            return _int_or_none(section.get(key))
        return _int_or_none(gpu.get(gpu_key))

    def _str_pick(key: str, gpu_key: str) -> Optional[str]:
        if section.get(key) is not None:
            return str(section[key])
        if gpu.get(gpu_key) is not None:
            return str(gpu[gpu_key])
        return None

    def _float_list(value):
        if not isinstance(value, (list, tuple)):
            return None
        out = []
        for item in value:
            try:
                out.append(float(item))
            except (TypeError, ValueError):
                return None
        return out or None

    tensor_split = None
    if section.get("tensor_split") is not None:
        tensor_split = _float_list(section.get("tensor_split"))
    elif gpu.get("tensor_split") is not None:
        tensor_split = _float_list(gpu.get("tensor_split"))

    flash_attn = None
    if section.get("flash_attn") is not None:
        flash_attn = bool(section.get("flash_attn"))
    elif gpu.get("flash_attn") is not None:
        flash_attn = bool(gpu.get("flash_attn"))

    return LlamaServerSupervisor(
        binary_path=binary_path,
        model_path=model_path,
        build_flags=section.get("build_flags") or [],
        host=section.get("host", LOOPBACK),
        port=int(section.get("port", 0)),
        startup_timeout=float(section.get("startup_timeout_seconds", 300.0)),
        stop_timeout=float(section.get("stop_timeout_seconds", 10.0)),
        n_ctx=n_ctx,
        n_batch=_pick("n_batch", "n_batch"),
        n_ubatch=_pick("n_ubatch", "n_ubatch"),
        n_threads=_pick("n_threads", "n_threads"),
        n_gpu_layers=_pick("n_gpu_layers", "n_gpu_layers"),
        split_mode=_str_pick("split_mode", "split_mode"),
        tensor_split=tensor_split,
        parallel=_pick("parallel", "parallel"),
        cache_type_k=_str_pick("cache_type_k", "cache_type_k"),
        cache_type_v=_str_pick("cache_type_v", "cache_type_v"),
        flash_attn=flash_attn,
        mmproj_path=mmproj_path,
        embeddings=bool(section.get("embeddings", False)),
        model_alias=model_alias,
        oom_shrink_factor=float(vram.get("oom_shrink_factor", 0.75)),
        max_oom_retries=int(vram.get("max_oom_retries", 4)),
        min_ctx=int(vram.get("min_n_ctx", 256)),
        port_bind_retries=int(section.get("port_bind_retries", 3)),
        parent_death_signal=bool(section.get("parent_death_signal", True)),
    )