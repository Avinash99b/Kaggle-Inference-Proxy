"""
llama_server_binary.py
================================================================================
Responsible for acquiring and validating the native ``llama-server`` binary
that the Kaggle worker runs as its inference backend.

This module is deliberately free of any ``llama_cpp`` (Python binding)
dependency: the whole point of the cutover is that the worker no longer
imports llama-cpp-python at all. The backend is a single self-contained
executable downloaded from a pinned URL and verified against a pinned
SHA256.

Download semantics (hard requirements):
  * Stream to a temp file on the SAME filesystem as the final destination
    (so the final ``os.replace`` is atomic and does not copy across devices).
  * Hash while downloading -- never re-read the file just to verify it.
  * Verify the SHA256 matches the pinned digest before anything else.
  * ``chmod`` the verified file executable.
  * Sanity-check it by running ``--version`` (with a timeout).
  * Atomically ``os.replace`` into place.
  * Clean up partial temp files and never leave a half-written binary behind.
  * If a cached destination already exists and hashes correctly, do not
    re-download. If it exists but is corrupt, reject it and re-download.

Standard library + requests only (requests is already a hard worker
dependency and is installed by ``ensure_base_dependencies``).
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
import shutil
import site
import stat
import subprocess
import sysconfig
import tempfile
from typing import Dict, List, Optional

try:  # requests is ensured at worker bootstrap; keep this importable for tests.
    import requests
except Exception:  # pragma: no cover
    requests = None

logger = logging.getLogger("worker.llama_server_binary")

# --------------------------------------------------------------------------- #
# Defaults (overridable via config / env).
# --------------------------------------------------------------------------- #

DEFAULT_BINARY_URL = "https://your-domain.example/movies/llama-server-sm75"
DEFAULT_BINARY_SHA256 = "3d73017477cb64c9b8a9a32ae097d0a11b4ab48cab05932d5520d56edfbe8bc7"

_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_CONNECT_TIMEOUT = 30
_READ_TIMEOUT = 300


class BinaryError(RuntimeError):
    """Raised when the llama-server binary cannot be acquired/validated."""


def sha256_file(path: str) -> str:
    """Compute the SHA256 hex digest of a file on disk (streaming)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_executable(path: str) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return False
    return bool(st.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))


# --------------------------------------------------------------------------- #
# CUDA runtime library discovery.
#
# The pinned llama-server binary is linked against the CUDA 12 runtime
# (libcudart.so.12 / libcublas.so.12 / libcublasLt.so.12). On GPU images the
# runtime may be a newer major (e.g. CUDA 13) and the CUDA 12 libraries are only
# present inside pip packages (``nvidia/*/lib``), which are NOT on the loader
# path. Without augmenting ``LD_LIBRARY_PATH`` the binary exits 127 with
# "error while loading shared libraries: libcudart.so.12". These helpers find
# those directories dynamically (no hardcoded Python version / site-packages
# path) and build a child environment that can load the binary.
# --------------------------------------------------------------------------- #

# Sonames the pinned binary actually needs; a directory containing one of these
# is ordered ahead of directories that do not.
_CUDA12_SONAMES = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")

_CONVENTIONAL_CUDA_DIRS = (
    "/usr/local/cuda/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/lib64",
    "/usr/local/lib",
)


def _cuda_candidate_roots() -> List[str]:
    """Python installation roots likely to contain pip ``nvidia`` packages.

    Covers system Pythons and venvs for any 3.x version (3.11/3.12/3.13) by
    asking both ``site`` and ``sysconfig`` rather than hardcoding a path.
    """
    roots: List[str] = []
    try:
        for root in site.getsitepackages() or []:
            if root:
                roots.append(root)
    except Exception:
        pass
    try:
        user = site.getusersitepackages()
        if user:
            roots.append(user)
    except Exception:
        pass
    try:
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            value = paths.get(key)
            if value:
                roots.append(value)
    except Exception:
        pass
    return roots


def discover_cuda_library_dirs(base_env: Optional[Dict[str, str]] = None) -> List[str]:
    """Best-effort discovery of directories holding CUDA runtime libraries.

    Searches pip ``nvidia/*/lib`` and ``torch/lib`` under every Python
    installation root, plus conventional toolkit/system dirs. Only existing
    directories are returned, deduped while preserving order, with directories
    that actually contain a needed CUDA-12 soname moved to the front.

    Never raises: discovery failure simply yields a (possibly empty) list.
    """
    dirs: List[str] = []

    def add(path: str) -> None:
        try:
            if path and os.path.isdir(path) and path not in dirs:
                dirs.append(path)
        except Exception:
            pass

    try:
        for root in _cuda_candidate_roots():
            if not root:
                continue
            nvidia_root = os.path.join(root, "nvidia")
            try:
                for entry in sorted(os.listdir(nvidia_root)):
                    add(os.path.join(nvidia_root, entry, "lib"))
            except OSError:
                pass
            add(os.path.join(root, "torch", "lib"))
    except Exception:
        pass

    # Conventional toolkit + system library dirs.
    try:
        for entry in sorted(glob.glob("/usr/local/cuda-*/lib64")):
            add(entry)
    except Exception:
        pass
    for path in _CONVENTIONAL_CUDA_DIRS:
        add(path)

    # Front-load directories that contain a soname the binary needs.
    def has_needed_soname(directory: str) -> bool:
        for soname in _CUDA12_SONAMES:
            try:
                if os.path.exists(os.path.join(directory, soname)):
                    return True
            except OSError:
                pass
        return False

    try:
        needed = [d for d in dirs if has_needed_soname(d)]
        if needed:
            rest = [d for d in dirs if d not in needed]
            dirs = needed + rest
    except Exception:
        pass

    return dirs


def build_runtime_env(base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Child/loader environment with discovered CUDA lib dirs on the path.

    Copies ``base_env`` (default ``os.environ``) and prepends discovered CUDA
    library directories to any existing ``LD_LIBRARY_PATH`` (deduped, existing
    entries preserved). ``LD_LIBRARY_PATH`` is only written when there is
    something to add. Warns (does not raise) when ``libcudart.so.12`` cannot be
    found, since the pinned binary is CUDA-12-linked.
    """
    env = dict(os.environ if base_env is None else base_env)
    try:
        discovered = discover_cuda_library_dirs(env)
    except Exception:
        discovered = []

    existing = [p for p in (env.get("LD_LIBRARY_PATH") or "").split(os.pathsep) if p]
    merged: List[str] = []
    for path in discovered + existing:
        if path not in merged:
            merged.append(path)

    # Only write LD_LIBRARY_PATH when discovery actually found something; an
    # existing value is left untouched (and none is invented) otherwise.
    if discovered:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(merged)

    def _has_libcudart() -> bool:
        for directory in merged:
            try:
                if os.path.exists(os.path.join(directory, "libcudart.so.12")):
                    return True
            except OSError:
                pass
        return False

    if not _has_libcudart():
        logger.warning(
            "libcudart.so.12 not found in any discovered library dir; the pinned "
            "llama-server is CUDA-12-linked and may fail to start with "
            "'error while loading shared libraries'.")
    return env


class LlamaServerBinaryManager:
    """Downloads, verifies and caches the llama-server executable.

    Parameters
    ----------
    url:
        Download URL for the binary. Defaults to the pinned production URL.
    sha256:
        Expected SHA256 hex digest. Defaults to the pinned production digest.
    binary_path:
        Destination path for the executable. If empty, a sensible default
        under the model cache dir is used.
    cache_dir:
        Directory used for the destination + temp files. Must be the same
        filesystem as ``binary_path`` for the atomic rename to be meaningful;
        by default both live in the same directory.
    version_args:
        argv suffix used to sanity-check the binary (default ``["--version"]``).
    version_timeout:
        Seconds to allow the ``--version`` sanity check.
    download_max_retries / download_retry_backoff:
        Retry policy for transient network failures.
    """

    def __init__(
        self,
        url: str = DEFAULT_BINARY_URL,
        sha256: str = DEFAULT_BINARY_SHA256,
        binary_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        version_args: Optional[list] = None,
        version_timeout: float = 30.0,
        download_max_retries: int = 4,
        download_retry_backoff: float = 5.0,
        local_binary: bool = False,
        session=None,
    ):
        self.url = url
        self.sha256 = (sha256 or "").strip().lower()
        self.cache_dir = cache_dir or os.path.dirname(binary_path or "") or "/tmp/llama_server"
        self.binary_path = binary_path or os.path.join(self.cache_dir, "llama-server")
        self.version_args = list(version_args) if version_args else ["--version"]
        self.version_timeout = version_timeout
        self.download_max_retries = max(0, int(download_max_retries))
        self.download_retry_backoff = max(0.0, float(download_retry_backoff))
        # When True the operator explicitly pointed at a local binary. Such a
        # binary is never overwritten by the default remote download, and its
        # checksum is only enforced if the operator supplied one explicitly.
        self.local_binary = bool(local_binary)
        self._session = session

    # -- session -----------------------------------------------------------
    @property
    def session(self):
        if self._session is None:
            if requests is None:
                raise BinaryError(
                    "requests is not available; cannot download llama-server")
            self._session = requests.Session()
        return self._session

    # -- cache inspection --------------------------------------------------
    def cached_binary_is_valid(self) -> bool:
        """True iff the destination exists and hashes to the pinned digest.

        A cached binary that lost its executable bit is simply ``chmod``-ed
        back to ``0o755`` (the checksum is the source of truth) instead of
        forcing a needless re-download. A corrupt cached copy returns False.
        """
        path = self.binary_path
        if not os.path.isfile(path):
            return False
        if not _is_executable(path):
            try:
                os.chmod(path, 0o755)
            except OSError as e:
                logger.warning(
                    "Cached llama-server at %s is not executable and could not "
                    "be chmod'd: %s; will re-download.", path, e)
                return False

        stamp_path = f"{path}.sha256_verified"
        try:
            st = os.stat(path)
            if os.path.isfile(stamp_path):
                with open(stamp_path, "r") as f:
                    content = f.read().strip()
                if content == f"{self.sha256}:{st.st_size}:{st.st_mtime_ns}":
                    return True
        except OSError:
            pass

        try:
            digest = sha256_file(path)
        except OSError as e:
            logger.warning("Could not hash cached llama-server at %s: %s", path, e)
            return False
        if digest != self.sha256:
            logger.warning(
                "Cached llama-server at %s is corrupt (sha256=%s != expected %s); "
                "will re-download.", path, digest, self.sha256)
            return False

        try:
            st = os.stat(path)
            with open(stamp_path, "w") as f:
                f.write(f"{self.sha256}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            pass

        return True

    # -- download ----------------------------------------------------------
    def _download_to_temp(self, dest_fd_path: str) -> str:
        """Stream the URL into an already-open temp file path, hashing as we
        go. Returns the computed hex digest. Raises BinaryError on failure."""
        h = hashlib.sha256()
        total = 0
        timeout = (_CONNECT_TIMEOUT, _READ_TIMEOUT)
        with self.session.get(self.url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(dest_fd_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=_CHUNK_SIZE):
                    if not chunk:
                        continue
                    h.update(chunk)
                    f.write(chunk)
                    total += len(chunk)
        logger.info("Downloaded %d bytes from %s", total, self.url)
        return h.hexdigest()

    def _sanity_check_version(self) -> None:
        """Run ``llama-server --version`` and require a clean exit.

        The child gets the CUDA runtime environment (discovered ``nvidia/*/lib``
        dirs on ``LD_LIBRARY_PATH``) so a CUDA-12-linked binary can load its
        libraries on a CUDA-13 image instead of exiting 127.
        """
        try:
            proc = subprocess.run(
                [self.binary_path, *self.version_args],
                capture_output=True,
                text=True,
                timeout=self.version_timeout,
                env=build_runtime_env(),
            )
        except subprocess.TimeoutExpired as e:
            raise BinaryError(
                f"llama-server --version timed out after {self.version_timeout}s") from e
        except OSError as e:
            raise BinaryError(f"llama-server --version could not run: {e}") from e
        if proc.returncode != 0:
            raise BinaryError(
                "llama-server --version failed with exit code "
                f"{proc.returncode}: {(proc.stderr or proc.stdout or '').strip()[:400]}")

    def expected_checksum(self) -> str:
        """The checksum to enforce for a DOWNLOADED binary.

        An explicitly configured checksum always wins. Otherwise the pinned
        default digest is used when downloading from the pinned default URL,
        so a fallback download is still verified even if no checksum was
        configured alongside a local binary path.
        """
        if self.sha256:
            return self.sha256
        if self.url == DEFAULT_BINARY_URL:
            return DEFAULT_BINARY_SHA256
        return ""

    def _verify_local_binary(self, path: str) -> None:
        """Sanity-check an operator-supplied local binary in place.

        If an explicit checksum was configured, it is enforced; otherwise the
        binary is accepted after an executable/version sanity check. The file
        is never modified or moved (only chmod'd executable if needed).
        """
        if not os.path.isfile(path):
            raise BinaryError(f"local llama-server binary not found at {path}")
        if self.sha256:
            digest = sha256_file(path)
            if digest != self.sha256:
                raise BinaryError(
                    f"local llama-server sha256 mismatch: got {digest}, "
                    f"expected {self.sha256}")
        if not _is_executable(path):
            try:
                os.chmod(path, 0o755)
            except OSError as e:
                raise BinaryError(f"local llama-server is not executable: {e}") from e
        self._sanity_check_version_at(path)

    def ensure_binary(self) -> str:
        """Return a path to a verified, executable llama-server.

        Idempotent: returns immediately if a valid cached copy exists.
        An operator-supplied local binary takes precedence and is never
        overwritten by the remote download.
        """
        # 1) Explicit local binary: use it in place, never touch the network.
        if self.local_binary:
            if os.path.isfile(self.binary_path):
                self._verify_local_binary(self.binary_path)
                logger.info("Using local llama-server at %s", self.binary_path)
                return self.binary_path
            # Local binary was requested but is absent: only fall through to
            # download when a URL/checksum pair is actually configured.
            if not self.url:
                raise BinaryError(
                    f"local llama-server binary not found at {self.binary_path} "
                    "and no download URL is configured")

        os.makedirs(self.cache_dir, exist_ok=True)

        if self.cached_binary_is_valid():
            logger.info("Using cached llama-server at %s", self.binary_path)
            return self.binary_path

        # Download to a temp file on the same filesystem/dir as the final path.
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=".llama-server-download-", dir=self.cache_dir)
        os.close(tmp_fd)
        digest = None
        try:
            last_error: Optional[Exception] = None
            for attempt in range(self.download_max_retries + 1):
                try:
                    digest = self._download_to_temp(tmp_path)
                    last_error = None
                    break
                except Exception as e:  # network/HTTP errors
                    last_error = e
                    if attempt < self.download_max_retries:
                        logger.warning(
                            "llama-server download attempt %d/%d failed: %s; retrying in %ss",
                            attempt + 1, self.download_max_retries + 1, e,
                            self.download_retry_backoff)
                        import time
                        time.sleep(self.download_retry_backoff)
            if last_error is not None:
                raise BinaryError(f"Failed to download llama-server: {last_error}") from last_error

            expected = self.expected_checksum()
            if expected and digest != expected:
                raise BinaryError(
                    f"Downloaded llama-server sha256 mismatch: got {digest}, "
                    f"expected {expected}")

            os.chmod(tmp_path, 0o755)

            # Sanity check while it's still at the temp path so a broken
            # binary never replaces a good one.
            self._sanity_check_version_at(tmp_path)

            os.replace(tmp_path, self.binary_path)  # atomic on same fs
            tmp_path = None
            try:
                # Defensive: some filesystems/umasks can drop the exec bit on
                # the rename target even though the temp file was 0o755.
                os.chmod(self.binary_path, 0o755)
            except OSError:
                pass
            try:
                st = os.stat(self.binary_path)
                with open(f"{self.binary_path}.sha256_verified", "w") as f:
                    f.write(f"{self.sha256}:{st.st_size}:{st.st_mtime_ns}")
            except OSError:
                pass
            logger.info("Installed verified llama-server at %s (sha256=%s)",
                        self.binary_path, digest)
            return self.binary_path
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _sanity_check_version_at(self, path: str) -> None:
        old = self.binary_path
        self.binary_path = path
        try:
            self._sanity_check_version()
        finally:
            self.binary_path = old


def build_binary_manager_from_config(config: dict) -> LlamaServerBinaryManager:
    """Construct a manager from the worker's merged config dict.

    Reads the ``llama_server`` section, honoring the documented keys. Env
    overrides (``LLAMA_SERVER_BINARY``, ``LLAMA_SERVER_URL``,
    ``LLAMA_SERVER_SHA256``) take precedence when set.
    """
    section = dict(config.get("llama_server") or {})
    env_binary = os.environ.get("LLAMA_SERVER_BINARY")
    config_binary = section.get("binary_path")
    explicit_path = env_binary or config_binary
    local_binary = bool(explicit_path)

    if section.get("binary_dir"):
        cache_dir = section["binary_dir"]
    elif explicit_path:
        cache_dir = os.path.dirname(explicit_path) or "."
    else:
        cache_dir = os.path.join(config.get("model_cache_dir", "/tmp/gguf_models"),
                                 "llama_server")
    binary_path = explicit_path or os.path.join(cache_dir, "llama-server")

    # Explicit checksum wins; otherwise fall back to the pinned default only
    # for the default remote binary. A local binary without an explicit
    # checksum is trusted after a version sanity check.
    explicit_sha = os.environ.get("LLAMA_SERVER_SHA256") or section.get("binary_sha256")
    if explicit_sha is not None:
        sha = str(explicit_sha).strip().lower()
    elif local_binary:
        sha = ""
    else:
        sha = DEFAULT_BINARY_SHA256

    url = os.environ.get("LLAMA_SERVER_URL") or section.get("binary_url") or DEFAULT_BINARY_URL
    download = config.get("download", {}) or {}
    return LlamaServerBinaryManager(
        url=url,
        sha256=sha,
        binary_path=binary_path,
        cache_dir=cache_dir,
        version_args=section.get("version_args") or ["--version"],
        version_timeout=float(section.get("version_timeout_seconds", 30.0)),
        download_max_retries=int(download.get("max_retries", 4)),
        download_retry_backoff=float(download.get("retry_backoff_seconds", 5.0)),
        local_binary=local_binary,
    )
