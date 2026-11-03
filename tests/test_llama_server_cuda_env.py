"""
test_llama_server_cuda_env.py
================================================================================
Unit tests for the worker's CUDA-runtime environment handling.

The pinned llama-server binary is CUDA-12-linked. On a CUDA-13 Kaggle image the
CUDA 12 runtime only exists inside pip ``nvidia/*/lib`` packages, which are not
on the loader path; without augmenting ``LD_LIBRARY_PATH`` the version check and
the server itself exit 127 ("libcudart.so.12: cannot open shared object file").

Covers:
  * dynamic CUDA library-dir discovery from a fake site-packages tree
  * ``build_runtime_env`` prepending/deduping ``LD_LIBRARY_PATH`` and preserving
    pre-existing entries
  * no CUDA dirs -> env untouched, warning logged, no raise
  * ``_sanity_check_version`` runs with the discovered dirs in ``env``
  * ``LlamaServerSupervisor._spawn`` passes the discovered dirs to ``Popen`` and
    lets an explicit ``self.env`` override them
  * a cached hash-valid binary whose exec bit was cleared is chmod'd back to
    0o755 (never 0o777) and considered valid without a re-download
"""

import hashlib
import os
import stat
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

import llama_server_binary as lsb  # noqa: E402
from llama_server_binary import (  # noqa: E402
    LlamaServerBinaryManager,
    build_runtime_env,
    discover_cuda_library_dirs,
    sha256_file,
)
from llama_server_supervisor import LlamaServerSupervisor  # noqa: E402

PAYLOAD = b"#!/bin/sh\necho 'llama-server test'\n"
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class _FakeResponse:
    def __init__(self, content, status=200):
        self._content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1024):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeSession:
    def __init__(self, content):
        self.content = content
        self.calls = 0

    def get(self, url, stream=True, timeout=None):
        self.calls += 1
        return _FakeResponse(self.content)


def _make_manager(tmpdir, content=PAYLOAD, sha=PAYLOAD_SHA, **kwargs):
    session = _FakeSession(content)
    mgr = LlamaServerBinaryManager(
        url="http://example.test/llama-server",
        sha256=sha,
        binary_path=os.path.join(tmpdir, "llama-server"),
        cache_dir=tmpdir,
        version_timeout=2.0,
        session=session,
        **kwargs,
    )
    return mgr, session


def _sup(**kwargs):
    defaults = dict(
        binary_path="/tmp/llama-server",
        model_path="/tmp/model.gguf",
        build_flags=["--n-gpu-layers", "99"],
        port=9999,
        startup_timeout=1.0,
    )
    defaults.update(kwargs)
    return LlamaServerSupervisor(**defaults)


class _FakeSiteRoot:
    """Context manager patching site/sysconfig so discovery only sees a root."""

    def __init__(self, root):
        self.root = root
        self._patches = []

    def __enter__(self):
        self._patches = [
            patch("site.getsitepackages", return_value=[self.root]),
            patch("site.getusersitepackages", return_value=""),
            patch("sysconfig.get_paths", return_value={"purelib": "", "platlib": ""}),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


class TestDiscoverCudaDirs(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="fake-site-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.root, ignore_errors=True)

    def _make_nvidia_tree(self):
        cudart = os.path.join(self.root, "nvidia", "cuda_runtime", "lib")
        cublas = os.path.join(self.root, "nvidia", "cublas", "lib")
        decoy = os.path.join(self.root, "nvidia", "cufft", "lib")
        for d in (cudart, cublas, decoy):
            os.makedirs(d)
        open(os.path.join(cudart, "libcudart.so.12"), "w").close()
        open(os.path.join(cublas, "libcublas.so.12"), "w").close()
        return cudart, cublas, decoy

    def test_discovers_nvidia_lib_dirs_and_frontloads_needed(self):
        cudart, cublas, decoy = self._make_nvidia_tree()
        with _FakeSiteRoot(self.root):
            dirs = discover_cuda_library_dirs()
        self.assertIn(cudart, dirs)
        self.assertIn(cublas, dirs)
        self.assertIn(decoy, dirs)
        # Dirs holding a needed CUDA-12 soname are ordered ahead of others.
        self.assertLess(dirs.index(cudart), dirs.index(decoy))
        self.assertLess(dirs.index(cublas), dirs.index(decoy))
        # Deduped.
        self.assertEqual(len(dirs), len(set(dirs)))

    def test_torch_lib_included_when_present(self):
        torch_lib = os.path.join(self.root, "torch", "lib")
        os.makedirs(torch_lib)
        with _FakeSiteRoot(self.root):
            dirs = discover_cuda_library_dirs()
        self.assertIn(torch_lib, dirs)

    def test_never_raises_on_broken_site(self):
        with patch("site.getsitepackages", side_effect=RuntimeError("boom")), \
             patch("sysconfig.get_paths", side_effect=RuntimeError("boom")):
            dirs = discover_cuda_library_dirs()
        self.assertIsInstance(dirs, list)


class TestBuildRuntimeEnv(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="fake-site-")
        self.cudart = os.path.join(self.root, "nvidia", "cuda_runtime", "lib")
        self.cublas = os.path.join(self.root, "nvidia", "cublas", "lib")
        for d in (self.cudart, self.cublas):
            os.makedirs(d)
        open(os.path.join(self.cudart, "libcudart.so.12"), "w").close()
        open(os.path.join(self.cublas, "libcublas.so.12"), "w").close()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.root, ignore_errors=True)

    def test_prepends_dedupes_and_preserves_existing(self):
        base = {"LD_LIBRARY_PATH": f"{self.cudart}:/opt/existing", "PATH": "/x"}
        with _FakeSiteRoot(self.root):
            env = build_runtime_env(base)
        parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
        self.assertIn(self.cudart, parts)
        self.assertIn(self.cublas, parts)
        self.assertEqual(parts[-1], "/opt/existing")
        # Discovered dirs are prepended (come before the pre-existing entry).
        self.assertLess(parts.index(self.cublas), parts.index("/opt/existing"))
        # Deduped: cudart appeared in both the base env and discovery.
        self.assertEqual(len(parts), len(set(parts)))
        self.assertEqual(env["PATH"], "/x")

    def test_sets_ld_library_path_when_absent(self):
        with _FakeSiteRoot(self.root):
            env = build_runtime_env({"PATH": "/x"})
        self.assertIn("LD_LIBRARY_PATH", env)
        self.assertIn(self.cublas, env["LD_LIBRARY_PATH"].split(os.pathsep))

    def test_no_cuda_dirs_leaves_env_untouched_and_warns(self):
        with patch.object(lsb, "discover_cuda_library_dirs", return_value=[]), \
                self.assertLogs("worker.llama_server_binary", level="WARNING"):
            env = build_runtime_env({"LD_LIBRARY_PATH": "/keep/me"})
        self.assertEqual(env["LD_LIBRARY_PATH"], "/keep/me")
        with patch.object(lsb, "discover_cuda_library_dirs", return_value=[]):
            env2 = build_runtime_env({})
        self.assertNotIn("LD_LIBRARY_PATH", env2)


class TestSanityCheckUsesRuntimeEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="llama-cuda-test-")
        self.fake_dir = os.path.join(self.tmp, "nvidia", "cuda_runtime", "lib")
        os.makedirs(self.fake_dir)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sanity_check_passes_env_with_discovered_dirs(self):
        mgr, _ = _make_manager(self.tmp)
        ok = MagicMock()
        ok.returncode = 0
        with patch.object(lsb, "discover_cuda_library_dirs",
                          return_value=[self.fake_dir]), \
                patch("llama_server_binary.subprocess.run", return_value=ok) as run:
            mgr._sanity_check_version()
        run.assert_called_once()
        env = run.call_args.kwargs["env"]
        self.assertIn(self.fake_dir, env["LD_LIBRARY_PATH"].split(os.pathsep))


class TestSupervisorSpawnEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="llama-spawn-test-")
        self.fake_dir = os.path.join(self.tmp, "nvidia", "cublas", "lib")
        os.makedirs(self.fake_dir)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_spawn(self, sup):
        fake_proc = MagicMock()
        fake_proc.pid = 4242
        fake_proc.stdout = None
        fake_proc.stderr = None
        with patch("llama_server_supervisor.subprocess.Popen", return_value=fake_proc) as popen, \
                patch.object(LlamaServerSupervisor, "_start_log_drainers", lambda self: None), \
                patch.object(lsb, "discover_cuda_library_dirs", return_value=[self.fake_dir]):
            sup._spawn()
        return popen.call_args.kwargs["env"]

    def test_spawn_env_includes_discovered_dirs(self):
        env = self._run_spawn(_sup())
        self.assertIn(self.fake_dir, env["LD_LIBRARY_PATH"].split(os.pathsep))

    def test_explicit_env_overrides_discovered(self):
        env = self._run_spawn(_sup(env={"LD_LIBRARY_PATH": "/explicit/only"}))
        self.assertEqual(env["LD_LIBRARY_PATH"], "/explicit/only")


class TestCachedBinaryChmod(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="llama-chmod-test-")
        self._version_patch = patch.object(
            LlamaServerBinaryManager, "_sanity_check_version", lambda self: None)
        self._version_patch.start()
        self.addCleanup(self._version_patch.stop)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cleared_exec_bit_is_restored_without_redownload(self):
        mgr, session = _make_manager(self.tmp)
        path = mgr.ensure_binary()
        self.assertEqual(session.calls, 1)

        # Simulate the reported "Permission denied": the cached file exists and
        # is hash-valid, but the exec bit was lost.
        os.chmod(path, 0o644)
        self.assertFalse(os.stat(path).st_mode & stat.S_IXUSR)

        self.assertTrue(mgr.cached_binary_is_valid())
        mode = stat.S_IMODE(os.stat(path).st_mode)
        self.assertTrue(mode & stat.S_IXUSR)
        self.assertEqual(mode, 0o755)
        self.assertNotEqual(mode, 0o777)

        # No re-download: the cache is reused.
        self.assertEqual(mgr.ensure_binary(), path)
        self.assertEqual(session.calls, 1)
        self.assertEqual(sha256_file(path), PAYLOAD_SHA)

    def test_downloaded_binary_is_0755(self):
        mgr, _ = _make_manager(self.tmp)
        path = mgr.ensure_binary()
        mode = stat.S_IMODE(os.stat(path).st_mode)
        self.assertEqual(mode, 0o755)
        self.assertNotEqual(mode, 0o777)


if __name__ == "__main__":
    unittest.main()
