"""
test_llama_server_binary.py
================================================================================
Focused unit tests for Proxy-Client/llama_server_binary.py.

Covers the download/verify/cache contract without any real network access:
  * valid cached binary is reused (no re-download)
  * corrupt cached binary is rejected and re-downloaded
  * hash mismatch aborts before install and cleans up the temp file
  * streamed download hashes while writing and installs atomically
  * chmod makes the binary executable
  * --version sanity-check failure aborts
  * config/env resolution of URL, digest, and paths
"""

import base64
import hashlib
import os
import stat
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

from llama_server_binary import (  # noqa: E402
    DEFAULT_BINARY_SHA256,
    DEFAULT_BINARY_URL,
    BinaryError,
    LlamaServerBinaryManager,
    build_binary_manager_from_config,
    sha256_file,
)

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


class TestBinaryManager(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="llama-bin-test-")
        # By default pretend --version succeeds.
        self._version_patch = patch.object(
            LlamaServerBinaryManager, "_sanity_check_version", lambda self: None)
        self._version_patch.start()
        self.addCleanup(self._version_patch.stop)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ensure_downloads_verifies_chmods(self):
        mgr, session = _make_manager(self.tmp)
        path = mgr.ensure_binary()
        self.assertEqual(path, mgr.binary_path)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(sha256_file(path), PAYLOAD_SHA)
        self.assertTrue(os.stat(path).st_mode & stat.S_IXUSR)
        self.assertEqual(session.calls, 1)
        self.assertFalse(os.path.exists(mgr.binary_path + ".tmp"))

    def test_cached_valid_binary_not_redownloaded(self):
        mgr, session = _make_manager(self.tmp)
        mgr.ensure_binary()
        self.assertEqual(session.calls, 1)
        # Second call must reuse the cache.
        mgr.ensure_binary()
        self.assertEqual(session.calls, 1)

    def test_cached_binary_stamp_avoids_rehash(self):
        mgr, session = _make_manager(self.tmp)
        path = mgr.ensure_binary()
        stamp_path = f"{path}.sha256_verified"
        self.assertTrue(os.path.isfile(stamp_path))
        with patch("llama_server_binary.sha256_file", side_effect=AssertionError("should use stamp")):
            self.assertTrue(mgr.cached_binary_is_valid())

    def test_corrupt_cache_triggers_redownload(self):
        # Pre-place a corrupt (wrong-hash) file at the destination.
        dest = os.path.join(self.tmp, "llama-server")
        with open(dest, "wb") as f:
            f.write(b"corrupt")
        mgr, session = _make_manager(self.tmp)
        self.assertFalse(mgr.cached_binary_is_valid())
        path = mgr.ensure_binary()
        self.assertEqual(session.calls, 1)
        self.assertEqual(sha256_file(path), PAYLOAD_SHA)

    def test_hash_mismatch_aborts_and_cleans_temp(self):
        mgr, session = _make_manager(self.tmp, sha="0" * 64)
        with self.assertRaises(BinaryError):
            mgr.ensure_binary()
        self.assertFalse(os.path.exists(mgr.binary_path))
        leftovers = [f for f in os.listdir(self.tmp) if f.startswith(".llama-server-download-")]
        self.assertEqual(leftovers, [])

    def test_version_sanity_failure_aborts(self):
        self._version_patch.stop()
        mgr, session = _make_manager(self.tmp)
        with patch.object(LlamaServerBinaryManager, "_sanity_check_version",
                          side_effect=BinaryError("boom")):
            with self.assertRaises(BinaryError):
                mgr.ensure_binary()
        self.assertFalse(os.path.exists(mgr.binary_path))

    def test_no_leftover_partial_on_download_failure(self):
        class FailingSession:
            def get(self, url, stream=True, timeout=None):
                raise RuntimeError("network down")

        mgr = LlamaServerBinaryManager(
            url="http://example.test/x", sha256=PAYLOAD_SHA,
            binary_path=os.path.join(self.tmp, "llama-server"),
            cache_dir=self.tmp, session=FailingSession(),
            download_max_retries=0, download_retry_backoff=0.0)
        with self.assertRaises(BinaryError):
            mgr.ensure_binary()
        leftovers = [f for f in os.listdir(self.tmp) if f.startswith(".llama-server-download-")]
        self.assertEqual(leftovers, [])


class TestBinaryConfigResolution(unittest.TestCase):
    def test_defaults(self):
        mgr = build_binary_manager_from_config({})
        self.assertEqual(mgr.url, DEFAULT_BINARY_URL)
        self.assertEqual(mgr.sha256, DEFAULT_BINARY_SHA256)

    def test_config_section_override(self):
        cfg = {
            "model_cache_dir": "/tmp/xyz",
            "llama_server": {
                "binary_url": "http://other.test/bin",
                "binary_sha256": "a" * 64,
                "binary_path": "/tmp/xyz/bin/llama-server",
            },
            "download": {"max_retries": 7, "retry_backoff_seconds": 1.5},
        }
        mgr = build_binary_manager_from_config(cfg)
        self.assertEqual(mgr.url, "http://other.test/bin")
        self.assertEqual(mgr.sha256, "a" * 64)
        self.assertEqual(mgr.binary_path, "/tmp/xyz/bin/llama-server")
        self.assertEqual(mgr.cache_dir, "/tmp/xyz/bin")
        self.assertEqual(mgr.download_max_retries, 7)

    def test_env_override_wins(self):
        cfg = {"llama_server": {"binary_url": "http://config.test",
                                "binary_sha256": "b" * 64}}
        env = {"LLAMA_SERVER_URL": "http://env.test", "LLAMA_SERVER_SHA256": "c" * 64}
        with patch.dict(os.environ, env, clear=False):
            mgr = build_binary_manager_from_config(cfg)
        self.assertEqual(mgr.url, "http://env.test")
        self.assertEqual(mgr.sha256, "c" * 64)

    def test_explicit_local_path_is_local_and_unpinned(self):
        cfg = {"llama_server": {"binary_path": "/opt/bin/llama-server"}}
        mgr = build_binary_manager_from_config(cfg)
        self.assertTrue(mgr.local_binary)
        self.assertEqual(mgr.sha256, "")  # not pinned to default remote digest
        self.assertEqual(mgr.binary_path, "/opt/bin/llama-server")

    def test_env_local_binary_wins(self):
        with patch.dict(os.environ, {"LLAMA_SERVER_BINARY": "/env/llama-server"}, clear=False):
            mgr = build_binary_manager_from_config({"llama_server": {}})
        self.assertTrue(mgr.local_binary)
        self.assertEqual(mgr.binary_path, "/env/llama-server")

    def test_custom_checksum_preserved_for_local(self):
        cfg = {"llama_server": {"binary_path": "/opt/bin/llama-server",
                                "binary_sha256": "d" * 64}}
        mgr = build_binary_manager_from_config(cfg)
        self.assertTrue(mgr.local_binary)
        self.assertEqual(mgr.sha256, "d" * 64)


class TestLocalBinaryBehavior(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="llama-local-test-")
        self._version_patch = patch.object(
            LlamaServerBinaryManager, "_sanity_check_version", lambda self: None)
        self._version_patch.start()
        self.addCleanup(self._version_patch.stop)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _local_manager(self, content=PAYLOAD, sha=""):
        path = os.path.join(self.tmp, "llama-server")
        with open(path, "wb") as f:
            f.write(content)
        os.chmod(path, 0o755)
        return LlamaServerBinaryManager(
            url="http://example.test/remote", sha256=sha, binary_path=path,
            cache_dir=self.tmp, local_binary=True, version_timeout=2.0,
            session=_FakeSession(b"SHOULD-NOT-BE-DOWNLOADED"))

    def test_local_binary_used_without_download(self):
        mgr = self._local_manager()
        path = mgr.ensure_binary()
        self.assertEqual(path, mgr.binary_path)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), PAYLOAD)  # not overwritten by remote
        self.assertEqual(mgr.session.calls, 0)

    def test_local_binary_with_custom_checksum_enforced(self):
        mgr = self._local_manager(sha=PAYLOAD_SHA)
        self.assertEqual(mgr.ensure_binary(), mgr.binary_path)

    def test_local_binary_custom_checksum_mismatch_rejected(self):
        mgr = self._local_manager(sha="f" * 64)
        with self.assertRaises(BinaryError):
            mgr.ensure_binary()

    def test_local_binary_missing_raises_without_url(self):
        mgr = LlamaServerBinaryManager(
            url="", sha256="", binary_path=os.path.join(self.tmp, "nope"),
            cache_dir=self.tmp, local_binary=True)
        with self.assertRaises(BinaryError):
            mgr.ensure_binary()

    def test_missing_local_binary_falls_back_to_pinned_default_digest(self):
        """Regression: a local binary path with no explicit checksum must not
        download-and-then-always-fail; the pinned default digest is applied
        when fetching the default URL."""
        mgr = LlamaServerBinaryManager(
            url=DEFAULT_BINARY_URL, sha256="",
            binary_path=os.path.join(self.tmp, "llama-server"),
            cache_dir=self.tmp, local_binary=True, version_timeout=2.0,
            session=_FakeSession(b"wrong-content"))
        self.assertEqual(mgr.expected_checksum(), DEFAULT_BINARY_SHA256)
        with self.assertRaises(BinaryError):
            mgr.ensure_binary()

    def test_missing_local_binary_custom_url_without_checksum_logs_no_pin(self):
        mgr = LlamaServerBinaryManager(
            url="http://custom.test/llama-server", sha256="",
            binary_path=os.path.join(self.tmp, "llama-server"),
            cache_dir=self.tmp, local_binary=True)
        self.assertEqual(mgr.expected_checksum(), "")


if __name__ == "__main__":
    unittest.main()