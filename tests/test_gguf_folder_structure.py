"""
tests/test_gguf_folder_structure.py
================================================================================
Regression suite for HuggingFace repos that group their GGUF quants into
subfolders (e.g. unsloth/Qwen4-35B-A3B-GGUF, where every quantization is a
directory such as ``UD-Q4_K_M/`` and each large model is split into shards).

Covers:
  1. HuggingFaceService.list_repo_files recurses into subfolders
     (``?recursive=true``), keeps nested paths, excludes directories and
     non-``.gguf`` files, de-duplicates, and follows ``Link`` pagination.
  2. The legacy ``{"siblings": [...]}`` envelope is still accepted.
  3. The bounded LRU cache short-circuits a repeat listing.
  4. split_gguf_part_names derives the ordered shard names from any part.
  5. ModelManager._resolve_local_path downloads EVERY shard and returns the
     first shard so llama-server can auto-load the siblings.
"""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Orchestrator"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))

# The worker validates these at import time; set them (without clobbering the
# values other test modules may have set) before importing it.
os.environ.setdefault("TARGET_MODEL_REPO", "test/model")
os.environ.setdefault("FILE_NAME", "model.gguf")
os.environ["SKIP_BACKEND_INSTALL"] = "1"
os.environ.setdefault(
    "WORKER_CONFIG_PATH",
    os.path.join(PROJECT_ROOT, "Proxy-Client", "inference_server_config.json"),
)

import inferece_client as w  # noqa: E402
from Orchestrator.deployment import HuggingFaceService  # noqa: E402


# --------------------------------------------------------------------------- #
# Fake httpx client for the HF tree endpoint
# --------------------------------------------------------------------------- #

class _FakeResponse:
    def __init__(self, payload, link=None):
        self._payload = payload
        self.headers = {"link": link} if link else {}

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeClient:
    is_closed = False

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def get(self, url, headers=None):
        self.calls.append(url)
        if not self._responses:
            raise AssertionError("unexpected extra HF tree request")
        return self._responses.pop(0)


class TestHuggingFaceRecursiveListing(unittest.TestCase):
    def test_recurses_into_subfolders_and_filters(self):
        payload = [
            {"type": "directory", "path": "UD-Q4_K_M"},
            {"type": "directory", "path": "engram"},
            {"type": "file", "path": "UD-Q4_K_M/a-00001-of-00002.gguf", "size": 1},
            {"type": "file", "path": "UD-Q4_K_M/a-00002-of-00002.gguf", "size": 2},
            {"type": "file", "path": "mmproj-F16.gguf", "size": 3},
            {"type": "file", "path": "README.md"},
            {"type": "file", "path": "engram/weights.gguf_file"},
            {"type": "file", "path": "UD-Q4_K_M/a-00001-of-00002.gguf"},  # dup
        ]
        fake = _FakeClient([_FakeResponse(payload)])
        hf = HuggingFaceService()
        hf._client = fake

        files = asyncio.run(hf.list_repo_files("unsloth/Qwen4-35B-A3B-GGUF"))

        self.assertEqual(
            files,
            [
                "UD-Q4_K_M/a-00001-of-00002.gguf",
                "UD-Q4_K_M/a-00002-of-00002.gguf",
                "mmproj-F16.gguf",
            ],
        )
        # The nested listing MUST request the recursive tree.
        self.assertTrue(fake.calls[0].endswith("/tree/main?recursive=true"))
        self.assertEqual(len(fake.calls), 1)

    def test_follows_link_pagination(self):
        page1 = [
            {"type": "file", "path": "Q8_0/a-00001-of-00002.gguf"},
        ]
        page2 = [
            {"type": "file", "path": "Q8_0/a-00002-of-00002.gguf"},
        ]
        # The Link header advertises the continuation page relative to the host.
        next_url = "https://huggingface.co/api/models/org/repo/tree/main?recursive=true&cursor=abc"
        fake = _FakeClient([
            _FakeResponse(page1, link=f'<{next_url}>; rel="next"'),
            _FakeResponse(page2),
        ])
        hf = HuggingFaceService()
        hf._client = fake

        files = asyncio.run(hf.list_repo_files("org/repo"))

        self.assertEqual(
            files,
            ["Q8_0/a-00001-of-00002.gguf", "Q8_0/a-00002-of-00002.gguf"],
        )
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[1], next_url)

    def test_legacy_siblings_envelope_supported(self):
        payload = {"siblings": [{"rfilename": "root.gguf"}, {"rfilename": "x.md"}]}
        fake = _FakeClient([_FakeResponse(payload)])
        hf = HuggingFaceService()
        hf._client = fake

        files = asyncio.run(hf.list_repo_files("org/repo"))
        self.assertEqual(files, ["root.gguf"])

    def test_repeat_listing_uses_cache(self):
        payload = [{"type": "file", "path": "UD-Q4_K_M/a.gguf"}]
        fake = _FakeClient([_FakeResponse(payload)])
        hf = HuggingFaceService()
        hf._client = fake

        first = asyncio.run(hf.list_repo_files("org/repo"))
        second = asyncio.run(hf.list_repo_files("org/repo"))
        self.assertEqual(first, second)
        self.assertEqual(len(fake.calls), 1)


class TestSplitGgufPartNames(unittest.TestCase):
    def test_non_split_name_unchanged(self):
        self.assertEqual(w.split_gguf_part_names("sub/model.gguf"), ["sub/model.gguf"])

    def test_first_shard_expands_to_all_parts(self):
        parts = w.split_gguf_part_names("UD-Q4_K_M/q-00001-of-00002.gguf")
        self.assertEqual(
            parts,
            [
                "UD-Q4_K_M/q-00001-of-00002.gguf",
                "UD-Q4_K_M/q-00002-of-00002.gguf",
            ],
        )

    def test_any_shard_normalises_to_full_ordered_list(self):
        # Selecting the LAST shard still yields every part, in order.
        parts = w.split_gguf_part_names("UD-Q4_K_M/q-00002-of-00002.gguf")
        self.assertEqual(parts[0], "UD-Q4_K_M/q-00001-of-00002.gguf")
        self.assertEqual(parts[1], "UD-Q4_K_M/q-00002-of-00002.gguf")

    def test_preserves_index_zero_padding_width(self):
        self.assertEqual(
            w.split_gguf_part_names("m-1-of-3.gguf"),
            ["m-1-of-3.gguf", "m-2-of-3.gguf", "m-3-of-3.gguf"],
        )

    def test_single_part_total_is_not_split(self):
        self.assertEqual(
            w.split_gguf_part_names("m-00001-of-00001.gguf"),
            ["m-00001-of-00001.gguf"],
        )


class TestModelManagerDownloadsAllShards(unittest.TestCase):
    def _manager(self, tmpdir, file_name):
        cfg = json.loads(json.dumps(w.CONFIG))
        cfg["model_cache_dir"] = tmpdir
        cfg["disk_management"]["enabled"] = False
        return w.ModelManager(cfg, "org/repo", file_name)

    def test_downloads_every_shard_and_returns_first(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = self._manager(tmpdir, "UD-Q4_K_M/q-00001-of-00002.gguf")
            downloaded = []

            def fake_download(repo_id, filename, cache_dir=None, token=None):
                downloaded.append(filename)
                path = os.path.join(cache_dir, filename.replace("/", "__"))
                with open(path, "w") as f:
                    f.write("x")
                return path

            with patch("inferece_client.hf_hub_download", side_effect=fake_download):
                resolved = mgr._resolve_local_path()

            self.assertEqual(
                downloaded,
                [
                    "UD-Q4_K_M/q-00001-of-00002.gguf",
                    "UD-Q4_K_M/q-00002-of-00002.gguf",
                ],
            )
            # llama-server is pointed at the FIRST shard; it derives the rest.
            self.assertEqual(
                resolved, os.path.join(tmpdir, "UD-Q4_K_M__q-00001-of-00002.gguf")
            )
            # Both shards are recorded in the disk cache.
            self.assertIn("org/repo/UD-Q4_K_M/q-00001-of-00002.gguf", mgr.disk_cache.entries)
            self.assertIn("org/repo/UD-Q4_K_M/q-00002-of-00002.gguf", mgr.disk_cache.entries)

    def test_single_file_uses_single_download(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = self._manager(tmpdir, "model.gguf")
            calls = []

            def fake_download(repo_id, filename, cache_dir=None, token=None):
                calls.append(filename)
                path = os.path.join(cache_dir, filename)
                with open(path, "w") as f:
                    f.write("x")
                return path

            with patch("inferece_client.hf_hub_download", side_effect=fake_download):
                resolved = mgr._resolve_local_path()

            self.assertEqual(calls, ["model.gguf"])
            self.assertEqual(resolved, os.path.join(tmpdir, "model.gguf"))


if __name__ == "__main__":
    unittest.main()
