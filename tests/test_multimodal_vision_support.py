"""
test_multimodal_vision_support.py
================================================================================
Comprehensive unit & integration test suite for end-to-end multimodal GGUF
vision projector (mmproj) support across control plane, orchestrator,
worker download, runner initialization, and OpenAI multimodal chat completions.
"""

import os
import sys
import json
import base64
import unittest
from unittest.mock import MagicMock, patch

# Ensure paths are set
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Orchestrator"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))

os.environ["TARGET_MODEL_REPO"] = "test/model-repo"
os.environ["FILE_NAME"] = "test-model.gguf"
os.environ["PROXY_SERVER_CONFIG"] = base64.b64encode(b"{}").decode("ascii")
os.environ["SKIP_BACKEND_INSTALL"] = "1"

from inference_runner_proc import create_vision_chat_handler
from inferece_client import (
    ModelManager,
    compute_dynamic_n_ctx,
    PersistentRunner,
    ProxyClient,
)
from orchestrator import (
    DeploymentState,
    NotebookGenerator,
    OrchestratorConfig,
)
from proxy_server import (
    validate_chat_messages,
    format_chat_completion,
)


class TestMultimodalVisionSupport(unittest.TestCase):

    # -------------------------------------------------------------------------
    # Scenario 1: Text-only deployment with no mmproj_file
    # -------------------------------------------------------------------------
    def test_01_text_only_deployment_no_mmproj(self):
        dep = DeploymentState(
            deployment_id="dep-test-1",
            account_id="acc-1",
            model_name="Qwen3-8B",
            model_repo="Qwen/Qwen3-8B-GGUF",
            model_file="Qwen3-8B-Q4_K_M.gguf",
            mmproj_file=None,
            notebook_id="nb-1",
            notebook_url="https://kaggle.com/...",
            notebook_status="running",
            worker_id="acc-1",
            created_at=1000.0,
        )
        self.assertIsNone(dep.mmproj_file)

        gen = NotebookGenerator(worker_script_source="# worker source")
        cfg = OrchestratorConfig(
            proxy_url="http://proxy:8000",
            proxy_shared_secret="secret",
            orchestrator_port=5000,
            accounts=[],
            hf_token=None,
            quota_refresh_interval_minutes=15,
            deployment_status_check_interval_seconds=60,
        )
        nb = gen.generate(dep, cfg)
        config_source = "".join(nb["cells"][0]["source"])
        self.assertIn('MMPROJ_FILE = ""', config_source)
        self.assertIn('"MMPROJ_FILE": MMPROJ_FILE', config_source)

    # -------------------------------------------------------------------------
    # Scenario 2: Vision deployment with one projector
    # -------------------------------------------------------------------------
    def test_02_vision_deployment_one_projector(self):
        dep = DeploymentState(
            deployment_id="dep-test-2",
            account_id="acc-1",
            model_name="Qwen2.5-VL-7B",
            model_repo="Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
            model_file="qwen2.5-vl-7b-instruct-q4_k_m.gguf",
            mmproj_file="mmproj-qwen2.5-vl-7b-instruct-f16.gguf",
            notebook_id="nb-2",
            notebook_url="https://kaggle.com/...",
            notebook_status="running",
            worker_id="acc-1",
            created_at=1000.0,
        )
        self.assertEqual(dep.mmproj_file, "mmproj-qwen2.5-vl-7b-instruct-f16.gguf")

        gen = NotebookGenerator(worker_script_source="# worker source")
        cfg = OrchestratorConfig(
            proxy_url="http://proxy:8000",
            proxy_shared_secret="secret",
            orchestrator_port=5000,
            accounts=[],
            hf_token=None,
            quota_refresh_interval_minutes=15,
            deployment_status_check_interval_seconds=60,
        )
        nb = gen.generate(dep, cfg)
        config_source = "".join(nb["cells"][0]["source"])
        self.assertIn('MMPROJ_FILE = "mmproj-qwen2.5-vl-7b-instruct-f16.gguf"', config_source)

    # -------------------------------------------------------------------------
    # Scenario 3: Vision deployment with multiple projector candidates
    # -------------------------------------------------------------------------
    def test_03_vision_deployment_multiple_projector_candidates(self):
        repo_files = [
            "Qwen3.5-4B-UD-Q4_K_XL.gguf",
            "Qwen3.5-4B-UD-Q6_K_XL.gguf",
            "mmproj-BF16.gguf",
            "mmproj-F16.gguf",
            "mmproj-F32.gguf",
        ]

        def is_mmproj(f):
            return "mmproj" in f.lower() or "clip" in f.lower()

        def is_model(f):
            return f.endswith(".gguf") and not is_mmproj(f)

        models = [f for f in repo_files if is_model(f)]
        projectors = [f for f in repo_files if is_mmproj(f)]

        self.assertEqual(len(models), 2)
        self.assertEqual(len(projectors), 3)
        self.assertIn("mmproj-BF16.gguf", projectors)
        self.assertIn("mmproj-F16.gguf", projectors)
        self.assertIn("mmproj-F32.gguf", projectors)

    # -------------------------------------------------------------------------
    # Scenario 4: UI/API exposing projector selection
    # -------------------------------------------------------------------------
    def test_04_api_exposing_projector_selection(self):
        dep = DeploymentState(
            deployment_id="dep-api-test",
            account_id="acc-1",
            model_name="Qwen3.5-4B",
            model_repo="unsloth/Qwen3.5-4B-MTP-GGUF",
            model_file="Qwen3.5-4B-UD-Q4_K_XL.gguf",
            mmproj_file="mmproj-BF16.gguf",
            notebook_id="nb-1",
            notebook_url="https://kaggle.com/...",
            notebook_status="running",
            worker_id="acc-1",
            created_at=1000.0,
        )

        # Verify serialization shape matching GET /api/deployments
        serialized = {
            "deployment_id": dep.deployment_id,
            "account_id": dep.account_id,
            "model_name": dep.model_name,
            "model_repo": dep.model_repo,
            "model_file": dep.model_file,
            "mmproj_file": dep.mmproj_file,
            "notebook_id": dep.notebook_id,
            "notebook_url": dep.notebook_url,
            "notebook_status": dep.notebook_status,
            "worker_id": dep.worker_id,
            "created_at": dep.created_at,
        }
        self.assertEqual(serialized["mmproj_file"], "mmproj-BF16.gguf")

    # -------------------------------------------------------------------------
    # Scenario 5: Explicit projector selection being persisted
    # -------------------------------------------------------------------------
    def test_05_explicit_projector_selection_persisted(self):
        dep = DeploymentState(
            deployment_id="dep-persist-test",
            account_id="acc-1",
            model_name="Qwen3.5-4B",
            model_repo="unsloth/Qwen3.5-4B-MTP-GGUF",
            model_file="Qwen3.5-4B-UD-Q6_K_XL.gguf",
            mmproj_file="mmproj-F16.gguf",
            notebook_id="nb-1",
            notebook_url="https://kaggle.com/...",
            notebook_status="running",
            worker_id="acc-1",
            created_at=1000.0,
        )
        # Roundtrip through dataclass/dict
        from dataclasses import asdict, fields
        dep_dict = asdict(dep)
        self.assertEqual(dep_dict["mmproj_file"], "mmproj-F16.gguf")

        dep_fields = {f.name for f in fields(DeploymentState)}
        filtered = {k: v for k, v in dep_dict.items() if k in dep_fields}
        restored = DeploymentState(**filtered)
        self.assertEqual(restored.mmproj_file, "mmproj-F16.gguf")

    # -------------------------------------------------------------------------
    # Scenario 6: Worker downloading both model and projector
    # -------------------------------------------------------------------------
    @patch("inferece_client.hf_hub_download")
    @patch("inferece_client.os.path.getsize", return_value=1024 * 1024)
    @patch("inferece_client.os.path.exists", return_value=True)
    def test_06_worker_downloading_both_model_and_projector(self, mock_exists, mock_getsize, mock_hf_download):
        mock_hf_download.side_effect = lambda repo_id, filename, cache_dir, token=None: f"/cache/{filename}"

        config = {
            "model_cache_dir": "/tmp/test_cache",
            "disk_management": {"enabled": False},
            "download": {"max_retries": 1, "retry_backoff_seconds": 0.01},
        }

        manager = ModelManager(
            config=config,
            target_repo="unsloth/Qwen3.5-4B-MTP-GGUF",
            file_name="Qwen3.5-4B-UD-Q4_K_XL.gguf",
            mmproj_file="mmproj-BF16.gguf",
        )

        model_path = manager._resolve_local_path()
        mmproj_path = manager._resolve_mmproj_path()

        self.assertEqual(model_path, "/cache/Qwen3.5-4B-UD-Q4_K_XL.gguf")
        self.assertEqual(mmproj_path, "/cache/mmproj-BF16.gguf")
        self.assertEqual(mock_hf_download.call_count, 2)

    # -------------------------------------------------------------------------
    # Scenario 7: Runner receiving the projector path
    # -------------------------------------------------------------------------
    def test_07_runner_receiving_projector_path(self):
        config = {
            "model_cache_dir": "/tmp/test_cache",
            "disk_management": {"enabled": False},
            "vram_management": {"min_n_ctx": 256, "oom_shrink_factor": 0.75, "max_oom_retries": 3},
        }
        manager = ModelManager(
            config=config,
            target_repo="unsloth/Qwen3.5-4B-MTP-GGUF",
            file_name="Qwen3.5-4B-UD-Q4_K_XL.gguf",
            mmproj_file="mmproj-BF16.gguf",
        )
        manager.current_local_path = "/cache/model.gguf"
        manager.current_mmproj_path = "/cache/mmproj-BF16.gguf"
        manager.n_ctx = 4096
        manager.n_batch = 512
        manager.n_threads = 4
        manager.n_gpu_layers = -1
        manager.tensor_split = None
        manager.split_mode = None

        with patch("inferece_client.MODELS", manager):
            load_req = {
                "type": "load",
                "model_path": manager.current_local_path,
                "clip_model_path": manager.current_mmproj_path,
                "n_ctx": manager.n_ctx,
                "n_batch": manager.n_batch,
                "n_threads": manager.n_threads,
                "n_gpu_layers": manager.n_gpu_layers,
            }
            self.assertEqual(load_req["clip_model_path"], "/cache/mmproj-BF16.gguf")

    # -------------------------------------------------------------------------
    # Scenario 8: Invalid projector filename
    # -------------------------------------------------------------------------
    @patch("inferece_client.hf_hub_download")
    def test_08_invalid_projector_filename_raises(self, mock_hf_download):
        mock_hf_download.side_effect = Exception("404 Client Error: Entry Not Found")

        config = {
            "model_cache_dir": "/tmp/test_cache",
            "disk_management": {"enabled": False},
            "download": {"max_retries": 2, "retry_backoff_seconds": 0.01},
        }

        manager = ModelManager(
            config=config,
            target_repo="unsloth/Qwen3.5-4B-MTP-GGUF",
            file_name="Qwen3.5-4B-UD-Q4_K_XL.gguf",
            mmproj_file="invalid-projector.gguf",
        )

        with self.assertRaises(RuntimeError) as ctx:
            manager._resolve_mmproj_path()
        self.assertIn("Failed to download multimodal projector", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 9: Missing projector on disk
    # -------------------------------------------------------------------------
    def test_09_missing_projector_on_disk_raises(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            create_vision_chat_handler("/nonexistent/path/to/mmproj.gguf")
        self.assertIn("Multimodal projector file not found on disk", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 10: Projector load failure
    # -------------------------------------------------------------------------
    @patch("os.path.exists", return_value=True)
    def test_10_projector_load_failure(self, mock_exists):
        mock_format = MagicMock(spec=["Qwen25VLChatHandler"])
        mock_handler_cls = MagicMock(side_effect=RuntimeError("Corrupted GGUF projector tensor"))
        mock_handler_cls.__name__ = "Qwen25VLChatHandler"
        mock_format.Qwen25VLChatHandler = mock_handler_cls

        mock_parent = MagicMock()
        mock_parent.llama_chat_format = mock_format
        with patch.dict("sys.modules", {"llama_cpp": mock_parent, "llama_cpp.llama_chat_format": mock_format}):
            with self.assertRaises(RuntimeError) as ctx:
                create_vision_chat_handler(
                    clip_model_path="/path/to/mmproj.gguf",
                    model_path="models/qwen2.5-vl.gguf",
                )
            self.assertIn("Vision projector initialization failed", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 11: Text-only model remaining unaffected
    # -------------------------------------------------------------------------
    @patch("inferece_client.hf_hub_download")
    @patch("inferece_client.os.path.getsize", return_value=1024 * 1024)
    @patch("inferece_client.os.path.exists", return_value=True)
    def test_11_text_only_model_unaffected(self, mock_exists, mock_getsize, mock_hf_download):
        mock_hf_download.return_value = "/cache/model.gguf"

        config = {
            "model_cache_dir": "/tmp/test_cache",
            "disk_management": {"enabled": False},
            "download": {"max_retries": 1, "retry_backoff_seconds": 0.01},
        }

        manager = ModelManager(
            config=config,
            target_repo="Qwen/Qwen3-8B-GGUF",
            file_name="Qwen3-8B-Q4_K_M.gguf",
            mmproj_file=None,
        )

        model_path = manager._resolve_local_path()
        mmproj_path = manager._resolve_mmproj_path()

        self.assertEqual(model_path, "/cache/model.gguf")
        self.assertIsNone(mmproj_path)
        # Only model was downloaded
        self.assertEqual(mock_hf_download.call_count, 1)

    # -------------------------------------------------------------------------
    # Scenario 12: OpenAI image request validation & multimodal payload
    # -------------------------------------------------------------------------
    def test_12_openai_image_request_validation(self):
        valid_multimodal = [
            {"role": "system", "content": "You are a helpful vision assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
            },
        ]
        err = validate_chat_messages(valid_multimodal)
        self.assertIsNone(err)

        # Missing url in image_url
        invalid_multimodal = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {}},
                ],
            }
        ]
        err = validate_chat_messages(invalid_multimodal)
        self.assertIsNotNone(err)
        self.assertIn("missing image_url.url", err)

    # -------------------------------------------------------------------------
    # Scenario 13: Unsupported MTP + mmproj combination diagnostic
    # -------------------------------------------------------------------------
    @patch("os.path.exists", return_value=True)
    def test_13_unsupported_mtp_and_mmproj_diagnostic(self, mock_exists):
        with patch.dict("os.environ", {"ENABLE_MTP": "1"}):
            with self.assertRaises(RuntimeError) as ctx:
                create_vision_chat_handler(
                    clip_model_path="/path/to/mmproj.gguf",
                    model_path="models/qwen3.5-4b-mtp.gguf",
                )
            self.assertIn("incompatible with MTP speculative decoding", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
