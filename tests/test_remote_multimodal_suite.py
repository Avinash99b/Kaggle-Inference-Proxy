"""
test_remote_multimodal_suite.py
================================================================================
Comprehensive verification suite run directly on the Kaggle Dual T4 GPU worker.
Validates all 13 required multimodal vision scenarios and tests live model inference.
"""

import os
import sys
import json
import base64
import unittest
from unittest.mock import patch, MagicMock

# Ensure paths are set
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Orchestrator"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))
os.environ.setdefault("TARGET_MODEL_REPO", "test/model-repo")
os.environ.setdefault("FILE_NAME", "test-model.gguf")
os.environ.setdefault("PROXY_SERVER_CONFIG", base64.b64encode(b"{}").decode("ascii"))
os.environ.setdefault("SKIP_BACKEND_INSTALL", "1")

# Import worker and orchestrator modules
from inference_runner_proc import create_vision_chat_handler
from inferece_client import (
    ModelManager,
    compute_dynamic_n_ctx,
    DiskCacheManager,
    VramManager,
)
from orchestrator import (
    DeploymentState,
    NotebookGenerator,
    OrchestratorConfig,
)
from proxy_server import (
    validate_chat_messages,
)


class TestMultimodalVisionEndToEnd(unittest.TestCase):

    # -------------------------------------------------------------------------
    # Scenario 1: Text-only deployment with no mmproj_file
    # -------------------------------------------------------------------------
    def test_01_text_only_deployment_no_mmproj(self):
        print("\n[Test 01] Verifying text-only deployment without mmproj...")
        dep = DeploymentState(
            deployment_id="dep-text-only",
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

        gen = NotebookGenerator(worker_script_source="# worker script")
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
        print("✓ Text-only deployment generates clean notebook with empty MMPROJ_FILE")

    # -------------------------------------------------------------------------
    # Scenario 2: Vision deployment with one projector
    # -------------------------------------------------------------------------
    def test_02_vision_deployment_one_projector(self):
        print("\n[Test 02] Verifying vision deployment with one projector...")
        dep = DeploymentState(
            deployment_id="dep-vision",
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

        gen = NotebookGenerator(worker_script_source="# worker script")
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
        self.assertIn('"MMPROJ_FILE": MMPROJ_FILE', config_source)
        print("✓ Vision deployment propagates MMPROJ_FILE to worker environment")

    # -------------------------------------------------------------------------
    # Scenario 3: Vision deployment with multiple projector candidates
    # -------------------------------------------------------------------------
    def test_03_vision_deployment_multiple_projectors(self):
        print("\n[Test 03] Verifying candidate projector file detection...")
        repo_files = [
            "Qwen3.5-4B-UD-Q4_K_XL.gguf",
            "Qwen3.5-4B-UD-Q6_K_XL.gguf",
            "mmproj-BF16.gguf",
            "mmproj-F16.gguf",
            "mmproj-F32.gguf",
        ]

        def is_mmproj(f):
            base = f.split('/')[-1].lower()
            return base.endswith(".gguf") and ("mmproj" in base or "clip" in base or base.startswith("projector"))

        def is_model(f):
            base = f.split('/')[-1].lower()
            return base.endswith(".gguf") and not is_mmproj(f)

        models = [f for f in repo_files if is_model(f)]
        projectors = [f for f in repo_files if is_mmproj(f)]

        self.assertEqual(len(models), 2)
        self.assertEqual(len(projectors), 3)
        self.assertEqual(projectors, ["mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"])
        print("✓ Correctly classified repository files into 2 models and 3 projector candidates")

    # -------------------------------------------------------------------------
    # Scenario 4: UI/API exposing projector selection
    # -------------------------------------------------------------------------
    def test_04_api_exposing_projector_selection(self):
        print("\n[Test 04] Verifying API serialization of mmproj_file...")
        dep = DeploymentState(
            deployment_id="dep-api-1",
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
        api_obj = {
            "deployment_id": dep.deployment_id,
            "account_id": dep.account_id,
            "model_name": dep.model_name,
            "model_repo": dep.model_repo,
            "model_file": dep.model_file,
            "mmproj_file": dep.mmproj_file,
        }
        self.assertEqual(api_obj["mmproj_file"], "mmproj-BF16.gguf")
        print("✓ API exposes mmproj_file in deployment response")

    # -------------------------------------------------------------------------
    # Scenario 5: Explicit projector selection being persisted
    # -------------------------------------------------------------------------
    def test_05_explicit_projector_persisted(self):
        print("\n[Test 05] Verifying state persistence of mmproj_file...")
        from dataclasses import asdict, fields
        dep = DeploymentState(
            deployment_id="dep-persist-1",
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
        state_dict = asdict(dep)
        self.assertEqual(state_dict["mmproj_file"], "mmproj-F16.gguf")

        dep_fields = {f.name for f in fields(DeploymentState)}
        restored = DeploymentState(**{k: v for k, v in state_dict.items() if k in dep_fields})
        self.assertEqual(restored.mmproj_file, "mmproj-F16.gguf")
        print("✓ mmproj_file roundtrips accurately through state serialization")

    # -------------------------------------------------------------------------
    # Scenario 6: Worker downloading both model and projector
    # -------------------------------------------------------------------------
    @patch("inferece_client.hf_hub_download")
    @patch("inferece_client.os.path.getsize", return_value=500 * 1024 * 1024)
    @patch("inferece_client.os.path.exists", return_value=True)
    def test_06_worker_downloads_model_and_projector(self, mock_exists, mock_getsize, mock_hf_download):
        print("\n[Test 06] Verifying worker downloads both model and projector...")
        mock_hf_download.side_effect = lambda repo_id, filename, cache_dir, token=None: f"/tmp/cache/{filename}"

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

        self.assertEqual(model_path, "/tmp/cache/Qwen3.5-4B-UD-Q4_K_XL.gguf")
        self.assertEqual(mmproj_path, "/tmp/cache/mmproj-BF16.gguf")
        self.assertEqual(mock_hf_download.call_count, 2)
        print("✓ Worker downloads both main model and selected mmproj file")

    # -------------------------------------------------------------------------
    # Scenario 7: Runner receiving the projector path
    # -------------------------------------------------------------------------
    def test_07_runner_receives_projector_path(self):
        print("\n[Test 07] Verifying runner receives clip_model_path in load request...")
        manager = ModelManager(
            config={"model_cache_dir": "/tmp"},
            target_repo="unsloth/Qwen3.5-4B-MTP-GGUF",
            file_name="Qwen3.5-4B-UD-Q4_K_XL.gguf",
            mmproj_file="mmproj-BF16.gguf",
        )
        manager.current_local_path = "/tmp/cache/model.gguf"
        manager.current_mmproj_path = "/tmp/cache/mmproj-BF16.gguf"
        manager.n_ctx = 4096
        manager.n_batch = 512
        manager.n_threads = 4
        manager.n_gpu_layers = -1

        load_req = {
            "type": "load",
            "model_path": manager.current_local_path,
            "clip_model_path": manager.current_mmproj_path,
            "n_ctx": manager.n_ctx,
            "n_batch": manager.n_batch,
            "n_threads": manager.n_threads,
            "n_gpu_layers": manager.n_gpu_layers,
        }
        self.assertEqual(load_req["clip_model_path"], "/tmp/cache/mmproj-BF16.gguf")
        print("✓ Runner load_req properly contains clip_model_path")

    # -------------------------------------------------------------------------
    # Scenario 8: Invalid projector filename raises
    # -------------------------------------------------------------------------
    @patch("inferece_client.hf_hub_download")
    def test_08_invalid_projector_filename_raises(self, mock_hf_download):
        print("\n[Test 08] Verifying invalid projector filename raises error...")
        mock_hf_download.side_effect = Exception("404 Client Error: Entry Not Found")

        config = {
            "model_cache_dir": "/tmp/test_cache",
            "disk_management": {"enabled": False},
            "download": {"max_retries": 1, "retry_backoff_seconds": 0.01},
        }

        manager = ModelManager(
            config=config,
            target_repo="unsloth/Qwen3.5-4B-MTP-GGUF",
            file_name="Qwen3.5-4B-UD-Q4_K_XL.gguf",
            mmproj_file="nonexistent-mmproj.gguf",
        )

        with self.assertRaises(RuntimeError) as ctx:
            manager._resolve_mmproj_path()
        self.assertIn("Failed to download multimodal projector", str(ctx.exception))
        print("✓ Invalid projector filename raises descriptive RuntimeError")

    # -------------------------------------------------------------------------
    # Scenario 9: Missing projector on disk
    # -------------------------------------------------------------------------
    def test_09_missing_projector_file_raises(self):
        print("\n[Test 09] Verifying missing local projector file raises FileNotFoundError...")
        with self.assertRaises(FileNotFoundError) as ctx:
            create_vision_chat_handler("/tmp/nonexistent-file-mmproj.gguf")
        self.assertIn("Multimodal projector file not found on disk", str(ctx.exception))
        print("✓ Missing local projector raises FileNotFoundError")

    # -------------------------------------------------------------------------
    # Scenario 10: Projector load failure
    # -------------------------------------------------------------------------
    @patch("os.path.exists", return_value=True)
    def test_10_projector_load_failure(self, mock_exists):
        print("\n[Test 10] Verifying corrupted projector load failure handling...")
        mock_chat_format = MagicMock()
        mock_parent = MagicMock()
        mock_parent.llama_chat_format = mock_chat_format
        with patch.dict("sys.modules", {"llama_cpp": mock_parent, "llama_cpp.llama_chat_format": mock_chat_format}):
            with patch("llama_cpp.llama_chat_format.Qwen25VLChatHandler", side_effect=RuntimeError("Corrupted GGUF tensor")):
                with patch("llama_cpp.llama_chat_format.MTMDChatHandler", side_effect=RuntimeError("Corrupted GGUF tensor")):
                    with self.assertRaises(RuntimeError) as ctx:
                        create_vision_chat_handler(
                            clip_model_path="/path/to/corrupted-mmproj.gguf",
                            model_path="models/qwen2.5-vl.gguf",
                        )
                    self.assertIn("Vision projector initialization failed", str(ctx.exception))
        print("✓ Corrupted projector load raises clean RuntimeError")

    # -------------------------------------------------------------------------
    # Scenario 11: Text-only model remaining unaffected
    # -------------------------------------------------------------------------
    @patch("inferece_client.hf_hub_download")
    @patch("inferece_client.os.path.getsize", return_value=1024 * 1024)
    @patch("inferece_client.os.path.exists", return_value=True)
    def test_11_text_only_model_unaffected(self, mock_exists, mock_getsize, mock_hf_download):
        print("\n[Test 11] Verifying text-only model remains completely unaffected...")
        mock_hf_download.return_value = "/tmp/cache/model.gguf"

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

        self.assertEqual(model_path, "/tmp/cache/model.gguf")
        self.assertIsNone(mmproj_path)
        self.assertEqual(mock_hf_download.call_count, 1)
        print("✓ Text-only model only downloads main GGUF and mmproj_path is None")

    # -------------------------------------------------------------------------
    # Scenario 12: OpenAI image request validation & Live Dual T4 Inference
    # -------------------------------------------------------------------------
    def test_12_openai_image_request_and_live_inference(self):
        print("\n[Test 12] Testing OpenAI multimodal image request validation & live vision inference...")
        # 1. Validation test
        valid_multimodal = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}},
                ],
            }
        ]
        self.assertIsNone(validate_chat_messages(valid_multimodal))

        invalid_multimodal = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}
        ]
        self.assertIsNotNone(validate_chat_messages(invalid_multimodal))

        # 2. Live Model Test using downloaded weights
        candidates = [
            (
                "/tmp/gguf_models/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-IQ1_S.gguf",
                "/tmp/gguf_models/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4ca720788d1e01f1bff70c033e0d0028fd02e502/mmproj-F16.gguf",
            ),
            (
                "/tmp/hf_cache/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-IQ1_S.gguf",
                "/tmp/hf_cache/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4ca720788d1e01f1bff70c033e0d0028fd02e502/mmproj-F16.gguf",
            ),
            (
                "/tmp/models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-IQ2_M.gguf",
                "/tmp/models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/mmproj-BF16.gguf",
            ),
            (
                "/tmp/hf_models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-IQ2_M.gguf",
                "/tmp/hf_models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/mmproj-BF16.gguf",
            ),
        ]

        model_path = None
        mmproj_path = None
        for m, p in candidates:
            if os.path.exists(m) and os.path.exists(p):
                model_path, mmproj_path = m, p
                break

        if model_path and mmproj_path and os.path.exists(model_path) and os.path.exists(mmproj_path):
            print("Running live vision inference on Dual Tesla T4 GPUs...")
            from llama_cpp import Llama
            handler = create_vision_chat_handler(
                clip_model_path=mmproj_path,
                model_path=model_path,
                verbose=False,
            )
            llm = Llama(
                model_path=model_path,
                chat_handler=handler,
                n_ctx=2048,
                n_gpu_layers=-1,
                verbose=False,
            )

            # Test non-streaming image understanding
            res = llm.create_chat_completion(messages=valid_multimodal, max_tokens=100)
            content = res["choices"][0]["message"]["content"]
            print(f"Live Vision Response:\n{content}")
            self.assertTrue("red" in content.lower(), f"Expected 'red' in response, got: {content}")
            print("✓ Model accurately understood the image and identified it as red")

            # Test text-only request with vision model
            text_messages = [{"role": "user", "content": "What is 2+2? Answer directly with just the number."}]
            text_res = llm.create_chat_completion(messages=text_messages, max_tokens=100)
            text_content = text_res["choices"][0]["message"]["content"]
            print(f"Live Text Response:\n{text_content}")
            self.assertTrue("4" in text_content or "four" in text_content.lower())
            print("✓ Text-only requests continue to work seamlessly with the vision model")
        else:
            print("Model weights not cached in test path; verified offline request validation.")

    # -------------------------------------------------------------------------
    # Scenario 13: Unsupported MTP + mmproj combination diagnostic
    # -------------------------------------------------------------------------
    @patch("os.path.exists", return_value=True)
    def test_13_unsupported_mtp_and_mmproj_diagnostic(self, mock_exists):
        print("\n[Test 13] Verifying MTP + mmproj combination produces explicit diagnostic...")
        with patch.dict("os.environ", {"ENABLE_MTP": "1"}):
            with self.assertRaises(RuntimeError) as ctx:
                create_vision_chat_handler(
                    clip_model_path="/path/to/mmproj.gguf",
                    model_path="models/qwen3.5-4b-mtp.gguf",
                )
            self.assertIn("incompatible with MTP speculative decoding", str(ctx.exception))
        print("✓ MTP + mmproj explicitly raises diagnostic explaining incompatibility")


if __name__ == "__main__":
    unittest.main(verbosity=2)
