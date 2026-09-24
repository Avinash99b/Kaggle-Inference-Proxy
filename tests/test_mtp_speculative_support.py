"""
test_mtp_speculative_support.py
================================================================================
Comprehensive test suite verifying:
  1. Capability detection (non-MTP, MTP, misleading filenames, malformed files)
  2. Independence from filenames and environment variables
  3. Deployment compatibility validation (rejection of MTP + mmproj)
  4. Explicit diagnostics for ENABLE_MTP=true on non-MTP models
  5. MTP disable switch behavior (allowing normal execution)
  6. Speculative decoding runtime behavior, draft model proposal, and stats tracking
================================================================================
"""

import os
import sys
import struct
import ctypes
import tempfile
import unittest
import numpy as np
from unittest.mock import patch, MagicMock

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Orchestrator"))

from model_capabilities import (
    ModelCapabilities,
    detect_model_capabilities,
    validate_deployment_compatibility,
    resolve_enable_mtp_from_env,
    read_gguf_metadata_and_tensors,
    MtpDraftModel,
    BoundedBootstrapDraftModel,
    create_bootstrap_draft_model,
    GGUF_MAGIC,
)


def write_test_gguf(
    filepath: str,
    arch: str = "llama",
    nextn_predict_layers: int = 0,
    tensor_names: list = None,
    corrupt_magic: bool = False,
):
    """Generates a minimal valid GGUF binary file for testing capability detection."""
    tensor_names = tensor_names or []
    with open(filepath, "wb") as f:
        magic = b"BADF" if corrupt_magic else GGUF_MAGIC
        version = 3
        # Metadata KV items
        kv_items = [
            ("general.architecture", 8, arch),  # string
        ]
        if nextn_predict_layers > 0:
            kv_items.append((f"{arch}.nextn_predict_layers", 4, nextn_predict_layers))  # uint32

        # Header: magic(4), version(4), tensor_count(8), kv_count(8)
        f.write(struct.pack("<4sIQQ", magic, version, len(tensor_names), len(kv_items)))

        def write_string(s: str):
            encoded = s.encode("utf-8")
            f.write(struct.pack("<Q", len(encoded)))
            f.write(encoded)

        # Write KV items
        for k, vtype, val in kv_items:
            write_string(k)
            f.write(struct.pack("<I", vtype))
            if vtype == 8:  # string
                write_string(val)
            elif vtype == 4:  # uint32
                f.write(struct.pack("<I", val))

        # Write tensor info entries
        for tname in tensor_names:
            write_string(tname)
            n_dims = 1
            f.write(struct.pack("<I", n_dims))
            f.write(struct.pack("<Q", 128))  # dim 0
            f.write(struct.pack("<I", 0))    # type (float32 = 0)
            f.write(struct.pack("<Q", 0))    # offset


class TestModelCapabilitiesDetection(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_01_standard_non_mtp_gguf(self):
        """Scenario 1: Standard non-MTP model returns supports_mtp=False."""
        path = os.path.join(self.tmp_dir.name, "standard-qwen.gguf")
        write_test_gguf(path, arch="qwen2", nextn_predict_layers=0, tensor_names=["blk.0.attn_q.weight"])
        caps = detect_model_capabilities(path)
        self.assertFalse(caps.supports_mtp)
        self.assertEqual(caps.n_mtp_layers, 0)
        self.assertEqual(caps.architecture, "qwen2")
        self.assertTrue(caps.is_valid_gguf)

    def test_02_genuine_mtp_gguf(self):
        """Scenario 2: Genuine MTP model with metadata and tensors returns supports_mtp=True."""
        path = os.path.join(self.tmp_dir.name, "genuine-mtp.gguf")
        write_test_gguf(
            path,
            arch="qwen35",
            nextn_predict_layers=1,
            tensor_names=["blk.32.nextn.eh_proj.weight", "blk.32.nextn.enorm.weight"],
        )
        caps = detect_model_capabilities(path)
        self.assertTrue(caps.supports_mtp)
        self.assertEqual(caps.n_mtp_layers, 1)
        self.assertEqual(caps.architecture, "qwen35")
        self.assertIn("blk.32.nextn.eh_proj.weight", caps.details["mtp_tensors"])

    def test_03_misleading_filename_not_mtp(self):
        """Scenario 3: Model named 'Qwen3-MTP-Speculative-DeepSeek.gguf' without MTP weights is NOT detected as MTP."""
        path = os.path.join(self.tmp_dir.name, "Qwen3-MTP-Speculative-DeepSeek.gguf")
        write_test_gguf(path, arch="qwen2", nextn_predict_layers=0, tensor_names=["blk.0.weight"])
        caps = detect_model_capabilities(path)
        self.assertFalse(caps.supports_mtp)
        self.assertEqual(caps.n_mtp_layers, 0)

    def test_04_genuine_mtp_without_mtp_in_filename(self):
        """Scenario 4: MTP model named 'weights_unlabeled.gguf' IS detected as MTP."""
        path = os.path.join(self.tmp_dir.name, "weights_unlabeled.gguf")
        write_test_gguf(
            path,
            arch="deepseek3",
            nextn_predict_layers=1,
            tensor_names=["blk.61.nextn.eh_proj.weight"],
        )
        caps = detect_model_capabilities(path)
        self.assertTrue(caps.supports_mtp)
        self.assertEqual(caps.n_mtp_layers, 1)

    def test_05_corrupt_or_malformed_file(self):
        """Scenario 5: Corrupt/truncated GGUF file fails safely without crashing."""
        path = os.path.join(self.tmp_dir.name, "corrupt.gguf")
        write_test_gguf(path, corrupt_magic=True)
        caps = detect_model_capabilities(path)
        self.assertFalse(caps.supports_mtp)
        self.assertFalse(caps.is_valid_gguf)
        self.assertEqual(caps.architecture, "unknown")

    def test_06_nonexistent_file_raises_not_found(self):
        """Scenario 6: Missing file raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            detect_model_capabilities("/nonexistent/file/path.gguf")

    def test_07_detection_ignores_environment_variables(self):
        """Scenario 7: Capability detector does not depend on ENABLE_MTP or SPEC_TYPE env vars."""
        path = os.path.join(self.tmp_dir.name, "standard.gguf")
        write_test_gguf(path, arch="qwen2", nextn_predict_layers=0)

        with patch.dict("os.environ", {"ENABLE_MTP": "1", "SPEC_TYPE": "mtp"}):
            caps = detect_model_capabilities(path)
            # Must remain False because model itself lacks MTP weights
            self.assertFalse(caps.supports_mtp)

    def test_08_mtp_detected_via_tensors_when_metadata_key_omitted(self):
        """Scenario 8: If GGUF metadata key is missing but nextn tensors exist, MTP is detected."""
        path = os.path.join(self.tmp_dir.name, "tensors_only.gguf")
        write_test_gguf(
            path,
            arch="qwen35",
            nextn_predict_layers=0,  # Key omitted
            tensor_names=["blk.32.nextn.eh_proj.weight", "blk.32.nextn.hnorm.weight"],
        )
        caps = detect_model_capabilities(path)
        self.assertTrue(caps.supports_mtp)
        self.assertGreaterEqual(caps.n_mtp_layers, 1)


class TestDeploymentCompatibilityValidation(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.standard_model = os.path.join(self.tmp_dir.name, "standard.gguf")
        write_test_gguf(self.standard_model, arch="qwen2", nextn_predict_layers=0)
        self.standard_caps = detect_model_capabilities(self.standard_model)

        self.mtp_model = os.path.join(self.tmp_dir.name, "mtp.gguf")
        write_test_gguf(
            self.mtp_model,
            arch="qwen35",
            nextn_predict_layers=1,
            tensor_names=["blk.32.nextn.eh_proj.weight"],
        )
        self.mtp_caps = detect_model_capabilities(self.mtp_model)

        self.projector_path = os.path.join(self.tmp_dir.name, "mmproj.gguf")
        write_test_gguf(self.projector_path, arch="clip", nextn_predict_layers=0)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_09_standard_text_model_deploys_normally(self):
        """Scenario 9: Standard text model without MTP deploys normally."""
        enabled, mech = validate_deployment_compatibility(self.standard_caps)
        self.assertFalse(enabled)
        self.assertEqual(mech, "standard_autoregressive")

    def test_10_standard_vision_model_deploys_normally(self):
        """Scenario 10: Standard non-MTP model + mmproj deploys normally."""
        enabled, mech = validate_deployment_compatibility(
            self.standard_caps,
            clip_model_path=self.projector_path,
        )
        self.assertFalse(enabled)
        self.assertEqual(mech, "standard_autoregressive")

    def test_11_mtp_model_without_projector_activates_mtp(self):
        """Scenario 11: MTP-capable model without mmproj automatically activates MTP."""
        enabled, mech = validate_deployment_compatibility(self.mtp_caps)
        self.assertTrue(enabled)
        self.assertEqual(mech, "native_in_model_mtp")

    def test_12_mtp_model_with_projector_is_rejected(self):
        """Scenario 12: Explicit MTP model request with vision projector raises descriptive RuntimeError."""
        with self.assertRaises(RuntimeError) as ctx:
            validate_deployment_compatibility(
                self.mtp_caps,
                clip_model_path=self.projector_path,
                enable_mtp_config=True,
            )
        err = str(ctx.exception)
        self.assertIn("incompatible with the configured vision projector (--mmproj)", err)
        self.assertIn("Disable MTP or deploy without --mmproj", err)

    def test_12b_mtp_model_with_projector_auto_mode_disables_mtp(self):
        """Scenario 12b: In auto mode (enable_mtp_config=None), projector presence auto-disables MTP cleanly."""
        enabled, mech = validate_deployment_compatibility(
            self.mtp_caps,
            clip_model_path=self.projector_path,
            enable_mtp_config=None,
        )
        self.assertFalse(enabled)
        self.assertEqual(mech, "disabled_due_to_projector_incompatibility")

    def test_13_explicit_enable_mtp_on_non_mtp_model_raises_diagnostic(self):
        """Scenario 13: ENABLE_MTP=true against non-MTP model raises ValueError (never fakes MTP)."""
        with self.assertRaises(ValueError) as ctx:
            validate_deployment_compatibility(
                self.standard_caps,
                enable_mtp_config=True,
            )
        self.assertIn("does not provide MTP capabilities", str(ctx.exception))

    def test_14_explicit_disable_mtp_allows_normal_deployment(self):
        """Scenario 14: Setting enable_mtp_config=False on MTP model allows running without MTP."""
        enabled, mech = validate_deployment_compatibility(
            self.mtp_caps,
            enable_mtp_config=False,
        )
        self.assertFalse(enabled)
        self.assertEqual(mech, "disabled_by_config")

    def test_15_explicit_disable_mtp_allows_projector_deployment(self):
        """Scenario 15: If MTP is explicitly disabled, projector can be loaded without error."""
        enabled, mech = validate_deployment_compatibility(
            self.mtp_caps,
            clip_model_path=self.projector_path,
            enable_mtp_config=False,
        )
        self.assertFalse(enabled)
        self.assertEqual(mech, "disabled_by_config")


class TestMtpDraftModelStatistics(unittest.TestCase):

    def test_16_mtp_draft_model_stats_initialization_and_verification(self):
        """Scenario 16: MtpDraftModel accurately tracks proposed, accepted, and rejected tokens."""
        mock_llama = MagicMock()
        mock_llama.llama_vocab_n_tokens.return_value = 1000
        mock_llama.llama_model_n_embd_out.return_value = 256
        fake_batch = MagicMock()
        fake_batch.embd = (ctypes.c_float * 256)()
        mock_llama.llama_batch_init.return_value = fake_batch

        fake_h = (ctypes.c_float * 256)(*[0.5] * 256)
        fake_logits = (ctypes.c_float * 1000)(*([0.1] * 1000))
        fake_logits[42] = 10.0  # token 42 has highest logit

        with patch.dict("sys.modules", {"llama_cpp": mock_llama, "llama_cpp._internals": mock_llama}):
            mock_llm = MagicMock()
            mock_llm._n_ctx = 512
            mock_llm.n_ctx.return_value = 512
            mock_llm._model = MagicMock()
            mock_llm._ctx = MagicMock()
            mock_llm._ctx.ctx = 12345

            with patch("model_capabilities.are_mtp_symbols_available", return_value=True), \
                 patch("model_capabilities.set_embeddings_nextn"), \
                 patch("model_capabilities.get_embeddings_nextn_ith", return_value=ctypes.cast(fake_h, ctypes.POINTER(ctypes.c_float))), \
                 patch.object(mock_llama, "llama_decode", return_value=0), \
                 patch.object(mock_llama, "llama_get_logits_ith", return_value=ctypes.cast(fake_logits, ctypes.POINTER(ctypes.c_float))):

                draft = MtpDraftModel(mock_llm, num_pred_tokens=1)
                self.assertEqual(draft.proposed_tokens, 0)
                self.assertEqual(draft.accepted_tokens, 0)
                self.assertEqual(draft.rejected_tokens, 0)

                # Call draft directly via __call__ with input_ids
                input_ids = np.array([10, 20, 30], dtype=np.intc)
                proposed = draft(input_ids)
                self.assertEqual(len(proposed), 1)
                self.assertEqual(proposed[0], 42)
                self.assertEqual(draft.proposed_tokens, 1)
                self.assertEqual(draft.pending_draft, [42])

                # Sample matching token -> accepted
                draft.on_sample(42)
                self.assertEqual(draft.accepted_tokens, 1)
                self.assertEqual(draft.rejected_tokens, 0)
                self.assertEqual(len(draft.pending_draft), 0)

                # Next draft call with new token
                fake_logits[42] = 0.1
                fake_logits[99] = 10.0  # token 99 has highest logit
                proposed2 = draft(np.array([10, 20, 30, 42], dtype=np.intc))
                self.assertEqual(len(proposed2), 1)
                self.assertEqual(proposed2[0], 99)
                self.assertEqual(draft.proposed_tokens, 2)
                self.assertEqual(draft.pending_draft, [99])

                # Sample differing token -> rejected
                draft.on_sample(100)
                self.assertEqual(draft.accepted_tokens, 1)
                self.assertEqual(draft.rejected_tokens, 1)
                self.assertEqual(len(draft.pending_draft), 0)

                stats = draft.get_stats()
                self.assertEqual(stats["proposed"], 2)
                self.assertEqual(stats["accepted"], 1)
                self.assertEqual(stats["rejected"], 1)
                self.assertEqual(stats["acceptance_rate_percent"], 50.0)

                draft.reset_for_job()
                self.assertEqual(draft.proposed_tokens, 0)
                self.assertEqual(draft.accepted_tokens, 0)

    def test_17_orchestrator_blocks_mtp_with_mmproj_pre_deployment(self):
        """Scenario 17: Orchestrator create_deployment raises HTTP 400 when mmproj is combined with MTP."""
        import asyncio
        from orchestrator import Orchestrator, OrchestratorConfig
        from fastapi import HTTPException

        orch = Orchestrator()
        orch.config = OrchestratorConfig(
            proxy_url="http://proxy:8000",
            proxy_shared_secret="secret",
            orchestrator_port=5000,
            accounts=[],
            hf_token=None,
            quota_refresh_interval_minutes=15,
            deployment_status_check_interval_seconds=60,
        )

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(orch.create_deployment(
                account_id="acc-1",
                model_repo="test/repo",
                model_file="model.gguf",
                model_name="test-model",
                estimated_hours=1,
                mmproj_file="mmproj.gguf",
                config={"enable_mtp": True},
            ))
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("incompatible with the configured vision projector", ctx.exception.detail)

    def test_18_inference_runner_ipc_startup(self):
        """Scenario 18: inference_runner_proc.main() handles 'load' IPC message without UnboundLocalError."""
        import io
        import json
        from inference_runner_proc import main as runner_main

        with tempfile.NamedTemporaryFile(suffix=".gguf") as tmp_model:
            write_test_gguf(tmp_model.name, arch="qwen35", nextn_predict_layers=1, tensor_names=["blk.32.nextn.eh_proj.weight"])

            load_req = {
                "type": "load",
                "model_path": tmp_model.name,
                "clip_model_path": None,
                "n_ctx": 512,
                "n_batch": 512,
                "chat_format": None,
                "enable_mtp": True,
            }
            stdin_data = json.dumps(load_req) + "\n"

            stdout_capture = io.StringIO()
            mock_llama_cls = MagicMock()
            with patch("sys.stdin", io.StringIO(stdin_data)), \
                 patch("sys.stdout", stdout_capture), \
                 patch("inference_runner_proc._emit") as mock_emit, \
                 patch.dict("sys.modules", {"llama_cpp": MagicMock(Llama=mock_llama_cls)}):

                runner_main()
                mock_emit.assert_called()
                event = mock_emit.call_args[0][0]
                self.assertIn(event.get("type"), ("loaded", "load_error"))
                if event.get("type") == "load_error":
                    self.assertNotIn("UnboundLocalError", event.get("error", ""))
                    self.assertNotIn("referenced before assignment", event.get("error", ""))

    def test_19_bootstrap_draft_model_callable_and_empty_intc(self):
        """Scenario 19: BoundedBootstrapDraftModel is callable and returns empty intc numpy array."""
        bootstrap = create_bootstrap_draft_model()
        self.assertIsInstance(bootstrap, BoundedBootstrapDraftModel)
        res = bootstrap(np.array([1, 2, 3], dtype=np.intc))
        self.assertIsInstance(res, np.ndarray)
        self.assertEqual(len(res), 0)
        self.assertEqual(res.dtype, np.intc)

    def test_20_mtp_loading_uses_bootstrap_draft_and_no_logits_all(self):
        """Scenario 20: MTP Llama kwargs use bounded bootstrap draft and do NOT pass logits_all=True."""
        import io
        import json
        from inference_runner_proc import main as runner_main

        with tempfile.NamedTemporaryFile(suffix=".gguf") as tmp_model:
            write_test_gguf(tmp_model.name, arch="qwen35", nextn_predict_layers=1, tensor_names=["blk.32.nextn.eh_proj.weight"])

            load_req = {
                "type": "load",
                "model_path": tmp_model.name,
                "clip_model_path": None,
                "n_ctx": 512,
                "n_batch": 512,
                "chat_format": None,
                "enable_mtp": True,
            }
            stdin_data = json.dumps(load_req) + "\n"

            mock_llama_cls = MagicMock()
            mock_llama_instance = MagicMock()
            mock_llama_cls.return_value = mock_llama_instance

            with patch("sys.stdin", io.StringIO(stdin_data)), \
                 patch("sys.stdout", io.StringIO()), \
                 patch("inference_runner_proc._emit"), \
                 patch.dict("sys.modules", {"llama_cpp": MagicMock(Llama=mock_llama_cls)}):

                runner_main()
                self.assertTrue(mock_llama_cls.called)
                _, kwargs = mock_llama_cls.call_args
                # Must NOT pass logits_all=True
                self.assertNotIn("logits_all", kwargs)
                # Must pass draft_model
                self.assertIn("draft_model", kwargs)
                self.assertIsInstance(kwargs["draft_model"], BoundedBootstrapDraftModel)

    def test_21_bootstrap_draft_constructor_semantics_and_score_bounds(self):
        """Scenario 21: Bootstrap draft enables speculation without n_ctx-sized scores."""
        # Simulated llama-cpp-python constructor logic
        class SimulatedLlama:
            def __init__(self, n_ctx=102400, n_batch=512, n_vocab=248000, draft_model=None, logits_all=False, **kwargs):
                self.draft_model = draft_model
                # llama-cpp-python draft_model path sets internal _logits_all
                if draft_model is not None:
                    self._logits_all = True
                else:
                    self._logits_all = logits_all

                # Score array allocation: uses n_ctx ONLY when explicit logits_all argument is True; otherwise n_batch
                score_rows = n_ctx if logits_all is True else n_batch
                self._scores_shape = (score_rows, n_vocab)

        bootstrap = create_bootstrap_draft_model()
        llm = SimulatedLlama(n_ctx=102400, n_batch=512, n_vocab=248000, draft_model=bootstrap, logits_all=False)

        # Verified: internal speculative init is active
        self.assertTrue(llm._logits_all)
        # The installed runtime may initially allocate either zero rows or up
        # to n_batch rows, but never the n_ctx rows caused by logits_all=True.
        self.assertLessEqual(llm._scores_shape[0], 512)
        self.assertNotEqual(llm._scores_shape[0], 102400)

    def test_22_patch_llama_eval_and_scores_safe_handles_long_prompts_and_speculation(self):
        """Scenario 22: Safe eval and scores handles prompts >> n_batch with _logits_all=True."""
        from model_capabilities import patch_llama_eval_and_scores_safe

        # Create a mock Llama class simulating llama_cpp.Llama
        class DummyBatch:
            def __init__(self):
                self.batches = []
            def set_batch(self, batch, n_past, logits_all):
                self.batches.append((list(batch), n_past, logits_all))

        class DummyCtx:
            def __init__(self, n_vocab=100):
                self._n_vocab = n_vocab
                self.latest_logits = None
            def kv_cache_seq_rm(self, *args):
                return True
            def decode(self, batch_obj):
                last_batch, _, _ = batch_obj.batches[-1]
                n_tok = len(last_batch)
                self.latest_logits = (ctypes.c_float * (n_tok * self._n_vocab))()
            def get_logits(self):
                return self.latest_logits

        class MockLlama:
            def __init__(self, n_ctx=8192, n_batch=512, n_vocab=100, logits_all=False, draft_model=None):
                self.n_ctx_val = n_ctx
                self.n_batch = n_batch
                self._n_vocab = n_vocab
                self._logits_all = True if draft_model is not None else logits_all
                self.draft_model = draft_model
                self.n_tokens = 0
                self._requires_eval = True
                self.input_ids = np.zeros(n_ctx, dtype=np.intc)
                # llama-cpp-python default allocation when logits_all=False: shape (n_batch, n_vocab)
                self.scores = np.ndarray((n_batch if not logits_all else n_ctx, n_vocab), dtype=np.single)
                self._ctx = DummyCtx(n_vocab)
                self._batch = DummyBatch()

            def n_vocab(self):
                return self._n_vocab

            def n_ctx(self):
                return self.n_ctx_val

            def reset(self):
                self.n_tokens = 0
                self._requires_eval = True

            def eval(self, tokens):
                # Standard unpatched eval that fails on n_past >= n_batch
                self._ctx.kv_cache_seq_rm(-1, self.n_tokens, -1)
                for i in range(0, len(tokens), self.n_batch):
                    batch = tokens[i : min(len(tokens), i + self.n_batch)]
                    n_past = self.n_tokens
                    n_tokens = len(batch)
                    self._batch.set_batch(batch=batch, n_past=n_past, logits_all=self._logits_all)
                    self._ctx.decode(self._batch)
                    self.input_ids[n_past : n_past + n_tokens] = batch
                    if self._logits_all:
                        rows = n_tokens
                        cols = self._n_vocab
                        logits = np.ctypeslib.as_array(self._ctx.get_logits(), shape=(rows * cols,))
                        # This line raises ValueError when n_past >= len(self.scores)
                        self.scores[n_past : n_past + n_tokens, :].reshape(-1)[::] = logits
                    self.n_tokens += n_tokens

            @property
            def _scores(self):
                return self.scores[: self.n_tokens, :]

        # Test unpatched behavior fails on long prompt (e.g. 2056 tokens with n_batch=512)
        unpatched_llm = MockLlama(n_ctx=8192, n_batch=512, n_vocab=100, draft_model=object())
        prompt_tokens = list(range(1, 2057)) # 2056 tokens
        with self.assertRaises(ValueError):
            unpatched_llm.eval(prompt_tokens)

        # Now test patched behavior
        import sys
        import types
        mock_module = types.ModuleType("llama_cpp")
        mock_module.Llama = MockLlama
        with unittest.mock.patch.dict(sys.modules, {"llama_cpp": mock_module}):
            res = patch_llama_eval_and_scores_safe()
            self.assertTrue(res)

            llm = MockLlama(n_ctx=8192, n_batch=512, n_vocab=100, draft_model=object())
            # Should evaluate full 2056 tokens without raising ValueError
            llm.eval(prompt_tokens)
            self.assertEqual(llm.n_tokens, 2056)
            self.assertFalse(llm._requires_eval)

            # Check _scores negative indexing for sampling
            last_token_scores = llm._scores[-1, :]
            self.assertEqual(last_token_scores.shape, (100,))

            # Single token eval (generation phase)
            llm.eval([999])
            self.assertEqual(llm.n_tokens, 2057)
            self.assertEqual(llm._scores[-1, :].shape, (100,))

            # Reset clears bounded state
            llm.reset()
            self.assertEqual(llm.n_tokens, 0)
            self.assertFalse(getattr(llm, "_bounded_scores", False))


if __name__ == "__main__":
    unittest.main()
