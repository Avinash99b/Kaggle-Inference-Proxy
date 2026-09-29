"""
test_ssm_checkpointing.py
================================================================================
Comprehensive unit test suite for llama.cpp / llama-cpp-python recurrent SSM
checkpointing, branching, state selection, conversation isolation, rolling
eviction, fallback, and concurrency.
"""

import os
import sys
import unittest
import threading
import time
import tempfile
import json
import shutil
import hashlib
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Client")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

from ssm_checkpoint_manager import (
    SSMCheckpoint,
    SSMCheckpointStore,
    GLOBAL_CHECKPOINT_STORE,
    is_recurrent_model,
    get_recurrent_state_bytes,
    set_recurrent_state_bytes,
    reset_recurrent_state,
    apply_checkpoint_to_llm,
)
from inference_runner_proc import (
    _extract_conversation_id,
    _get_prompt_tokens_for_job,
    _maybe_save_ssm_checkpoint,
)
from orchestrator import NotebookGenerator, DeploymentState, OrchestratorConfig


class MockLLMContext:
    def __init__(self, should_fail_rm=False):
        self.removed_ranges = []
        self.should_fail_rm = should_fail_rm

    def kv_cache_seq_rm(self, seq_id, p0, p1):
        if self.should_fail_rm:
            return False
        self.removed_ranges.append((seq_id, p0, p1))
        return True


class MockLLM:
    def __init__(self, model_path="models/qwen3.5_hybrid.gguf", is_recurrent=True, is_hybrid=True, should_fail_rm=False):
        self.model_path = model_path
        self._is_recurrent = is_recurrent
        self._is_hybrid = is_hybrid
        self.n_tokens = 0
        self._input_ids = [0] * 4096
        self.input_ids = [0] * 4096
        self._requires_eval = False
        self._ctx = MockLLMContext(should_fail_rm=should_fail_rm)
        self.recurrent_state = b"ssm_state_payload_" + str(time.time()).encode()

    def tokenize(self, text_bytes, add_bos=False):
        # Deterministic dummy tokenizer mapping words to ints
        text = text_bytes.decode("utf-8", errors="ignore")
        tokens = [hash(word) % 10000 + 1 for word in text.split()]
        if add_bos:
            tokens = [1] + tokens
        return tokens


class TestSSMCheckpointStore(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.store = SSMCheckpointStore(rolling_limit=10, storage_dir=self.tmp_dir)
        self.model_id = "test_qwen3.5_model"

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_continuation_and_saving(self):
        # A -> B -> C -> D sequence
        tokens_a = [1, 10, 20]
        tokens_b = [1, 10, 20, 30, 40]
        tokens_c = [1, 10, 20, 30, 40, 50, 60]

        ckpt_a = self.store.save_checkpoint("conv1", len(tokens_a), tokens_a, self.model_id, b"state_a")
        ckpt_b = self.store.save_checkpoint("conv1", len(tokens_b), tokens_b, self.model_id, b"state_b")
        ckpt_c = self.store.save_checkpoint("conv1", len(tokens_c), tokens_c, self.model_id, b"state_c")

        self.assertEqual(len(self.store.store["conv1"]), 3)
        self.assertEqual(ckpt_a.pos, 3)
        self.assertEqual(ckpt_b.pos, 5)
        self.assertEqual(ckpt_c.pos, 7)

    def test_branching_selection(self):
        # Existing conversation: A -> B -> C -> D -> E -> F
        full_history = [1, 10, 20, 30, 40, 50]
        self.store.save_checkpoint("conv_branch", 1, full_history[:1], self.model_id, b"state_1")
        self.store.save_checkpoint("conv_branch", 2, full_history[:2], self.model_id, b"state_2")
        self.store.save_checkpoint("conv_branch", 3, full_history[:3], self.model_id, b"state_3")
        self.store.save_checkpoint("conv_branch", 4, full_history[:4], self.model_id, b"state_4")

        # Branch request: A -> B -> C -> NEW (where len(A->B->C) == 3)
        branch_tokens = full_history[:3] + [999, 888]
        selected_ckpt, match_pos = self.store.get_newest_compatible_checkpoint("conv_branch", branch_tokens, self.model_id)

        self.assertIsNotNone(selected_ckpt)
        self.assertEqual(match_pos, 3)
        self.assertEqual(selected_ckpt.state_bytes, b"state_3")

        # Branch from B (len 2)
        branch_b_tokens = full_history[:2] + [777]
        selected_b, match_b_pos = self.store.get_newest_compatible_checkpoint("conv_branch", branch_b_tokens, self.model_id)
        self.assertEqual(match_b_pos, 2)
        self.assertEqual(selected_b.state_bytes, b"state_2")

    def test_incompatible_prefix_rejection(self):
        tokens_orig = [1, 100, 200, 300]
        self.store.save_checkpoint("conv_incompat", 4, tokens_orig, self.model_id, b"state_orig")

        # Request with DIFFERENT history at same length
        different_tokens = [1, 100, 999, 300]
        selected_ckpt, match_pos = self.store.get_newest_compatible_checkpoint("conv_incompat", different_tokens, self.model_id)

        # Must NOT select checkpoint at pos 4 because index 2 differs
        self.assertTrue(match_pos < 4)
        if selected_ckpt:
            self.assertNotEqual(selected_ckpt.pos, 4)

    def test_rolling_eviction(self):
        self.store.set_rolling_limit(5)
        for i in range(1, 10):
            tokens = list(range(i))
            self.store.save_checkpoint("conv_evict", i, tokens, self.model_id, f"state_{i}".encode())

        # Should keep only latest 5 checkpoints (positions 5, 6, 7, 8, 9)
        checkpoints = self.store.store["conv_evict"]
        self.assertEqual(len(checkpoints), 5)
        positions = [c.pos for c in checkpoints]
        self.assertEqual(positions, [5, 6, 7, 8, 9])

    def test_conversation_isolation(self):
        tokens1 = [1, 2, 3]
        tokens2 = [1, 2, 3]
        self.store.save_checkpoint("conv1", 3, tokens1, self.model_id, b"state_conv1")
        self.store.save_checkpoint("conv2", 3, tokens2, self.model_id, b"state_conv2")

        ckpt1, _ = self.store.get_newest_compatible_checkpoint("conv1", tokens1, self.model_id)
        ckpt2, _ = self.store.get_newest_compatible_checkpoint("conv2", tokens2, self.model_id)

        self.assertEqual(ckpt1.state_bytes, b"state_conv1")
        self.assertEqual(ckpt2.state_bytes, b"state_conv2")

    def test_token_reevaluation_reduction(self):
        mock_llm = MockLLM()
        mock_llm._active_conversation_id = "conv_eval"
        full_tokens = [10, 20, 30, 40, 50, 60]
        ckpt = self.store.save_checkpoint("conv_eval", 4, full_tokens[:4], self.model_id, b"state_recurrent")

        reused_pos = apply_checkpoint_to_llm(mock_llm, ckpt, full_tokens)
        self.assertEqual(reused_pos, 4)
        self.assertEqual(mock_llm.n_tokens, 4)
        self.assertEqual(mock_llm.input_ids[:4], full_tokens[:4])

        reevaluated_tokens = len(full_tokens) - reused_pos
        self.assertEqual(reevaluated_tokens, 2)

    def test_conversation_switching_safety(self):
        # Hybrid model case (e.g. Qwen3.5 - has Attention KV cache + SSM layers)
        mock_llm = MockLLM(is_hybrid=True)
        mock_llm._active_conversation_id = "convA"
        tokens_a = [1, 2, 3, 4]
        tokens_b = [5, 6, 7, 8]

        ckpt_a = self.store.save_checkpoint("convA", 4, tokens_a, self.model_id, b"state_A")
        ckpt_b = self.store.save_checkpoint("convB", 4, tokens_b, self.model_id, b"state_B")

        # Same conversation continuation reuses KV cache and restores state_A
        reused_a = apply_checkpoint_to_llm(mock_llm, ckpt_a, tokens_a)
        self.assertEqual(reused_a, 4)
        self.assertEqual(mock_llm._active_conversation_id, "convA")
        self.assertEqual(mock_llm.recurrent_state, b"state_A")

        # Switching to convB clears dirty Attention KV cache and resets recurrent state to b"" for hybrid models
        reused_b = apply_checkpoint_to_llm(mock_llm, ckpt_b, tokens_b)
        self.assertEqual(reused_b, 0)
        self.assertEqual(mock_llm.n_tokens, 0)
        self.assertEqual(mock_llm._active_conversation_id, "convB")
        self.assertEqual(mock_llm.recurrent_state, b"")

    def test_pure_recurrent_conversation_switching(self):
        # Pure recurrent model case (e.g. Mamba - NO Attention KV cache)
        mock_llm = MockLLM(is_hybrid=False)
        mock_llm._active_conversation_id = "convA"
        tokens_a = [1, 2, 3, 4]
        tokens_b = [5, 6, 7, 8]

        ckpt_a = self.store.save_checkpoint("convA", 4, tokens_a, self.model_id, b"state_A")
        ckpt_b = self.store.save_checkpoint("convB", 4, tokens_b, self.model_id, b"state_B")

        reused_a = apply_checkpoint_to_llm(mock_llm, ckpt_a, tokens_a)
        self.assertEqual(reused_a, 4)

        # Pure recurrent model restores state directly across conversation switch
        reused_b = apply_checkpoint_to_llm(mock_llm, ckpt_b, tokens_b)
        self.assertEqual(reused_b, 4)
        self.assertEqual(mock_llm.n_tokens, 4)
        self.assertEqual(mock_llm._active_conversation_id, "convB")
        self.assertEqual(mock_llm.recurrent_state, b"state_B")

    def test_concurrency_and_locking(self):
        errors = []

        def worker_task(thread_id):
            try:
                for i in range(1, 20):
                    conv_id = f"thread_{thread_id}"
                    tokens = list(range(1, i + 1))
                    self.store.save_checkpoint(conv_id, i, tokens, self.model_id, f"t_{thread_id}_{i}".encode())
                    selected, pos = self.store.get_newest_compatible_checkpoint(conv_id, tokens, self.model_id)
                    if selected is None or pos != i:
                        errors.append(f"Thread {thread_id} failed at pos {i}")
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker_task, args=(t,)) for t in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"Concurrent execution produced errors: {errors}")

    def test_persistence_survival_and_corrupt_data_rejection(self):
        """Test checkpoint store survives process restart / new instance in same temp dir, rejects corrupt files."""
        tokens1 = [1, 2, 3, 4]
        tokens2 = [1, 2, 3, 4, 5, 6]
        self.store.save_checkpoint("conv_persist", 4, tokens1, self.model_id, b"state_persist_4")
        self.store.save_checkpoint("conv_persist", 6, tokens2, self.model_id, b"state_persist_6")

        # Create a corrupt file in the store directory
        corrupt_path = os.path.join(self.tmp_dir, "conv_corrupt1234567890abcdef.json")
        with open(corrupt_path, "w") as f:
            f.write("NOT_VALID_JSON{{{")

        # Create a file with malformed base64 / invalid schema
        malformed_path = os.path.join(self.tmp_dir, "conv_malformed1234567890ab.json")
        with open(malformed_path, "w") as f:
            json.dump({
                "conversation_id": "conv_bad",
                "checkpoints": [{"pos": 2, "state_bytes_b64": "!!!invalid_b64!!!"}]
            }, f)

        # Initialize a new SSMCheckpointStore instance pointing at the same directory
        store2 = SSMCheckpointStore(rolling_limit=10, storage_dir=self.tmp_dir)
        self.assertIn("conv_persist", store2.store)
        self.assertEqual(len(store2.store["conv_persist"]), 2)

        ckpt, pos = store2.get_newest_compatible_checkpoint("conv_persist", tokens2, self.model_id)
        self.assertIsNotNone(ckpt)
        self.assertEqual(pos, 6)
        self.assertEqual(ckpt.state_bytes, b"state_persist_6")

    def test_persistence_preserves_rolling_limit(self):
        """Test rolling eviction across store instances."""
        self.store.set_rolling_limit(3)
        for i in range(1, 7):
            self.store.save_checkpoint("conv_roll", i, list(range(i)), self.model_id, f"state_{i}".encode())

        store2 = SSMCheckpointStore(rolling_limit=3, storage_dir=self.tmp_dir)
        self.assertEqual(len(store2.store["conv_roll"]), 3)
        positions = [c.pos for c in store2.store["conv_roll"]]
        self.assertEqual(positions, [4, 5, 6])

    def test_hybrid_restore_failure_returns_zero(self):
        """Test hybrid restore returns 0 when partial KV removal fails."""
        mock_llm = MockLLM(is_hybrid=True, should_fail_rm=True)
        mock_llm._active_conversation_id = "conv_fail"
        tokens = [1, 2, 3, 4]
        ckpt = self.store.save_checkpoint("conv_fail", 4, tokens, self.model_id, b"state_bytes")

        reused = apply_checkpoint_to_llm(mock_llm, ckpt, tokens)
        self.assertEqual(reused, 0)
        self.assertEqual(mock_llm.n_tokens, 0)
        self.assertEqual(mock_llm.recurrent_state, b"")

    def test_conversation_id_extraction_and_fallback(self):
        """Test conversation ID derivation: explicit wins, deterministic fallback stable across turns."""
        # Explicit conversation_id wins
        job_explicit = {"conversation_id": "explicit_123", "messages": [{"role": "user", "content": "Hello"}]}
        self.assertEqual(_extract_conversation_id(job_explicit), "explicit_123")

        # Explicit session_id wins
        job_session = {"session_id": "session_abc", "messages": [{"role": "user", "content": "Hello"}]}
        self.assertEqual(_extract_conversation_id(job_session), "session_abc")

        # Explicit user wins
        job_user = {"user": "user_xyz", "messages": [{"role": "user", "content": "Hello"}]}
        self.assertEqual(_extract_conversation_id(job_user), "user_xyz")

        # Fallback for turn 1
        job_turn1 = {"messages": [{"role": "user", "content": "Write a python script"}]}
        id_turn1 = _extract_conversation_id(job_turn1)
        self.assertIsNotNone(id_turn1)
        self.assertTrue(id_turn1.startswith("auto_"))

        # Fallback for turn 2 (appended assistant + user turn) -> must produce EXACT same ID
        job_turn2 = {
            "messages": [
                {"role": "user", "content": "Write a python script"},
                {"role": "assistant", "content": "Here is the script:"},
                {"role": "user", "content": "Now add tests"},
            ]
        }
        id_turn2 = _extract_conversation_id(job_turn2)
        self.assertEqual(id_turn1, id_turn2)

        # Fallback with system message prepended in multi-turn
        job_sys_turn1 = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Write a python script"},
            ]
        }
        id_sys_turn1 = _extract_conversation_id(job_sys_turn1)
        self.assertNotEqual(id_turn1, id_sys_turn1)

        job_sys_turn2 = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Write a python script"},
                {"role": "assistant", "content": "Sure, here it is."},
            ]
        }
        self.assertEqual(_extract_conversation_id(job_sys_turn2), id_sys_turn1)

        # Different first user message produces different ID
        job_different = {"messages": [{"role": "user", "content": "Different query entirely"}]}
        id_diff = _extract_conversation_id(job_different)
        self.assertNotEqual(id_turn1, id_diff)

        # No user message returns None
        job_no_user = {"messages": [{"role": "system", "content": "System only"}]}
        self.assertIsNone(_extract_conversation_id(job_no_user))

    def test_prompt_token_rendering_template_kwargs(self):
        """Test _get_prompt_tokens_for_job reflects enable_thinking, reasoning_effort, and tools."""
        class DummyLLM:
            def __init__(self):
                self.tokenized_calls = []

            def apply_chat_template(self, messages, tools=None, enable_thinking=None, reasoning_effort=None, **kwargs):
                buf = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)
                if tools:
                    buf += f"\nTOOLS: {len(tools)}"
                if enable_thinking is not None:
                    buf += f"\nTHINKING: {enable_thinking}"
                if reasoning_effort is not None:
                    buf += f"\nEFFORT: {reasoning_effort}"
                return buf

            def tokenize(self, text_bytes, add_bos=False):
                text = text_bytes.decode("utf-8")
                self.tokenized_calls.append(text)
                return [len(w) for w in text.split()]

        mock_llm = DummyLLM()

        # With thinking kwargs
        chat_kwargs_1 = {
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": {"name": "test_fn"}}],
            "enable_thinking": False,
            "reasoning_effort": "low",
        }
        toks_1 = _get_prompt_tokens_for_job(mock_llm, "chat", chat_kwargs_1, None)
        self.assertTrue(len(toks_1) > 0)

        # Tokenize was called with rendered template containing thinking & effort & tools
        call_args = mock_llm.tokenized_calls[-1]
        self.assertIn("THINKING: False", call_args)
        self.assertIn("EFFORT: low", call_args)
        self.assertIn("TOOLS: 1", call_args)

    def test_notebook_generator_embeds_ssm_manager_before_runner(self):
        """Test NotebookGenerator embeds ssm_checkpoint_manager.py before runner and client code."""
        gen = NotebookGenerator(
            worker_script_source="# worker script",
            inference_subprocess_file_source="# subprocess script",
            ssm_manager_file_source="# ssm manager script",
            model_capabilities_file_source="# model capabilities script",
        )
        deployment = DeploymentState(
            deployment_id="dep-1",
            account_id="acc-1",
            model_name="model",
            model_repo="org/repo",
            model_file="model.gguf",
            notebook_id="org/orchestrated-inference-dep-1",
            notebook_url="https://kaggle.com/org/orchestrated-inference-dep-1",
            notebook_status="running",
            worker_id="w-1",
            created_at=time.time(),
        )
        config = OrchestratorConfig(
            proxy_url="http://proxy:8000",
            proxy_shared_secret="sec",
            orchestrator_port=5000,
            accounts=[],
            hf_token="",
            quota_refresh_interval_minutes=10,
            deployment_status_check_interval_seconds=30,
        )
        nb = gen.generate(deployment, config)
        cells = nb["cells"]

        cell_sources = ["".join(c["source"]) for c in cells]

        # Check that ssm_checkpoint_manager.py writefile is present
        ssm_idx = next((i for i, s in enumerate(cell_sources) if "%%writefile ssm_checkpoint_manager.py" in s), None)
        runner_idx = next((i for i, s in enumerate(cell_sources) if "%%writefile inference_runner_proc.py" in s), None)
        worker_idx = next((i for i, s in enumerate(cell_sources) if "%%writefile inference_server_kaggle.py" in s), None)

        self.assertIsNotNone(ssm_idx, "ssm_checkpoint_manager.py cell missing from generated notebook")
        self.assertIsNotNone(runner_idx, "inference_runner_proc.py cell missing from generated notebook")
        self.assertIsNotNone(worker_idx, "inference_server_kaggle.py cell missing from generated notebook")

        self.assertLess(ssm_idx, runner_idx, "ssm_checkpoint_manager.py must come before inference_runner_proc.py")
        self.assertLess(ssm_idx, worker_idx, "ssm_checkpoint_manager.py must come before inference_server_kaggle.py")


    def test_positive_confirmation_cache_removal(self):
        """Test apply_checkpoint_to_llm positively confirms KV removal (None, 0, False, or missing API fails; >0 and True succeed)."""
        tokens = [1, 2, 3, 4]
        ckpt = self.store.save_checkpoint("conv_pos_check", 4, tokens, self.model_id, b"state_bytes")

        # Test 1: kv_cache_seq_rm returns None -> fails
        mock_llm_none = MockLLM(is_hybrid=True)
        mock_llm_none._active_conversation_id = "conv_pos_check"
        mock_llm_none._ctx.kv_cache_seq_rm = lambda *args: None
        reused = apply_checkpoint_to_llm(mock_llm_none, ckpt, tokens)
        self.assertEqual(reused, 0)
        self.assertEqual(mock_llm_none.n_tokens, 0)

        # Test 2: kv_cache_seq_rm returns integer 0 -> fails
        mock_llm_zero = MockLLM(is_hybrid=True)
        mock_llm_zero._active_conversation_id = "conv_pos_check"
        mock_llm_zero._ctx.kv_cache_seq_rm = lambda *args: 0
        reused = apply_checkpoint_to_llm(mock_llm_zero, ckpt, tokens)
        self.assertEqual(reused, 0)
        self.assertEqual(mock_llm_zero.n_tokens, 0)

        # Test 3: kv_cache_seq_rm returns False -> fails
        mock_llm_false = MockLLM(is_hybrid=True)
        mock_llm_false._active_conversation_id = "conv_pos_check"
        mock_llm_false._ctx.kv_cache_seq_rm = lambda *args: False
        reused = apply_checkpoint_to_llm(mock_llm_false, ckpt, tokens)
        self.assertEqual(reused, 0)
        self.assertEqual(mock_llm_false.n_tokens, 0)

        # Test 4: Context without removal API at all -> fails
        mock_llm_no_api = MockLLM(is_hybrid=True)
        mock_llm_no_api._active_conversation_id = "conv_pos_check"
        mock_llm_no_api._ctx = object()
        reused = apply_checkpoint_to_llm(mock_llm_no_api, ckpt, tokens)
        self.assertEqual(reused, 0)
        self.assertEqual(mock_llm_no_api.n_tokens, 0)

        # Test 5: kv_cache_seq_rm returns positive integer (> 0) -> succeeds
        mock_llm_pos_int = MockLLM(is_hybrid=True)
        mock_llm_pos_int._active_conversation_id = "conv_pos_check"
        mock_llm_pos_int._ctx.kv_cache_seq_rm = lambda *args: 2
        reused = apply_checkpoint_to_llm(mock_llm_pos_int, ckpt, tokens)
        self.assertEqual(reused, 4)
        self.assertEqual(mock_llm_pos_int.n_tokens, 4)

        # Test 6: kv_cache_seq_rm returns True -> succeeds
        mock_llm_true = MockLLM(is_hybrid=True)
        mock_llm_true._active_conversation_id = "conv_pos_check"
        mock_llm_true._ctx.kv_cache_seq_rm = lambda *args: True
        reused = apply_checkpoint_to_llm(mock_llm_true, ckpt, tokens)
        self.assertEqual(reused, 4)
        self.assertEqual(mock_llm_true.n_tokens, 4)

    def test_hybrid_cross_process_persistence_semantics(self):
        """Test cross-process hybrid restoration: sequence_full succeeds; recurrent_partial returns 0."""
        tokens = [1, 2, 3, 4]
        # Save sequence_full checkpoint
        ckpt_full = self.store.save_checkpoint(
            "conv_hybrid_full", 4, tokens, self.model_id, b"state_full_seq", state_kind="sequence_full"
        )
        self.assertEqual(ckpt_full.state_kind, "sequence_full")

        # Save recurrent_partial checkpoint
        ckpt_partial = self.store.save_checkpoint(
            "conv_hybrid_part", 4, tokens, self.model_id, b"state_partial_seq", state_kind="recurrent_partial"
        )
        self.assertEqual(ckpt_partial.state_kind, "recurrent_partial")

        # Create a new store instance (simulating fresh runner process)
        store2 = SSMCheckpointStore(rolling_limit=10, storage_dir=self.tmp_dir)

        # Fresh LLM on new process (no active conversation)
        llm_fresh_1 = MockLLM(is_hybrid=True)
        llm_fresh_1._active_conversation_id = None

        loaded_ckpt_full, pos_full = store2.get_newest_compatible_checkpoint("conv_hybrid_full", tokens, self.model_id)
        self.assertIsNotNone(loaded_ckpt_full)
        self.assertEqual(loaded_ckpt_full.state_kind, "sequence_full")
        reused_full = apply_checkpoint_to_llm(llm_fresh_1, loaded_ckpt_full, tokens)
        self.assertEqual(reused_full, 4)
        self.assertEqual(llm_fresh_1.n_tokens, 4)
        self.assertEqual(llm_fresh_1._active_conversation_id, "conv_hybrid_full")

        # Fresh LLM with partial checkpoint -> must return 0
        llm_fresh_2 = MockLLM(is_hybrid=True)
        llm_fresh_2._active_conversation_id = None

        loaded_ckpt_part, pos_part = store2.get_newest_compatible_checkpoint("conv_hybrid_part", tokens, self.model_id)
        self.assertIsNotNone(loaded_ckpt_part)
        self.assertEqual(loaded_ckpt_part.state_kind, "recurrent_partial")
        reused_part = apply_checkpoint_to_llm(llm_fresh_2, loaded_ckpt_part, tokens)
        self.assertEqual(reused_part, 0)
        self.assertEqual(llm_fresh_2.n_tokens, 0)

    def test_disk_byte_cap_eviction(self):
        """Test total disk-byte cap eviction to keep storage strictly bounded."""
        # Create store with very small disk cap (e.g. 25 bytes)
        small_cap_store = SSMCheckpointStore(rolling_limit=10, storage_dir=self.tmp_dir, max_disk_bytes=25)
        small_cap_store.save_checkpoint("c1", 2, [1, 2], self.model_id, b"1234567890")
        small_cap_store.save_checkpoint("c2", 2, [1, 2], self.model_id, b"1234567890")
        small_cap_store.save_checkpoint("c3", 2, [1, 2], self.model_id, b"1234567890")

        total_bytes = sum(sum(c.size_bytes for c in ckpts) for ckpts in small_cap_store.store.values())
        self.assertLessEqual(total_bytes, 25)

    def test_disk_load_validation_rejects_corrupt_entries(self):
        """Test validation on disk load rejects invalid pos, empty model, prefix length mismatch, invalid state_kind, and hash mismatch."""
        # 1. Filename hash mismatch
        wrong_hash_file = os.path.join(self.tmp_dir, "conv_000000000000000000000000.json")
        with open(wrong_hash_file, "w") as f:
            json.dump({
                "conversation_id": "real_conv_id",
                "checkpoints": [{"pos": 2, "prefix_tokens": [1, 2], "model_id": "m1", "state_bytes_b64": "AA=="}]
            }, f)

        # 2. pos <= 0, prefix length < pos, empty model, invalid state_kind
        conv_id = "test_invalid_fields"
        safe_key = os.path.join(self.tmp_dir, f"conv_{hashlib.sha256(conv_id.encode()).hexdigest()[:24]}.json")
        with open(safe_key, "w") as f:
            json.dump({
                "conversation_id": conv_id,
                "checkpoints": [
                    {"pos": 0, "prefix_tokens": [1, 2], "model_id": "m1", "state_bytes_b64": "AA=="},
                    {"pos": 5, "prefix_tokens": [1, 2], "model_id": "m1", "state_bytes_b64": "AA=="},  # len < pos
                    {"pos": 2, "prefix_tokens": [1, 2], "model_id": "", "state_bytes_b64": "AA=="},     # empty model
                    {"pos": 2, "prefix_tokens": [1, 2], "model_id": "valid_m", "state_kind": "invalid_kind", "state_bytes_b64": "AA=="}, # bad kind
                    {"pos": 2, "prefix_tokens": [1, 2], "model_id": "valid_m", "state_kind": "recurrent_partial", "state_bytes_b64": "AA=="}, # valid
                ]
            }, f)

        store = SSMCheckpointStore(rolling_limit=10, storage_dir=self.tmp_dir)
        self.assertNotIn("real_conv_id", store.store)
        self.assertIn(conv_id, store.store)
        self.assertEqual(len(store.store[conv_id]), 1)
        self.assertEqual(store.store[conv_id][0].model_id, "valid_m")

        # 3. Saving with invalid state_kind raises ValueError
        with self.assertRaises(ValueError):
            self.store.save_checkpoint("c_bad", 2, [1, 2], self.model_id, b"state", state_kind="unsupported")

    def test_fallback_conversation_id_model_and_system_sensitivity(self):
        """Test fallback ID changes when model or system prompt differs, but remains stable across turns."""
        job_base = {
            "model": "model-a",
            "messages": [
                {"role": "system", "content": "You are assistant A."},
                {"role": "user", "content": "Explain quantum computing."},
            ]
        }
        id_base = _extract_conversation_id(job_base)

        # Different model identity
        job_diff_model = {
            "model": "model-b",
            "messages": [
                {"role": "system", "content": "You are assistant A."},
                {"role": "user", "content": "Explain quantum computing."},
            ]
        }
        id_diff_model = _extract_conversation_id(job_diff_model)
        self.assertNotEqual(id_base, id_diff_model)

        # Different system message
        job_diff_sys = {
            "model": "model-a",
            "messages": [
                {"role": "system", "content": "You are assistant B."},
                {"role": "user", "content": "Explain quantum computing."},
            ]
        }
        id_diff_sys = _extract_conversation_id(job_diff_sys)
        self.assertNotEqual(id_base, id_diff_sys)

        # Appended later turns with same base -> must remain stable
        job_appended = {
            "model": "model-a",
            "messages": [
                {"role": "system", "content": "You are assistant A."},
                {"role": "user", "content": "Explain quantum computing."},
                {"role": "assistant", "content": "Quantum computing uses qubits..."},
                {"role": "user", "content": "Tell me more."},
            ]
        }
        id_appended = _extract_conversation_id(job_appended)
        self.assertEqual(id_base, id_appended)

    def test_jinja_template_custom_globals_and_kwargs(self):
        """Test chat formatting using verified formatter and strict fallback rejection."""
        class DummyLLM:
            def __init__(self):
                self.chat_handler = MagicMock()

            def _chat_formatter(self, messages, tools=None, enable_thinking=None, reasoning_effort=None, **kwargs):
                return f"<prompt with {len(messages)} messages>"

            def tokenize(self, text_bytes, add_bos=False):
                return [1, 2, 3]

        mock_llm = DummyLLM()
        chat_kwargs = {
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [{"type": "function", "function": {"name": "f1"}}],
            "enable_thinking": False,
        }
        tokens = _get_prompt_tokens_for_job(mock_llm, "chat", chat_kwargs, None)
        self.assertEqual(len(tokens), 3)
        self.assertFalse(mock_llm.chat_handler.called, "chat_handler must not be called as a formatter")

        # Unverified / missing formatter yields [] strictly
        class UnverifiedLLM:
            def __init__(self):
                self.metadata = {"tokenizer.chat_template": "raw template without verified engine"}
                self.chat_handler = MagicMock()

        unverified_llm = UnverifiedLLM()
        tokens_err = _get_prompt_tokens_for_job(unverified_llm, "chat", chat_kwargs, None)
        self.assertEqual(tokens_err, [])
        self.assertFalse(unverified_llm.chat_handler.called)

    def test_closure_handler_formatter_extraction(self):
        """Test extraction of chat_formatter from completion handler closure without calling handler (runtime layout)."""
        class FakeResponse:
            def __init__(self, prompt, added_special):
                self.prompt = prompt
                self.added_special = added_special

        class FakeJinja2ChatFormatter:
            def __init__(self, template="template", eos_token="<eos>", bos_token="<bos>", add_generation_prompt=True, stop_token_ids=None):
                self.template = template
                self.eos_token = eos_token
                self.bos_token = bos_token
                self.add_generation_prompt = add_generation_prompt
                self.stop_token_ids = stop_token_ids
                self.calls = []

            def __call__(self, *, messages, functions=None, function_call=None, tools=None, tool_choice=None, **kwargs):
                if "add_generation_prompt" in kwargs:
                    raise TypeError("Template.render() got multiple values for keyword argument 'add_generation_prompt'")
                self.calls.append({"messages": messages, "tools": tools, "tool_choice": tool_choice, "kwargs": kwargs})
                prompt_suffix = "assistant" if self.add_generation_prompt else "end"
                return FakeResponse(f"<formatted {len(messages)} {prompt_suffix}>", added_special=True)

        fake_chat_formatter = FakeJinja2ChatFormatter(add_generation_prompt=True)

        def create_fake_handler(chat_formatter):
            def handler(llama, messages, **kwargs):
                _ = chat_formatter
                raise RuntimeError("Handler completion function must never be executed!")
            return handler

        fake_handler = create_fake_handler(fake_chat_formatter)

        class RuntimeMirroredLlama:
            def __init__(self):
                # Exact runtime property layout on llama-cpp-python
                self.chat_format = "chat_template.default"
                self._chat_handlers = {"chat_template.default": fake_handler}
                self._chat_formatter = None
                self.chat_handler = None
                self.tokenize_calls = []

            def tokenize(self, text_bytes, add_bos=False, special=False):
                self.tokenize_calls.append((text_bytes.decode("utf-8"), add_bos, special))
                return [10, 20, 30]

        llm = RuntimeMirroredLlama()
        chat_kwargs = {
            "messages": [{"role": "user", "content": "Test"}],
            "tools": [{"type": "function", "function": {"name": "f1"}}],
            "tool_choice": "auto",
            "enable_thinking": False,
            "reasoning_effort": "high",
        }

        # 1. Test add_generation_prompt=True (matches formatter default)
        tokens = _get_prompt_tokens_for_job(llm, "chat", chat_kwargs, None, add_generation_prompt=True)
        self.assertEqual(tokens, [10, 20, 30])
        self.assertEqual(len(fake_chat_formatter.calls), 1)
        self.assertEqual(fake_chat_formatter.calls[0]["messages"], chat_kwargs["messages"])
        self.assertEqual(fake_chat_formatter.calls[0]["tools"], chat_kwargs["tools"])
        self.assertEqual(fake_chat_formatter.calls[0]["tool_choice"], "auto")
        self.assertEqual(fake_chat_formatter.calls[0]["kwargs"]["enable_thinking"], False)
        self.assertEqual(fake_chat_formatter.calls[0]["kwargs"]["reasoning_effort"], "high")

        # Verify tokenize with special=True
        self.assertEqual(len(llm.tokenize_calls), 1)
        text, add_bos, special = llm.tokenize_calls[0]
        self.assertEqual(text, "<formatted 1 assistant>")
        self.assertEqual(add_bos, False)
        self.assertEqual(special, True)

        # 2. Test add_generation_prompt=False (clones formatter without mutating original)
        tokens_no_gen = _get_prompt_tokens_for_job(llm, "chat", chat_kwargs, None, add_generation_prompt=False)
        self.assertEqual(tokens_no_gen, [10, 20, 30])
        # Original formatter's add_generation_prompt must remain True
        self.assertTrue(fake_chat_formatter.add_generation_prompt)
        text_no_gen, add_bos_2, special_2 = llm.tokenize_calls[1]
        self.assertEqual(text_no_gen, "<formatted 1 end>")
        self.assertEqual(add_bos_2, False)
        self.assertEqual(special_2, True)

    def test_chat_maybe_save_ssm_checkpoint_skips_when_formatter_unavailable(self):
        """Test chat _maybe_save_ssm_checkpoint skips saving when exact formatter returns [] even with _input_ids."""
        class UnformattedLlama:
            def __init__(self):
                self._is_hybrid = True
                self.model_path = "test_model"
                self.n_tokens = 50
                self._input_ids = [42] * 50
                self.recurrent_state = b"state"
                self._chat_handlers = {}
                self._chat_formatter = None
                self.chat_handler = None

            def tokenize(self, text_bytes, **kwargs):
                return [1, 2, 3]

        from inference_runner_proc import _maybe_save_ssm_checkpoint
        llm = UnformattedLlama()
        conv_id = "test_conv_no_formatter"
        GLOBAL_CHECKPOINT_STORE.clear_conversation(conv_id)

        chat_kwargs = {"messages": [{"role": "user", "content": "hello"}]}
        asst_msg = {"role": "assistant", "content": "world"}

        _maybe_save_ssm_checkpoint(
            llm,
            is_ssm=True,
            conv_id=conv_id,
            model_id=llm.model_path,
            job_id="test_job_1",
            chat_kwargs=chat_kwargs,
            asst_msg=asst_msg,
        )

        # Must not save any checkpoint when exact formatter is unavailable
        self.assertEqual(len(GLOBAL_CHECKPOINT_STORE.store.get(conv_id, [])), 0)

    def test_exact_formatter_multi_turn_continuation_prefix_identity(self):
        """Regression integration test: turn 1 evaluated prefix matches continuation prefix even when canonical has trailing tokens."""
        class FormattedLlama:
            def __init__(self):
                self._is_hybrid = True
                self.model_path = "test_hybrid_model"
                self.n_tokens = 0
                self._input_ids = [0] * 1024
                self.recurrent_state = b"full_seq_state"

            def _chat_formatter(self, messages, add_generation_prompt=True, **kwargs):
                # Canonical formatting returns messages + trailing EOS tag (<|im_end|>)
                parts = []
                for m in messages:
                    parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>")
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant\n")
                return "\n".join(parts)

            def tokenize(self, text_bytes, add_bos=False, special=True):
                text = text_bytes.decode("utf-8")
                # Deterministic word-level tokens
                return [hash(w) % 10000 + 1 for w in text.split()]

        from inference_runner_proc import _maybe_save_ssm_checkpoint, _get_prompt_tokens_for_job

        llm = FormattedLlama()
        conv_id = "runner_restart_conv_boundary"
        GLOBAL_CHECKPOINT_STORE.clear_conversation(conv_id)

        # Turn 1: User asks question
        turn1_messages = [{"role": "user", "content": "hello world"}]
        turn1_kwargs = {"messages": turn1_messages}
        prompt1_tokens = _get_prompt_tokens_for_job(llm, "chat", turn1_kwargs, None)
        self.assertTrue(len(prompt1_tokens) > 0)

        # Simulate turn 1 generation: assistant emits "I am helpful assistant"
        # Evaluated tokens in llama context include prompt + generated text without trailing unevaluated EOS terminator
        asst_msg = {"role": "assistant", "content": "I am helpful assistant"}
        turn1_post_kwargs = {"messages": turn1_messages + [asst_msg]}
        canonical_tokens = _get_prompt_tokens_for_job(llm, "chat", turn1_post_kwargs, None, add_generation_prompt=False)
        self.assertTrue(len(canonical_tokens) >= 2)

        # Evaluated tokens: canonical prefix minus 2 trailing stop tokens (e.g. 35 evaluated vs 37 canonical)
        evaluated_tokens = canonical_tokens[:-2]
        llm.n_tokens = len(evaluated_tokens)
        for i, t in enumerate(evaluated_tokens):
            llm._input_ids[i] = t

        # 1. Case: evaluated tokens is exact prefix of longer canonical tokens -> saves at len(evaluated_tokens)
        _maybe_save_ssm_checkpoint(
            llm,
            is_ssm=True,
            conv_id=conv_id,
            model_id=llm.model_path,
            job_id="job_turn1_prefix",
            chat_kwargs=turn1_kwargs,
            asst_msg=asst_msg,
        )

        turn2_messages = turn1_messages + [asst_msg] + [{"role": "user", "content": "what can you do"}]
        turn2_kwargs = {"messages": turn2_messages}
        prompt2_tokens = _get_prompt_tokens_for_job(llm, "chat", turn2_kwargs, None)

        ckpt, match_pos = GLOBAL_CHECKPOINT_STORE.get_newest_compatible_checkpoint(
            conv_id, prompt2_tokens, llm.model_path
        )
        self.assertIsNotNone(ckpt, "Turn 2 continuation must find checkpoint saved at evaluated prefix length")
        self.assertEqual(match_pos, len(evaluated_tokens))
        self.assertEqual(ckpt.pos, len(evaluated_tokens))
        self.assertEqual(ckpt.state_kind, "sequence_full")
        self.assertEqual(tuple(prompt2_tokens[:match_pos]), ckpt.prefix_tokens)

        # 2. Case: mismatch before evaluated end -> skips
        GLOBAL_CHECKPOINT_STORE.clear_conversation("conv_mismatch")
        llm._input_ids[0] = 99999  # Corrupt first token so lcp != len(evaluated)
        _maybe_save_ssm_checkpoint(
            llm,
            is_ssm=True,
            conv_id="conv_mismatch",
            model_id=llm.model_path,
            job_id="job_mismatch",
            chat_kwargs=turn1_kwargs,
            asst_msg=asst_msg,
        )
        self.assertEqual(len(GLOBAL_CHECKPOINT_STORE.store.get("conv_mismatch", [])), 0)

        # 3. Case: exact equal evaluated and canonical -> saves
        GLOBAL_CHECKPOINT_STORE.clear_conversation("conv_exact_equal")
        llm.n_tokens = len(canonical_tokens)
        for i, t in enumerate(canonical_tokens):
            llm._input_ids[i] = t
        _maybe_save_ssm_checkpoint(
            llm,
            is_ssm=True,
            conv_id="conv_exact_equal",
            model_id=llm.model_path,
            job_id="job_exact_equal",
            chat_kwargs=turn1_kwargs,
            asst_msg=asst_msg,
        )
        self.assertEqual(len(GLOBAL_CHECKPOINT_STORE.store.get("conv_exact_equal", [])), 1)
        self.assertEqual(GLOBAL_CHECKPOINT_STORE.store["conv_exact_equal"][0].pos, len(canonical_tokens))

    def test_is_recurrent_model_hybrid_flag_detection(self):
        """Regression test: is_recurrent_model returns True for Qwen3.5 hybrid where _is_recurrent=False and _is_hybrid=True."""
        # 1. Qwen3.5 hybrid scenario: _is_recurrent is False, but _is_hybrid is True
        llm_qwen_hybrid = MagicMock()
        llm_qwen_hybrid._is_recurrent = False
        llm_qwen_hybrid._is_hybrid = True
        self.assertTrue(is_recurrent_model(llm_qwen_hybrid))

        # 2. Pure recurrent model scenario (e.g. Mamba): _is_recurrent is True, _is_hybrid is False
        llm_mamba = MagicMock()
        llm_mamba._is_recurrent = True
        llm_mamba._is_hybrid = False
        self.assertTrue(is_recurrent_model(llm_mamba))

        # 3. Standard transformer: both False
        llm_transformer = MagicMock()
        llm_transformer._is_recurrent = False
        llm_transformer._is_hybrid = False
        llm_transformer._model = None
        llm_transformer._ctx = None
        llm_transformer.model = None
        llm_transformer.ctx = None
        self.assertFalse(is_recurrent_model(llm_transformer))

    def test_numpy_int32_tokens_persistence_and_reload(self):
        """Regression test: Checkpoint with numpy.int32 tokens persists without JSON serialization error and reloads properly."""
        import numpy as np

        # Create numpy.int32 token array as provided by llm._input_ids
        np_tokens = np.array([101, 202, 303, 404], dtype=np.int32)
        pos = np.int32(4)

        # Save checkpoint to disk
        ckpt = self.store.save_checkpoint(
            "conv_np_int32",
            pos,
            np_tokens,
            self.model_id,
            b"np_state_payload",
            state_kind="sequence_full",
        )
        self.assertEqual(ckpt.pos, 4)
        self.assertIsInstance(ckpt.prefix_tokens, tuple)
        self.assertIsInstance(ckpt.prefix_tokens[0], int)

        # Verify persisted JSON file on disk exists and contains pure python ints
        conv_file = self.store._get_conv_file_path("conv_np_int32")
        self.assertTrue(os.path.exists(conv_file))
        with open(conv_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["checkpoints"][0]["prefix_tokens"], [101, 202, 303, 404])
        self.assertIsInstance(data["checkpoints"][0]["prefix_tokens"][0], int)

        # Initialize fresh store to reload from disk
        store2 = SSMCheckpointStore(rolling_limit=10, storage_dir=self.tmp_dir)
        loaded_ckpt, loaded_pos = store2.get_newest_compatible_checkpoint("conv_np_int32", np_tokens, self.model_id)
        self.assertIsNotNone(loaded_ckpt)
        self.assertEqual(loaded_pos, 4)
        self.assertEqual(loaded_ckpt.state_bytes, b"np_state_payload")

    def test_chat_checkpoint_saving_handles_tool_calls_and_none_content(self):
        """Test _maybe_save_ssm_checkpoint and _get_prompt_tokens_for_job with assistant tool calls and content=None."""
        class MockJinjaChatFormatter:
            def __init__(self, template="template", eos_token="<eos>", bos_token="", add_generation_prompt=True, stop_token_ids=None):
                self.template = template
                self.eos_token = eos_token
                self.bos_token = bos_token
                self.add_generation_prompt = add_generation_prompt
                self.stop_token_ids = stop_token_ids

            def __call__(self, *, messages, **kwargs):
                # Ensure no message has content=None when rendering
                for m in messages:
                    if m.get("content") is None:
                        raise TypeError("can only concatenate str (not 'NoneType') to str")
                suffix = "<gen>" if self.add_generation_prompt else "<end>"
                return MagicMock(prompt=f"<formatted {len(messages)} {suffix}>", added_special=True, prompt_tokens=None)

        mock_formatter = MockJinjaChatFormatter(add_generation_prompt=True)

        def create_handler(formatter):
            def handler(llama, messages, **kwargs):
                _ = formatter
                return {}
            return handler

        handler = create_handler(mock_formatter)

        class MockLlamaInstance:
            def __init__(self):
                self.chat_format = "chat_template.default"
                self._chat_handlers = {"chat_template.default": handler}
                self._chat_formatter = None
                self.chat_handler = None
                self._is_hybrid = True
                self.model_path = "test_hybrid_qwen"
                self.recurrent_state = b"recurrent_state_bytes"
                self.n_tokens = 4
                self._input_ids = [10, 20, 30, 40]
                self.metadata = {"tokenizer.chat_template": "template"}

            def tokenize(self, text_bytes, add_bos=False, special=False):
                return [10, 20, 30, 40]

            def token_eos(self):
                return 100

            def token_bos(self):
                return -1

        llm = MockLlamaInstance()
        conv_id = "test_conv_tool_calls_none"
        GLOBAL_CHECKPOINT_STORE.clear_conversation(conv_id)

        chat_kwargs = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "run bash command"},
            ],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
            "tool_choice": "auto",
        }

        # Assistant emitted a tool call with content=None and string arguments
        asst_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": '{"command": "ls"}',
                    },
                }
            ],
        }

        _maybe_save_ssm_checkpoint(
            llm,
            is_ssm=True,
            conv_id=conv_id,
            model_id=llm.model_path,
            job_id="job_tool_call_test",
            chat_kwargs=chat_kwargs,
            asst_msg=asst_msg,
        )

        ckpts = GLOBAL_CHECKPOINT_STORE.store.get(conv_id, [])
        self.assertEqual(len(ckpts), 1, "Checkpoint must be saved successfully despite content=None in tool_calls assistant message")
        self.assertEqual(ckpts[0].pos, 4)

    def test_streaming_done_emitted_before_checkpoint_persistence(self):
        """Regression test: verify 'done' event is emitted before checkpoint save, while checkpoint still executes."""
        import inference_runner_proc

        class MockJinjaChatFormatter:
            def __init__(self, template="template", eos_token="<eos>", bos_token="", add_generation_prompt=True, stop_token_ids=None):
                self.template = template
                self.eos_token = eos_token
                self.bos_token = bos_token
                self.add_generation_prompt = add_generation_prompt
                self.stop_token_ids = stop_token_ids

            def __call__(self, *, messages, **kwargs):
                return MagicMock(prompt="formatted prompt", added_special=True, prompt_tokens=None)

        mock_formatter = MockJinjaChatFormatter(add_generation_prompt=True)

        def create_handler(formatter):
            def handler(llama, messages, **kwargs):
                _ = formatter
                return {}
            return handler

        class MockLlamaInstance:
            def __init__(self):
                self.chat_format = "chat_template.default"
                self._chat_handlers = {"chat_template.default": create_handler(mock_formatter)}
                self._chat_formatter = None
                self.chat_handler = None
                self._is_hybrid = True
                self.model_path = "test_model_order"
                self.recurrent_state = b"state_payload_123"
                self.n_tokens = 3
                self._input_ids = [1, 2, 3]
                self.metadata = {"tokenizer.chat_template": "template"}

            def tokenize(self, b, add_bos=False, special=False):
                return [1, 2, 3]

            def token_eos(self):
                return 100

            def create_chat_completion(self, stream=True, **kwargs):
                yield {"choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]}
                yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

        llm = MockLlamaInstance()
        conv_id = "test_conv_stream_done_order"
        GLOBAL_CHECKPOINT_STORE.clear_conversation(conv_id)
        job = {
            "kind": "chat",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
            "conversation_id": conv_id,
        }

        events = []

        def mock_emit(obj):
            events.append(("emit", obj.get("type")))

        orig_save = GLOBAL_CHECKPOINT_STORE.save_checkpoint

        def mock_save(*args, **kwargs):
            events.append(("save_checkpoint", args[0]))
            return orig_save(*args, **kwargs)

        with patch.object(inference_runner_proc, "_emit", side_effect=mock_emit), \
             patch.object(GLOBAL_CHECKPOINT_STORE, "save_checkpoint", side_effect=mock_save):
            inference_runner_proc._run_job_unlocked(llm, job, "job_test_stream_order")

        self.assertIn(("emit", "done"), events)
        self.assertIn(("save_checkpoint", conv_id), events)
        done_idx = events.index(("emit", "done"))
        save_idx = events.index(("save_checkpoint", conv_id))
        self.assertLess(done_idx, save_idx, "done event must be emitted before checkpoint persistence")

        ckpts = GLOBAL_CHECKPOINT_STORE.store.get(conv_id, [])
        self.assertEqual(len(ckpts), 1, "SSM checkpoint must still be saved successfully before runner completes job")
        self.assertEqual(ckpts[0].pos, 3)



if __name__ == "__main__":
    unittest.main()
