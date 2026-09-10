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

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Client")))

from ssm_checkpoint_manager import (
    SSMCheckpoint,
    SSMCheckpointStore,
    is_recurrent_model,
    get_recurrent_state_bytes,
    set_recurrent_state_bytes,
    apply_checkpoint_to_llm,
)


class MockLLMContext:
    def __init__(self):
        self.removed_ranges = []

    def kv_cache_seq_rm(self, seq_id, p0, p1):
        self.removed_ranges.append((seq_id, p0, p1))
        return True


class MockLLM:
    def __init__(self, model_path="models/qwen3.5_hybrid.gguf", is_recurrent=True, is_hybrid=True):
        self.model_path = model_path
        self._is_recurrent = is_recurrent
        self._is_hybrid = is_hybrid
        self.n_tokens = 0
        self._input_ids = [0] * 4096
        self.input_ids = [0] * 4096
        self._requires_eval = False
        self._ctx = MockLLMContext()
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
        self.store = SSMCheckpointStore(rolling_limit=10)
        self.model_id = "test_qwen3.5_model"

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
        # Reduced from 6 down to 2 re-evaluated tokens!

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


if __name__ == "__main__":
    unittest.main()
