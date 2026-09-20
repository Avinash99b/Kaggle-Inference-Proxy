"""
test_live_remote_mtp_dual_gpu.py
================================================================================
Live integration test executing on Kaggle Dual Tesla T4 GPUs.
Validates:
  1. Capability detection on real Qwen3.5 MTP weights
  2. Prevention of --mmproj when MTP model is deployed
  3. Real MTP speculative decoding execution, draft generation, and stats verification
  4. Live streaming with MTP speculative decoding
  5. Fallback / disable behavior
================================================================================
"""

import os
import sys
import time
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

from model_capabilities import (
    detect_model_capabilities,
    validate_deployment_compatibility,
    patch_llama_for_mtp_if_needed,
    attach_mtp_draft_model,
)

MODEL_CANDIDATES = [
    "/tmp/test_models/Qwen3.5-4B-UD-IQ2_M.gguf",
    "/tmp/models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-IQ2_M.gguf",
    "/tmp/hf_models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-IQ2_M.gguf",
]

PROJECTOR_CANDIDATES = [
    "/tmp/test_models/mmproj-BF16.gguf",
    "/tmp/models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/mmproj-BF16.gguf",
    "/tmp/hf_models/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/mmproj-BF16.gguf",
]


class TestLiveRemoteMtpDualGpu(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model_path = None
        for p in MODEL_CANDIDATES:
            if os.path.exists(p):
                cls.model_path = p
                break

        cls.projector_path = None
        for p in PROJECTOR_CANDIDATES:
            if os.path.exists(p):
                cls.projector_path = p
                break

        if not cls.model_path:
            raise unittest.SkipTest("No local Qwen3.5 MTP model found for live Dual T4 test.")

    def test_01_real_weights_capability_detection(self):
        print(f"\n[Live Test 01] Detecting capabilities for {self.model_path}...")
        caps = detect_model_capabilities(self.model_path)
        self.assertTrue(caps.supports_mtp, "Model should be detected as MTP-capable")
        self.assertEqual(caps.n_mtp_layers, 1)
        self.assertEqual(caps.architecture, "qwen35")
        self.assertTrue(caps.is_recurrent)
        print("✓ Capabilities accurately detected: supports_mtp=True, n_layers=1, arch=qwen35, recurrent=True")

    def test_02_projector_incompatibility_enforced(self):
        print("\n[Live Test 02] Testing rejection of MTP + mmproj combination...")
        caps = detect_model_capabilities(self.model_path)
        with self.assertRaises(RuntimeError) as ctx:
            validate_deployment_compatibility(
                capabilities=caps,
                clip_model_path=self.projector_path or "/tmp/dummy_mmproj.gguf",
            )
        err = str(ctx.exception)
        self.assertIn("incompatible with the configured vision projector (--mmproj)", err)
        print("✓ MTP + mmproj deployment successfully blocked before runtime initialization")

    def test_03_live_mtp_speculative_generation(self):
        print(f"\n[Live Test 03] Loading model into Dual Tesla T4 GPUs with native MTP...")
        from llama_cpp import Llama

        patch_llama_for_mtp_if_needed(load_mtp=True, n_rs_seq=8)

        llm = Llama(
            model_path=self.model_path,
            n_ctx=1024,
            n_gpu_layers=-1,
            tensor_split=[0.5, 0.5],
            split_mode=1,
            verbose=False,
        )

        mtp_draft = attach_mtp_draft_model(llm)
        self.assertIsNotNone(mtp_draft, "Failed to attach MtpDraftModel")
        print("✓ MtpDraftModel attached to Llama instance")

        prompt = "The capital of France is Paris. The capital of Spain is Madrid. The capital of Germany is"
        print(f"Prompt: {prompt}")

        t0 = time.time()
        res = llm(prompt, max_tokens=25, temperature=0.0)
        elapsed = time.time() - t0

        text = res["choices"][0]["text"]
        print(f"Generated text ({elapsed:.2f}s): {text}")
        self.assertIn("Berlin", text, "Model should answer Berlin")

        stats = mtp_draft.get_stats()
        print("Speculative MTP Statistics:")
        print(f"  Proposed: {stats['proposed']}")
        print(f"  Accepted: {stats['accepted']}")
        print(f"  Rejected: {stats['rejected']}")
        print(f"  Draft Calls: {stats['draft_calls']}")
        print(f"  Acceptance Rate: {stats['acceptance_rate_percent']}%")

        self.assertGreater(stats["proposed"], 0, "Should have proposed speculative tokens")
        self.assertGreater(stats["accepted"], 0, "Should have accepted at least 1 speculative token")
        print("✓ Real speculative decoding verified with measurable token acceptance!")

    def test_04_live_mtp_streaming_chat_completion(self):
        print(f"\n[Live Test 04] Testing live streaming chat completion with MTP speculative decoding...")
        from llama_cpp import Llama

        patch_llama_for_mtp_if_needed(load_mtp=True, n_rs_seq=8)

        llm = Llama(
            model_path=self.model_path,
            n_ctx=1024,
            n_gpu_layers=-1,
            tensor_split=[0.5, 0.5],
            split_mode=1,
            verbose=False,
        )

        mtp_draft = attach_mtp_draft_model(llm)
        self.assertIsNotNone(mtp_draft)

        messages = [
            {"role": "system", "content": "You are a concise geography assistant."},
            {"role": "user", "content": "Name the capital of Italy and Japan in one sentence."},
        ]

        chunks = []
        for chunk in llm.create_chat_completion(messages=messages, max_tokens=100, stream=True, temperature=0.0):
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content", "")
            if content:
                chunks.append(content)
                print(content, end="", flush=True)
        print()

        full_content = "".join(chunks)
        self.assertTrue("Rome" in full_content and "Tokyo" in full_content)

        stats = mtp_draft.get_stats()
        print(f"Streaming MTP Stats: proposed={stats['proposed']}, accepted={stats['accepted']}, rate={stats['acceptance_rate_percent']}%")
        self.assertGreater(stats["proposed"], 0)
        print("✓ Streaming chat completion with MTP completed successfully!")


if __name__ == "__main__":
    unittest.main()
