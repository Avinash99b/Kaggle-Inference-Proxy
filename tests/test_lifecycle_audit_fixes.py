"""
test_lifecycle_audit_fixes.py
================================================================================
Focused unit tests for lifecycle audit fixes:
1. Startup cancellation classification (cancelled: vs model_load_failed:)
2. Dual-GPU embedding validation & error handling
3. Proxy context state synchronization & validation during pending reload
4. Multiple long-poll cancellations delivered without overwrite
"""

import asyncio
import collections
import os
import sys
import unittest
import unittest.mock
import threading

# Add paths for local modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Client")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

os.environ["SKIP_BACKEND_INSTALL"] = "1"
if "TARGET_MODEL_REPO" not in os.environ:
    os.environ["TARGET_MODEL_REPO"] = "dummy/repo"
if "FILE_NAME" not in os.environ:
    os.environ["FILE_NAME"] = "model.gguf"

from inferece_client import PersistentRunner, DualGpuEmbeddingPool, RunnerStartupCancelledError
from proxy_server import WorkerState, WorkerRegistry, _validate_context_fits_or_400
from fastapi import HTTPException


class TestStartupCancellationClassification(unittest.TestCase):
    """Fix #1: Test startup cancellation classification vs genuine model load failures."""

    def test_startup_cancellation_classification(self):
        runner = PersistentRunner()

        class MockProc:
            def __init__(self):
                self.pid = 99999
                self.stdin = unittest.mock.MagicMock()
                self.stdout = unittest.mock.MagicMock()
                self.stderr = unittest.mock.MagicMock()
                self.stdout.readline.side_effect = lambda: ""
                self.stderr.read.return_value = ""

            def poll(self):
                return -9

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        with unittest.mock.patch("subprocess.Popen") as mock_popen, \
             unittest.mock.patch.object(PersistentRunner, "_hard_gpu_reset", lambda *a, **kw: None):
            mock_popen.side_effect = lambda *args, **kwargs: MockProc()

            # Scenario A: Genuine model load failure (no cancel)
            runner.force_reset("test_setup")
            res = runner.run_job("job-load-fail", {"kind": "chat", "messages": []})
            self.assertIn("error", res)
            self.assertTrue(res["error"].startswith("model_load_failed:"), f"Expected model_load_failed:, got {res['error']}")

            # Scenario B: Startup cancellation
            runner.force_reset("test_setup")
            
            def _readline_with_cancel():
                # Cancel job while readline is waiting on model load
                runner.cancel_current_job("job-cancel-start")
                return ""

            mock_proc_cancel = MockProc()
            mock_proc_cancel.stdout.readline.side_effect = _readline_with_cancel
            mock_popen.side_effect = lambda *args, **kwargs: mock_proc_cancel

            res_cancelled = runner.run_job("job-cancel-start", {"kind": "chat", "messages": []})
            self.assertIn("error", res_cancelled)
            self.assertTrue(
                res_cancelled["error"].startswith("cancelled:"),
                f"Expected cancelled:, got {res_cancelled['error']}"
            )


class TestDualGpuEmbeddingValidation(unittest.TestCase):
    """Fix #2: Test dual-GPU partition output validation."""

    def test_dual_gpu_partition_validation(self):
        pool = DualGpuEmbeddingPool(gpu_count=2)
        mock_r0 = unittest.mock.MagicMock()
        mock_r1 = unittest.mock.MagicMock()
        pool.runners = [mock_r0, mock_r1]

        # Case 1: Valid partition outputs
        mock_r0.run_job.return_value = {
            "result": {"embeddings": [[0.1, 0.2]], "usage": {"prompt_tokens": 5}}
        }
        mock_r1.run_job.return_value = {
            "result": {"embeddings": [[0.3, 0.4]], "usage": {"prompt_tokens": 5}}
        }

        res = pool._run_job_unlocked("job-1", {"kind": "embeddings", "input": ["a", "b"]})
        self.assertIn("result", res)
        self.assertEqual(len(res["result"]["embeddings"]), 2)
        self.assertEqual(res["result"]["embeddings"][0], [0.1, 0.2])
        self.assertEqual(res["result"]["embeddings"][1], [0.3, 0.4])

        # Case 2: Missing embeddings key in outcome
        mock_r0.run_job.return_value = {"result": {}}
        res_malformed = pool._run_job_unlocked("job-2", {"kind": "embeddings", "input": ["a", "b"]})
        self.assertIn("error", res_malformed)
        self.assertTrue(res_malformed["error"].startswith("inference_error:"))

        # Case 3: Short vector count returned
        mock_r0.run_job.return_value = {
            "result": {"embeddings": [], "usage": {"prompt_tokens": 0}}
        }
        res_short = pool._run_job_unlocked("job-3", {"kind": "embeddings", "input": ["a", "b"]})
        self.assertIn("error", res_short)
        self.assertTrue(res_short["error"].startswith("inference_error:"))


class TestProxyContextStateSync(unittest.TestCase):
    """Fix #3: Test proxy context state synchronization and validation during reload."""

    def test_context_validation_and_pending_reload(self):
        worker = WorkerState("worker-ctx-test")
        worker.n_ctx = 2048

        # Initially loaded n_ctx = 2048. Request of ~3000 tokens should fail.
        messages = [{"role": "user", "content": "x" * 12000}]  # ~3000 tokens
        with self.assertRaises(HTTPException) as ctx:
            _validate_context_fits_or_400(worker=worker, kind="chat", messages=messages, max_tokens=100)
        self.assertEqual(ctx.exception.status_code, 400)

        # Operator requests context expansion to 8192 via request_reload_context
        asyncio.run(worker.request_reload_context(8192, reason="test expand"))
        self.assertEqual(worker.requested_n_ctx, 8192)
        self.assertEqual(worker.effective_n_ctx, 8192)

        snap = worker.snapshot()
        self.assertEqual(snap["n_ctx"], 2048)
        self.assertEqual(snap["requested_n_ctx"], 8192)
        self.assertTrue(snap["n_ctx_reload_pending"])

        # While reload is pending, request of ~3000 tokens SHOULD now be allowed (effective_n_ctx=8192)
        try:
            _validate_context_fits_or_400(worker=worker, kind="chat", messages=messages, max_tokens=100)
        except HTTPException:
            self.fail("Request should be allowed when pending reload to larger context size")

        # Now test context reduction: loaded 8192, pending reload to 1024
        worker.n_ctx = 8192
        asyncio.run(worker.request_reload_context(1024, reason="test shrink"))
        self.assertEqual(worker.effective_n_ctx, 1024)

        # A 1500-token request must now be rejected even though loaded n_ctx is still 8192
        small_messages = [{"role": "user", "content": "x" * 6000}]  # ~1500 tokens
        with self.assertRaises(HTTPException) as ctx2:
            _validate_context_fits_or_400(worker=worker, kind="chat", messages=small_messages, max_tokens=100)
        self.assertEqual(ctx2.exception.status_code, 400)


class TestMultipleLongPollCancellations(unittest.TestCase):
    """Fix #4: Test multiple long-poll cancellations delivered without overwrite."""

    def test_multiple_cancellations_queued_and_delivered(self):
        worker = WorkerState("worker-poll-test")
        worker.transport = "poll"

        # Queue cancellation for job-1 and job-2
        asyncio.run(worker.request_cancel("job-1", "timeout"))
        asyncio.run(worker.request_cancel("job-2", "client disconnect"))

        self.assertIn("job-1", worker.pending_cancel_job_ids)
        self.assertIn("job-2", worker.pending_cancel_job_ids)
        self.assertEqual(len(worker.pending_cancel_job_ids), 2)

        # Deliver via heartbeat simulation
        response = {"status": "ok"}
        if worker.pending_cancel_job_ids:
            cancel_ids = list(worker.pending_cancel_job_ids)
            response["cancel_job_ids"] = cancel_ids
            response["cancel_job_id"] = cancel_ids[0]
            worker.pending_cancel_job_ids.clear()

        self.assertIn("cancel_job_ids", response)
        self.assertIn("job-1", response["cancel_job_ids"])
        self.assertIn("job-2", response["cancel_job_ids"])
        self.assertEqual(len(worker.pending_cancel_job_ids), 0)


if __name__ == "__main__":
    unittest.main()
