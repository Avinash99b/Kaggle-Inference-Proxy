"""
test_llama_server_supervisor.py
================================================================================
Focused unit tests for Proxy-Client/llama_server_supervisor.py.

Covers:
  * shell-free argv construction and flag ordering
  * loopback binding enforcement
  * free-port selection when port == 0
  * readiness requiring process alive + HTTP + /v1/models
  * startup failure classification
  * terminate-then-kill process-group teardown
  * restart with overrides
  * OOM context-shrink retries
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

from llama_server_supervisor import (  # noqa: E402
    LlamaServerStartupError,
    LlamaServerSupervisor,
    build_supervisor_from_config,
    classify_startup_failure,
    find_free_port,
)


def _sup(**kwargs):
    defaults = dict(
        binary_path="/tmp/llama-server",
        model_path="/tmp/model.gguf",
        build_flags=["--n-gpu-layers", "99", "--jinja"],
        port=0,
        startup_timeout=1.0,
    )
    defaults.update(kwargs)
    return LlamaServerSupervisor(**defaults)


class TestArgvConstruction(unittest.TestCase):
    def test_argv_is_shell_free_list(self):
        with patch("llama_server_supervisor.find_free_port", return_value=12345):
            sup = _sup(n_ctx=4096)
            sup.port = 12345
            argv = sup.build_argv()
        self.assertIsInstance(argv, list)
        self.assertTrue(all(isinstance(a, str) for a in argv))
        self.assertEqual(argv[0], "/tmp/llama-server")
        self.assertIn("--model", argv)
        self.assertIn("/tmp/model.gguf", argv)
        self.assertIn("--parallel", argv)
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")
        self.assertIn("--ctx-size", argv)
        self.assertEqual(argv[argv.index("--ctx-size") + 1], "4096")
        # build flags appended verbatim as individual tokens
        self.assertIn("--jinja", argv)
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "99")

    def test_mmproj_and_embeddings_flags(self):
        sup = _sup(mmproj_path="/tmp/mmproj.gguf", embeddings=True)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv[argv.index("--mmproj") + 1], "/tmp/mmproj.gguf")
        self.assertIn("--embeddings", argv)

    def test_alias_flag_present(self):
        sup = _sup(model_alias="my-model")
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv[argv.index("--alias") + 1], "my-model")

    def test_host_forced_to_loopback(self):
        sup = _sup(host="0.0.0.0")
        self.assertEqual(sup.host, "127.0.0.1")

    def test_no_webui_not_assumed(self):
        sup = _sup()
        sup.port = 1000
        self.assertNotIn("--no-webui", sup.build_argv())

    def test_gpu_flags_mapped_and_structured_wins(self):
        # Structured n_gpu_layers must override a duplicate in build_flags,
        # leaving exactly one deterministic instance.
        sup = _sup(build_flags=["--n-gpu-layers", "42"], n_gpu_layers=99,
                   n_batch=512, n_threads=8, n_ctx=2048)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--n-gpu-layers"), 1)
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "99")
        self.assertNotIn("42", argv)
        self.assertEqual(argv[argv.index("--batch-size") + 1], "512")
        self.assertEqual(argv[argv.index("--threads") + 1], "8")
        self.assertEqual(argv[argv.index("--ctx-size") + 1], "2048")

    def test_duplicate_gpu_layers_deterministic_last_wins_when_unset(self):
        # When no structured n_gpu_layers is set, duplicate user flags are
        # normalized deterministically to the last occurrence.
        sup = _sup(build_flags=["--n-gpu-layers", "10", "--jinja",
                                "--n-gpu-layers", "20"], n_gpu_layers=None)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--n-gpu-layers"), 1)
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "20")
        self.assertNotIn("10", argv)
        self.assertIn("--jinja", argv)

    def test_structured_gpu_layers_removes_duplicate_build_flag(self):
        sup = _sup(build_flags=["--n-gpu-layers", "42", "--jinja"], n_gpu_layers=99)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--n-gpu-layers"), 1)
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "99")
        self.assertNotIn("42", argv)
        self.assertIn("--jinja", argv)

    def test_default_config_has_no_hardcoded_gpu_layers(self):
        # Regression: the default build_flags must not pin --n-gpu-layers 99;
        # it should come from structured gpu.n_gpu_layers instead.
        import json
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(project_root, "inference_server_config.json")) as f:
            cfg = json.load(f)
        self.assertNotIn("--n-gpu-layers", cfg["llama_server"]["build_flags"])
        # and the structured value is carried into argv
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--n-gpu-layers"), 1)
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "-1")

    def test_zero_threads_omits_threads_flag(self):
        sup = _sup(n_threads=0)
        sup.port = 1000
        self.assertNotIn("--threads", sup.build_argv())

    def test_ipv6_host_preserved_and_bracketed(self):
        sup = _sup(host="::1", port=9000)
        argv = sup.build_argv()
        self.assertEqual(sup.host, "::1")
        self.assertEqual(argv[argv.index("--host") + 1], "::1")
        self.assertEqual(sup.base_url(), "http://[::1]:9000")

    def test_llama_server_cli_mapping_full(self):
        sup = _sup(n_ctx=8192, n_batch=2048, n_ubatch=512, n_threads=4,
                   n_gpu_layers=-1, split_mode="row", tensor_split=[0.6, 0.4],
                   parallel=2, cache_type_k="q4_0", cache_type_v="q4_0",
                   flash_attn=True)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv[argv.index("--ctx-size") + 1], "8192")
        self.assertEqual(argv[argv.index("--batch-size") + 1], "2048")
        self.assertEqual(argv[argv.index("--ubatch-size") + 1], "512")
        self.assertEqual(argv[argv.index("--threads") + 1], "4")
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "-1")
        self.assertEqual(argv[argv.index("--split-mode") + 1], "row")
        self.assertEqual(argv[argv.index("--tensor-split") + 1], "0.6,0.4")
        self.assertEqual(argv.count("--parallel"), 1)
        self.assertEqual(argv[argv.index("--parallel") + 1], "2")
        self.assertEqual(argv[argv.index("--cache-type-k") + 1], "q4_0")
        self.assertEqual(argv[argv.index("--cache-type-v") + 1], "q4_0")
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "on")

    def test_flash_attn_off_emits_off(self):
        # Explicit false is authoritative and emits "--flash-attn off".
        sup = _sup(flash_attn=False)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--flash-attn"), 1)
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "off")

    def test_flash_attn_unset_omits_flag(self):
        sup = _sup(flash_attn=None)
        sup.port = 1000
        self.assertNotIn("--flash-attn", sup.build_argv())

    def test_flash_attn_structured_overrides_build_flag(self):
        # A user build_flag must not conflict with explicit structured value.
        sup = _sup(build_flags=["--flash-attn", "off"], flash_attn=True)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--flash-attn"), 1)
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "on")

    def test_worker_parallel_always_emitted_default_one(self):
        sup = _sup()
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--parallel"), 1)
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")

    def test_user_parallel_flag_dropped(self):
        sup = _sup(build_flags=["--parallel", "8"], parallel=1)
        sup.port = 1000
        argv = sup.build_argv()
        self.assertEqual(argv.count("--parallel"), 1)
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")

    def test_all_supplied_flags_passed_verbatim(self):
        supplied = ["--jinja", "--flash-attn", "on", "--cont-batching",
                    "--spec-type", "draft-mtp", "--cache-type-k", "q8_0"]
        sup = _sup(build_flags=supplied)
        sup.port = 1000
        argv = sup.build_argv()
        # Every supplied token appears verbatim and in order (contiguously),
        # since none duplicate a structured flag.
        self.assertEqual(argv[-len(supplied):], supplied)


class TestPortRetry(unittest.TestCase):
    def test_dynamic_port_retried_on_bind_race(self):
        sup = _sup(port=0, port_bind_retries=2)
        attempts = {"n": 0}

        def fake_spawn():
            attempts["n"] += 1
            sup.proc = MagicMock()
            sup.proc.pid = 1111
            sup.port = 5000 + attempts["n"]

        def fake_wait():
            if attempts["n"] == 1:
                raise LlamaServerStartupError("bind", category="port_bind")

        with patch.object(sup, "_spawn", side_effect=fake_spawn), \
             patch.object(sup, "_wait_ready", side_effect=fake_wait), \
             patch.object(sup, "_reap_proc"), \
             patch("llama_server_supervisor.os.path.isfile", return_value=True):
            sup.start()
        self.assertEqual(attempts["n"], 2)

    def test_fixed_port_bind_failure_not_retried(self):
        sup = _sup(port=8080, port_bind_retries=3)
        calls = {"n": 0}

        def fake_spawn():
            calls["n"] += 1
            sup.proc = MagicMock()
            sup.proc.pid = 2222

        def fake_wait():
            raise LlamaServerStartupError("bind", category="port_bind")

        with patch.object(sup, "_spawn", side_effect=fake_spawn), \
             patch.object(sup, "_wait_ready", side_effect=fake_wait), \
             patch.object(sup, "_reap_proc"), \
             patch("llama_server_supervisor.os.path.isfile", return_value=True):
            with self.assertRaises(LlamaServerStartupError):
                sup.start()
        self.assertEqual(calls["n"], 1)


class TestPortSelection(unittest.TestCase):
    def test_find_free_port_on_loopback(self):
        port = find_free_port()
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)

    def test_start_picks_free_port_when_zero(self):
        sup = _sup(port=0)
        fake_proc = MagicMock()
        fake_proc.pid = 4242
        fake_proc.poll.return_value = None
        fake_proc.stdout = None
        fake_proc.stderr = None
        with patch("llama_server_supervisor.os.path.isfile", return_value=True), \
             patch("llama_server_supervisor.subprocess.Popen", return_value=fake_proc), \
             patch.object(LlamaServerSupervisor, "_start_log_drainers", lambda self: None), \
             patch.object(LlamaServerSupervisor, "_wait_ready", lambda self: None), \
             patch("llama_server_supervisor.find_free_port", return_value=54321):
            sup.start()
        self.assertEqual(sup.port, 54321)
        self.assertEqual(sup.base_url(), "http://127.0.0.1:54321")


class TestStartupFailureClassification(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(classify_startup_failure("", None, timed_out=True), "timeout")
        self.assertEqual(classify_startup_failure("CUDA out of memory", 1, False), "oom")
        self.assertEqual(classify_startup_failure("Failed to bind socket", 1, False), "port_bind")
        self.assertEqual(classify_startup_failure("error loading model", 1, False), "model_load")
        self.assertEqual(classify_startup_failure("cannot execute binary", 1, False), "binary_missing")
        self.assertEqual(classify_startup_failure("random failure", 1, False), "crash")
        self.assertEqual(classify_startup_failure("", None, False), "unknown")

    def test_binary_missing_raises_before_spawn(self):
        sup = _sup()
        with patch("llama_server_supervisor.os.path.isfile", return_value=False):
            with self.assertRaises(LlamaServerStartupError) as ctx:
                sup.start()
        self.assertEqual(ctx.exception.category, "binary_missing")

    def test_none_model_path_raises_model_load(self):
        sup = _sup(model_path=None)
        with patch("llama_server_supervisor.os.path.isfile", return_value=True):
            with self.assertRaises(LlamaServerStartupError) as ctx:
                sup.start()
        self.assertEqual(ctx.exception.category, "model_load")

    def test_empty_model_path_raises_model_load(self):
        sup = _sup(model_path="")
        with patch("llama_server_supervisor.os.path.isfile", return_value=True):
            with self.assertRaises(LlamaServerStartupError) as ctx:
                sup.start()
        self.assertEqual(ctx.exception.category, "model_load")


class TestReadiness(unittest.TestCase):
    def test_ready_requires_models_list(self):
        sup = _sup()
        sup.port = 8080
        sup.proc = MagicMock()
        sup.proc.poll.return_value = None

        health = MagicMock(status_code=200)
        health.json.return_value = {"status": "ok"}
        models_empty = MagicMock(status_code=200)
        models_empty.json.return_value = {"data": []}
        models_ok = MagicMock(status_code=200)
        models_ok.json.return_value = {"data": [{"id": "m"}]}

        with patch.object(sup, "_http_get", side_effect=[health, models_empty]):
            self.assertFalse(sup._backend_ready())
        with patch.object(sup, "_http_get", side_effect=[health, models_ok]):
            self.assertTrue(sup._backend_ready())

    def test_ready_false_when_process_dead(self):
        sup = _sup()
        sup.port = 8080
        sup.proc = MagicMock()
        sup.proc.poll.return_value = 1  # exited
        with patch.object(sup, "_http_get") as get:
            self.assertFalse(sup._backend_ready())
            get.assert_not_called()

    def test_http_get_uses_pooled_session_and_stop_closes_it(self):
        sup = _sup()
        sup.port = 8080
        fake_session = MagicMock()
        with patch("llama_server_supervisor.requests.Session", return_value=fake_session):
            sup._http_get("/health")
            sup._http_get("/v1/models")
            self.assertIs(sup._session, fake_session)
            self.assertEqual(fake_session.get.call_count, 2)
            sup.stop()
            fake_session.close.assert_called_once()
            self.assertIsNone(sup._session)

    def test_crash_during_startup_classified(self):
        sup = _sup(startup_timeout=2.0)
        sup.port = 8080
        sup.proc = MagicMock()
        sup.proc.poll.return_value = 1
        sup.proc.stdout = None
        sup.proc.stderr = None
        sup._log_buffer.append("CUDA out of memory")
        with patch.object(sup, "_http_get", side_effect=Exception("refused")):
            with self.assertRaises(LlamaServerStartupError) as ctx:
                sup._wait_ready()
        self.assertEqual(ctx.exception.category, "oom")


class TestTeardown(unittest.TestCase):
    def test_stop_terminates_then_kills_group(self):
        sup = _sup(stop_timeout=0.01)
        proc = MagicMock()
        proc.pid = 777
        proc.poll.return_value = None
        proc.stdout = None
        proc.stderr = None
        import subprocess as sp
        proc.wait.side_effect = sp.TimeoutExpired("llama-server", 0.01)
        sup.proc = proc
        with patch("llama_server_supervisor.os.killpg") as killpg, \
             patch("llama_server_supervisor.os.getpgid", return_value=777):
            sup.stop()
        signals = [call.args[1] for call in killpg.call_args_list]
        import signal
        self.assertIn(signal.SIGTERM, signals)
        self.assertIn(signal.SIGKILL, signals)
        self.assertIsNone(sup.proc)

    def test_stop_idempotent(self):
        sup = _sup()
        sup.stop()  # no proc -> no error
        self.assertIsNone(sup.proc)


class TestRestartAndOom(unittest.TestCase):
    def test_restart_applies_overrides(self):
        sup = _sup(n_ctx=4096)
        with patch.object(sup, "stop") as stop, \
             patch.object(sup, "start") as start, \
             patch("llama_server_supervisor.time.sleep"):
            sup.restart(n_ctx=2048)
        stop.assert_called_once()
        start.assert_called_once()
        self.assertEqual(sup.n_ctx, 2048)

    def test_restart_rejects_unknown_option(self):
        sup = _sup()
        with patch.object(sup, "stop"), patch("llama_server_supervisor.time.sleep"):
            with self.assertRaises(Exception):
                sup.restart(nonsense=True)

    def test_oom_retries_shrink_context(self):
        sup = _sup(n_ctx=8192, oom_shrink_factor=0.5, max_oom_retries=3, min_ctx=256)
        calls = {"n": 0}

        def fake_start():
            calls["n"] += 1
            if calls["n"] == 1:
                raise LlamaServerStartupError("oom", category="oom")
        with patch.object(sup, "start", side_effect=fake_start), \
             patch("llama_server_supervisor.time.sleep"):
            sup.start_with_oom_retries()
        self.assertEqual(calls["n"], 2)
        self.assertEqual(sup.n_ctx, 4096)

    def test_non_oom_does_not_retry(self):
        sup = _sup(n_ctx=8192, max_oom_retries=3)
        with patch.object(sup, "start",
                          side_effect=LlamaServerStartupError("bad", category="model_load")):
            with self.assertRaises(LlamaServerStartupError):
                sup.start_with_oom_retries()

    def test_oom_bounded_by_min_ctx(self):
        sup = _sup(n_ctx=512, oom_shrink_factor=0.5, max_oom_retries=5, min_ctx=256)
        with patch.object(sup, "start",
                          side_effect=LlamaServerStartupError("oom", category="oom")), \
             patch("llama_server_supervisor.time.sleep"):
            with self.assertRaises(LlamaServerStartupError):
                sup.start_with_oom_retries()
        self.assertGreaterEqual(sup.n_ctx, 256)


class TestBuildFromConfig(unittest.TestCase):
    def test_config_resolution(self):
        cfg = {
            "llama_server": {
                "host": "127.0.0.1", "port": 0,
                "build_flags": ["--jinja"], "startup_timeout_seconds": 120,
                "ctx_size": 2048,
            },
            "vram_management": {"oom_shrink_factor": 0.5, "max_oom_retries": 2,
                                "min_n_ctx": 128},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.build_flags, ["--jinja"])
        self.assertEqual(sup.startup_timeout, 120.0)
        self.assertEqual(sup.n_ctx, 2048)
        self.assertEqual(sup.oom_shrink_factor, 0.5)
        self.assertEqual(sup.max_oom_retries, 2)
        self.assertEqual(sup.min_ctx, 128)

    def test_ctx_size_max_falls_back_to_max_auto_n_ctx(self):
        """Regression: n_ctx='max'/null must start from max_auto_n_ctx so OOM
        shrink retries have a concrete initial context to reduce from."""
        cfg = {
            "llama_server": {"ctx_size": "max"},
            "gpu": {"n_ctx": "max"},
            "vram_management": {"max_auto_n_ctx": 32768, "oom_shrink_factor": 0.75,
                                "max_oom_retries": 4, "min_n_ctx": 256},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 32768)
        sup.port = 1
        self.assertIn("--ctx-size", sup.build_argv())

    def test_explicit_ctx_size_beats_max_auto(self):
        cfg = {
            "llama_server": {"ctx_size": 8192},
            "vram_management": {"max_auto_n_ctx": 32768},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 8192)

    def test_explicit_ctx_size_beats_gpu_and_max_auto(self):
        # Precedence: llama_server.ctx_size > gpu.n_ctx > max_auto_n_ctx.
        cfg = {
            "llama_server": {"ctx_size": 4096},
            "gpu": {"n_ctx": 8192},
            "vram_management": {"max_auto_n_ctx": 32768},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 4096)

    def test_explicit_gpu_ctx_beats_max_auto(self):
        cfg = {
            "llama_server": {"ctx_size": None},
            "gpu": {"n_ctx": 8192},
            "vram_management": {"max_auto_n_ctx": 32768},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 8192)

    def test_gpu_ctx_max_uses_max_auto(self):
        cfg = {
            "llama_server": {"ctx_size": None},
            "gpu": {"n_ctx": "max"},
            "vram_management": {"max_auto_n_ctx": 32768},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 32768)

    def test_gpu_ctx_null_uses_max_auto(self):
        cfg = {
            "llama_server": {"ctx_size": None},
            "gpu": {"n_ctx": None},
            "vram_management": {"max_auto_n_ctx": 16384},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 16384)

    def test_nonpositive_ctx_values_ignored(self):
        cfg = {
            "llama_server": {"ctx_size": 0},
            "gpu": {"n_ctx": -5},
            "vram_management": {"max_auto_n_ctx": 32768},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 32768)

    def test_flash_attn_config_to_argv_on(self):
        cfg = {
            "llama_server": {"build_flags": ["--jinja"]},
            "gpu": {"flash_attn": True},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        sup.port = 1
        argv = sup.build_argv()
        self.assertEqual(argv.count("--flash-attn"), 1)
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "on")

    def test_flash_attn_config_to_argv_off(self):
        cfg = {
            "llama_server": {"build_flags": ["--jinja"]},
            "gpu": {"flash_attn": False},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        sup.port = 1
        argv = sup.build_argv()
        self.assertEqual(argv.count("--flash-attn"), 1)
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "off")

    def test_flash_attn_structured_overrides_conflicting_build_flag(self):
        # Simulates a UI/config override where a stale build_flag conflicts.
        cfg = {
            "llama_server": {"build_flags": ["--flash-attn", "off"]},
            "gpu": {"flash_attn": True},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        sup.port = 1
        argv = sup.build_argv()
        self.assertEqual(argv.count("--flash-attn"), 1)
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "on")

    def test_end_to_end_ui_like_override_to_argv(self):
        """UI-like DeploymentConfig override -> merged worker config -> argv.

        Mirrors what the dashboard emits (gpu.n_ctx override, flash off, KV
        cache q4_0, split row, ubatch) and asserts the exact llama-server CLI
        flags, including correct context precedence over max_auto.
        """
        cfg = {
            "llama_server": {"build_flags": ["--jinja", "--cont-batching"]},
            "gpu": {
                "n_ctx": 8192, "n_batch": 2048, "n_ubatch": 512,
                "n_threads": 0, "n_gpu_layers": -1, "split_mode": "row",
                "tensor_split": [0.5, 0.5], "parallel": 1,
                "flash_attn": False, "cache_type_k": "q4_0", "cache_type_v": "q4_0",
            },
            "vram_management": {"max_auto_n_ctx": 32768},
        }
        sup = build_supervisor_from_config(cfg, "/opt/llama-server", "/tmp/m.gguf")
        sup.port = 1234
        argv = sup.build_argv()
        self.assertEqual(argv[argv.index("--ctx-size") + 1], "8192")  # explicit gpu wins
        self.assertEqual(argv[argv.index("--batch-size") + 1], "2048")
        self.assertEqual(argv[argv.index("--ubatch-size") + 1], "512")
        self.assertEqual(argv[argv.index("--split-mode") + 1], "row")
        self.assertEqual(argv[argv.index("--tensor-split") + 1], "0.5,0.5")
        self.assertEqual(argv[argv.index("--cache-type-k") + 1], "q4_0")
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "off")
        self.assertEqual(argv.count("--flash-attn"), 1)
        self.assertEqual(argv.count("--parallel"), 1)
        self.assertIn("--jinja", argv)

    def test_gpu_cli_fields_mapped_from_config(self):
        cfg = {
            "llama_server": {"ctx_size": 4096},
            "gpu": {
                "n_batch": 1024, "n_ubatch": 256, "n_threads": 8,
                "n_gpu_layers": -1, "split_mode": "row",
                "tensor_split": [0.5, 0.5], "parallel": 1,
                "flash_attn": True, "cache_type_k": "q4_0", "cache_type_v": "q4_0",
            },
            "vram_management": {"max_auto_n_ctx": 32768},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_batch, 1024)
        self.assertEqual(sup.n_ubatch, 256)
        self.assertEqual(sup.n_threads, 8)
        self.assertEqual(sup.n_gpu_layers, -1)
        self.assertEqual(sup.split_mode, "row")
        self.assertEqual(sup.tensor_split, [0.5, 0.5])
        self.assertEqual(sup.parallel, 1)
        self.assertTrue(sup.flash_attn)
        self.assertEqual(sup.cache_type_k, "q4_0")
        self.assertEqual(sup.cache_type_v, "q4_0")

    def test_llama_server_section_overrides_gpu(self):
        cfg = {
            "llama_server": {"n_batch": 512, "split_mode": "layer",
                             "cache_type_k": "q8_0"},
            "gpu": {"n_batch": 1024, "split_mode": "row", "cache_type_k": "q4_0"},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_batch, 512)
        self.assertEqual(sup.split_mode, "layer")
        self.assertEqual(sup.cache_type_k, "q8_0")

    def test_default_config_drives_oom_start(self):
        """Regression using the actual shipped default config shape."""
        cfg = {
            "llama_server": {"ctx_size": None},
            "gpu": {"n_ctx": "max", "n_batch": 1024, "n_threads": 0,
                    "n_gpu_layers": -1},
            "vram_management": {"max_auto_n_ctx": 32768, "min_n_ctx": 256,
                                "oom_shrink_factor": 0.75, "max_oom_retries": 4},
        }
        sup = build_supervisor_from_config(cfg, "/tmp/bin", "/tmp/m.gguf")
        self.assertEqual(sup.n_ctx, 32768)
        self.assertEqual(sup.n_batch, 1024)
        self.assertEqual(sup.n_gpu_layers, -1)
        # OOM shrink must actually reduce from the concrete starting point.
        sup.port = 1
        with patch.object(sup, "start",
                          side_effect=[LlamaServerStartupError("oom", category="oom"),
                                       None]), \
             patch("llama_server_supervisor.time.sleep"):
            sup.start_with_oom_retries()
        self.assertEqual(sup.n_ctx, int(32768 * 0.75))


if __name__ == "__main__":
    unittest.main()