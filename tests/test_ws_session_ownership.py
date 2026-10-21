"""
test_ws_session_ownership.py
================================================================================
Regression tests for the worker WebSocket session-ownership policy.

Two processes that share one WORKER_ID used to evict each other forever: each
new connection closed the previous one with 4000/session_takeover, the loser
reconnected 2s later, and so on. Inference was killed on every cycle.

The policy under test:
  * a newcomer is REFUSED (4009/duplicate_session) while the bound socket is
    still heartbeating (inside the takeover guard window)
  * a silent incumbent is still evicted (4000/session_takeover) so recovery
    from a half-open TCP connection keeps working
  * the worker recognises both close codes as a "duplicate WORKER_ID" conflict
    and backs off long instead of fighting
  * WORKER_ID is derived per deployment (not per Kaggle account), so two
    deployments on one account no longer collide
"""

import asyncio
import hmac
import hashlib
import json
import os
import sys
import time
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Server"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

from fastapi.testclient import TestClient  # noqa: E402

import proxy_config  # noqa: E402
import proxy_workers  # noqa: E402
from proxy_workers import (  # noqa: E402
    SESSION_BIND,
    SESSION_REFUSE,
    SESSION_TAKEOVER,
    WS_CLOSE_DUPLICATE_SESSION,
    WS_CLOSE_SESSION_TAKEOVER,
    WorkerRegistry,
    WorkerState,
    incumbent_owns_session,
    resolve_session_action,
    takeover_guard_seconds,
)
from proxy_server_app import create_app  # noqa: E402


def _sign(worker_id: str, secret: str) -> dict:
    ts = str(time.time())
    sig = hmac.new(secret.encode(), f"{worker_id}:{ts}".encode(),
                   hashlib.sha256).hexdigest()
    return {"worker_id": worker_id, "timestamp": ts, "signature": sig}


def _hello(worker_id: str, secret: str, instance_id: str = "test-instance") -> dict:
    return {
        "type": "hello",
        "instance_id": instance_id,
        "models": {"repo/file.gguf": {"repo": "repo", "file": "file.gguf"}},
        **_sign(worker_id, secret),
    }


class TestTakeoverGuard(unittest.TestCase):
    def _worker(self, ws=True, heartbeat_age=None):
        worker = WorkerState("w-guard")
        worker.ws = object() if ws else None
        if heartbeat_age is not None:
            worker.last_heartbeat = time.time() - heartbeat_age
        return worker

    def test_live_incumbent_owns_session(self):
        self.assertTrue(incumbent_owns_session(self._worker(heartbeat_age=1.0)))

    def test_silent_incumbent_can_be_evicted(self):
        stale = self._worker(heartbeat_age=takeover_guard_seconds() + 5.0)
        self.assertFalse(incumbent_owns_session(stale))

    def test_unbound_or_never_heartbeated_worker_never_owns_session(self):
        self.assertFalse(incumbent_owns_session(self._worker(ws=False, heartbeat_age=1.0)))
        self.assertFalse(incumbent_owns_session(self._worker(heartbeat_age=None)))

    def test_guard_window_is_configurable(self):
        ws_cfg = proxy_config.CONFIG["websocket"]
        original = ws_cfg.get("takeover_guard_seconds")
        try:
            ws_cfg["takeover_guard_seconds"] = 30
            self.assertTrue(incumbent_owns_session(self._worker(heartbeat_age=20.0)))
            ws_cfg["takeover_guard_seconds"] = 5
            self.assertFalse(incumbent_owns_session(self._worker(heartbeat_age=20.0)))
        finally:
            if original is None:
                ws_cfg.pop("takeover_guard_seconds", None)
            else:
                ws_cfg["takeover_guard_seconds"] = original

    def test_bogus_guard_value_falls_back_to_default(self):
        ws_cfg = proxy_config.CONFIG["websocket"]
        original = ws_cfg.get("takeover_guard_seconds")
        try:
            ws_cfg["takeover_guard_seconds"] = "not-a-number"
            self.assertEqual(takeover_guard_seconds(),
                             proxy_workers.DEFAULT_TAKEOVER_GUARD_SECONDS)
        finally:
            if original is None:
                ws_cfg.pop("takeover_guard_seconds", None)
            else:
                ws_cfg["takeover_guard_seconds"] = original

    def test_session_conflicts_are_counted_and_logging_is_throttled(self):
        worker = WorkerState("w-conflict")
        self.assertTrue(worker.note_session_conflict())
        self.assertFalse(worker.note_session_conflict())
        self.assertEqual(worker.session_conflicts, 2)
        self.assertIsNotNone(worker.last_session_conflict_at)
        snapshot = worker.snapshot()
        self.assertEqual(snapshot["session_conflicts"], 2)
        self.assertIsNotNone(snapshot["last_session_conflict_age_seconds"])


class TestSessionAction(unittest.TestCase):
    def _worker(self, ws=True, heartbeat_age=1.0, instance_id=None):
        worker = WorkerState("w-action")
        worker.ws = object() if ws else None
        if heartbeat_age is not None:
            worker.last_heartbeat = time.time() - heartbeat_age
        worker.instance_id = instance_id
        return worker

    def test_unbound_worker_binds(self):
        self.assertEqual(resolve_session_action(self._worker(ws=False)), SESSION_BIND)

    def test_silent_incumbent_is_taken_over(self):
        stale = self._worker(heartbeat_age=takeover_guard_seconds() + 1.0)
        self.assertEqual(resolve_session_action(stale, "other"), SESSION_TAKEOVER)

    def test_different_instance_is_refused_while_incumbent_is_alive(self):
        live = self._worker(heartbeat_age=1.0, instance_id="instance-a")
        self.assertEqual(resolve_session_action(live, "instance-b"), SESSION_REFUSE)

    def test_unknown_instance_ids_are_refused_while_incumbent_is_alive(self):
        live = self._worker(heartbeat_age=1.0, instance_id=None)
        self.assertEqual(resolve_session_action(live, "instance-b"), SESSION_REFUSE)
        self.assertEqual(resolve_session_action(live, None), SESSION_REFUSE)

    def test_same_process_reclaims_its_own_socket_immediately(self):
        live = self._worker(heartbeat_age=0.2, instance_id="instance-a")
        self.assertEqual(resolve_session_action(live, "instance-a"), SESSION_TAKEOVER)


class TestWorkerWsDuplicateSession(unittest.TestCase):
    """End-to-end WS behaviour against a real (TestClient) proxy app."""

    def setUp(self):
        self.registry = WorkerRegistry()
        self.app = create_app(registry=self.registry)
        self.client = TestClient(self.app)
        self.secret = proxy_config.CONFIG["worker_shared_secret"]
        self.worker_id = "acct-dep-test"

    def test_duplicate_connection_is_refused_while_incumbent_is_alive(self):
        with self.client.websocket_connect("/worker/ws") as first:
            first.send_text(json.dumps(_hello(self.worker_id, self.secret, "first")))
            self.assertEqual(json.loads(first.receive_text())["type"], "hello_ack")

            with self.client.websocket_connect("/worker/ws") as second:
                second.send_text(json.dumps(_hello(self.worker_id, self.secret, "second")))
                conflict = json.loads(second.receive_text())
                self.assertEqual(conflict["type"], "session_conflict")
                self.assertEqual(conflict["reason"], "duplicate_session")
                closed = second.receive()
                self.assertEqual(closed["type"], "websocket.close")
                self.assertEqual(closed["code"], WS_CLOSE_DUPLICATE_SESSION)

            # The incumbent keeps its session and still answers.
            first.send_text(json.dumps({"type": "heartbeat", "status": "idle"}))
            self.assertEqual(json.loads(first.receive_text())["type"], "heartbeat_ack")

        worker = self.registry.get(self.worker_id)
        self.assertIsNotNone(worker)
        self.assertEqual(worker.session_conflicts, 1)
        self.assertEqual(worker.instance_id, "first")

    def test_same_process_reconnect_reclaims_immediately(self):
        """Reconnecting with the same instance_id must not wait for the guard."""
        with self.client.websocket_connect("/worker/ws") as first:
            first.send_text(json.dumps(_hello(self.worker_id, self.secret, "same")))
            self.assertEqual(json.loads(first.receive_text())["type"], "hello_ack")

            with self.client.websocket_connect("/worker/ws") as second:
                second.send_text(json.dumps(_hello(self.worker_id, self.secret, "same")))
                self.assertEqual(json.loads(second.receive_text())["type"], "hello_ack")

                evicted = first.receive()
                self.assertEqual(evicted["type"], "websocket.close")
                self.assertEqual(evicted["code"], WS_CLOSE_SESSION_TAKEOVER)

    def test_silent_incumbent_is_taken_over(self):
        with self.client.websocket_connect("/worker/ws") as first:
            first.send_text(json.dumps(_hello(self.worker_id, self.secret, "stale")))
            self.assertEqual(json.loads(first.receive_text())["type"], "hello_ack")

            worker = self.registry.get(self.worker_id)
            # Simulate a half-open socket: bound, but no heartbeat for a while.
            worker.last_heartbeat = time.time() - (
                proxy_workers.takeover_guard_seconds() + 30.0)

            with self.client.websocket_connect("/worker/ws") as second:
                second.send_text(json.dumps(_hello(self.worker_id, self.secret, "fresh")))
                self.assertEqual(json.loads(second.receive_text())["type"], "hello_ack")

                evicted = first.receive()
                self.assertEqual(evicted["type"], "websocket.close")
                self.assertEqual(evicted["code"], WS_CLOSE_SESSION_TAKEOVER)

        worker = self.registry.get(self.worker_id)
        self.assertEqual(worker.instance_id, "fresh")
        self.assertEqual(worker.session_conflicts, 0)

    def test_new_session_is_bound_before_the_old_socket_finishes_closing(self):
        """Evicting a half-open peer must not open a ws=None window.

        While the dethroned socket is being closed (which can hang), the
        newcomer must already own the worker_id, so a third connection is
        refused rather than binding alongside it.
        """
        class _SlowClosingIncumbent:
            def __init__(self):
                self.close_calls = []

            async def close(self, code=None, reason=None):
                self.close_calls.append((code, reason))
                await asyncio.sleep(0.75)   # stand-in for a hung/half-open peer

        incumbent = _SlowClosingIncumbent()

        worker = WorkerState(self.worker_id)
        self.registry.workers[self.worker_id] = worker
        worker.ws = incumbent
        worker.instance_id = "ghost"
        worker.last_heartbeat = time.time() - (
            proxy_workers.takeover_guard_seconds() + 30.0)

        with self.client.websocket_connect("/worker/ws") as second:
            second.send_text(json.dumps(_hello(self.worker_id, self.secret, "fresh")))

            # No ack read yet: connect a third client while the takeover's
            # legacy-socket close is still in flight.
            with self.client.websocket_connect("/worker/ws") as third:
                third.send_text(json.dumps(_hello(self.worker_id, self.secret, "third")))
                conflict = json.loads(third.receive_text())
                self.assertEqual(conflict["type"], "session_conflict")
                self.assertEqual(third.receive()["code"], WS_CLOSE_DUPLICATE_SESSION)

            self.assertEqual(json.loads(second.receive_text())["type"], "hello_ack")

        self.assertEqual(worker.instance_id, "fresh")
        self.assertEqual(incumbent.close_calls,
                         [(WS_CLOSE_SESSION_TAKEOVER, "session_takeover")])


class TestWorkerClientSidesWithConflict(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("TARGET_MODEL_REPO", "test/model")
        os.environ.setdefault("FILE_NAME", "model.gguf")
        os.environ["SKIP_BACKEND_INSTALL"] = "1"
        os.environ.setdefault("WORKER_CONFIG_PATH", os.path.join(
            PROJECT_ROOT, "Proxy-Client", "inference_server_config.json"))

    def _client_module(self):
        import inferece_client
        return inferece_client

    def test_conflict_close_codes_are_detected(self):
        w = self._client_module()

        class FakeClosed(Exception):
            def __init__(self, code):
                super().__init__(f"closed {code}")
                self.code = code

        self.assertTrue(w._is_session_conflict(w.SessionConflictError("dup")))
        self.assertTrue(w._is_session_conflict(FakeClosed(4000)))
        self.assertTrue(w._is_session_conflict(FakeClosed(4009)))
        self.assertFalse(w._is_session_conflict(FakeClosed(1006)))
        self.assertFalse(w._is_session_conflict(ConnectionError("plain")))

    def test_conflict_backoff_is_much_longer_than_normal_reconnect(self):
        w = self._client_module()
        transport = w.DEFAULT_CONFIG["transport"]
        self.assertGreater(
            transport["session_conflict_initial_backoff_seconds"],
            transport["reconnect_initial_backoff_seconds"])
        self.assertLessEqual(
            transport["session_conflict_initial_backoff_seconds"],
            transport["session_conflict_max_backoff_seconds"])

    def test_each_client_instance_has_a_distinct_instance_id(self):
        w = self._client_module()
        cfg = dict(w.CONFIG)
        first = w.ProxyClient(cfg, "repo/file.gguf", "repo", "file.gguf")
        second = w.ProxyClient(cfg, "repo/file.gguf", "repo", "file.gguf")
        self.assertNotEqual(first.instance_id, second.instance_id)

    def test_duplicate_session_uses_the_long_conflict_backoff(self):
        """A refused duplicate waits ~15s+ (not 2s) and keeps backing off."""
        from unittest.mock import patch

        w = self._client_module()
        client = w.ProxyClient(w.CONFIG, "repo/file.gguf", "repo", "file.gguf")
        sleeps = []

        class _ConnectCtx:
            async def __aenter__(self):
                raise w.SessionConflictError("duplicate_session")

            async def __aexit__(self, *exc):
                return False

        async def fake_sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) >= 3:
                raise asyncio.CancelledError()

        async def scenario():
            with patch.object(w.websockets, "connect", side_effect=lambda *a, **k: _ConnectCtx()), \
                 patch.object(w.asyncio, "sleep", side_effect=fake_sleep):
                try:
                    await client.run_websocket_forever()
                except asyncio.CancelledError:
                    pass

        asyncio.run(scenario())
        initial = w.CONFIG["transport"]["session_conflict_initial_backoff_seconds"]
        self.assertEqual(len(sleeps), 3)
        # 15s / 30s / 60s(capped) rather than the normal 2s / 4s / 8s
        for observed, base in zip(sleeps, (initial, initial * 2, initial * 4)):
            self.assertGreaterEqual(observed, base)
            self.assertLessEqual(observed, base * 1.2 + 1e-9)


class TestDeploymentWorkerIdIsUnique(unittest.TestCase):
    def test_worker_id_is_derived_per_deployment_not_per_account(self):
        from Orchestrator.config import DeploymentState

        first = DeploymentState(deployment_id="dep-1", account_id="acct")
        second = DeploymentState(deployment_id="dep-2", account_id="acct")

        self.assertEqual(first.worker_id, "acct-dep-1")
        self.assertEqual(second.worker_id, "acct-dep-2")
        self.assertNotEqual(first.worker_id, second.worker_id)

    def test_explicit_worker_id_is_preserved(self):
        from Orchestrator.config import DeploymentState

        deploy = DeploymentState(deployment_id="dep-3", account_id="acct",
                                 worker_id="custom-worker")
        self.assertEqual(deploy.worker_id, "custom-worker")

    def test_nameless_deployment_falls_back_to_account(self):
        from Orchestrator.config import DeploymentState

        deploy = DeploymentState(account_id="acct")
        self.assertEqual(deploy.worker_id, "acct")


if __name__ == "__main__":
    unittest.main()
