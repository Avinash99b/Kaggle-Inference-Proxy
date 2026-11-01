"""
tests/test_logging_behavior.py
================================================================================
Focused regression tests for the log-noise reduction work.

These assert the *new* logging behaviour only (never unrelated log lines):

1. Quota refresh logs at INFO only when the remaining value changed
   meaningfully; an unchanged value is DEBUG.
2. ``[QUOTA_VIEW]`` is DEBUG, not INFO.
3. The quota-view fallback warning is throttled per account and is never INFO.
4. A single ``kernels_list`` failure produces exactly ONE error line.
5. A routine reconcile that does not change status is DEBUG; a real status
   change is INFO.
6. A rejected deploy logs the reason.
7. A corrupt Redis deployment record logs a warning and does not raise.
8. ``get_notebook_status`` logs an expected 404 as INFO (not ERROR) and a
   transient failure as a single WARNING.
9. The quota-tracking baseline is module-level logging state, NOT a persisted
   dataclass field.
"""

import asyncio
import base64
import json
import logging
import os
import sys
import time
from dataclasses import asdict, fields
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

os.environ.setdefault("PROXY_SHARED_SECRET", "dummy_secret")
os.environ.setdefault("ORCHESTRATOR_CONFIG", base64.b64encode(json.dumps({
    "proxy_url": "http://localhost:8000",
    "proxy_shared_secret": "dummy_secret",
    "orchestrator_port": 5000,
    "orchestrator_api_shared_secret": "test_shared_secret",
}).encode("utf-8")).decode("utf-8"))

from fastapi import HTTPException  # noqa: E402

from Orchestrator import kaggle_auth as kaggle_auth_mod  # noqa: E402
from Orchestrator import worker_pool as worker_pool_mod  # noqa: E402
from Orchestrator.config import (  # noqa: E402
    DEPLOYMENT_REDIS_KEY_PREFIX,
    NOTEBOOK_SLUG_PREFIX,
    AccountState,
    DeploymentState,
    OrchestratorConfig,
)
from Orchestrator.kaggle_auth import KaggleService  # noqa: E402
from Orchestrator.state import RedisStore, StateManager  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402


@pytest.fixture
def orch(tmp_path):
    """A fresh Orchestrator wired to a throwaway state file."""
    o = Orchestrator()
    o.config = OrchestratorConfig(
        proxy_url="http://127.0.0.1:8000",
        proxy_shared_secret="sec",
        orchestrator_api_shared_secret="sec",
        inference_client_file="/tmp/dummy.py",
    )
    o.runtime_settings.llama_server_binary_sha256 = "a" * 64
    o.config.llama_server_binary_sha256 = "a" * 64
    o.state = StateManager(os.path.join(tmp_path, "state.json"))
    return o


def _updated_quota_records(caplog):
    return [r for r in caplog.records if "Updated quota" in r.getMessage()]


# --------------------------------------------------------------------------- #
# 1. Quota refresh logging (worker_pool.refresh_quotas)
# --------------------------------------------------------------------------- #

def test_quota_unchanged_logs_debug_not_info(orch, caplog):
    worker_pool_mod._quota_remaining_last_logged.clear()
    worker_pool_mod._quota_remaining_last_logged["acc-1"] = 1000
    orch.accounts = {"acc-1": AccountState(username="acc-1", kaggle_api_token="KGAT_x")}
    orch.kaggle.refresh_quota = AsyncMock(return_value=(0, 0, 1000, ""))
    orch.websocket.broadcast = AsyncMock()

    caplog.set_level(logging.DEBUG)
    asyncio.run(orch.refresh_quotas())

    records = _updated_quota_records(caplog)
    assert [r for r in records if r.levelno == logging.INFO] == []
    assert len([r for r in records if r.levelno == logging.DEBUG]) == 1


def test_quota_changed_logs_info(orch, caplog):
    worker_pool_mod._quota_remaining_last_logged.clear()
    worker_pool_mod._quota_remaining_last_logged["acc-1"] = 1000
    orch.accounts = {"acc-1": AccountState(username="acc-1", kaggle_api_token="KGAT_x")}
    # A >= 60s delta is meaningful.
    orch.kaggle.refresh_quota = AsyncMock(return_value=(0, 500, 500, ""))
    orch.websocket.broadcast = AsyncMock()

    caplog.set_level(logging.DEBUG)
    asyncio.run(orch.refresh_quotas())

    infos = [r for r in _updated_quota_records(caplog) if r.levelno == logging.INFO]
    assert len(infos) == 1
    assert "500s remaining" in infos[0].getMessage()


def test_quota_availability_flip_logs_info(orch, caplog):
    """Crossing from exhausted to available is meaningful even for a small delta."""
    worker_pool_mod._quota_remaining_last_logged.clear()
    worker_pool_mod._quota_remaining_last_logged["acc-1"] = 0
    orch.accounts = {"acc-1": AccountState(username="acc-1", kaggle_api_token="KGAT_x")}
    orch.kaggle.refresh_quota = AsyncMock(return_value=(0, 0, 30, ""))
    orch.websocket.broadcast = AsyncMock()

    caplog.set_level(logging.DEBUG)
    asyncio.run(orch.refresh_quotas())

    infos = [r for r in _updated_quota_records(caplog) if r.levelno == logging.INFO]
    assert len(infos) == 1


# --------------------------------------------------------------------------- #
# 2/3. [QUOTA_VIEW] and the fallback warning (kaggle_auth.refresh_quota)
# --------------------------------------------------------------------------- #

def _live_quota_api_service():
    service = KaggleService()
    gpu = MagicMock()
    gpu.total_time_allowed = 108000
    gpu.time_used = 7200
    resp = MagicMock()
    resp.gpu_quota = gpu
    resp.quota_refresh_time = "2026-01-01T00:00:00Z"
    api = MagicMock()
    api.quota_view.return_value = resp
    ctx = MagicMock()
    ctx.__enter__.return_value = api
    service._authenticated_api = MagicMock(return_value=ctx)
    return service


def test_quota_view_is_debug_not_info(caplog):
    service = _live_quota_api_service()
    acc = AccountState(username="u", kaggle_api_token="KGAT_tok")

    caplog.set_level(logging.DEBUG)
    total, used, remaining, _ = asyncio.run(service.refresh_quota(acc))

    assert (total, used, remaining) == (108000, 7200, 100800)
    records = [r for r in caplog.records if "[QUOTA_VIEW]" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG


def test_quota_fallback_warning_is_throttled(caplog):
    kaggle_auth_mod._quota_fallback_last_warned.clear()
    service = KaggleService()
    acc = AccountState(username="acc-throttle", kaggle_api_token="KGAT_tok")

    ctx = MagicMock()
    ctx.__enter__.side_effect = RuntimeError("expired token")
    service._authenticated_api = MagicMock(return_value=ctx)

    caplog.set_level(logging.DEBUG)
    # Two quick polls: the second must NOT warn again.
    asyncio.run(service.refresh_quota(acc))
    asyncio.run(service.refresh_quota(acc))

    warnings = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "quota_view" in r.getMessage()
    ]
    infos = [
        r for r in caplog.records
        if r.levelno == logging.INFO and "quota_view" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert infos == []


# --------------------------------------------------------------------------- #
# 4. A single kernels_list failure emits exactly one error
# --------------------------------------------------------------------------- #

def test_kernels_list_failure_single_error(orch, caplog):
    orch.kaggle = KaggleService()
    acc = AccountState(username="acc-1", kaggle_api_token="KGAT_tok")
    orch.accounts["acc-1"] = acc

    with patch.object(
        orch.kaggle, "_authenticated_api", side_effect=RuntimeError("403 Forbidden")
    ):
        caplog.set_level(logging.DEBUG)
        asyncio.run(orch._reconcile_account_deployment(acc))

    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "kernels_list failed" in errors[0].getMessage()


# --------------------------------------------------------------------------- #
# 5. Routine reconcile vs. status change
# --------------------------------------------------------------------------- #

def _seed_running_deployment(orch):
    acc = AccountState(username="acc-1", kaggle_api_token="KGAT_tok")
    orch.accounts["acc-1"] = acc
    slug = f"{NOTEBOOK_SLUG_PREFIX}dep-1"
    dep = DeploymentState(
        deployment_id="dep-1",
        account_id="acc-1",
        model_name="m",
        model_repo="r/r",
        model_file="m.gguf",
        notebook_id=slug,
        notebook_url="",
        notebook_status="running",
        worker_id="acc-1",
        created_at=time.time(),
    )
    orch.deployments["dep-1"] = dep
    return acc, slug, dep


def test_reconcile_unchanged_status_is_debug(orch, caplog):
    acc, slug, _ = _seed_running_deployment(orch)

    with patch.object(
        orch.kaggle, "list_notebooks",
        AsyncMock(return_value=[{"slug": slug, "last_run_time": time.time()}]),
    ), patch.object(orch.kaggle, "get_notebook_status", AsyncMock(return_value="running")):
        caplog.set_level(logging.DEBUG)
        asyncio.run(orch._reconcile_account_deployment(acc))

    records = [r for r in caplog.records if "Reconciled deployment" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG


def test_reconcile_status_change_is_info(orch, caplog):
    acc, slug, _ = _seed_running_deployment(orch)

    with patch.object(
        orch.kaggle, "list_notebooks",
        AsyncMock(return_value=[{"slug": slug, "last_run_time": time.time()}]),
    ), patch.object(orch.kaggle, "get_notebook_status", AsyncMock(return_value="completed")):
        caplog.set_level(logging.DEBUG)
        asyncio.run(orch._reconcile_account_deployment(acc))

    records = [r for r in caplog.records if "Reconciled deployment" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    assert "completed" in records[0].getMessage()


# --------------------------------------------------------------------------- #
# 6. Deploy rejection logs the reason
# --------------------------------------------------------------------------- #

def test_deploy_rejection_logs_reason(orch, caplog):
    from Orchestrator.server import deploy, set_orchestrator

    set_orchestrator(orch)
    try:
        caplog.set_level(logging.DEBUG)
        with pytest.raises(HTTPException) as excinfo:
            # Missing required account_id -> 400 before create_deployment.
            asyncio.run(deploy({"model_repo": "r", "model_file": "f"}))
    finally:
        set_orchestrator(None)

    assert excinfo.value.status_code == 400
    records = [r for r in caplog.records if "deploy rejected" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    assert "account_id" in records[0].getMessage()


# --------------------------------------------------------------------------- #
# 7. Corrupt Redis deployment record
# --------------------------------------------------------------------------- #

def test_corrupt_redis_deployment_json_logs_warning(caplog):
    store = RedisStore()
    key = f"{DEPLOYMENT_REDIS_KEY_PREFIX}:dep-bad"
    fake = MagicMock()
    fake.scan_iter.return_value = [key.encode("utf-8")]
    fake.mget.return_value = [b"{not valid json"]
    store._client = fake
    store._disabled = False

    caplog.set_level(logging.DEBUG)
    result = store.load_all_deployments()

    assert result == {}
    warnings = [
        r for r in caplog.records if "corrupt deployment record" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "dep-bad" in warnings[0].getMessage()
    # The raw (possibly secret-bearing) value must never be logged.
    assert "not valid json" not in warnings[0].getMessage()


# --------------------------------------------------------------------------- #
# 8. get_notebook_status 404 vs. transient
# --------------------------------------------------------------------------- #

def test_get_notebook_status_404_logs_info_not_error(caplog):
    service = KaggleService()
    acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
    dep = DeploymentState(
        deployment_id="d", account_id="acc-x", notebook_id="nb", notebook_status="running"
    )

    err = RuntimeError("404 not found")
    err.response = MagicMock(status_code=404)
    ctx = MagicMock()
    ctx.__enter__.return_value.kernels_status.side_effect = err
    ctx.__exit__.return_value = None
    service._authenticated_api = MagicMock(return_value=ctx)

    caplog.set_level(logging.DEBUG)
    res = asyncio.run(service.get_notebook_status(dep, acc))

    assert res == "stopped"
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    infos = [r for r in caplog.records if "gone on Kaggle" in r.getMessage()]
    assert len(infos) == 1
    assert infos[0].levelno == logging.INFO


def test_get_notebook_status_transient_single_warning(caplog):
    service = KaggleService()
    acc = AccountState(username="acc-x", kaggle_api_token="KGAT_tok")
    dep = DeploymentState(
        deployment_id="d", account_id="acc-x", notebook_id="nb", notebook_status="running"
    )

    ctx = MagicMock()
    ctx.__enter__.return_value.kernels_status.side_effect = RuntimeError("gateway timeout")
    ctx.__exit__.return_value = None
    service._authenticated_api = MagicMock(return_value=ctx)

    caplog.set_level(logging.DEBUG)
    res = asyncio.run(service.get_notebook_status(dep, acc))

    assert res == "running"
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    warnings = [
        r for r in caplog.records if "Failed to get notebook status" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING


# --------------------------------------------------------------------------- #
# 9. The quota baseline is logging state, not a persisted field
# --------------------------------------------------------------------------- #

def test_quota_baseline_is_not_a_persisted_field():
    field_names = {f.name for f in fields(AccountState)}
    assert "_quota_remaining_last_logged" not in field_names

    serialized = asdict(AccountState(username="acc-1"))
    assert "_quota_remaining_last_logged" not in serialized
