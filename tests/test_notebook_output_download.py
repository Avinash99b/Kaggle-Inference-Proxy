"""
tests/test_notebook_output_download.py
================================================================================
Regression suite for the *authentic executed notebook* download of a terminal
deployment.

When a deployment is no longer running/created (completed / errored / stopped /
cancelled), its locally-generated source notebook carries no cell outputs. The
download endpoint must instead fetch the notebook **exactly as Kaggle executed
it** and serve it — every original cell, ``source``, ``metadata``,
``attachments``, ``execution_count`` and ``outputs`` preserved — plus one
appended managed diagnostic cell carrying the complete raw run log.

The real Kaggle SDK surface is mocked at the SDK boundary
(``sys.modules['kagglesdk.kernels.types.kernels_api_service']``) so these tests
never import the installed ``kagglesdk`` and assert the exact nested requests:

* ``GetKernel`` -> pins ``current_version_number`` (N) once,
* ``DownloadKernelOutput`` -> hidden ``__notebook__.ipynb`` at version N,
* ``ListKernelSessionOutput`` -> a single page, label ``v{N}``, no file downloads.

Guarantees verified here:

1. Terminal status + Kaggle artifact available -> the served bytes are the
   authentic executed notebook with all outputs preserved plus the diagnostic
   cell holding the *complete* raw log.
2. Non-terminal status -> the executed-notebook fetch is never attempted.
3. Any Kaggle failure (403, malformed body, missing artifact) -> falls back to
   the local notebook, never a 500.
4. The streamed download response is consumed and always closed.
5. Log retrieval failing still serves the authentic notebook (with an explicit
   log-unavailable note) and is NOT cached, so a later click retries.
6. The cache is keyed by owner+slug+version+session-start: same run reuses, a
   new run/version/owner never reuses a stale download; a fetch racing a restart
   is written under the snapshot's key.
7. ``KaggleService.download_notebook_output`` returns ``None`` cleanly (never
   raises) and logs never leak the API token / response bodies / signed URLs.
"""

import asyncio
import contextlib
import json
import os
import sys
import tempfile
import types as _pytypes
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))

from fastapi.testclient import TestClient  # noqa: E402

from Orchestrator.config import (  # noqa: E402
    AccountState,
    DeploymentState,
    NOTEBOOK_SLUG_PREFIX,
    OrchestratorConfig,
)
from Orchestrator.kaggle_auth import (  # noqa: E402
    NOTEBOOK_DOWNLOAD_HTTP_TIMEOUT_SECONDS,
    KaggleClientSetupError,
    KaggleService,
    _scope_sdk_session_timeout,
)
from Orchestrator.notebook_diagnostics import (  # noqa: E402
    NB_DIAGNOSTIC_CELL_ID,
    NB_DIAGNOSTIC_CELL_MARKER,
    NB_DIAGNOSTIC_LOG_UNAVAILABLE,
    attach_diagnostic_cell,
    build_diagnostic_cell,
    build_executed_notebook_bytes,
    is_diagnostic_cell,
)
from Orchestrator.server import create_app  # noqa: E402
from Orchestrator.worker_pool import Orchestrator  # noqa: E402


SECRET = "notebook_output_test_secret"
TOKEN = "KGAT_super_secret_token_value"
RAW_LOG = '[{"data": "line one\\n", "stream_name": "stdout", "time": 1.5}]'
RAW_LOG_NL = RAW_LOG + "\n"


def _config() -> OrchestratorConfig:
    return OrchestratorConfig(
        proxy_url="http://127.0.0.1:8000",
        proxy_shared_secret=SECRET,
        orchestrator_api_shared_secret=SECRET,
        inference_client_file="/tmp/dummy",
    )


class _FakeHTTPError(Exception):
    """Mimics a ``requests.HTTPError`` carrying a response (for HTTP handling)."""

    def __init__(self, status_code: int, text: str = "Permission denied"):
        super().__init__(f"HTTP {status_code}: {text}")
        self.response = MagicMock(status_code=status_code, text=text)


# --------------------------------------------------------------------------- #
# Fake Kaggle SDK surface
# --------------------------------------------------------------------------- #

class _ApiGetKernelRequest:
    """Fake ApiGetKernelRequest (only fields are set by the code under test)."""


class _ApiDownloadKernelOutputRequest:
    """Fake ApiDownloadKernelOutputRequest."""


class _ApiListKernelSessionOutputRequest:
    """Fake ApiListKernelSessionOutputRequest."""


def _install_fake_sdk_types():
    """Patch the lazily-imported SDK request types without needing kagglesdk."""
    module = _pytypes.ModuleType("kagglesdk.kernels.types.kernels_api_service")
    module.ApiGetKernelRequest = _ApiGetKernelRequest
    module.ApiDownloadKernelOutputRequest = _ApiDownloadKernelOutputRequest
    module.ApiListKernelSessionOutputRequest = _ApiListKernelSessionOutputRequest
    injected = {
        "kagglesdk": _pytypes.ModuleType("kagglesdk"),
        "kagglesdk.kernels": _pytypes.ModuleType("kagglesdk.kernels"),
        "kagglesdk.kernels.types": _pytypes.ModuleType("kagglesdk.kernels.types"),
        module.__name__: module,
    }
    return patch.dict(sys.modules, injected)


class _FakeResponse:
    """Stand-in for the streamed ``requests.Response`` the SDK returns."""

    def __init__(self, content: bytes = b"", status_code: int = 200):
        self.content = content
        self.status_code = status_code
        self.headers = {"Content-Type": "text/plain"}
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise _FakeHTTPError(self.status_code)

    def close(self):
        self.closed = True


class _FakeKernelsClient:
    """Records every nested SDK request so tests can assert exactly what ran."""

    def __init__(
        self,
        *,
        version=1,
        notebook: bytes = b"",
        log: str = "",
        metadata_error: Exception = None,
        notebook_error: Exception = None,
        log_error: Exception = None,
        on_get_kernel=None,
    ):
        self.version = version
        self.notebook = notebook
        self.log = log
        self.metadata_error = metadata_error
        self.notebook_error = notebook_error
        self.log_error = log_error
        self.on_get_kernel = on_get_kernel
        self.get_kernel_calls = []
        self.download_calls = []
        self.log_calls = []
        self.responses = []
        self.list_pages = 0

    def get_kernel(self, request):
        self.get_kernel_calls.append(request)
        if self.on_get_kernel is not None:
            self.on_get_kernel()
        if self.metadata_error is not None:
            raise self.metadata_error
        return _pytypes.SimpleNamespace(
            metadata=_pytypes.SimpleNamespace(current_version_number=self.version)
        )

    def download_kernel_output(self, request):
        self.download_calls.append(request)
        if self.notebook_error is not None:
            raise self.notebook_error
        response = _FakeResponse(content=self.notebook)
        self.responses.append(response)
        return response

    def list_kernel_session_output(self, request):
        self.log_calls.append(request)
        self.list_pages += 1
        if self.log_error is not None:
            raise self.log_error
        return _pytypes.SimpleNamespace(log=self.log)


class _FakeSession:
    """A faithful-enough stand-in for ``requests.Session`` (records ``send``)."""

    def __init__(self):
        self.calls = []

    def send(self, request, **kwargs):
        self.calls.append((request, kwargs))
        return "sent"


class _FakeHttpClient:
    """SDK http client exposing the locatable per-instance session we bound."""

    def __init__(self):
        self._session = _FakeSession()


class _UnboundedHttpClient:
    """An http client whose SDK session cannot be located (must be rejected)."""


class _FakeKaggleClient:
    def __init__(self, kernels_client, http_client):
        self.kernels = _pytypes.SimpleNamespace(kernels_api_client=kernels_client)
        self._http_client = http_client

    def http_client(self):
        return self._http_client

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeApi:
    def __init__(self, kernels_client, http_client_factory=_FakeHttpClient):
        self._kernels_client = kernels_client
        self._http_client_factory = http_client_factory

    def build_kaggle_client(self):
        return _FakeKaggleClient(self._kernels_client, self._http_client_factory())


def _patch_service_download(service, kernels_client, workdir, http_client_factory=_FakeHttpClient):
    """Patch a KaggleService to use the fake SDK + a temp workdir."""
    api = _FakeApi(kernels_client, http_client_factory)
    return [
        patch.object(service, "_authenticated_api", return_value=contextlib.nullcontext(api)),
        patch("Orchestrator.kaggle_auth.KERNELS_WORKDIR", workdir),
    ]


SOURCE_NOTEBOOK = {"cells": [{"cell_type": "code", "source": ["print('source')\n"]}], "nbformat": 4}
EXECUTED_NOTEBOOK = {
    "cells": [
        {
            "cell_type": "code",
            "id": "user-cell-1",
            "execution_count": 3,
            "metadata": {"tags": ["user"]},
            "attachments": {"img.png": {"image/png": "aGk="}},
            "outputs": [
                {"output_type": "stream", "name": "stdout", "text": ["executed\n"]},
                {
                    "output_type": "display_data",
                    "data": {"image/png": "aGVsbG8=", "text/html": "<b>hi</b>"},
                    "metadata": {},
                },
                {
                    "output_type": "execute_result",
                    "execution_count": 3,
                    "data": {"text/plain": ["42"]},
                    "metadata": {},
                },
                {
                    "output_type": "error",
                    "ename": "ValueError",
                    "evalue": "boom",
                    "traceback": ["Traceback", "ValueError: boom"],
                },
            ],
            "source": ["print('executed')\n"],
        }
    ],
    "metadata": {"kernelspec": {"name": "python3"}, "custom": {"keep": True}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
REGEN_NOTEBOOK = {"cells": [{"cell_type": "markdown", "source": ["# regenerated\n"]}], "nbformat": 4}


def _executed_bytes(notebook=EXECUTED_NOTEBOOK) -> bytes:
    return json.dumps(notebook).encode("utf-8")


def _diagnostic_cells(notebook) -> list:
    return [cell for cell in notebook.get("cells", []) if is_diagnostic_cell(cell)]


# --------------------------------------------------------------------------- #
# notebook_diagnostics helpers
# --------------------------------------------------------------------------- #

class TestNotebookDiagnostics(unittest.TestCase):
    def test_attach_preserves_every_original_field_and_appends_one_cell(self):
        original = json.loads(json.dumps(EXECUTED_NOTEBOOK))
        attached = attach_diagnostic_cell(original, RAW_LOG, log_available=True)

        # `attach_diagnostic_cell` appends to the user's cell (EXECUTED_NOTEBOOK
        # has exactly one) and does not mutate the input mapping.
        self.assertEqual(len(attached["cells"]), 2)
        self.assertIs(attached["cells"][0], original["cells"][0])
        self.assertEqual(attached["cells"][0], original["cells"][0])
        # Top-level fields untouched.
        self.assertEqual(attached["metadata"], original["metadata"])
        self.assertEqual(attached["nbformat"], 4)
        self.assertEqual(attached["nbformat_minor"], 5)

    def test_diagnostic_cell_shape(self):
        cell = build_diagnostic_cell(RAW_LOG, log_available=True)
        self.assertEqual(cell["id"], NB_DIAGNOSTIC_CELL_ID)
        self.assertIsNone(cell["execution_count"])
        self.assertEqual(cell["cell_type"], "code")
        self.assertTrue(cell["metadata"]["orchestrator"]["diagnostic"])
        # Comment-only source: nothing is executable.
        for line in cell["source"]:
            self.assertTrue(line.lstrip().startswith("#"), repr(line))
        self.assertIn(NB_DIAGNOSTIC_CELL_MARKER, "".join(cell["source"]))
        # Complete raw log preserved VERBATIM in a single stdout stream: the
        # exact bytes are stored, so an absent final newline stays absent.
        self.assertEqual(len(cell["outputs"]), 1)
        self.assertEqual(cell["outputs"][0]["output_type"], "stream")
        self.assertEqual(cell["outputs"][0]["name"], "stdout")
        self.assertEqual(cell["outputs"][0]["text"], RAW_LOG)
        self.assertFalse(cell["outputs"][0]["text"].endswith("\n"))
        self.assertTrue(cell["metadata"]["orchestrator"]["log_available"])

    def test_diagnostic_cell_preserves_final_newline_exactly(self):
        cell = build_diagnostic_cell(RAW_LOG_NL, log_available=True)
        self.assertEqual(cell["outputs"][0]["text"], RAW_LOG_NL)
        self.assertTrue(cell["outputs"][0]["text"].endswith("\n"))
        # No second newline is appended.
        self.assertFalse(cell["outputs"][0]["text"].endswith("\n\n"))

    def test_attach_is_idempotent(self):
        once = attach_diagnostic_cell(EXECUTED_NOTEBOOK, RAW_LOG, log_available=True)
        twice = attach_diagnostic_cell(once, RAW_LOG, log_available=True)
        self.assertEqual(len(_diagnostic_cells(twice)), 1)
        self.assertEqual(len(twice["cells"]), 2)

    def test_legacy_marker_cell_is_removed(self):
        legacy = {
            "cell_type": "code",
            "source": [NB_DIAGNOSTIC_CELL_MARKER + "\n"],
            "execution_count": None,
            "outputs": [],
            "metadata": {},
        }
        nb = {"cells": [legacy, {"cell_type": "code", "source": ["x\n"], "outputs": []}], "nbformat": 4}
        out = attach_diagnostic_cell(nb, "log", log_available=True)
        self.assertEqual(len(_diagnostic_cells(out)), 1)
        self.assertEqual(out["cells"][0]["source"], ["x\n"])

    def test_log_unavailable_note_and_empty_log(self):
        cell = build_diagnostic_cell(None, log_available=False)
        self.assertEqual(cell["outputs"][0]["text"], NB_DIAGNOSTIC_LOG_UNAVAILABLE + "\n")
        self.assertFalse(cell["metadata"]["orchestrator"]["log_available"])

        empty = build_diagnostic_cell(None, log_available=True)
        self.assertEqual(empty["outputs"][0]["text"], "")

    def test_build_bytes_rejects_invalid_input(self):
        self.assertIsNone(build_executed_notebook_bytes(b"", None, log_available=True))
        self.assertIsNone(build_executed_notebook_bytes(b"<html>nope", None, log_available=True))
        self.assertIsNone(
            build_executed_notebook_bytes(json.dumps([1, 2]).encode(), None, log_available=True)
        )
        self.assertIsNone(
            build_executed_notebook_bytes(json.dumps({"nbformat": 4}).encode(), None, log_available=True)
        )

    def test_build_bytes_assembles_valid_notebook(self):
        payload = build_executed_notebook_bytes(_executed_bytes(), RAW_LOG, log_available=True)
        parsed = json.loads(payload)
        self.assertEqual(len(_diagnostic_cells(parsed)), 1)
        self.assertEqual(parsed["cells"][0]["outputs"], EXECUTED_NOTEBOOK["cells"][0]["outputs"])


# --------------------------------------------------------------------------- #
# SDK session timeout scoping
# --------------------------------------------------------------------------- #

class TestScopeSdkSessionTimeout(unittest.TestCase):
    def test_production_timeout_is_finite(self):
        self.assertGreater(NOTEBOOK_DOWNLOAD_HTTP_TIMEOUT_SECONDS, 0)

    def test_adds_timeout_then_restores(self):
        session = _FakeSession()
        http_client = _pytypes.SimpleNamespace(_session=session)

        restore = _scope_sdk_session_timeout(http_client, 42.0)
        session.send("req")
        self.assertEqual(session.calls[-1][1]["timeout"], 42.0)

        restore()
        session.send("req2")
        self.assertIsNone(session.calls[-1][1].get("timeout"))

    def test_explicit_timeout_is_not_overridden(self):
        session = _FakeSession()
        http_client = _pytypes.SimpleNamespace(_session=session)
        _scope_sdk_session_timeout(http_client, 42.0)
        session.send("req", timeout=5.0)
        self.assertEqual(session.calls[-1][1]["timeout"], 5.0)

    def test_session_created_lazily_via_init(self):
        http_client = _pytypes.SimpleNamespace()

        def _init():
            http_client._session = _FakeSession()

        http_client._init_session = _init
        restore = _scope_sdk_session_timeout(http_client, 7.0)
        http_client._session.send("req")
        self.assertEqual(http_client._session.calls[-1][1]["timeout"], 7.0)
        restore()

    def test_unbounded_session_raises_setup_error(self):
        # No `_session` and no `_init_session` -> cannot bound -> explicit setup
        # failure rather than a silent unbounded request.
        with self.assertRaises(KaggleClientSetupError):
            _scope_sdk_session_timeout(_pytypes.SimpleNamespace(), 7.0)

    def test_init_failure_raises_setup_error(self):
        def _init():
            raise RuntimeError("session init exploded")

        http_client = _pytypes.SimpleNamespace(_init_session=_init)
        with self.assertRaises(KaggleClientSetupError):
            _scope_sdk_session_timeout(http_client, 7.0)

    def test_session_without_send_raises_setup_error(self):
        http_client = _pytypes.SimpleNamespace(_session=_pytypes.SimpleNamespace())
        with self.assertRaises(KaggleClientSetupError):
            _scope_sdk_session_timeout(http_client, 7.0)


# --------------------------------------------------------------------------- #
# KaggleService.download_notebook_output (unit)
# --------------------------------------------------------------------------- #

class TestKaggleServiceDownloadNotebookOutput(unittest.TestCase):
    def setUp(self):
        self.service = KaggleService()
        self.tmp = tempfile.mkdtemp(prefix="orch-kaggle-download-")
        self.account = AccountState(
            username="acc", kaggle_api_token=TOKEN, gpu_quota_remaining_seconds=72000
        )
        self.dep_id = "dep-out"
        self.slug = f"{NOTEBOOK_SLUG_PREFIX}{self.dep_id}"
        self.dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
            notebook_status="completed",
            started_at=1234.5,
        )

        self._sdk_patch = _install_fake_sdk_types()
        self._sdk_patch.start()
        self.addCleanup(self._sdk_patch.stop)

    def _run(self, kernels_client, dep=None, account=None, http_client_factory=_FakeHttpClient):
        patches = _patch_service_download(
            self.service, kernels_client, self.tmp, http_client_factory
        )
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            return asyncio.run(
                self.service.download_notebook_output(dep or self.dep, account or self.account)
            )

    def _cache_path(self, dep_id, owner, slug, version, started_at):
        with patch("Orchestrator.kaggle_auth.KERNELS_WORKDIR", self.tmp):
            return KaggleService._notebook_output_cache_path(
                dep_id, owner, slug, version, started_at
            )

    def _cache_files(self):
        root = os.path.join(self.tmp, self.dep_id, "kaggle_output")
        if not os.path.isdir(root):
            return []
        return [n for n in os.listdir(root) if n.endswith(".ipynb")]

    # ----- happy path ---------------------------------------------------- #

    def test_fetches_authentic_notebook_with_pinned_version_and_full_log(self):
        client = _FakeKernelsClient(version=7, notebook=_executed_bytes(), log=RAW_LOG)

        result = self._run(client)

        self.assertIsNotNone(result)
        parsed = json.loads(result)
        # Original executed cell (all outputs) preserved verbatim.
        self.assertEqual(parsed["cells"][0], EXECUTED_NOTEBOOK["cells"][0])
        diag = _diagnostic_cells(parsed)
        self.assertEqual(len(diag), 1)
        # Raw log stored byte-for-byte (this log has no trailing newline, and
        # none must be added).
        self.assertEqual(diag[0]["outputs"][0]["text"], RAW_LOG)

        # Exactly one GetKernel, pinning N=7.
        self.assertEqual(len(client.get_kernel_calls), 1)
        self.assertEqual(client.get_kernel_calls[0].user_name, "acc")
        self.assertEqual(client.get_kernel_calls[0].kernel_slug, self.slug)

        # Exactly one artifact download at the pinned version.
        self.assertEqual(len(client.download_calls), 1)
        dl = client.download_calls[0]
        self.assertEqual(dl.owner_slug, "acc")
        self.assertEqual(dl.kernel_slug, self.slug)
        self.assertEqual(dl.version_number, 7)
        self.assertIsInstance(dl.version_number, int)
        self.assertEqual(dl.file_path, "__notebook__.ipynb")

        # Exactly ONE log listing page, labelled v7; no artifact files fetched.
        self.assertEqual(client.list_pages, 1)
        self.assertEqual(len(client.log_calls), 1)
        log_req = client.log_calls[0]
        self.assertEqual(log_req.user_name, "acc")
        self.assertEqual(log_req.kernel_slug, self.slug)
        self.assertEqual(log_req.version_label, "v7")
        self.assertEqual(log_req.page_size, 1)

        # Cached exactly once after a fully successful fetch.
        self.assertEqual(len(self._cache_files()), 1)

    def test_response_is_consumed_and_closed(self):
        client = _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        self._run(client)
        self.assertTrue(client.responses[0].closed)

    # ----- version pinning / no re-fetch --------------------------------- #

    def test_get_kernel_called_once_and_version_shared_by_notebook_and_log(self):
        client = _FakeKernelsClient(version=12, notebook=_executed_bytes(), log=RAW_LOG)
        self._run(client)
        self.assertEqual(len(client.get_kernel_calls), 1)
        self.assertEqual(client.download_calls[0].version_number, 12)
        self.assertEqual(client.log_calls[0].version_label, "v12")

    def test_cache_reused_for_same_run(self):
        first = _FakeKernelsClient(version=3, notebook=_executed_bytes(), log=RAW_LOG)
        result1 = self._run(first)

        # Same run (same version + session start): served from cache, so no
        # notebook/log download is issued even though GetKernel is re-checked.
        second = _FakeKernelsClient(version=3, notebook=b"SHOULD-NOT-BE-USED", log="nope")
        result2 = self._run(second)

        self.assertEqual(result1, result2)
        self.assertEqual(len(second.get_kernel_calls), 1)
        self.assertEqual(second.download_calls, [])
        self.assertEqual(second.log_calls, [])

    def test_new_session_start_does_not_reuse_stale_cache(self):
        client1 = _FakeKernelsClient(version=3, notebook=_executed_bytes(), log=RAW_LOG)
        result1 = self._run(client1)

        new_dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
            started_at=9999.0,
        )
        new_notebook = {"cells": [{"cell_type": "code", "source": ["new run\n"], "outputs": []}], "nbformat": 4}
        client2 = _FakeKernelsClient(version=3, notebook=json.dumps(new_notebook).encode(), log="new log")
        result2 = self._run(client2, dep=new_dep)

        self.assertNotEqual(result1, result2)
        self.assertEqual(len(client2.download_calls), 1)
        self.assertIn("new run", result2.decode())
        # Both runs are cached separately.
        self.assertEqual(len(self._cache_files()), 2)

    def test_new_version_does_not_reuse_stale_cache(self):
        client1 = _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        self._run(client1)
        client2 = _FakeKernelsClient(version=2, notebook=b'{"cells": [], "nbformat": 4}', log="l2")
        result2 = self._run(client2)
        self.assertEqual(len(client2.download_calls), 1)
        self.assertEqual(json.loads(result2)["cells"][0]["id"], NB_DIAGNOSTIC_CELL_ID)
        self.assertEqual(len(self._cache_files()), 2)

    def test_different_owner_does_not_reuse_stale_cache(self):
        client1 = _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        self._run(client1)
        other = AccountState(username="other", kaggle_api_token=TOKEN)
        other_dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="other",
            model_name="m",
            notebook_id=self.slug,
            notebook_status="completed",
            started_at=1234.5,
        )
        client2 = _FakeKernelsClient(version=1, notebook=b'{"cells": [], "nbformat": 4}', log="l2")
        self._run(client2, dep=other_dep, account=other)
        self.assertEqual(len(client2.download_calls), 1)
        self.assertEqual(len(self._cache_files()), 2)

    def test_restart_racing_fetch_returns_none_and_never_serves_newer_run(self):
        dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
            notebook_status="completed",
            started_at=1000.0,
        )
        observed = {}

        def _mutate_started_at():
            # Simulate a restart/rotation landing while the fetch is in flight.
            dep.started_at = 8888.0

        client = _FakeKernelsClient(
            version=1, notebook=_executed_bytes(), log=RAW_LOG, on_get_kernel=_mutate_started_at
        )
        observed["result"] = self._run(client, dep=dep)

        # The fetched (now stale) run is NOT served as the current run.
        self.assertIsNone(observed["result"])
        old_key = self._cache_path(self.dep_id, "acc", self.slug, 1, 1000.0)
        new_key = self._cache_path(self.dep_id, "acc", self.slug, 1, 8888.0)
        # It is never installed under the newer run's key (old keyed historical
        # cache is acceptable and is never served under the new key).
        self.assertFalse(os.path.isfile(new_key))
        self.assertTrue(os.path.isfile(old_key))

    def test_account_change_racing_fetch_returns_none(self):
        dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
            notebook_status="completed",
            started_at=1000.0,
        )
        client = _FakeKernelsClient(
            version=1,
            notebook=_executed_bytes(),
            log=RAW_LOG,
            # The record is re-pointed at another account mid-fetch: the fetched
            # bytes were authenticated as the OLD owner and must not be served.
            on_get_kernel=lambda: setattr(dep, "username", "attacker"),
        )
        self.assertIsNone(self._run(client, dep=dep))

    def test_becoming_active_racing_fetch_returns_none(self):
        dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
            notebook_status="completed",
            started_at=1000.0,
        )
        client = _FakeKernelsClient(
            version=1,
            notebook=_executed_bytes(),
            log=RAW_LOG,
            on_get_kernel=lambda: setattr(dep, "notebook_status", "running"),
        )
        self.assertIsNone(self._run(client, dep=dep))

    def test_terminal_status_change_within_same_session_is_served(self):
        # completed -> error is still the same session: it must be served.
        dep = DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
            notebook_status="completed",
            started_at=1000.0,
        )
        client = _FakeKernelsClient(
            version=1,
            notebook=_executed_bytes(),
            log=RAW_LOG,
            on_get_kernel=lambda: setattr(dep, "notebook_status", "error"),
        )
        result = self._run(client, dep=dep)
        self.assertIsNotNone(result)
        self.assertEqual(_diagnostic_cells(json.loads(result))[0]["outputs"][0]["text"], RAW_LOG)

    def test_unbounded_sdk_session_returns_none(self):
        # A future SDK whose session cannot be located must fail closed (no
        # unbounded request): the download returns None so the caller falls back.
        client = _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        result = self._run(
            client, http_client_factory=lambda: _UnboundedHttpClient()
        )
        self.assertIsNone(result)
        self.assertEqual(client.get_kernel_calls, [])

    # ----- version validation -------------------------------------------- #

    def test_negative_and_bool_versions_are_invalid(self):
        for bad in (-1, 0, True, False):
            client = _FakeKernelsClient(version=bad, notebook=_executed_bytes(), log=RAW_LOG)
            self.assertIsNone(self._run(client, dep=self._completed_dep()))
            self.assertEqual(client.download_calls, [], f"version={bad!r} must not download")

    def test_digit_string_version_is_accepted(self):
        client = _FakeKernelsClient(version="5", notebook=_executed_bytes(), log=RAW_LOG)
        result = self._run(client)
        self.assertIsNotNone(result)
        self.assertEqual(client.download_calls[0].version_number, 5)
        self.assertEqual(client.log_calls[0].version_label, "v5")

    # ----- cache completeness -------------------------------------------- #

    def test_partial_diagnostic_cache_is_not_trusted(self):
        client1 = _FakeKernelsClient(version=2, notebook=_executed_bytes(), log=RAW_LOG)
        self._run(client1)
        path = self._cache_path(self.dep_id, "acc", self.slug, 2, 1234.5)
        self.assertTrue(os.path.isfile(path))

        # Overwrite with a notebook whose diagnostic cell records the log as
        # unavailable: a partial download must never be trusted as complete.
        partial = {
            "cells": [
                {
                    "cell_type": "code",
                    "id": NB_DIAGNOSTIC_CELL_ID,
                    "execution_count": None,
                    "metadata": {"orchestrator": {"diagnostic": True, "log_available": False}},
                    "outputs": [
                        {"output_type": "stream", "name": "stdout", "text": "note"}
                    ],
                    "source": ["# " + NB_DIAGNOSTIC_CELL_MARKER + "\n"],
                }
            ],
            "nbformat": 4,
        }
        with open(path, "w") as f:
            json.dump(partial, f)

        client2 = _FakeKernelsClient(version=2, notebook=_executed_bytes(), log=RAW_LOG)
        result = self._run(client2)
        # Re-fetched from Kaggle rather than serving the partial cache.
        self.assertEqual(len(client2.download_calls), 1)
        self.assertTrue(_diagnostic_cells(json.loads(result))[0]["metadata"]["orchestrator"]["log_available"])

    def test_corrupt_cache_file_is_not_trusted(self):
        client1 = _FakeKernelsClient(version=2, notebook=_executed_bytes(), log=RAW_LOG)
        self._run(client1)
        path = self._cache_path(self.dep_id, "acc", self.slug, 2, 1234.5)
        with open(path, "wb") as f:
            f.write(b"{not valid json")

        client2 = _FakeKernelsClient(version=2, notebook=_executed_bytes(), log=RAW_LOG)
        result = self._run(client2)
        self.assertEqual(len(client2.download_calls), 1)
        self.assertIsNotNone(result)

    def _completed_dep(self):
        return DeploymentState(
            deployment_id=self.dep_id,
            account_id="acc",
            model_name="m",
            notebook_id=self.slug,
            notebook_status="completed",
            started_at=1234.5,
        )

    # ----- logs unavailable: authentic notebook, not cached --------------- #

    def test_log_failure_serves_notebook_with_note_and_is_not_cached(self):
        client = _FakeKernelsClient(
            version=4, notebook=_executed_bytes(), log_error=RuntimeError("log endpoint down")
        )
        result = self._run(client)

        self.assertIsNotNone(result)
        parsed = json.loads(result)
        # Authentic outputs preserved.
        self.assertEqual(parsed["cells"][0]["outputs"], EXECUTED_NOTEBOOK["cells"][0]["outputs"])
        diag = _diagnostic_cells(parsed)[0]
        self.assertFalse(diag["metadata"]["orchestrator"]["log_available"])
        self.assertEqual(diag["outputs"][0]["text"], NB_DIAGNOSTIC_LOG_UNAVAILABLE + "\n")
        # Not cached: a later click must retry the log.
        self.assertEqual(self._cache_files(), [])

        # The retry (log now available) caches the complete download.
        retry = _FakeKernelsClient(version=4, notebook=_executed_bytes(), log=RAW_LOG)
        self._run(retry)
        self.assertEqual(len(retry.download_calls), 1)
        self.assertEqual(len(self._cache_files()), 1)

    def test_completed_notebook_with_zero_outputs_is_valid(self):
        zero = {
            "cells": [
                {"cell_type": "code", "source": ["x = 1\n"], "execution_count": 1, "outputs": []}
            ],
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        client = _FakeKernelsClient(version=1, notebook=json.dumps(zero).encode(), log="")
        result = self._run(client)

        self.assertIsNotNone(result)
        parsed = json.loads(result)
        self.assertEqual(parsed["cells"][0]["outputs"], [])
        self.assertEqual(_diagnostic_cells(parsed)[0]["outputs"][0]["text"], "")
        self.assertEqual(len(self._cache_files()), 1)

    # ----- graceful failures --------------------------------------------- #

    def test_malformed_notebook_is_not_served(self):
        client = _FakeKernelsClient(version=1, notebook=b"<html>nope</html>", log=RAW_LOG)
        result = self._run(client)
        self.assertIsNone(result)
        # The response was still consumed + closed.
        self.assertTrue(client.responses[0].closed)
        self.assertEqual(self._cache_files(), [])

    def test_request_failure_returns_none_without_raising(self):
        client = _FakeKernelsClient(version=1, metadata_error=_FakeHTTPError(403))
        self.assertIsNone(self._run(client))

    def test_download_failure_returns_none(self):
        client = _FakeKernelsClient(version=1, notebook_error=_FakeHTTPError(404, "no artifact"))
        self.assertIsNone(self._run(client))

    def test_missing_version_returns_none(self):
        client = _FakeKernelsClient(version=None, notebook=_executed_bytes(), log=RAW_LOG)
        self.assertIsNone(self._run(client))
        self.assertEqual(client.download_calls, [])

    def test_returns_none_when_no_notebook_id(self):
        dep = DeploymentState(deployment_id="d", account_id="acc", notebook_id="")
        with patch.object(self.service, "_authenticated_api") as api_ctx:
            result = asyncio.run(self.service.download_notebook_output(dep, self.account))
        self.assertIsNone(result)
        api_ctx.assert_not_called()

    def test_returns_none_when_no_account_token(self):
        account = AccountState(username="acc", kaggle_api_token="")
        with patch.object(self.service, "_authenticated_api") as api_ctx:
            result = asyncio.run(self.service.download_notebook_output(self.dep, account))
        self.assertIsNone(result)
        api_ctx.assert_not_called()

    def test_returns_none_when_account_missing(self):
        result = asyncio.run(self.service.download_notebook_output(self.dep, None))
        self.assertIsNone(result)

    # ----- logging safety ------------------------------------------------ #

    def test_failure_logs_never_leak_token_body_or_signed_url(self):
        secret_body = "SIGNED-URL-deadbeef-and-TOKEN-KGAT_super_secret_token_value"
        client = _FakeKernelsClient(
            version=1, metadata_error=_FakeHTTPError(403, secret_body)
        )
        with self.assertLogs("Orchestrator.kaggle_auth", level="DEBUG") as cm:
            result = self._run(client)
        self.assertIsNone(result)
        joined = "\n".join(cm.output)
        self.assertNotIn(TOKEN, joined)
        self.assertNotIn(secret_body, joined)

    def test_success_logs_do_not_leak_token(self):
        client = _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        with self.assertLogs("Orchestrator.kaggle_auth", level="DEBUG") as cm:
            self._run(client)
        self.assertNotIn(TOKEN, "\n".join(cm.output))


# --------------------------------------------------------------------------- #
# GET /api/deployments/{id}/notebook (endpoint)
# --------------------------------------------------------------------------- #

class TestNotebookDownloadTerminalStatus(unittest.TestCase):
    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = _config()
        self.orch.runtime_settings.llama_server_binary_sha256 = "a" * 64
        self.tmp = tempfile.mkdtemp(prefix="orch-kernels-")
        self.orch.kernels_workdir = self.tmp
        self.orch.generator = MagicMock()
        self.orch.generator.generate.return_value = REGEN_NOTEBOOK
        self.app = create_app(self.orch)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": f"Bearer {SECRET}"}
        self.orch.accounts["acc"] = AccountState(
            username="acc", kaggle_api_token=TOKEN, gpu_quota_remaining_seconds=72000
        )

        self._sdk_patch = _install_fake_sdk_types()
        self._sdk_patch.start()
        self.addCleanup(self._sdk_patch.stop)

    def tearDown(self):
        # Safety net if a test forgot to stop its patches.
        patch.stopall()

    # ----- helpers -------------------------------------------------------- #

    def _deployment(self, dep_id, *, status="created", notebook_id="", model_name="m"):
        dep = DeploymentState(
            deployment_id=dep_id,
            account_id="acc",
            model_name=model_name,
            notebook_id=notebook_id,
            notebook_status=status,
            started_at=1234.5,
        )
        self.orch.deployments[dep_id] = dep
        return dep

    def _write_disk_notebook(self, dep_id, slug, payload):
        kernel_dir = os.path.join(self.tmp, dep_id)
        os.makedirs(kernel_dir, exist_ok=True)
        with open(os.path.join(kernel_dir, f"{slug}.ipynb"), "w") as f:
            json.dump(payload, f)

    def _install_fake_sdk(self, kernels_client, http_client_factory=_FakeHttpClient):
        """Patch the real kaggle service so the nested SDK path runs end-to-end."""
        self._api = patch.object(
            self.orch.kaggle,
            "_authenticated_api",
            return_value=contextlib.nullcontext(
                _FakeApi(kernels_client, http_client_factory)
            ),
        )
        self._workdir = patch("Orchestrator.kaggle_auth.KERNELS_WORKDIR", self.tmp)
        self._api.start()
        self._workdir.start()
        self.addCleanup(self._api.stop)
        self.addCleanup(self._workdir.stop)
        return kernels_client

    # ----- tests ---------------------------------------------------------- #

    def test_terminal_status_serves_authentic_executed_notebook(self):
        dep_id = "dep-terminal-kaggle"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug, model_name="My Model")

        client = self._install_fake_sdk(
            _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        )

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["content-type"], "application/x-ipynb+json")
        self.assertEqual(
            res.headers["content-disposition"],
            'attachment; filename="My_Model.ipynb"',
        )
        parsed = res.json()
        self.assertEqual(parsed["cells"][0]["outputs"], EXECUTED_NOTEBOOK["cells"][0]["outputs"])
        diag = _diagnostic_cells(parsed)
        self.assertEqual(len(diag), 1)
        # Exact verbatim log (no newline added).
        self.assertEqual(diag[0]["outputs"][0]["text"], RAW_LOG)
        self.assertEqual(len(client.download_calls), 1)
        self.assertEqual(len(client.log_calls), 1)
        self.assertEqual(client.list_pages, 1)

    def test_running_status_does_not_fetch_kaggle_output(self):
        dep_id = "dep-running"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="running", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        with patch.object(
            self.orch.kaggle, "download_notebook_output", new_callable=AsyncMock
        ) as mock_dl:
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)
        mock_dl.assert_not_called()

    def test_created_status_does_not_fetch_kaggle_output(self):
        dep_id = "dep-created"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="created", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        with patch.object(
            self.orch.kaggle, "download_notebook_output", new_callable=AsyncMock
        ) as mock_dl:
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)
        mock_dl.assert_not_called()

    def test_terminal_kaggle_403_falls_back_to_disk(self):
        dep_id = "dep-terminal-403"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="error", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        self._install_fake_sdk(_FakeKernelsClient(version=1, metadata_error=_FakeHTTPError(403)))

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)

    def test_terminal_kaggle_raises_falls_back_and_never_500s(self):
        """An unexpected failure from the Kaggle helper must not surface as 500."""
        dep_id = "dep-terminal-raise"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        with patch.object(
            self.orch.kaggle,
            "download_notebook_output",
            new_callable=AsyncMock,
            side_effect=RuntimeError("kaboom"),
        ):
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)

    def test_terminal_malformed_kaggle_notebook_falls_back(self):
        dep_id = "dep-terminal-malformed"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        self._install_fake_sdk(_FakeKernelsClient(version=1, notebook=b"<html>nope", log=RAW_LOG))

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)

    def test_terminal_unbounded_sdk_falls_back_to_disk(self):
        """A future SDK whose per-call session cannot be bounded fails closed."""
        dep_id = "dep-terminal-unbounded"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self._write_disk_notebook(dep_id, slug, SOURCE_NOTEBOOK)

        client = self._install_fake_sdk(
            _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG),
            http_client_factory=lambda: _UnboundedHttpClient(),
        )

        with self.assertLogs("Orchestrator.kaggle_auth", level="WARNING") as cm:
            res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), SOURCE_NOTEBOOK)
        # No unbounded request was attempted.
        self.assertEqual(client.get_kernel_calls, [])
        self.assertNotIn(TOKEN, "\n".join(cm.output))

    def test_terminal_log_unavailable_serves_notebook_with_note(self):
        dep_id = "dep-terminal-nolog"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)

        self._install_fake_sdk(
            _FakeKernelsClient(version=1, notebook=_executed_bytes(), log_error=RuntimeError("down"))
        )

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        parsed = res.json()
        self.assertEqual(parsed["cells"][0]["outputs"], EXECUTED_NOTEBOOK["cells"][0]["outputs"])
        diag = _diagnostic_cells(parsed)[0]
        self.assertEqual(diag["outputs"][0]["text"], NB_DIAGNOSTIC_LOG_UNAVAILABLE + "\n")

    def test_terminal_without_notebook_id_falls_back(self):
        dep_id = "dep-terminal-noid"
        self._deployment(dep_id, status="completed", notebook_id="")

        client = self._install_fake_sdk(
            _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        )

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), REGEN_NOTEBOOK)
        self.assertEqual(client.get_kernel_calls, [])

    def test_terminal_without_account_token_falls_back(self):
        dep_id = "dep-terminal-notoken"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self.orch.accounts["acc"].kaggle_api_token = ""

        client = self._install_fake_sdk(
            _FakeKernelsClient(version=1, notebook=_executed_bytes(), log=RAW_LOG)
        )

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), REGEN_NOTEBOOK)
        self.assertEqual(client.get_kernel_calls, [])

    def test_terminal_without_account_falls_back(self):
        dep_id = "dep-terminal-noaccount"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        self._deployment(dep_id, status="completed", notebook_id=slug)
        self.orch.accounts.pop("acc", None)

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(json.loads(res.content), REGEN_NOTEBOOK)

    def test_terminal_unavailable_everywhere_still_404s(self):
        dep_id = "dep-terminal-nowhere"
        slug = f"{NOTEBOOK_SLUG_PREFIX}{dep_id}"
        dep = self._deployment(dep_id, status="completed", notebook_id=slug)
        dep.workload_spec = None
        self.orch.generator = None

        self._install_fake_sdk(_FakeKernelsClient(version=1, metadata_error=_FakeHTTPError(404)))

        res = self.client.get(f"/api/deployments/{dep_id}/notebook", headers=self.headers)

        self.assertEqual(res.status_code, 404)
        self.assertEqual(
            res.json()["detail"], "Notebook file is not available for this deployment"
        )


if __name__ == "__main__":
    unittest.main()
