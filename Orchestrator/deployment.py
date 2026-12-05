"""
deployment.py

Workload generation, notebook templating, and HuggingFace Hub model integration for Kaggle Inference Orchestrator:
- BaseWorkloadLauncher: Abstract base class for workload notebook generators.
- ModelWorkloadLauncher: Generates the native llama-server worker notebook, embedding the four Proxy-Client sources via %%writefile cells.
- PythonScriptLauncher: Generates notebook wrapping custom Python scripts with environment, requirements, and execution management.
- NotebookWorkloadLauncher: Generates native Jupyter notebooks with injected setup, environment, dependencies, and optional keep-alive.
- NotebookGenerator: Unified router dispatching to the appropriate launcher based on workload type.
- HuggingFaceService: Caches and lists model repository files from HuggingFace.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import httpx
from fastapi import HTTPException

# Alias in sys.modules for dual-import compatibility
if __name__ == "deployment":
    sys.modules.setdefault("Orchestrator.deployment", sys.modules["deployment"])
elif __name__ == "Orchestrator.deployment":
    sys.modules.setdefault("deployment", sys.modules["Orchestrator.deployment"])

try:
    from Orchestrator.config import (
        DeploymentState,
        OrchestratorConfig,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        VALID_WORKLOAD_TYPES,
    )
    from Orchestrator.notebook_diagnostics import (
        NB_DIAGNOSTIC_CELL_ID,
        NB_DIAGNOSTIC_CELL_MARKER,
    )
except (ImportError, ValueError):
    from config import (  # type: ignore
        DeploymentState,
        OrchestratorConfig,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        VALID_WORKLOAD_TYPES,
    )
    from notebook_diagnostics import (  # type: ignore
        NB_DIAGNOSTIC_CELL_ID,
        NB_DIAGNOSTIC_CELL_MARKER,
    )

logger = logging.getLogger(__name__)

# The HuggingFace tree endpoint paginates large listings and advertises the
# continuation URL in the standard ``Link`` header; cap how many pages we will
# follow so a malformed/hostile header can never loop forever.
_HF_TREE_MAX_PAGES = 50
_HF_TREE_NEXT_LINK_RE = re.compile(r'<([^>]+)>\s*;\s*rel="next"')


def _hf_tree_next_link(link_header: Optional[str]) -> Optional[str]:
    """Extract the ``rel="next"`` URL from a HuggingFace tree ``Link`` header.

    Returns ``None`` when there is no continuation page.
    """
    if not link_header:
        return None
    for part in link_header.split(","):
        match = _HF_TREE_NEXT_LINK_RE.search(part)
        if match:
            return match.group(1)
    return None


def _lines_with_newlines(text: str) -> List[str]:
    """
    Splits `text` into the nbformat-conventional cell `source` shape:
    a list of lines, each ending in '\n' except the final one.
    """
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def _read_optional_source(path: Path) -> Optional[str]:
    """Read a worker source file if present, else return None (never raises)."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.warning(f"Could not read worker source {path}: {e}")
        return None


# --------------------------------------------------------------------------- #
# Idempotent managed-cell detection for notebook redeploys
# --------------------------------------------------------------------------- #
#
# NotebookWorkloadLauncher prepends an environment cell and (optionally) a
# requirements cell, and appends a keep-alive cell. Because clients may upload
# a previously *rendered/deployed* notebook (whose cells already contain these
# managed cells), regeneration must strip any pre-existing managed cells before
# merging fresh ones. Otherwise every redeploy duplicates them.
#
# The download-only execution-diagnostics cell (full raw Kaggle run log, see
# notebook_diagnostics.py) is managed too: a downloaded executed notebook may be
# re-uploaded/redeployed, and that cell is NOT executable and must never be
# carried into a fresh run.
#
# Managed cells are identified by their exact stable cell id (preferred) or by
# a reserved orchestrator source marker (legacy cells deployed before ids were
# stable). These markers are exact and specific; a generic user cell such as a
# plain ``!pip install ...`` is deliberately NOT treated as managed.

NB_INJECTED_ENV_CELL_ID = "nb-injected-env-cell"
NB_INJECTED_REQS_CELL_ID = "nb-injected-reqs-cell"
NB_INJECTED_KEEPALIVE_CELL_ID = "nb-injected-keepalive-cell"

NB_MANAGED_CELL_IDS = frozenset({
    NB_INJECTED_ENV_CELL_ID,
    NB_INJECTED_REQS_CELL_ID,
    NB_INJECTED_KEEPALIVE_CELL_ID,
    # The download-only execution-diagnostics cell (full raw run log). It is
    # appended to a downloaded executed notebook and must be stripped before a
    # redeploy so it is never executed or carried into a fresh run.
    NB_DIAGNOSTIC_CELL_ID,
})

NB_INJECTED_ENV_MARKER = "[orchestrator] Injected notebook environment with"
NB_INJECTED_REQS_MARKER = "[orchestrator] Injected notebook dependencies:"
NB_INJECTED_KEEPALIVE_MARKER = (
    "[orchestrator] Notebook execution finished. Entering keep-alive loop..."
)

NB_MANAGED_CELL_MARKERS = (
    NB_INJECTED_ENV_MARKER,
    NB_INJECTED_REQS_MARKER,
    NB_INJECTED_KEEPALIVE_MARKER,
    # Exact reserved marker of the download-only diagnostic cell (legacy form
    # without the stable id).
    NB_DIAGNOSTIC_CELL_MARKER,
)


def _cell_source_text(cell: Any) -> str:
    """Join a cell's ``source`` (str or list-of-lines) into a single string."""
    if not isinstance(cell, dict):
        return ""
    source = cell.get("source")
    if isinstance(source, str):
        return source
    if isinstance(source, (list, tuple)):
        return "".join(str(line) for line in source)
    return ""


def is_managed_notebook_cell(cell: Any) -> bool:
    """Return True when ``cell`` is an orchestrator-managed injection cell.

    A cell is managed iff its ``id`` is one of the exact stable managed ids, or
    its joined source contains one of the exact reserved orchestrator markers.
    Non-dict entries are never managed.
    """
    if not isinstance(cell, dict):
        return False
    if cell.get("id") in NB_MANAGED_CELL_IDS:
        return True
    source_text = _cell_source_text(cell)
    return any(marker in source_text for marker in NB_MANAGED_CELL_MARKERS)


def strip_managed_notebook_cells(cells: Any) -> List[Any]:
    """Remove pre-existing orchestrator-managed injection cells.

    Preserves every user cell unchanged and in order, including non-dict and
    otherwise malformed entries (never silently drops user data). Returns a new
    list; the input list is not mutated.
    """
    if not isinstance(cells, (list, tuple)):
        return []
    return [cell for cell in cells if not is_managed_notebook_cell(cell)]


def validate_script_source(script_source: str) -> str:
    """Validates python script source code syntax and formatting."""
    if not script_source or not isinstance(script_source, str) or not script_source.strip():
        raise HTTPException(
            status_code=400,
            detail="Python script source code is empty or missing."
        )
    try:
        ast.parse(script_source)
    except SyntaxError as e:
        logger.warning(f"Python script validation warning: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Python syntax error in provided script at line {e.lineno}: {e.msg}"
        )
    return script_source


def validate_notebook_json(raw_notebook: Union[dict, str]) -> dict:
    """Validates and standardizes a Jupyter notebook JSON structure."""
    if isinstance(raw_notebook, str):
        try:
            notebook_data = json.loads(raw_notebook)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid notebook JSON format: {e}"
            )
    elif isinstance(raw_notebook, dict):
        notebook_data = raw_notebook
    else:
        raise HTTPException(
            status_code=400,
            detail="Notebook specification must be a JSON string or dictionary."
        )

    if not isinstance(notebook_data, dict):
        raise HTTPException(status_code=400, detail="Notebook JSON root must be an object.")

    if "cells" not in notebook_data or not isinstance(notebook_data["cells"], list):
        raise HTTPException(status_code=400, detail="Notebook JSON must contain a 'cells' list.")

    notebook_data.setdefault("nbformat", 4)
    notebook_data.setdefault("nbformat_minor", 5)
    notebook_data.setdefault("metadata", {})

    return notebook_data


# --------------------------------------------------------------------------- #
# Workload Launchers
# --------------------------------------------------------------------------- #

class BaseWorkloadLauncher:
    """Abstract base class for workload notebook generators."""

    def generate(self, deployment: DeploymentState, config: OrchestratorConfig) -> dict:
        raise NotImplementedError("Subclasses must implement generate().")


class ModelWorkloadLauncher(BaseWorkloadLauncher):
    """
    Generates the multi-cell Kaggle inference notebook for LLM models.

    The worker now runs the native ``llama-server`` binary (no llama-cpp-python).
    Its four source files are embedded into the notebook via separate
    ``%%writefile`` cells, in dependency order:

      1. llama_server_binary.py    (binary download/verify/cache)
      2. llama_server_supervisor.py (process supervision)
      3. llama_server_client.py    (loopback HTTP/SSE client)
      4. inferece_client.py        (worker entrypoint; deployed compat name)

    The worker file is written as ``inference_server_kaggle.py`` and executed.
    """

    def __init__(
        self,
        worker_script_source: str,
        llama_server_binary_source: Optional[str] = None,
        llama_server_supervisor_source: Optional[str] = None,
        llama_server_client_source: Optional[str] = None,
    ):
        self.worker_script_source = worker_script_source
        # Explicit args win; otherwise fall back to the on-disk Proxy-Client
        # sources so a bare NotebookGenerator(worker_source) still deploys.
        _proxy_client_dir = Path(__file__).resolve().parent.parent / "Proxy-Client"
        self.llama_server_binary_source = (
            llama_server_binary_source
            if llama_server_binary_source is not None
            else _read_optional_source(_proxy_client_dir / "llama_server_binary.py")
        )
        self.llama_server_supervisor_source = (
            llama_server_supervisor_source
            if llama_server_supervisor_source is not None
            else _read_optional_source(_proxy_client_dir / "llama_server_supervisor.py")
        )
        self.llama_server_client_source = (
            llama_server_client_source
            if llama_server_client_source is not None
            else _read_optional_source(_proxy_client_dir / "llama_server_client.py")
        )

    def generate(
        self,
        deployment: DeploymentState,
        config: OrchestratorConfig,
    ) -> dict:
        """Generate model inference notebook with placeholders replaced."""
        if not self.worker_script_source:
            raise RuntimeError(
                "ModelWorkloadLauncher has no inference client source to embed; "
                "cannot generate a notebook without it."
            )

        deployment_config = deployment.config or {}
        enable_emb = bool(deployment_config.get("enable_embeddings"))
        enable_jev = bool(deployment_config.get("enable_jev"))
        # Native llama-server MTP is explicit-only. Emit "1" only when the
        # operator explicitly enables it; otherwise leave it unset so the
        # worker/config decide (worker maps true -> --spec-type draft-mtp).
        enable_mtp_env = ""
        if deployment_config.get("enable_mtp") is True:
            enable_mtp_env = "1"
        elif deployment_config.get("enable_mtp") is False:
            enable_mtp_env = "0"

        env_values = {
            "TARGET_MODEL_REPO": str(deployment.model_repo or ""),
            "FILE_NAME": str(deployment.model_file or ""),
            "MMPROJ_FILE": str(deployment.mmproj_file or ""),
            "PROXY_URL": str(config.proxy_url or ""),
            "WORKER_ID": str(deployment.worker_id or ""),
            "WORKER_SECRET": str(config.proxy_shared_secret or ""),
            "HUGGINGFACE_TOKEN": str(config.hf_token or ""),
            "ENABLE_EMBEDDINGS": "1" if enable_emb else "0",
            "ENABLE_JEV": "1" if enable_jev else "0",
            "ENABLE_MTP": enable_mtp_env,
            "LLAMA_SERVER_URL": str(getattr(config, "llama_server_binary_url", "") or ""),
            "LLAMA_SERVER_SHA256": str(getattr(config, "llama_server_binary_sha256", "") or ""),
        }
        # json.dumps provides safe quoting for every value (paths/tokens with
        # quotes, backslashes, unicode, etc.) so the generated cell is always
        # valid Python.
        env_literal = json.dumps(env_values, indent=2)
        config_cell_text = (
            "import os\n"
            f"worker_env = {env_literal}\n"
            "os.environ.update(worker_env)\n"
            "print('[worker] Applied environment: TARGET_MODEL_REPO=%s FILE_NAME=%s' % (\n"
            "    worker_env['TARGET_MODEL_REPO'], worker_env['FILE_NAME']))"
        )

        cells = [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "config-cell",
                "metadata": {},
                "outputs": [],
                "source": _lines_with_newlines(config_cell_text),
            },
        ]

        # Per-deployment inference_server_config.json override. Written with
        # json.dumps (safe quoting) and merged over the worker DEFAULT_CONFIG.
        if deployment.config:
            config_json = json.dumps(deployment.config, indent=2)
            config_write_text = (
                "import json\n"
                f"config_override = json.loads({json.dumps(config_json)})\n"
                "with open('inference_server_config.json', 'w') as f:\n"
                "    json.dump(config_override, f, indent=2)\n"
                "print('[worker] Wrote per-deployment inference_server_config.json override: ')\n"
                "print(json.dumps(config_override, indent=2))"
            )
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-config-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(config_write_text),
                }
            )

        # Embed the four llama-server worker sources in dependency order.
        source_cells = [
            ("write-llama-binary-cell", "llama_server_binary.py",
             self.llama_server_binary_source),
            ("write-llama-supervisor-cell", "llama_server_supervisor.py",
             self.llama_server_supervisor_source),
            ("write-llama-client-cell", "llama_server_client.py",
             self.llama_server_client_source),
        ]
        for cell_id, filename, source in source_cells:
            if source:
                cells.append(
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "id": cell_id,
                        "metadata": {},
                        "outputs": [],
                        "source": _lines_with_newlines(f"%%writefile {filename}\n{source}"),
                    }
                )

        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "write-worker-cell",
                "metadata": {},
                "outputs": [],
                "source": _lines_with_newlines(
                    f"%%writefile inference_server_kaggle.py\n{self.worker_script_source}"
                ),
            }
        )

        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "run-cell",
                "metadata": {},
                "outputs": [],
                "source": _lines_with_newlines("!python inference_server_kaggle.py"),
            }
        )

        enable_gpu = getattr(deployment, "enable_gpu", True)

        return {
            "cells": cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                    "version": "3.10.0",
                },
                "kaggle": {
                    "accelerator": "gpu" if enable_gpu else "none",
                    "dataSources": [],
                    "isInternetEnabled": True,
                    "language": "python",
                    "sourceType": "notebook",
                    "isGpuEnabled": bool(enable_gpu),
                },
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }


class PythonScriptLauncher(BaseWorkloadLauncher):
    """
    Generates a Kaggle notebook executing a generic Python script.
    Supports environment variables, requirements pip installation,
    script file writing, CLI arguments, and optional keep-alive.
    """

    def generate(
        self,
        deployment: DeploymentState,
        config: OrchestratorConfig,
    ) -> dict:
        spec = deployment.workload_spec or {}
        script_source = spec.get("script_source") or spec.get("script") or ""
        validate_script_source(script_source)

        entrypoint = spec.get("entrypoint") or "main.py"
        requirements = spec.get("requirements") or []
        env_vars = spec.get("env_vars") or {}
        args = spec.get("args") or []
        keep_alive = deployment.keep_alive or bool(spec.get("keep_alive", False))

        cells = []

        # Cell 0: Environment Setup
        env_dict = {
            "WORKER_ID": deployment.worker_id,
            "DEPLOYMENT_ID": deployment.deployment_id,
            "ORCHESTRATOR_URL": config.proxy_url,
        }
        if isinstance(env_vars, dict):
            for k, v in env_vars.items():
                if k and v is not None:
                    env_dict[str(k)] = str(v)

        env_code = (
            "import os\n"
            f"env_config = {json.dumps(env_dict, indent=2)}\n"
            "os.environ.update(env_config)\n"
            "print(f'[orchestrator] Initialized environment with {len(env_config)} variables.')"
        )
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "id": "script-env-cell",
            "metadata": {},
            "outputs": [],
            "source": _lines_with_newlines(env_code),
        })

        # Cell 1: Requirements Installation (if requested)
        if isinstance(requirements, list) and requirements:
            req_list = [str(r).strip() for r in requirements if str(r).strip()]
            if req_list:
                req_line = " ".join(f'"{r}"' for r in req_list)
                pip_code = (
                    f"!pip install -q --no-warn-conflicts {req_line}\n"
                    f"print('[orchestrator] Installed dependencies: {req_list}')"
                )
                cells.append({
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "script-reqs-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(pip_code),
                })

        # Cell 2: Write script source file
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "id": "script-write-cell",
            "metadata": {},
            "outputs": [],
            "source": _lines_with_newlines(
                f"%%writefile {entrypoint}\n{script_source}"
            ),
        })

        # Cell 3: Execute the script
        args_str = " ".join(f'"{a}"' for a in args) if isinstance(args, list) and args else ""
        cmd = f"!python {entrypoint} {args_str}".strip()
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "id": "script-run-cell",
            "metadata": {},
            "outputs": [],
            "source": _lines_with_newlines(cmd),
        })

        # Cell 4: Optional Keep-Alive loop
        if keep_alive:
            keepalive_code = (
                "import time\n"
                "print('[orchestrator] Script execution finished. Entering keep-alive loop...')\n"
                "try:\n"
                "    while True:\n"
                "        time.sleep(60)\n"
                "except KeyboardInterrupt:\n"
                "    print('[orchestrator] Keep-alive terminated.')"
            )
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "id": "script-keepalive-cell",
                "metadata": {},
                "outputs": [],
                "source": _lines_with_newlines(keepalive_code),
            })

        enable_gpu = getattr(deployment, "enable_gpu", True)

        return {
            "cells": cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                    "version": "3.10.0",
                },
                "kaggle": {
                    "accelerator": "gpu" if enable_gpu else "none",
                    "dataSources": [],
                    "isInternetEnabled": True,
                    "language": "python",
                    "sourceType": "notebook",
                    "isGpuEnabled": bool(enable_gpu),
                },
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }


class NotebookWorkloadLauncher(BaseWorkloadLauncher):
    """
    Generates a native Kaggle notebook from an uploaded Jupyter notebook (.ipynb).
    Preserves existing markdown and code cells while optionally injecting
    environment setup, dependency installation, and keep-alive handling.
    """

    def generate(
        self,
        deployment: DeploymentState,
        config: OrchestratorConfig,
    ) -> dict:
        spec = deployment.workload_spec or {}
        raw_notebook = spec.get("notebook_json") or spec.get("notebook") or {}
        notebook_data = validate_notebook_json(raw_notebook)

        requirements = spec.get("requirements") or []
        env_vars = spec.get("env_vars") or {}
        keep_alive = deployment.keep_alive or bool(spec.get("keep_alive", False))

        injected_prefix_cells = []

        # Setup Environment Variables
        env_dict = {
            "WORKER_ID": deployment.worker_id,
            "DEPLOYMENT_ID": deployment.deployment_id,
            "ORCHESTRATOR_URL": config.proxy_url,
        }
        if isinstance(env_vars, dict):
            for k, v in env_vars.items():
                if k and v is not None:
                    env_dict[str(k)] = str(v)

        env_code = (
            "import os\n"
            f"env_config = {json.dumps(env_dict, indent=2)}\n"
            "os.environ.update(env_config)\n"
            "print(f'[orchestrator] Injected notebook environment with {len(env_config)} variables.')"
        )
        injected_prefix_cells.append({
            "cell_type": "code",
            "execution_count": None,
            "id": "nb-injected-env-cell",
            "metadata": {},
            "outputs": [],
            "source": _lines_with_newlines(env_code),
        })

        # Install Dependencies if requested
        if isinstance(requirements, list) and requirements:
            req_list = [str(r).strip() for r in requirements if str(r).strip()]
            if req_list:
                req_line = " ".join(f'"{r}"' for r in req_list)
                pip_code = (
                    f"!pip install -q --no-warn-conflicts {req_line}\n"
                    f"print('[orchestrator] Injected notebook dependencies: {req_list}')"
                )
                injected_prefix_cells.append({
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "nb-injected-reqs-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(pip_code),
                })

        # Merge cells: prefix + original notebook cells. Strip any
        # previously-injected managed cells first so redeploys of an
        # already-rendered notebook stay idempotent (exactly one managed cell
        # of each kind). User cells are preserved unchanged and in order, and
        # the caller's notebook_data is never mutated.
        original_cells = strip_managed_notebook_cells(notebook_data.get("cells", []))
        merged_cells = injected_prefix_cells + original_cells

        # Append keep-alive cell if requested
        if keep_alive:
            keepalive_code = (
                "import time\n"
                "print('[orchestrator] Notebook execution finished. Entering keep-alive loop...')\n"
                "try:\n"
                "    while True:\n"
                "        time.sleep(60)\n"
                "except KeyboardInterrupt:\n"
                "    print('[orchestrator] Keep-alive terminated.')"
            )
            merged_cells.append({
                "cell_type": "code",
                "execution_count": None,
                "id": "nb-injected-keepalive-cell",
                "metadata": {},
                "outputs": [],
                "source": _lines_with_newlines(keepalive_code),
            })

        metadata = dict(notebook_data.get("metadata", {}))
        metadata.setdefault("kernelspec", {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        })
        metadata.setdefault("language_info", {
            "name": "python",
            "version": "3.10.0",
        })
        enable_gpu = getattr(deployment, "enable_gpu", True)
        metadata["kaggle"] = {
            "accelerator": "gpu" if enable_gpu else "none",
            "dataSources": [],
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
            "isGpuEnabled": bool(enable_gpu),
        }

        return {
            "cells": merged_cells,
            "metadata": metadata,
            "nbformat": notebook_data.get("nbformat", 4),
            "nbformat_minor": notebook_data.get("nbformat_minor", 5),
        }


# --------------------------------------------------------------------------- #
# Unified Notebook Generator (Router)
# --------------------------------------------------------------------------- #

class NotebookGenerator:
    """
    Unified router and notebook generator supporting Model, Python Script,
    and Jupyter Notebook workloads.
    """

    def __init__(
        self,
        worker_script_source: str,
        llama_server_binary_source: Optional[str] = None,
        llama_server_supervisor_source: Optional[str] = None,
        llama_server_client_source: Optional[str] = None,
    ):
        self.model_launcher = ModelWorkloadLauncher(
            worker_script_source=worker_script_source,
            llama_server_binary_source=llama_server_binary_source,
            llama_server_supervisor_source=llama_server_supervisor_source,
            llama_server_client_source=llama_server_client_source,
        )
        self.script_launcher = PythonScriptLauncher()
        self.notebook_launcher = NotebookWorkloadLauncher()

    @property
    def worker_script_source(self) -> str:
        return self.model_launcher.worker_script_source

    @property
    def llama_server_binary_source(self) -> Optional[str]:
        return self.model_launcher.llama_server_binary_source

    @property
    def llama_server_supervisor_source(self) -> Optional[str]:
        return self.model_launcher.llama_server_supervisor_source

    @property
    def llama_server_client_source(self) -> Optional[str]:
        return self.model_launcher.llama_server_client_source

    def generate(
        self,
        deployment: DeploymentState,
        config: OrchestratorConfig,
    ) -> dict:
        """Route to appropriate workload launcher based on deployment.workload_type."""
        workload_type = getattr(deployment, "workload_type", WORKLOAD_TYPE_MODEL)

        if workload_type == WORKLOAD_TYPE_SCRIPT:
            return self.script_launcher.generate(deployment, config)
        elif workload_type == WORKLOAD_TYPE_NOTEBOOK:
            return self.notebook_launcher.generate(deployment, config)
        else:
            return self.model_launcher.generate(deployment, config)


# --------------------------------------------------------------------------- #
# HuggingFace Hub Integration
# --------------------------------------------------------------------------- #

class HuggingFaceService:
    """HuggingFace Hub integration with bounded LRU caching and connection reuse."""

    def __init__(self, hf_token: Optional[str] = None, max_cache_size: int = 200):
        self.hf_token = hf_token
        self._cache: OrderedDict[str, tuple] = OrderedDict()
        self.cache_ttl = 3600
        self.max_cache_size = max_cache_size
        self._client: Optional[httpx.AsyncClient] = None

    def _prune_cache(self):
        now = time.time()
        expired = [k for k, (_, ts) in self._cache.items() if now - ts >= self.cache_ttl]
        for k in expired:
            self._cache.pop(k, None)
        while len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)

    async def _list_tree_entries(self, repo: str, headers: dict) -> List[dict]:
        """List every entry of ``repo`` recursively, following pagination.

        ``?recursive=true`` makes the tree endpoint return files nested inside
        subfolders (e.g. one directory per quantization) as full relative
        paths, so repos that group their GGUFs into folders are listed
        completely. Large listings are paginated; the ``rel="next"`` link is
        followed (bounded) so no file is dropped.
        """
        base = f"https://huggingface.co/api/models/{repo}/tree/main"
        next_url: Optional[str] = f"{base}?recursive=true"
        entries: List[dict] = []
        seen: set = set()
        while next_url and next_url not in seen and len(seen) < _HF_TREE_MAX_PAGES:
            seen.add(next_url)
            response = await self._client.get(next_url, headers=headers)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                entries.extend(item for item in data if isinstance(item, dict))
            elif isinstance(data, dict):
                # Legacy envelope: {"siblings": [{"rfilename": ...}]}
                entries.extend(
                    item for item in data.get("siblings", []) if isinstance(item, dict)
                )
            next_url = _hf_tree_next_link(response.headers.get("link"))
            if next_url and not next_url.startswith("http"):
                # Defensive: resolve a (hypothetical) relative continuation URL.
                next_url = "https://huggingface.co" + (
                    next_url if next_url.startswith("/") else "/" + next_url
                )
        return entries

    async def list_repo_files(self, repo: str) -> List[str]:
        """List GGUF files in HF repo, recursing into subfolders (cached).

        Files nested inside directories (e.g. ``UD-Q4_K_M/name.gguf``) are
        returned with their full repo-relative path, which is what the worker's
        ``FILE_NAME`` accepts and what ``hf_hub_download`` resolves.
        """
        if repo in self._cache:
            files, timestamp = self._cache[repo]
            if time.time() - timestamp < self.cache_ttl:
                self._cache.move_to_end(repo)
                return files
            else:
                self._cache.pop(repo, None)

        try:
            headers = {}
            if self.hf_token:
                headers["Authorization"] = f"Bearer {self.hf_token}"

            if self._client is None or self._client.is_closed:
                self._client = httpx.AsyncClient(timeout=30.0)

            entries = await self._list_tree_entries(repo, headers)
            files: List[str] = []
            seen_names: set = set()
            for item in entries:
                # Directories also carry a ``path``; only files with a .gguf
                # suffix are candidates.
                if item.get("type") == "directory":
                    continue
                name = item.get("path") or item.get("rfilename") or ""
                if not name or not name.lower().endswith(".gguf"):
                    continue
                if name in seen_names:
                    continue
                seen_names.add(name)
                files.append(name)

            self._cache[repo] = (files, time.time())
            self._prune_cache()
            return files

        except Exception as e:
            logger.error(f"Failed to list HF repo files for {repo}: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to list repo: {e}")

    async def close(self):
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
