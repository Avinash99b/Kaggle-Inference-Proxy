"""
deployment.py

Workload generation, notebook templating, and HuggingFace Hub model integration for Kaggle Inference Orchestrator:
- BaseWorkloadLauncher: Abstract base class for workload notebook generators.
- ModelWorkloadLauncher: Generates llama.cpp inference client notebook with embedded runner and checkpoint manager.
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
import sys
import time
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
except (ImportError, ValueError):
    from config import (  # type: ignore
        DeploymentState,
        OrchestratorConfig,
        WORKLOAD_TYPE_MODEL,
        WORKLOAD_TYPE_SCRIPT,
        WORKLOAD_TYPE_NOTEBOOK,
        VALID_WORKLOAD_TYPES,
    )

logger = logging.getLogger(__name__)


def _lines_with_newlines(text: str) -> List[str]:
    """
    Splits `text` into the nbformat-conventional cell `source` shape:
    a list of lines, each ending in '\n' except the final one.
    """
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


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
    Embeds the inference client (and optional subprocess runner) source
    directly into the notebook via `%%writefile` cell magics.
    """

    def __init__(
        self,
        worker_script_source: str,
        inference_subprocess_file_source: Optional[str] = None,
        ssm_manager_file_source: Optional[str] = None,
        model_capabilities_file_source: Optional[str] = None,
    ):
        self.worker_script_source = worker_script_source
        self.inference_subprocess_file_source = inference_subprocess_file_source

        _orchestrator_dir = Path(__file__).resolve().parent
        if ssm_manager_file_source is None:
            _default_ssm = _orchestrator_dir.parent / "Proxy-Client" / "ssm_checkpoint_manager.py"
            if _default_ssm.exists():
                try:
                    with open(_default_ssm, "r", encoding="utf-8") as f:
                        ssm_manager_file_source = f.read()
                except Exception:
                    pass
        self.ssm_manager_file_source = ssm_manager_file_source

        if model_capabilities_file_source is None:
            _default_caps = _orchestrator_dir.parent / "Proxy-Client" / "model_capabilities.py"
            if _default_caps.exists():
                try:
                    with open(_default_caps, "r", encoding="utf-8") as f:
                        model_capabilities_file_source = f.read()
                except Exception:
                    pass
        self.model_capabilities_file_source = model_capabilities_file_source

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

        enable_emb = "1" if (deployment.config and deployment.config.get("enable_embeddings")) else "0"
        gpu_cfg = (deployment.config or {}).get("gpu", {})
        force_cublas = "0" if (isinstance(gpu_cfg, dict) and gpu_cfg.get("force_cublas") is False) else "1"

        enable_mtp_env = ""
        if deployment.config:
            if deployment.config.get("enable_mtp") is False:
                enable_mtp_env = "0"
            elif deployment.config.get("enable_mtp") is True:
                enable_mtp_env = "1"

        config_cell_text = (
            "import os\n"
            f"TARGET_MODEL_REPO = \"{deployment.model_repo}\"\n"
            f"FILE_NAME = \"{deployment.model_file}\"\n"
            f"MMPROJ_FILE = \"{deployment.mmproj_file or ''}\"\n"
            f"PROXY_URL = \"{config.proxy_url}\"\n"
            f"WORKER_ID = \"{deployment.worker_id}\"\n"
            f"WORKER_SECRET = \"{config.proxy_shared_secret}\"\n"
            f"HF_TOKEN = \"{config.hf_token or ''}\"\n"
            f"ENABLE_EMBEDDINGS = \"{enable_emb}\"\n"
            f"GGML_CUDA_FORCE_CUBLAS = \"{force_cublas}\"\n"
            f"ENABLE_MTP = \"{enable_mtp_env}\"\n"
            "os.environ.update({\n"
            "    \"TARGET_MODEL_REPO\": TARGET_MODEL_REPO,\n"
            "    \"PROXY_URL\": PROXY_URL,\n"
            "    \"FILE_NAME\": FILE_NAME,\n"
            "    \"MMPROJ_FILE\": MMPROJ_FILE,\n"
            "    \"WORKER_ID\": WORKER_ID,\n"
            "    \"WORKER_SECRET\": WORKER_SECRET,\n"
            "    \"HUGGINGFACE_TOKEN\": HF_TOKEN,\n"
            "    \"ENABLE_EMBEDDINGS\": ENABLE_EMBEDDINGS,\n"
            "    \"GGML_CUDA_FORCE_CUBLAS\": GGML_CUDA_FORCE_CUBLAS,\n"
            "    \"ENABLE_MTP\": ENABLE_MTP,\n"
            "})"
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

        if deployment.config:
            config_json = json.dumps(deployment.config, indent=2)
            config_write_text = (
                "import json\n"
                f"config_override = json.loads({config_json!r})\n"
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

        if self.model_capabilities_file_source:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-model-capabilities-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(
                        f"%%writefile model_capabilities.py\n{self.model_capabilities_file_source}"
                    ),
                }
            )

        if self.ssm_manager_file_source:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-ssm-manager-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(
                        f"%%writefile ssm_checkpoint_manager.py\n{self.ssm_manager_file_source}"
                    ),
                }
            )

        if self.inference_subprocess_file_source:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "write-runner-cell",
                    "metadata": {},
                    "outputs": [],
                    "source": _lines_with_newlines(
                        f"%%writefile inference_runner_proc.py\n{self.inference_subprocess_file_source}"
                    ),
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
                    "accelerator": "gpu",
                    "dataSources": [],
                    "isInternetEnabled": True,
                    "language": "python",
                    "sourceType": "notebook",
                    "isGpuEnabled": True,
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
                    "accelerator": "gpu",
                    "dataSources": [],
                    "isInternetEnabled": True,
                    "language": "python",
                    "sourceType": "notebook",
                    "isGpuEnabled": True,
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

        # Merge cells: prefix + original notebook cells
        original_cells = list(notebook_data.get("cells", []))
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
        metadata["kaggle"] = {
            "accelerator": "gpu",
            "dataSources": [],
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
            "isGpuEnabled": True,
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
        inference_subprocess_file_source: Optional[str] = None,
        ssm_manager_file_source: Optional[str] = None,
        model_capabilities_file_source: Optional[str] = None,
    ):
        self.model_launcher = ModelWorkloadLauncher(
            worker_script_source=worker_script_source,
            inference_subprocess_file_source=inference_subprocess_file_source,
            ssm_manager_file_source=ssm_manager_file_source,
            model_capabilities_file_source=model_capabilities_file_source,
        )
        self.script_launcher = PythonScriptLauncher()
        self.notebook_launcher = NotebookWorkloadLauncher()

    @property
    def worker_script_source(self) -> str:
        return self.model_launcher.worker_script_source

    @property
    def inference_subprocess_file_source(self) -> Optional[str]:
        return self.model_launcher.inference_subprocess_file_source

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
    """HuggingFace Hub integration with caching."""

    def __init__(self, hf_token: Optional[str] = None):
        self.hf_token = hf_token
        self._cache: Dict[str, tuple] = {}
        self.cache_ttl = 3600

    async def list_repo_files(self, repo: str) -> List[str]:
        """List GGUF files in HF repo (cached)."""
        if repo in self._cache:
            files, timestamp = self._cache[repo]
            if time.time() - timestamp < self.cache_ttl:
                return files

        try:
            headers = {}
            if self.hf_token:
                headers["Authorization"] = f"Bearer {self.hf_token}"

            async with httpx.AsyncClient() as client:
                url = f"https://huggingface.co/api/models/{repo}/tree/main"
                response = await client.get(url, headers=headers, timeout=30)
                response.raise_for_status()

                data = response.json()
                files = [
                    item.get("path", "")
                    for item in data.get("siblings", [])
                    if item.get("path", "").endswith(".gguf")
                ]

                self._cache[repo] = (files, time.time())
                return files

        except Exception as e:
            logger.error(f"Failed to list HF repo files for {repo}: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to list repo: {e}")



class HuggingFaceService:
    """HuggingFace Hub integration with caching."""

    def __init__(self, hf_token: Optional[str] = None):
        self.hf_token = hf_token
        self._cache: Dict[str, tuple] = {}
        self.cache_ttl = 3600

    async def list_repo_files(self, repo: str) -> List[str]:
        """List GGUF files in HF repo (cached)."""
        if repo in self._cache:
            files, timestamp = self._cache[repo]
            if time.time() - timestamp < self.cache_ttl:
                return files

        try:
            headers = {}
            if self.hf_token:
                headers["Authorization"] = f"Bearer {self.hf_token}"

            async with httpx.AsyncClient() as client:
                url = f"https://huggingface.co/api/models/{repo}/tree/main"
                response = await client.get(url, headers=headers, timeout=30)
                response.raise_for_status()

                data = response.json()
                files = [
                    item.get("path", "")
                    for item in data.get("siblings", [])
                    if item.get("path", "").endswith(".gguf")
                ]

                self._cache[repo] = (files, time.time())
                return files

        except Exception as e:
            logger.error(f"Failed to list HF repo files for {repo}: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to list repo: {e}")
