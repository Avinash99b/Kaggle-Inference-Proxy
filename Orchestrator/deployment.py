"""
deployment.py

Notebook generation and HuggingFace Hub model integration for Kaggle Inference Orchestrator:
- NotebookGenerator: Builds multi-cell Kaggle notebooks with embedded %%writefile magics.
- HuggingFaceService: Caches and lists model repository files from HuggingFace.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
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
    )
except (ImportError, ValueError):
    from config import (  # type: ignore
        DeploymentState,
        OrchestratorConfig,
    )

logger = logging.getLogger(__name__)


def _lines_with_newlines(text: str) -> List[str]:
    """
    Splits `text` into the nbformat-conventional cell `source` shape:
    a list of lines, each ending in '\n' except the final one.
    """
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


class NotebookGenerator:
    """Generates the multi-cell Kaggle inference notebook.

    Embeds the inference client (and optional subprocess runner) source
    directly into the notebook via `%%writefile` cell magics -- nothing
    is fetched from a URL at run time:
      cell 0: config / env-var setup
      cell 1: `%%writefile model_capabilities.py` (if present)
      cell 2: `%%writefile ssm_checkpoint_manager.py` (if present)
      cell 3: `%%writefile inference_runner_proc.py` (if present)
      cell 4: `%%writefile inference_server_kaggle.py` + worker source
      cell 5: `!python inference_server_kaggle.py`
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
        """Generate notebook with placeholders replaced."""

        if not self.worker_script_source:
            raise RuntimeError(
                "NotebookGenerator has no inference client source to embed; "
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

        notebook = {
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

        return notebook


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
