"""
server.py

FastAPI application, REST routing, WebSocket handlers, and authentication middleware
for Kaggle Inference Orchestrator.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hmac
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security.utils import get_authorization_scheme_param
from fastapi.staticfiles import StaticFiles
import httpx

# Alias in sys.modules for dual-import compatibility
if __name__ == "server":
    sys.modules.setdefault("Orchestrator.server", sys.modules["server"])
elif __name__ == "Orchestrator.server":
    sys.modules.setdefault("server", sys.modules["Orchestrator.server"])

try:
    from Orchestrator.config import (
        WS_CLOSE_POLICY_VIOLATION,
        is_active_deployment_status,
        is_deployment_kill_protected,
        MAX_BULK_DELETE_COUNT,
    )
    from Orchestrator.worker_pool import Orchestrator
    from Orchestrator.accounts import account_to_safe_dict, mask_secret
except (ImportError, ValueError):
    from config import (  # type: ignore
        WS_CLOSE_POLICY_VIOLATION,
        is_active_deployment_status,
        is_deployment_kill_protected,
        MAX_BULK_DELETE_COUNT,
    )
    from worker_pool import Orchestrator  # type: ignore
    from accounts import account_to_safe_dict, mask_secret  # type: ignore

logger = logging.getLogger(__name__)

# Upper bound on ids accepted by a single POST /api/bulk-redeploy request. Each
# entry provisions a full new deployment, so it is bounded independently of the
# (cheaper) bulk-delete limit.
MAX_BULK_REDEPLOY_COUNT = 50

# Global orchestrator instance holder
_global_orchestrator: Optional[Orchestrator] = None


def get_orchestrator() -> Orchestrator:
    """Returns the current orchestrator instance."""
    global _global_orchestrator
    if _global_orchestrator is None:
        _global_orchestrator = Orchestrator()
    return _global_orchestrator


def set_orchestrator(orchestrator: Orchestrator) -> None:
    """Sets the current orchestrator instance."""
    global _global_orchestrator
    _global_orchestrator = orchestrator


###############################################################################
# Auth Helpers
###############################################################################

def _constant_time_eq(a: str, b: str) -> bool:
    """Constant-time string comparison to avoid timing side-channels."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def require_shared_secret(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    """
    FastAPI dependency enforcing shared secret authentication across /api/*
    and /dashboard endpoints. Supports Bearer token, Basic Auth, '?secret=' query param,
    and 'orch_secret' / 'proxy_secret' cookies.
    """
    orch = get_orchestrator()
    configured_secret = orch.config.orchestrator_api_shared_secret if orch.config else ""

    if not configured_secret:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")

    if authorization:
        scheme, credentials = get_authorization_scheme_param(authorization)
        if scheme.lower() == "bearer" and credentials:
            if _constant_time_eq(credentials, configured_secret):
                return
        elif scheme.lower() == "basic" and credentials:
            try:
                decoded = base64.b64decode(credentials).decode("utf-8")
                pass_part = decoded.split(":", 1)[-1] if ":" in decoded else decoded
                if _constant_time_eq(pass_part, configured_secret):
                    return
            except Exception:
                pass

    query_secret = request.query_params.get("secret") or request.query_params.get("token")
    if query_secret and _constant_time_eq(query_secret, configured_secret):
        return

    cookie_secret = request.cookies.get("orch_secret") or request.cookies.get("proxy_secret")
    if cookie_secret:
        unquoted = urllib.parse.unquote(cookie_secret)
        if _constant_time_eq(unquoted, configured_secret):
            return

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _websocket_secret_is_valid(websocket: WebSocket) -> bool:
    """Checks query param 'secret' or 'token' against configured secret."""
    orch = get_orchestrator()
    configured_secret = orch.config.orchestrator_api_shared_secret if orch.config else ""
    if not configured_secret:
        logger.error("_websocket_secret_is_valid: no orchestrator_api_shared_secret configured; denying connection.")
        return False

    provided = websocket.query_params.get("secret") or websocket.query_params.get("token")
    if not provided:
        return False

    return _constant_time_eq(provided, configured_secret)


###############################################################################
# Route Handlers
###############################################################################

async def list_accounts():
    """Return all accounts sorted by remaining quota (descending)."""
    orch = get_orchestrator()
    accounts_list = sorted(
        orch.accounts.values(),
        key=lambda a: a.gpu_quota_remaining_seconds,
        reverse=True
    )

    return {
        "accounts": [
            account_to_safe_dict(a, orchestrator=orch)
            for a in accounts_list
        ]
    }


async def refresh_all_accounts():
    """Refresh quotas for all accounts."""
    orch = get_orchestrator()
    results_map = await orch.refresh_quotas()
    orch.state.save(orch.accounts, orch.deployments)
    succeeded = [acc for acc, ok in results_map.items() if ok]
    failed = [acc for acc, ok in results_map.items() if not ok]
    logger.info(f"[REFRESH_COMPLETE] all_accounts succeeded={len(succeeded)} failed={len(failed)}")
    return {
        "status": "completed",
        "succeeded": succeeded,
        "failed": failed,
    }


async def refresh_account(account_id: str):
    """Refresh quota for a single account from live API / Redis."""
    orch = get_orchestrator()
    if account_id not in orch.accounts:
        raise HTTPException(status_code=404, detail="Account not found")

    account = orch.accounts[account_id]
    total, used, remaining, refresh_time = await orch.kaggle.refresh_quota(account)

    account.gpu_quota_total_seconds = total
    account.gpu_quota_used_seconds = used
    account.gpu_quota_remaining_seconds = remaining
    account.gpu_quota_refresh_time = refresh_time
    account.last_quota_update = time.time()

    logger.info(f"Updated quota for {account.username}: {remaining}s remaining")

    await orch.websocket.broadcast({
        "event": "quota_update",
        "account_id": account.username,
        "username": account.username,
        "gpu_quota_remaining_seconds": remaining,
        "gpu_quota_total_seconds": total,
        "gpu_quota_used_seconds": used,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    orch.state.save(orch.accounts, orch.deployments)
    logger.info(f"[REFRESH_COMPLETE] account={account_id} result=success remaining={remaining}s")

    return {
        "status": "success",
        "account_id": account.username,
        "username": account.username,
        "gpu_quota_remaining_seconds": remaining,
        "gpu_quota_total_seconds": total,
        "gpu_quota_used_seconds": used,
    }


def _list_deployments_response(orch: Any, page: int, page_size: int,
                               status_filter: Optional[str]) -> Dict[str, Any]:
    """Build the paginated, lightweight deployments payload.

    Split out from the FastAPI handler so it can be unit-tested without
    resolving Query() defaults.
    """
    # Clamp defensively (the route already validates, but direct callers may not).
    page = max(1, int(page or 1))
    page_size = max(1, min(int(page_size or 25), 100))

    # Counts per notebook_status are cheap (no serialization) and let the
    # dashboard keep its status-filter chips accurate even though it only
    # receives one lightweight page at a time. Computed before filtering.
    status_counts: Dict[str, int] = {}
    for d in orch.deployments.values():
        s = d.notebook_status or "unknown"
        status_counts[s] = status_counts.get(s, 0) + 1

    deployments = [
        d for d in orch.deployments.values()
        if not status_filter or (d.notebook_status or "") == status_filter
    ]
    # Newest SESSION first: an in-place restart advances started_at while the
    # original created_at remains history. Fall back only for an unknown start
    # (zero is valid), and break ties by id before slicing deterministic pages.
    deployments.sort(
        key=lambda d: (
            d.started_at if d.started_at is not None else d.created_at,
            d.deployment_id,
        ),
        reverse=True,
    )

    total = len(deployments)
    total_pages = max(1, math.ceil(total / page_size)) if total else 0
    start = (page - 1) * page_size
    page_items = deployments[start:start + page_size]

    return {
        "deployments": [_deployment_list_dict(d) for d in page_items],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "status_counts": status_counts,
    }


async def list_deployments(
    page: int = Query(1, ge=1, description="1-based page number"),
    page_size: int = Query(25, ge=1, le=100, description="Deployments per page (bounded)"),
    status_filter: Optional[str] = Query(
        None, alias="status",
        description="Only return deployments whose notebook_status matches (e.g. running).",
    ),
):
    """Return a page of lightweight deployment summaries, newest-first.

    Historical notebook deployments embed large ``workload_spec`` payloads
    (entire notebooks/source). This endpoint deliberately omits
    ``workload_spec`` so the dashboard's 5s poll stays small; full detail is
    available from ``GET /api/deployments/{id}`` (used lazily before redeploy).
    Pagination metadata is returned so the UI can page deterministically.
    """
    return _list_deployments_response(get_orchestrator(), page, page_size, status_filter)


def _deployment_detail_dict(d: Any) -> Dict[str, Any]:
    """Serialize a deployment including heavyweight detail fields."""
    data = _deployment_list_dict(d)
    data["workload_spec"] = getattr(d, "workload_spec", None)
    return data


def _deployment_list_dict(d: Any) -> Dict[str, Any]:
    """Serialize a deployment without heavyweight detail-only fields.

    Includes enough fields for the dashboard's cards, actions and redeploy
    prefill; ``workload_spec`` (entire notebook/source) is intentionally
    excluded and fetched lazily from the detail endpoint.
    """
    meta = _honest_deployment_metadata(d)
    return {
        "deployment_id": d.deployment_id,
        "account_id": d.account_id,
        "model_name": meta["model_name"],
        "model_repo": meta["model_repo"],
        "model_file": meta["model_file"],
        "mmproj_file": d.mmproj_file,
        "notebook_id": d.notebook_id,
        "notebook_url": d.notebook_url,
        "notebook_status": d.notebook_status,
        "worker_id": d.worker_id,
        "created_at": d.created_at,
        "started_at": d.started_at,
        "last_status_check": d.last_status_check,
        "error_message": d.error_message,
        "quota_reserved_seconds": d.quota_reserved_seconds,
        "kill_locked": d.kill_locked,
        "config": d.config,
        "workload_type": getattr(d, "workload_type", "model"),
        "enable_gpu": getattr(d, "enable_gpu", True),
        "keep_alive": getattr(d, "keep_alive", False),
        "is_persistent": getattr(d, "is_persistent", False),
        "is_public": getattr(d, "is_public", True),
        "rotation_status": getattr(d, "rotation_status", "none"),
        "rotation_target_id": getattr(d, "rotation_target_id", None),
        "rotation_strategy": getattr(d, "rotation_strategy", "drain"),
        "rotation_threshold_minutes": getattr(d, "rotation_threshold_minutes", 45.0),
        "last_rotation_result": getattr(d, "last_rotation_result", None),
        # Explicit signal that this record was reconstructed from Kaggle alone
        # (no workload spec); the UI renders it instead of "unknown / unknown".
        "recovered_from_kaggle": meta["recovered_from_kaggle"],
        # Persistent auto-restart state (never-stay-down watchdog).
        "user_stopped": getattr(d, "user_stopped", False),
        "auto_restart_count": getattr(d, "auto_restart_count", 0),
        "auto_restart_last_at": getattr(d, "auto_restart_last_at", None),
        "auto_restart_next_at": getattr(d, "auto_restart_next_at", None),
        "auto_restart_failures": getattr(d, "auto_restart_failures", 0),
        "auto_restart_last_error": getattr(d, "auto_restart_last_error", None),
    }


def _honest_deployment_metadata(d: Any) -> Dict[str, Any]:
    """Normalize a deployment's identity so the API/UI never renders the legacy
    ``unknown`` placeholder, and surface the explicit recovered signal.

    A record reconstructed from Kaggle alone carries no workload spec. Rather
    than fabricating ``model_name/model_repo/model_file = "unknown"`` it is
    flagged ``recovered_from_kaggle`` with empty repo/file and a display name
    derived from the deployment id. Legacy records already persisted with
    ``"unknown"`` metadata are normalized here too, so no data migration is
    required. Genuinely missing upstream data stays explicit (empty + flag)
    instead of being silently presented as a normal deployment.
    """

    def _clean(value: Any) -> str:
        text = (value or "").strip()
        return "" if text.lower() == "unknown" else text

    model_name = _clean(getattr(d, "model_name", ""))
    model_repo = _clean(getattr(d, "model_repo", ""))
    model_file = _clean(getattr(d, "model_file", ""))
    workload_type = getattr(d, "workload_type", "model") or "model"
    workload_spec = getattr(d, "workload_spec", None)
    recovered = bool(getattr(d, "recovered_from_kaggle", False))
    if (
        not recovered
        and workload_type == "model"
        and not model_repo
        and not model_file
        and not workload_spec
    ):
        # A model deployment with no repo/file spec cannot be redeployed; treat
        # it as recovered/missing-metadata rather than as a normal deployment.
        recovered = True
    if recovered and not model_name:
        model_name = getattr(d, "deployment_id", "") or ""
    return {
        "model_name": model_name,
        "model_repo": model_repo,
        "model_file": model_file,
        "recovered_from_kaggle": recovered,
    }


async def get_deployment(deployment_id: str):
    """Get single deployment with full detail (including workload_spec)."""
    orch = get_orchestrator()
    if deployment_id not in orch.deployments:
        raise HTTPException(status_code=404, detail="Deployment not found")

    return _deployment_detail_dict(orch.deployments[deployment_id])


async def toggle_deployment_lock(deployment_id: str):
    """Toggle worker kill lock for a deployment."""
    orch = get_orchestrator()
    if deployment_id not in orch.deployments:
        raise HTTPException(status_code=404, detail="Deployment not found")

    deployment = orch.deployments[deployment_id]
    deployment.kill_locked = not deployment.kill_locked
    orch._dirty = True
    orch.save_state()

    await orch.websocket.broadcast({
        "event": "deployment_lock_changed",
        "deployment_id": deployment_id,
        "kill_locked": deployment.kill_locked,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    return {
        "deployment_id": deployment_id,
        "kill_locked": deployment.kill_locked,
    }


async def get_settings():
    """Get orchestrator settings."""
    orch = get_orchestrator()
    return {
        "scheduled_auto_kill_enabled": orch.scheduled_auto_kill_enabled,
        "scheduled_auto_kill_time": orch.scheduled_auto_kill_time,
        "timezone": "Asia/Kolkata (IST)",
    }


async def update_settings(body: dict):
    """Update orchestrator settings."""
    orch = get_orchestrator()
    if "scheduled_auto_kill_enabled" in body:
        orch.scheduled_auto_kill_enabled = bool(body["scheduled_auto_kill_enabled"])
    if "scheduled_auto_kill_time" in body:
        time_str = str(body["scheduled_auto_kill_time"]).strip()
        try:
            parts = time_str.split(":")
            if len(parts) == 2 and 0 <= int(parts[0]) <= 23 and 0 <= int(parts[1]) <= 59:
                orch.scheduled_auto_kill_time = f"{int(parts[0]):02d}:{int(parts[1]):02d}"
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid time format. Expected HH:MM")

    orch.save_state()
    return {
        "scheduled_auto_kill_enabled": orch.scheduled_auto_kill_enabled,
        "scheduled_auto_kill_time": orch.scheduled_auto_kill_time,
        "timezone": "Asia/Kolkata (IST)",
    }


async def get_orchestrator_settings():
    """Get full orchestrator runtime settings."""
    orch = get_orchestrator()
    return orch.get_runtime_settings_dict()


async def update_orchestrator_settings(body: dict):
    """Update and hot-reload orchestrator runtime settings."""
    orch = get_orchestrator()
    return await orch.update_runtime_settings(body)


async def get_orchestrator_accounts():
    """List all accounts with masked secrets."""
    orch = get_orchestrator()
    return {
        "accounts": [account_to_safe_dict(a, orchestrator=orch) for a in orch.accounts.values()]
    }


async def create_orchestrator_account(body: dict):
    """Create a new account in orchestrator and persist to Redis."""
    orch = get_orchestrator()
    acc = await orch.add_account(body)
    return {
        "status": "created",
        "account": account_to_safe_dict(acc, orchestrator=orch),
    }


async def update_orchestrator_account(account_id: str, body: dict):
    """Update existing account credentials or status in orchestrator and Redis."""
    orch = get_orchestrator()
    acc = await orch.update_account(account_id, body)
    return {
        "status": "updated",
        "account": account_to_safe_dict(acc, orchestrator=orch),
    }


async def delete_orchestrator_account(account_id: str):
    """Delete an account from orchestrator and Redis."""
    orch = get_orchestrator()
    await orch.delete_account(account_id)
    return {
        "status": "deleted",
        "account_id": account_id,
    }


@asynccontextmanager
async def _proxy_http_client(orch: Any, timeout: float = 5.0):
    """Yields a shared keep-alive httpx client when available, or a scoped client."""
    client = getattr(orch, "http_client", None)
    if client is not None and not getattr(client, "is_closed", False):
        yield client
    else:
        async with httpx.AsyncClient(timeout=timeout) as scoped_client:
            yield scoped_client


async def get_proxy_settings():
    """Get proxy server runtime settings (via proxy server or fallback)."""
    orch = get_orchestrator()
    secret = orch.config.proxy_shared_secret if orch.config else ""
    headers = {"Authorization": f"Bearer {secret}"} if secret else {}
    proxy_base = (orch.config.proxy_url if orch.config else "http://127.0.0.1:8000").rstrip("/")

    for candidate_url in [f"{proxy_base}/api/settings", "http://127.0.0.1:8000/api/settings"]:
        try:
            async with _proxy_http_client(orch, timeout=3.0) as client:
                res = await client.get(candidate_url, headers=headers)
                if res.status_code == 200:
                    return res.json()
                logger.debug(
                    "get_proxy_settings: %s returned HTTP %s; trying next source.",
                    candidate_url, res.status_code,
                )
        except Exception as e:
            logger.debug("get_proxy_settings: request to %s failed: %s", candidate_url, e)

    for local_path in ["proxy_settings.json", "Proxy-Server/proxy_settings.json", "/app/proxy_settings.json"]:
        if os.path.exists(local_path):
            try:
                with open(local_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.debug("get_proxy_settings: failed to read %s: %s", local_path, e)

    return {
        "client_api_keys": [],
        "request_timeout_seconds": 300,
        "max_queue_size_per_worker": 100,
        "worker_offline_after_seconds": 90,
        "_bootstrap": {
            "proxy_url": proxy_base,
            "connected": False,
        }
    }


async def update_proxy_settings(body: dict):
    """Update proxy server runtime settings."""
    orch = get_orchestrator()
    secret = orch.config.proxy_shared_secret if orch.config else ""
    headers = {"Authorization": f"Bearer {secret}", "Content-Type": "application/json"} if secret else {"Content-Type": "application/json"}
    proxy_base = (orch.config.proxy_url if orch.config else "http://127.0.0.1:8000").rstrip("/")

    for candidate_url in [f"{proxy_base}/api/settings", "http://127.0.0.1:8000/api/settings"]:
        try:
            async with _proxy_http_client(orch, timeout=5.0) as client:
                res = await client.put(candidate_url, headers=headers, json=body)
                if res.status_code == 200:
                    return res.json()
                logger.debug(
                    "update_proxy_settings: %s returned HTTP %s; trying next source.",
                    candidate_url, res.status_code,
                )
        except Exception as e:
            logger.debug("update_proxy_settings: request to %s failed: %s", candidate_url, e)

    # Local fallback
    saved = False
    for local_path in ["proxy_settings.json", "Proxy-Server/proxy_settings.json", "/app/proxy_settings.json"]:
        p = Path(local_path)
        if p.parent.exists():
            try:
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(body, f, indent=2)
                saved = True
                break
            except Exception as e:
                logger.debug("update_proxy_settings: failed to write %s: %s", local_path, e)
    if saved:
        return {"status": "saved_locally", "settings": body, "warning": "Proxy server was unreachable; saved locally."}

    raise HTTPException(status_code=502, detail="Failed to connect to proxy server to update settings.")


def _log_deploy_failure(endpoint: str, body: dict, exc: HTTPException) -> None:
    """Logs a deploy/bulk-deploy rejection reason without echoing request secrets.

    Expected client rejections (4xx) are INFO; server/unexpected faults (5xx)
    are WARNING. Only the account id + reason are logged, never the payload.
    """
    account_id = body.get("account_id") if isinstance(body, dict) else None
    detail = getattr(exc, "detail", None)
    message = f"{endpoint} rejected (HTTP {exc.status_code}"
    if account_id:
        message += f", account={account_id}"
    message += f"): {detail}"
    if exc.status_code >= 500:
        logger.warning(message)
    else:
        logger.info(message)


async def deploy(body: dict):
    """Create new deployment (Model, Script, or Notebook)."""
    orch = get_orchestrator()
    try:
        account_id = body.get("account_id")
        if not account_id:
            raise HTTPException(
                status_code=400,
                detail="Missing required field: account_id"
            )

        workload_type = body.get("workload_type") or "model"
        workload_spec = body.get("workload_spec")
        model_repo = body.get("model_repo")
        model_file = body.get("model_file")
        mmproj_file = body.get("mmproj_file") or (body.get("config", {}) or {}).get("mmproj_file")
        model_name = body.get("model_name")
        deploy_config = body.get("config")
        enable_gpu = bool(body.get("enable_gpu", True)) if body.get("enable_gpu") is not None else True
        keep_alive = bool(body.get("keep_alive", False))
        is_persistent = bool(body.get("is_persistent", False))
        is_public = body.get("is_public")
        if is_public is not None:
            is_public = bool(is_public)
        else:
            is_public = getattr(orch.runtime_settings, "default_deployment_is_public", True)
        rotation_strategy = body.get("rotation_strategy") or "drain"
        rotation_threshold_minutes = float(body.get("rotation_threshold_minutes") or 45.0)

        if workload_type == "model":
            if workload_spec and isinstance(workload_spec, dict):
                model_repo = model_repo or workload_spec.get("model_repo")
                model_file = model_file or workload_spec.get("model_file")
                model_name = model_name or workload_spec.get("model_name") or model_file or "default-model"
                mmproj_file = mmproj_file or workload_spec.get("mmproj_file")
                deploy_config = deploy_config or workload_spec.get("config")

            if not all([model_repo, model_file, model_name]):
                raise HTTPException(
                    status_code=400,
                    detail="Missing required fields for model deployment: account_id, model_repo, model_file, model_name"
                )

        if deploy_config is not None and not isinstance(deploy_config, dict):
            raise HTTPException(
                status_code=400,
                detail="'config' must be a JSON object of worker/llama.cpp settings."
            )

        deployment = await orch.create_deployment(
            account_id=account_id,
            workload_type=workload_type,
            workload_spec=workload_spec,
            model_repo=model_repo,
            model_file=model_file,
            model_name=model_name,
            config=deploy_config,
            mmproj_file=mmproj_file,
            enable_gpu=enable_gpu,
            keep_alive=keep_alive,
            is_persistent=is_persistent,
            is_public=is_public,
            rotation_strategy=rotation_strategy,
            rotation_threshold_minutes=rotation_threshold_minutes,
        )

        return {
            "deployment_id": deployment.deployment_id,
            "account_id": deployment.account_id,
            "notebook_url": deployment.notebook_url,
            "status": deployment.notebook_status,
            "worker_id": deployment.worker_id,
            "workload_type": deployment.workload_type,
            "enable_gpu": deployment.enable_gpu,
            "is_persistent": deployment.is_persistent,
            "is_public": getattr(deployment, "is_public", True),
        }

    except HTTPException as e:
        # Log the rejection reason so a failed deploy is not silent: expected
        # client errors (4xx) are INFO, server/unexpected (5xx) are WARNING.
        _log_deploy_failure("deploy", body, e)
        raise
    except Exception as e:
        logger.error(f"Deploy endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def undeploy(deployment_id: str):
    """Stop deployment (retains the completed history record until retention).

    This is the UI Stop action. For a *persistent* deployment it is the only
    stop that suppresses the auto-restart watchdog: the record stays marked
    ``user_stopped`` and is left down until it is explicitly restarted or
    deleted.
    """
    orch = get_orchestrator()
    await orch.stop_deployment(deployment_id)
    return {"status": "stopped"}


async def restart_deployment(deployment_id: str):
    """Restart a deployment's Kaggle kernel in place (same id/worker/account).

    Works for a terminal deployment AND for one that is currently running: for a
    live session the existing Kaggle session is stopped first, then the SAME
    kernel slug is re-pushed, so the new run is a brand-new session and the
    session limit window (12h) starts over. The deployment id, worker id and
    account are preserved.

    Also clears a latched user Stop, so this is how a stopped persistent
    deployment is brought back up explicitly.

    Errors: 400 when the deployment has no rebuildable workload definition or
    the llama-server binary pin is missing, 404 when the deployment is unknown,
    409 when a restart is already in progress for it, and 502 when a required
    upstream operation failed (the running Kaggle session could not be stopped,
    or the kernel could not be re-pushed).
    """
    orch = get_orchestrator()
    deployment = await orch.restart_deployment(deployment_id, clear_user_stop=True)
    return {
        "status": "restarted",
        "deployment_id": deployment.deployment_id,
        "account_id": deployment.account_id,
        "notebook_url": deployment.notebook_url,
        "worker_id": deployment.worker_id,
    }


async def delete_deployment(deployment_id: str):
    """Explicitly delete a deployment: remove it from memory and delete the
    underlying Kaggle notebook.

    Only removes the record after attempting the notebook delete; if the
    notebook still exists, reconciliation will rediscover it (no permanent
    blacklist).
    """
    orch = get_orchestrator()
    await orch.purge_deployment(deployment_id)
    return {"status": "deleted", "deployment_id": deployment_id}


async def refresh_status(deployment_id: str):
    """Force status refresh."""
    orch = get_orchestrator()
    await orch.refresh_deployment(deployment_id)
    return {"status": "refreshed"}


async def download_deployment_notebook(deployment_id: str):
    """Download the .ipynb notebook for a deployment.

    For a *terminal* deployment (completed/errored/stopped/cancelled) the
    authentic *executed* notebook is fetched from Kaggle — every original cell
    and its execution outputs preserved, plus one appended diagnostic cell with
    the complete raw Kaggle run log — so the user can see exactly what the run
    produced. If that executed notebook cannot be retrieved, the endpoint falls
    back (best-effort) to the notebook written to disk during the Kaggle upload,
    then a fresh regeneration (the current deployed form), then the raw
    workload_spec notebook as a last-resort recovery.
    """
    orch = get_orchestrator()
    if deployment_id not in orch.deployments:
        raise HTTPException(status_code=404, detail="Deployment not found")

    deployment = orch.deployments[deployment_id]
    filename, payload = await orch.get_notebook_download_async(deployment)
    # filename is already sanitized to safe filename characters; quote() adds
    # defense-in-depth for the header value.
    disposition = f'attachment; filename="{urllib.parse.quote(filename)}"'
    return Response(
        content=payload,
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": disposition},
    )


async def bulk_deploy(body: dict):
    """Accept a bulk-deployment request and launch it asynchronously.

    Returns 202 immediately with the public job object; the caller polls
    GET /api/bulk-deployments/{job_id} for progress.
    """
    orch = get_orchestrator()
    try:
        job = orch.create_bulk_deployment_job(body)
    except HTTPException as e:
        # Validation / expected client errors pass through unchanged, but log
        # the reason so a rejected bulk request is not silent.
        _log_deploy_failure("bulk-deploy", body, e)
        raise
    except Exception as e:
        # An unexpected (non-HTTPException) error here is a programming fault,
        # not a bad request: surface it as a 500 rather than masking it as 400.
        logger.exception(f"Unexpected bulk deploy scheduling error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Internal error preparing bulk deployment job.",
        )

    task = asyncio.create_task(orch.run_bulk_deployment_job(job["job_id"]))
    orch.background_tasks.append(task)
    # Drop the task from the registry once it completes so the list does not
    # grow unbounded across many bulk jobs. The callback itself must never
    # raise (and must not swallow a task exception unnoticed).
    task.add_done_callback(
        lambda t: _retire_background_task(orch, t)
    )
    return JSONResponse(status_code=202, content=job)


def _retire_background_task(orch: Orchestrator, task: asyncio.Task) -> None:
    """Remove a completed task from ``orch.background_tasks``.

    Runs as an asyncio done-callback: never raises, and consumes the task's
    exception (logging it) so it is not reported as "never retrieved".
    """
    try:
        if task in orch.background_tasks:
            orch.background_tasks.remove(task)
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(f"Failed to retire completed background task: {e}")

    try:
        # Cancellation is expected during shutdown; anything else is surfaced.
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error(f"Background task {task.get_name()} raised: {exc}")
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(f"Failed to inspect completed background task: {e}")


async def get_bulk_deployment_job(job_id: str):
    """Return the current state of a bulk deployment job."""
    orch = get_orchestrator()
    job = orch.get_deployment_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


async def bulk_delete(body: dict):
    """Delete multiple deployments, reporting per-id outcomes."""
    orch = get_orchestrator()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    deployment_ids = body.get("deployment_ids")
    if not isinstance(deployment_ids, list) or not deployment_ids:
        raise HTTPException(
            status_code=400,
            detail="'deployment_ids' must be a non-empty list.",
        )
    if len(deployment_ids) > MAX_BULK_DELETE_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"'deployment_ids' must contain at most {MAX_BULK_DELETE_COUNT} ids.",
        )

    return await orch.bulk_delete_deployments(list(deployment_ids))


async def bulk_redeploy(body: dict):
    """Redeploy multiple existing deployments as brand-new deployments.

    For each id a new deployment is created, copying the original's workload
    settings. ``overrides`` may replace the notebook/script source (the UI lets
    the user upload a ``.ipynb`` or ``.py``); it is validated strictly so a
    malformed option is a clean 400 rather than a 500. Per-id outcomes are
    reported in ``results`` and a failure for one id never aborts the batch.
    """
    orch = get_orchestrator()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    deployment_ids = body.get("deployment_ids")
    if not isinstance(deployment_ids, list) or not deployment_ids:
        raise HTTPException(
            status_code=400,
            detail="'deployment_ids' must be a non-empty list.",
        )
    if len(deployment_ids) > MAX_BULK_REDEPLOY_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"'deployment_ids' must contain at most {MAX_BULK_REDEPLOY_COUNT} ids.",
        )
    if any(not isinstance(dep_id, str) for dep_id in deployment_ids):
        raise HTTPException(
            status_code=400,
            detail="'deployment_ids' must be a list of strings.",
        )

    overrides = body.get("overrides")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise HTTPException(status_code=400, detail="'overrides' must be a JSON object.")
        if overrides.get("notebook_json") is not None and not isinstance(overrides["notebook_json"], dict):
            raise HTTPException(
                status_code=400, detail="'overrides.notebook_json' must be a JSON object."
            )
        for key in ("notebook_filename", "script_source", "script_entrypoint"):
            value = overrides.get(key)
            if value is not None and not isinstance(value, str):
                raise HTTPException(
                    status_code=400, detail=f"'overrides.{key}' must be a string."
                )

    return await orch.bulk_redeploy_deployments(list(deployment_ids), overrides)


async def list_model_files(repo: str):
    """List GGUF files in HuggingFace repo."""
    orch = get_orchestrator()
    try:
        files = await orch.hf.list_repo_files(repo)
        return {"repo": repo, "files": files}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list model files: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def health():
    """Orchestrator health status."""
    orch = get_orchestrator()
    deployments_running = sum(
        1 for d in orch.deployments.values()
        if d.notebook_status == "running"
    )
    deployments_idle = sum(
        1 for d in orch.deployments.values()
        if d.notebook_status == "idle"
    )

    return {
        "status": "ok",
        "accounts_online": len(orch.accounts),
        "deployments_running": deployments_running,
        "deployments_idle": deployments_idle,
        "total_deployments": len(orch.deployments),
    }


async def dashboard_json():
    """Dashboard endpoint - returns deployment status JSON."""
    orch = get_orchestrator()
    accounts_data = [account_to_safe_dict(a, orchestrator=orch) for a in orch.accounts.values()]

    deployments_data = []
    for d in orch.deployments.values():
        deployments_data.append(_deployment_list_dict(d))

    return {
        "accounts": accounts_data,
        "deployments": deployments_data,
        "summary": {
            "total_accounts": len(orch.accounts),
            "total_deployments": len(orch.deployments),
            "running_deployments": sum(1 for d in orch.deployments.values() if d.notebook_status == "running"),
            "idle_deployments": sum(1 for d in orch.deployments.values() if d.notebook_status == "idle"),
        }
    }


async def get_proxy_logs():
    """Get proxy request logs (latest 30) without hammering the proxy.

    The dashboard's proxy tab polls this path every few seconds. The
    orchestrator and proxy are co-located, so the canonical source is the
    proxy's in-process cache. Query the local proxy first; only if it is
    unreachable fall back to a bounded, mtime-cached, off-thread read of the
    shared log file (never parse an unbounded file synchronously on the event
    loop on every poll).
    """
    orch = get_orchestrator()
    secret = orch.config.proxy_shared_secret if orch.config else ""
    headers = {"Authorization": f"Bearer {secret}"} if secret else {}

    # Preferred path: ask the proxy, which serves from its own bounded cache.
    try:
        async with _proxy_http_client(orch, timeout=2.0) as client:
            res = await client.get("http://127.0.0.1:8000/api/proxy-logs", headers=headers)
            if res.status_code == 200:
                data = res.json()
                if isinstance(data, dict) and isinstance(data.get("logs"), list):
                    return {"logs": data["logs"][:30]}
    except Exception as e:
        logger.warning(f"Failed to fetch logs from proxy server: {e}")

    # Fallback: bounded, mtime-cached read performed off the event loop.
    log_file = os.environ.get("PROXY_LOGS_FILE", "/app/proxy_request_logs.json")
    if not os.path.exists(log_file) and os.path.exists("proxy_request_logs.json"):
        log_file = "proxy_request_logs.json"

    if os.path.exists(log_file):
        try:
            return {"logs": await asyncio.to_thread(_read_proxy_logs_file, log_file)}
        except Exception as e:
            logger.warning(f"Failed to read proxy log file '{log_file}': {e}")

    return {"logs": []}


# Cache of the parsed proxy log file for the orchestrator's fallback path,
# keyed by absolute path -> ((mtime_ns, size), parsed_data). Guarded by a lock
# because a concurrent fallback read could otherwise observe partial state.
_ORCH_PROXY_LOGS_CACHE: Dict[str, Tuple[Tuple[int, int], Any]] = {}
_ORCH_PROXY_LOGS_LOCK = threading.Lock()


def _parse_log_file_text(text: str) -> List[dict]:
    """Parse a proxy log file into a flat list of entry dicts.

    Handles the current append-only JSON Lines (JSONL) format, a legacy
    whole-document JSON array, and a legacy dict-of-lists ``{model: [...]}``.
    """
    stripped = text.lstrip()
    if not stripped:
        return []
    if stripped[0] in "[{":
        try:
            data = json.loads(text)
        except Exception:
            data = None
        if isinstance(data, list):
            return [e for e in data if isinstance(e, dict)]
        if isinstance(data, dict):
            # A single JSONL entry is one object; a legacy dict-of-lists maps
            # model -> list. Distinguish by presence of entry-shaped keys.
            hint = {"timestamp", "timestamp_ms", "endpoint", "status_code"}
            if hint & set(data.keys()):
                return [data]
            entries: List[dict] = []
            for model_entries in data.values():
                if isinstance(model_entries, list):
                    entries.extend(e for e in model_entries if isinstance(e, dict))
            return entries
    # JSON Lines: one JSON object per line.
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def _read_proxy_logs_file(log_file: str) -> List[dict]:
    """Read + parse the shared proxy log file, returning the latest 30 entries.

    Cached by (mtime_ns, size) so repeated fallback polls neither re-parse the
    whole file nor block the event loop (callers run this via asyncio.to_thread).
    Handles both JSONL and legacy whole-document formats.
    """
    abs_path = os.path.abspath(log_file)
    try:
        stat = os.stat(abs_path)
        cache_key = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return []

    with _ORCH_PROXY_LOGS_LOCK:
        cached = _ORCH_PROXY_LOGS_CACHE.get(abs_path)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return []

    all_entries = _parse_log_file_text(text)
    all_entries.sort(key=lambda x: x.get("timestamp", "") if isinstance(x, dict) else "",
                     reverse=True)
    result = all_entries[:30]

    with _ORCH_PROXY_LOGS_LOCK:
        _ORCH_PROXY_LOGS_CACHE[abs_path] = (cache_key, result)
    return result


def _inference_log_file_path() -> str:
    """Resolve the shared inference-log file path (env override, else CWD)."""
    log_file = os.environ.get("PROXY_LOGS_FILE", "/app/proxy_request_logs.json")
    if not os.path.exists(log_file) and os.path.exists("proxy_request_logs.json"):
        log_file = "proxy_request_logs.json"
    return log_file


def _read_inference_logs_file(log_file: str) -> List[dict]:
    """Read + parse the shared inference log file as a flat, newest-first list.

    Used only as a fallback when the co-located proxy is unreachable. Handles
    the append-only JSONL format as well as legacy whole-document shapes.
    """
    abs_path = os.path.abspath(log_file)
    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return []

    entries = _parse_log_file_text(text)
    entries.sort(key=lambda x: str(x.get("timestamp") or ""), reverse=True)
    return entries


def _write_inference_logs_file(log_file: str, logs: List[dict]) -> None:
    """Atomically overwrite the shared inference-log file as JSONL."""
    abs_path = os.path.abspath(log_file)
    content = "".join(
        json.dumps(entry, separators=(",", ":")) + "\n"
        for entry in reversed(logs)
    )
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(abs_path) or ".", prefix=os.path.basename(abs_path) + ".",
        suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, abs_path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _proxy_fetch_context():
    """Return (proxy_base, headers) for talking to the co-located proxy."""
    orch = get_orchestrator()
    secret = orch.config.proxy_shared_secret if orch.config else ""
    headers = {"Authorization": f"Bearer {secret}"} if secret else {}
    proxy_base = (orch.config.proxy_url if orch.config else "http://127.0.0.1:8000").rstrip("/")
    return proxy_base, headers


async def get_inference_logs(offset: int = 0, limit: int = 50,
                             exclude_endpoint: Optional[str] = None):
    """Page through proxy inference logs, preferring the co-located proxy.

    ``exclude_endpoint`` (optional) removes entries whose endpoint contains the
    given substring (case-insensitive) before pagination — e.g. the dashboard's
    "Ignore /models" toggle passes ``/models``.

    On proxy failure this falls back to reading the shared log file and
    paginates it locally, returning the same {logs, total, offset, limit} shape.
    """
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 50
    try:
        offset = int(offset)
    except (TypeError, ValueError):
        offset = 0
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    params = {"offset": offset, "limit": limit}
    if exclude_endpoint:
        params["exclude_endpoint"] = exclude_endpoint

    proxy_base, headers = _proxy_fetch_context()
    for candidate_url in [f"{proxy_base}/api/inference-logs",
                          "http://127.0.0.1:8000/api/inference-logs"]:
        try:
            async with _proxy_http_client(orch, timeout=3.0) as client:
                res = await client.get(candidate_url, headers=headers, params=params)
                if res.status_code == 200:
                    data = res.json()
                    if isinstance(data, dict) and isinstance(data.get("logs"), list):
                        return data
        except Exception as e:
            logger.warning(f"Failed to fetch inference logs from proxy server: {e}")

    log_file = _inference_log_file_path()
    entries: List[dict] = []
    if os.path.exists(log_file):
        try:
            entries = await asyncio.to_thread(_read_inference_logs_file, log_file)
        except Exception as e:
            logger.warning(f"Failed to read inference log file '{log_file}': {e}")
    if exclude_endpoint:
        needle = str(exclude_endpoint).lower()
        entries = [
            e for e in entries
            if not (isinstance(e.get("endpoint"), str)
                    and needle in e["endpoint"].lower())
        ]
    total = len(entries)
    return {"logs": entries[offset:offset + limit], "total": total,
            "offset": offset, "limit": limit}


async def export_inference_logs():
    """Export ALL retained proxy inference logs (fallback reads the local file)."""
    orch = get_orchestrator()
    proxy_base, headers = _proxy_fetch_context()
    for candidate_url in [f"{proxy_base}/api/inference-logs/export",
                          "http://127.0.0.1:8000/api/inference-logs/export"]:
        try:
            async with _proxy_http_client(orch, timeout=5.0) as client:
                res = await client.get(candidate_url, headers=headers)
                if res.status_code == 200:
                    data = res.json()
                    if isinstance(data, dict) and isinstance(data.get("logs"), list):
                        return data
        except Exception as e:
            logger.warning(f"Failed to export inference logs from proxy server: {e}")

    log_file = _inference_log_file_path()
    entries: List[dict] = []
    if os.path.exists(log_file):
        try:
            entries = await asyncio.to_thread(_read_inference_logs_file, log_file)
        except Exception as e:
            logger.warning(f"Failed to read inference log file '{log_file}': {e}")
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total": len(entries),
        "logs": entries,
    }


async def clear_inference_logs():
    """Clear proxy inference logs (fallback truncates the local file to [])."""
    orch = get_orchestrator()
    proxy_base, headers = _proxy_fetch_context()
    for candidate_url in [f"{proxy_base}/api/inference-logs/clear",
                          "http://127.0.0.1:8000/api/inference-logs/clear"]:
        try:
            async with _proxy_http_client(orch, timeout=5.0) as client:
                res = await client.post(candidate_url, headers=headers)
                if res.status_code == 200:
                    return res.json()
        except Exception as e:
            logger.warning(f"Failed to clear inference logs via proxy server: {e}")

    log_file = _inference_log_file_path()
    cleared = 0
    if os.path.exists(log_file):
        try:
            entries = await asyncio.to_thread(_read_inference_logs_file, log_file)
            cleared = len(entries)
            await asyncio.to_thread(_write_inference_logs_file, log_file, [])
        except Exception as e:
            logger.warning(f"Failed to clear inference log file '{log_file}': {e}")
    return {"status": "cleared", "cleared": cleared}


async def get_workers_count():
    """Get count and status distribution of active/total workers."""
    orch = get_orchestrator()
    total_workers = len(orch.accounts)
    active_deployments = [d for d in orch.deployments.values() if is_active_deployment_status(d.notebook_status)]
    running_workers = [d for d in active_deployments if d.notebook_status == "running"]
    idle_workers = [d for d in active_deployments if d.notebook_status == "idle"]

    return {
        "total_accounts": total_workers,
        "desired_workers": len(active_deployments),
        "running_workers": len(running_workers),
        "idle_workers": len(idle_workers),
        "active_deployments": [
            {
                "deployment_id": d.deployment_id,
                "account_id": d.account_id,
                "status": d.notebook_status,
                "model_name": d.model_name,
            }
            for d in active_deployments
        ]
    }


async def set_workers_count(body: dict):
    """
    Scale desired workers count across available Kaggle accounts.
    Accepts desired_count, model_repo, model_file, model_name, etc.
    """
    orch = get_orchestrator()
    desired_count = body.get("desired_count")
    if desired_count is None or not isinstance(desired_count, int) or desired_count < 0:
        raise HTTPException(status_code=400, detail="Missing or invalid 'desired_count' (must be integer >= 0)")

    model_repo = body.get("model_repo")
    model_file = body.get("model_file")
    model_name = body.get("model_name", "default-model")
    deploy_config = body.get("config")
    mmproj_file = body.get("mmproj_file")

    active_deployments = [d for d in orch.deployments.values() if is_active_deployment_status(d.notebook_status)]
    current_count = len(active_deployments)

    created_deployments = []
    stopped_deployments = []

    if desired_count > current_count:
        if not model_repo or not model_file:
            raise HTTPException(
                status_code=400,
                detail="Scaling up requires 'model_repo' and 'model_file' in payload."
            )
        needed = desired_count - current_count
        available_accounts = [
            acc for acc in orch.accounts.values()
            if getattr(acc, "enabled", True)
            and acc.kaggle_api_token
            and orch.account_has_capacity(acc.username)
        ]
        available_accounts.sort(key=lambda a: a.gpu_quota_remaining_seconds, reverse=True)

        for acc in available_accounts:
            while needed > 0 and orch.account_has_capacity(acc.username):
                try:
                    dep = await orch.create_deployment(
                        account_id=acc.username,
                        model_repo=model_repo,
                        model_file=model_file,
                        model_name=model_name,
                        config=deploy_config,
                        mmproj_file=mmproj_file,
                    )
                    created_deployments.append(dep.deployment_id)
                    needed -= 1
                except Exception as e:
                    logger.error(f"Failed to deploy worker on {acc.username} during scale-up: {e}")
                    break

    elif desired_count < current_count:
        to_remove = current_count - desired_count
        # Protected deployments (kill lock or persistent) are never scaled down.
        # Sort the rest so idle/older ones are terminated first.
        candidates = sorted(
            [
                d for d in active_deployments
                if not is_deployment_kill_protected(d)
            ],
            key=lambda d: (0 if d.notebook_status == "idle" else 1, d.created_at)
        )
        for dep in candidates[:to_remove]:
            try:
                await orch.delete_deployment(dep.deployment_id)
                stopped_deployments.append(dep.deployment_id)
            except Exception as e:
                logger.error(f"Failed to stop deployment {dep.deployment_id} during scale-down: {e}")

    return {
        "status": "success",
        "previous_count": current_count,
        "target_count": desired_count,
        "created_deployments": created_deployments,
        "stopped_deployments": stopped_deployments,
    }


async def scale_deployments(body: Optional[dict] = None, **kwargs):
    """Alias for set_workers_count supporting both dict body and keyword arguments."""
    payload = dict(body or {})
    payload.update(kwargs)
    return await set_workers_count(payload)


async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates."""
    if not _websocket_secret_is_valid(websocket):
        await websocket.close(code=WS_CLOSE_POLICY_VIOLATION)
        logger.warning("WebSocket connection rejected: missing or invalid secret query param.")
        return

    orch = get_orchestrator()
    await orch.websocket.connect(websocket)

    try:
        while True:
            data = await websocket.receive_text()
            logger.debug(f"WebSocket received: {data}")
    except WebSocketDisconnect:
        await orch.websocket.disconnect(websocket)
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await orch.websocket.disconnect(websocket)


###############################################################################
# Application Factory
###############################################################################

def create_app(orchestrator_instance: Optional[Orchestrator] = None) -> FastAPI:
    """Creates and configures the FastAPI application."""
    if orchestrator_instance is not None:
        set_orchestrator(orchestrator_instance)

    app = FastAPI(title="Kaggle Orchestrator")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    @app.on_event("startup")
    async def startup():
        orch = get_orchestrator()
        orch.http_client = httpx.AsyncClient(timeout=10.0)
        await orch.startup()

    @app.on_event("shutdown")
    async def shutdown():
        orch = get_orchestrator()
        if getattr(orch, "http_client", None) is not None:
            await orch.http_client.aclose()
            orch.http_client = None
        await orch.shutdown()

    # Accounts
    app.add_api_route("/api/accounts", list_accounts, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/accounts/refresh", refresh_all_accounts, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/accounts/{account_id}/refresh", refresh_account, methods=["POST"], dependencies=[Depends(require_shared_secret)])

    # Deployments
    app.add_api_route("/api/deployments", list_deployments, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/deployments/{deployment_id}", get_deployment, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/deployments/{deployment_id}/toggle-lock", toggle_deployment_lock, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/deployments", deploy, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/deployments/{deployment_id}", undeploy, methods=["DELETE"], dependencies=[Depends(require_shared_secret)])
    # Explicit delete (removes record + Kaggle notebook); distinct from Stop.
    app.add_api_route("/api/deployments/{deployment_id}/delete", delete_deployment, methods=["DELETE", "POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/deployments/{deployment_id}/refresh-status", refresh_status, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/deployments/{deployment_id}/restart", restart_deployment, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/deployments/{deployment_id}/notebook", download_deployment_notebook, methods=["GET"], dependencies=[Depends(require_shared_secret)])

    # Bulk operations (both relative to /api, matching the OpenAPI spec).
    app.add_api_route("/api/bulk-deployments", bulk_deploy, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/bulk-deployments/{job_id}", get_bulk_deployment_job, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/bulk-delete", bulk_delete, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/bulk-redeploy", bulk_redeploy, methods=["POST"], dependencies=[Depends(require_shared_secret)])

    # Settings - Orchestrator Runtime Settings
    app.add_api_route("/api/settings/orchestrator", get_orchestrator_settings, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/settings/orchestrator", update_orchestrator_settings, methods=["PUT"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/orchestrator", get_orchestrator_settings, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/orchestrator", update_orchestrator_settings, methods=["PUT"], dependencies=[Depends(require_shared_secret)])

    # Settings - Orchestrator Accounts
    app.add_api_route("/api/settings/orchestrator/accounts", get_orchestrator_accounts, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/settings/orchestrator/accounts", create_orchestrator_account, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/settings/orchestrator/accounts/{account_id}", update_orchestrator_account, methods=["PUT"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/settings/orchestrator/accounts/{account_id}", delete_orchestrator_account, methods=["DELETE"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/orchestrator/accounts", get_orchestrator_accounts, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/orchestrator/accounts", create_orchestrator_account, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/orchestrator/accounts/{account_id}", update_orchestrator_account, methods=["PUT"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/orchestrator/accounts/{account_id}", delete_orchestrator_account, methods=["DELETE"], dependencies=[Depends(require_shared_secret)])

    # Settings - Proxy Runtime Settings
    app.add_api_route("/api/settings/proxy", get_proxy_settings, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/settings/proxy", update_proxy_settings, methods=["PUT"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/proxy", get_proxy_settings, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings/proxy", update_proxy_settings, methods=["PUT"], dependencies=[Depends(require_shared_secret)])

    # Settings - Legacy
    app.add_api_route("/api/settings", get_settings, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/settings", update_settings, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings", get_settings, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/settings", update_settings, methods=["POST"], dependencies=[Depends(require_shared_secret)])

    # Models & Health
    app.add_api_route("/api/models/list-files", list_model_files, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/health", health, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/dashboard", dashboard_json, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/proxy-logs", get_proxy_logs, methods=["GET"], dependencies=[Depends(require_shared_secret)])

    # Inference Request Logs (full request/response logging)
    app.add_api_route("/api/inference-logs", get_inference_logs, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/inference-logs/export", export_inference_logs, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/inference-logs/clear", clear_inference_logs, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/inference-logs", clear_inference_logs, methods=["DELETE"], dependencies=[Depends(require_shared_secret)])

    # Workers Count / Pool Scaling
    app.add_api_route("/api/workers-count", get_workers_count, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/api/workers-count", set_workers_count, methods=["POST"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/workers-count", get_workers_count, methods=["GET"], dependencies=[Depends(require_shared_secret)])
    app.add_api_route("/workers-count", set_workers_count, methods=["POST"], dependencies=[Depends(require_shared_secret)])

    # WebSocket
    app.add_api_websocket_route("/ws", websocket_endpoint)

    # Mount UI static files / SPA fallback if available
    _mount_ui_if_available(app)

    return app


def _mount_ui_if_available(app: FastAPI) -> None:
    """Mounts static UI files or SPA routing if built dashboard assets exist."""
    candidates = [
        os.environ.get("DASHBOARD_PATH"),
        str(Path(__file__).resolve().parent / "ui" / "artifacts" / "dashboard" / "dist" / "public"),
        str(Path(__file__).resolve().parent / "ui" / "dist" / "public"),
        "/app/dashboard/dist/public",
    ]
    ui_dist: Optional[Path] = None
    for cand in candidates:
        if cand:
            p = Path(cand)
            if p.is_dir() and (p / "index.html").exists():
                ui_dist = p
                break

    if not ui_dist:
        logger.info("No built UI dist directory found; skipping static UI mount.")
        return

    logger.info(f"Mounting Orchestrator UI static files from {ui_dist}")
    index_html_path = ui_dist / "index.html"

    # Serve assets directory directly if it exists
    assets_dir = ui_dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    # Serve other static files (favicon, manifest, etc.) or SPA fallback for all GET routes not handled by /api
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        # Do not intercept /api, /ws, /dashboard, /settings (handled by explicit routes)
        if full_path.startswith("api/") or full_path.startswith("settings") or full_path == "ws" or full_path == "dashboard":
            raise HTTPException(status_code=404, detail="Not Found")

        file_path = ui_dist / full_path
        if full_path and file_path.is_file():
            return FileResponse(str(file_path))
        return FileResponse(str(index_html_path))
