"""
Tests for Orchestrator UI integration and static / SPA serving.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from Orchestrator.server import create_app
from Orchestrator.worker_pool import Orchestrator
import Orchestrator.ui as orch_ui


def test_ui_dist_path_discovery():
    """Verify get_ui_dist_path finds the built dist public directory."""
    dist_path = orch_ui.get_ui_dist_path()
    assert dist_path is not None
    assert isinstance(dist_path, Path)
    assert dist_path.is_dir()
    assert (dist_path / "index.html").exists()


def test_server_spa_ui_serving():
    """Verify Orchestrator FastAPI app serves index.html and SPA fallback routes."""
    app = create_app(Orchestrator())
    client = TestClient(app)

    # 1. Root / should serve index.html
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "<!doctype html>" in root_resp.text.lower() or "<div id=\"root\">" in root_resp.text

    # 2. SPA client-side route fallback (e.g. /deployments, /accounts, /settings)
    spa_resp = client.get("/deployments")
    assert spa_resp.status_code == 200
    assert "<!doctype html>" in spa_resp.text.lower() or "<div id=\"root\">" in spa_resp.text

    # 3. Static assets request
    index_html = (orch_ui.get_ui_dist_path() / "index.html").read_text(encoding="utf-8")
    # Check if there is an asset link in index.html and test fetching it
    import re
    asset_match = re.search(r'/(assets/[a-zA-Z0-9_\-\.]+\.(?:js|css))', index_html)
    if asset_match:
        asset_path = "/" + asset_match.group(1)
        asset_resp = client.get(asset_path)
        assert asset_resp.status_code == 200
        assert len(asset_resp.content) > 0


def test_server_api_route_not_swallowed_by_spa():
    """Verify that unhandled /api/ routes return 401/404 rather than returning index.html."""
    app = create_app(Orchestrator())
    client = TestClient(app)

    # Missing auth for api endpoint
    api_resp = client.get("/api/accounts")
    assert api_resp.status_code == 401
    assert api_resp.json() == {"detail": "Unauthorized"}
