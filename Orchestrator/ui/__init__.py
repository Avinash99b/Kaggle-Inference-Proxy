"""
Orchestrator.ui package helper / build trigger.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import List, Optional

logger = logging.getLogger(__name__)

# Default locations where the built frontend UI might be found
DEFAULT_DIST_CANDIDATES = [
    os.environ.get("DASHBOARD_PATH"),
    str(Path(__file__).resolve().parent / "artifacts" / "dashboard" / "dist" / "public"),
    str(Path(__file__).resolve().parent / "dist" / "public"),
    "/app/dashboard/dist/public",
]


def get_ui_dist_path() -> Optional[Path]:
    """Returns the first existing dist directory path containing index.html, if found."""
    for candidate in DEFAULT_DIST_CANDIDATES:
        if not candidate:
            continue
        p = Path(candidate)
        if p.is_dir() and (p / "index.html").exists():
            return p
    return None


def build_ui(cwd: Optional[str] = None) -> bool:
    """
    Builds the UI frontend using pnpm.
    Returns True if successful, False otherwise.
    """
    ui_dir = Path(cwd) if cwd else Path(__file__).resolve().parent
    if not (ui_dir / "package.json").exists():
        logger.error(f"Cannot build UI: package.json not found in {ui_dir}")
        return False

    env = os.environ.copy()
    env.setdefault("PORT", "23183")
    env.setdefault("BASE_PATH", "/")

    cmd: List[str] = ["pnpm", "--filter", "@workspace/dashboard", "run", "build"]
    logger.info(f"Building Orchestrator UI in {ui_dir} using {' '.join(cmd)}...")
    try:
        res = subprocess.run(cmd, cwd=str(ui_dir), env=env, check=True, capture_output=True, text=True)
        logger.info("UI build completed successfully.")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"UI build failed with code {e.returncode}:\nSTDOUT: {e.stdout}\nSTDERR: {e.stderr}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error while building UI: {e}")
        return False


if __name__ == "__main__":
    success = build_ui()
    sys.exit(0 if success else 1)
