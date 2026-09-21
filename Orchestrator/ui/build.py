"""
CLI wrapper for building the Orchestrator UI: `python -m Orchestrator.ui.build`
"""

import sys
from . import build_ui

if __name__ == "__main__":
    success = build_ui()
    sys.exit(0 if success else 1)
