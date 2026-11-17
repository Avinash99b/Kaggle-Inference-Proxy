"""
notebook_diagnostics.py

Helpers for the *authentic* executed-notebook download.

When the orchestrator downloads a finished deployment's notebook from Kaggle it
serves the notebook exactly as Kaggle executed it — every original cell, its
``source``, ``metadata``, ``attachments``, ``execution_count`` and ``outputs``
(streams, display_data MIME payloads, execute_result, errors/tracebacks) is
preserved. On top of that it appends exactly ONE diagnostic cell that carries
the complete raw Kaggle run log, so the user can read the run log without
leaving the notebook.

The diagnostic cell is deliberately inert and managed:

- its source is **comment-only** (it is never executable code);
- its ``execution_count`` is ``null`` and its ``metadata`` marks it diagnostic;
- the full raw log is stored verbatim as a single ``stdout`` stream output (no
  truncation);
- it is identified by a reserved stable cell id (preferred) or an exact reserved
  source marker, so attaching it is idempotent and ``deployment.py`` can strip
  it before a redeploy (it must never be executed or carried into a fresh run).
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, List, Optional

# Alias in sys.modules for dual-import compatibility (Orchestrator.notebook_diagnostics
# vs notebook_diagnostics).
if __name__ == "notebook_diagnostics":
    sys.modules.setdefault(
        "Orchestrator.notebook_diagnostics", sys.modules["notebook_diagnostics"]
    )
elif __name__ == "Orchestrator.notebook_diagnostics":
    sys.modules.setdefault(
        "notebook_diagnostics", sys.modules["Orchestrator.notebook_diagnostics"]
    )

logger = logging.getLogger(__name__)

# Stable, reserved identity of the appended diagnostic cell. ``deployment.py``
# treats these as managed markers so a re-uploaded / redeployed notebook strips
# the diagnostic cell instead of duplicating or executing it.
NB_DIAGNOSTIC_CELL_ID = "orchestrator-diagnostic-cell"

# Exact reserved marker present in the diagnostic cell's comment-only source.
NB_DIAGNOSTIC_CELL_MARKER = "[orchestrator] Execution diagnostics"

# Readable note stored (as the diagnostic stdout) when the Kaggle run log could
# not be retrieved. The authentic notebook is still returned; only the log
# stream is missing, and the caller must NOT cache this as a complete download.
NB_DIAGNOSTIC_LOG_UNAVAILABLE = (
    "Kaggle run logs could not be retrieved for this download. "
    "The cell outputs above are the authentic executed notebook outputs; "
    "only the stdout/stderr log stream is missing. Re-download to retry."
)

# Source of the diagnostic cell. Comment-only on purpose: this cell is NOT
# executable code, and the raw run log lives in the stdout output below.
_DIAGNOSTIC_SOURCE_LINES: List[str] = [
    "# [orchestrator] Execution diagnostics\n",
    "# This cell was appended by the orchestrator when the executed notebook was\n",
    "# downloaded from Kaggle. It is NOT executable code and was not part of the run.\n",
    "# The complete Kaggle run log is stored verbatim as this cell's stdout output.\n",
]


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


def is_diagnostic_cell(cell: Any) -> bool:
    """True when ``cell`` is the orchestrator diagnostic cell.

    Identified by the exact reserved stable id (preferred) or the exact reserved
    source marker (legacy cells rendered before the id existed). Non-dict entries
    are never diagnostic.
    """
    if not isinstance(cell, dict):
        return False
    if cell.get("id") == NB_DIAGNOSTIC_CELL_ID:
        return True
    return NB_DIAGNOSTIC_CELL_MARKER in _cell_source_text(cell)


def build_diagnostic_cell(log_text: Optional[str], *, log_available: bool) -> Dict[str, Any]:
    """Build the audit cell carrying the full raw run log (or the "unavailable" note).

    ``log_available`` distinguishes a genuinely fetched (possibly empty) log from
    a failed retrieval, so the notebook always says honestly which it is. A
    fetched log is stored **byte-for-byte verbatim** (its final newline is
    preserved, or its absence preserved): it is never rewritten. Only the
    human-readable "log unavailable" note is given a trailing newline.
    """
    if not log_available:
        text = NB_DIAGNOSTIC_LOG_UNAVAILABLE
        if not text.endswith("\n"):
            text += "\n"
    else:
        text = log_text if log_text is not None else ""
    return {
        "cell_type": "code",
        "id": NB_DIAGNOSTIC_CELL_ID,
        "execution_count": None,
        "metadata": {
            "orchestrator": {
                "managed": True,
                "diagnostic": True,
                "log_available": bool(log_available),
            }
        },
        "outputs": [
            {
                "output_type": "stream",
                "name": "stdout",
                "text": text,
            }
        ],
        "source": list(_DIAGNOSTIC_SOURCE_LINES),
    }


def attach_diagnostic_cell(
    notebook: Dict[str, Any], log_text: Optional[str], *, log_available: bool
) -> Dict[str, Any]:
    """Return a NEW notebook dict with exactly one appended diagnostic cell.

    Every original top-level field and every original (non-diagnostic) cell is
    preserved unchanged and in order. Any previously attached diagnostic cell
    (by id or marker) is removed first, so repeated attaches stay idempotent.
    The caller's ``notebook`` mapping is never mutated.
    """
    cells = notebook.get("cells")
    cells = list(cells) if isinstance(cells, (list, tuple)) else []
    kept = [cell for cell in cells if not is_diagnostic_cell(cell)]
    kept.append(build_diagnostic_cell(log_text, log_available=log_available))

    result = dict(notebook)
    result["cells"] = kept
    return result


def build_executed_notebook_bytes(
    payload: bytes, log_text: Optional[str], *, log_available: bool
) -> Optional[bytes]:
    """Validate a downloaded executed notebook and append the diagnostic cell.

    Returns the assembled notebook as UTF-8 bytes, or ``None`` when ``payload``
    is not an authentic notebook (invalid JSON, a non-object root, or a missing
    ``cells`` list). Returning ``None`` lets the caller fall back to the local
    source instead of serving garbage.
    """
    if not payload:
        return None
    try:
        notebook = json.loads(payload.decode("utf-8"))
    except Exception as e:
        logger.warning(
            "Downloaded Kaggle notebook is not valid JSON (%s); not serving it.",
            type(e).__name__,
        )
        return None
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        logger.warning(
            "Downloaded Kaggle notebook is not a valid notebook (missing cells list); "
            "not serving it."
        )
        return None

    assembled = attach_diagnostic_cell(notebook, log_text, log_available=log_available)
    return json.dumps(assembled, indent=1).encode("utf-8")
