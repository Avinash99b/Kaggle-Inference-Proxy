"""
tests/test_orchestrator_kaggle_dependency.py
================================================================================
Regression guard for the orchestrator's Kaggle client dependency set.

Context: `kaggle` 2.x declares bleach/certifi/jupytext/kagglesdk/packaging/
protobuf/python-dateutil/python-slugify/requests/tqdm/urllib3 -- but NOT `six`,
even though `kaggle/models/upload_file.py` does `import six` at import time. A
fresh image that installs only the declared dependencies therefore fails
`import kaggle` with "No module named 'six'", which surfaced in production as
HTTP 500 on Stop/Delete ("Failed to import the Kaggle client library: No module
named 'six'").

These tests keep `six` pinned in `Orchestrator/requirements.txt` and prove the
Kaggle client the orchestrator relies on actually imports in this environment.
"""

import importlib.util
import os
import unittest

try:
    import pytest
except Exception:  # pragma: no cover
    pytest = None

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_REQUIREMENTS = os.path.join(_REPO_ROOT, "Orchestrator", "requirements.txt")


class TestKaggleClientDependencyContract(unittest.TestCase):
    def test_requirements_declare_six(self):
        """`six` must be listed explicitly; kaggle 2.x imports it undeclared."""
        with open(_REQUIREMENTS, "r", encoding="utf-8") as f:
            lines = [
                ln.strip().lower()
                for ln in f
                if ln.strip() and not ln.strip().startswith("#")
            ]
        names = {ln.split("=")[0].split(">")[0].split("<")[0].split("[")[0].strip()
                 for ln in lines}
        self.assertIn("six", names, "Orchestrator/requirements.txt must pin `six`")
        self.assertIn("kaggle", names)

    def test_kaggle_client_imports(self):
        """The exact import path `_authenticated_api` uses must succeed."""
        if importlib.util.find_spec("kaggle") is None:  # pragma: no cover
            if pytest is not None:
                pytest.skip("kaggle is not installed in this environment")
            self.skipTest("kaggle is not installed in this environment")
        import kaggle  # noqa: F401
        from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: F401

        # `six` is imported transitively via kaggle.models.upload_file; make the
        # failure explicit rather than an opaque ImportError if it regresses.
        self.assertIsNotNone(importlib.util.find_spec("six"))


if __name__ == "__main__":
    unittest.main()
