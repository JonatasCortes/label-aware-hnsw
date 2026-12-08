"""Shared test setup: keep compiled code out of the source tree.

The variable must be set before any compiled module is imported, which a
``conftest.py`` at the root of the tests guarantees.
"""

import os
from pathlib import Path

os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    str(Path(__file__).resolve().parent.parent / "results" / ".cache" / "compiled"))
