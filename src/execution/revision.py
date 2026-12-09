"""Which version of the code produced a result, and whether that version is committed.

Only the files that can change what a run computes or stores count: the
core, the datasets, the execution, the protocol, the declarations,
``run.py`` and the pinned libraries. Analysis code, figures, documents and
tests can change at any time without affecting stored results.
"""

import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
RUN_AFFECTING = ("src/core", "src/datasets", "src/execution", "src/protocol", "experiments",
                 "run.py", "requirements.txt")
UNKNOWN = "unknown"


def modified_files() -> list[str] | None:
    """Return the run-affecting files that differ from the last commit, new files included.

    Returns
    -------
    list[str] | None
        Paths relative to the repository; ``None`` when git is unavailable.
    """
    try:
        listing = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", *RUN_AFFECTING],
            cwd=REPOSITORY, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line[3:] for line in listing.stdout.splitlines() if line.strip()]


def code_revision() -> str:
    """Return the current commit, with ``+modified`` when run-affecting files differ from it."""
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY,
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN
    modified = modified_files()
    return revision + ("+modified" if modified else "")
