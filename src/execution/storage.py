"""Job outputs on disk: one folder per job, arrays first, manifest last.

A job folder holds ``arrays.npz`` (uncompressed, fixed key names) and
``manifest.json``. Both are written under temporary names and renamed into
place, the manifest after the arrays, so a crash leaves either no manifest
(the job runs again) or a complete job. A job is complete when its manifest
parses and records the expected fingerprint; a folder whose manifest records
another fingerprint is stale and is never overwritten silently.

The plan itself is written to ``<results_dir>/plan.json`` every time it is
made: which runs each experiment needs, with their identities and
fingerprints. It is how the analysis finds the jobs of an experiment and
knows whether they are complete, without planning (which needs the index
code) on its own.

These readers are the only way the analysis reaches stored results.
"""

import hashlib
import json
import os
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ARRAYS_FILE = "arrays.npz"
MANIFEST_FILE = "manifest.json"
PLAN_FILE = "plan.json"
CONDITIONS = "conditions"
JOBS = "jobs"
_TEMPORARY_SUFFIX = ".tmp"
_HASH_BLOCK = 1 << 24

Arrays = Mapping[str, NDArray[Any]]


class Status(Enum):
    """State of a job folder compared with the job that should be in it."""

    MISSING = "missing"
    COMPLETE = "complete"
    STALE = "stale"


def job_directory(results_dir: Path, kind: str, identity: str) -> Path:
    """Return the folder of a job: ``<results_dir>/<kind>/<identity>``."""
    return results_dir / kind / identity


def write_job(directory: Path, arrays: Arrays, manifest: Mapping[str, Any]) -> None:
    """Write the outputs of a job, replacing an incomplete previous attempt.

    Parameters
    ----------
    directory : Path
        Folder of the job; created when missing.
    arrays : Arrays
        Every array of the job, by key.
    manifest : Mapping[str, Any]
        Specification and metadata; must contain ``"fingerprint"``. The keys,
        shapes and dtypes of the arrays and the checksum of the archive are
        added.
    """
    if "fingerprint" not in manifest:
        raise ValueError("the manifest must record the job's fingerprint.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST_FILE).unlink(missing_ok=True)
    archive = directory / ARRAYS_FILE
    temporary = archive.with_name(archive.name + _TEMPORARY_SUFFIX)
    with open(temporary, "wb") as handle:
        # NumPy's stubs read any keyword as its ``allow_pickle`` flag; keys are array names.
        np.savez(handle, **arrays)  # pyright: ignore[reportArgumentType]
    os.replace(temporary, archive)
    complete: dict[str, Any] = {
        **manifest,
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                   for key, value in sorted(arrays.items())},
        "arrays_sha256": _checksum(archive),
    }
    text = json.dumps(complete, indent=2, sort_keys=True, default=_json_default)
    temporary = directory / (MANIFEST_FILE + _TEMPORARY_SUFFIX)
    temporary.write_text(text)
    os.replace(temporary, directory / MANIFEST_FILE)


def read_manifest(directory: Path) -> dict[str, Any] | None:
    """Return the manifest of a job folder, or ``None`` when absent or unreadable."""
    path = directory / MANIFEST_FILE
    try:
        manifest: dict[str, Any] = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return manifest


def status(directory: Path, fingerprint: str) -> Status:
    """Compare a job folder with the job that should be in it.

    Parameters
    ----------
    directory : Path
        Folder of the job.
    fingerprint : str
        Fingerprint of the job as currently planned.

    Returns
    -------
    Status
        ``MISSING`` without a readable manifest, ``COMPLETE`` when the
        fingerprints match, ``STALE`` otherwise.
    """
    manifest = read_manifest(directory)
    if manifest is None:
        return Status.MISSING
    return Status.COMPLETE if manifest.get("fingerprint") == fingerprint else Status.STALE


def load_arrays(directory: Path) -> dict[str, NDArray[Any]]:
    """Read every array of a complete job.

    Parameters
    ----------
    directory : Path
        Folder of a complete job.

    Returns
    -------
    dict[str, NDArray[Any]]
        Arrays by key.

    Raises
    ------
    FileNotFoundError
        When the job has no manifest, so it is not complete.
    """
    if read_manifest(directory) is None:
        raise FileNotFoundError(f"{directory} holds no complete job.")
    with np.load(directory / ARRAYS_FILE) as archive:
        return {key: archive[key] for key in archive.files}


def write_plan(results_dir: Path, plan: Mapping[str, Any]) -> None:
    """Write the current plan to ``<results_dir>/plan.json``, replacing the previous one atomically."""
    results_dir.mkdir(parents=True, exist_ok=True)
    temporary = results_dir / (PLAN_FILE + _TEMPORARY_SUFFIX)
    temporary.write_text(json.dumps(plan, indent=1, sort_keys=True, default=_json_default))
    os.replace(temporary, results_dir / PLAN_FILE)


def read_plan(results_dir: Path) -> dict[str, Any] | None:
    """Return the plan last written by the execution, or ``None`` when there is none."""
    try:
        plan: dict[str, Any] = json.loads((results_dir / PLAN_FILE).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return plan


def remove_temporary_files(results_dir: Path) -> int:
    """Delete files left by interrupted writes; return how many were removed."""
    removed = 0
    for path in results_dir.glob(f"*/*/*{_TEMPORARY_SUFFIX}"):
        path.unlink()
        removed += 1
    return removed


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: object) -> object:
    if isinstance(value, np.integer | np.floating):
        return value.item()
    raise TypeError(f"cannot store {type(value).__name__} in a manifest.")
