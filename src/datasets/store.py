"""Prepared datasets on disk: three arrays and a manifest written last.

A prepared dataset is a folder ``<data_dir>/<name>/`` with

- ``vectors.npy``: float32, one row per vector, memory-mapped when read;
- ``labels.npy``: int64, one class per vector;
- ``split.npy``: int8, 0 for the base split and 1 for the query split;
- ``manifest.json``: source, preparation details, counts and checksums.

Every file is written under a temporary name and renamed when complete, and
the manifest is written after the arrays. A folder without a manifest is
therefore an interrupted preparation, never a valid dataset.
"""

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy import float32, int8, int64

from src.core.types import FloatArray, Labels
from src.datasets.dataset import Dataset, QueryMask

VECTORS_FILE = "vectors.npy"
LABELS_FILE = "labels.npy"
SPLIT_FILE = "split.npy"
MANIFEST_FILE = "manifest.json"
FINGERPRINT_LENGTH = 16
_HASH_BLOCK = 1 << 24


def write_prepared(directory: Path, vectors: FloatArray, labels: Labels, is_query: QueryMask, details: Mapping[str, Any]) -> None:
    """Write a prepared dataset, replacing any previous one in ``directory``.

    Parameters
    ----------
    directory : Path
        Folder of the dataset; created when missing.
    vectors : FloatArray
        Matrix of shape ``(n, dimension)``.
    labels : Labels
        Class of each vector.
    is_query : QueryMask
        Whether each vector belongs to the query split.
    details : Mapping[str, Any]
        How the dataset was made (source, model, seed, ...), copied into the
        manifest. Must be JSON-serialisable.
    """
    if len(labels) != len(vectors) or len(is_query) != len(vectors):
        raise ValueError("labels and is_query need one entry per vector.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST_FILE).unlink(missing_ok=True)
    arrays: dict[str, np.ndarray[Any, Any]] = {VECTORS_FILE: np.ascontiguousarray(vectors, dtype=float32),
              LABELS_FILE: np.ascontiguousarray(labels, dtype=int64),
              SPLIT_FILE: is_query.astype(int8)}
    checksums: dict[str, str] = {}
    for file_name, array in arrays.items():
        _write_atomically(directory / file_name, array)
        checksums[file_name] = _checksum(directory / file_name)
    manifest: dict[str, Any] = {
        **details,
        "vectors": int(len(vectors)),
        "dimension": int(vectors.shape[1]),
        "classes": int(len(np.unique(labels))),
        "base": int(np.count_nonzero(~is_query)),
        "queries": int(np.count_nonzero(is_query)),
        "checksums": checksums,
    }
    temporary = directory / f"{MANIFEST_FILE}.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    os.replace(temporary, directory / MANIFEST_FILE)


def read_manifest(directory: Path) -> dict[str, Any] | None:
    """Return the manifest of a prepared dataset, or ``None`` when it is not complete.

    Parameters
    ----------
    directory : Path
        Folder of the dataset.

    Returns
    -------
    dict[str, Any] | None
        Content of ``manifest.json``.
    """
    path = directory / MANIFEST_FILE
    if not path.exists():
        return None
    manifest: dict[str, Any] = json.loads(path.read_text())
    return manifest


def load_prepared(name: str, directory: Path) -> Dataset:
    """Open a prepared dataset without reading the vectors into memory.

    Parameters
    ----------
    name : str
        Name given to the returned dataset.
    directory : Path
        Folder of the dataset.

    Returns
    -------
    Dataset
        Vectors memory-mapped read-only; labels and split in memory. The
        fingerprint is derived from the checksums of the manifest.

    Raises
    ------
    FileNotFoundError
        When the folder holds no complete prepared dataset.
    ValueError
        When the arrays do not match the counts of the manifest.
    """
    manifest = read_manifest(directory)
    if manifest is None:
        raise FileNotFoundError(f"{directory} holds no prepared dataset; "
                                "run prepare.py first.")
    vectors: FloatArray = np.load(directory / VECTORS_FILE, mmap_mode="r")
    labels: Labels = np.load(directory / LABELS_FILE)
    is_query: QueryMask = np.load(directory / SPLIT_FILE).astype(np.bool_)
    if (vectors.shape != (manifest["vectors"], manifest["dimension"])
            or int(np.count_nonzero(is_query)) != manifest["queries"]):
        raise ValueError(f"the arrays in {directory} do not match its manifest.")
    labels.flags.writeable = False
    is_query.flags.writeable = False
    return Dataset(name, vectors, labels, is_query, _fingerprint(manifest["checksums"]))


def _fingerprint(checksums: Mapping[str, str]) -> str:
    joined = "".join(f"{key}={checksums[key]};" for key in sorted(checksums))
    return hashlib.sha256(joined.encode()).hexdigest()[:FINGERPRINT_LENGTH]


def _write_atomically(path: Path, array: np.ndarray[Any, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()
