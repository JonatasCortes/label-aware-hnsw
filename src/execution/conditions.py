"""Conditions: the base and queries of a run, and the exact answers every analysis is measured against.

A condition is materialised by opening its dataset with the data stream and
applying its transformation. Its identity is its content (dataset
fingerprint and selected ids), so replicates whose data stream does not
change the selection (iNaturalist with all classes) share one condition and
its exact neighbours are computed once.

Distances are cosine distances ``1 - <q, b>`` between unit vectors. Exact
search ranks candidates with float32 matrix products and then recomputes the
distances of the candidates in float64; the distances of the answers returned
by the index are recomputed the same way, so a returned neighbour and the
same exact neighbour always get the same stored distance.
"""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from numpy import float32, float64, int32
from numpy.typing import NDArray

from src.core import Metric, prepare_vectors
from src.core.types import FloatArray, IdArray, Labels
from src.datasets import Dataset, Selection, source, transform
from src.protocol import Condition, canonical_json
from src.protocol.constants import (CLASS_EXACT_NEIGHBORS, CORE_VERSION, ENTRY_RANK_SAMPLE,
                                    EXACT_NEIGHBORS, METRIC, PROTOCOL_VERSION)

IDENTITY_LENGTH = 16
MISSING_ID = -1
_QUERY_BLOCK = 256
_CANDIDATE_MARGIN = 16


def materialize(condition: Condition, data_seed: int, data_dir: Path) -> tuple[Dataset, Selection]:
    """Open the dataset of a condition and select its base and queries.

    Parameters
    ----------
    condition : Condition
        Dataset, transformation and their parameters.
    data_seed : int
        Seed of the data stream of the replicate.
    data_dir : Path
        Root of the prepared datasets.

    Returns
    -------
    tuple[Dataset, Selection]
        The dataset (vectors memory-mapped when prepared) and the selection.
    """
    generator = np.random.default_rng(data_seed)
    dataset = source(condition.dataset).load(data_dir, generator, **condition.dataset_params)
    selection = transform(condition.transform)(dataset, generator, **condition.transform_params)
    return dataset, selection


def condition_identity(dataset: Dataset, selection: Selection) -> str:
    """Return the content identity of a materialised condition.

    Equal datasets with equal selections give the same identity, whatever
    the declaration or replicate they come from.
    """
    digest = hashlib.sha256()
    for ids in (selection.base_ids, selection.query_ids):
        digest.update(np.ascontiguousarray(ids).tobytes())
    content = canonical_json({"dataset": dataset.name, "fingerprint": dataset.fingerprint,
                              "selection": digest.hexdigest(), "protocol": PROTOCOL_VERSION,
                              "core": CORE_VERSION})
    return hashlib.sha256(content.encode()).hexdigest()[:IDENTITY_LENGTH]


def unit_vectors(vectors: FloatArray) -> FloatArray:
    """Return the vectors as the index stores them for the planned metric (unit rows for cosine)."""
    return prepare_vectors(np.asarray(vectors), Metric(METRIC))


def distances_to(base: FloatArray, queries: FloatArray, ids: IdArray) -> NDArray[float32]:
    """Cosine distance from each query to the base rows listed for it, computed in float64.

    Parameters
    ----------
    base : FloatArray
        Unit vectors, one row per id.
    queries : FloatArray
        Unit vectors, one row per query.
    ids : IdArray
        Shape ``(queries,)`` or ``(queries, k)``; ``MISSING_ID`` gives ``inf``.

    Returns
    -------
    NDArray[float32]
        Distances with the shape of ``ids``.
    """
    matrix = ids.reshape(len(queries), -1)
    result = np.full(matrix.shape, np.inf, dtype=float64)
    for start in range(0, len(queries), _QUERY_BLOCK):
        rows = slice(start, start + _QUERY_BLOCK)
        block = matrix[rows]
        valid = block != MISSING_ID
        gathered = base[np.where(valid, block, 0)].astype(float64)
        dots = np.einsum("qkd,qd->qk", gathered, queries[rows].astype(float64))
        result[rows] = np.where(valid, 1.0 - dots, np.inf)
    distances: NDArray[float32] = result.reshape(ids.shape).astype(float32)
    return distances


def exact_neighbors(base: FloatArray, queries: FloatArray, k: int) -> tuple[IdArray, NDArray[float32]]:
    """Exact ``k`` nearest base rows of each query, nearest first, ties by row.

    Parameters
    ----------
    base, queries : FloatArray
        Unit vectors.
    k : int
        Neighbours per query; rows beyond the base size are ``MISSING_ID``.

    Returns
    -------
    tuple[IdArray, NDArray[float32]]
        Row ids and distances, both of shape ``(queries, k)``.
    """
    count = min(k, len(base))
    pool = min(len(base), count + _CANDIDATE_MARGIN)
    ids: IdArray = np.full((len(queries), k), MISSING_ID, dtype=int32)
    for start in range(0, len(queries), _QUERY_BLOCK):
        block = queries[start:start + _QUERY_BLOCK]
        similarity = block @ base.T
        candidates = np.argpartition(-similarity, pool - 1, axis=1)[:, :pool].astype(int32)
        ids[start:start + len(block), :count] = _nearest(base, block, candidates, count)
    return ids, distances_to(base, queries, ids)


def class_neighbors(base: FloatArray, base_labels: Labels, queries: FloatArray, query_labels: Labels, k: int) -> IdArray:
    """Exact ``k`` nearest base rows of each query among the rows of its own class.

    Returns
    -------
    IdArray
        Row ids of shape ``(queries, k)``, ``MISSING_ID`` where the class has
        fewer than ``k`` base rows.
    """
    ids: IdArray = np.full((len(queries), k), MISSING_ID, dtype=int32)
    base_order = np.argsort(base_labels, kind="stable")
    sorted_labels = base_labels[base_order]
    for label in np.unique(query_labels):
        members = base_order[np.searchsorted(sorted_labels, label):
                             np.searchsorted(sorted_labels, label, side="right")].astype(int32)
        if len(members) == 0:
            continue
        rows = np.flatnonzero(query_labels == label)
        count = min(k, len(members))
        candidates = np.broadcast_to(members, (len(rows), len(members)))
        ids[rows, :count] = _nearest(base, queries[rows], candidates, count)
    return ids


def _nearest(base: FloatArray, queries: FloatArray, candidates: IdArray, count: int) -> IdArray:
    """Rank each query's candidates by float64 distance, ties by id, and keep ``count``."""
    gathered = base[candidates].astype(float64)
    distances = 1.0 - np.einsum("qkd,qd->qk", gathered, queries.astype(float64))
    order = np.lexsort((candidates, distances), axis=1)[:, :count]
    nearest: IdArray = np.take_along_axis(candidates, order, axis=1)
    return nearest


def compute_condition(condition: Condition, data_seed: int, data_dir: Path) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Materialise a condition and compute its exact answers.

    Ids are stored in dataset numbering. The entry-rank sample is one fixed
    random set of base rows shared by every query and every build of the
    condition (docs/PROTOCOL.md §7.2); its sorted distances to each query are
    stored.

    Parameters
    ----------
    condition : Condition
        Condition to compute.
    data_seed : int
        Seed of the data stream.
    data_dir : Path
        Root of the prepared datasets.

    Returns
    -------
    tuple[dict[str, NDArray[Any]], dict[str, Any]]
        Arrays ``base_ids``, ``query_ids``, ``exact_ids``,
        ``exact_distances``, ``class_exact_ids``, ``sample_ids``,
        ``sample_distances``; and metadata for the manifest.
    """
    dataset, selection = materialize(condition, data_seed, data_dir)
    identity = condition_identity(dataset, selection)
    base = unit_vectors(dataset.vectors[selection.base_ids])
    queries = unit_vectors(dataset.vectors[selection.query_ids])
    base_labels = dataset.labels[selection.base_ids]
    query_labels = dataset.labels[selection.query_ids]

    exact_rows, exact_distances = exact_neighbors(base, queries, EXACT_NEIGHBORS)
    class_rows = class_neighbors(base, base_labels, queries, query_labels, CLASS_EXACT_NEIGHBORS)
    sample_generator = np.random.default_rng(int(identity, 16))
    sample_size = min(ENTRY_RANK_SAMPLE, len(base))
    sample_rows = np.sort(sample_generator.choice(len(base), sample_size, replace=False)).astype(int32)
    sample_distances = np.sort(1.0 - queries.astype(float64) @ base[sample_rows].astype(float64).T,
                               axis=1).astype(float32)

    def to_dataset(rows: IdArray) -> IdArray:
        mapped: IdArray = np.where(rows == MISSING_ID, MISSING_ID, selection.base_ids[rows]).astype(int32)
        return mapped

    arrays: dict[str, NDArray[Any]] = {
        "base_ids": selection.base_ids, "query_ids": selection.query_ids,
        "exact_ids": to_dataset(exact_rows), "exact_distances": exact_distances,
        "class_exact_ids": to_dataset(class_rows),
        "sample_ids": selection.base_ids[sample_rows], "sample_distances": sample_distances,
    }
    metadata: dict[str, Any] = {
        "identity": identity, "condition": condition.as_dict(), "data_seed": data_seed,
        "dataset": dataset.name, "dataset_fingerprint": dataset.fingerprint,
        "base": len(selection.base_ids), "queries": len(selection.query_ids),
        "classes": int(len(np.unique(base_labels))),
    }
    return arrays, metadata
