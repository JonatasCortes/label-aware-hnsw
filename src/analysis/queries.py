"""Per-query metrics: entry node and retrieval quality (PLANNING.md §7.2, §7.4).

Everything is computed from ids: the ids the index returned or entered at,
the exact top-100 of each query and its distances, and the labels. The
distance of a returned id is read from the exact top-100; an id outside it
is at least as far as the 100th neighbour, so it can never be within the
tie tolerance of the ``k``-th one for ``k <= 10`` (unless more than 90
neighbours tie, which these datasets do not have).

All functions are vectorised over queries; no compiled loop is needed.
"""

from dataclasses import dataclass

import numpy as np
from numpy import float32, float64, int32, int64
from numpy.typing import NDArray

from src.protocol.constants import RECALL_TOLERANCE

MISSING = -1


@dataclass(frozen=True, eq=False)
class Truth:
    """What the metrics of one measurement point are measured against.

    Attributes
    ----------
    exact_ids : NDArray[int32]
        Exact top-``E`` of each query among the inserted base, shape ``(queries, E)``.
    exact_distances : NDArray[float32]
        Their distances, non-decreasing along each row.
    query_labels : NDArray[int64]
        Class of each query.
    labels : NDArray[int64]
        Class of every dataset row, indexed by dataset id.
    class_sizes : NDArray[int64]
        Inserted-base size of each query's class.
    """

    exact_ids: NDArray[int32]
    exact_distances: NDArray[float32]
    query_labels: NDArray[int64]
    labels: NDArray[int64]
    class_sizes: NDArray[int64]

    def same_class(self, ids: NDArray[int32]) -> NDArray[np.bool_]:
        """Whether each id (rows of ``ids`` follow the queries) has its query's class; ``False`` for missing ids."""
        valid = ids != MISSING
        labels = self.labels[np.where(valid, ids, 0)]
        shape = (len(self.query_labels),) + (1,) * (ids.ndim - 1)
        same: NDArray[np.bool_] = valid & (labels == self.query_labels.reshape(shape))
        return same


@dataclass(frozen=True, eq=False)
class Retrieval:
    """Per-query retrieval metrics at one ``k`` (PLANNING.md §7.4).

    Attributes
    ----------
    recall : NDArray[float64]
        Tie-aware recall@k.
    same_class_recall : NDArray[float64]
        SCR@k; defined where ``same_class_eligible``.
    other_class_recall : NDArray[float64]
        Recall of the exact neighbours of other classes; defined where ``other_class_eligible``.
    purity_difference : NDArray[float64]
        Same-class share of the returned minus that of the exact top-``k``.
    same_class_eligible, other_class_eligible : NDArray[bool]
        Where the two class-restricted recalls are defined. Both depend only
        on exact search, so the same queries enter for every ``alpha``.
    """

    recall: NDArray[float64]
    same_class_recall: NDArray[float64]
    other_class_recall: NDArray[float64]
    purity_difference: NDArray[float64]
    same_class_eligible: NDArray[np.bool_]
    other_class_eligible: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class Entry:
    """Per-query metrics of the layer-0 entry node (PLANNING.md §7.2).

    Attributes
    ----------
    log_rank : NDArray[float64]
        ``log10`` of the entry's rank among the inserted base (1 = nearest).
    in_top : NDArray[bool]
        Whether the entry is in the exact top-``E``.
    same_class : NDArray[bool]
        Whether the entry has the query's class.
    nearest_same_class : NDArray[bool]
        Whether the exact nearest neighbour has the query's class (what geometry allows).
    """

    log_rank: NDArray[float64]
    in_top: NDArray[np.bool_]
    same_class: NDArray[np.bool_]
    nearest_same_class: NDArray[np.bool_]


def positions(exact_ids: NDArray[int32], ids: NDArray[int32]) -> NDArray[np.intp]:
    """Position of each id in its query's exact list, ``-1`` when absent or missing.

    Parameters
    ----------
    exact_ids : NDArray[int32]
        Shape ``(queries, E)``.
    ids : NDArray[int32]
        Shape ``(queries, r)``.

    Returns
    -------
    NDArray[intp]
        Shape ``(queries, r)``.
    """
    match = (ids[:, :, None] == exact_ids[:, None, :]) & (ids[:, :, None] != MISSING)
    found: NDArray[np.intp] = np.where(match.any(axis=2), match.argmax(axis=2), -1)
    return found


def retrieval(returned: NDArray[int32], truth: Truth, k: int) -> Retrieval:
    """Retrieval metrics of the first ``k`` returned ids of each query.

    Parameters
    ----------
    returned : NDArray[int32]
        Returned ids, shape ``(queries, r)`` with ``r >= k``, nearest first,
        ``-1`` where fewer were returned.
    truth : Truth
        Exact answers and classes.
    k : int
        Neighbours requested.

    Returns
    -------
    Retrieval
        Per-query metrics.

    Notes
    -----
    Recall counts a returned id when its distance is at most
    ``d_k + 1e-6 |d_k|``, where ``d_k`` is the distance of the exact ``k``-th
    neighbour: an id tied with the ``k``-th counts as correct. The
    class-restricted recalls use the exact top-``k`` as listed (ties by id).
    """
    first = returned[:, :k]
    found = positions(truth.exact_ids, first)
    rows = np.arange(len(first))[:, None]
    distance = np.where(found >= 0, truth.exact_distances[rows, np.maximum(found, 0)], np.inf)
    kth = truth.exact_distances[:, k - 1].astype(float64)
    threshold = kth + RECALL_TOLERANCE * np.abs(kth)
    recall = (distance <= threshold[:, None]).sum(axis=1) / k

    in_exact = (found >= 0) & (found < k)
    returned_same = truth.same_class(first)
    exact = truth.exact_ids[:, :k]
    exact_same = truth.same_class(exact).sum(axis=1)
    exact_other = (exact != MISSING).sum(axis=1) - exact_same
    found_same = (in_exact & returned_same).sum(axis=1)
    found_other = (in_exact & ~returned_same & (first != MISSING)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        same_recall = np.where(exact_same > 0, found_same / exact_same, np.nan)
        other_recall = np.where(exact_other > 0, found_other / exact_other, np.nan)
    purity = (returned_same.sum(axis=1) - exact_same) / k
    return Retrieval(recall.astype(float64), same_recall, other_recall, purity.astype(float64),
                     exact_same > 0, exact_other > 0)


def normalised_purity(truth: Truth, k: int) -> tuple[NDArray[float64], NDArray[np.bool_]]:
    """Embedding ceiling ``|G_k ∩ S_c| / min(k, n_c)`` of each query, and where it is defined (``n_c > 0``)."""
    same = truth.same_class(truth.exact_ids[:, :k]).sum(axis=1)
    possible = np.minimum(k, truth.class_sizes)
    with np.errstate(invalid="ignore", divide="ignore"):
        purity = np.where(possible > 0, same / possible, np.nan)
    return purity, possible > 0


def entry(entry_ids: NDArray[int32], entry_distances: NDArray[float32], truth: Truth,
          sample_distances: NDArray[float32], base_size: int) -> Entry:
    """Metrics of the layer-0 entry node of each query.

    Parameters
    ----------
    entry_ids : NDArray[int32]
        Entry node of each query (dataset ids).
    entry_distances : NDArray[float32]
        Its distance to the query.
    truth : Truth
        Exact answers and classes.
    sample_distances : NDArray[float32]
        Sorted distances from each query to the shared random sample of the
        condition's base, shape ``(queries, R)``.
    base_size : int
        Number of inserted base vectors.

    Returns
    -------
    Entry
        Per-query metrics.

    Notes
    -----
    Inside the exact top-``E`` the rank is exact. Outside it, with ``m``
    sampled vectors closer than the entry, the rank is estimated as
    ``base_size (m + 0.5) / R`` and never below ``E + 1``. The sample is
    drawn from the full base; at an earlier measurement point it estimates
    the share of the inserted part that is closer, since the inserted part
    is a random subset in random order.
    """
    found = positions(truth.exact_ids, entry_ids[:, None])[:, 0]
    closer = (sample_distances < entry_distances[:, None]).sum(axis=1)
    sample = sample_distances.shape[1]
    estimate = np.maximum(base_size * (closer + 0.5) / sample, truth.exact_ids.shape[1] + 1)
    rank = np.where(found >= 0, found + 1, estimate)
    return Entry(np.log10(rank), found >= 0, truth.same_class(entry_ids),
                 truth.same_class(truth.exact_ids[:, 0]))
