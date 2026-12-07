"""Per-query quality measures of an index and their summary by class group."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy import float32, intp

from src.core.types import ClassLabel, FloatArray, IndexArray, Labels, NodeId
from src.evaluation.scores import (ClassGroup, GroupScore, Measure, MeasureAt,
                                   ScoreSummary)


def recall_per_query(found: Sequence[Sequence[NodeId]], truth: IndexArray, k: int) -> FloatArray:
    """Compute the recall@k of each query.

    The recall@k of a query is the fraction of its ``k`` true nearest
    neighbors that appear among the first ``k`` ids returned by the index. If
    9 of the 10 true neighbors were found, it is 0.9. Node ids of the index
    must match the row numbers of the base used to compute ``truth``. A query
    that got fewer than ``k`` ids is penalized as if the missing ones were
    wrong.

    Parameters
    ----------
    found : Sequence[Sequence[NodeId]]
        Ids returned by the index for each query, closest first.
    truth : IndexArray
        Exact neighbors, shape ``(n_queries, k_max)`` with ``k_max >= k``.
    k : int
        How many neighbors, of the returned and of the true ones, are read.

    Returns
    -------
    FloatArray
        One recall value per query.
    """
    _check_k(k, truth)
    if len(found) != len(truth):
        raise ValueError("found and truth must have one row per query.")
    return _recall_from_padded(_pad_ids(found, k), truth, k)


def classify_classes(labels: Labels) -> dict[ClassLabel, ClassGroup]:
    """Assign each class to a group by its position in the size ranking.

    Classes are sorted by number of examples, ties broken by label, and cut
    in thirds: the smallest third is ``FEW``, the middle third ``MEDIUM`` and
    the largest third ``MANY``. When the number of classes is not a multiple
    of three, the extra classes go to ``FEW``. Every group is non-empty as
    long as there are at least three classes.

    Parameters
    ----------
    labels : Labels
        Class of every indexed vector.

    Returns
    -------
    dict[ClassLabel, ClassGroup]
        Group of every class present in ``labels``.
    """
    classes, sizes = np.unique(labels, return_counts=True)
    ranking = np.lexsort((classes, sizes))
    third = len(classes) // 3
    few_count = len(classes) - 2 * third
    return {int(classes[class_position]): _group_for_rank(rank, few_count, third)
            for rank, class_position in enumerate(ranking.tolist())}


@dataclass(frozen=True, eq=False)
class LabelContext:
    """Class information needed to judge queries by class.

    Built once per benchmark, so the group of each class is not computed
    again for every point of every curve.

    Attributes
    ----------
    base_labels : Labels
        Class of every indexed vector. Node ``i`` has class ``base_labels[i]``.
    query_labels : Labels
        Class of each query.
    positions_by_group : Mapping[ClassGroup, IndexArray]
        Positions of the queries whose class belongs to each group, taking the
        group of a class from its size in the base. Groups without queries are
        absent.
    """

    base_labels: Labels
    query_labels: Labels
    positions_by_group: Mapping[ClassGroup, IndexArray]

    @classmethod
    def from_labels(cls, base_labels: Labels, query_labels: Labels) -> "LabelContext":
        """Build the context from the labels of the base and of the queries.

        Parameters
        ----------
        base_labels : Labels
            Class of every indexed vector.
        query_labels : Labels
            Class of each query. Every class must appear in ``base_labels``.

        Returns
        -------
        LabelContext
            Context with the group of every query already resolved.
        """
        if len(query_labels) == 0:
            raise ValueError("query_labels must not be empty.")
        group_of = classify_classes(base_labels)
        missing = set(query_labels.tolist()) - group_of.keys()
        if missing:
            raise ValueError(
                f"classes {sorted(missing)} have no vector in the base.")
        members: defaultdict[ClassGroup, list[int]] = defaultdict(list)
        for position, label in enumerate(query_labels.tolist()):
            members[group_of[label]].append(position)
        positions = {group: np.asarray(positions, dtype=intp)
                     for group, positions in members.items()}
        return cls(base_labels, query_labels, positions)


def score_queries(found: Sequence[Sequence[NodeId]], truth: IndexArray, context: LabelContext | None, ks: Sequence[int]) -> dict[MeasureAt, FloatArray]:
    """Score the neighbors returned for each query, with every measure at every ``k``.

    Recall is always computed. Purity and vote accuracy are computed only when
    ``context`` is given. Every ``k`` is read from the same lists of returned
    ids, so asking for several of them costs no extra search. ``truth`` must
    have been computed for the largest ``k``: its first ``k`` columns are the
    true neighbors at ``k``. Ids beyond the largest ``k`` are ignored, and a
    query that got fewer than ``k`` ids is penalized as if the missing ones
    were wrong (purity divides by ``k``, not by the number returned).

    At ``k=1`` purity and vote accuracy are equal by definition. Both are
    still returned, so the tables have the same shape at every ``k``.

    The same function scores the exact answer (pass ``truth`` as ``found``).
    That gives a reference for the class based measures, not a bound: an
    approximate search can score above it.

    Parameters
    ----------
    found : Sequence[Sequence[NodeId]]
        Ids returned for each query, closest first.
    truth : IndexArray
        Exact neighbors, shape ``(n_queries, k_max)``.
    context : LabelContext | None
        Class information, or ``None`` for unlabeled data.
    ks : Sequence[int]
        Values of ``k`` to score, each between 1 and ``k_max``.

    Returns
    -------
    dict[MeasureAt, FloatArray]
        One value per query for each measure and ``k``, in the order of the
        queries. Keys are ordered by measure, then by increasing ``k``.
    """
    ordered = sorted(set(ks))
    if not ordered:
        raise ValueError("ks must not be empty.")
    for k in ordered:
        _check_k(k, truth)
    if len(found) != len(truth):
        raise ValueError("found and truth must have one row per query.")
    if context is not None and len(found) != len(context.query_labels):
        raise ValueError("found and context must have one entry per query.")

    padded = _pad_ids(found, ordered[-1])
    scores = {MeasureAt(Measure.RECALL, k): _recall_from_padded(padded, truth, k)
              for k in ordered}
    if context is None:
        return scores

    valid = padded >= 0
    neighbor_labels = context.base_labels[np.where(valid, padded, 0)]
    same_class = valid & (
        neighbor_labels == context.query_labels[:, np.newaxis])
    for k in ordered:
        scores[MeasureAt(Measure.PURITY, k)] = _purity_at(same_class, k)
    for k in ordered:
        scores[MeasureAt(Measure.VOTE_ACCURACY, k)] = _vote_correct_at(
            neighbor_labels, valid, same_class, context.query_labels, k)
    return scores


def summarize_scores(scores: FloatArray, context: LabelContext | None) -> ScoreSummary:
    """Summarize the per-query scores of one measure overall and by class group.

    A query belongs to the group of its own class, measured on the indexed
    base, so queries of rare classes are averaged apart from the others.

    Parameters
    ----------
    scores : FloatArray
        One value per query, one of the arrays from ``score_queries``.
    context : LabelContext | None
        Class information, or ``None`` to summarize only overall.

    Returns
    -------
    ScoreSummary
        Mean of all queries and the mean of each non-empty group.
    """
    if len(scores) == 0:
        raise ValueError("scores must not be empty.")
    if context is None:
        return ScoreSummary(float(scores.mean()), {})
    if len(scores) != len(context.query_labels):
        raise ValueError("scores and context must have one entry per query.")
    by_group = {group: GroupScore(float(scores[positions].mean()), len(positions))
                for group, positions in context.positions_by_group.items()}
    return ScoreSummary(float(scores.mean()), by_group)


def _check_k(k: int, truth: IndexArray) -> None:
    if not 1 <= k <= truth.shape[1]:
        raise ValueError(
            f"k must be between 1 and {truth.shape[1]}, the neighbors in truth.")


def _pad_ids(found: Sequence[Sequence[NodeId]], width: int) -> IndexArray:
    """Return the first ``width`` ids of each query as a matrix, missing ones as -1."""
    padded = np.full((len(found), width), -1, dtype=intp)
    for row, ids in enumerate(found):
        taken = list(ids[:width])
        padded[row, :len(taken)] = taken
    return padded


def _recall_from_padded(padded: IndexArray, truth: IndexArray, k: int) -> FloatArray:
    hits = (padded[:, :k, np.newaxis] == truth[:, np.newaxis, :k]
            ).any(axis=2).sum(axis=1)
    return (hits / k).astype(float32)


def _purity_at(same_class: np.ndarray, k: int) -> FloatArray:
    return (same_class[:, :k].sum(axis=1) / k).astype(float32)


def _vote_correct_at(neighbor_labels: Labels, valid: np.ndarray, same_class: np.ndarray, query_labels: Labels, k: int) -> FloatArray:
    if k == 1:
        return same_class[:, 0].astype(float32)
    returned = valid[:, :k].sum(axis=1)
    correct = np.zeros(len(query_labels), dtype=float32)
    for row in range(len(query_labels)):
        if returned[row] > 0:
            winner = _winning_class(neighbor_labels[row, :returned[row]])
            correct[row] = winner == query_labels[row]
    return correct


def _winning_class(neighbor_labels: Labels) -> ClassLabel:
    """Most frequent class; among tied classes, the one of the closest neighbor."""
    classes, first_positions, counts = np.unique(
        neighbor_labels, return_index=True, return_counts=True)
    tied = np.flatnonzero(counts == counts.max())
    return int(classes[tied[np.argmin(first_positions[tied])]])


def _group_for_rank(rank: int, few_count: int, medium_count: int) -> ClassGroup:
    if rank < few_count:
        return ClassGroup.FEW
    if rank < few_count + medium_count:
        return ClassGroup.MEDIUM
    return ClassGroup.MANY
