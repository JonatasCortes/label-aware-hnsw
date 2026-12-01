"""Recall of an index against exact neighbors, overall and by class group."""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from numpy import float32

from src.core.types import (
    ClassLabel,
    FloatArray,
    IndexArray,
    Labels,
    NodeId,
    ClassGroup,
    RecallReport,
    GroupRecall
)


def recall_per_query(found: Sequence[Sequence[NodeId]], truth: IndexArray) -> FloatArray:
    """Compute the recall of each query.

    The recall of a query is the fraction of its true nearest neighbors that
    the index returned. If 9 of the 10 true neighbors were found, it is 0.9.
    Node ids of the index must match the row numbers of the base used to
    compute ``truth``. Extra ids beyond ``k`` are ignored.

    Parameters
    ----------
    found : Sequence[Sequence[NodeId]]
        Ids returned by the index for each query, closest first.
    truth : IndexArray
        Exact neighbors, shape ``(n_queries, k)``.

    Returns
    -------
    FloatArray
        One recall value per query.
    """
    if len(found) != len(truth):
        raise ValueError("found and truth must have one row per query.")
    neighbors = truth.shape[1]
    hits = [len(set(ids[:neighbors]) & set(true_ids.tolist()))
            for ids, true_ids in zip(found, truth)]
    return np.asarray(hits, dtype=float32) / neighbors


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


def measure_recall(recalls: FloatArray, query_labels: Labels, base_labels: Labels) -> RecallReport:
    """Summarize per-query recall overall and by the group of each query's class.

    A query belongs to the group of its own class, measured on the indexed
    base, so queries of rare classes are averaged apart from the others.

    Parameters
    ----------
    recalls : FloatArray
        Output of ``recall_per_query``.
    query_labels : Labels
        Class of each query. Every class must appear in ``base_labels``.
    base_labels : Labels
        Class of every indexed vector.

    Returns
    -------
    RecallReport
        Overall mean recall and the mean recall of each non-empty group.
    """
    if len(recalls) == 0 or len(recalls) != len(query_labels):
        raise ValueError(
            "recalls and query_labels must have the same non-zero length.")
    group_of = classify_classes(base_labels)

    positions: defaultdict[ClassGroup, list[int]] = defaultdict(list)
    for position, label in enumerate(query_labels.tolist()):
        if label not in group_of:
            raise ValueError(f"class {label} has no vector in the base.")
        positions[group_of[label]].append(position)

    by_group = {group: GroupRecall(float(recalls[members].mean()), len(members))
                for group, members in positions.items()}
    return RecallReport(float(recalls.mean()), by_group)


def _group_for_rank(rank: int, few_count: int, medium_count: int) -> ClassGroup:
    if rank < few_count:
        return ClassGroup.FEW
    if rank < few_count + medium_count:
        return ClassGroup.MEDIUM
    return ClassGroup.MANY
