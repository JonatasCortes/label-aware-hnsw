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


def classify_classes(labels: Labels, few_below: int = 20, many_above: int = 100) -> dict[ClassLabel, ClassGroup]:
    """Assign each class to a group by how many examples it has.

    Parameters
    ----------
    labels : Labels
        Class of every indexed vector.
    few_below : int, default 20
        Classes with fewer examples than this are ``FEW``.
    many_above : int, default 100
        Classes with more examples than this are ``MANY``. The rest are
        ``MEDIUM``.

    Returns
    -------
    dict[ClassLabel, ClassGroup]
        Group of every class present in ``labels``.
    """
    if not 1 <= few_below <= many_above:
        raise ValueError(
            "thresholds must satisfy 1 <= few_below <= many_above.")
    classes, sizes = np.unique(labels, return_counts=True)
    return {int(label): _group_for_size(int(size), few_below, many_above)
            for label, size in zip(classes, sizes)}


def measure_recall(recalls: FloatArray, query_labels: Labels, base_labels: Labels, few_below: int = 20, many_above: int = 100) -> RecallReport:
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
    few_below : int, default 20
        See ``classify_classes``.
    many_above : int, default 100
        See ``classify_classes``.

    Returns
    -------
    RecallReport
        Overall mean recall and the mean recall of each non-empty group.
    """
    if len(recalls) == 0 or len(recalls) != len(query_labels):
        raise ValueError(
            "recalls and query_labels must have the same non-zero length.")
    group_of = classify_classes(base_labels, few_below, many_above)

    positions: defaultdict[ClassGroup, list[int]] = defaultdict(list)
    for position, label in enumerate(query_labels.tolist()):
        if label not in group_of:
            raise ValueError(f"class {label} has no vector in the base.")
        positions[group_of[label]].append(position)

    by_group = {group: GroupRecall(float(recalls[members].mean()), len(members))
                for group, members in positions.items()}
    return RecallReport(float(recalls.mean()), by_group)


def _group_for_size(size: int, few_below: int, many_above: int) -> ClassGroup:
    if size < few_below:
        return ClassGroup.FEW
    if size > many_above:
        return ClassGroup.MANY
    return ClassGroup.MEDIUM
