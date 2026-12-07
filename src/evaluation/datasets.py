"""Generic labeled vector datasets, controlled class imbalance and class sampling."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy import float32, int64, intp

from src.core.types import IndexArray, FloatArray, Labels, LabeledVectors


def load_npz(path: Path) -> LabeledVectors:
    """Load a dataset stored as a ``.npz`` archive.

    Parameters
    ----------
    path : Path
        Archive with a ``vectors`` array and, optionally, a ``labels`` array.

    Returns
    -------
    LabeledVectors
        Vectors converted to float32 and labels converted to int64.
    """
    with np.load(path) as archive:
        vectors: FloatArray = np.asarray(archive["vectors"], dtype=float32)
        labels: Labels | None = None
        if "labels" in archive.files:
            labels = np.asarray(archive["labels"], dtype=int64)
    return LabeledVectors(vectors, labels)


def make_gaussian_clusters(class_sizes: Sequence[int], dimension: int, seed: int, separation: float = 3.0) -> LabeledVectors:
    """Create a small synthetic dataset with one Gaussian cloud per class.

    Parameters
    ----------
    class_sizes : Sequence[int]
        Number of vectors of each class. Class ``i`` gets label ``i``.
    dimension : int
        Number of components of each vector.
    seed : int
        Seed of the random generator.
    separation : float, default 3.0
        Spread of the class centers. Larger values give more distinct classes.

    Returns
    -------
    LabeledVectors
        Shuffled dataset with ``sum(class_sizes)`` vectors.
    """
    if dimension <= 0 or any(size <= 0 for size in class_sizes):
        raise ValueError("dimension and every class size must be positive.")
    generator = np.random.default_rng(seed)
    centers = generator.normal(0.0, separation, (len(class_sizes), dimension))
    labels: Labels = np.repeat(np.arange(len(class_sizes), dtype=int64),
                               class_sizes)
    noise = generator.normal(0.0, 1.0, (len(labels), dimension))
    vectors: FloatArray = (centers[labels] + noise).astype(float32)
    order = generator.permutation(len(labels))
    return LabeledVectors(vectors[order], labels[order])


def make_long_tail(data: LabeledVectors, imbalance_ratio: float, seed: int) -> LabeledVectors:
    """Remove vectors so that class sizes decay from large to small.

    Meant for datasets whose classes have about the same size. The smallest
    class size of the input is the size of the largest class in the result,
    and sizes decay exponentially down to ``largest / imbalance_ratio``.
    Which class becomes large or rare is chosen at random.

    Parameters
    ----------
    data : LabeledVectors
        Labeled dataset.
    imbalance_ratio : float
        Size of the largest class divided by the size of the smallest one.
        ``1`` keeps every class with the same size.
    seed : int
        Seed of the random generator.

    Returns
    -------
    LabeledVectors
        Shuffled dataset, so insertion order does not group classes.
    """
    if imbalance_ratio < 1:
        raise ValueError("imbalance_ratio must be at least 1.")
    groups = _group_by_class(data.require_labels())
    largest = min(len(group) for group in groups)
    if largest < imbalance_ratio:
        raise ValueError("imbalance_ratio is larger than the smallest class.")

    generator = np.random.default_rng(seed)
    ranks = generator.permutation(len(groups))
    step = 1.0 / (len(groups) - 1) if len(groups) > 1 else 0.0
    kept: list[IndexArray] = []
    for group, rank in zip(groups, ranks):
        size = round(largest * imbalance_ratio ** (-float(rank) * step))
        kept.append(generator.choice(
            group,
            size=size,
            replace=False
        ))  # type: ignore
    return data.subset(generator.permutation(np.concatenate(kept)))


def split_queries(data: LabeledVectors, query_fraction: float, seed: int) -> tuple[LabeledVectors, LabeledVectors]:
    """Hold out queries from the data, class by class.

    Each class gives up the same fraction of its vectors, with at least one
    when the class has two or more vectors, so rare classes also have
    queries. A class with a single vector stays in the base. Unlabeled data
    is split as one single group.

    Parameters
    ----------
    data : LabeledVectors
        Dataset to split.
    query_fraction : float
        Fraction of each class held out, between 0 and 1 (exclusive).
    seed : int
        Seed of the random generator.

    Returns
    -------
    tuple[LabeledVectors, LabeledVectors]
        The base to index and the queries, each with its labels.
    """
    if not 0.0 < query_fraction < 1.0:
        raise ValueError("query_fraction must be between 0 and 1.")
    groups = ([np.arange(len(data), dtype=intp)] if data.labels is None
              else _group_by_class(data.labels))

    generator = np.random.default_rng(seed)
    base_parts: list[IndexArray] = []
    query_parts: list[IndexArray] = []
    for group in groups:
        shuffled = generator.permutation(group)
        query_count = (max(1, int(len(group) * query_fraction))
                       if len(group) >= 2 else 0)
        query_parts.append(shuffled[:query_count])
        base_parts.append(shuffled[query_count:])
    base_ids = generator.permutation(np.concatenate(base_parts))
    return data.subset(base_ids), data.subset(np.concatenate(query_parts))


def _group_by_class(labels: Labels) -> list[IndexArray]:
    order = np.argsort(labels, kind="stable")
    boundaries = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order, boundaries)


def select_classes(labels: Labels, count: int, seed: int) -> Labels:
    """Draw classes so that the sample keeps the shape of the class sizes.

    Classes are ranked by size and cut into ``count`` strata with the same
    number of classes, and one class is drawn from each stratum. The sample
    therefore spans the whole size distribution, from the rarest to the most
    common classes, whatever the seed and the number of classes. When all
    classes have the same size, ties are broken at random and this is a plain
    uniform draw.

    The draw depends only on ``labels``, ``count`` and ``seed``.

    Parameters
    ----------
    labels : Labels
        Class of every vector of the dataset.
    count : int
        Number of classes to draw, between 1 and the number of classes.
    seed : int
        Seed of the random generator.

    Returns
    -------
    Labels
        The drawn classes, in increasing order.
    """
    classes, sizes = np.unique(labels, return_counts=True)
    if not 1 <= count <= len(classes):
        raise ValueError(
            f"{count} classes were requested but the dataset has {len(classes)}.")
    generator = np.random.default_rng(seed)
    ranking = np.lexsort((generator.random(len(classes)), sizes))
    strata = np.array_split(classes[ranking], count)
    drawn = [generator.choice(stratum) for stratum in strata]
    return np.sort(np.asarray(drawn, dtype=int64))


def keep_classes(data: LabeledVectors, classes: Labels) -> LabeledVectors:
    """Keep every vector that belongs to one of the given classes.

    Parameters
    ----------
    data : LabeledVectors
        Labeled dataset.
    classes : Labels
        Classes to keep. Classes without vectors in ``data`` are ignored, so
        the same classes can filter both a base and a separate query set.

    Returns
    -------
    LabeledVectors
        The selected vectors, in their original order.
    """
    positions = np.flatnonzero(np.isin(data.require_labels(), classes))
    return data.subset(positions)
