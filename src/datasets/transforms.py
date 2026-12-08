"""Transformations: which base and query rows of a dataset an experiment uses.

Each transformation is a pure function ``(dataset, generator, **params) ->
Selection`` registered by name. It reads only the labels and the split, never
the vectors, so it is fast even on memory-mapped data. All its randomness
comes from ``generator``, the data stream of the replicate.

Adding a transformation means adding a function here decorated with
``@register("name")``; experiments then refer to it by that name.
"""

from collections.abc import Callable

import numpy as np
from numpy import int32, int64

from src.core.types import IdArray, Labels
from src.datasets._registry import Registry
from src.datasets.dataset import Dataset, Selection, random_ranks_within_class

Transform = Callable[..., Selection]

_TRANSFORMS: Registry[Transform] = Registry("transformation")
register = _TRANSFORMS.register


def transform(name: str) -> Transform:
    """Return the transformation registered under ``name``.

    Raises
    ------
    KeyError
        When no transformation has that name.
    """
    return _TRANSFORMS.get(name)


def transform_names() -> tuple[str, ...]:
    """Return the names of every registered transformation."""
    return _TRANSFORMS.names()


@register("all")
def all_rows(dataset: Dataset, generator: np.random.Generator) -> Selection:
    """Keep the whole base split and the whole query split.

    Parameters
    ----------
    dataset : Dataset
        Dataset to select from.
    generator : np.random.Generator
        Unused; part of the common signature.

    Returns
    -------
    Selection
        Every base and query row.
    """
    del generator
    return dataset.split()


@register("stratified_classes")
def stratified_classes(dataset: Dataset, generator: np.random.Generator, *, count: int) -> Selection:
    """Keep ``count`` classes that span the distribution of class sizes.

    Classes are sorted by base size (ties in random order), cut into
    ``count`` strata with as equal a number of classes as possible, and one
    class is drawn from each stratum. Every base and query row of the chosen
    classes is kept, so the subset keeps the shape of the size distribution
    and the mean class size.

    Parameters
    ----------
    dataset : Dataset
        Dataset to select from.
    generator : np.random.Generator
        Data stream of the replicate.
    count : int
        Number of classes, between 1 and the number of base classes.

    Returns
    -------
    Selection
        Base and query rows of the chosen classes.
    """
    base_labels = dataset.labels[~dataset.is_query]
    classes, sizes = np.unique(base_labels, return_counts=True)
    if not 1 <= count <= len(classes):
        raise ValueError(f"count must be between 1 and {len(classes)}.")
    ranking = np.lexsort((generator.random(len(classes)), sizes))
    strata = np.array_split(classes[ranking], count)
    chosen: Labels = np.array([generator.choice(stratum) for stratum in strata], dtype=int64)
    keep = np.isin(dataset.labels, chosen)
    return Selection(np.flatnonzero(keep & ~dataset.is_query).astype(int32),
                     np.flatnonzero(keep & dataset.is_query).astype(int32))


@register("matched_long_tail")
def matched_long_tail(dataset: Dataset, generator: np.random.Generator, *, ratio: float, total: int) -> Selection:
    """Subsample the base into an exponential long tail of fixed total size.

    Classes are ranked at random; the class of rank ``k`` (``k = 0 ... C-1``)
    keeps ``round(m * ratio ** (-k / (C - 1)))`` of its base rows, chosen at
    random. The largest class size ``m`` is the one whose total is closest
    to ``total``, so every imbalance ratio gives about the same base size.
    Queries are kept unchanged.

    Parameters
    ----------
    dataset : Dataset
        Dataset whose base classes have about the same size.
    generator : np.random.Generator
        Data stream of the replicate.
    ratio : float
        Size of the largest class over the size of the smallest, at least 1.
    total : int
        Target number of base rows.

    Returns
    -------
    Selection
        The subsampled base and every query.

    Notes
    -----
    With 100 classes of 500 rows and ``total = 10899``, ``m`` is 500, 278
    and 109 for ratios 100, 10 and 1.
    """
    if ratio < 1.0:
        raise ValueError("ratio must be at least 1.")
    base_ids = np.flatnonzero(~dataset.is_query)
    base_labels = dataset.labels[base_ids]
    classes, inverse, sizes = np.unique(base_labels, return_inverse=True, return_counts=True)
    largest = _largest_class_size(len(classes), ratio, total, int(sizes.min()))
    targets = _profile(largest, len(classes), ratio)[generator.permutation(len(classes))]
    rank_in_class = random_ranks_within_class(base_labels, generator)
    kept: IdArray = base_ids[rank_in_class < targets[inverse]].astype(int32)
    return Selection(kept, np.flatnonzero(dataset.is_query).astype(int32))


def _profile(largest: int, classes: int, ratio: float) -> Labels:
    step = 1.0 / (classes - 1) if classes > 1 else 0.0
    exponents = np.arange(classes) * step
    sizes: Labels = np.floor(largest * ratio ** -exponents + 0.5).astype(int64)
    return sizes


def _largest_class_size(classes: int, ratio: float, total: int, available: int) -> int:
    candidates = np.arange(1, available + 1)
    totals = np.array([_profile(int(size), classes, ratio).sum() for size in candidates])
    best = int(candidates[np.argmin(np.abs(totals - total))])
    if _profile(best, classes, ratio).min() < 1:
        raise ValueError("the profile leaves a class without base rows; "
                         "lower the ratio or raise the total.")
    return best

