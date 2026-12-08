"""The values the package hands out (a dataset and a selection from it) and the label utilities shared by its modules."""

from dataclasses import dataclass

import numpy as np
from numpy import int32
from numpy.typing import NDArray

from src.core.types import FloatArray, IdArray, IndexArray, Labels

TAIL_PERCENTILE = 25.0

QueryMask = NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class Dataset:
    """Labeled vectors split into base candidates and queries.

    Rows are numbered from 0 in a fixed order. Every id stored by an
    experiment refers to this numbering, so it does not depend on the
    insertion order or on the selection.

    Attributes
    ----------
    name : str
        Name of the source the dataset comes from.
    vectors : FloatArray
        Matrix of shape ``(n, dimension)``, float32, often memory-mapped and
        read-only.
    labels : Labels
        Class of each row, int64, shape ``(n,)``.
    is_query : QueryMask
        Whether each row belongs to the query split, shape ``(n,)``.
    fingerprint : str
        Short hash of the content for a prepared dataset, or a description of
        the parameters for a generated one. Enters the identity of every job
        that uses the dataset.
    """

    name: str
    vectors: FloatArray
    labels: Labels
    is_query: QueryMask
    fingerprint: str

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("vectors must have shape (n, dimension).")
        count = len(self.vectors)
        if self.labels.shape != (count,) or self.is_query.shape != (count,):
            raise ValueError("labels and is_query need one entry per vector.")

    def __len__(self) -> int:
        return len(self.vectors)

    @property
    def dimension(self) -> int:
        """Return the number of components of each vector."""
        return int(self.vectors.shape[1])

    def split(self) -> "Selection":
        """Return the whole base split and the whole query split.

        Returns
        -------
        Selection
            Every base row and every query row, in increasing id order.
        """
        return Selection(np.flatnonzero(~self.is_query).astype(int32),
                         np.flatnonzero(self.is_query).astype(int32))


@dataclass(frozen=True, eq=False)
class Selection:
    """Rows of a dataset chosen as the base of an index and as its queries.

    Attributes
    ----------
    base_ids : IdArray
        Dataset ids of the base, int32, increasing. The insertion order is
        chosen separately, as a permutation of these positions.
    query_ids : IdArray
        Dataset ids of the queries, int32, increasing.
    """

    base_ids: IdArray
    query_ids: IdArray

    def __post_init__(self) -> None:
        for ids in (self.base_ids, self.query_ids):
            if ids.ndim != 1 or (len(ids) > 1 and not (np.diff(ids) > 0).all()):
                raise ValueError("ids must be one-dimensional and increasing.")
            ids.flags.writeable = False


def tail_classes(base_labels: Labels) -> Labels:
    """Return the classes of the tail: base size at or below the 25th percentile.

    This is the single definition of the tail, shared by the rare-last
    insertion order and by the analyses.

    Parameters
    ----------
    base_labels : Labels
        Class of every base vector.

    Returns
    -------
    Labels
        Classes whose number of base vectors is at most the 25th percentile
        of the class sizes, in increasing order.
    """
    classes, sizes = np.unique(base_labels, return_counts=True)
    threshold = np.percentile(sizes, TAIL_PERCENTILE)
    tail: Labels = classes[sizes <= threshold]
    return tail


def random_ranks_within_class(labels: Labels, generator: np.random.Generator) -> IndexArray:
    """Rank each row among the rows of its class, in a random order.

    Keeping the rows whose rank is below a per-class number draws that many
    rows of each class uniformly at random, in one vectorised step.

    Parameters
    ----------
    labels : Labels
        Class of each row.
    generator : np.random.Generator
        Source of the random order.

    Returns
    -------
    IndexArray
        For each row, how many rows of the same class come before it in the
        random order: 0 to the class size minus 1.
    """
    _, inverse, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    order = np.lexsort((generator.random(len(labels)), inverse))
    starts = np.cumsum(sizes) - sizes
    ranks: IndexArray = np.empty(len(labels), dtype=np.intp)
    ranks[order] = np.arange(len(labels)) - np.repeat(starts, sizes)
    return ranks
