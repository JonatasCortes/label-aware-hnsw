"""Shared type aliases and value types of the HNSW core.

Vectors are stored as a float32 matrix of shape ``(n_nodes, dimension)``,
labels as an int64 array of shape ``(n_nodes,)``. A single query vector has
shape ``(dimension,)``.
"""

from typing import NamedTuple
from dataclasses import dataclass
from collections.abc import Mapping
from enum import Enum

from numpy import int64, float32, intp
from numpy.typing import NDArray

NodeId = int
LayerId = int
ClassLabel = int

FloatArray = NDArray[float32]
Labels = NDArray[int64]
IndexArray = NDArray[intp]


class Candidate(NamedTuple):
    """A node found during a search, paired with its distance to the query.

    Candidates compare by distance first and by node id second, so sorting
    a list of candidates is deterministic even when distances tie.

    Attributes
    ----------
    distance : float
        Distance between the query and the node.
    id : NodeId
        Identifier of the node in the index.
    """

    distance: float
    id: NodeId


@dataclass(frozen=True, eq=False)
class LabeledVectors:
    """Vectors with an optional class label per vector.

    Attributes
    ----------
    vectors : FloatArray
        Matrix of shape ``(n_vectors, dimension)``.
    labels : Labels | None
        Class of each vector, shape ``(n_vectors,)``. ``None`` for unlabeled
        data such as GIST or GloVe.
    """

    vectors: FloatArray
    labels: Labels | None = None

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("vectors must have shape (n, dimension).")
        if self.labels is not None and self.labels.shape != (len(self.vectors),):
            raise ValueError("labels must have one entry per vector.")

    def __len__(self) -> int:
        return len(self.vectors)

    def subset(self, indices: IndexArray) -> "LabeledVectors":
        """Return the rows at ``indices``, in that order.

        Parameters
        ----------
        indices : IndexArray
            Positions of the rows to keep.

        Returns
        -------
        LabeledVectors
            New dataset with the selected vectors and their labels.
        """
        labels = None if self.labels is None else self.labels[indices]
        return LabeledVectors(self.vectors[indices], labels)

    def require_labels(self) -> Labels:
        """Return the labels, failing when the dataset has none."""
        if self.labels is None:
            raise ValueError("this operation requires a labeled dataset.")
        return self.labels


class ClassGroup(Enum):
    """Size bucket of a class: the smallest, middle or largest third of the classes."""

    FEW = "few"
    MEDIUM = "medium"
    MANY = "many"


@dataclass(frozen=True)
class GroupRecall:
    """Mean recall of the queries that belong to one class group.

    Attributes
    ----------
    recall : float
        Mean recall of the queries of the group.
    queries : int
        How many queries the mean was computed from.
    """

    recall: float
    queries: int


@dataclass(frozen=True)
class RecallReport:
    """Recall of a whole query set, with the breakdown by class group.

    Attributes
    ----------
    overall : float
        Mean recall of all queries.
    by_group : Mapping[ClassGroup, GroupRecall]
        Mean recall of each group that has at least one query.
    """

    overall: float
    by_group: Mapping[ClassGroup, GroupRecall]
