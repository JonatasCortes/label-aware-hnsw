"""Shared type aliases and the labeled dataset type of the HNSW core.

Vectors are stored as a float32 matrix of shape ``(n_nodes, dimension)``,
labels as an int64 array of shape ``(n_nodes,)``. A single query vector has
shape ``(dimension,)``. Node ids are int32 and counters are int64, so the
compiled kernels always receive the same dtypes.
"""

from dataclasses import dataclass

from numpy import float32, int32, int64, intp
from numpy.typing import NDArray

NodeId = int
LayerId = int
ClassLabel = int

FloatArray = NDArray[float32]
IdArray = NDArray[int32]
CountArray = NDArray[int64]
Labels = NDArray[int64]
IndexArray = NDArray[intp]


@dataclass(frozen=True, eq=False)
class LabeledVectors:
    """Vectors with one class label per vector.

    Attributes
    ----------
    vectors : FloatArray
        Matrix of shape ``(n_vectors, dimension)``.
    labels : Labels
        Class of each vector, shape ``(n_vectors,)``.
    """

    vectors: FloatArray
    labels: Labels

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("vectors must have shape (n, dimension).")
        if self.labels.shape != (len(self.vectors),):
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
        return LabeledVectors(self.vectors[indices], self.labels[indices])
