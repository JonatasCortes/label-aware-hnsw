"""Shared type aliases and value types of the HNSW core.

Vectors are stored as a float32 matrix of shape ``(n_nodes, dimension)``,
labels as an int64 array of shape ``(n_nodes,)``. A single query vector has
shape ``(dimension,)``.
"""

from typing import NamedTuple

from numpy import int64, float32
from numpy.typing import NDArray

NodeId = int
LayerId = int
ClassLabel = int

FloatArray = NDArray[float32]
Labels = NDArray[int64]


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
