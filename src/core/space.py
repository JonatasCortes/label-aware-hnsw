"""Vector storage and distance computation with automatic step counting."""

from collections.abc import Sequence
from enum import Enum

import numpy as np
from numpy import float32, intp

from src.core.stats import SearchStats
from src.core.types import FloatArray, NodeId


class Metric(Enum):
    """Supported distance metrics.

    ``EUCLIDEAN`` is the squared Euclidean distance, which keeps the same
    ordering as the true distance without computing a square root.
    ``COSINE`` is ``1 - cosine similarity``.
    """

    EUCLIDEAN = "euclidean"
    COSINE = "cosine"


class Space:
    """Stores the indexed vectors and measures distances between them.

    Every distance computed through this class is counted in ``stats``, so
    no other module needs to count steps by itself. For the cosine metric,
    vectors are normalized when stored, which turns each distance into a
    single dot product.

    Parameters
    ----------
    dimension : int
        Number of components of each vector.
    metric : Metric
        Distance used to compare vectors.
    """

    __INITIAL_CAPACITY = 1024

    def __init__(self, dimension: int, metric: Metric) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0.")
        self.__dimension = dimension
        self.__metric = metric
        self.__buffer: FloatArray = np.empty(
            (self.__INITIAL_CAPACITY, dimension), dtype=float32)
        self.__size = 0
        self.__stats = SearchStats()

    def __len__(self) -> int:
        return self.__size

    @property
    def dimension(self) -> int:
        """Return the number of components of each vector."""
        return self.__dimension

    @property
    def stats(self) -> SearchStats:
        """Return the counters updated by every distance computation."""
        return self.__stats

    def add(self, vectors: FloatArray) -> range:
        """Store new vectors and return the ids assigned to them.

        Parameters
        ----------
        vectors : FloatArray
            Matrix of shape ``(n_vectors, dimension)``.

        Returns
        -------
        range
            Ids of the stored vectors, in the same order as the rows.
        """
        batch = np.asarray(vectors, dtype=float32)
        if batch.ndim != 2 or batch.shape[1] != self.__dimension:
            raise ValueError(
                f"vectors must have shape (n, {self.__dimension}).")
        if self.__metric is Metric.COSINE:
            batch = self.__normalize_rows(batch)

        start = self.__size
        stop = start + len(batch)
        self.__ensure_capacity(stop)
        self.__buffer[start:stop] = batch
        self.__size = stop
        return range(start, stop)

    def prepare_query(self, query: FloatArray) -> FloatArray:
        """Convert a query into the form expected by ``distances_to``.

        Parameters
        ----------
        query : FloatArray
            Vector of shape ``(dimension,)``.

        Returns
        -------
        FloatArray
            The query, normalized when the metric is cosine.
        """
        prepared = np.asarray(query, dtype=float32)
        if prepared.shape != (self.__dimension,):
            raise ValueError(f"query must have shape ({self.__dimension},).")
        if self.__metric is Metric.COSINE:
            return self.__normalize_rows(prepared[np.newaxis, :])[0]
        return prepared

    def vector(self, node_id: NodeId) -> FloatArray:
        """Return the stored vector of a node (already prepared)."""
        if not 0 <= node_id < self.__size:
            raise IndexError(f"node id {node_id} is not stored.")
        return self.__buffer[node_id]

    def distances_to(self, query: FloatArray, node_ids: Sequence[NodeId]) -> FloatArray:
        """Measure the distance from a prepared query to several nodes.

        Counts one distance computation per node. The ids must have been
        returned by ``add``.

        Parameters
        ----------
        query : FloatArray
            Vector returned by ``prepare_query`` or ``vector``.
        node_ids : Sequence[NodeId]
            Nodes to compare against the query.

        Returns
        -------
        FloatArray
            One distance per node, in the same order as ``node_ids``.
        """
        self.__stats.record_distances(len(node_ids))
        candidates = self.__buffer[np.asarray(node_ids, dtype=intp)]
        if self.__metric is Metric.COSINE:
            return (1.0 - candidates @ query).astype(float32, copy=False)
        differences = candidates - query
        return np.einsum("ij,ij->i", differences, differences)

    def distance_between(self, first_id: NodeId, second_id: NodeId) -> float:
        """Measure the distance between two stored nodes (counts as one)."""
        distances = self.distances_to(self.vector(first_id), [second_id])
        return float(distances[0])

    def __ensure_capacity(self, required: int) -> None:
        capacity = len(self.__buffer)
        if required <= capacity:
            return
        while capacity < required:
            capacity *= 2
        grown: FloatArray = np.empty((capacity, self.__dimension),
                                     dtype=float32)
        grown[:self.__size] = self.__buffer[:self.__size]
        self.__buffer = grown

    @staticmethod
    def __normalize_rows(matrix: FloatArray) -> FloatArray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0, 1.0, norms)
        return (matrix / safe_norms).astype(float32, copy=False)
