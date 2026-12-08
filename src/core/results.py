"""Results of the index, and the layout of the counters they are read from.

The compiled kernels count their work in plain int64 vectors, so they can
receive them without any Python object. Position ``DISTANCES`` holds the
distance computations, ``VISITED`` the nodes reached and ``HOPS + layer`` the
nodes expanded in each layer. Searches keep two such vectors per query, one
for the descent through the upper layers (``DESCENT``) and one for the search
in layer 0 (``BOTTOM``), so the two costs can be told apart. ``SearchResult``
and ``BuildStats`` are the read-only views of these vectors handed to callers.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from src.core.types import CountArray, FloatArray, IdArray

DISTANCES = 0
VISITED = 1
HOPS = 2
MAX_LAYERS = 64
COUNTERS_SIZE = HOPS + MAX_LAYERS

DESCENT = 0
BOTTOM = 1
PHASES = 2


def new_counters() -> CountArray:
    """Create a zeroed counter vector for the kernels to increment.

    Returns
    -------
    CountArray
        Array of ``COUNTERS_SIZE`` zeros.
    """
    return np.zeros(COUNTERS_SIZE, dtype=np.int64)


def new_query_counters(count: int) -> CountArray:
    """Create zeroed counters for a batch of queries, split by search phase.

    Parameters
    ----------
    count : int
        Number of queries.

    Returns
    -------
    CountArray
        Array of shape ``(count, PHASES, COUNTERS_SIZE)``. ``[:, DESCENT]``
        receives the descent through the upper layers and ``[:, BOTTOM]`` the
        search in layer 0.
    """
    return np.zeros((count, PHASES, COUNTERS_SIZE), dtype=np.int64)


class SearchResult:
    """Answers of a batch of queries and the work each one took.

    A search has two phases. The descent walks down the upper layers keeping
    only the closest node of each one, and arrives in layer 0 at the entry
    node. The bottom search then explores layer 0 from that node with the
    full candidate list. The cost of each phase is kept apart. Searches that
    start from given nodes have no descent, so its cost is zero.

    Every array is read-only.

    Parameters
    ----------
    ids : IdArray
        Nearest nodes found, shape ``(n_queries, k)``, closest first.
    distances : FloatArray
        Distance to each returned node, aligned with ``ids``.
    entry_ids : IdArray
        Node of layer 0 where the bottom search of each query started.
    counters : CountArray
        Step counters of shape ``(n_queries, 2, counters_size)``, filled by
        the kernels. Read through the properties.

    Attributes
    ----------
    MISSING_ID : int
        Id that pads ``ids`` when a query found fewer than ``k`` nodes. Its
        distance is infinite.
    """

    MISSING_ID: ClassVar[int] = -1

    __slots__ = ("__ids", "__distances", "__entry_ids", "__counters")

    def __init__(self, ids: IdArray, distances: FloatArray, entry_ids: IdArray, counters: CountArray) -> None:
        if not (len(ids) == len(distances) == len(entry_ids) == len(counters)):
            raise ValueError("every array must have one row per query.")
        for array in (ids, distances, entry_ids, counters):
            array.flags.writeable = False
        self.__ids = ids
        self.__distances = distances
        self.__entry_ids = entry_ids
        self.__counters = counters

    def __len__(self) -> int:
        return len(self.__ids)

    @property
    def ids(self) -> IdArray:
        """Return the nearest nodes found, shape ``(n_queries, k)``, closest first."""
        return self.__ids

    @property
    def distances(self) -> FloatArray:
        """Return the distance to each returned node, aligned with ``ids``.

        With the Euclidean metric the distances are squared. With the cosine
        metric they are ``1 - cosine similarity``.
        """
        return self.__distances

    @property
    def entry_ids(self) -> IdArray:
        """Return the node of layer 0 where each bottom search started."""
        return self.__entry_ids

    @property
    def distance_computations(self) -> CountArray:
        """Return the distances computed by each query, both phases together."""
        return (self.__counters[:, DESCENT, DISTANCES]
                + self.__counters[:, BOTTOM, DISTANCES])

    @property
    def descent_distance_computations(self) -> CountArray:
        """Return the distances computed by each query in the upper layers."""
        return self.__counters[:, DESCENT, DISTANCES]

    @property
    def bottom_distance_computations(self) -> CountArray:
        """Return the distances computed by each query in layer 0."""
        return self.__counters[:, BOTTOM, DISTANCES]

    @property
    def nodes_visited(self) -> CountArray:
        """Return the nodes reached by each query, both phases together.

        A node is counted once per layer in which it was reached.
        """
        return (self.__counters[:, DESCENT, VISITED]
                + self.__counters[:, BOTTOM, VISITED])

    @property
    def bottom_nodes_visited(self) -> CountArray:
        """Return the nodes reached by each query in layer 0."""
        return self.__counters[:, BOTTOM, VISITED]

    def hops_per_layer(self, layers: int) -> CountArray:
        """Return the nodes expanded by each query in each layer.

        Parameters
        ----------
        layers : int
            Number of layers of the index.

        Returns
        -------
        CountArray
            Matrix of shape ``(n_queries, layers)``, from layer 0 upwards.
            Column 0 is the bottom search, the others the descent.
        """
        return (self.__counters[:, DESCENT, HOPS:HOPS + layers]
                + self.__counters[:, BOTTOM, HOPS:HOPS + layers])


@dataclass(frozen=True)
class BuildStats:
    """Work done while inserting nodes, summed over every insertion.

    The counters do not depend on the machine, so they compare algorithms
    fairly. Instances can be added together.

    Attributes
    ----------
    distance_computations : int
        Number of times two vectors were compared. Main cost measure.
    nodes_visited : int
        Number of nodes reached by the searches of the insertions, counted
        once per search in which they were reached.
    hops_per_layer : tuple[int, ...]
        Number of nodes expanded in each layer, from layer 0 upwards.
    """

    distance_computations: int = 0
    nodes_visited: int = 0
    hops_per_layer: tuple[int, ...] = ()

    @property
    def total_hops(self) -> int:
        """Return the number of expanded nodes summed over all layers."""
        return sum(self.hops_per_layer)

    @staticmethod
    def from_counters(counters: CountArray, layers: int) -> "BuildStats":
        """Read the stats out of a counter vector filled by the kernels.

        Parameters
        ----------
        counters : CountArray
            Vector created by ``new_counters``.
        layers : int
            Number of layers of the index.

        Returns
        -------
        BuildStats
            Independent copy of the counters.
        """
        return BuildStats(int(counters[DISTANCES]), int(counters[VISITED]),
                          tuple(int(count) for count in counters[HOPS:HOPS + layers]))

    def __add__(self, other: "BuildStats") -> "BuildStats":
        size = max(len(self.hops_per_layer), len(other.hops_per_layer))
        mine = self.hops_per_layer + (0,) * (size - len(self.hops_per_layer))
        theirs = other.hops_per_layer + (0,) * (size - len(other.hops_per_layer))
        return BuildStats(
            self.distance_computations + other.distance_computations,
            self.nodes_visited + other.nodes_visited,
            tuple(first + second for first, second in zip(mine, theirs)))
