"""Public interface of the index: build it and query it."""

from collections.abc import Sequence
from dataclasses import dataclass

from src.config import IndexConfig, SearchConfig
from src.core.graph import LayeredGraph
from src.core.insertion import NodeInserter
from src.core.search import LayerSearcher
from src.core.space import Space
from src.core.stats import SearchStats
from src.core.types import Candidate, FloatArray, Labels, NodeId
from src.policies.base import LevelPolicy


@dataclass(frozen=True)
class QueryResult:
    """Answer of one query together with the work it took.

    Attributes
    ----------
    neighbors : tuple[Candidate, ...]
        Nearest nodes found, closest first. With the Euclidean metric the
        distances are squared.
    stats : SearchStats
        Steps spent by this query only.
    """

    neighbors: tuple[Candidate, ...]
    stats: SearchStats

    @property
    def ids(self) -> list[NodeId]:
        """Return the ids of the neighbors, closest first."""
        return [neighbor.id for neighbor in self.neighbors]


class HnswIndex:
    """Approximate nearest neighbor index built on a layered graph.

    The index is the same for every algorithm: what changes is the level
    policy received at creation. Vectors can be added at any time, in any
    number of batches.

    Each ``add`` and each ``query`` starts counting steps from zero, so the
    stats of one operation never mix with another. Because the counters are
    shared, an index must not be used from several threads at once.

    Parameters
    ----------
    config : IndexConfig
        Build settings.
    policy : LevelPolicy
        Rule that decides the top layer of each node.
    """

    def __init__(self, config: IndexConfig, policy: LevelPolicy) -> None:
        self.__config = config
        self.__requires_labels = policy.requires_labels
        self.__space = Space(config.dimension, config.metric)
        self.__graph = LayeredGraph()
        self.__inserter = NodeInserter(config, self.__graph,
                                       self.__space, policy)
        self.__searcher = LayerSearcher(self.__graph, self.__space)
        self.__build_stats = SearchStats()

    def __len__(self) -> int:
        return len(self.__space)

    @property
    def build_stats(self) -> SearchStats:
        """Return the steps spent by every ``add`` so far, summed."""
        return self.__build_stats.copy()

    def layer_sizes(self) -> tuple[int, ...]:
        """Return how many nodes each layer holds, from layer 0 upwards."""
        return tuple(self.__graph.layer_size(layer_id)
                     for layer_id in range(self.__graph.top_layer + 1))

    def add(self, vectors: FloatArray, labels: Labels | None = None) -> range:
        """Insert vectors into the index, one node at a time.

        Parameters
        ----------
        vectors : FloatArray
            Matrix of shape ``(n_vectors, dimension)``.
        labels : Labels | None, default None
            Class of each vector. Required by label-aware policies and
            ignored by the classic one.

        Returns
        -------
        range
            Ids assigned to the vectors, in the same order as the rows.
        """
        if labels is not None and len(labels) != len(vectors):
            raise ValueError("labels and vectors must have the same length.")

        if self.__requires_labels and labels is None:
            raise ValueError("this policy requires a label for each vector.")

        self.__space.stats.reset()
        node_ids = self.__space.add(vectors)
        for position, node_id in enumerate(node_ids):
            label = None if labels is None else int(labels[position])
            self.__inserter.insert(node_id, label)
        self.__build_stats = self.__build_stats + self.__space.stats
        return node_ids

    def query(self, vector: FloatArray, search: SearchConfig) -> QueryResult:
        """Find the approximate nearest neighbors of a vector.

        Parameters
        ----------
        vector : FloatArray
            Query of shape ``(dimension,)``.
        search : SearchConfig
            How many neighbors to return and how thoroughly to look.

        Returns
        -------
        QueryResult
            Neighbors found and the steps this query took.
        """
        entry_point = self.__graph.entry_point
        if entry_point is None:
            raise ValueError("the index is empty.")

        self.__space.stats.reset()
        prepared = self.__space.prepare_query(vector)
        entry_id = self.__searcher.descend(
            prepared, entry_point, self.__graph.top_layer, 1)
        found = self.__searcher.search_layer(
            prepared, [entry_id], search.candidates, 0)
        return QueryResult(tuple(found[:search.neighbors]),
                           self.__space.stats.copy())

    def query_many(self, vectors: Sequence[FloatArray], search: SearchConfig) -> list[QueryResult]:
        """Run ``query`` for each vector, keeping separate stats for each."""
        return [self.query(vector, search) for vector in vectors]
