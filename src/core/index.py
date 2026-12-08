"""Public interface of the index: build it, search it and read its structure."""

import numpy as np
from numpy import float32, int32

from src.core._distance import Metric, prepare_vectors
from src.core._graph import SIZE, TOP_LAYER, layer_sizes, new_graph, reserve_slots
from src.core._insert import InsertSettings, insert_batch
from src.core._query import run_from_starts, run_queries
from src.core._search import enlarge_results, new_workspace
from src.core.config import IndexConfig, SearchConfig
from src.core.policy import LabelAwarePolicy
from src.core.results import BuildStats, SearchResult, new_counters
from src.core.structure import GraphSnapshot, take_snapshot
from src.core.types import FloatArray, IdArray, Labels


class HnswIndex:
    """Approximate nearest neighbor index built on a layered graph.

    The top layer of each node is drawn by a ``LabelAwarePolicy``. With
    ``alpha = 0`` the policy is the original HNSW, so one index covers every
    algorithm compared. Vectors can be added at any time, in any number of
    batches, until the capacity is reached; the result does not depend on how
    the vectors are split into batches. The memory of the vectors and of
    layer 0 is allocated at creation.

    Parameters
    ----------
    config : IndexConfig
        Build settings.
    policy : LabelAwarePolicy
        Rule that decides the top layer of each node. Its ``max_neighbors``
        should equal ``config.max_neighbors``.
    capacity : int
        Maximum number of vectors the index will hold.
    """

    def __init__(self, config: IndexConfig, policy: LabelAwarePolicy, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1.")
        self.__dimension = config.dimension
        self.__metric = config.metric
        self.__capacity = capacity
        self.__policy = policy
        self.__vectors: FloatArray = np.empty(
            (capacity, config.dimension), dtype=float32)
        self.__graph = new_graph(capacity, config.max_neighbors,
                                 config.neighbors_limit(0))
        self.__settings = InsertSettings(
            config.max_neighbors, config.candidates_limit(0),
            config.candidates_limit(1), config.metric.code)
        self.__workspace = new_workspace(
            capacity, max(self.__settings.candidates_bottom,
                          self.__settings.candidates_upper))
        self.__build_stats = BuildStats()

    def __len__(self) -> int:
        return int(self.__graph.state[SIZE])

    @property
    def build_stats(self) -> BuildStats:
        """Return the work of every ``add`` so far, summed."""
        return self.__build_stats

    def layer_sizes(self) -> tuple[int, ...]:
        """Return how many nodes each layer holds, from layer 0 upwards."""
        return layer_sizes(self.__graph)

    def add(self, vectors: FloatArray, labels: Labels) -> range:
        """Insert vectors into the index, one node at a time, in the order given.

        Parameters
        ----------
        vectors : FloatArray
            Matrix of shape ``(n_vectors, dimension)``.
        labels : Labels
            Class of each vector, shape ``(n_vectors,)``.

        Returns
        -------
        range
            Node ids assigned to the vectors, in the same order as the rows.

        Raises
        ------
        ValueError
            When the shapes do not match or the capacity would be exceeded.
        """
        if vectors.ndim != 2 or vectors.shape[1] != self.__dimension:
            raise ValueError(
                f"vectors must have shape (n, {self.__dimension}).")
        if len(labels) != len(vectors):
            raise ValueError("labels and vectors must have the same length.")
        start = len(self)
        stop = start + len(vectors)
        if stop > self.__capacity:
            raise ValueError(
                f"adding {len(vectors)} vectors exceeds the capacity of "
                f"{self.__capacity}.")

        self.__vectors[start:stop] = prepare_vectors(vectors, self.__metric)
        top_layers = self.__policy.assign_top_layers(labels)
        self.__graph = reserve_slots(self.__graph, int(top_layers.sum()))
        counters = new_counters()
        insert_batch(self.__vectors, self.__graph, self.__workspace, start,
                     top_layers, self.__settings, counters)
        layers = int(self.__graph.state[TOP_LAYER]) + 1
        self.__build_stats = (self.__build_stats
                              + BuildStats.from_counters(counters, layers))
        return range(start, stop)

    def search(self, queries: FloatArray, config: SearchConfig) -> SearchResult:
        """Find the approximate nearest neighbors of many queries.

        Each query descends from the entry point through the upper layers,
        keeping only the closest node of each, and then searches layer 0 from
        the node where it arrived.

        Parameters
        ----------
        queries : FloatArray
            Matrix of queries, shape ``(n_queries, dimension)``.
        config : SearchConfig
            How many neighbors to return and the candidate list size.

        Returns
        -------
        SearchResult
            Neighbors found, layer-0 entry nodes and the steps of each phase.
        """
        prepared = self.__prepare_queries(queries, config)
        return run_queries(self.__vectors, self.__graph, self.__workspace,
                           prepared, config.neighbors, config.candidates,
                           self.__metric.code)

    def search_from(self, queries: FloatArray, starts: IdArray, config: SearchConfig) -> SearchResult:
        """Search only layer 0, starting each query from a given node.

        There is no descent. Starting from the entry point gives a search
        without hierarchy; starting from the exact nearest neighbor gives the
        best possible start.

        Parameters
        ----------
        queries : FloatArray
            Matrix of queries, shape ``(n_queries, dimension)``.
        starts : IdArray
            Node id where the search of each query starts, shape
            ``(n_queries,)``.
        config : SearchConfig
            How many neighbors to return and the candidate list size.

        Returns
        -------
        SearchResult
            Neighbors found and the steps of layer 0. ``entry_ids`` equals
            ``starts`` and the descent counters are zero.

        Raises
        ------
        ValueError
            When ``starts`` does not have one valid node id per query.
        """
        prepared = self.__prepare_queries(queries, config)
        if starts.shape != (len(prepared),):
            raise ValueError("starts must have one node id per query.")
        if len(starts) > 0 and (int(starts.min()) < 0
                                or int(starts.max()) >= len(self)):
            raise ValueError(f"starts must be node ids in [0, {len(self)}).")
        return run_from_starts(self.__vectors, self.__graph, self.__workspace,
                               prepared, starts.astype(int32, copy=False),
                               config.neighbors, config.candidates,
                               self.__metric.code)

    def snapshot(self, include_bottom_links: bool = False) -> GraphSnapshot:
        """Copy the structure of the graph.

        Parameters
        ----------
        include_bottom_links : bool, default False
            Whether to copy the links of layer 0, which take
            ``2 * max_neighbors`` ids per node.

        Returns
        -------
        GraphSnapshot
            Top layers, entry point, links of the upper layers, in-degree and
            reachability in layer 0.

        Raises
        ------
        ValueError
            When the index is empty.
        """
        if len(self) == 0:
            raise ValueError("the index is empty.")
        return take_snapshot(self.__graph, include_bottom_links)

    def __prepare_queries(self, queries: FloatArray, config: SearchConfig) -> FloatArray:
        if len(self) == 0:
            raise ValueError("the index is empty.")
        if queries.ndim != 2 or queries.shape[1] != self.__dimension:
            raise ValueError(
                f"queries must have shape (n, {self.__dimension}).")
        self.__workspace = enlarge_results(self.__workspace, config.candidates)
        return prepare_vectors(queries, self.__metric)


def warm_up() -> None:
    """Compile every kernel by building, searching and reading a tiny index.

    Compiled code is cached on disk, so calling this once in the main process
    before starting worker processes makes the workers load it instead of
    compiling it at the same time.
    """
    for metric in Metric:
        config = IndexConfig(2, metric, 2, 2)
        generator = np.random.default_rng(0)
        vectors = generator.random((16, 2)).astype(float32)
        labels: Labels = np.arange(16, dtype=np.int64) % 3
        index = HnswIndex(config, LabelAwarePolicy(2, 0.5), 16)
        index.add(vectors, labels)
        search = SearchConfig(1, 2)
        index.search(vectors[:2], search)
        index.search_from(vectors[:2], np.zeros(2, dtype=int32), search)
        index.snapshot(include_bottom_links=True)
