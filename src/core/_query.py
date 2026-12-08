"""Batches of queries against the layered graph, answered in single compiled calls."""

import numpy as np
from numpy import float32, int32

from src.core._graph import ENTRY, TOP_LAYER, GraphArrays
from src.core._jit import kernel
from src.core._search import Workspace, descend, search_layer
from src.core.results import BOTTOM, DESCENT, SearchResult, new_query_counters
from src.core.types import CountArray, FloatArray, IdArray, NodeId


def run_queries(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, queries: FloatArray, neighbors: int, candidates: int, metric_code: int) -> SearchResult:
    """Answer many queries with the full search: descent, then layer 0.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph to search, with at least one node.
    workspace : Workspace
        Scratch arrays, with room for ``candidates`` candidates.
    queries : FloatArray
        Matrix of prepared queries, shape ``(n_queries, dimension)``.
    neighbors : int
        How many nearest neighbors to return for each query.
    candidates : int
        Size of the candidate list in layer 0.
    metric_code : int
        Distance formula, from ``Metric.code``.

    Returns
    -------
    SearchResult
        Neighbors found, entry nodes and the steps of each phase.
    """
    ids, distances, entries, counters = _allocate(len(queries), neighbors)
    answer_queries(vectors, graph, workspace, queries, neighbors, candidates,
                   metric_code, ids, distances, entries, counters)
    return SearchResult(ids, distances, entries, counters)


def run_from_starts(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, queries: FloatArray, starts: IdArray, neighbors: int, candidates: int, metric_code: int) -> SearchResult:
    """Answer many queries searching only layer 0, each from a given node.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph to search.
    workspace : Workspace
        Scratch arrays, with room for ``candidates`` candidates.
    queries : FloatArray
        Matrix of prepared queries, shape ``(n_queries, dimension)``.
    starts : IdArray
        Node where the search of each query starts, valid node ids.
    neighbors : int
        How many nearest neighbors to return for each query.
    candidates : int
        Size of the candidate list in layer 0.
    metric_code : int
        Distance formula, from ``Metric.code``.

    Returns
    -------
    SearchResult
        Neighbors found and the steps of the bottom search. ``entry_ids``
        equals ``starts`` and the descent counters are zero.
    """
    ids, distances, entries, counters = _allocate(len(queries), neighbors)
    entries[:] = starts
    answer_from_starts(vectors, graph, workspace, queries, entries, neighbors,
                       candidates, metric_code, ids, distances, counters)
    return SearchResult(ids, distances, entries, counters)


def _allocate(count: int, neighbors: int) -> tuple[IdArray, FloatArray, IdArray, CountArray]:
    return (np.empty((count, neighbors), dtype=int32),
            np.empty((count, neighbors), dtype=float32),
            np.empty(count, dtype=int32),
            new_query_counters(count))


@kernel
def answer_queries(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, queries: FloatArray, neighbors: int, candidates: int, metric_code: int, ids: IdArray, distances: FloatArray, entries: IdArray, counters: CountArray) -> None:
    """Fill the answer arrays of every query with the full search.

    Each query walks down from the entry point to layer 1 keeping only the
    closest node of each layer, then searches layer 0 from the node where it
    arrived with the full candidate list.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph to search, with at least one node.
    workspace : Workspace
        Scratch arrays, with room for ``candidates`` candidates.
    queries : FloatArray
        Matrix of prepared queries, shape ``(n_queries, dimension)``.
    neighbors : int
        How many nearest neighbors to return for each query.
    candidates : int
        Size of the candidate list in layer 0.
    metric_code : int
        Distance formula, from ``Metric.code``.
    ids : IdArray
        Output matrix of shape ``(n_queries, neighbors)``.
    distances : FloatArray
        Output matrix of the same shape.
    entries : IdArray
        Output vector: the layer-0 entry node of each query.
    counters : CountArray
        Zeroed array of shape ``(n_queries, 2, counters_size)``.
    """
    entry_id = int(graph.state[ENTRY])
    top_layer = int(graph.state[TOP_LAYER])
    for position in range(len(queries)):
        query = queries[position]
        start_id = descend(vectors, graph, workspace, query, entry_id,
                           top_layer, 1, metric_code,
                           counters[position, DESCENT])
        entries[position] = start_id
        search_bottom(vectors, graph, workspace, query, start_id, neighbors,
                      candidates, metric_code, counters[position, BOTTOM],
                      ids[position], distances[position])


@kernel
def answer_from_starts(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, queries: FloatArray, starts: IdArray, neighbors: int, candidates: int, metric_code: int, ids: IdArray, distances: FloatArray, counters: CountArray) -> None:
    """Fill the answer arrays of every query searching only layer 0.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph to search.
    workspace : Workspace
        Scratch arrays, with room for ``candidates`` candidates.
    queries : FloatArray
        Matrix of prepared queries, shape ``(n_queries, dimension)``.
    starts : IdArray
        Node where the search of each query starts.
    neighbors : int
        How many nearest neighbors to return for each query.
    candidates : int
        Size of the candidate list in layer 0.
    metric_code : int
        Distance formula, from ``Metric.code``.
    ids : IdArray
        Output matrix of shape ``(n_queries, neighbors)``.
    distances : FloatArray
        Output matrix of the same shape.
    counters : CountArray
        Zeroed array of shape ``(n_queries, 2, counters_size)``. Only the
        bottom phase is filled.
    """
    for position in range(len(queries)):
        search_bottom(vectors, graph, workspace, queries[position],
                      int(starts[position]), neighbors, candidates,
                      metric_code, counters[position, BOTTOM],
                      ids[position], distances[position])


@kernel
def search_bottom(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, query: FloatArray, start_id: NodeId, neighbors: int, candidates: int, metric_code: int, counters: CountArray, ids: IdArray, distances: FloatArray) -> None:
    """Search layer 0 from one node and copy the closest ``neighbors`` nodes.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph to search.
    workspace : Workspace
        Scratch arrays, with room for ``candidates`` candidates.
    query : FloatArray
        Prepared query vector.
    start_id : NodeId
        Node where the search starts.
    neighbors : int
        How many nearest neighbors to copy.
    candidates : int
        Size of the candidate list.
    metric_code : int
        Distance formula, from ``Metric.code``.
    counters : CountArray
        Counter vector of this query and phase.
    ids : IdArray
        Output row of ``neighbors`` ids, padded with ``-1``.
    distances : FloatArray
        Output row of distances, padded with infinity.
    """
    found = search_layer(vectors, graph, workspace, query, start_id,
                         candidates, 0, metric_code, counters)
    for rank in range(neighbors):
        if rank < found:
            ids[rank] = workspace.result_ids[rank]
            distances[rank] = workspace.result_distances[rank]
        else:
            ids[rank] = -1
            distances[rank] = np.inf
