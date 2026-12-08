"""Best-first search inside one layer of the HNSW graph, its heaps, and the greedy descent."""

from typing import NamedTuple

import numpy as np
from numpy import float32, int32

from src.core._distance import counted_distance
from src.core._graph import GraphArrays, link_count, link_row
from src.core._jit import kernel
from src.core.results import HOPS, VISITED
from src.core.types import CountArray, FloatArray, IdArray, LayerId, NodeId


class Workspace(NamedTuple):
    """Scratch arrays of the search, allocated once and reused by every search.

    Attributes
    ----------
    frontier_keys : FloatArray
        Distances of the nodes still to be expanded, as a min-heap. Each node
        enters at most once per search, so its size is the graph capacity.
    frontier_ids : IdArray
        Node ids of the frontier, aligned with ``frontier_keys``.
    best_keys : FloatArray
        Negated distances of the best nodes found so far, as a min-heap, so
        the farthest of them is on top.
    best_ids : IdArray
        Node ids of the best nodes, aligned with ``best_keys``.
    marks : IdArray
        Generation in which each node was last reached. A node counts as
        visited when its mark equals the current generation, so no set has to
        be cleared between searches.
    generation : IdArray
        One-entry array with the current generation.
    result_ids : IdArray
        Ids returned by the last search, closest first.
    result_distances : FloatArray
        Distances returned by the last search, aligned with ``result_ids``.
    """

    frontier_keys: FloatArray
    frontier_ids: IdArray
    best_keys: FloatArray
    best_ids: IdArray
    marks: IdArray
    generation: IdArray
    result_ids: IdArray
    result_distances: FloatArray


def new_workspace(capacity: int, max_candidates: int) -> Workspace:
    """Allocate the scratch arrays of the search.

    Parameters
    ----------
    capacity : int
        Maximum number of nodes of the graph.
    max_candidates : int
        Largest candidate list size (``ef``) any search will ask for.

    Returns
    -------
    Workspace
        Workspace with every node unvisited.
    """
    return Workspace(
        np.empty(capacity, dtype=float32), np.empty(capacity, dtype=int32),
        np.empty(max_candidates, dtype=float32),
        np.empty(max_candidates, dtype=int32),
        np.zeros(capacity, dtype=int32), np.zeros(1, dtype=int32),
        np.empty(max_candidates, dtype=int32),
        np.empty(max_candidates, dtype=float32))


def enlarge_results(workspace: Workspace, max_candidates: int) -> Workspace:
    """Make sure the workspace supports a larger candidate list size.

    Parameters
    ----------
    workspace : Workspace
        Workspace to enlarge.
    max_candidates : int
        Largest candidate list size (``ef``) the next searches will use.

    Returns
    -------
    Workspace
        The same workspace when it is large enough, otherwise one that shares
        its frontier and marks and has larger lists of best nodes. Callers
        must keep the returned value.
    """
    if max_candidates <= len(workspace.best_keys):
        return workspace
    return workspace._replace(
        best_keys=np.empty(max_candidates, dtype=float32),
        best_ids=np.empty(max_candidates, dtype=int32),
        result_ids=np.empty(max_candidates, dtype=int32),
        result_distances=np.empty(max_candidates, dtype=float32))


@kernel
def search_layer(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, query: FloatArray, entry_id: NodeId, candidates_limit: int, layer_id: LayerId, metric_code: int, counters: CountArray) -> int:
    """Find the closest nodes to a query inside one layer.

    The search keeps a list of the best ``candidates_limit`` nodes found so
    far and stops when the closest unexplored node is already worse than the
    worst node of that list. The answer is left in ``workspace.result_ids``
    and ``workspace.result_distances``, which the next search overwrites.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph whose layer is searched.
    workspace : Workspace
        Scratch arrays, with room for ``candidates_limit`` candidates.
    query : FloatArray
        Query prepared by ``prepare_vectors`` (or a stored vector).
    entry_id : NodeId
        Node of the layer where the search starts.
    candidates_limit : int
        Maximum number of candidates kept (the ``ef`` of the paper).
    layer_id : LayerId
        Layer being searched.
    metric_code : int
        Distance formula, from ``Metric.code``.
    counters : CountArray
        Counter array created by ``new_counters``.

    Returns
    -------
    int
        How many candidates were found, at most ``candidates_limit``.
    """
    workspace.generation[0] += 1
    generation = int(workspace.generation[0])
    marks = workspace.marks
    frontier_keys = workspace.frontier_keys
    frontier_ids = workspace.frontier_ids
    best_keys = workspace.best_keys
    best_ids = workspace.best_ids

    marks[entry_id] = generation
    counters[VISITED] += 1
    entry_distance = counted_distance(
        vectors, entry_id, query, metric_code, counters)
    frontier_size = push(frontier_keys, frontier_ids, 0,
                         entry_distance, entry_id)
    best_size = push(best_keys, best_ids, 0, -entry_distance, entry_id)

    while frontier_size > 0:
        distance = frontier_keys[0]
        node_id = int(frontier_ids[0])
        frontier_size = pop(frontier_keys, frontier_ids, frontier_size)
        if best_size >= candidates_limit and distance > -best_keys[0]:
            break
        counters[HOPS + layer_id] += 1

        neighbors = link_row(graph, node_id, layer_id)
        for position in range(link_count(graph, node_id, layer_id)):
            neighbor_id = int(neighbors[position])
            if marks[neighbor_id] == generation:
                continue
            marks[neighbor_id] = generation
            counters[VISITED] += 1
            neighbor_distance = counted_distance(
                vectors, neighbor_id, query, metric_code, counters)
            if best_size < candidates_limit:
                best_size = push(best_keys, best_ids, best_size,
                                 -neighbor_distance, neighbor_id)
            elif neighbor_distance < -best_keys[0]:
                replace_top(best_keys, best_ids, best_size,
                            -neighbor_distance, neighbor_id)
            else:
                continue
            frontier_size = push(frontier_keys, frontier_ids, frontier_size,
                                 neighbor_distance, neighbor_id)

    found = best_size
    for position in range(found - 1, -1, -1):
        workspace.result_distances[position] = -best_keys[0]
        workspace.result_ids[position] = best_ids[0]
        best_size = pop(best_keys, best_ids, best_size)
    return found


@kernel
def descend(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, query: FloatArray, entry_id: NodeId, from_layer: LayerId, to_layer: LayerId, metric_code: int, counters: CountArray) -> NodeId:
    """Walk down the layers keeping only the closest node of each one.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph to walk.
    workspace : Workspace
        Scratch arrays of the search.
    query : FloatArray
        Query prepared by ``prepare_vectors`` (or a stored vector).
    entry_id : NodeId
        Node where the walk starts, present in ``from_layer``.
    from_layer : LayerId
        First layer searched.
    to_layer : LayerId
        Last layer searched (inclusive). When it is higher than
        ``from_layer``, nothing is searched.
    metric_code : int
        Distance formula, from ``Metric.code``.
    counters : CountArray
        Counter array created by ``new_counters``.

    Returns
    -------
    NodeId
        Closest node found in the last searched layer, or ``entry_id`` when
        no layer was searched.
    """
    current_id = entry_id
    for layer_id in range(from_layer, to_layer - 1, -1):
        search_layer(vectors, graph, workspace, query, current_id, 1,
                     layer_id, metric_code, counters)
        current_id = int(workspace.result_ids[0])
    return current_id


@kernel
def push(keys: FloatArray, ids: IdArray, size: int, key: float32, node_id: NodeId) -> int:
    """Insert an entry into the heap.

    Parameters
    ----------
    keys : FloatArray
        Keys of the heap, with room for at least ``size + 1`` entries.
    ids : IdArray
        Node ids of the heap, aligned with ``keys``.
    size : int
        Number of entries currently in the heap.
    key : float32
        Key of the new entry. The entry with the smallest key is on top.
    node_id : NodeId
        Node id of the new entry.

    Returns
    -------
    int
        New size of the heap.
    """
    position = size
    while position > 0:
        parent = (position - 1) // 2
        if keys[parent] <= key:
            break
        keys[position] = keys[parent]
        ids[position] = ids[parent]
        position = parent
    keys[position] = key
    ids[position] = node_id
    return size + 1


@kernel
def pop(keys: FloatArray, ids: IdArray, size: int) -> int:
    """Remove the top entry of the heap.

    The top entry is ``keys[0]`` and ``ids[0]``; read it before calling this.

    Parameters
    ----------
    keys : FloatArray
        Keys of the heap.
    ids : IdArray
        Node ids of the heap, aligned with ``keys``.
    size : int
        Number of entries currently in the heap, at least 1.

    Returns
    -------
    int
        New size of the heap.
    """
    new_size = size - 1
    if new_size > 0:
        sift_down(keys, ids, new_size, keys[new_size], ids[new_size])
    return new_size


@kernel
def replace_top(keys: FloatArray, ids: IdArray, size: int, key: float32, node_id: NodeId) -> None:
    """Replace the top entry with a new one, in a single pass.

    Parameters
    ----------
    keys : FloatArray
        Keys of the heap.
    ids : IdArray
        Node ids of the heap, aligned with ``keys``.
    size : int
        Number of entries in the heap, at least 1. It does not change.
    key : float32
        Key of the new entry.
    node_id : NodeId
        Node id of the new entry.
    """
    sift_down(keys, ids, size, key, node_id)


@kernel
def sift_down(keys: FloatArray, ids: IdArray, size: int, key: float32, node_id: NodeId) -> None:
    """Place an entry at the root and move it down to its position.

    Parameters
    ----------
    keys : FloatArray
        Keys of the heap.
    ids : IdArray
        Node ids of the heap, aligned with ``keys``.
    size : int
        Number of entries that take part in the heap.
    key : float32
        Key of the entry being placed.
    node_id : NodeId
        Node id of the entry being placed.
    """
    position = 0
    while True:
        child = 2 * position + 1
        if child >= size:
            break
        if child + 1 < size and keys[child + 1] < keys[child]:
            child += 1
        if keys[child] >= key:
            break
        keys[position] = keys[child]
        ids[position] = ids[child]
        position = child
    keys[position] = key
    ids[position] = node_id
