"""Layered adjacency storage of the HNSW graph, kept in plain arrays."""

from typing import NamedTuple

import numpy as np
from numpy import int32, int64

from src.core._jit import kernel
from src.core.types import CountArray, IdArray, LayerId, NodeId

ENTRY = 0
TOP_LAYER = 1
SIZE = 2
SLOTS = 3
STATE_SIZE = 4
NO_NODE = -1
INITIAL_SLOTS = 1024


class GraphArrays(NamedTuple):
    """Every array that makes up the graph, so kernels receive a single value.

    Layers are nested: a node whose top layer is ``t`` is present in layers
    ``0`` to ``t``. Links are directed, so a node can list a neighbor that
    does not list it back. Layer 0 has one row per node. Layers 1 and above
    share one matrix: a node with top layer ``t`` owns ``t`` consecutive rows
    there, one for each of its upper layers, starting at ``slot_offsets``.

    Attributes
    ----------
    links0 : IdArray
        Neighbors in layer 0, shape ``(capacity, bottom_links)``.
    counts0 : IdArray
        How many entries of each row of ``links0`` are in use.
    upper_links : IdArray
        Neighbors in layers 1 and above, shape ``(slots, max_neighbors)``.
    upper_counts : IdArray
        How many entries of each row of ``upper_links`` are in use.
    slot_offsets : IdArray
        First row of ``upper_links`` owned by each node.
    top_layers : IdArray
        Top layer of each node.
    state : CountArray
        Entry point, top layer, node count and used rows of ``upper_links``,
        at the positions ``ENTRY``, ``TOP_LAYER``, ``SIZE`` and ``SLOTS``.
    """

    links0: IdArray
    counts0: IdArray
    upper_links: IdArray
    upper_counts: IdArray
    slot_offsets: IdArray
    top_layers: IdArray
    state: CountArray


def new_graph(capacity: int, max_neighbors: int, bottom_links: int) -> GraphArrays:
    """Allocate an empty graph.

    Parameters
    ----------
    capacity : int
        Maximum number of nodes the graph can hold.
    max_neighbors : int
        Neighbors per node in layers 1 and above.
    bottom_links : int
        Neighbors per node in layer 0.

    Returns
    -------
    GraphArrays
        Graph with no nodes, entry point ``NO_NODE`` and top layer ``-1``.
    """
    state = np.zeros(STATE_SIZE, dtype=int64)
    state[ENTRY] = NO_NODE
    state[TOP_LAYER] = -1
    return GraphArrays(
        np.zeros((capacity, bottom_links), dtype=int32),
        np.zeros(capacity, dtype=int32),
        np.zeros((INITIAL_SLOTS, max_neighbors), dtype=int32),
        np.zeros(INITIAL_SLOTS, dtype=int32),
        np.zeros(capacity, dtype=int32),
        np.zeros(capacity, dtype=int32),
        state)


def reserve_slots(graph: GraphArrays, extra: int) -> GraphArrays:
    """Make sure the upper layers have room for rows about to be registered.

    The matrix of the upper layers is small, so it grows by doubling here,
    outside the kernels, and the arrays the kernels receive never change
    size while they run.

    Parameters
    ----------
    graph : GraphArrays
        Graph to grow.
    extra : int
        Rows that the next nodes will need, which is the sum of their top
        layers.

    Returns
    -------
    GraphArrays
        The same graph when it already has room, otherwise a copy with larger
        upper arrays. Callers must keep the returned value.
    """
    needed = int(graph.state[SLOTS]) + extra
    current = len(graph.upper_links)
    if needed <= current:
        return graph
    size = max(needed, 2 * current)
    links = np.zeros((size, graph.upper_links.shape[1]), dtype=int32)
    counts = np.zeros(size, dtype=int32)
    links[:current] = graph.upper_links
    counts[:current] = graph.upper_counts
    return GraphArrays(graph.links0, graph.counts0, links, counts,
                       graph.slot_offsets, graph.top_layers, graph.state)


def layer_sizes(graph: GraphArrays) -> tuple[int, ...]:
    """Return how many nodes each layer holds, from layer 0 upwards.

    Parameters
    ----------
    graph : GraphArrays
        Graph to read.

    Returns
    -------
    tuple[int, ...]
        Empty when the graph has no nodes.
    """
    size = int(graph.state[SIZE])
    if size == 0:
        return ()
    per_top_layer = np.bincount(graph.top_layers[:size])
    at_or_above = np.cumsum(per_top_layer[::-1])[::-1]
    return tuple(int(count) for count in at_or_above)


@kernel
def register_node(graph: GraphArrays, node_id: NodeId, top_layer: LayerId) -> None:
    """Add a node, with no neighbors yet, to layers ``0`` to ``top_layer``.

    When the node reaches a layer higher than any existing one, it becomes
    the entry point. The upper arrays must have been reserved beforehand.

    Parameters
    ----------
    graph : GraphArrays
        Graph that receives the node.
    node_id : NodeId
        Identifier of the new node, which is also its row in every array.
    top_layer : LayerId
        Highest layer the node will be present in.
    """
    state = graph.state
    first_slot = int(state[SLOTS])
    graph.top_layers[node_id] = top_layer
    graph.counts0[node_id] = 0
    graph.slot_offsets[node_id] = first_slot
    for offset in range(top_layer):
        graph.upper_counts[first_slot + offset] = 0
    state[SLOTS] = first_slot + top_layer
    state[SIZE] += 1
    if top_layer > state[TOP_LAYER]:
        state[TOP_LAYER] = top_layer
        state[ENTRY] = node_id


@kernel
def upper_slot(graph: GraphArrays, node_id: NodeId, layer_id: LayerId) -> int:
    """Return the row of ``upper_links`` that holds a node in a layer above 0.

    Parameters
    ----------
    graph : GraphArrays
        Graph to read.
    node_id : NodeId
        Node whose row is located.
    layer_id : LayerId
        Layer of the links, between 1 and the top layer of the node.

    Returns
    -------
    int
        Row of ``upper_links`` and ``upper_counts`` of that node and layer.
    """
    return int(graph.slot_offsets[node_id]) + layer_id - 1


@kernel
def link_row(graph: GraphArrays, node_id: NodeId, layer_id: LayerId) -> IdArray:
    """Return the row of neighbor ids of a node in a layer.

    The row is a view of the stored data, not a copy, and only the first
    ``link_count`` entries are in use.

    Parameters
    ----------
    graph : GraphArrays
        Graph to read.
    node_id : NodeId
        Node whose neighbors are read.
    layer_id : LayerId
        Layer of the links, at most the top layer of the node.

    Returns
    -------
    IdArray
        Row with room for ``link_limit`` neighbors.
    """
    if layer_id == 0:
        return graph.links0[node_id]
    return graph.upper_links[upper_slot(graph, node_id, layer_id)]


@kernel
def link_count(graph: GraphArrays, node_id: NodeId, layer_id: LayerId) -> int:
    """Return how many neighbors a node has in a layer."""
    if layer_id == 0:
        return int(graph.counts0[node_id])
    return int(graph.upper_counts[upper_slot(graph, node_id, layer_id)])


@kernel
def link_limit(graph: GraphArrays, layer_id: LayerId) -> int:
    """Return the most neighbors a node can have in a layer."""
    if layer_id == 0:
        return graph.links0.shape[1]
    return graph.upper_links.shape[1]


@kernel
def set_links(graph: GraphArrays, node_id: NodeId, layer_id: LayerId, neighbors: IdArray, count: int) -> None:
    """Replace the neighbors of a node in a layer.

    Parameters
    ----------
    graph : GraphArrays
        Graph to change.
    node_id : NodeId
        Node whose neighbors are replaced.
    layer_id : LayerId
        Layer of the links.
    neighbors : IdArray
        Array whose first ``count`` entries are the new neighbors, which
        must be present in the same layer and not exceed ``link_limit``.
    count : int
        How many entries of ``neighbors`` to store.
    """
    row = link_row(graph, node_id, layer_id)
    for position in range(count):
        row[position] = neighbors[position]
    if layer_id == 0:
        graph.counts0[node_id] = count
    else:
        graph.upper_counts[upper_slot(graph, node_id, layer_id)] = count


@kernel
def append_link(graph: GraphArrays, node_id: NodeId, layer_id: LayerId, neighbor_id: NodeId) -> None:
    """Append one neighbor to a node in a layer (directed link).

    The row must not be full.

    Parameters
    ----------
    graph : GraphArrays
        Graph to change.
    node_id : NodeId
        Node that receives the link.
    layer_id : LayerId
        Layer of the link.
    neighbor_id : NodeId
        Neighbor to append.
    """
    count = link_count(graph, node_id, layer_id)
    link_row(graph, node_id, layer_id)[count] = neighbor_id
    if layer_id == 0:
        graph.counts0[node_id] = count + 1
    else:
        graph.upper_counts[upper_slot(graph, node_id, layer_id)] = count + 1
