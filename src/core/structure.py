"""Read-only snapshot of the structure of the graph: layers, links, in-degree and reachability."""

from dataclasses import dataclass

import numpy as np
from numpy import int32, int64
from numpy.typing import NDArray

from src.core._graph import ENTRY, SIZE, GraphArrays
from src.core._jit import kernel
from src.core.types import CountArray, IdArray, LayerId, NodeId


@dataclass(frozen=True, eq=False)
class LayerLinks:
    """Links of one layer in compressed rows: one row per node of the layer.

    The neighbors of ``nodes[i]`` are ``neighbors[offsets[i]:offsets[i + 1]]``,
    closest first. Links are directed.

    Attributes
    ----------
    layer : LayerId
        Layer the links belong to.
    nodes : IdArray
        Nodes present in the layer, in increasing id order.
    offsets : CountArray
        Start of the neighbors of each node, length ``len(nodes) + 1``.
    neighbors : IdArray
        Neighbor ids of all nodes, concatenated.
    """

    layer: LayerId
    nodes: IdArray
    offsets: CountArray
    neighbors: IdArray

    @property
    def degrees(self) -> CountArray:
        """Return how many neighbors each node of the layer has."""
        return np.diff(self.offsets)


@dataclass(frozen=True, eq=False)
class GraphSnapshot:
    """Copy of the structure of the graph at one moment, independent of the index.

    Attributes
    ----------
    entry_point : int
        Node where every search starts: the first node that reached the
        highest layer.
    top_layers : IdArray
        Top layer of every node, indexed by node id.
    upper_links : tuple[LayerLinks, ...]
        Links of layers 1 and above; ``upper_links[i]`` is layer ``i + 1``.
    bottom_in_degree : IdArray
        Number of nodes that list each node as a neighbor in layer 0.
    unreachable : IdArray
        Nodes of layer 0 that no path of links leads to from the entry
        point, in increasing order.
    bottom_links : LayerLinks | None
        Links of layer 0, only when requested, since they are large.
    """

    entry_point: int
    top_layers: IdArray
    upper_links: tuple[LayerLinks, ...]
    bottom_in_degree: IdArray
    unreachable: IdArray
    bottom_links: LayerLinks | None

    @property
    def layer_sizes(self) -> tuple[int, ...]:
        """Return how many nodes each layer holds, from layer 0 upwards."""
        return (len(self.top_layers),
                *(len(layer.nodes) for layer in self.upper_links))


def take_snapshot(graph: GraphArrays, include_bottom_links: bool) -> GraphSnapshot:
    """Copy the structure of a graph into a ``GraphSnapshot``.

    Parameters
    ----------
    graph : GraphArrays
        Graph to read, with at least one node.
    include_bottom_links : bool
        Whether to copy the links of layer 0 as well.

    Returns
    -------
    GraphSnapshot
        Snapshot whose arrays are read-only copies.
    """
    size = int(graph.state[SIZE])
    entry = int(graph.state[ENTRY])
    top_layers: IdArray = graph.top_layers[:size].copy()
    links0 = graph.links0[:size]
    counts0 = graph.counts0[:size]
    in_use = _used_slots(counts0, links0.shape[1])

    in_degree: IdArray = np.bincount(links0[in_use], minlength=size).astype(int32)
    reachable = _reachable_from(graph.links0, graph.counts0, size, entry)
    unreachable: IdArray = np.flatnonzero(~reachable).astype(int32)
    upper = tuple(_upper_layer(graph, top_layers, layer)
                  for layer in range(1, int(top_layers.max()) + 1))
    bottom = None
    if include_bottom_links:
        bottom = _compressed(0, np.arange(size, dtype=int32), counts0,
                             links0[in_use].astype(int32))

    snapshot = GraphSnapshot(entry, top_layers, upper, in_degree, unreachable,
                             bottom)
    for array in (top_layers, in_degree, unreachable):
        array.flags.writeable = False
    return snapshot


def _upper_layer(graph: GraphArrays, top_layers: IdArray, layer: LayerId) -> LayerLinks:
    nodes: IdArray = np.flatnonzero(top_layers >= layer).astype(int32)
    rows = graph.slot_offsets[nodes].astype(int64) + layer - 1
    counts = graph.upper_counts[rows]
    matrix = graph.upper_links[rows]
    in_use = _used_slots(counts, matrix.shape[1])
    return _compressed(layer, nodes, counts, matrix[in_use].astype(int32))


def _compressed(layer: LayerId, nodes: IdArray, counts: IdArray, neighbors: IdArray) -> LayerLinks:
    offsets: CountArray = np.zeros(len(nodes) + 1, dtype=int64)
    np.cumsum(counts, out=offsets[1:])
    for array in (nodes, offsets, neighbors):
        array.flags.writeable = False
    return LayerLinks(layer, nodes, offsets, neighbors)


def _used_slots(counts: IdArray, width: int) -> NDArray[np.bool_]:
    slots: NDArray[np.int64] = np.arange(width, dtype=int64)
    return np.less(slots[np.newaxis, :], counts[:, np.newaxis])


@kernel
def _reachable_from(links0: IdArray, counts0: IdArray, size: int, start_id: NodeId) -> NDArray[np.bool_]:
    """Mark the nodes of layer 0 reachable from one node by following links.

    Links are directed, so a node is reachable when some path of links leads
    from ``start_id`` to it. No distance is computed and no counter changes.

    Parameters
    ----------
    links0 : IdArray
        Neighbors in layer 0, one row per node.
    counts0 : IdArray
        How many entries of each row of ``links0`` are in use.
    size : int
        Number of nodes in the graph.
    start_id : NodeId
        Node where the traversal starts.

    Returns
    -------
    NDArray[np.bool_]
        Boolean vector of length ``size``, true for every reachable node,
        ``start_id`` included.
    """
    seen = np.zeros(size, dtype=np.bool_)
    queue = np.empty(size, dtype=np.int32)
    seen[start_id] = True
    queue[0] = start_id
    head = 0
    tail = 1
    while head < tail:
        node_id = queue[head]
        head += 1
        for position in range(counts0[node_id]):
            neighbor_id = links0[node_id, position]
            if not seen[neighbor_id]:
                seen[neighbor_id] = True
                queue[tail] = neighbor_id
                tail += 1
    return seen
