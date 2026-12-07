"""Layered adjacency storage of the HNSW graph."""

from collections.abc import Sequence

from src.core.types import LayerId, NodeId


class LayeredGraph:
    """Stores which nodes live in each layer and who their neighbors are.

    Layers are nested: a node whose top layer is ``t`` is present in layers
    ``0`` to ``t``. Links are directed, so a node can list a neighbor that
    does not list it back. The graph only stores data.
    """

    def __init__(self) -> None:
        self.__layers: list[dict[NodeId, list[NodeId]]] = []
        self.__entry_point: NodeId | None = None

    def __len__(self) -> int:
        return len(self.__layers[0]) if self.__layers else 0

    @property
    def top_layer(self) -> LayerId:
        """Return the highest existing layer, or -1 when the graph is empty."""
        return len(self.__layers) - 1

    @property
    def entry_point(self) -> NodeId | None:
        """Return the node where every search starts, if any."""
        return self.__entry_point

    def register_node(self, node_id: NodeId, top_layer: LayerId) -> None:
        """Add a node, with no neighbors yet, to layers ``0`` to ``top_layer``.

        Missing layers are created. When the node reaches a layer higher than
        any existing one, it becomes the entry point.

        Parameters
        ----------
        node_id : NodeId
            Identifier of the new node.
        top_layer : LayerId
            Highest layer the node will be present in.
        """
        if self.__layers and node_id in self.__layers[0]:
            raise ValueError(f"node {node_id} is already registered.")
        if top_layer < 0:
            raise ValueError("top_layer must not be negative.")

        creates_new_layer = top_layer > self.top_layer
        while len(self.__layers) <= top_layer:
            self.__layers.append({})
        for layer_id in range(top_layer + 1):
            self.__layers[layer_id][node_id] = []
        if creates_new_layer:
            self.__entry_point = node_id

    def neighbors(self, node_id: NodeId, layer_id: LayerId) -> Sequence[NodeId]:
        """Return the neighbors of a node in a layer.

        The returned sequence is the stored one, not a copy, so callers must
        not modify it. Use ``set_neighbors`` or ``add_neighbor`` to change it.
        """
        return self.__layers[layer_id][node_id]

    def set_neighbors(self, node_id: NodeId, layer_id: LayerId, neighbors: Sequence[NodeId]) -> None:
        """Replace the neighbors of a node in a layer.

        Parameters
        ----------
        node_id : NodeId
            Node whose neighbors are replaced.
        layer_id : LayerId
            Layer of the links.
        neighbors : Sequence[NodeId]
            New neighbors, which must be present in the same layer.
        """
        self.__layers[layer_id][node_id] = list(neighbors)

    def add_neighbor(self, node_id: NodeId, layer_id: LayerId, neighbor_id: NodeId) -> None:
        """Append one neighbor to a node in a layer (directed link)."""
        self.__layers[layer_id][node_id].append(neighbor_id)

    def contains(self, node_id: NodeId, layer_id: LayerId) -> bool:
        """Return whether a node is present in a layer."""
        return 0 <= layer_id <= self.top_layer and node_id in self.__layers[layer_id]

    def layer_size(self, layer_id: LayerId) -> int:
        """Return how many nodes a layer holds."""
        return len(self.__layers[layer_id])

    def nodes_in_layer(self, layer_id: LayerId) -> tuple[NodeId, ...]:
        """Return the ids of the nodes present in a layer."""
        return tuple(self.__layers[layer_id])
