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
        self.__top_layer_of: dict[NodeId, LayerId] = {}
        self.__entry_point: NodeId | None = None

    def __len__(self) -> int:
        return len(self.__top_layer_of)

    @property
    def top_layer(self) -> LayerId:
        """Return the highest existing layer, or -1 when the graph is empty."""
        return len(self.__layers) - 1

    @property
    def entry_point(self) -> NodeId | None:
        """Return the node where every search starts, if any."""
        return self.__entry_point

    def register_node(self, node_id: NodeId, top_layer: LayerId) -> bool:
        """Add a node, with no neighbors yet, to layers ``0`` to ``top_layer``.

        Missing layers are created. When this creates a new highest layer,
        the node becomes the entry point.

        Parameters
        ----------
        node_id : NodeId
            Identifier of the new node.
        top_layer : LayerId
            Highest layer the node will be present in.

        Returns
        -------
        bool
            ``True`` when a new highest layer was created.
        """
        if node_id in self.__top_layer_of:
            raise ValueError(f"node {node_id} is already registered.")
        if top_layer < 0:
            raise ValueError("top_layer must not be negative.")

        creates_new_layer = top_layer > self.top_layer
        while len(self.__layers) <= top_layer:
            self.__layers.append({})
        self.__add_to_layers(node_id, 0, top_layer)
        self.__top_layer_of[node_id] = top_layer
        if creates_new_layer:
            self.__entry_point = node_id
        return creates_new_layer

    def promote(self, node_id: NodeId, layer_id: LayerId) -> None:
        """Raise the top layer of an existing node, keeping layers nested.

        The node joins every layer between its current top layer and
        ``layer_id`` with an empty neighbor list. Does nothing when the node
        already reaches ``layer_id``.

        Parameters
        ----------
        node_id : NodeId
            Node to promote.
        layer_id : LayerId
            Layer the node must reach. It must already exist.
        """
        current_top = self.top_layer_of(node_id)
        if layer_id > self.top_layer:
            raise ValueError(f"layer {layer_id} does not exist.")
        if layer_id <= current_top:
            return
        self.__add_to_layers(node_id, current_top + 1, layer_id)
        self.__top_layer_of[node_id] = layer_id

    def top_layer_of(self, node_id: NodeId) -> LayerId:
        """Return the highest layer a node is present in."""
        if node_id not in self.__top_layer_of:
            raise ValueError(f"node {node_id} is not registered.")
        return self.__top_layer_of[node_id]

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

    def __add_to_layers(self, node_id: NodeId, first_layer: LayerId, last_layer: LayerId) -> None:
        for layer_id in range(first_layer, last_layer + 1):
            self.__layers[layer_id][node_id] = []
