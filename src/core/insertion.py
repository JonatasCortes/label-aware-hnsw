"""Insertion of one node into the layered graph."""

from src.config import IndexConfig
from src.core.graph import LayeredGraph
from src.core.search import LayerSearcher
from src.core.select import NeighborSelector
from src.core.space import Space
from src.core.types import ClassLabel, LayerId, NodeId
from src.policies.base import LevelPolicy


class NodeInserter:
    """Places nodes in the graph and links them to their closest neighbors.

    The layer of each node comes from the level policy, so the same code
    builds both the original HNSW and the label-aware version.

    Parameters
    ----------
    config : IndexConfig
        Build settings (neighbor and candidate limits).
    graph : LayeredGraph
        Graph that receives the nodes.
    space : Space
        Vector storage used to measure distances.
    policy : LevelPolicy
        Rule that decides the top layer of each node.
    """

    def __init__(self, config: IndexConfig, graph: LayeredGraph, space: Space, policy: LevelPolicy) -> None:
        self.__config = config
        self.__graph = graph
        self.__space = space
        self.__policy = policy
        self.__searcher = LayerSearcher(graph, space)
        self.__selector = NeighborSelector(space)

    def insert(self, node_id: NodeId, label: ClassLabel | None) -> None:
        """Insert a node whose vector is already stored in the ``Space``.

        Parameters
        ----------
        node_id : NodeId
            Identifier returned by ``Space.add``.
        label : ClassLabel | None
            Class of the node, forwarded to the level policy.
        """
        top_layer = self.__policy.assign_top_layer(node_id, label)
        previous_entry = self.__graph.entry_point
        previous_top = self.__graph.top_layer
        created_layer = self.__graph.register_node(node_id, top_layer)

        if previous_entry is not None:
            entry_id = self.__searcher.descend(
                self.__space.vector(node_id), previous_entry,
                previous_top, top_layer + 1)
            self.__connect(node_id, entry_id,
                           min(top_layer, previous_top), 0)
        if created_layer:
            self.__promote_representatives(node_id, top_layer)

    def __connect(self, node_id: NodeId, entry_id: NodeId, from_layer: LayerId, to_layer: LayerId) -> None:
        query = self.__space.vector(node_id)
        for layer_id in range(from_layer, to_layer - 1, -1):
            found = self.__searcher.search_layer(
                query, [entry_id], self.__config.candidates_limit(layer_id),
                layer_id)
            others = [candidate for candidate in found
                      if candidate.id != node_id]
            chosen = self.__selector.select(others,
                                            self.__config.max_neighbors)
            self.__graph.set_neighbors(node_id, layer_id,
                                       [candidate.id for candidate in chosen])
            for candidate in chosen:
                self.__link_back(candidate.id, node_id, layer_id)
            entry_id = others[0].id

    def __link_back(self, neighbor_id: NodeId, node_id: NodeId, layer_id: LayerId) -> None:
        self.__graph.add_neighbor(neighbor_id, layer_id, node_id)
        links = self.__graph.neighbors(neighbor_id, layer_id)
        limit = self.__config.neighbors_limit(layer_id)
        if len(links) > limit:
            self.__graph.set_neighbors(
                neighbor_id, layer_id,
                self.__selector.prune(neighbor_id, links, limit))

    def __promote_representatives(self, entry_id: NodeId, new_top_layer: LayerId) -> None:
        for node_id in self.__policy.nodes_to_promote(new_top_layer):
            current_top = self.__graph.top_layer_of(node_id)
            if current_top >= new_top_layer:
                continue
            self.__graph.promote(node_id, new_top_layer)
            self.__connect(node_id, entry_id, new_top_layer, current_top + 1)
