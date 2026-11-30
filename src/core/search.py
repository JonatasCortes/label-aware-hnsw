"""Best-first search inside one layer of the HNSW graph."""

import heapq
from collections.abc import Sequence

from src.core.graph import LayeredGraph
from src.core.space import Space
from src.core.types import Candidate, FloatArray, LayerId, NodeId


class LayerSearcher:
    """Looks for the nodes of a layer that are closest to a query.

    Every distance is counted by the ``Space``; this class also records the
    visited nodes and the expanded nodes (hops) in the same ``SearchStats``.

    Parameters
    ----------
    graph : LayeredGraph
        Graph whose layers are searched.
    space : Space
        Vector storage used to measure distances.
    """

    def __init__(self, graph: LayeredGraph, space: Space) -> None:
        self.__graph = graph
        self.__space = space

    def search_layer(self, query: FloatArray, entry_ids: Sequence[NodeId], candidates_limit: int, layer_id: LayerId) -> list[Candidate]:
        """Find the closest nodes to a query inside one layer.

        The search keeps a list of the best ``candidates_limit`` nodes found
        so far and stops when the closest unexplored node is already worse
        than the worst node of that list.

        Parameters
        ----------
        query : FloatArray
            Query prepared by ``Space.prepare_query`` (or a stored vector).
        entry_ids : Sequence[NodeId]
            Distinct nodes of the layer where the search starts.
        candidates_limit : int
            Maximum number of candidates kept (the ``ef`` of the paper).
        layer_id : LayerId
            Layer being searched.

        Returns
        -------
        list[Candidate]
            Up to ``candidates_limit`` candidates, closest first.
        """
        stats = self.__space.stats
        visited: set[NodeId] = set(entry_ids)
        stats.record_visits(len(visited))

        frontier: list[tuple[float, NodeId]] = []
        best: list[tuple[float, NodeId]] = []
        entry_distances = self.__space.distances_to(query, entry_ids)
        for node_id, distance in zip(entry_ids, entry_distances):
            self.__offer(frontier, best, candidates_limit,
                         float(distance), node_id)

        while frontier:
            distance, node_id = heapq.heappop(frontier)
            if len(best) >= candidates_limit and distance > -best[0][0]:
                break
            stats.record_hop(layer_id)

            unseen = [neighbor_id for neighbor_id
                      in self.__graph.neighbors(node_id, layer_id)
                      if neighbor_id not in visited]
            if not unseen:
                continue
            visited.update(unseen)
            stats.record_visits(len(unseen))

            unseen_distances = self.__space.distances_to(query, unseen)
            for neighbor_id, neighbor_distance in zip(unseen, unseen_distances):
                self.__offer(frontier, best, candidates_limit,
                             float(neighbor_distance), neighbor_id)

        return sorted(Candidate(-negated_distance, -negated_id)
                      for negated_distance, negated_id in best)

    def descend(self, query: FloatArray, entry_id: NodeId, from_layer: LayerId, to_layer: LayerId) -> NodeId:
        """Walk down the layers keeping only the closest node of each one.

        Parameters
        ----------
        query : FloatArray
            Query prepared by ``Space.prepare_query`` (or a stored vector).
        entry_id : NodeId
            Node where the walk starts, present in ``from_layer``.
        from_layer : LayerId
            First layer searched.
        to_layer : LayerId
            Last layer searched (inclusive). When it is higher than
            ``from_layer``, nothing is searched.

        Returns
        -------
        NodeId
            Closest node found in the last searched layer, or ``entry_id``
            when no layer was searched.
        """
        current_id = entry_id
        for layer_id in range(from_layer, to_layer - 1, -1):
            closest = self.search_layer(query, [current_id], 1, layer_id)
            current_id = closest[0].id
        return current_id

    @staticmethod
    def __offer(frontier: list[tuple[float, NodeId]], best: list[tuple[float, NodeId]], limit: int, distance: float, node_id: NodeId) -> None:
        if len(best) < limit:
            heapq.heappush(best, (-distance, -node_id))
        elif (distance, node_id) < (-best[0][0], -best[0][1]):
            heapq.heapreplace(best, (-distance, -node_id))
        else:
            return
        heapq.heappush(frontier, (distance, node_id))
