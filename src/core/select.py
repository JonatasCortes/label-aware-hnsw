"""Neighbor selection heuristic shared by insertion and pruning."""

from collections.abc import Sequence

from src.core.space import Space
from src.core.types import Candidate, NodeId


class NeighborSelector:
    """Chooses which neighbors a node keeps, favoring diverse directions.

    A candidate is accepted only if it is closer to the target than to every
    neighbor already accepted. This avoids filling a node with neighbors
    that all sit on the same side, which would leave other regions of the
    graph hard to reach.

    Parameters
    ----------
    space : Space
        Vector storage used to measure distances.
    """

    def __init__(self, space: Space) -> None:
        self.__space = space

    def select(self, candidates: Sequence[Candidate], limit: int) -> list[Candidate]:
        """Pick up to ``limit`` diverse neighbors among the candidates.

        Candidates are examined from the closest to the farthest. When there
        are no more candidates than ``limit``, all of them are kept.

        Parameters
        ----------
        candidates : Sequence[Candidate]
            Nodes found for a target, each with its distance to the target.
        limit : int
            Maximum number of neighbors to keep.

        Returns
        -------
        list[Candidate]
            Selected candidates, closest first.
        """
        ordered = sorted(candidates)
        if len(ordered) <= limit:
            return ordered

        selected: list[Candidate] = []
        selected_ids: list[NodeId] = []
        for candidate in ordered:
            if not self.__is_diverse(candidate, selected_ids):
                continue
            selected.append(candidate)
            selected_ids.append(candidate.id)
            if len(selected) == limit:
                break
        return selected

    def prune(self, node_id: NodeId, neighbor_ids: Sequence[NodeId], limit: int) -> list[NodeId]:
        """Shrink the neighbor list of a node that has too many links.

        Parameters
        ----------
        node_id : NodeId
            Node whose neighbors are being pruned.
        neighbor_ids : Sequence[NodeId]
            Current neighbors of the node.
        limit : int
            Maximum number of neighbors to keep.

        Returns
        -------
        list[NodeId]
            Neighbors to keep, closest first. The input order is kept when
            nothing needs to be removed.
        """
        if len(neighbor_ids) <= limit:
            return list(neighbor_ids)

        distances = self.__space.distances_to(
            self.__space.vector(node_id), neighbor_ids)
        candidates = [Candidate(float(distance), neighbor_id)
                      for neighbor_id, distance in zip(neighbor_ids, distances)]
        return [kept.id for kept in self.select(candidates, limit)]

    def __is_diverse(self, candidate: Candidate, selected_ids: Sequence[NodeId]) -> bool:
        if not selected_ids:
            return True
        distances_to_selected = self.__space.distances_to(
            self.__space.vector(candidate.id), selected_ids)
        return bool((distances_to_selected >= candidate.distance).all())
