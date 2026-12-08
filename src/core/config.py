"""Immutable settings shared by the index and its searches."""

from dataclasses import dataclass

from src.core._distance import Metric


@dataclass(frozen=True)
class IndexConfig:
    """Settings that define how the index is built.

    Attributes
    ----------
    dimension : int
        Number of components of each vector.
    metric : Metric
        Distance used to compare vectors.
    max_neighbors : int
        Maximum number of neighbors per node in the upper layers.
    construction_candidates : int
        Size of the candidate list used while inserting a node.
    bottom_layer_factor : int, default 2
        Multiplier applied to both ``max_neighbors`` and
        ``construction_candidates`` in layer 0, which holds every node.
    """

    dimension: int
    metric: Metric
    max_neighbors: int
    construction_candidates: int
    bottom_layer_factor: int = 2

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("dimension must be greater than 0.")
        if self.max_neighbors < 2:
            raise ValueError("max_neighbors must be at least 2.")
        if self.construction_candidates < self.max_neighbors:
            raise ValueError(
                "construction_candidates must not be smaller than max_neighbors.")
        if self.bottom_layer_factor < 1:
            raise ValueError("bottom_layer_factor must be at least 1.")

    def neighbors_limit(self, layer_id: int) -> int:
        """Return the maximum number of neighbors allowed in a layer.

        Parameters
        ----------
        layer_id : int
            Layer being built or pruned.

        Returns
        -------
        int
            ``max_neighbors``, multiplied by ``bottom_layer_factor`` in layer 0.
        """
        return self.max_neighbors * self.__factor(layer_id)

    def candidates_limit(self, layer_id: int) -> int:
        """Return the construction candidate list size used in a layer.

        Parameters
        ----------
        layer_id : int
            Layer being built.

        Returns
        -------
        int
            ``construction_candidates``, multiplied by ``bottom_layer_factor``
            in layer 0.
        """
        return self.construction_candidates * self.__factor(layer_id)

    def __factor(self, layer_id: int) -> int:
        return self.bottom_layer_factor if layer_id == 0 else 1


@dataclass(frozen=True)
class SearchConfig:
    """Settings of a single query.

    Attributes
    ----------
    neighbors : int
        How many nearest neighbors to return.
    candidates : int
        Size of the candidate list in layer 0. Larger values find better
        neighbors but compute more distances.
    """

    neighbors: int
    candidates: int

    def __post_init__(self) -> None:
        if self.neighbors < 1:
            raise ValueError("neighbors must be at least 1.")
        if self.candidates < self.neighbors:
            raise ValueError(
                "candidates must not be smaller than neighbors.")
