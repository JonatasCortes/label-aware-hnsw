"""Step counters collected while the index builds or searches."""

from collections import Counter
from dataclasses import dataclass, field

from src.core.types import LayerId


@dataclass
class SearchStats:
    """Counts the work done by one or more index operations.

    The counters do not depend on the machine, so they allow comparing
    algorithms fairly. Instances can be added together to aggregate the
    stats of many queries.

    Attributes
    ----------
    distance_computations : int
        Number of times two vectors were compared. Main cost metric.
    nodes_visited : int
        Number of distinct nodes reached during graph searches.
    hops_per_layer : Counter[LayerId]
        Number of nodes expanded (had their neighbors examined) in each layer.
    """

    distance_computations: int = 0
    nodes_visited: int = 0
    hops_per_layer: Counter[LayerId] = field(default_factory=Counter[LayerId])

    @property
    def total_hops(self) -> int:
        """Return the number of expanded nodes summed over all layers."""
        return sum(self.hops_per_layer.values())

    def record_distances(self, count: int = 1) -> None:
        """Register distance computations.

        Parameters
        ----------
        count : int, default 1
            How many distances were computed.
        """
        self.distance_computations += count

    def record_visits(self, count: int = 1) -> None:
        """Register nodes reached for the first time in a search.

        Parameters
        ----------
        count : int, default 1
            How many new nodes were reached.
        """
        self.nodes_visited += count

    def record_hop(self, layer_id: LayerId) -> None:
        """Register the expansion of one node.

        Parameters
        ----------
        layer_id : LayerId
            Layer in which the node was expanded.
        """
        self.hops_per_layer[layer_id] += 1

    def reset(self) -> None:
        """Set every counter back to zero."""
        self.distance_computations = 0
        self.nodes_visited = 0
        self.hops_per_layer.clear()

    def copy(self) -> "SearchStats":
        """Return an independent copy of the current counters."""
        return SearchStats(self.distance_computations,
                           self.nodes_visited,
                           Counter(self.hops_per_layer))

    def __add__(self, other: "SearchStats") -> "SearchStats":
        return SearchStats(
            self.distance_computations + other.distance_computations,
            self.nodes_visited + other.nodes_visited,
            self.hops_per_layer + other.hops_per_layer,
        )
