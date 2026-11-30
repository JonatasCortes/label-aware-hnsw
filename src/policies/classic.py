"""Level policy of the original HNSW: layers drawn from an exponential law."""

import math
from collections.abc import Sequence

import numpy as np

from src.core.types import ClassLabel, LayerId, NodeId


class ClassicPolicy:
    """Draws the top layer of each node at random, as in the original HNSW.

    The probability of reaching layer ``l`` is ``max_neighbors ** -l``: each
    layer holds roughly ``1 / max_neighbors`` of the nodes of the layer
    below. Labels are ignored, so this policy works on unlabeled data.

    Parameters
    ----------
    max_neighbors : int
        Maximum number of neighbors per node. Defines how fast layers shrink.
    seed : int, default 0
        Seed of the random generator, so the same index can be rebuilt.
    """

    def __init__(self, max_neighbors: int, seed: int = 0) -> None:
        if max_neighbors < 2:
            raise ValueError("max_neighbors must be at least 2.")
        self.__level_multiplier = 1.0 / math.log(max_neighbors)
        self.__generator = np.random.default_rng(seed)

    @property
    def requires_labels(self) -> bool:
        """Return ``False``: this policy ignores classes."""
        return False

    def assign_top_layer(self, node_id: NodeId, label: ClassLabel | None) -> LayerId:
        """Draw the top layer of a node.

        Parameters
        ----------
        node_id : NodeId
            Identifier of the node. Not used by this policy.
        label : ClassLabel | None
            Class of the node. Not used by this policy.

        Returns
        -------
        LayerId
            Highest layer the node will be present in.
        """
        uniform_sample = 1.0 - float(self.__generator.random())
        return int(-math.log(uniform_sample) * self.__level_multiplier)

    def nodes_to_promote(self, new_top_layer: LayerId) -> Sequence[NodeId]:
        """Return no nodes: the original HNSW never promotes existing nodes.

        Parameters
        ----------
        new_top_layer : LayerId
            The layer that has just been created.

        Returns
        -------
        Sequence[NodeId]
            Always empty.
        """
        return ()
