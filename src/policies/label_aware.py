"""Level policy of the label-aware HNSW: layers counted per class."""

from collections.abc import Sequence

from src.core.types import ClassLabel, LayerId, NodeId


class LabelAwarePolicy:
    """Assigns layers by counting the nodes of each class, with no randomness.

    The ``n``-th node of a class reaches the layer given by how many times
    ``n`` is divisible by ``growth_factor``. Every class keeps one
    representative in the top layer: the first node of a class joins the
    current top layer, and when a class grows enough to create a new top
    layer, the representatives of the other classes are promoted to it.

    Non-first nodes are kept at least one layer below the top, so the top
    layer holds exactly one node per class.

    Parameters
    ----------
    growth_factor : int
        Nodes of a class needed to reach each new layer. Comparable to
        ``max_neighbors`` in the classic policy.
    """

    def __init__(self, growth_factor: int) -> None:
        if growth_factor < 2:
            raise ValueError("growth_factor must be at least 2.")
        self.__growth_factor = growth_factor
        self.__top_layer: LayerId = 0
        self.__counts: dict[ClassLabel, int] = {}
        self.__representatives: dict[ClassLabel, NodeId] = {}
        self.__creator_id: NodeId | None = None

    @property
    def requires_labels(self) -> bool:
        """Return ``True``: layers are counted per class."""
        return True

    def assign_top_layer(self, node_id: NodeId, label: ClassLabel | None) -> LayerId:
        """Choose the top layer of a node using its class counter.

        Parameters
        ----------
        node_id : NodeId
            Identifier the node will have in the index.
        label : ClassLabel | None
            Class of the node. Required by this policy.

        Returns
        -------
        LayerId
            Highest layer the node will be present in.
        """
        if label is None:
            raise ValueError(
                "LabelAwarePolicy requires a label for each node.")

        count = self.__counts.get(label, 0) + 1
        self.__counts[label] = count
        if count == 1:
            self.__representatives[label] = node_id
            return self.__top_layer

        height = self.__ruler_height(count)
        if height > self.__top_layer:
            self.__top_layer += 1
            self.__representatives[label] = node_id
            self.__creator_id = node_id
            return self.__top_layer
        return min(height, max(self.__top_layer - 1, 0))

    def nodes_to_promote(self, new_top_layer: LayerId) -> Sequence[NodeId]:
        """Return the representatives that must join a newly created layer.

        Parameters
        ----------
        new_top_layer : LayerId
            The layer that has just been created.

        Returns
        -------
        Sequence[NodeId]
            One representative per class, except the node that created the
            layer, which is already in it.
        """
        return [node_id for node_id in self.__representatives.values()
                if node_id != self.__creator_id]

    def __ruler_height(self, count: int) -> int:
        height = 0
        while count % self.__growth_factor == 0:
            count //= self.__growth_factor
            height += 1
        return height
