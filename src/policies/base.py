"""Contract that decides in which layers each node lives."""

from collections.abc import Sequence
from typing import Protocol

from src.core.types import ClassLabel, LayerId, NodeId


class LevelPolicy(Protocol):
    """Decides the top layer of every node inserted into the index.

    A node with top layer ``t`` is present in layers ``0`` to ``t``. This is
    the only thing that differs between the original HNSW and the
    label-aware version, so the rest of the core is shared.

    Policies are stateful: they remember what they already assigned and are
    called once per inserted node, in insertion order.
    """

    @property
    def requires_labels(self) -> bool:
        """Whether every inserted node must come with a class label."""
        ...

    def assign_top_layer(self, node_id: NodeId, label: ClassLabel | None) -> LayerId:
        """Choose the top layer of a node that is about to be inserted.

        Parameters
        ----------
        node_id : NodeId
            Identifier the node will have in the index.
        label : ClassLabel | None
            Class of the node. Policies that ignore classes accept ``None``;

        Returns
        -------
        LayerId
            Highest layer the node will be present in.
        """
        ...

    def nodes_to_promote(self, new_top_layer: LayerId) -> Sequence[NodeId]:
        """List already inserted nodes that must also join a new top layer.

        The index calls this once, right after a node reaches a layer higher
        than any existing one. The returned nodes are added to that layer
        besides the node that created it.

        Parameters
        ----------
        new_top_layer : LayerId
            The layer that has just been created.

        Returns
        -------
        Sequence[NodeId]
            Nodes to promote. Empty when the policy has no such rule.
        """
        ...
