"""Level policy of the HNSW: layers drawn from an exponential law, adjusted by class size."""

import math

import numpy as np

from src.core.types import ClassLabel, LayerId


class LabelAwarePolicy:
    """Draws the top layer of each node, favoring the classes that are rare.

    A node with top layer ``t`` is present in layers ``0`` to ``t``. As in the
    original HNSW, every node draws a random number and the layer follows an
    exponential law, so each layer holds about ``1 / max_neighbors`` of the
    nodes of the layer below. Here the draw is shifted by a factor ``q`` that
    depends on the class of the node, which moves nodes of rare classes up
    and nodes of frequent classes down.

    With ``alpha = 0`` the shift disappears, labels are ignored and the
    policy is the original HNSW: with the same seed it draws exactly the same
    layers.

    Parameters
    ----------
    max_neighbors : int
        Maximum number of neighbors per node. Defines how fast layers shrink.
    alpha : float
        Strength of the class adjustment, between 0 and 1. With 0 every class
        is treated alike. With 1 the nodes of the first layer are shared
        equally among the classes.
    seed : int, default 0
        Seed of the random generator, so the same index can be rebuilt.

    Notes
    -----
    The layer of a node is::

        max(0, floor((ln(1 / U) + ln(q)) / ln(max_neighbors)))

        q = n ** -alpha * N / S
        S = sum over all classes j of n_j ** (1 - alpha)

    ``U`` is the random number of the node in ``(0, 1]``, ``n`` the vectors
    of its class, ``N`` the vectors of all classes and ``S`` the sum above.
    The chance of reaching layer ``l`` or higher is
    ``min(1, q / max_neighbors ** l)``, the curve of the original HNSW
    multiplied by ``q``.

    ``N / S`` makes the average of ``q`` over the nodes equal to 1, so the
    layers keep the sizes of the original HNSW and their number grows with
    the total amount of data. Multiplying every class size by the same number
    changes nothing: a class is small or large only compared with the others.
    With ``alpha = 1``, ``q`` is the mean class size divided by the size of the
    class of the node.

    ``n``, ``N`` and ``S`` count the nodes inserted so far, the new node
    included, so the result depends on the insertion order. Nodes already
    inserted never change layer.
    """

    def __init__(self, max_neighbors: int, alpha: float, seed: int = 0) -> None:
        if max_neighbors < 2:
            raise ValueError("max_neighbors must be at least 2.")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        self.__alpha = alpha
        self.__level_multiplier = 1.0 / math.log(max_neighbors)
        self.__generator = np.random.default_rng(seed)
        self.__class_counts: dict[ClassLabel, int] = {}
        self.__inserted_nodes = 0
        self.__size_power_sum = 0.0

    def assign_top_layer(self, label: ClassLabel) -> LayerId:
        """Draw the top layer of a node that is about to be inserted.

        Parameters
        ----------
        label : ClassLabel
            Class of the node.

        Returns
        -------
        LayerId
            Highest layer the node will be present in.
        """
        log_boost = self.__register_and_log_boost(label)
        uniform_sample = 1.0 - float(self.__generator.random())
        height = (-math.log(uniform_sample) + log_boost) * \
            self.__level_multiplier
        return max(0, math.floor(height))

    def __register_and_log_boost(self, label: ClassLabel) -> float:
        previous_count = self.__class_counts.get(label, 0)
        current_count = previous_count + 1
        self.__class_counts[label] = current_count
        self.__inserted_nodes += 1
        self.__size_power_sum += (self.__size_power(current_count)
                                  - self.__size_power(previous_count))
        return (math.log(self.__inserted_nodes)
                - math.log(self.__size_power_sum)
                - self.__alpha * math.log(current_count))

    def __size_power(self, count: int) -> float:
        size_power = float(count) ** (1.0 - self.__alpha) if count > 0 else 0.0
        return size_power
