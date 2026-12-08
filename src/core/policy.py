"""Label-aware level policy: the top layer of each node, drawn from an exponential law adjusted by class frequency."""

import math

import numpy as np
from numpy import float64, int32, int64
from numpy.typing import NDArray

from src.core._jit import kernel
from src.core.results import MAX_LAYERS
from src.core.types import ClassLabel, CountArray, IdArray, Labels

INITIAL_CLASSES = 64

_TotalsArray = NDArray[float64]
_INSERTED = 0
_POWER_SUM = 1
_TOTALS_SIZE = 2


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
    inserted never change layer. The counts are kept across calls, so
    drawing the layers of a base in several batches gives the same layers as
    drawing them in one.
    """

    def __init__(self, max_neighbors: int, alpha: float, seed: int = 0) -> None:
        if max_neighbors < 2:
            raise ValueError("max_neighbors must be at least 2.")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        self.__alpha = alpha
        self.__level_multiplier = 1.0 / math.log(max_neighbors)
        self.__generator = np.random.default_rng(seed)
        self.__class_indices: dict[ClassLabel, int] = {}
        self.__class_counts: CountArray = np.zeros(
            INITIAL_CLASSES, dtype=int64)
        self.__totals: _TotalsArray = np.zeros(_TOTALS_SIZE, dtype=float64)

    def assign_top_layers(self, labels: Labels) -> IdArray:
        """Draw the top layer of nodes that are about to be inserted.

        Parameters
        ----------
        labels : Labels
            Class of each node, in the order they will be inserted.

        Returns
        -------
        IdArray
            Highest layer each node will be present in, aligned with
            ``labels``.

        Raises
        ------
        ValueError
            When a drawn layer reaches ``MAX_LAYERS``.
        """
        uniform_samples = self.__generator.random(len(labels))
        class_indices = self.__dense_indices(labels)
        layers: IdArray = np.empty(len(labels), dtype=int32)
        _draw_layers(self.__class_counts, class_indices, uniform_samples,
                    self.__totals, self.__alpha, self.__level_multiplier,
                    layers)
        if len(layers) > 0 and int(layers.max()) >= MAX_LAYERS:
            raise ValueError(f"a node reached layer {int(layers.max())}, "
                             f"but the limit is {MAX_LAYERS - 1}.")
        return layers

    def __dense_indices(self, labels: Labels) -> IdArray:
        distinct, inverse = np.unique(labels, return_inverse=True)
        distinct_indices = np.array(
            [self.__class_indices.setdefault(int(label),
                                             len(self.__class_indices))
             for label in distinct], dtype=int32)
        self.__ensure_class_capacity(len(self.__class_indices))
        return distinct_indices[inverse]

    def __ensure_class_capacity(self, classes: int) -> None:
        current = len(self.__class_counts)
        if classes <= current:
            return
        grown: CountArray = np.zeros(max(classes, 2 * current), dtype=int64)
        grown[:current] = self.__class_counts
        self.__class_counts = grown


@kernel
def _draw_layers(class_counts: CountArray, class_indices: IdArray, uniform_samples: _TotalsArray, totals: _TotalsArray, alpha: float, level_multiplier: float, layers: IdArray) -> None:
    """Draw the top layer of each node of a batch, updating the class counts.

    For the node at each position, in order: its class count, the number of
    inserted nodes and the sum ``S`` are updated first, so the node counts
    itself. Then ``q = (t / S) * n ** -alpha`` and the layer is
    ``max(0, floor((-ln(1 - U) + ln q) * level_multiplier))``.

    Parameters
    ----------
    class_counts : CountArray
        Nodes of each class inserted so far, indexed by dense class index.
        Updated in place.
    class_indices : IdArray
        Dense class index of each node of the batch, in insertion order.
    uniform_samples : _TotalsArray
        Random number ``U`` of each node, in ``[0, 1)``.
    totals : _TotalsArray
        Two numbers updated in place: the nodes inserted so far ``t``, at
        ``_INSERTED``, and ``S``, the sum of the class counts raised to
        ``1 - alpha``, at ``_POWER_SUM``.
    alpha : float
        Strength of the class adjustment, between 0 and 1.
    level_multiplier : float
        ``1 / ln(max_neighbors)``.
    layers : IdArray
        Output array that receives the top layer of each node.
    """
    exponent = 1.0 - alpha
    for position in range(len(class_indices)):
        class_index = class_indices[position]
        previous_count = int(class_counts[class_index])
        current_count = previous_count + 1
        class_counts[class_index] = current_count

        previous_power = 0.0
        if previous_count > 0:
            previous_power = float(previous_count) ** exponent
        totals[_INSERTED] += 1.0
        totals[_POWER_SUM] += float(current_count) ** exponent - previous_power

        log_boost = (math.log(totals[_INSERTED])
                     - math.log(totals[_POWER_SUM])
                     - alpha * math.log(float(current_count)))
        height = ((-math.log(1.0 - uniform_samples[position]) + log_boost)
                  * level_multiplier)
        layers[position] = max(0, int(math.floor(height)))
