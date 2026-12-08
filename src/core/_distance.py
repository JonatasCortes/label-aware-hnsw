"""Distance kernels and the preparation of vectors for each metric."""

from enum import Enum

import numpy as np
from numpy import float32

from src.core._jit import kernel
from src.core.results import DISTANCES
from src.core.types import CountArray, FloatArray, NodeId

EUCLIDEAN_CODE = 0
COSINE_CODE = 1


class Metric(Enum):
    """Supported distance metrics.

    ``EUCLIDEAN`` is the squared Euclidean distance, which keeps the same
    ordering as the true distance without computing a square root.
    ``COSINE`` is ``1 - cosine similarity``.
    """

    EUCLIDEAN = "euclidean"
    COSINE = "cosine"

    @property
    def code(self) -> int:
        """Return the integer the compiled kernels use to pick the formula."""
        return COSINE_CODE if self is Metric.COSINE else EUCLIDEAN_CODE


def prepare_vectors(vectors: FloatArray, metric: Metric) -> FloatArray:
    """Convert vectors into the form the kernels expect.

    For the cosine metric every row is normalized, which turns each distance
    into a single dot product. Zero vectors are left as they are.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of shape ``(n_vectors, dimension)``.
    metric : Metric
        Distance that will be used to compare the vectors.

    Returns
    -------
    FloatArray
        Contiguous float32 matrix of the same shape.
    """
    matrix = np.ascontiguousarray(vectors, dtype=float32)
    if metric is not Metric.COSINE:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    return (matrix / safe_norms).astype(float32, copy=False)


@kernel
def counted_distance(vectors: FloatArray, node_id: NodeId, query: FloatArray, metric_code: int, counters: CountArray) -> float32:
    """Measure the distance from a prepared query to a stored node.

    Counts one distance computation in ``counters``. Being the only place
    where distances are computed, it is also the only place where they are
    counted.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    node_id : NodeId
        Row of ``vectors`` to compare with the query.
    query : FloatArray
        Vector prepared by ``prepare_vectors`` or a row of ``vectors``.
    metric_code : int
        ``EUCLIDEAN_CODE`` or ``COSINE_CODE``, from ``Metric.code``.
    counters : CountArray
        Counter array created by ``new_counters``.

    Returns
    -------
    float32
        Squared Euclidean distance, or one minus the dot product for cosine.
    """
    counters[DISTANCES] += 1
    row = vectors[node_id]
    total = float32(0.0)
    if metric_code == COSINE_CODE:
        for axis in range(query.shape[0]):
            total += row[axis] * query[axis]
        return float32(1.0) - total
    for axis in range(query.shape[0]):
        difference = row[axis] - query[axis]
        total += difference * difference
    return total
