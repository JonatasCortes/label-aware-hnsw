"""Exact nearest neighbors by brute force, used as the reference answer."""

import numpy as np
from numpy import float32, intp

from src.core.space import Metric
from src.core.types import FloatArray, IndexArray


def exact_neighbors(base: FloatArray, queries: FloatArray, neighbors: int, metric: Metric, batch_size: int = 128) -> IndexArray:
    """Find the true nearest neighbors of every query by comparing with all vectors.

    Queries are processed in batches, so only ``batch_size * len(base)``
    distances live in memory at once. Ties are broken by the smaller id.
    This function does not use ``Space`` and counts no steps: it is the
    independent reference the index results are compared against.

    Parameters
    ----------
    base : FloatArray
        Indexed vectors, shape ``(n_base, dimension)``. Row ``i`` is node ``i``.
    queries : FloatArray
        Query vectors, shape ``(n_queries, dimension)``.
    neighbors : int
        How many neighbors to return for each query.
    metric : Metric
        Distance used to compare vectors.
    batch_size : int, default 128
        Number of queries compared with the whole base at the same time.

    Returns
    -------
    IndexArray
        Matrix of shape ``(n_queries, neighbors)`` with the ids of the
        closest vectors, closest first.
    """
    if base.ndim != 2 or queries.ndim != 2 or base.shape[1] != queries.shape[1]:
        raise ValueError(
            "base and queries must be matrices with the same dimension.")
    if not 1 <= neighbors <= len(base):
        raise ValueError(
            "neighbors must be between 1 and the size of the base.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    prepared_base = _prepare(base, metric)
    base_squared_norms = np.einsum("ij,ij->i", prepared_base, prepared_base)
    result: IndexArray = np.empty((len(queries), neighbors), dtype=intp)
    for start in range(0, len(queries), batch_size):
        batch = _prepare(queries[start:start + batch_size], metric)
        if metric is Metric.COSINE:
            distances = 1.0 - batch @ prepared_base.T
        else:
            distances = _squared_euclidean(batch, prepared_base,
                                           base_squared_norms)
        result[start:start + len(batch)] = _closest(distances, neighbors)
    return result


def _prepare(vectors: FloatArray, metric: Metric) -> FloatArray:
    matrix = np.asarray(vectors, dtype=float32)
    if metric is not Metric.COSINE:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1.0, norms)).astype(float32)


def _squared_euclidean(queries: FloatArray, base: FloatArray, base_squared_norms: FloatArray) -> FloatArray:
    query_squared_norms = np.einsum("ij,ij->i", queries, queries)
    cross_products = queries @ base.T
    return (query_squared_norms[:, np.newaxis]
            - 2.0 * cross_products
            + base_squared_norms[np.newaxis, :])


def _closest(distances: FloatArray, neighbors: int) -> IndexArray:
    unsorted_ids = np.argpartition(
        distances, neighbors - 1, axis=1)[:, :neighbors]
    selected = np.take_along_axis(distances, unsorted_ids, axis=1)
    order = np.lexsort((unsorted_ids, selected), axis=1)
    return np.take_along_axis(unsorted_ids, order, axis=1)
