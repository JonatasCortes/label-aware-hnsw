import numpy as np
import pytest
from numpy import float32, float64

from src.core.space import Metric
from src.core.types import FloatArray
from src.evaluation.ground_truth import exact_neighbors


def matrix(rows: list[list[float]]) -> FloatArray:
    return np.array(rows, dtype=float32)


def random_matrix(rows: int, dimension: int, seed: int) -> FloatArray:
    generator = np.random.default_rng(seed)
    return generator.normal(size=(rows, dimension)).astype(float32)


def unit_rows(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def reference_neighbors(base: FloatArray, queries: FloatArray, neighbors: int, metric: Metric) -> list[list[int]]:
    base_values = base.astype(float64)
    if metric is Metric.COSINE:
        base_values = unit_rows(base_values)
    expected: list[list[int]] = []
    for query in queries.astype(float64):
        if metric is Metric.COSINE:
            distances = 1.0 - base_values @ unit_rows(query)
        else:
            distances = ((base_values - query) ** 2).sum(axis=1)
        order = np.argsort(distances, kind="stable")
        expected.append(order[:neighbors].tolist())
    return expected


def test_euclidean_neighbors_follow_distances_computed_by_hand() -> None:
    base = matrix([[0, 0], [1, 0], [3, 0], [0, 2], [10, 10]])
    query = matrix([[0.9, 0]])
    result = exact_neighbors(base, query, 3, Metric.EUCLIDEAN)
    assert result[0].tolist() == [1, 0, 2]


def test_cosine_neighbors_follow_angles_computed_by_hand() -> None:
    base = matrix([[1, 0], [0, 1], [1, 1], [-1, 0]])
    query = matrix([[10, 1]])
    result = exact_neighbors(base, query, 4, Metric.COSINE)
    assert result[0].tolist() == [0, 2, 1, 3]


def test_cosine_ignores_the_length_of_the_base_vectors() -> None:
    base = random_matrix(50, 6, seed=1)
    queries = random_matrix(5, 6, seed=2)
    lengths = np.linspace(0.1, 100.0, 50, dtype=float32)[:, np.newaxis]
    original = exact_neighbors(base, queries, 5, Metric.COSINE)
    stretched = exact_neighbors(base * lengths, queries, 5, Metric.COSINE)
    assert np.array_equal(original, stretched)


def test_euclidean_prefers_the_nearer_point_while_cosine_ties_same_direction() -> None:
    base = matrix([[1, 0], [100, 0]])
    query = matrix([[60, 0]])
    assert exact_neighbors(base, query, 1, Metric.EUCLIDEAN)[0].tolist() == [1]
    assert exact_neighbors(base, query, 2, Metric.COSINE)[0].tolist() == [0, 1]


def test_euclidean_ties_are_broken_by_the_smaller_id() -> None:
    base = matrix([[9, 9], [1, 1], [5, 5], [1, 1], [1, 1]])
    query = matrix([[1, 1]])
    result = exact_neighbors(base, query, 3, Metric.EUCLIDEAN)
    assert result[0].tolist() == [1, 3, 4]


def test_cosine_treats_a_zero_vector_in_the_base_as_orthogonal_to_everything() -> None:
    base = matrix([[0, 0], [1, 0], [-1, 0]])
    query = matrix([[1, 0]])
    result = exact_neighbors(base, query, 3, Metric.COSINE)
    assert result[0].tolist() == [1, 0, 2]


def test_cosine_with_a_zero_query_ties_every_vector_and_keeps_id_order() -> None:
    base = matrix([[1, 0], [0, 1], [-1, 0]])
    query = matrix([[0, 0]])
    result = exact_neighbors(base, query, 3, Metric.COSINE)
    assert result[0].tolist() == [0, 1, 2]


@pytest.mark.parametrize("metric", [Metric.EUCLIDEAN, Metric.COSINE])
def test_neighbors_match_an_independent_float64_brute_force(metric: Metric) -> None:
    base = random_matrix(300, 16, seed=3)
    queries = random_matrix(20, 16, seed=4)
    result = exact_neighbors(base, queries, 10, metric)
    assert result.tolist() == reference_neighbors(base, queries, 10, metric)


@pytest.mark.parametrize("metric", [Metric.EUCLIDEAN, Metric.COSINE])
def test_result_does_not_depend_on_the_batch_size(metric: Metric) -> None:
    base = random_matrix(200, 8, seed=5)
    queries = random_matrix(37, 8, seed=6)
    reference = exact_neighbors(base, queries, 5, metric, batch_size=128)
    for batch_size in (1, 7, 37, 1000):
        assert np.array_equal(exact_neighbors(
            base, queries, 5, metric, batch_size), reference)


def test_a_query_equal_to_a_base_vector_finds_it_first() -> None:
    base = random_matrix(100, 8, seed=7)
    queries = base[[5, 17, 99]]
    result = exact_neighbors(base, queries, 3, Metric.EUCLIDEAN)
    assert result[:, 0].tolist() == [5, 17, 99]


def test_result_has_one_row_per_query_and_one_column_per_neighbor() -> None:
    result = exact_neighbors(random_matrix(
        50, 4, 8), random_matrix(7, 4, 9), 6, Metric.EUCLIDEAN)
    assert result.shape == (7, 6)
    assert np.issubdtype(result.dtype, np.integer)


def test_asking_for_every_vector_returns_a_permutation_of_the_base() -> None:
    base = random_matrix(12, 3, seed=10)
    result = exact_neighbors(base, random_matrix(
        2, 3, 11), 12, Metric.EUCLIDEAN)
    for row in result:
        assert sorted(row.tolist()) == list(range(12))


def test_inputs_are_not_modified() -> None:
    base = random_matrix(30, 5, seed=12)
    queries = random_matrix(4, 5, seed=13)
    base_copy, queries_copy = base.copy(), queries.copy()
    exact_neighbors(base, queries, 3, Metric.COSINE)
    assert np.array_equal(base, base_copy)
    assert np.array_equal(queries, queries_copy)


@pytest.mark.parametrize("neighbors, batch_size", [(0, 4), (6, 4), (2, 0)])
def test_rejects_invalid_neighbors_or_batch_size(neighbors: int, batch_size: int) -> None:
    base = random_matrix(5, 3, seed=14)
    with pytest.raises(ValueError):
        exact_neighbors(base, random_matrix(2, 3, 15),
                        neighbors, Metric.EUCLIDEAN, batch_size)


def test_rejects_queries_with_a_different_dimension() -> None:
    with pytest.raises(ValueError):
        exact_neighbors(random_matrix(5, 3, 16), random_matrix(
            2, 4, 17), 2, Metric.EUCLIDEAN)


def test_rejects_vectors_that_are_not_matrices() -> None:
    matrix_input = random_matrix(5, 3, seed=18)
    with pytest.raises(ValueError):
        exact_neighbors(matrix_input[0], matrix_input, 2, Metric.EUCLIDEAN)
    with pytest.raises(ValueError):
        exact_neighbors(matrix_input, matrix_input[0], 2, Metric.EUCLIDEAN)
