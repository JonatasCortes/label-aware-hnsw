"""Behavior tests for Space: storage, distances and step counting."""

import numpy as np
import numpy.typing as npt
import pytest
from numpy import float32

from src.core.space import Metric, Space
from src.core.types import FloatArray


def rows(*values: list[float]) -> FloatArray:
    return np.array(values, dtype=float32)


def random_matrix(count: int, dimension: int, seed: int = 0) -> FloatArray:
    generator = np.random.default_rng(seed)
    return generator.normal(size=(count, dimension)).astype(float32)


@pytest.mark.parametrize("dimension", [0, -3])
def test_rejects_non_positive_dimension(dimension: int) -> None:
    with pytest.raises(ValueError):
        Space(dimension, Metric.EUCLIDEAN)


def test_add_rejects_wrong_shape_and_stores_nothing() -> None:
    space = Space(3, Metric.EUCLIDEAN)
    with pytest.raises(ValueError):
        space.add(random_matrix(4, 2))
    with pytest.raises(ValueError):
        space.add(np.zeros(3, dtype=float32))
    assert len(space) == 0


def test_prepare_query_rejects_wrong_shape() -> None:
    space = Space(3, Metric.EUCLIDEAN)
    with pytest.raises(ValueError):
        space.prepare_query(np.zeros(2, dtype=float32))
    with pytest.raises(ValueError):
        space.prepare_query(np.zeros((1, 3), dtype=float32))


def test_vector_rejects_ids_outside_stored_range() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    space.add(rows([1, 2], [3, 4]))
    for bad_id in (-1, 2, 100):
        with pytest.raises(IndexError):
            space.vector(bad_id)


def test_ids_are_sequential_across_batches() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    assert space.add(random_matrix(3, 2)) == range(0, 3)
    assert space.add(random_matrix(2, 2)) == range(3, 5)
    assert len(space) == 5


def test_vectors_survive_buffer_growth() -> None:
    space = Space(4, Metric.EUCLIDEAN)
    batches = [random_matrix(n, 4, seed=n) for n in (700, 900, 3000)]
    for batch in batches:
        space.add(batch)
    stored = np.vstack(batches)
    assert len(space) == len(stored)
    for node_id in (0, 699, 700, 1599, 1600, len(stored) - 1):
        assert np.array_equal(space.vector(node_id), stored[node_id])


def test_space_keeps_its_own_copy_of_added_vectors() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    batch = rows([1, 2], [3, 4])
    space.add(batch)
    batch[:] = 99
    assert np.array_equal(space.vector(0), [1, 2])


def test_cosine_stores_unit_vectors() -> None:
    space = Space(3, Metric.COSINE)
    space.add(rows([3, 0, 4], [0, 0, 10]))
    assert np.linalg.norm(space.vector(0)) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(space.vector(1), [0, 0, 1])


def test_prepare_query_does_not_modify_the_input() -> None:
    query = rows([3, 4])[0]
    original = query.copy()
    Space(2, Metric.COSINE).prepare_query(query)
    Space(2, Metric.EUCLIDEAN).prepare_query(query)
    assert np.array_equal(query, original)


def test_cosine_prepare_query_returns_unit_vector() -> None:
    prepared = Space(2, Metric.COSINE).prepare_query(rows([3, 4])[0])
    assert np.allclose(prepared, [0.6, 0.8])


def test_euclidean_is_squared_distance_with_hand_computed_values() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    space.add(rows([0, 0], [3, 4], [1, 1]))
    query = space.prepare_query(rows([0, 0])[0])
    distances = space.distances_to(query, [0, 1, 2])
    assert np.allclose(distances, [0, 25, 2])


def test_distances_follow_the_order_of_the_requested_ids() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    space.add(rows([0, 0], [3, 4], [1, 1]))
    query = space.prepare_query(rows([0, 0])[0])
    assert np.allclose(space.distances_to(query, [2, 0, 1, 1]), [2, 0, 25, 25])


def test_euclidean_matches_independent_formula_on_random_data() -> None:
    data = random_matrix(60, 8)
    query = random_matrix(1, 8, seed=1)[0]
    space = Space(8, Metric.EUCLIDEAN)
    space.add(data)
    got = space.distances_to(space.prepare_query(query), list(range(60)))
    expected = ((data.astype(np.float64) -
                query.astype(np.float64)) ** 2).sum(axis=1)
    assert np.allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_euclidean_distance_is_symmetric_and_zero_to_itself() -> None:
    space = Space(5, Metric.EUCLIDEAN)
    space.add(random_matrix(2, 5))
    assert space.distance_between(0, 1) == pytest.approx(
        space.distance_between(1, 0))
    assert space.distance_between(0, 0) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ([1.0, 0.0], [2.0, 0.0], 0.0),
        ([1.0, 0.0], [0.0, 5.0], 1.0),
        ([1.0, 0.0], [-3.0, 0.0], 2.0),
        ([1.0, 1.0], [1.0, 0.0], 1 - 2 ** -0.5),
    ],
)
def test_cosine_distance_known_angles(first: list[float], second: list[float], expected: float) -> None:
    space = Space(2, Metric.COSINE)
    space.add(rows(first, second))
    assert space.distance_between(0, 1) == pytest.approx(expected, abs=1e-6)


def test_cosine_ignores_vector_length() -> None:
    data = random_matrix(2, 6)
    plain, scaled = Space(6, Metric.COSINE), Space(6, Metric.COSINE)
    plain.add(data)
    scaled.add(data * float32(37.5))
    assert plain.distance_between(0, 1) == pytest.approx(
        scaled.distance_between(0, 1), abs=1e-5)


def test_cosine_matches_independent_formula_on_random_data() -> None:
    data = random_matrix(40, 7)
    query = random_matrix(1, 7, seed=3)[0]
    space = Space(7, Metric.COSINE)
    space.add(data)
    got = space.distances_to(space.prepare_query(query), list(range(40)))

    d64: npt.NDArray[np.float64] = data.astype(np.float64)
    q64: npt.NDArray[np.float64] = query.astype(np.float64)
    dots: npt.NDArray[np.float64] = d64 @ q64
    lengths: npt.NDArray[np.float64] = np.linalg.norm(
        d64, axis=1) * float(np.linalg.norm(q64))
    expected: npt.NDArray[np.float64] = 1.0 - dots / lengths
    assert np.allclose(got, expected, atol=1e-5)


def test_cosine_zero_vector_does_not_produce_nan() -> None:
    space = Space(2, Metric.COSINE)
    space.add(rows([0, 0], [1, 0]))
    assert np.isfinite(space.distance_between(0, 1))
    assert np.isfinite(space.distances_to(
        space.prepare_query(rows([0, 0])[0]), [0, 1])).all()


def test_stats_start_at_zero_and_ignore_non_distance_operations() -> None:
    space = Space(2, Metric.COSINE)
    space.add(random_matrix(10, 2))
    space.prepare_query(random_matrix(1, 2)[0])
    space.vector(3)
    assert space.stats.distance_computations == 0


def test_distances_to_counts_one_per_node_including_repeats() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    space.add(random_matrix(10, 2))
    query = space.vector(0)
    space.distances_to(query, [1, 2, 3])
    assert space.stats.distance_computations == 3
    space.distances_to(query, [4, 4])
    assert space.stats.distance_computations == 5


def test_empty_batch_counts_nothing() -> None:
    space = Space(2, Metric.COSINE)
    space.add(random_matrix(3, 2))
    result = space.distances_to(space.vector(0), [])
    assert len(result) == 0
    assert space.stats.distance_computations == 0


def test_distance_between_counts_exactly_one() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    space.add(random_matrix(3, 2))
    space.distance_between(0, 2)
    assert space.stats.distance_computations == 1


def test_brute_force_over_n_vectors_counts_exactly_n() -> None:
    """Stage 0 criterion of the plan."""
    space = Space(4, Metric.EUCLIDEAN)
    ids = space.add(random_matrix(250, 4))
    space.distances_to(space.vector(0), list(ids))
    assert space.stats.distance_computations == 250


def test_stats_object_is_live_and_resettable() -> None:
    space = Space(2, Metric.EUCLIDEAN)
    space.add(random_matrix(3, 2))
    stats = space.stats
    space.distance_between(0, 1)
    assert stats.distance_computations == 1
    stats.reset()
    assert space.stats.distance_computations == 0
