"""The index finds neighbors, reports its entry nodes and costs, and is reproducible."""

import numpy as np
import pytest

from src.core import (HnswIndex, IndexConfig, LabelAwarePolicy, Metric,
                      SearchConfig, SearchResult, prepare_vectors)
from src.core.types import FloatArray, IdArray, Labels

DIMENSION = 16
BASE_SIZE = 3000


def make_data(seed: int = 0) -> tuple[FloatArray, Labels, FloatArray]:
    """Clustered base with imbalanced classes, and queries near the base."""
    generator = np.random.default_rng(seed)
    centers = generator.normal(0.0, 3.0, (6, DIMENSION))
    weights = 0.5 ** np.arange(6)
    labels = generator.choice(6, size=BASE_SIZE, p=weights / weights.sum()).astype(np.int64)
    base = (centers[labels] + generator.normal(size=(BASE_SIZE, DIMENSION))).astype(np.float32)
    queries = (base[:200] + 0.3 * generator.normal(size=(200, DIMENSION))).astype(np.float32)
    return base, labels, queries


def build(base: FloatArray, labels: Labels, alpha: float, metric: Metric = Metric.COSINE, seed: int = 0, batches: int = 1) -> HnswIndex:
    index = HnswIndex(IndexConfig(DIMENSION, metric, 8, 64),
                      LabelAwarePolicy(8, alpha, seed), len(base))
    for part in np.array_split(np.arange(len(base)), batches):
        index.add(base[part], labels[part])
    return index


def exact_neighbors(base: FloatArray, queries: FloatArray, k: int, metric: Metric) -> IdArray:
    prepared_base = prepare_vectors(base, metric)
    prepared_queries = prepare_vectors(queries, metric)
    if metric is Metric.COSINE:
        distances = 1.0 - prepared_queries @ prepared_base.T
    else:
        distances = ((prepared_queries[:, None, :] - prepared_base[None]) ** 2).sum(-1)
    return np.argsort(distances, axis=1, kind="stable")[:, :k].astype(np.int32)


def assert_same_answers(first: SearchResult, second: SearchResult) -> None:
    np.testing.assert_array_equal(first.ids, second.ids)
    np.testing.assert_array_equal(first.distances, second.distances)
    np.testing.assert_array_equal(first.entry_ids, second.entry_ids)
    np.testing.assert_array_equal(first.distance_computations, second.distance_computations)


@pytest.mark.parametrize("metric", list(Metric))
@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_recall_is_high_with_a_large_list(metric: Metric, alpha: float) -> None:
    base, labels, queries = make_data()
    index = build(base, labels, alpha, metric)
    found = index.search(queries, SearchConfig(10, 128)).ids
    truth = exact_neighbors(base, queries, 10, metric)
    recall = np.mean([len(set(row) & set(true)) / 10 for row, true in zip(found, truth)])
    assert recall >= 0.98


def test_entry_nodes_reproduce_the_bottom_search() -> None:
    base, labels, queries = make_data()
    index = build(base, labels, 0.5)
    config = SearchConfig(5, 20)
    full = index.search(queries, config)
    restarted = index.search_from(queries, full.entry_ids, config)
    np.testing.assert_array_equal(restarted.ids, full.ids)
    np.testing.assert_array_equal(restarted.distances, full.distances)
    np.testing.assert_array_equal(restarted.bottom_distance_computations,
                                  full.bottom_distance_computations)
    assert not restarted.descent_distance_computations.any()


def test_starting_at_the_nearest_neighbor_finds_it() -> None:
    base, labels, queries = make_data()
    index = build(base, labels, 1.0)
    nearest = exact_neighbors(base, queries, 1, Metric.COSINE)[:, 0]
    result = index.search_from(queries, nearest, SearchConfig(1, 1))
    np.testing.assert_array_equal(result.ids[:, 0], nearest)


def test_costs_of_the_two_phases_add_up() -> None:
    base, labels, queries = make_data()
    index = build(base, labels, 0.5)
    result = index.search(queries, SearchConfig(10, 32))
    np.testing.assert_array_equal(
        result.distance_computations,
        result.descent_distance_computations + result.bottom_distance_computations)
    hops = result.hops_per_layer(len(index.layer_sizes()))
    assert hops.shape == (len(queries), len(index.layer_sizes()))
    assert (hops[:, 0] > 0).all()
    assert (result.bottom_nodes_visited <= result.nodes_visited).all()


def test_batches_do_not_change_the_index() -> None:
    base, labels, queries = make_data()
    whole = build(base, labels, 0.75, batches=1)
    split = build(base, labels, 0.75, batches=5)
    config = SearchConfig(10, 16)
    assert_same_answers(whole.search(queries, config), split.search(queries, config))
    assert whole.build_stats == split.build_stats


def test_same_seed_gives_the_same_index() -> None:
    base, labels, queries = make_data()
    config = SearchConfig(10, 16)
    assert_same_answers(build(base, labels, 0.5, seed=3).search(queries, config),
                        build(base, labels, 0.5, seed=3).search(queries, config))


def test_alpha_zero_ignores_the_labels() -> None:
    base, labels, queries = make_data()
    other_labels = np.random.default_rng(9).integers(0, 50, len(labels)).astype(np.int64)
    config = SearchConfig(10, 16)
    assert_same_answers(build(base, labels, 0.0).search(queries, config),
                        build(base, other_labels, 0.0).search(queries, config))


def test_missing_answers_are_padded() -> None:
    base, labels, _ = make_data()
    index = build(base[:3], labels[:3], 0.5)
    result = index.search(base[:2], SearchConfig(5, 5))
    assert (result.ids[:, 3:] == SearchResult.MISSING_ID).all()
    assert np.isinf(result.distances[:, 3:]).all()


def test_results_are_read_only() -> None:
    base, labels, queries = make_data()
    result = build(base, labels, 0.5).search(queries, SearchConfig(1, 4))
    with pytest.raises(ValueError):
        result.ids[0, 0] = 0


def test_rejects_invalid_inputs() -> None:
    base, labels, queries = make_data()
    config = IndexConfig(DIMENSION, Metric.COSINE, 8, 64)
    empty = HnswIndex(config, LabelAwarePolicy(8, 0.5), 10)
    with pytest.raises(ValueError):
        empty.search(queries, SearchConfig(1, 4))
    with pytest.raises(ValueError):
        empty.add(base[:11], labels[:11])
    with pytest.raises(ValueError):
        empty.add(base[:5, :4], labels[:5])
    index = build(base, labels, 0.5)
    with pytest.raises(ValueError):
        index.search_from(queries, np.full(len(queries), BASE_SIZE, dtype=np.int32),
                          SearchConfig(1, 4))
    with pytest.raises(ValueError):
        index.search_from(queries, np.zeros(3, dtype=np.int32), SearchConfig(1, 4))
