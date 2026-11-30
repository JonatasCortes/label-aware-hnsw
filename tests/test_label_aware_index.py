"""HnswIndex and LabelAwarePolicy working together."""

import numpy as np
import pytest

from src.config import IndexConfig, SearchConfig
from src.core.index import HnswIndex, QueryResult
from src.core.space import Metric
from src.core.types import FloatArray, Labels
from src.policies.label_aware import LabelAwarePolicy

DIMENSION = 8


def make_index(growth_factor: int) -> HnswIndex:
    config = IndexConfig(DIMENSION, Metric.EUCLIDEAN,
                         max_neighbors=8, construction_candidates=40)
    return HnswIndex(config, LabelAwarePolicy(growth_factor))


def random_vectors(count: int, seed: int) -> FloatArray:
    generator = np.random.default_rng(seed)
    return generator.normal(size=(count, DIMENSION)).astype(np.float32)


def mixed_labels(class_sizes: list[int], seed: int) -> Labels:
    """Labels 0..k-1 repeated by class size, in a reproducible mixed order."""
    labels = np.repeat(np.arange(len(class_sizes)), class_sizes)
    return np.random.default_rng(seed).permutation(labels).astype(np.int64)


def labels_array(values: list[int]) -> Labels:
    return np.asarray(values, dtype=np.int64)


def build_in_chunks(vectors: FloatArray, labels: Labels, chunk: int, growth_factor: int) -> HnswIndex:
    index = make_index(growth_factor)
    for start in range(0, len(vectors), chunk):
        index.add(vectors[start:start + chunk], labels[start:start + chunk])
    return index


def exact_neighbors(vectors: FloatArray, query: FloatArray, k: int) -> set[int]:
    distances = ((vectors - query) ** 2).sum(axis=1)
    return {int(node_id) for node_id in np.argsort(distances)[:k]}


def test_layer_sizes_of_a_single_class_follow_the_ruler() -> None:

    index = make_index(2)
    index.add(random_vectors(8, 0), labels_array([0] * 8))
    assert index.layer_sizes() == (8, 4, 2, 1)


def test_layer_zero_holds_every_node() -> None:
    index = make_index(3)
    labels = mixed_labels([30, 10, 3, 1], 0)
    index.add(random_vectors(len(labels), 0), labels)
    assert index.layer_sizes()[0] == len(labels)


def test_promotion_lifts_the_representative_of_the_other_class() -> None:

    index = make_index(2)
    index.add(random_vectors(4, 0), labels_array([0, 1, 0, 1]))
    assert index.layer_sizes() == (4, 2)


def test_promotion_lifts_one_representative_per_other_class() -> None:

    index = make_index(2)
    index.add(random_vectors(4, 0), labels_array([0, 1, 2, 0]))
    assert index.layer_sizes() == (4, 3)


def test_new_class_after_construction_joins_every_existing_layer() -> None:

    index = make_index(2)
    index.add(random_vectors(8, 0), labels_array([0] * 8))
    index.add(random_vectors(1, 1), labels_array([1]))
    assert index.layer_sizes() == (9, 5, 3, 2)


def test_second_node_of_a_late_class_follows_the_ruler() -> None:

    index = make_index(2)
    index.add(random_vectors(8, 0), labels_array([0] * 8))
    index.add(random_vectors(2, 1), labels_array([1, 1]))
    assert index.layer_sizes() == (10, 6, 3, 2)


@pytest.mark.parametrize("growth_factor", [2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_top_layer_has_exactly_one_node_per_class(growth_factor: int, seed: int) -> None:
    class_sizes = [120, 40, 9, 2, 1]
    labels = mixed_labels(class_sizes, seed)
    index = make_index(growth_factor)
    index.add(random_vectors(len(labels), seed), labels)

    sizes = index.layer_sizes()
    assert len(sizes) >= 2
    assert sizes[-1] == len(class_sizes)
    assert all(upper <= lower for lower, upper in zip(sizes, sizes[1:]))


def test_batches_and_single_adds_build_the_same_index() -> None:
    labels = mixed_labels([60, 25, 8, 2], 3)
    vectors = random_vectors(len(labels), 3)
    whole = build_in_chunks(vectors, labels, len(labels), 4)
    in_pieces = build_in_chunks(vectors, labels, 7, 4)
    one_by_one = build_in_chunks(vectors, labels, 1, 4)

    queries = random_vectors(20, 99)
    search = SearchConfig(neighbors=5, candidates=30)
    for other in (in_pieces, one_by_one):
        assert other.layer_sizes() == whole.layer_sizes()
        for query in queries:
            expected = whole.query(query, search)
            actual = other.query(query, search)
            assert actual.neighbors == expected.neighbors
            assert (actual.stats.distance_computations
                    == expected.stats.distance_computations)


def test_add_returns_consecutive_ids_across_calls() -> None:
    index = make_index(2)
    first = index.add(random_vectors(5, 0), labels_array([0] * 5))
    second = index.add(random_vectors(3, 1), labels_array([1] * 3))
    assert list(first) == [0, 1, 2, 3, 4]
    assert list(second) == [5, 6, 7]


def test_label_aware_policy_needs_labels_and_fails_without_side_effects() -> None:
    index = make_index(2)
    with pytest.raises(ValueError):
        index.add(random_vectors(3, 0))
    assert len(index) == 0


def test_recall_against_brute_force() -> None:
    labels = mixed_labels([200, 70, 20, 8, 2], 4)
    vectors = random_vectors(len(labels), 4)
    index = make_index(4)
    index.add(vectors, labels)

    search = SearchConfig(neighbors=10, candidates=100)
    queries = random_vectors(40, 123)
    hits = 0
    for query in queries:
        result: QueryResult = index.query(query, search)
        hits += len(set(result.ids) & exact_neighbors(vectors, query, 10))
    assert hits / (10 * len(queries)) >= 0.9


def test_rare_class_nodes_are_found_by_their_own_vectors() -> None:

    labels = mixed_labels([200, 70, 20, 8, 2], 5)
    vectors = random_vectors(len(labels), 5)
    index = make_index(4)
    index.add(vectors, labels)

    search = SearchConfig(neighbors=1, candidates=len(labels))
    rare_ids = [int(node_id) for node_id in np.flatnonzero(labels >= 3)]
    assert len(rare_ids) == 10
    for node_id in rare_ids:
        result = index.query(vectors[node_id], search)
        assert result.ids == [node_id]
        assert result.neighbors[0].distance == pytest.approx(0.0, abs=1e-6)
