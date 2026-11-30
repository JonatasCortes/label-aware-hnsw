"""Behavior tests for HnswIndex: the public add/query interface.

Most tests use a policy that puts every node in layer 0 and a configuration
(max_neighbors 16, 64 candidates in layer 0) under which an index of up to 17
nodes is a complete graph: each insertion keeps every candidate, so no
selection or pruning ever happens. There the exact answers and step counts
can be worked out by hand. Larger indexes are checked against brute force
computed independently in float64.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from numpy import float32, int64

from src.config import IndexConfig, SearchConfig
from src.core.index import HnswIndex
from src.core.space import Metric
from src.core.types import ClassLabel, FloatArray, LayerId, NodeId
from src.policies.classic import ClassicPolicy


COMPLETE_SIZE = 17


class FixedPolicy:
    """Puts nodes in the given layers (all in layer 0 by default) and records calls."""

    def __init__(self, tops: Sequence[LayerId] | None = None) -> None:
        self.tops = tops
        self.calls: list[tuple[NodeId, ClassLabel | None]] = []

    @property
    def requires_labels(self) -> bool:
        return False

    def assign_top_layer(self, node_id: NodeId, label: ClassLabel | None) -> LayerId:
        self.calls.append((node_id, label))
        return 0 if self.tops is None else self.tops[node_id]

    def nodes_to_promote(self, new_top_layer: LayerId) -> Sequence[NodeId]:
        return ()


def make_config(dimension: int, metric: Metric = Metric.EUCLIDEAN,
                max_neighbors: int = 16, candidates: int = 32) -> IndexConfig:
    return IndexConfig(dimension=dimension, metric=metric,
                       max_neighbors=max_neighbors,
                       construction_candidates=candidates)


def random_points(count: int, dimension: int, seed: int) -> FloatArray:
    generator = np.random.default_rng(seed)
    return generator.normal(size=(count, dimension)).astype(float32)


def complete_index(count: int = COMPLETE_SIZE, dimension: int = 4,
                   seed: int = 0) -> tuple[HnswIndex, FloatArray]:
    points = random_points(count, dimension, seed)
    index = HnswIndex(make_config(dimension), FixedPolicy())
    index.add(points)
    return index, points


def true_order(data: FloatArray, query: FloatArray) -> list[int]:
    """Ids sorted by squared Euclidean distance, computed in float64."""
    differences: npt.NDArray[np.float64] = data.astype(
        np.float64) - query.astype(np.float64)
    squared: npt.NDArray[np.float64] = (differences ** 2).sum(axis=1)
    return [int(node_id) for node_id in np.argsort(squared)]


def test_empty_index_state() -> None:
    index = HnswIndex(make_config(3), FixedPolicy())
    assert len(index) == 0
    assert index.layer_sizes() == ()
    assert index.build_stats.distance_computations == 0


def test_query_on_an_empty_index_is_an_error() -> None:
    index = HnswIndex(make_config(3), FixedPolicy())
    with pytest.raises(ValueError):
        index.query(np.zeros(3, dtype=float32), SearchConfig(1, 1))


def test_labels_with_the_wrong_length_are_rejected_and_nothing_is_inserted() -> None:
    policy = FixedPolicy()
    index = HnswIndex(make_config(2), policy)
    with pytest.raises(ValueError):
        index.add(random_points(3, 2, 0), np.array([1, 2], dtype=int64))
    assert len(index) == 0
    assert policy.calls == []


def test_vectors_with_the_wrong_dimension_are_rejected_and_the_index_stays_usable() -> None:
    index = HnswIndex(make_config(2), FixedPolicy())
    with pytest.raises(ValueError):
        index.add(random_points(3, 5, 0))
    assert len(index) == 0
    index.add(random_points(3, 2, 0))
    assert len(index) == 3


def test_query_with_the_wrong_shape_is_rejected_and_the_index_stays_usable() -> None:
    index, points = complete_index()
    with pytest.raises(ValueError):
        index.query(np.zeros(7, dtype=float32), SearchConfig(1, 1))
    assert index.query(points[0], SearchConfig(1, 1)).ids == [0]


def test_add_returns_consecutive_ids_across_batches() -> None:
    index = HnswIndex(make_config(2), FixedPolicy())
    assert index.add(random_points(4, 2, 0)) == range(0, 4)
    assert index.add(random_points(3, 2, 1)) == range(4, 7)
    assert len(index) == 7


def test_policy_receives_ids_in_order_and_labels_as_plain_ints() -> None:
    policy = FixedPolicy()
    index = HnswIndex(make_config(2), policy)
    index.add(random_points(3, 2, 0), np.array([7, 7, 2], dtype=int64))
    index.add(random_points(1, 2, 1), np.array([5], dtype=int64))
    assert policy.calls == [(0, 7), (1, 7), (2, 2), (3, 5)]
    assert all(type(label) is int for _, label in policy.calls)


def test_policy_receives_no_label_when_none_are_given() -> None:
    policy = FixedPolicy()
    HnswIndex(make_config(2), policy).add(random_points(2, 2, 0))
    assert policy.calls == [(0, None), (1, None)]


def test_layer_sizes_follow_the_layers_chosen_by_the_policy() -> None:
    index = HnswIndex(make_config(1), FixedPolicy([0, 2, 1, 0]))
    index.add(np.arange(4, dtype=float32).reshape(4, 1))
    assert index.layer_sizes() == (4, 2, 1)


def test_layer_sizes_of_the_classic_policy_shrink_from_the_bottom_up() -> None:
    index = HnswIndex(make_config(3), ClassicPolicy(16, seed=1))
    index.add(random_points(300, 3, 2))
    sizes = index.layer_sizes()
    assert sizes[0] == 300
    assert all(upper <= lower for lower, upper in zip(sizes, sizes[1:]))
    assert sizes[-1] >= 1


def test_query_returns_the_exact_nearest_neighbors_sorted_closest_first() -> None:
    index, points = complete_index()
    for seed in range(5):
        query = random_points(1, 4, 100 + seed)[0]
        found = index.query(query, SearchConfig(5, COMPLETE_SIZE))
        expected = true_order(points, query)[:5]
        assert found.ids == expected
        diffs: npt.NDArray[np.float64] = points[expected].astype(
            np.float64) - query.astype(np.float64)
        assert [n.distance for n in found.neighbors] == pytest.approx(
            list((diffs ** 2).sum(axis=1)), rel=1e-4, abs=1e-5)


def test_distances_are_squared_euclidean_on_a_hand_checked_line() -> None:
    points = np.arange(5, dtype=float32).reshape(5, 1)
    index = HnswIndex(make_config(1), FixedPolicy())
    index.add(points)
    found = index.query(np.array([3.2], dtype=float32), SearchConfig(3, 5))
    assert found.ids == [3, 4, 2]
    assert [n.distance for n in found.neighbors] == pytest.approx(
        [0.04, 0.64, 1.44], abs=1e-5)


def test_querying_a_stored_vector_finds_itself_at_distance_zero() -> None:
    index, points = complete_index()
    for node_id in range(COMPLETE_SIZE):
        found = index.query(points[node_id], SearchConfig(1, COMPLETE_SIZE))
        assert found.ids == [node_id]
        assert found.neighbors[0].distance == pytest.approx(0.0, abs=1e-5)


def test_returns_exactly_k_neighbors_when_enough_nodes_exist() -> None:
    index, points = complete_index()
    for k in (1, 4, COMPLETE_SIZE):
        assert len(index.query(
            points[0], SearchConfig(k, COMPLETE_SIZE)).ids) == k


def test_cosine_index_ignores_the_length_of_the_query() -> None:
    points = random_points(COMPLETE_SIZE, 4, 3)
    index = HnswIndex(make_config(4, Metric.COSINE), FixedPolicy())
    index.add(points)
    query = random_points(1, 4, 4)[0]
    search = SearchConfig(5, COMPLETE_SIZE)

    plain = index.query(query, search)
    scaled = index.query(query * float32(25.0), search)

    p64: npt.NDArray[np.float64] = points.astype(np.float64)
    q64: npt.NDArray[np.float64] = query.astype(np.float64)
    cosines: npt.NDArray[np.float64] = (p64 @ q64) / (
        np.linalg.norm(p64, axis=1) * float(np.linalg.norm(q64)))
    expected = [int(node_id) for node_id in np.argsort(1.0 - cosines)[:5]]
    assert plain.ids == expected
    assert scaled.ids == expected
    assert [n.distance for n in scaled.neighbors] == pytest.approx(
        [n.distance for n in plain.neighbors], abs=1e-5)


def test_vectors_added_after_a_query_can_be_found() -> None:
    index, _ = complete_index(count=10)
    query = random_points(1, 4, 50)[0]
    index.query(query, SearchConfig(3, 10))
    new_ids = index.add(query[np.newaxis, :])
    found = index.query(query, SearchConfig(3, 11))
    assert found.ids[0] == new_ids[0] == 10
    assert found.neighbors[0].distance == pytest.approx(0.0, abs=1e-6)


def test_query_stats_on_a_complete_graph_visit_and_measure_every_node_once() -> None:
    """Hand trace: the entry node reaches all 16 others in one hop, so every
    node is visited once and costs exactly one distance."""
    index, points = complete_index()
    stats = index.query(points[3], SearchConfig(5, COMPLETE_SIZE)).stats
    assert stats.distance_computations == COMPLETE_SIZE
    assert stats.nodes_visited == COMPLETE_SIZE
    assert set(stats.hops_per_layer) == {0}
    assert 1 <= stats.total_hops <= COMPLETE_SIZE


def test_a_query_reports_only_its_own_steps() -> None:
    index, points = complete_index()
    search = SearchConfig(5, COMPLETE_SIZE)
    first = index.query(points[0], search)
    second = index.query(points[0], search)
    assert first.stats == second.stats
    assert first.stats.distance_computations < index.build_stats.distance_computations


def test_stats_of_a_result_are_a_snapshot() -> None:
    index, points = complete_index()
    first = index.query(points[0], SearchConfig(5, COMPLETE_SIZE))
    before = first.stats.copy()
    index.query(points[1], SearchConfig(1, 1))
    assert first.stats == before


def test_build_stats_add_up_batch_by_batch() -> None:
    """Hand count: node k finds the k existing nodes (k distances) and its
    selection and links cost nothing in this size range. Total for n nodes:
    n(n-1)/2, so 45 for the first 10 and 136 for all 17."""
    points = random_points(COMPLETE_SIZE, 4, 0)
    index = HnswIndex(make_config(4), FixedPolicy())
    index.add(points[:10])
    assert index.build_stats.distance_computations == 45
    index.add(points[10:])
    assert index.build_stats.distance_computations == 136


def test_queries_do_not_change_build_stats() -> None:
    index, points = complete_index()
    before = index.build_stats
    index.query(points[0], SearchConfig(5, COMPLETE_SIZE))
    assert index.build_stats == before


def test_build_stats_returns_a_copy() -> None:
    index, _ = complete_index()
    snapshot = index.build_stats
    snapshot.record_distances(1000)
    snapshot.record_hop(9)
    assert index.build_stats.distance_computations == 136
    assert 9 not in index.build_stats.hops_per_layer


def test_query_many_equals_separate_queries_with_separate_stats() -> None:
    index, points = complete_index()
    queries = [points[2], points[9], random_points(1, 4, 7)[0]]
    search = SearchConfig(4, COMPLETE_SIZE)
    assert index.query_many(queries, search) == [
        index.query(q, search) for q in queries]
    assert index.query_many([], search) == []


def test_same_seed_gives_the_same_index_whether_added_at_once_or_in_batches() -> None:
    points = random_points(200, 3, 11)
    queries = random_points(10, 3, 12)
    search = SearchConfig(5, 20)

    whole = HnswIndex(make_config(3, max_neighbors=4, candidates=8),
                      ClassicPolicy(4, seed=5))
    whole.add(points)
    chunked = HnswIndex(make_config(3, max_neighbors=4, candidates=8),
                        ClassicPolicy(4, seed=5))
    for start, stop in ((0, 70), (70, 140), (140, 200)):
        chunked.add(points[start:stop])

    assert whole.layer_sizes() == chunked.layer_sizes()
    assert whole.build_stats == chunked.build_stats
    assert whole.query_many(list(queries), search) == chunked.query_many(
        list(queries), search)


@pytest.fixture(scope="module")
def big() -> tuple[HnswIndex, FloatArray]:
    data = random_points(500, 8, 21)
    index = HnswIndex(make_config(8, candidates=64), ClassicPolicy(16, seed=0))
    index.add(data)
    return index, data


def evaluate(index: HnswIndex, data: FloatArray, search: SearchConfig) -> tuple[float, float]:
    """Mean recall@k and mean distance computations over 40 random queries."""
    queries = random_points(40, 8, 22)
    recalls: list[float] = []
    costs: list[int] = []
    for query in queries:
        result = index.query(query, search)
        truth = set(true_order(data, query)[:search.neighbors])
        recalls.append(len(truth & set(result.ids)) / search.neighbors)
        costs.append(result.stats.distance_computations)
    return sum(recalls) / len(recalls), sum(costs) / len(costs)


def test_results_are_well_formed_on_a_larger_index(big: tuple[HnswIndex, FloatArray]) -> None:
    index, data = big
    for query in random_points(20, 8, 23):
        result = index.query(query, SearchConfig(10, 50))
        distances = [neighbor.distance for neighbor in result.neighbors]
        assert len(result.ids) == 10
        assert len(set(result.ids)) == 10
        assert distances == sorted(distances)
        assert all(0 <= node_id < len(data) for node_id in result.ids)


def test_recall_is_high_with_a_generous_candidate_list(big: tuple[HnswIndex, FloatArray]) -> None:
    index, data = big
    recall, _ = evaluate(index, data, SearchConfig(10, 100))
    assert recall >= 0.95


def test_a_larger_candidate_list_costs_more_distance_computations(big: tuple[HnswIndex, FloatArray]) -> None:
    index, data = big
    _, cheap = evaluate(index, data, SearchConfig(10, 10))
    _, costly = evaluate(index, data, SearchConfig(10, 100))
    assert costly > cheap
