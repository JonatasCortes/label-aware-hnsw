"""Behavior tests for SearchStats: counters, copy, reset and aggregation."""

from collections import Counter

from src.core.stats import SearchStats
from src.core.types import LayerId


def make_stats(distances: int, visits: int, hops: dict[LayerId, int]) -> SearchStats:
    """Build stats through the public recording API only."""
    stats = SearchStats()
    stats.record_distances(distances)
    stats.record_visits(visits)
    for layer_id, count in hops.items():
        for _ in range(count):
            stats.record_hop(layer_id)
    return stats


def test_new_stats_are_all_zero() -> None:
    stats = SearchStats()
    assert stats.distance_computations == 0
    assert stats.nodes_visited == 0
    assert stats.total_hops == 0
    assert not stats.hops_per_layer


def test_instances_do_not_share_their_hop_counter() -> None:
    first, second = SearchStats(), SearchStats()
    first.record_hop(0)
    assert second.total_hops == 0


def test_record_distances_defaults_to_one_and_accumulates() -> None:
    stats = SearchStats()
    stats.record_distances()
    assert stats.distance_computations == 1
    stats.record_distances(4)
    assert stats.distance_computations == 5


def test_record_visits_defaults_to_one_and_accumulates() -> None:
    stats = SearchStats()
    stats.record_visits()
    stats.record_visits(6)
    assert stats.nodes_visited == 7


def test_distance_and_visit_counters_are_independent() -> None:
    stats = SearchStats()
    stats.record_distances(10)
    assert stats.nodes_visited == 0
    stats.record_visits(3)
    assert stats.distance_computations == 10


def test_record_hop_counts_per_layer() -> None:
    stats = SearchStats()
    for layer_id in (0, 0, 0, 2, 2):
        stats.record_hop(layer_id)
    assert stats.hops_per_layer[0] == 3
    assert stats.hops_per_layer[2] == 2
    assert stats.hops_per_layer[1] == 0


def test_hops_do_not_touch_the_other_counters() -> None:
    stats = SearchStats()
    stats.record_hop(0)
    assert stats.distance_computations == 0
    assert stats.nodes_visited == 0


def test_total_hops_sums_every_layer() -> None:
    stats = make_stats(0, 0, {0: 5, 1: 2, 3: 1})
    assert stats.total_hops == 8


def test_reset_zeroes_every_counter() -> None:
    stats = make_stats(9, 4, {0: 3, 1: 1})
    stats.reset()
    assert stats.distance_computations == 0
    assert stats.nodes_visited == 0
    assert stats.total_hops == 0
    assert not stats.hops_per_layer


def test_reset_keeps_the_same_object_so_holders_see_it() -> None:
    """Space hands out its stats object; reset must not replace the counter."""
    stats = SearchStats()
    hops_before = stats.hops_per_layer
    stats.record_hop(0)
    stats.reset()
    assert stats.hops_per_layer is hops_before


def test_counting_works_normally_after_reset() -> None:
    stats = make_stats(9, 4, {0: 3})
    stats.reset()
    stats.record_distances(2)
    stats.record_hop(1)
    assert stats.distance_computations == 2
    assert stats.total_hops == 1
    assert stats.hops_per_layer[0] == 0


def test_copy_has_the_same_values() -> None:
    original = make_stats(7, 3, {0: 2, 1: 1})
    duplicate = original.copy()
    assert duplicate.distance_computations == 7
    assert duplicate.nodes_visited == 3
    assert dict(duplicate.hops_per_layer) == {0: 2, 1: 1}


def test_copy_is_not_the_same_object_nor_shares_the_counter() -> None:
    original = make_stats(1, 1, {0: 1})
    duplicate = original.copy()
    assert duplicate is not original
    assert duplicate.hops_per_layer is not original.hops_per_layer


def test_changing_the_original_does_not_change_the_copy() -> None:
    original = make_stats(7, 3, {0: 2})
    duplicate = original.copy()
    original.record_distances(100)
    original.record_visits(100)
    original.record_hop(0)
    original.record_hop(5)
    assert duplicate.distance_computations == 7
    assert duplicate.nodes_visited == 3
    assert dict(duplicate.hops_per_layer) == {0: 2}


def test_changing_the_copy_does_not_change_the_original() -> None:
    original = make_stats(7, 3, {0: 2})
    duplicate = original.copy()
    duplicate.record_hop(0)
    duplicate.reset()
    assert original.distance_computations == 7
    assert dict(original.hops_per_layer) == {0: 2}


def test_copy_taken_before_reset_keeps_the_query_result() -> None:
    """How HnswIndex.query uses it: copy the result, then reuse the counter."""
    live = make_stats(12, 5, {0: 4})
    snapshot = live.copy()
    live.reset()
    assert snapshot.distance_computations == 12
    assert snapshot.total_hops == 4


def test_add_sums_each_counter_and_merges_layers() -> None:
    first = make_stats(10, 4, {0: 3, 1: 1})
    second = make_stats(5, 2, {0: 2, 2: 6})
    total = first + second
    assert total.distance_computations == 15
    assert total.nodes_visited == 6
    assert dict(total.hops_per_layer) == {0: 5, 1: 1, 2: 6}
    assert total.total_hops == 12


def test_add_does_not_modify_its_operands() -> None:
    first = make_stats(10, 4, {0: 3})
    second = make_stats(5, 2, {0: 2, 1: 1})
    _ = first + second
    assert first.distance_computations == 10
    assert dict(first.hops_per_layer) == {0: 3}
    assert second.distance_computations == 5
    assert dict(second.hops_per_layer) == {0: 2, 1: 1}


def test_result_of_add_is_independent_of_its_operands() -> None:
    first = make_stats(1, 1, {0: 1})
    total = first + SearchStats()
    first.record_hop(0)
    first.record_distances(50)
    assert total.distance_computations == 1
    assert dict(total.hops_per_layer) == {0: 1}


def test_adding_empty_stats_changes_nothing() -> None:
    stats = make_stats(8, 3, {0: 2, 1: 1})
    total = stats + SearchStats()
    assert total == stats
    assert (SearchStats() + stats) == stats


def test_add_is_commutative_and_associative() -> None:
    first = make_stats(1, 2, {0: 3})
    second = make_stats(4, 5, {0: 1, 1: 2})
    third = make_stats(7, 8, {2: 9})
    assert first + second == second + first
    assert (first + second) + third == first + (second + third)


def test_sum_of_many_queries_then_divide_gives_the_mean() -> None:
    """How the benchmark averages: add per-query stats, divide by the count."""
    queries = [make_stats(100 + offset, 10, {0: 5}) for offset in range(4)]
    total = SearchStats()
    for stats in queries:
        total = total + stats
    assert total.distance_computations == 406
    assert total.distance_computations / len(queries) == 101.5
    assert total.hops_per_layer == Counter({0: 20})
