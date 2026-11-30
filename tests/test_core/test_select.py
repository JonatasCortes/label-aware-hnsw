"""Behavior tests for NeighborSelector: diverse selection and pruning.

The geometry is worked out by hand on 2-D points. X is the target node:

    X = (0, 0)   A = (1, 0)   B = (2, 0.1)   C = (0, 3)   D = (-2, 0)

A candidate is kept only if it is at least as close to X as to every node
already kept. B sits right behind A (B->A is about 1, B->X is about 4), so
A already gives access to B's region and B is rejected.
"""

from collections.abc import Sequence

import numpy as np
import pytest
from numpy import float32

from src.core.select import NeighborSelector
from src.core.space import Metric, Space
from src.core.types import Candidate, NodeId

Point = Sequence[float]

TARGET: Point = (0.0, 0.0)
A, B, C, D = (1.0, 0.0), (2.0, 0.1), (0.0, 3.0), (-2.0, 0.0)

EXAMPLE_POINTS: list[Point] = [A, B, C, D]
CLUSTER_POINTS: list[Point] = [(1.0, 0.0), (1.1, 0.0), (1.2, 0.0), (1.3, 0.0)]


def squared(first: Point, second: Point) -> float:
    return sum((a - b) ** 2 for a, b in zip(first, second))


def build_space(points: Sequence[Point]) -> Space:
    space = Space(len(points[0]), Metric.EUCLIDEAN)
    space.add(np.array(points, dtype=float32))
    return space


def candidates_for(target: Point, points: Sequence[Point], ids: Sequence[NodeId]) -> list[Candidate]:
    return [Candidate(squared(target, points[node_id]), node_id) for node_id in ids]


def assert_greedy_diversity(points: Sequence[Point], ordered: list[Candidate],
                            result_ids: list[NodeId], limit: int) -> None:
    """Check a result against the rule, using only plain-Python geometry.

    Walking the candidates closest first: a kept candidate must not be
    closer to an earlier kept one than to the target, and a skipped
    candidate must be. Candidates after the last kept one only need to be
    examined when the result is shorter than ``limit``.
    """
    order = [candidate.id for candidate in ordered]
    positions = [order.index(node_id) for node_id in result_ids]
    assert positions == sorted(positions)
    examined = ordered if len(
        result_ids) < limit else ordered[:positions[-1] + 1]
    chosen: list[NodeId] = []
    for candidate in examined:
        conflicts = [kept for kept in chosen
                     if squared(points[candidate.id], points[kept]) < candidate.distance]
        if candidate.id in result_ids:
            assert not conflicts
            chosen.append(candidate.id)
        else:
            assert conflicts


def test_rejects_the_candidate_hiding_behind_a_closer_one() -> None:
    space = build_space(EXAMPLE_POINTS)
    candidates = candidates_for(TARGET, EXAMPLE_POINTS, [0, 1, 2, 3])
    chosen = NeighborSelector(space).select(candidates, 3)

    assert [candidate.id for candidate in chosen] == [0, 3, 2]


def test_selected_candidates_keep_their_distances_to_the_target() -> None:
    space = build_space(EXAMPLE_POINTS)
    candidates = candidates_for(TARGET, EXAMPLE_POINTS, [0, 1, 2, 3])
    chosen = NeighborSelector(space).select(candidates, 3)
    assert [candidate.distance for candidate in chosen] == pytest.approx([
                                                                         1.0, 4.0, 9.0])


def test_result_does_not_depend_on_the_input_order() -> None:
    space = build_space(EXAMPLE_POINTS)
    candidates = candidates_for(TARGET, EXAMPLE_POINTS, [2, 1, 3, 0])
    chosen = NeighborSelector(space).select(candidates, 3)
    assert [candidate.id for candidate in chosen] == [0, 3, 2]


def test_a_tight_cluster_keeps_only_its_closest_member() -> None:
    """Fewer than ``limit`` neighbors is a valid outcome."""
    space = build_space(CLUSTER_POINTS)
    candidates = candidates_for(TARGET, CLUSTER_POINTS, [0, 1, 2, 3])
    chosen = NeighborSelector(space).select(candidates, 3)
    assert [candidate.id for candidate in chosen] == [0]


def test_equal_distance_to_a_kept_neighbor_is_accepted() -> None:
    """B is exactly as far from A as from X (26 and 26). Same as hnswlib:
    only a strictly closer kept neighbor rejects a candidate."""
    points: list[Point] = [(2.0, 0.0), (1.0, 5.0), (0.0, 100.0)]
    space = build_space(points)
    candidates = candidates_for(TARGET, points, [0, 1, 2])
    chosen = NeighborSelector(space).select(candidates, 2)
    assert [candidate.id for candidate in chosen] == [0, 1]


def test_select_does_not_modify_the_input_list() -> None:
    space = build_space(EXAMPLE_POINTS)
    candidates = candidates_for(TARGET, EXAMPLE_POINTS, [2, 1, 3, 0])
    snapshot = list(candidates)
    NeighborSelector(space).select(candidates, 3)
    assert candidates == snapshot


def test_keeps_everything_up_to_the_limit_even_if_clumped() -> None:
    space = build_space(CLUSTER_POINTS)
    candidates = candidates_for(TARGET, CLUSTER_POINTS, [0, 1, 2, 3])
    for limit in (4, 5, 100):
        chosen = NeighborSelector(space).select(candidates, limit)
        assert [candidate.id for candidate in chosen] == [0, 1, 2, 3]


def test_keeping_everything_is_sorted_and_breaks_ties_by_id() -> None:
    space = build_space([(float(i), 0.0) for i in range(10)])
    candidates = [Candidate(9.0, 3), Candidate(
        1.0, 7), Candidate(1.0, 2), Candidate(4.0, 5)]
    chosen = NeighborSelector(space).select(candidates, 10)
    assert chosen == [Candidate(1.0, 2), Candidate(1.0, 7),
                      Candidate(4.0, 5), Candidate(9.0, 3)]


def test_keeping_everything_computes_no_distances() -> None:
    space = build_space(CLUSTER_POINTS)
    candidates = candidates_for(TARGET, CLUSTER_POINTS, [0, 1, 2, 3])
    NeighborSelector(space).select(candidates, 4)
    assert space.stats.distance_computations == 0


def test_no_candidates_gives_an_empty_result() -> None:
    space = build_space(EXAMPLE_POINTS)
    assert NeighborSelector(space).select([], 3) == []


def test_counts_one_distance_per_already_kept_neighbor_for_each_candidate() -> None:
    """Hand count. A: none kept yet (0). D: vs [A] (1). B: vs [A, D] (2).
    C: vs [A, D] (2). Total 5."""
    space = build_space(EXAMPLE_POINTS)
    candidates = candidates_for(TARGET, EXAMPLE_POINTS, [0, 1, 2, 3])
    NeighborSelector(space).select(candidates, 3)
    assert space.stats.distance_computations == 5


def test_stops_examining_candidates_once_the_limit_is_reached() -> None:
    """Limit 2 is filled by A and D (0 + 1 distances). B and C are never tested."""
    space = build_space(EXAMPLE_POINTS)
    candidates = candidates_for(TARGET, EXAMPLE_POINTS, [0, 1, 2, 3])
    chosen = NeighborSelector(space).select(candidates, 2)
    assert [candidate.id for candidate in chosen] == [0, 3]
    assert space.stats.distance_computations == 1


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("limit", [3, 8])
def test_selection_follows_the_rule_on_random_points(seed: int, limit: int) -> None:
    generator = np.random.default_rng(seed)
    points: list[Point] = [[float(v) for v in row]
                           for row in generator.normal(size=(30, 3)).astype(float32)]
    target = [float(v) for v in generator.normal(size=3)]
    space = build_space(points)
    candidates = candidates_for(target, points, list(range(29, -1, -1)))

    chosen = NeighborSelector(space).select(candidates, limit)

    ordered = sorted(candidates)
    assert 1 <= len(chosen) <= limit
    assert chosen[0] == ordered[0]
    assert len({candidate.id for candidate in chosen}) == len(chosen)
    assert_greedy_diversity(
        points, ordered, [candidate.id for candidate in chosen], limit)


PRUNE_POINTS: list[Point] = [TARGET, A, B, C, D]


def test_prune_within_the_limit_returns_the_same_list_in_the_same_order() -> None:
    space = build_space(PRUNE_POINTS)
    neighbors = [4, 1, 3]
    result = NeighborSelector(space).prune(0, neighbors, 3)
    assert result == [4, 1, 3]
    assert result is not neighbors
    assert space.stats.distance_computations == 0


def test_prune_drops_the_redundant_neighbor_and_returns_closest_first() -> None:
    space = build_space(PRUNE_POINTS)
    result = NeighborSelector(space).prune(0, [3, 2, 4, 1], 3)
    assert result == [1, 4, 3]


def test_prune_measures_distances_from_the_pruned_node_not_from_the_origin() -> None:
    """Same shape as before, shifted so the node is at (10, 10)."""
    shifted: list[Point] = [(10.0 + x, 10.0 + y) for x, y in PRUNE_POINTS]
    space = build_space(shifted)
    assert NeighborSelector(space).prune(0, [3, 2, 4, 1], 3) == [1, 4, 3]


def test_prune_counts_the_distances_to_the_node_plus_the_selection() -> None:
    """4 distances to rank the neighbors + 5 from the selection (see above)."""
    space = build_space(PRUNE_POINTS)
    NeighborSelector(space).prune(0, [3, 2, 4, 1], 3)
    assert space.stats.distance_computations == 9


def test_prune_does_not_modify_the_neighbor_list() -> None:
    space = build_space(PRUNE_POINTS)
    neighbors = [3, 2, 4, 1]
    NeighborSelector(space).prune(0, neighbors, 3)
    assert neighbors == [3, 2, 4, 1]


@pytest.mark.parametrize("seed", range(5))
def test_prune_follows_the_rule_on_random_points(seed: int) -> None:
    generator = np.random.default_rng(seed)
    points: list[Point] = [[float(v) for v in row]
                           for row in generator.normal(size=(25, 3)).astype(float32)]
    space = build_space(points)
    neighbors = [int(i) for i in generator.permutation(np.arange(1, 25))]
    limit = 6

    result = NeighborSelector(space).prune(0, neighbors, limit)

    ordered = sorted(candidates_for(points[0], points, neighbors))
    assert 1 <= len(result) <= limit
    assert set(result) <= set(neighbors)
    assert 0 not in result
    assert result[0] == ordered[0].id
    assert_greedy_diversity(points, ordered, result, limit)
