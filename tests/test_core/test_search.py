"""Behavior tests for LayerSearcher: layer search and greedy descent.

Graphs are built by hand on 1-D or 2-D points, so the expected answers and
step counts were worked out on paper, not taken from the code's output.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from numpy import float32

from src.core.graph import LayeredGraph
from src.core.search import LayerSearcher
from src.core.space import Metric, Space
from src.core.types import FloatArray, LayerId, NodeId

World = tuple[LayeredGraph, Space, LayerSearcher]


def points_of(*coordinates: Sequence[float]) -> FloatArray:
    return np.array(coordinates, dtype=float32)


def query_of(space: Space, *coordinates: float) -> FloatArray:
    return space.prepare_query(np.array(coordinates, dtype=float32))


def build_world(points: FloatArray, tops: Sequence[LayerId] | None = None) -> World:
    """Store the points and register every node, with no links yet."""
    space = Space(points.shape[1], Metric.EUCLIDEAN)
    space.add(points)
    graph = LayeredGraph()
    for node_id in range(len(points)):
        graph.register_node(node_id, 0 if tops is None else tops[node_id])
    return graph, space, LayerSearcher(graph, space)


def link(graph: LayeredGraph, layer_id: LayerId, *edges: tuple[NodeId, NodeId]) -> None:
    """Link each pair in both directions."""
    for first, second in edges:
        graph.add_neighbor(first, layer_id, second)
        graph.add_neighbor(second, layer_id, first)


def chain(count: int) -> World:
    """Nodes 0..count-1 at x = id, each linked to its adjacent nodes."""
    points = np.arange(count, dtype=float32).reshape(count, 1)
    world = build_world(points)
    link(world[0], 0, *[(i, i + 1) for i in range(count - 1)])
    return world


def complete_graph(points: FloatArray) -> World:
    world = build_world(points)
    count = len(points)
    link(world[0], 0, *[(i, j) for i in range(count)
         for j in range(i + 1, count)])
    return world


def test_walks_along_a_line_and_returns_the_closest_nodes_sorted() -> None:
    _, space, searcher = chain(10)
    found = searcher.search_layer(query_of(space, 6.2), [0], 3, 0)
    assert [candidate.id for candidate in found] == [6, 7, 5]
    assert [candidate.distance for candidate in found] == pytest.approx(
        [0.04, 0.64, 1.44], abs=1e-5)


def test_stops_before_reaching_the_end_of_the_line() -> None:
    """Hand trace: nodes 0..8 are reached, node 9 never is."""
    _, space, searcher = chain(10)
    searcher.search_layer(query_of(space, 6.2), [0], 3, 0)
    stats = space.stats
    assert stats.nodes_visited == 9
    assert stats.distance_computations == 9
    assert stats.hops_per_layer[0] == 8


def test_limit_one_stops_as_soon_as_no_neighbor_improves() -> None:
    """Query at the entry node: its only neighbor is worse, so we stop."""
    _, space, searcher = chain(4)
    found = searcher.search_layer(query_of(space, 0.0), [0], 1, 0)
    assert [candidate.id for candidate in found] == [0]
    assert space.stats.distance_computations == 2
    assert space.stats.nodes_visited == 2
    assert space.stats.hops_per_layer[0] == 1


def test_large_limit_explores_everything_reachable_once() -> None:
    _, space, searcher = chain(4)
    found = searcher.search_layer(query_of(space, 0.0), [0], 4, 0)
    assert [candidate.id for candidate in found] == [0, 1, 2, 3]
    assert space.stats.distance_computations == 4
    assert space.stats.nodes_visited == 4
    assert space.stats.hops_per_layer[0] == 4


def test_complete_graph_gives_the_exact_nearest_neighbors() -> None:
    generator = np.random.default_rng(5)
    points = generator.normal(size=(40, 5)).astype(float32)
    query = generator.normal(size=5).astype(float32)
    _, space, searcher = complete_graph(points)

    found = searcher.search_layer(space.prepare_query(query), [17], 7, 0)

    differences: npt.NDArray[np.float64] = points.astype(
        np.float64) - query.astype(np.float64)
    squared: npt.NDArray[np.float64] = (differences ** 2).sum(axis=1)
    expected = [int(node_id) for node_id in np.argsort(squared)[:7]]
    assert [candidate.id for candidate in found] == expected
    assert space.stats.distance_computations == 40


def test_limit_larger_than_the_graph_returns_every_node_sorted() -> None:
    _, space, searcher = chain(5)
    found = searcher.search_layer(query_of(space, 2.0), [4], 50, 0)
    assert sorted(candidate.id for candidate in found) == [0, 1, 2, 3, 4]
    assert [c.distance for c in found] == sorted(c.distance for c in found)


def test_only_nodes_reachable_from_the_entry_are_returned() -> None:
    points = points_of([0], [1], [2], [10], [11], [12])
    graph, space, searcher = build_world(points)
    link(graph, 0, (0, 1), (1, 2), (3, 4), (4, 5))
    found = searcher.search_layer(query_of(space, 11.0), [0], 10, 0)
    assert [candidate.id for candidate in found] == [2, 1, 0]
    assert space.stats.nodes_visited == 3


def test_links_are_followed_only_in_their_direction() -> None:
    graph, space, searcher = build_world(points_of([0], [5]))
    graph.add_neighbor(0, 0, 1)
    query = query_of(space, 0.0)
    from_target = searcher.search_layer(query, [1], 10, 0)
    assert [candidate.id for candidate in from_target] == [1]
    from_source = searcher.search_layer(query, [0], 10, 0)
    assert [candidate.id for candidate in from_source] == [0, 1]


@pytest.mark.parametrize("coordinates", [(1.0, -1.0), (-1.0, 1.0)])
def test_equal_distances_are_ordered_by_node_id(coordinates: tuple[float, float]) -> None:
    points = points_of([coordinates[0]], [coordinates[1]], [5.0])
    _, space, searcher = complete_graph(points)
    query = query_of(space, 0.0)
    assert [c.id for c in searcher.search_layer(query, [2], 1, 0)] == [0]
    assert [c.id for c in searcher.search_layer(query, [2], 3, 0)] == [0, 1, 2]


def test_several_entry_nodes_are_all_counted_and_considered() -> None:
    _, space, searcher = build_world(points_of([0], [1], [2]))
    found = searcher.search_layer(query_of(space, 0.0), [0, 1, 2], 2, 0)
    assert [candidate.id for candidate in found] == [0, 1]
    assert space.stats.nodes_visited == 3
    assert space.stats.distance_computations == 3
    assert space.stats.hops_per_layer[0] == 2


def test_search_uses_the_links_of_the_requested_layer() -> None:
    """Layer 1 skips node 1: 0 <-> 2. Layer 0 is the full chain."""
    graph, space, searcher = build_world(
        points_of([0], [1], [2]), tops=[1, 0, 1])
    link(graph, 0, (0, 1), (1, 2))
    link(graph, 1, (0, 2))
    found = searcher.search_layer(query_of(space, 2.0), [0], 1, 1)
    assert [candidate.id for candidate in found] == [2]
    assert space.stats.nodes_visited == 2
    assert space.stats.hops_per_layer[1] == 2
    assert space.stats.hops_per_layer[0] == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_result_invariants_on_a_random_neighbor_graph(seed: int) -> None:
    generator = np.random.default_rng(seed)
    points = generator.normal(size=(60, 2)).astype(float32)
    query = generator.normal(size=2).astype(float32)
    graph, space, searcher = build_world(points)

    points64: npt.NDArray[np.float64] = points.astype(np.float64)
    linked: set[tuple[int, int]] = set()
    for node_id in range(60):
        gaps: npt.NDArray[np.float64] = (
            (points64 - points64[node_id]) ** 2).sum(axis=1)
        for other in np.argsort(gaps)[1:6]:
            pair = (min(node_id, int(other)), max(node_id, int(other)))
            if pair not in linked:
                linked.add(pair)
                link(graph, 0, pair)

    for node_id in range(60):
        neighbors = list(graph.neighbors(node_id, 0))
        assert len(set(neighbors)) == len(neighbors)

    found = searcher.search_layer(space.prepare_query(query), [0], 10, 0)

    ids = [candidate.id for candidate in found]
    assert 1 <= len(found) <= 10
    assert len(set(ids)) == len(ids)
    assert found == sorted(found)
    query64: npt.NDArray[np.float64] = query.astype(np.float64)
    for candidate in found:
        true_distance = float(((points64[candidate.id] - query64) ** 2).sum())
        assert candidate.distance == pytest.approx(
            true_distance, rel=1e-4, abs=1e-5)
    stats = space.stats
    assert stats.distance_computations == stats.nodes_visited
    assert stats.total_hops <= stats.nodes_visited
    assert stats.nodes_visited <= 60


def three_layer_world() -> World:
    """x = 0..9. Layer 2: {0, 9}. Layer 1: {0, 3, 6, 9}. Layer 0: all."""
    tops = [2, 0, 0, 1, 0, 0, 1, 0, 0, 2]
    graph, space, searcher = build_world(
        np.arange(10, dtype=float32).reshape(10, 1), tops)
    link(graph, 2, (0, 9))
    link(graph, 1, (0, 3), (3, 6), (6, 9))
    link(graph, 0, *[(i, i + 1) for i in range(9)])
    return graph, space, searcher


def test_descend_picks_the_closest_node_of_each_layer() -> None:
    _, space, searcher = three_layer_world()
    query = query_of(space, 6.4)
    assert searcher.descend(query, 0, 2, 2) == 9
    assert searcher.descend(query, 0, 2, 1) == 6
    assert searcher.descend(query, 0, 2, 0) == 6


def test_descend_searches_exactly_the_layers_between_from_and_to() -> None:
    _, space, searcher = three_layer_world()
    query = query_of(space, 6.4)
    searcher.descend(query, 0, 2, 1)
    assert set(space.stats.hops_per_layer) == {1, 2}
    space.stats.reset()
    searcher.descend(query, 0, 2, 2)
    assert set(space.stats.hops_per_layer) == {2}


def test_descend_does_nothing_when_to_layer_is_above_from_layer() -> None:
    _, space, searcher = three_layer_world()
    assert searcher.descend(query_of(space, 6.4), 3, 1, 2) == 3
    assert space.stats.distance_computations == 0
    assert space.stats.nodes_visited == 0


def test_descend_is_greedy_and_does_not_keep_a_wide_candidate_list() -> None:
    """A -> B moves away from the query, B -> C reaches it.

    Greedy descent (one candidate per layer) stops at A. A search that
    keeps more candidates crosses the bad step and finds C.
    """
    points = points_of([0, 0], [-1, 0], [10, 0])
    graph, space, searcher = build_world(points)
    link(graph, 0, (0, 1), (1, 2))
    query = query_of(space, 10.0, 0.0)

    assert searcher.descend(query, 0, 0, 0) == 0
    wide = searcher.search_layer(query, [0], 3, 0)
    assert wide[0].id == 2
