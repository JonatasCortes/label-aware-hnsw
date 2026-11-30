"""Behavior tests for NodeInserter: layering, linking, pruning and promotion.

The level policy is replaced by a scripted one, so each test decides which
layer every node gets and the expected graph was worked out by hand.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from numpy import float32

from src.config import IndexConfig
from src.core.graph import LayeredGraph
from src.core.insertion import NodeInserter
from src.core.space import Metric, Space
from src.core.types import ClassLabel, FloatArray, LayerId, NodeId


class ScriptedPolicy:
    """Returns the layers it was given and records how it was called."""

    def __init__(self, tops: Sequence[LayerId],
                 promotions: Mapping[LayerId, Sequence[NodeId]] | None = None) -> None:
        self.tops = tops
        self.promotions = promotions or {}
        self.graph: LayeredGraph | None = None
        self.assign_calls: list[tuple[NodeId, ClassLabel | None]] = []
        self.node_existed_when_asked: list[bool] = []
        self.promote_calls: list[tuple[LayerId, NodeId | None]] = []

    @property
    def requires_labels(self) -> bool:
        return False

    def assign_top_layer(self, node_id: NodeId, label: ClassLabel | None) -> LayerId:
        self.assign_calls.append((node_id, label))
        if self.graph is not None:
            self.node_existed_when_asked.append(
                self.graph.contains(node_id, 0))
        return self.tops[node_id]

    def nodes_to_promote(self, new_top_layer: LayerId) -> Sequence[NodeId]:
        entry = None if self.graph is None else self.graph.entry_point
        self.promote_calls.append((new_top_layer, entry))
        return self.promotions.get(new_top_layer, ())


class World(NamedTuple):
    config: IndexConfig
    graph: LayeredGraph
    space: Space
    inserter: NodeInserter
    policy: ScriptedPolicy


def build_world(points: FloatArray, tops: Sequence[LayerId],
                promotions: Mapping[LayerId, Sequence[NodeId]] | None = None,
                max_neighbors: int = 4, candidates: int = 8, factor: int = 2) -> World:
    """Store every vector (as HnswIndex.add does) but insert no node yet."""
    config = IndexConfig(dimension=points.shape[1], metric=Metric.EUCLIDEAN,
                         max_neighbors=max_neighbors,
                         construction_candidates=candidates,
                         bottom_layer_factor=factor)
    space = Space(config.dimension, config.metric)
    space.add(points)
    graph = LayeredGraph()
    policy = ScriptedPolicy(tops, promotions)
    policy.graph = graph
    return World(config, graph, space,
                 NodeInserter(config, graph, space, policy), policy)


def insert_all(world: World) -> None:
    for node_id in range(len(world.space)):
        world.inserter.insert(node_id, None)


def line(count: int) -> FloatArray:
    return np.arange(count, dtype=float32).reshape(count, 1)


def random_points(count: int, seed: int) -> FloatArray:
    return np.random.default_rng(seed).normal(size=(count, 2)).astype(float32)


def layered_tops(count: int) -> list[LayerId]:
    return [2 if i % 20 == 0 else 1 if i % 4 == 0 else 0 for i in range(count)]


def neighbors_of(world: World, node_id: NodeId, layer_id: LayerId) -> list[NodeId]:
    return list(world.graph.neighbors(node_id, layer_id))


def adjacency(graph: LayeredGraph) -> dict[tuple[LayerId, NodeId], list[NodeId]]:
    return {(layer_id, node_id): list(graph.neighbors(node_id, layer_id))
            for layer_id in range(graph.top_layer + 1)
            for node_id in graph.nodes_in_layer(layer_id)}


def test_first_node_is_the_entry_point_with_no_links_and_no_work() -> None:
    world = build_world(line(1), tops=[2])
    world.inserter.insert(0, None)
    assert world.graph.entry_point == 0
    assert world.graph.top_layer == 2
    for layer_id in range(3):
        assert neighbors_of(world, 0, layer_id) == []
    assert world.space.stats.distance_computations == 0


def test_policy_is_asked_once_per_node_in_order_before_the_node_exists() -> None:
    world = build_world(line(3), tops=[0, 0, 0])
    for node_id, label in ((0, 5), (1, None), (2, 5)):
        world.inserter.insert(node_id, label)
    assert world.policy.assign_calls == [(0, 5), (1, None), (2, 5)]
    assert world.policy.node_existed_when_asked == [False, False, False]


def test_every_node_gets_exactly_the_layer_the_policy_chose() -> None:
    tops = [0, 3, 1, 0, 2]
    world = build_world(line(5), tops)
    insert_all(world)
    assert [world.graph.top_layer_of(i) for i in range(5)] == tops
    assert [world.graph.layer_size(layer_id)
            for layer_id in range(4)] == [5, 3, 2, 1]
    assert world.graph.entry_point == 1


def test_with_few_nodes_every_node_links_to_every_other() -> None:
    """5 nodes, max_neighbors 4: every selection keeps all candidates, the
    search sees every node, and no list exceeds its limit (8 in layer 0)."""
    world = build_world(line(5), tops=[0] * 5)
    insert_all(world)
    for node_id in range(5):
        others = [other for other in range(5) if other != node_id]
        assert sorted(neighbors_of(world, node_id, 0)) == others


def test_each_insertion_into_a_complete_graph_costs_one_distance_per_existing_node() -> None:
    """Node k reaches the k existing nodes once each: 0, 1, 3, 6, 10 in total."""
    world = build_world(line(5), tops=[0] * 5)
    totals: list[int] = []
    for node_id in range(5):
        world.inserter.insert(node_id, None)
        totals.append(world.space.stats.distance_computations)
    assert totals == [0, 1, 3, 6, 10]


def test_node_below_the_top_links_in_its_own_layers_only() -> None:
    """Node 0 reaches layer 2, node 1 only layer 1. Hand trace: the descent
    crosses layer 2, then node 1 links to node 0 in layers 1 and 0."""
    world = build_world(line(2), tops=[2, 1])
    insert_all(world)
    assert neighbors_of(world, 1, 1) == [0]
    assert neighbors_of(world, 1, 0) == [0]
    assert neighbors_of(world, 0, 1) == [1]
    assert neighbors_of(world, 0, 0) == [1]
    assert neighbors_of(world, 0, 2) == []
    assert not world.graph.contains(1, 2)


def test_node_above_the_top_creates_layers_and_links_only_in_layer_zero() -> None:
    world = build_world(line(3), tops=[0, 0, 2])
    insert_all(world)
    graph = world.graph
    assert graph.entry_point == 2
    assert [graph.layer_size(layer_id) for layer_id in range(3)] == [3, 1, 1]
    assert sorted(neighbors_of(world, 2, 0)) == [0, 1]
    assert neighbors_of(world, 2, 1) == []
    assert neighbors_of(world, 2, 2) == []
    for old_node in (0, 1):
        assert 2 in neighbors_of(world, old_node, 0)
        assert not graph.contains(old_node, 1)


def test_descent_through_upper_layers_decides_where_the_search_starts() -> None:
    """Two islands in layer 0 ({0,1} near x=0 and {2,3} near x=100) joined
    only in layer 1 by 0<->2. The new node at x=100.5 must be routed to the
    far island by the descent. Starting from the entry point (node 0) it
    would have linked to the wrong island."""
    points = np.array([[0.0], [1.0], [100.0], [101.0], [100.5]], dtype=float32)
    tops = [1, 0, 1, 0, 0]
    world = build_world(points, tops)
    for node_id in range(4):
        world.graph.register_node(node_id, tops[node_id])
    for first, second, layer_id in ((0, 2, 1), (0, 1, 0), (2, 3, 0)):
        world.graph.add_neighbor(first, layer_id, second)
        world.graph.add_neighbor(second, layer_id, first)
    assert world.graph.entry_point == 0

    world.inserter.insert(4, None)

    assert sorted(neighbors_of(world, 4, 0)) == [2, 3]
    assert 4 not in neighbors_of(world, 0, 0)
    assert 4 not in neighbors_of(world, 1, 0)


def test_policy_is_asked_to_promote_only_when_a_new_layer_appears() -> None:
    """Calls for layer 0 (the very first node) are ignored here: whether the
    first node counts as 'creating' layer 0 is not specified."""
    world = build_world(line(5), tops=[0, 0, 1, 1, 2])
    insert_all(world)
    calls = world.policy.promote_calls
    assert len(calls) == len({layer_id for layer_id, _ in calls})

    assert [call for call in calls if call[0] > 0] == [(1, 2), (2, 4)]


def test_promoted_nodes_join_the_new_layer_and_get_linked() -> None:
    """Node 3 creates layer 1 and nodes 1 and 2 are promoted into it. Hand
    trace: 1 links to 3; 2 finds 3 and 1; layer 1 ends as a triangle."""
    world = build_world(line(4), tops=[0, 0, 0, 1], promotions={1: [1, 2]})
    insert_all(world)
    graph = world.graph
    assert set(graph.nodes_in_layer(1)) == {1, 2, 3}
    assert graph.top_layer_of(1) == 1
    assert graph.top_layer_of(2) == 1
    assert graph.top_layer_of(0) == 0
    for node_id in (1, 2, 3):
        expected = {1, 2, 3} - {node_id}
        assert sorted(neighbors_of(world, node_id, 1)) == sorted(expected)


def test_promotion_across_several_layers_links_every_new_layer() -> None:
    world = build_world(line(2), tops=[0, 2], promotions={2: [0]})
    insert_all(world)
    assert world.graph.top_layer_of(0) == 2
    for layer_id in (0, 1, 2):
        assert neighbors_of(world, 0, layer_id) == [1]
        assert neighbors_of(world, 1, layer_id) == [0]


def test_promotion_skips_nodes_that_already_reach_the_layer() -> None:
    """The policy lists the creator itself. It must not be linked to itself
    nor duplicated."""
    world = build_world(line(2), tops=[0, 1], promotions={1: [1, 0]})
    insert_all(world)
    assert neighbors_of(world, 1, 1) == [0]
    assert neighbors_of(world, 0, 1) == [1]


def assert_well_formed(world: World) -> None:
    graph = world.graph
    for layer_id in range(graph.top_layer + 1):
        limit = world.config.neighbors_limit(layer_id)
        for node_id in graph.nodes_in_layer(layer_id):
            links = neighbors_of(world, node_id, layer_id)
            assert len(links) <= limit
            assert node_id not in links
            assert len(set(links)) == len(links)
            assert all(graph.contains(other, layer_id) for other in links)


def test_lists_respect_their_limits_in_a_larger_random_build() -> None:
    world = build_world(random_points(80, seed=1), layered_tops(80),
                        max_neighbors=2, candidates=6)
    insert_all(world)
    assert_well_formed(world)
    assert len(world.graph) == 80
    assert [world.graph.top_layer_of(i) for i in range(80)] == layered_tops(80)


def test_layer_zero_uses_the_larger_limit_for_incoming_links() -> None:
    """With max_neighbors 2 and factor 2, back-links let some node hold more
    than 2 links in layer 0, and none may hold more than 4."""
    world = build_world(random_points(80, seed=1), layered_tops(80),
                        max_neighbors=2, candidates=6)
    insert_all(world)
    sizes = [len(neighbors_of(world, node_id, 0)) for node_id in range(80)]
    assert max(sizes) > 2
    assert max(sizes) <= 4


def test_a_new_node_chooses_at_most_max_neighbors_even_in_layer_zero() -> None:
    world = build_world(random_points(60, seed=2), [0] * 60,
                        max_neighbors=2, candidates=6)
    for node_id in range(60):
        world.inserter.insert(node_id, None)
        own = len(neighbors_of(world, node_id, 0))
        if node_id > 0:
            assert 1 <= own <= 2


def test_building_twice_from_the_same_input_gives_the_same_graph() -> None:
    points = random_points(50, seed=3)
    first = build_world(points, layered_tops(
        50), max_neighbors=3, candidates=6)
    second = build_world(points, layered_tops(
        50), max_neighbors=3, candidates=6)
    insert_all(first)
    insert_all(second)
    assert adjacency(first.graph) == adjacency(second.graph)
    assert first.graph.entry_point == second.graph.entry_point
    assert first.space.stats == second.space.stats
