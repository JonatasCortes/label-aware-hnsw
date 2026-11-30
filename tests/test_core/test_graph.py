"""Behavior tests for LayeredGraph: nesting, entry point, promotion, links."""

import pytest

from src.core.graph import LayeredGraph
from src.core.types import LayerId, NodeId


def build(tops: dict[NodeId, LayerId]) -> LayeredGraph:
    """Register nodes in dict order through the public API."""
    graph = LayeredGraph()
    for node_id, top_layer in tops.items():
        graph.register_node(node_id, top_layer)
    return graph


def neighbors_of(graph: LayeredGraph, node_id: NodeId, layer_id: LayerId) -> list[NodeId]:
    return list(graph.neighbors(node_id, layer_id))


def test_empty_graph_state() -> None:
    graph = LayeredGraph()
    assert len(graph) == 0
    assert graph.top_layer == -1
    assert graph.entry_point is None


def test_nothing_is_contained_in_an_empty_graph() -> None:
    graph = LayeredGraph()
    assert not graph.contains(0, 0)
    assert not graph.contains(0, -1)


def test_first_node_creates_layer_zero_and_becomes_entry_point() -> None:
    graph = LayeredGraph()
    assert graph.register_node(7, 0) is True
    assert graph.top_layer == 0
    assert graph.entry_point == 7
    assert len(graph) == 1


def test_node_is_present_in_every_layer_up_to_its_top_and_no_higher() -> None:
    graph = build({0: 0, 1: 3})
    for layer_id in range(4):
        assert graph.contains(1, layer_id)
    assert graph.contains(0, 0)
    for layer_id in (1, 2, 3):
        assert not graph.contains(0, layer_id)


def test_top_layer_of_reports_the_registered_top() -> None:
    graph = build({0: 0, 1: 2, 2: 1})
    assert [graph.top_layer_of(node_id) for node_id in (0, 1, 2)] == [0, 2, 1]


def test_new_node_starts_with_empty_neighbors_in_all_its_layers() -> None:
    graph = build({0: 2})
    for layer_id in range(3):
        assert neighbors_of(graph, 0, layer_id) == []


def test_returns_false_when_top_does_not_exceed_current_top() -> None:
    graph = build({0: 2})
    assert graph.register_node(1, 0) is False
    assert graph.register_node(2, 1) is False
    assert graph.register_node(3, 2) is False


def test_returns_true_only_when_a_higher_layer_is_created() -> None:
    graph = build({0: 0})
    assert graph.register_node(1, 1) is True
    assert graph.register_node(2, 1) is False
    assert graph.register_node(3, 4) is True


def test_entry_point_changes_only_when_a_new_top_layer_appears() -> None:
    graph = build({0: 1})
    assert graph.entry_point == 0
    graph.register_node(1, 1)
    graph.register_node(2, 0)
    assert graph.entry_point == 0
    graph.register_node(3, 2)
    assert graph.entry_point == 3
    graph.register_node(4, 2)
    assert graph.entry_point == 3


def test_jumping_several_layers_creates_all_of_them() -> None:
    graph = build({0: 0, 1: 3})
    assert graph.top_layer == 3
    assert [graph.layer_size(layer_id)
            for layer_id in range(4)] == [2, 1, 1, 1]


def test_len_counts_nodes_not_layer_entries() -> None:
    graph = build({0: 3, 1: 0, 2: 1})
    assert len(graph) == 3


@pytest.mark.parametrize("bad_top", [-1, -5])
def test_register_rejects_negative_top_layer_and_changes_nothing(bad_top: int) -> None:
    graph = build({0: 1})
    with pytest.raises(ValueError):
        graph.register_node(1, bad_top)
    assert len(graph) == 1
    assert graph.top_layer == 1
    assert not graph.contains(1, 0)


def test_register_rejects_duplicate_id_and_changes_nothing() -> None:
    graph = build({0: 0, 1: 1})
    with pytest.raises(ValueError):
        graph.register_node(0, 5)
    assert len(graph) == 2
    assert graph.top_layer == 1
    assert graph.top_layer_of(0) == 0
    assert graph.entry_point == 1


def test_layer_size_and_nodes_in_layer_follow_nesting() -> None:
    graph = build({0: 0, 1: 2, 2: 1, 3: 0})
    assert graph.layer_size(0) == 4
    assert graph.layer_size(1) == 2
    assert graph.layer_size(2) == 1
    assert set(graph.nodes_in_layer(0)) == {0, 1, 2, 3}
    assert set(graph.nodes_in_layer(1)) == {1, 2}
    assert set(graph.nodes_in_layer(2)) == {1}


def test_upper_layers_are_subsets_of_lower_layers() -> None:
    graph = build({0: 0, 1: 3, 2: 1, 3: 2, 4: 0, 5: 1})
    for layer_id in range(1, graph.top_layer + 1):
        assert set(graph.nodes_in_layer(layer_id)) <= set(
            graph.nodes_in_layer(layer_id - 1))


def test_contains_is_false_above_top_below_zero_and_for_unknown_nodes() -> None:
    graph = build({0: 1})
    assert not graph.contains(0, 2)
    assert not graph.contains(0, -1)
    assert not graph.contains(99, 0)


def test_top_layer_of_rejects_unregistered_node() -> None:
    graph = build({0: 0})
    with pytest.raises(ValueError):
        graph.top_layer_of(5)


def test_set_neighbors_replaces_the_previous_list() -> None:
    graph = build({0: 0, 1: 0, 2: 0, 3: 0})
    graph.set_neighbors(0, 0, [1, 2])
    graph.set_neighbors(0, 0, [3])
    assert neighbors_of(graph, 0, 0) == [3]


def test_set_neighbors_keeps_the_given_order() -> None:
    graph = build({0: 0, 1: 0, 2: 0, 3: 0})
    graph.set_neighbors(0, 0, [3, 1, 2])
    assert neighbors_of(graph, 0, 0) == [3, 1, 2]


def test_set_neighbors_does_not_alias_the_callers_list() -> None:
    graph = build({0: 0, 1: 0, 2: 0})
    given = [1]
    graph.set_neighbors(0, 0, given)
    given.append(2)
    assert neighbors_of(graph, 0, 0) == [1]


def test_add_neighbor_appends_at_the_end() -> None:
    graph = build({0: 0, 1: 0, 2: 0})
    graph.add_neighbor(0, 0, 2)
    graph.add_neighbor(0, 0, 1)
    assert neighbors_of(graph, 0, 0) == [2, 1]


def test_links_are_directed() -> None:
    graph = build({0: 0, 1: 0})
    graph.add_neighbor(0, 0, 1)
    assert neighbors_of(graph, 0, 0) == [1]
    assert neighbors_of(graph, 1, 0) == []
    graph.set_neighbors(1, 0, [0])
    graph.set_neighbors(0, 0, [])
    assert neighbors_of(graph, 1, 0) == [0]


def test_layers_have_independent_neighbor_lists() -> None:
    graph = build({0: 1, 1: 1, 2: 1})
    graph.set_neighbors(0, 0, [1, 2])
    graph.set_neighbors(0, 1, [2])
    graph.add_neighbor(0, 1, 1)
    assert neighbors_of(graph, 0, 0) == [1, 2]
    assert neighbors_of(graph, 0, 1) == [2, 1]


def test_nodes_do_not_share_neighbor_lists() -> None:
    graph = build({0: 0, 1: 0, 2: 0})
    graph.add_neighbor(0, 0, 2)
    assert neighbors_of(graph, 1, 0) == []


def test_registering_a_node_does_not_touch_existing_links() -> None:
    graph = build({0: 0, 1: 0})
    graph.set_neighbors(0, 0, [1])
    graph.register_node(2, 3)
    assert neighbors_of(graph, 0, 0) == [1]


def test_promote_raises_the_top_layer_and_joins_every_layer_in_between() -> None:
    graph = build({0: 0, 1: 3})
    graph.promote(0, 3)
    assert graph.top_layer_of(0) == 3
    for layer_id in range(4):
        assert graph.contains(0, layer_id)
        assert 0 in graph.nodes_in_layer(layer_id)


def test_promote_keeps_layers_nested() -> None:
    graph = build({0: 0, 1: 0, 2: 4})
    graph.promote(0, 2)
    graph.promote(1, 4)
    for layer_id in range(1, graph.top_layer + 1):
        assert set(graph.nodes_in_layer(layer_id)) <= set(
            graph.nodes_in_layer(layer_id - 1))


def test_promoted_node_has_empty_neighbors_in_the_new_layers() -> None:
    graph = build({0: 0, 1: 2})
    graph.promote(0, 2)
    assert neighbors_of(graph, 0, 1) == []
    assert neighbors_of(graph, 0, 2) == []


def test_promote_keeps_existing_links() -> None:
    graph = build({0: 1, 1: 0, 2: 3})
    graph.set_neighbors(0, 0, [1])
    graph.set_neighbors(0, 1, [])
    graph.promote(0, 3)
    assert neighbors_of(graph, 0, 0) == [1]


def test_promote_to_current_or_lower_layer_does_nothing() -> None:
    graph = build({0: 2, 1: 3})
    graph.set_neighbors(0, 2, [1])
    graph.promote(0, 2)
    graph.promote(0, 0)
    assert graph.top_layer_of(0) == 2
    assert neighbors_of(graph, 0, 2) == [1]
    assert graph.layer_size(3) == 1


def test_promote_never_changes_the_entry_point_or_other_nodes() -> None:
    graph = build({0: 0, 1: 0, 2: 3})
    graph.promote(0, 3)
    assert graph.entry_point == 2
    assert graph.top_layer_of(1) == 0
    assert graph.top_layer == 3


def test_promote_rejects_a_layer_that_does_not_exist_and_changes_nothing() -> None:
    graph = build({0: 0, 1: 2})
    with pytest.raises(ValueError):
        graph.promote(0, 3)
    assert graph.top_layer_of(0) == 0
    assert graph.top_layer == 2
    assert not graph.contains(0, 1)


def test_promote_rejects_unregistered_node() -> None:
    graph = build({0: 2})
    with pytest.raises(ValueError):
        graph.promote(5, 1)
    assert len(graph) == 1
