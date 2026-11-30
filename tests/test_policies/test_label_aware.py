"""Behavior of LabelAwarePolicy, checked against hand-derived expectations."""

import numpy as np
import pytest

from src.policies.label_aware import LabelAwarePolicy


def assign(policy: LabelAwarePolicy, labels: list[int]) -> list[int]:
    """Insert nodes 0..n-1 with the given classes and return their layers."""
    return [policy.assign_top_layer(node_id, label)
            for node_id, label in enumerate(labels)]


def shuffled_labels() -> list[int]:
    """Imbalanced classes in a reproducible, mixed order."""
    labels = [0] * 120 + [1] * 40 + [2] * 9 + [3] * 2 + [4]
    order = np.random.default_rng(0).permutation(len(labels))
    return [labels[position] for position in order]


@pytest.mark.parametrize("growth_factor", [-1, 0, 1])
def test_rejects_growth_factor_below_two(growth_factor: int) -> None:
    with pytest.raises(ValueError):
        LabelAwarePolicy(growth_factor)


def test_requires_a_label() -> None:
    policy = LabelAwarePolicy(2)
    with pytest.raises(ValueError):
        policy.assign_top_layer(0, None)


def test_first_node_of_first_class_goes_to_layer_zero() -> None:
    assert assign(LabelAwarePolicy(3), [0]) == [0]


def test_second_node_of_a_class_works_before_any_upper_layer_exists() -> None:
    assert assign(LabelAwarePolicy(3), [0, 0]) == [0, 0]


def test_layers_are_never_negative() -> None:
    layers = assign(LabelAwarePolicy(2), shuffled_labels())
    assert min(layers) >= 0


def test_class_reaching_growth_factor_creates_layer_one() -> None:
    assert assign(LabelAwarePolicy(3), [0, 0, 0]) == [0, 0, 1]


def test_ruler_heights_of_a_single_class_with_factor_two() -> None:
    assert assign(LabelAwarePolicy(2), [0] * 8) == [0, 1, 0, 2, 0, 1, 0, 3]


def test_ruler_heights_of_a_single_class_with_factor_three() -> None:
    assert assign(LabelAwarePolicy(3), [0] * 9) == [
        0, 0, 1, 0, 0, 0, 0, 0, 2]


def test_counts_are_kept_per_class_not_globally() -> None:
    assert assign(LabelAwarePolicy(3), [0, 1, 0, 1, 0]) == [0, 0, 0, 0, 1]


def test_first_node_of_a_new_class_joins_the_current_top() -> None:
    assert assign(LabelAwarePolicy(2), [0, 0, 0, 0, 1]) == [0, 1, 0, 2, 2]


def test_non_first_node_with_ruler_equal_to_top_stays_below_it() -> None:
    assert assign(LabelAwarePolicy(2), [0, 0, 1, 1]) == [0, 1, 1, 0]


def test_small_class_only_has_its_representative_above_layer_zero() -> None:
    layers = assign(LabelAwarePolicy(4), [0] * 4 + [1] * 3)
    assert layers == [0, 0, 0, 1, 1, 0, 0]


def test_same_sequence_gives_same_layers() -> None:
    labels = shuffled_labels()
    first = assign(LabelAwarePolicy(4), labels)
    second = assign(LabelAwarePolicy(4), labels)
    assert first == second


def test_top_layer_grows_by_at_most_one_per_node() -> None:
    policy = LabelAwarePolicy(4)
    top = 0
    for node_id, label in enumerate(shuffled_labels()):
        layer = policy.assign_top_layer(node_id, label)
        assert layer <= top + 1
        top = max(top, layer)


def test_promotes_representatives_of_other_classes_only() -> None:
    policy = LabelAwarePolicy(2)
    assert assign(policy, [0, 1, 0]) == [0, 0, 1]
    assert set(policy.nodes_to_promote(1)) == {1}


def test_promotes_one_representative_per_other_class() -> None:
    policy = LabelAwarePolicy(2)
    assert assign(policy, [0, 1, 2, 0]) == [0, 0, 0, 1]
    assert sorted(policy.nodes_to_promote(1)) == [1, 2]


def test_representative_of_creating_class_is_replaced_in_later_layers() -> None:
    policy = LabelAwarePolicy(2)
    assert assign(policy, [0, 1, 0, 0, 0]) == [0, 0, 1, 0, 2]
    assert set(policy.nodes_to_promote(2)) == {1}


def test_top_layer_holds_exactly_one_node_per_class() -> None:

    labels = shuffled_labels()
    policy = LabelAwarePolicy(3)
    layers: dict[int, int] = {}
    top = 0
    for node_id, label in enumerate(labels):
        layer = policy.assign_top_layer(node_id, label)
        layers[node_id] = layer
        if layer > top:
            top = layer
            for promoted_id in policy.nodes_to_promote(top):
                layers[promoted_id] = top
        if top == 0:
            continue
        classes_at_top = sorted(labels[n] for n, l in layers.items()
                                if l == top)
        assert classes_at_top == sorted(set(labels[:node_id + 1]))
    assert top >= 2
