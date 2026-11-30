"""Behavior tests for ClassicPolicy: the exponential layer draw of HNSW.

The expected distribution comes from the definition of the original
algorithm (a node reaches layer l with probability max_neighbors ** -l),
checked against sample frequencies with a 5-sigma binomial tolerance and
fixed seeds. The code's own formula is never reused.
"""

import math

import pytest

from src.policies.base import LevelPolicy
from src.policies.classic import ClassicPolicy

SAMPLE_SIZE = 50_000


def draw(policy: ClassicPolicy, count: int) -> list[int]:
    return [policy.assign_top_layer(node_id, None) for node_id in range(count)]


@pytest.mark.parametrize("bad", [1, 0, -4])
def test_rejects_max_neighbors_below_two(bad: int) -> None:
    with pytest.raises(ValueError):
        ClassicPolicy(bad)


def test_accepts_the_smallest_valid_max_neighbors() -> None:
    assert ClassicPolicy(2).assign_top_layer(0, None) >= 0


def test_satisfies_the_level_policy_contract() -> None:
    policy: LevelPolicy = ClassicPolicy(16)
    assert policy.assign_top_layer(0, None) >= 0
    assert len(policy.nodes_to_promote(1)) == 0


def test_layers_are_non_negative_plain_ints() -> None:
    levels = draw(ClassicPolicy(4, seed=1), 5_000)
    assert all(type(level) is int and level >= 0 for level in levels)


@pytest.mark.parametrize("max_neighbors", [2, 4, 16])
@pytest.mark.parametrize("layer", [1, 2])
def test_probability_of_reaching_a_layer_is_max_neighbors_to_minus_layer(
        max_neighbors: int, layer: int) -> None:
    levels = draw(ClassicPolicy(max_neighbors, seed=3), SAMPLE_SIZE)
    expected = max_neighbors ** -layer
    observed = sum(level >= layer for level in levels) / SAMPLE_SIZE
    sigma = math.sqrt(expected * (1 - expected) / SAMPLE_SIZE)
    assert abs(observed - expected) < 5 * sigma


def test_most_nodes_stay_in_layer_zero() -> None:
    levels = draw(ClassicPolicy(16, seed=2), SAMPLE_SIZE)
    zero_fraction = sum(level == 0 for level in levels) / SAMPLE_SIZE
    assert zero_fraction == pytest.approx(1 - 1 / 16, abs=0.01)


def test_a_larger_max_neighbors_gives_fewer_nodes_in_upper_layers() -> None:
    def upper_fraction(max_neighbors: int) -> float:
        levels = draw(ClassicPolicy(max_neighbors, seed=4), 20_000)
        return sum(level >= 1 for level in levels) / len(levels)
    assert upper_fraction(4) > upper_fraction(16) > upper_fraction(64)


def test_the_tail_is_finite_but_reaches_high_layers_when_layers_shrink_slowly() -> None:
    levels = draw(ClassicPolicy(2, seed=5), 100_000)

    assert max(levels) >= 10
    assert max(levels) < 60


def test_same_seed_gives_the_same_sequence() -> None:
    assert draw(ClassicPolicy(8, seed=42), 2_000) == draw(
        ClassicPolicy(8, seed=42), 2_000)


def test_default_seed_is_fixed() -> None:
    assert draw(ClassicPolicy(8), 2_000) == draw(ClassicPolicy(8), 2_000)


def test_different_seeds_give_different_sequences() -> None:
    assert draw(ClassicPolicy(2, seed=1), 2_000) != draw(
        ClassicPolicy(2, seed=2), 2_000)


def test_a_policy_is_stateful_and_continues_its_sequence() -> None:
    whole = draw(ClassicPolicy(2, seed=9), 600)
    policy = ClassicPolicy(2, seed=9)
    first_half = [policy.assign_top_layer(i, None) for i in range(300)]
    second_half = [policy.assign_top_layer(i, None) for i in range(300, 600)]
    assert first_half + second_half == whole


def test_node_ids_and_labels_do_not_change_the_draws() -> None:
    plain = ClassicPolicy(4, seed=6)
    decorated = ClassicPolicy(4, seed=6)
    expected = [plain.assign_top_layer(i, None) for i in range(1_000)]
    got = [decorated.assign_top_layer(i * 7 + 3, i % 5) for i in range(1_000)]
    assert got == expected


@pytest.mark.parametrize("layer", [0, 1, 5, 40])
def test_never_promotes_existing_nodes(layer: int) -> None:
    policy = ClassicPolicy(4, seed=0)
    draw(policy, 500)
    assert len(policy.nodes_to_promote(layer)) == 0


def test_asking_about_promotion_does_not_consume_randomness() -> None:
    plain = ClassicPolicy(4, seed=8)
    probed = ClassicPolicy(4, seed=8)
    expected = draw(plain, 300)
    got: list[int] = []
    for node_id in range(300):
        got.append(probed.assign_top_layer(node_id, None))
        probed.nodes_to_promote(got[-1])
    assert got == expected
