"""Metrics of PROTOCOL.md §7 on small hand-made cases with known answers."""

import math

import numpy as np
import pytest

from src.analysis.aggregation import ALL, MACRO, MICRO, TAIL, Aggregates, range_names, size_range
from src.analysis.contrasts import cost_at_value, value_at_cost
from src.analysis.queries import Truth, entry, normalised_purity, retrieval
from src.analysis.structure import (capped_mass, elasticity, inside_band, intended, layer_composition,
                                    promoted_per_class, running_multipliers)

# Dataset ids 0-9: class 0 for ids 0-4, class 1 for ids 5-9.
LABELS = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)


def truth(exact: list[list[int]], distances: list[list[float]], query_labels: list[int], sizes: list[int]) -> Truth:
    return Truth(np.array(exact, dtype=np.int32), np.array(distances, dtype=np.float32),
                 np.array(query_labels, dtype=np.int64), LABELS, np.array(sizes, dtype=np.int64))


def test_recall_counts_ties_with_the_kth_neighbour() -> None:
    exact = truth([[0, 1, 2, 3]], [[0.1, 0.2, 0.3, 0.3]], [0], [5])
    # Exact top-3 is 0, 1, 2; id 3 is tied with the third, id 9 is outside the exact list.
    assert retrieval(np.array([[0, 1, 3]], dtype=np.int32), exact, 3).recall[0] == pytest.approx(1.0)
    assert retrieval(np.array([[0, 9, 3]], dtype=np.int32), exact, 3).recall[0] == pytest.approx(2 / 3)
    assert retrieval(np.array([[-1, 0, 1]], dtype=np.int32), exact, 1).recall[0] == 0.0


def test_same_class_and_other_class_recall() -> None:
    # Exact top-4 of a class-0 query: 0 (class 0), 5 (class 1), 1 (class 0), 6 (class 1).
    exact = truth([[0, 5, 1, 6, 2]], [[0.1, 0.2, 0.3, 0.4, 0.5]], [0], [5])
    scores = retrieval(np.array([[0, 6, 2, 7]], dtype=np.int32), exact, 4)
    assert scores.same_class_recall[0] == pytest.approx(1 / 2)  # 0 found, 1 missed
    assert scores.other_class_recall[0] == pytest.approx(1 / 2)  # 6 found, 5 missed
    # Returned has 2 same-class items (0, 2), exact top-4 has 2: no purity difference.
    assert scores.purity_difference[0] == pytest.approx(0.0)
    assert scores.same_class_eligible[0] and scores.other_class_eligible[0]


def test_same_class_recall_is_undefined_without_class_neighbours() -> None:
    exact = truth([[5, 6, 7]], [[0.1, 0.2, 0.3]], [0], [5])
    scores = retrieval(np.array([[5, 0, 1]], dtype=np.int32), exact, 3)
    assert not scores.same_class_eligible[0] and math.isnan(scores.same_class_recall[0])
    assert scores.purity_difference[0] == pytest.approx(2 / 3)


def test_normalised_purity_uses_the_class_size() -> None:
    # Section 7.4: 4 same-class items in the top-10 of a class of 5 vectors gives 0.8.
    exact = truth([[0, 1, 2, 3, 5, 6, 7, 8, 9, -1]], [[0.1] * 10], [0], [5])
    purity, defined = normalised_purity(exact, 10)
    assert purity[0] == pytest.approx(0.8) and defined[0]


def test_entry_rank_exact_inside_the_top_and_estimated_outside() -> None:
    exact = truth([[0, 1, 2], [5, 6, 7]], [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], [0, 1], [5, 5])
    sample = np.sort(np.array([[0.05, 0.4, 0.5, 0.6], [0.5, 0.6, 0.7, 0.8]], dtype=np.float32), axis=1)
    entered = entry(np.array([1, 9], dtype=np.int32), np.array([0.2, 0.55], dtype=np.float32), exact, sample, 1000)
    assert 10 ** entered.log_rank[0] == pytest.approx(2.0)
    # One sampled vector is closer than the second entry: rank ≈ 1000 (1 + 0.5) / 4.
    assert 10 ** entered.log_rank[1] == pytest.approx(375.0)
    assert entered.in_top.tolist() == [True, False]
    assert entered.same_class.tolist() == [True, True]


def test_micro_and_macro_weights() -> None:
    # Section 7.4: classes of 1,000 and 10 vectors, 3 queries each, recall 0.90 and 0.60.
    base = np.repeat([0, 1], [1000, 10]).astype(np.int64)
    queries = np.repeat([0, 1], 3).astype(np.int64)
    aggregates = Aggregates.of(base, queries)
    means = aggregates.mean(np.repeat([0.90, 0.60], 3))
    groups = list(zip(aggregates.groups, aggregates.betas, strict=True))
    assert means[groups.index((ALL, MACRO))] == pytest.approx(0.75)
    assert means[groups.index((ALL, MICRO))] == pytest.approx((1000 * 0.90 + 10 * 0.60) / 1010)
    assert means[groups.index((TAIL, MACRO))] == pytest.approx(0.60)


def test_queries_of_absent_classes_are_left_out() -> None:
    aggregates = Aggregates.of(np.array([0, 0, 1], dtype=np.int64), np.array([0, 2], dtype=np.int64))
    assert aggregates.class_sizes.tolist() == [2, 0]
    assert aggregates.counts()[aggregates.groups.index(ALL)] == 1


def test_weighted_median_and_size_ranges() -> None:
    aggregates = Aggregates.of(np.array([0] * 4 + [1] * 4, dtype=np.int64), np.array([0, 0, 1, 1], dtype=np.int64))
    median = aggregates.median(np.array([1.0, 2.0, 3.0, 10.0]))
    assert median[aggregates.groups.index(ALL)] == 2.0
    assert size_range(np.array([1, 2, 3, 4, 255, 256, 5000])).tolist() == [-1, 0, 0, 1, 6, 7, 7]
    assert range_names()[0] == "2-3" and range_names()[-1] == "256+"


def test_value_at_matched_cost_interpolates_in_log_cost() -> None:
    # Section 7.5: the alpha curve has (260, 0.850) and (300, 0.880); read at 280.
    costs, values = np.array([200.0, 260.0, 300.0]), np.array([0.80, 0.85, 0.88])
    assert value_at_cost(costs, values, 280.0) == pytest.approx(0.8655, abs=1e-4)
    assert math.isnan(value_at_cost(costs, values, 150.0))
    assert math.isnan(value_at_cost(costs, values, 400.0))
    # The running maximum makes the curve non-decreasing.
    assert value_at_cost(costs, np.array([0.80, 0.90, 0.85]), 300.0) == pytest.approx(0.90)


def test_cost_at_target_recall() -> None:
    costs, values = np.array([100.0, 400.0]), np.array([0.80, 1.0])
    assert cost_at_value(costs, values, 0.90) == pytest.approx(200.0)
    assert cost_at_value(costs, values, 0.5) == pytest.approx(100.0)
    assert math.isnan(cost_at_value(costs, np.array([0.5, 0.6]), 0.9))


def test_intended_promotion_preserves_layer_sizes() -> None:
    # Section 3.3, P2: classes of 100, 10 and 1, alpha = 0.5, M = 16.
    expected = intended(np.array([100, 10, 1]), 0.5, 16, 1)
    np.testing.assert_allclose(expected, [4.90, 1.55, 0.49], atol=0.01)
    assert expected.sum() == pytest.approx(111 / 16)


def test_running_multipliers_match_a_plain_replay() -> None:
    generator = np.random.default_rng(0)
    labels = generator.integers(0, 7, size=300)
    for alpha in (0.0, 0.5, 1.0):
        counts: dict[int, int] = {}
        expected: list[float] = []
        for t, label in enumerate(labels.tolist(), start=1):
            counts[label] = counts.get(label, 0) + 1
            total = sum(count ** (1 - alpha) for count in counts.values())
            expected.append(t / total * counts[label] ** -alpha)
        np.testing.assert_allclose(running_multipliers(labels, alpha), expected, rtol=1e-10)


def test_capped_mass() -> None:
    # Two nodes with q = 32 and 0 at layer 1, M = 16: probabilities 2 and 0, one unit lost of 2/16.
    assert capped_mass(np.array([32.0, 0.0]), 16, 1) == pytest.approx(1 / (2 / 16))
    assert capped_mass(np.ones(10), 16, 1) == 0.0


def test_elasticity_recovers_minus_alpha() -> None:
    generator = np.random.default_rng(1)
    sizes = np.round(np.exp(generator.uniform(np.log(32), np.log(5000), size=3000))).astype(np.int64)
    for alpha in (0.0, 0.5, 1.0):
        promoted = generator.binomial(sizes, np.minimum(1.0, intended(sizes, alpha, 16, 1) / sizes))
        assert elasticity(sizes, promoted) == pytest.approx(-alpha, abs=0.05)


def test_layer_composition_and_effective_classes() -> None:
    # Section 7.1: shares 0.9 and 0.1 give exp(0.325) / 2 = 0.69.
    labels = np.array([0] * 9 + [1] + [2] * 5)
    top = np.array([1] * 10 + [0] * 5)
    composition = layer_composition(labels, top)
    assert composition["size"].tolist() == [10.0]
    assert composition["coverage"][0] == pytest.approx(2 / 3)
    assert composition["effective_classes"][0] == pytest.approx(np.exp(0.325) / 3, abs=1e-3)
    classes, sizes, promoted = promoted_per_class(labels, top, 2)
    assert classes.tolist() == [0, 1, 2] and sizes.tolist() == [9, 1, 5]
    assert promoted[:, 0].tolist() == [9, 1, 0] and promoted[:, 1].tolist() == [0, 0, 0]


def test_inside_band() -> None:
    simulated = np.array([[0, 5], [2, 5], [4, 5]])
    assert inside_band(np.array([2, 9]), simulated) == 0.5
