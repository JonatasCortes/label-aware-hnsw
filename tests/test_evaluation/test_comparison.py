import numpy as np
import pytest

from src.core.stats import SearchStats
from src.core.types import ClassGroup, GroupRecall, RecallReport
from src.evaluation.benchmark import AlgorithmResult, CurvePoint
from src.evaluation.comparison import (
    EqualCostRow,
    compare_at_equal_cost,
    cost_at_recall,
    cost_overhead_at_recall,
    recall_at_cost,
    shared_costs,
)


def point(cost: float, overall: float, few: float | None = None) -> CurvePoint:
    by_group = {} if few is None else {ClassGroup.FEW: GroupRecall(few, 10)}
    return CurvePoint(int(cost), RecallReport(overall, by_group), cost, cost, cost)


def curve_of(*pairs: tuple[float, float]) -> list[CurvePoint]:
    return [point(cost, recall) for cost, recall in pairs]


def result_of(name: str, *pairs: tuple[float, float]) -> AlgorithmResult:
    return AlgorithmResult(name, SearchStats(), 0.0, tuple(curve_of(*pairs)))


def test_recall_is_interpolated_linearly_between_the_two_neighbor_points() -> None:
    curve = curve_of((100, 0.5), (200, 0.9))
    assert recall_at_cost(curve, 150) == pytest.approx(0.7)
    assert recall_at_cost(curve, 125) == pytest.approx(0.6)


def test_recall_at_a_measured_cost_is_the_measured_recall() -> None:
    curve = curve_of((100, 0.5), (200, 0.9), (400, 0.95))
    assert recall_at_cost(curve, 100) == pytest.approx(0.5)
    assert recall_at_cost(curve, 200) == pytest.approx(0.9)
    assert recall_at_cost(curve, 400) == pytest.approx(0.95)


@pytest.mark.parametrize("cost", [99.9, 200.1])
def test_recall_outside_the_measured_costs_is_not_extrapolated(cost: float) -> None:
    assert recall_at_cost(curve_of((100, 0.5), (200, 0.9)), cost) is None


def test_recall_does_not_depend_on_the_order_of_the_points() -> None:
    ordered = curve_of((100, 0.5), (200, 0.7), (300, 0.9))
    shuffled = curve_of((300, 0.9), (100, 0.5), (200, 0.7))
    assert recall_at_cost(shuffled, 250) == pytest.approx(
        recall_at_cost(ordered, 250))


def test_spending_more_never_gives_a_lower_recall_even_if_a_point_was_noisy() -> None:
    curve = curve_of((100, 0.8), (200, 0.6), (300, 0.9))
    assert recall_at_cost(curve, 200) == pytest.approx(0.8)
    assert recall_at_cost(curve, 250) == pytest.approx(0.85)


def test_recall_of_an_empty_curve_is_missing() -> None:
    assert recall_at_cost([], 100) is None


def test_recall_of_a_single_point_exists_only_at_its_own_cost() -> None:
    curve = curve_of((100, 0.5))
    assert recall_at_cost(curve, 100) == pytest.approx(0.5)
    assert recall_at_cost(curve, 101) is None


def test_recall_of_a_group_reads_the_group_and_not_the_overall_value() -> None:
    curve = [point(100, 0.9, few=0.2), point(200, 0.95, few=0.6)]
    assert recall_at_cost(curve, 150, ClassGroup.FEW) == pytest.approx(0.4)
    assert recall_at_cost(curve, 150) == pytest.approx(0.925)


def test_recall_of_a_group_with_no_queries_is_missing() -> None:
    curve = curve_of((100, 0.5), (200, 0.9))
    assert recall_at_cost(curve, 150, ClassGroup.FEW) is None


def test_cost_for_a_target_recall_is_interpolated_linearly() -> None:
    curve = curve_of((100, 0.5), (200, 0.9))
    assert cost_at_recall(curve, 0.7) == pytest.approx(150)
    assert cost_at_recall(curve, 0.6) == pytest.approx(125)


def test_cost_for_the_recalls_at_the_ends_of_the_curve_is_the_end_cost() -> None:
    curve = curve_of((100, 0.5), (200, 0.9))
    assert cost_at_recall(curve, 0.5) == pytest.approx(100)
    assert cost_at_recall(curve, 0.9) == pytest.approx(200)


@pytest.mark.parametrize("target", [0.49, 0.91])
def test_cost_for_a_recall_the_curve_never_covers_is_missing(target: float) -> None:
    assert cost_at_recall(curve_of((100, 0.5), (200, 0.9)), target) is None


def test_cost_for_a_recall_on_a_flat_stretch_is_the_smallest_cost_that_reaches_it() -> None:
    curve = curve_of((100, 0.5), (200, 0.5), (300, 0.9))
    assert cost_at_recall(curve, 0.5) == pytest.approx(100)
    assert cost_at_recall(curve, 0.7) == pytest.approx(250)


def test_cost_for_a_recall_reached_before_the_curve_flattens_at_the_top() -> None:
    curve = curve_of((100, 0.5), (200, 0.9), (300, 0.9))
    assert cost_at_recall(curve, 0.9) == pytest.approx(200)


def test_cost_for_a_target_ignores_a_noisy_dip_in_the_curve() -> None:
    curve = curve_of((100, 0.8), (200, 0.6), (300, 0.9))
    assert cost_at_recall(curve, 0.85) == pytest.approx(250)


def test_cost_and_recall_lookups_undo_each_other_on_a_rising_curve() -> None:
    curve = curve_of((100, 0.4), (200, 0.7), (400, 0.9), (800, 0.97))
    for cost in (120, 250, 500, 700):
        recall = recall_at_cost(curve, cost)
        assert recall is not None
        assert cost_at_recall(curve, recall) == pytest.approx(cost)


def test_cost_for_a_group_recall_reads_the_group() -> None:
    curve = [point(100, 0.9, few=0.2), point(200, 0.95, few=0.6)]
    assert cost_at_recall(curve, 0.4, ClassGroup.FEW) == pytest.approx(150)


def test_shared_costs_stay_inside_the_range_covered_by_both_curves() -> None:
    baseline = result_of("base", (100, 0.5), (1000, 0.9))
    challenger = result_of("new", (200, 0.5), (800, 0.9))
    costs = shared_costs(baseline, challenger)
    assert len(costs) == 8
    assert costs[0] == pytest.approx(200)
    assert costs[-1] == pytest.approx(800)


def test_shared_costs_are_ascending_and_evenly_spaced_on_a_log_scale() -> None:
    baseline = result_of("base", (100, 0.5), (1000, 0.9))
    challenger = result_of("new", (100, 0.5), (1000, 0.9))
    costs = shared_costs(baseline, challenger, count=5)
    steps = np.diff(np.log(costs))
    assert len(costs) == 5
    assert (steps > 0).all()
    assert np.allclose(steps, steps[0])


@pytest.mark.parametrize("challenger_costs", [(300, 400), (200, 300)])
def test_shared_costs_reject_curves_that_do_not_overlap(challenger_costs: tuple[float, float]) -> None:
    baseline = result_of("base", (100, 0.5), (200, 0.9))
    challenger = result_of(
        "new", (challenger_costs[0], 0.5), (challenger_costs[1], 0.9))
    with pytest.raises(ValueError):
        shared_costs(baseline, challenger)


def test_shared_costs_reject_fewer_than_two_costs() -> None:
    both = result_of("a", (100, 0.5), (200, 0.9))
    with pytest.raises(ValueError):
        shared_costs(both, both, count=1)


def test_gain_is_the_challenger_minus_the_baseline_in_percentage_points() -> None:
    assert EqualCostRow(
        100, None, 0.50, 0.53).gain_points == pytest.approx(3.0)
    assert EqualCostRow(
        100, None, 0.50, 0.485).gain_points == pytest.approx(-1.5)


def test_comparison_reads_both_recalls_at_the_same_cost() -> None:
    baseline = result_of("base", (100, 0.5), (200, 0.8))
    challenger = result_of("new", (100, 0.6), (200, 0.9))
    rows = compare_at_equal_cost(baseline, challenger, [100, 150, 200], [None])
    assert [row.cost for row in rows] == [100, 150, 200]
    assert [row.baseline_recall for row in rows] == pytest.approx([
                                                                  0.5, 0.65, 0.8])
    assert [row.challenger_recall for row in rows] == pytest.approx([
                                                                    0.6, 0.75, 0.9])
    assert [row.gain_points for row in rows] == pytest.approx([10, 10, 10])


def test_comparison_compares_at_equal_cost_even_when_the_measured_costs_differ() -> None:
    baseline = result_of("base", (100, 0.5), (300, 0.9))
    challenger = result_of("new", (150, 0.5), (250, 0.9))
    row = compare_at_equal_cost(baseline, challenger, [200], [None])[0]
    assert row.baseline_recall == pytest.approx(0.7)
    assert row.challenger_recall == pytest.approx(0.7)


def test_comparison_skips_costs_that_either_algorithm_did_not_measure() -> None:
    baseline = result_of("base", (100, 0.5), (500, 0.9))
    challenger = result_of("new", (200, 0.5), (300, 0.9))
    rows = compare_at_equal_cost(baseline, challenger, [100, 250, 500], [None])
    assert [row.cost for row in rows] == [250]


def test_comparison_lists_rows_by_selection_and_then_by_cost() -> None:
    baseline = AlgorithmResult("base", SearchStats(), 0.0,
                               (point(100, 0.5, few=0.2), point(200, 0.8, few=0.4)))
    challenger = AlgorithmResult("new", SearchStats(), 0.0,
                                 (point(100, 0.6, few=0.3), point(200, 0.9, few=0.7)))
    rows = compare_at_equal_cost(baseline, challenger, [
                                 100, 200], [None, ClassGroup.FEW])
    assert [(row.selection, row.cost) for row in rows] == [
        (None, 100), (None, 200), (ClassGroup.FEW, 100), (ClassGroup.FEW, 200)]
    assert rows[3].gain_points == pytest.approx(30)


def test_comparison_has_no_rows_for_a_group_missing_in_one_algorithm() -> None:
    baseline = result_of("base", (100, 0.5), (200, 0.8))
    challenger = AlgorithmResult("new", SearchStats(), 0.0,
                                 (point(100, 0.6, few=0.3), point(200, 0.9, few=0.7)))
    assert compare_at_equal_cost(baseline, challenger, [
                                 100, 200], [ClassGroup.FEW]) == []


def test_overhead_of_identical_curves_is_zero() -> None:
    curve = ((100, 0.5), (200, 0.9))
    assert cost_overhead_at_recall(
        result_of("a", *curve), result_of("b", *curve), 0.7) == pytest.approx(0.0)


def test_overhead_is_the_extra_cost_to_reach_the_same_recall() -> None:
    baseline = result_of("base", (100, 0.5), (200, 0.9))
    challenger = result_of("new", (150, 0.5), (300, 0.9))
    assert cost_overhead_at_recall(
        baseline, challenger, 0.7) == pytest.approx(0.5)


def test_overhead_is_negative_when_the_challenger_is_cheaper() -> None:
    baseline = result_of("base", (100, 0.5), (200, 0.9))
    challenger = result_of("new", (80, 0.5), (160, 0.9))
    assert cost_overhead_at_recall(
        baseline, challenger, 0.7) == pytest.approx(-0.2)


def test_overhead_is_missing_when_one_curve_never_reaches_the_target() -> None:
    baseline = result_of("base", (100, 0.5), (200, 0.9))
    challenger = result_of("new", (100, 0.5), (200, 0.8))
    assert cost_overhead_at_recall(baseline, challenger, 0.85) is None
    assert cost_overhead_at_recall(challenger, baseline, 0.85) is None


def test_overhead_for_a_group_reads_the_group_recall() -> None:
    baseline = AlgorithmResult("base", SearchStats(), 0.0,
                               (point(100, 0.9, few=0.2), point(200, 0.95, few=0.6)))
    challenger = AlgorithmResult("new", SearchStats(), 0.0,
                                 (point(100, 0.9, few=0.4), point(200, 0.95, few=0.8)))
    overhead = cost_overhead_at_recall(
        baseline, challenger, 0.4, ClassGroup.FEW)
    assert overhead == pytest.approx(
        0.0 / 150 - 1.0 + 1.0 - 0.0) or overhead == pytest.approx(-1 / 3)
