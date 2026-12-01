"""Compares two algorithms at equal cost by interpolating their curves."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy import float64

from src.core.types import ClassGroup
from src.evaluation.benchmark import AlgorithmResult, CurvePoint

Selection = ClassGroup | None
Envelope = tuple[npt.NDArray[float64], npt.NDArray[float64]]


@dataclass(frozen=True)
class EqualCostRow:
    """Recall of two algorithms when both spend the same cost.

    Attributes
    ----------
    cost : float
        Mean distance computations per query.
    selection : Selection
        Class group the recall refers to, or ``None`` for overall recall.
    baseline_recall : float
        Recall of the baseline algorithm at this cost.
    challenger_recall : float
        Recall of the challenger algorithm at this cost.
    """

    cost: float
    selection: Selection
    baseline_recall: float
    challenger_recall: float

    @property
    def gain_points(self) -> float:
        """Return the challenger recall minus the baseline one, in percentage points."""
        return 100.0 * (self.challenger_recall - self.baseline_recall)


def recall_at_cost(curve: Sequence[CurvePoint], cost: float, selection: Selection = None) -> float | None:
    """Estimate the best recall reachable spending at most ``cost``.

    The curve is first turned into a non-decreasing one (a larger cost never
    gives a lower recall), then interpolated linearly between its points.

    Parameters
    ----------
    curve : Sequence[CurvePoint]
        Points measured with different candidate list sizes.
    cost : float
        Mean distance computations per query.
    selection : Selection, default None
        Class group to read, or ``None`` for the overall recall.

    Returns
    -------
    float | None
        Interpolated recall, or ``None`` when ``cost`` is outside the measured
        range or the group has no queries. Nothing is extrapolated.
    """
    costs, recalls = _envelope(curve, selection)
    if len(costs) == 0 or not costs[0] <= cost <= costs[-1]:
        return None
    return float(np.interp(cost, costs, recalls))


def cost_at_recall(curve: Sequence[CurvePoint], target: float, selection: Selection = None) -> float | None:
    """Estimate the smallest cost that reaches a target recall.

    Parameters
    ----------
    curve : Sequence[CurvePoint]
        Points measured with different candidate list sizes.
    target : float
        Recall to reach.
    selection : Selection, default None
        Class group to read, or ``None`` for the overall recall.

    Returns
    -------
    float | None
        Mean distance computations per query, or ``None`` when the curve
        never reaches ``target`` or the group has no queries.
    """
    costs, recalls = _envelope(curve, selection)
    if len(costs) == 0 or not recalls[0] <= target <= recalls[-1]:
        return None
    index = int(np.searchsorted(recalls, target, side="left"))
    if index == 0:
        return float(costs[0])
    fraction = (target - recalls[index - 1]) / \
        (recalls[index] - recalls[index - 1])
    return float(costs[index - 1] + fraction * (costs[index] - costs[index - 1]))


def shared_costs(baseline: AlgorithmResult, challenger: AlgorithmResult, count: int = 8) -> list[float]:
    """Pick costs that both curves cover, evenly spaced on a log scale.

    Parameters
    ----------
    baseline : AlgorithmResult
        Reference algorithm.
    challenger : AlgorithmResult
        Algorithm being evaluated.
    count : int, default 8
        How many costs to return.

    Returns
    -------
    list[float]
        Costs between the largest of the minimum costs and the smallest of
        the maximum costs.
    """
    if count < 2:
        raise ValueError("count must be at least 2.")
    low = max(_cost_span(baseline)[0], _cost_span(challenger)[0])
    high = min(_cost_span(baseline)[1], _cost_span(challenger)[1])
    if low >= high:
        raise ValueError("the curves do not overlap in cost.")
    return [float(cost) for cost in np.geomspace(low, high, count)]


def compare_at_equal_cost(baseline: AlgorithmResult, challenger: AlgorithmResult, costs: Sequence[float], selections: Sequence[Selection]) -> list[EqualCostRow]:
    """Compare recall at the same costs, overall and by class group.

    Rows are skipped when either algorithm has no value for that cost and
    selection, so the table never mixes measured and missing data.

    Parameters
    ----------
    baseline : AlgorithmResult
        Reference algorithm.
    challenger : AlgorithmResult
        Algorithm being evaluated.
    costs : Sequence[float]
        Costs to compare at, see ``shared_costs``.
    selections : Sequence[Selection]
        Overall recall (``None``) and/or class groups to compare.

    Returns
    -------
    list[EqualCostRow]
        One row per selection and cost, in that order.
    """
    rows: list[EqualCostRow] = []
    for selection in selections:
        for cost in costs:
            base_recall = recall_at_cost(baseline.curve, cost, selection)
            challenger_recall = recall_at_cost(
                challenger.curve, cost, selection)
            if base_recall is not None and challenger_recall is not None:
                rows.append(EqualCostRow(cost, selection,
                            base_recall, challenger_recall))
    return rows


def cost_overhead_at_recall(baseline: AlgorithmResult, challenger: AlgorithmResult, target: float, selection: Selection = None) -> float | None:
    """Return how much more the challenger spends to reach the same recall.

    Parameters
    ----------
    baseline : AlgorithmResult
        Reference algorithm.
    challenger : AlgorithmResult
        Algorithm being evaluated.
    target : float
        Recall both algorithms must reach.
    selection : Selection, default None
        Class group to read, or ``None`` for the overall recall.

    Returns
    -------
    float | None
        Challenger cost divided by baseline cost, minus 1. ``0.10`` means
        10% more distance computations. ``None`` when either curve does not
        reach ``target``.
    """
    base_cost = cost_at_recall(baseline.curve, target, selection)
    challenger_cost = cost_at_recall(challenger.curve, target, selection)
    if base_cost is None or challenger_cost is None:
        return None
    return challenger_cost / base_cost - 1.0


def _cost_span(result: AlgorithmResult) -> tuple[float, float]:
    costs = [point.mean_distance_computations for point in result.curve]
    return min(costs), max(costs)


def _recall_of(point: CurvePoint, selection: Selection) -> float | None:
    if selection is None:
        return point.recall.overall
    group = point.recall.by_group.get(selection)
    return None if group is None else group.recall


def _envelope(curve: Sequence[CurvePoint], selection: Selection) -> Envelope:
    pairs = sorted((point.mean_distance_computations, recall)
                   for point in curve
                   if (recall := _recall_of(point, selection)) is not None)
    costs = np.array([cost for cost, _ in pairs], dtype=float64)
    recalls = np.maximum.accumulate(
        np.array([recall for _, recall in pairs], dtype=float64))
    return costs, recalls
