"""Compares two algorithms at equal cost by interpolating their curves.

Any measure, at any ``k``, is compared at the same cost. Only measured values
are used: there are no target scores, and nothing is extrapolated beyond the
costs a curve covers.

Two curves may not share any cost, for example when one algorithm always
spends more than the other, even with the smallest candidate list. That is a
result, not an error: ``cost_overlap`` returns ``None`` and the comparison
functions return nothing for it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy import float64

from src.evaluation.benchmark import AlgorithmResult, CurvePoint
from src.evaluation.scores import ClassGroup, MeasureAt

Selection = ClassGroup | None
CostScoreCurve = tuple[npt.NDArray[float64], npt.NDArray[float64]]


@dataclass(frozen=True)
class EqualCostRow:
    """Score of two algorithms when both spend the same cost.

    Attributes
    ----------
    cost : float
        Mean distance computations per query.
    selection : Selection
        Class group the score refers to, or ``None`` for the overall score.
    baseline_score : float
        Score of the baseline algorithm at this cost.
    challenger_score : float
        Score of the challenger algorithm at this cost.
    """

    cost: float
    selection: Selection
    baseline_score: float
    challenger_score: float

    @property
    def gain_points(self) -> float:
        """Return the challenger score minus the baseline one, in percentage points."""
        return 100.0 * (self.challenger_score - self.baseline_score)


def quality_at_cost(curve: Sequence[CurvePoint], cost: float, measure: MeasureAt, selection: Selection = None) -> float | None:
    """Estimate the score reachable spending ``cost``, by linear interpolation.

    For recall, the curve is first turned into a non-decreasing one (a larger
    cost never gives a lower recall), so the result is the best recall
    reachable spending at most ``cost``. The other measures can fluctuate with
    the cost, so their curve is interpolated as it was measured.

    Parameters
    ----------
    curve : Sequence[CurvePoint]
        Points measured with different candidate list sizes.
    cost : float
        Mean distance computations per query.
    measure : MeasureAt
        Measure and ``k`` to read.
    selection : Selection, default None
        Class group to read, or ``None`` for the overall score.

    Returns
    -------
    float | None
        Interpolated score, or ``None`` when ``cost`` is outside the measured
        range, the group has no queries or the measure was not computed.
        Nothing is extrapolated.
    """
    costs, scores = _cost_and_scores(curve, measure, selection)
    if len(costs) == 0 or not costs[0] <= cost <= costs[-1]:
        return None
    return float(np.interp(cost, costs, scores))


def cost_overlap(baseline: AlgorithmResult, challenger: AlgorithmResult) -> tuple[float, float] | None:
    """Return the range of costs that both curves cover.

    Parameters
    ----------
    baseline : AlgorithmResult
        Reference algorithm.
    challenger : AlgorithmResult
        Algorithm being evaluated.

    Returns
    -------
    tuple[float, float] | None
        The largest of the minimum costs and the smallest of the maximum
        costs, or ``None`` when they do not span more than a single cost.
        ``None`` means one algorithm always spends more than the other, so
        there is no equal-cost comparison to make.
    """
    base_low, base_high = _cost_span(baseline)
    challenger_low, challenger_high = _cost_span(challenger)
    low = max(base_low, challenger_low)
    high = min(base_high, challenger_high)
    return (low, high) if low < high else None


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
        the maximum costs, see ``cost_overlap``. Empty when the curves do not
        overlap.
    """
    if count < 2:
        raise ValueError("count must be at least 2.")
    overlap = cost_overlap(baseline, challenger)
    if overlap is None:
        return []
    return [float(cost) for cost in np.geomspace(overlap[0], overlap[1], count)]


def compare_at_equal_cost(baseline: AlgorithmResult, challenger: AlgorithmResult, measure: MeasureAt, costs: Sequence[float], selections: Sequence[Selection]) -> list[EqualCostRow]:
    """Compare one measure at the same costs, overall and by class group.

    Rows are skipped when either algorithm has no value for that cost and
    selection, so the table never mixes measured and missing data.

    Parameters
    ----------
    baseline : AlgorithmResult
        Reference algorithm.
    challenger : AlgorithmResult
        Algorithm being evaluated.
    measure : MeasureAt
        Measure and ``k`` to compare.
    costs : Sequence[float]
        Costs to compare at, see ``shared_costs``.
    selections : Sequence[Selection]
        Overall score (``None``) and/or class groups to compare.

    Returns
    -------
    list[EqualCostRow]
        One row per selection and cost, in that order. Empty when ``costs``
        is empty.
    """
    rows: list[EqualCostRow] = []
    for selection in selections:
        for cost in costs:
            baseline_score = quality_at_cost(
                baseline.curve, cost, measure, selection)
            challenger_score = quality_at_cost(
                challenger.curve, cost, measure, selection)
            if baseline_score is not None and challenger_score is not None:
                rows.append(EqualCostRow(cost, selection,
                            baseline_score, challenger_score))
    return rows


def _cost_span(result: AlgorithmResult) -> tuple[float, float]:
    costs = [point.mean_distance_computations for point in result.curve]
    return min(costs), max(costs)


def _score_of(point: CurvePoint, measure: MeasureAt, selection: Selection) -> float | None:
    summary = point.quality.get(measure)
    return None if summary is None else summary.score_of(selection)


def _cost_and_scores(curve: Sequence[CurvePoint], measure: MeasureAt, selection: Selection) -> CostScoreCurve:
    pairs = sorted((point.mean_distance_computations, score)
                   for point in curve
                   if (score := _score_of(point, measure, selection)) is not None)
    costs = np.array([cost for cost, _ in pairs], dtype=float64)
    scores = np.array([score for _, score in pairs], dtype=float64)
    if measure.measure.grows_with_cost:
        scores = np.maximum.accumulate(scores)
    return costs, scores
