"""Numbers behind the figures: seed bands, gain summaries and overheads."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy import float64

from src.core.types import ClassGroup
from src.evaluation.comparison import Selection, cost_overhead_at_recall, recall_at_cost

from experiments.aggregate import seed_gains
from experiments.storage import RunRecord

Matrix = npt.NDArray[float64]

# Two-sided 95% Student t critical values for 1 to 20 degrees of freedom.
_T_975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
          2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086)


@dataclass(frozen=True, eq=False)
class SeedBand:
    """A quantity measured on a shared cost grid, one row per seed.

    Attributes
    ----------
    costs : Matrix
        Costs of the grid, shape ``(n_costs,)``.
    values : Matrix
        Shape ``(n_seeds, n_costs)``. ``NaN`` where a seed has no data.
    """

    costs: Matrix
    values: Matrix

    @property
    def mean(self) -> Matrix:
        """Return the mean over the seeds that have data at each cost."""
        valid = ~np.isnan(self.values)
        totals = np.where(valid, self.values, 0.0).sum(axis=0)
        counts = valid.sum(axis=0)
        return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)

    @property
    def low(self) -> Matrix:
        """Return the lowest value among the seeds at each cost."""
        filled = np.where(np.isnan(self.values), np.inf,
                          self.values).min(axis=0)
        return np.where(np.isinf(filled), np.nan, filled)

    @property
    def high(self) -> Matrix:
        """Return the highest value among the seeds at each cost."""
        filled = np.where(np.isnan(self.values), -
                          np.inf, self.values).max(axis=0)
        return np.where(np.isinf(filled), np.nan, filled)


@dataclass(frozen=True)
class GainSummary:
    """Mean of a gain over the seeds, with its spread.

    Attributes
    ----------
    mean : float
        Mean over the seeds.
    std : float
        Sample standard deviation (0 with a single seed).
    ci_low, ci_high : float
        95% confidence interval of the mean, ``NaN`` with a single seed.
    positive : int
        In how many seeds the value is above zero.
    seeds : int
        Number of seeds.
    """

    mean: float
    std: float
    ci_low: float
    ci_high: float
    positive: int
    seeds: int


def cost_grid(records: Sequence[RunRecord], count: int = 40) -> Matrix:
    """Return costs, evenly spaced on a log scale, covered by every curve.

    Parameters
    ----------
    records : Sequence[RunRecord]
        Runs of the seeds to plot together.
    count : int, default 40
        Number of costs.
    """
    if not records or count < 2:
        raise ValueError(
            "records must not be empty and count must be at least 2.")
    spans = [[point.mean_distance_computations for point in result.curve]
             for record in records for result in record.results]
    low = max(min(costs) for costs in spans)
    high = min(max(costs) for costs in spans)
    if low >= high:
        raise ValueError("the curves do not overlap in cost.")
    return np.geomspace(low, high, count)


def recall_band(records: Sequence[RunRecord], position: int, selection: Selection, costs: Matrix) -> SeedBand:
    """Recall of one algorithm at the given costs, one row per seed."""
    rows = [[_or_nan(recall_at_cost(record.results[position].curve, float(cost), selection))
             for cost in costs] for record in records]
    return SeedBand(costs, np.array(rows, dtype=float64))


def gain_band(records: Sequence[RunRecord], selection: Selection, costs: Matrix) -> SeedBand:
    """Recall of the challenger minus the baseline, in pp, at equal cost."""
    baseline = recall_band(records, 0, selection, costs)
    challenger = recall_band(records, 1, selection, costs)
    return SeedBand(costs, 100.0 * (challenger.values - baseline.values))


def gap_band(records: Sequence[RunRecord], position: int, costs: Matrix) -> SeedBand:
    """Recall of the most frequent classes minus the rarest, in pp."""
    many = recall_band(records, position, ClassGroup.MANY, costs)
    few = recall_band(records, position, ClassGroup.FEW, costs)
    return SeedBand(costs, 100.0 * (many.values - few.values))


def summarize_values(values: Sequence[float]) -> GainSummary:
    """Summarize one number per seed (a gain, an overhead, a cost ratio).

    The 95% interval uses Student's t up to 20 degrees of freedom and 2.0
    beyond that, which is close enough for plotting.
    """
    if not values:
        raise ValueError("values must not be empty.")
    array = np.asarray(values, dtype=float64)
    seeds = len(array)
    mean = float(array.mean())
    positive = int((array > 0).sum())
    if seeds == 1:
        return GainSummary(mean, 0.0, math.nan, math.nan, positive, 1)
    std = float(array.std(ddof=1))
    critical = _T_975[seeds - 2] if seeds - 1 <= len(_T_975) else 2.0
    half = critical * std / math.sqrt(seeds)
    return GainSummary(mean, std, mean - half, mean + half, positive, seeds)


def gain_summary(records: Sequence[RunRecord], selection: Selection) -> GainSummary | None:
    """Summarize the per-seed gain (mean over the shared costs), in pp."""
    gains = seed_gains(records, selection)
    return summarize_values(gains) if gains else None


def overhead_summary(records: Sequence[RunRecord], target: float, selection: Selection = None) -> GainSummary | None:
    """Summarize the extra cost of the challenger to reach a recall, in %."""
    values = [cost_overhead_at_recall(record.results[0], record.results[1], target, selection)
              for record in records]
    percentages = [100.0 * value for value in values if value is not None]
    return summarize_values(percentages) if percentages else None


def build_ratio_summary(records: Sequence[RunRecord]) -> GainSummary:
    """Summarize the extra build distances of the challenger, in %."""
    return summarize_values([
        100.0 * (record.results[1].build_stats.distance_computations
                 / record.results[0].build_stats.distance_computations - 1.0)
        for record in records])


def _or_nan(value: float | None) -> float:
    return math.nan if value is None else value
