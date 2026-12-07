"""Pools the runs of several seeds of one condition, and measures the gains by seed.

Pooling gives the curves that the reports show: every seed weighs as many
queries as it has. The gains by seed keep the seeds apart, because the
statistical test needs one paired difference per seed.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from src.core.stats import SearchStats
from src.evaluation.benchmark import AlgorithmResult, CurvePoint, PerQuery
from src.evaluation.comparison import EqualCostRow, Selection, compare_at_equal_cost, shared_costs
from src.evaluation.scores import ClassGroup, GroupScore, MeasureAt, ScoreSummary

from experiments.stats import mean_std, wilcoxon_p
from experiments.storage import RunRecord


@dataclass(frozen=True, eq=False)
class PooledCheckpoint:
    """The seeds of one condition pooled at one fraction of the base.

    Attributes
    ----------
    base_fraction : float
        Fraction of the base that had been inserted.
    base_size : float
        Mean number of vectors inserted, over seeds.
    classes : float | None
        Mean number of classes in the inserted part of the base, over seeds.
        ``None`` for unlabeled data.
    mean_class_size : float | None
        Mean over seeds of the vectors per class. ``None`` without labels.
    imbalance : float | None
        Mean over seeds of the largest class size divided by the smallest.
        ``None`` without labels.
    query_count : int
        Queries of all seeds together.
    seeds : int
        Number of seeds pooled.
    exact_reference : Mapping[MeasureAt, ScoreSummary]
        Exact search measures, pooled the same way as the curves.
    results : tuple[AlgorithmResult, ...]
        One pooled result per algorithm, the baseline first. Its per-query
        matrices hold the queries of all seeds side by side.
    """

    base_fraction: float
    base_size: float
    classes: float | None
    mean_class_size: float | None
    imbalance: float | None
    query_count: int
    seeds: int
    exact_reference: Mapping[MeasureAt, ScoreSummary]
    results: tuple[AlgorithmResult, ...]


class GainStatus(Enum):
    """Whether the two algorithms of one seed could be compared."""

    COMPARED = "compared"
    NO_OVERLAP = "no_overlap"
    NO_DATA = "no_data"


@dataclass(frozen=True)
class SeedGain:
    """Equal-cost comparison of the two algorithms in one seed.

    Attributes
    ----------
    status : GainStatus
        ``NO_OVERLAP`` when the curves share no cost, ``NO_DATA`` when the
        group had no queries or the measure was not computed.
    rows : tuple[EqualCostRow, ...]
        One row per cost compared. Empty unless ``status`` is ``COMPARED``.
    """

    status: GainStatus
    rows: tuple[EqualCostRow, ...] = ()

    def __post_init__(self) -> None:
        if (self.status is GainStatus.COMPARED) != bool(self.rows):
            raise ValueError(
                "only a compared seed has rows, and it needs them.")

    @property
    def gain_points(self) -> float | None:
        """Return the mean gain over the costs compared, in percentage points."""
        if not self.rows:
            return None
        return sum(row.gain_points for row in self.rows) / len(self.rows)


@dataclass(frozen=True)
class GainSummary:
    """Gain of the challenger over the baseline, one value per seed.

    Attributes
    ----------
    gains : tuple[float, ...]
        Mean gain in percentage points over the costs both curves cover, for
        each seed that could be compared.
    no_overlap : int
        Seeds whose curves share no cost: one algorithm always spends more
        than the other, so there is no equal-cost comparison.
    no_data : int
        Seeds left out because the group had no queries or the measure was
        not computed.
    """

    gains: tuple[float, ...]
    no_overlap: int
    no_data: int

    @property
    def seeds(self) -> int:
        """Return the number of seeds, compared or not."""
        return len(self.gains) + self.no_overlap + self.no_data

    @property
    def mean(self) -> float | None:
        """Return the mean gain, or ``None`` when no seed could be compared."""
        return mean_std(self.gains)[0] if self.gains else None

    @property
    def std(self) -> float | None:
        """Return the standard deviation of the gains, or ``None`` without gains."""
        return mean_std(self.gains)[1] if self.gains else None

    @property
    def wins(self) -> int:
        """Return in how many seeds the challenger was ahead."""
        return sum(1 for gain in self.gains if gain > 0.0)

    @property
    def p_value(self) -> float | None:
        """Return the exact two-sided Wilcoxon p-value of the gains.

        ``None`` when there is no gain or all of them are zero. With fewer
        than 6 seeds it can never go below 0.05.
        """
        return wilcoxon_p(self.gains) if self.gains else None


def pool_summaries(summaries: Sequence[ScoreSummary], weights: Sequence[int]) -> ScoreSummary:
    """Average the summary of one measure over seeds.

    The overall score is weighted by the queries of each seed. The score of a
    class group is weighted by the queries of that group in each seed, and the
    pooled group reports the total number of queries.

    Parameters
    ----------
    summaries : Sequence[ScoreSummary]
        The same measure in each seed.
    weights : Sequence[int]
        Number of queries of each seed.

    Returns
    -------
    ScoreSummary
        The pooled summary.
    """
    if len(summaries) != len(weights) or not summaries:
        raise ValueError(
            "summaries and weights must be non-empty and equally long.")
    sums: dict[ClassGroup, float] = {}
    counts: dict[ClassGroup, int] = {}
    for summary in summaries:
        for group, entry in summary.by_group.items():
            sums[group] = sums.get(group, 0.0) + entry.score * entry.queries
            counts[group] = counts.get(group, 0) + entry.queries
    by_group = {group: GroupScore(sums[group] / counts[group], counts[group])
                for group in sums}
    return ScoreSummary(_weighted([summary.overall for summary in summaries], weights),
                        by_group)


def pool_quality(qualities: Sequence[Mapping[MeasureAt, ScoreSummary]], weights: Sequence[int]) -> dict[MeasureAt, ScoreSummary]:
    """Pool every measure of several seeds, see ``pool_summaries``."""
    if not qualities:
        raise ValueError("qualities must not be empty.")
    if any(quality.keys() != qualities[0].keys() for quality in qualities):
        raise ValueError("every seed must have the same measures.")
    return {key: pool_summaries([quality[key] for quality in qualities], weights)
            for key in qualities[0]}


def pool_point(points: Sequence[CurvePoint], weights: Sequence[int]) -> CurvePoint:
    """Average the same curve point over seeds, weighting by query count.

    Layers that a seed does not have count as zero hops in it.

    Parameters
    ----------
    points : Sequence[CurvePoint]
        The point measured in each seed, all with the same candidate size.
    weights : Sequence[int]
        Number of queries of each seed.

    Returns
    -------
    CurvePoint
        The pooled point.
    """
    if len(points) != len(weights) or not points:
        raise ValueError(
            "points and weights must be non-empty and equally long.")
    if len({point.candidates for point in points}) != 1:
        raise ValueError("points must use the same candidate list size.")
    layers = max(len(point.mean_hops_per_layer) for point in points)
    hops_per_layer = tuple(
        _weighted([point.mean_hops_per_layer[layer]
                   if layer < len(point.mean_hops_per_layer) else 0.0
                   for point in points], weights)
        for layer in range(layers))
    return CurvePoint(
        points[0].candidates,
        pool_quality([point.quality for point in points], weights),
        _weighted(
            [point.mean_distance_computations for point in points], weights),
        _weighted([point.mean_nodes_visited for point in points], weights),
        _weighted([point.mean_hops for point in points], weights),
        hops_per_layer)


def pool_results(results: Sequence[AlgorithmResult], weights: Sequence[int]) -> AlgorithmResult:
    """Pool the results of one algorithm measured in several seeds.

    Build costs are averaged over seeds, with whole numbers for counters. The
    number of nodes of each layer is the mean rounded to a whole number, and a
    layer that a seed lacks counts as empty in it. Exact sizes of every seed
    are in the saved runs. The per-query matrices of the seeds are placed side
    by side.
    """
    if not results or len(results) != len(weights):
        raise ValueError(
            "results and weights must be non-empty and equally long.")
    if len({result.name for result in results}) != 1:
        raise ValueError("results must belong to the same algorithm.")
    if len({len(result.curve) for result in results}) != 1:
        raise ValueError("results must have the same number of curve points.")
    count = len(results)
    curve = tuple(pool_point([result.curve[position] for result in results], weights)
                  for position in range(len(results[0].curve)))
    per_query = PerQuery(
        {key: np.concatenate([result.per_query.scores[key] for result in results],
                             axis=1)
         for key in results[0].per_query.scores},
        np.concatenate([result.per_query.distances for result in results], axis=1))

    hops = sum((result.build_stats.hops_per_layer for result in results),
               Counter[int]())
    build = SearchStats(
        sum(result.build_stats.distance_computations for result in results) // count,
        sum(result.build_stats.nodes_visited for result in results) // count,
        Counter({layer: total // count for layer, total in hops.items()}))
    layers = max(len(result.layer_sizes) for result in results)
    layer_sizes = tuple(
        round(sum(result.layer_sizes[layer] if layer < len(result.layer_sizes) else 0
                  for result in results) / count)
        for layer in range(layers))
    seconds = sum(result.build_seconds for result in results) / count
    return AlgorithmResult(results[0].name, build, seconds, layer_sizes, curve,
                           per_query)


def pool_records(records: Sequence[RunRecord]) -> tuple[PooledCheckpoint, ...]:
    """Pool the seeds of one condition, checkpoint by checkpoint.

    Parameters
    ----------
    records : Sequence[RunRecord]
        One run per seed, all of the same dataset and condition.

    Returns
    -------
    tuple[PooledCheckpoint, ...]
        One pooled checkpoint per fraction of the base, in increasing order.
    """
    if not records:
        raise ValueError("records must not be empty.")
    first = records[0]
    if any((record.dataset, record.condition) != (first.dataset, first.condition)
           for record in records):
        raise ValueError(
            "every record must be of the same dataset and condition.")
    pooled: list[PooledCheckpoint] = []
    for position in range(len(first.report.checkpoints)):
        checkpoints = [record.report.checkpoints[position]
                       for record in records]
        weights = [checkpoint.query_count for checkpoint in checkpoints]
        names = [result.name for result in checkpoints[0].results]
        if any([result.name for result in checkpoint.results] != names
               for checkpoint in checkpoints):
            raise ValueError(
                "every record must have the same algorithms in the same order.")
        results = tuple(
            pool_results([checkpoint.results[algorithm] for checkpoint in checkpoints],
                         weights)
            for algorithm in range(len(names)))
        pooled.append(PooledCheckpoint(
            base_fraction=checkpoints[0].base_fraction,
            base_size=sum(c.base_size for c in checkpoints) / len(checkpoints),
            classes=_mean_of_known(
                [len(c.classes) or None for c in checkpoints]),
            mean_class_size=_mean_of_known(
                [c.mean_class_size for c in checkpoints]),
            imbalance=_mean_of_known([c.imbalance for c in checkpoints]),
            query_count=sum(weights),
            seeds=len(checkpoints),
            exact_reference=pool_quality(
                [c.exact_reference for c in checkpoints], weights),
            results=results))
    return tuple(pooled)


def gain_of_seed(baseline: AlgorithmResult, challenger: AlgorithmResult, measure: MeasureAt, selection: Selection) -> SeedGain:
    """Compare two algorithms of one seed over the costs both curves cover.

    This is the only definition of the gain of a seed: reports, tables and
    figures all come from it.

    Parameters
    ----------
    baseline : AlgorithmResult
        Reference algorithm.
    challenger : AlgorithmResult
        Algorithm being evaluated.
    measure : MeasureAt
        Measure and ``k`` to compare.
    selection : Selection
        Class group, or ``None`` for the overall score.

    Returns
    -------
    SeedGain
        The costs compared, or why there was no comparison.
    """
    costs = shared_costs(baseline, challenger)
    if not costs:
        return SeedGain(GainStatus.NO_OVERLAP)
    rows = compare_at_equal_cost(baseline, challenger, measure, costs,
                                 [selection])
    if not rows:
        return SeedGain(GainStatus.NO_DATA)
    return SeedGain(GainStatus.COMPARED, tuple(rows))


def seed_gains(records: Sequence[RunRecord], checkpoint: int, measure: MeasureAt, selection: Selection) -> GainSummary:
    """Gather the gain of every seed of a condition, see ``gain_of_seed``.

    Parameters
    ----------
    records : Sequence[RunRecord]
        One run per seed of the same condition.
    checkpoint : int
        Position of the checkpoint, see ``BenchmarkSettings.base_fractions``.
    measure : MeasureAt
        Measure and ``k`` to compare.
    selection : Selection
        Class group, or ``None`` for the overall score.

    Returns
    -------
    GainSummary
        Gain of every seed that could be compared, and how many could not,
        so a missing comparison is never a silent omission.
    """
    outcomes: list[SeedGain] = []
    for record in records:
        results = record.report.checkpoints[checkpoint].results
        baseline, challenger = results[0], results[1]
        outcomes.append(gain_of_seed(baseline, challenger, measure, selection))
    return GainSummary(
        tuple(gain for outcome in outcomes
              if (gain := outcome.gain_points) is not None),
        sum(outcome.status is GainStatus.NO_OVERLAP for outcome in outcomes),
        sum(outcome.status is GainStatus.NO_DATA for outcome in outcomes))


def _weighted(values: Sequence[float], weights: Sequence[int]) -> float:
    return sum(weight * value for weight, value in zip(weights, values)) / sum(weights)


def _mean_of_known(values: Sequence[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None
