"""Pools the runs of several seeds into one result per algorithm."""

from collections import Counter
from collections.abc import Sequence

from src.core.stats import SearchStats
from src.core.types import ClassGroup, GroupRecall, RecallReport
from src.evaluation.benchmark import AlgorithmResult, CurvePoint
from src.evaluation.comparison import Selection, compare_at_equal_cost, shared_costs

from experiments.storage import RunRecord


def pool_point(points: Sequence[CurvePoint], weights: Sequence[int]) -> CurvePoint:
    """Average the same curve point over seeds, weighting by query count.

    Overall recall and costs are weighted by the queries of each seed. The
    recall of a class group is weighted by the queries of that group in each
    seed, and the pooled group reports the total number of queries.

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
        raise ValueError("points and weights must be non-empty and equally long.")
    if len({point.candidates for point in points}) != 1:
        raise ValueError("points must use the same candidate list size.")
    total = sum(weights)

    def weighted(values: Sequence[float]) -> float:
        return sum(weight * value for weight, value in zip(weights, values)) / total

    recall_sums: dict[ClassGroup, float] = {}
    query_sums: dict[ClassGroup, int] = {}
    for point in points:
        for group, entry in point.recall.by_group.items():
            recall_sums[group] = recall_sums.get(group, 0.0) + entry.recall * entry.queries
            query_sums[group] = query_sums.get(group, 0) + entry.queries
    by_group = {group: GroupRecall(recall_sums[group] / query_sums[group], query_sums[group])
                for group in recall_sums}

    return CurvePoint(
        points[0].candidates,
        RecallReport(weighted([point.recall.overall for point in points]), by_group),
        weighted([point.mean_distance_computations for point in points]),
        weighted([point.mean_nodes_visited for point in points]),
        weighted([point.mean_hops for point in points]))


def pool_results(results: Sequence[AlgorithmResult], weights: Sequence[int]) -> AlgorithmResult:
    """Pool the results of one algorithm measured in several seeds.

    Build costs are averaged over seeds, with whole numbers for counters.
    """
    if len({result.name for result in results}) != 1:
        raise ValueError("results must belong to the same algorithm.")
    if len({len(result.curve) for result in results}) != 1:
        raise ValueError("results must have the same number of curve points.")
    count = len(results)
    curve = tuple(pool_point([result.curve[index] for result in results], weights)
                  for index in range(len(results[0].curve)))

    hops = sum((result.build_stats.hops_per_layer for result in results), Counter[int]())
    build = SearchStats(
        sum(result.build_stats.distance_computations for result in results) // count,
        sum(result.build_stats.nodes_visited for result in results) // count,
        Counter({layer: total // count for layer, total in hops.items()}))
    seconds = sum(result.build_seconds for result in results) / count
    return AlgorithmResult(results[0].name, build, seconds, curve)


def pool_records(records: Sequence[RunRecord]) -> list[AlgorithmResult]:
    """Pool every algorithm over the seeds, keeping the algorithm order."""
    if not records:
        raise ValueError("records must not be empty.")
    names = [result.name for result in records[0].results]
    if any([result.name for result in record.results] != names for record in records):
        raise ValueError("every record must have the same algorithms in the same order.")
    weights = [record.query_count for record in records]
    return [pool_results([record.results[position] for record in records], weights)
            for position in range(len(names))]


def seed_gains(records: Sequence[RunRecord], selection: Selection) -> list[float]:
    """Return the challenger gain of each seed, in percentage points.

    For each seed, the gain is the mean difference of recall between the
    second and the first algorithm over the costs both curves cover. Seeds
    where either algorithm has no data for the selection are left out.
    """
    gains: list[float] = []
    for record in records:
        baseline, challenger = record.results[0], record.results[1]
        costs = shared_costs(baseline, challenger)
        rows = compare_at_equal_cost(baseline, challenger, costs, [selection])
        if rows:
            gains.append(sum(row.gain_points for row in rows) / len(rows))
    return gains
