"""Paired contrasts between each ``alpha`` and ``alpha = 0`` of the same replicate (PROTOCOL.md §7.4, §8.2).

Every function returns one row per pair ``(run, reference)``, with the
describing columns of the run and the paired ``difference`` (or the
logarithm of a ratio), ready to be summarised over replicates by
``statistics.paired``.

**Quality at matched cost.** For a group of queries, the reference cost is
the mean cost of ``alpha = 0`` at ``ef_ref``. The curve of the other
``alpha`` (quality against log cost, both made non-decreasing by a running
maximum over increasing ``ef``) is read at that cost by linear
interpolation; a cost outside the curve gives a missing value, never an
extrapolation.
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy import float64
from numpy.typing import NDArray

from src.analysis.load import RunRecord
from src.analysis.tables import Table


def _monotone(costs: NDArray[Any], values: NDArray[Any]) -> tuple[NDArray[float64], NDArray[float64]]:
    return (np.log(np.maximum.accumulate(costs.astype(float64))),
            np.maximum.accumulate(values.astype(float64)))


def value_at_cost(costs: NDArray[Any], values: NDArray[Any], cost: float) -> float:
    """Read a quality curve at a cost.

    Parameters
    ----------
    costs, values : NDArray
        Mean cost and quality at each ``ef``, by increasing ``ef``.
    cost : float
        Cost to read at.

    Returns
    -------
    float
        Interpolated quality, ``nan`` when ``cost`` lies outside the curve.

    Examples
    --------
    Points (260, 0.850) and (300, 0.880) read at 280 give 0.8655.
    """
    log_costs, monotone = _monotone(costs, values)
    target = math.log(cost) if cost > 0 else -math.inf
    if not len(log_costs) or not log_costs[0] <= target <= log_costs[-1]:
        return math.nan
    return float(np.interp(target, log_costs, monotone))


def cost_at_value(costs: NDArray[Any], values: NDArray[Any], target: float) -> float:
    """Cost at which a quality curve first reaches a value; ``nan`` when it never does.

    Interpolates linearly in log cost between the two ``ef`` around the
    crossing; a curve already above the target at its first point gives the
    cost of that point.
    """
    log_costs, monotone = _monotone(costs, values)
    reached = np.flatnonzero(monotone >= target)
    if not len(reached):
        return math.nan
    first = int(reached[0])
    if first == 0:
        return float(math.exp(log_costs[0]))
    low, high = monotone[first - 1], monotone[first]
    share = (target - low) / (high - low)
    return float(math.exp(log_costs[first - 1] + share * (log_costs[first] - log_costs[first - 1])))


def _rows(pairs: Sequence[tuple[RunRecord, RunRecord]], values: list[dict[str, float]]) -> Table:
    if not pairs:
        return Table({})
    described = [run.describe() for run, _ in pairs]
    columns = {name: np.array([entry[name] for entry in described]) for name in described[0]}
    columns.update({name: np.array([entry[name] for entry in values], dtype=float64) for name in values[0]})
    return Table(columns)


def matched_cost(quality: Table, pairs: Sequence[tuple[RunRecord, RunRecord]], *, fraction: float, k: int,
                 ef_ref: int, group: str, beta: float, metric: str = "recall", search: str = "search") -> Table:
    """Difference in quality at the cost of the reference at ``ef_ref``.

    Parameters
    ----------
    quality : Table
        The ``quality`` derived table.
    pairs : Sequence[tuple[RunRecord, RunRecord]]
        ``(run, reference)`` pairs.
    fraction, k, ef_ref : float, int, int
        Measurement point, neighbours and reference ``ef``.
    group, beta : str, float
        Aggregate.
    metric : str, default "recall"
        Quality column.
    search : str, default "search"
        Search of the run; the reference always uses the normal search.

    Returns
    -------
    Table
        Describing columns of each run, ``difference``, ``reference`` (the
        reference's quality) and ``cost`` (its cost).
    """
    chosen = quality.where(fraction=fraction, k=k, group=group, beta=beta, search=(search, "search"))
    by_run = chosen.split("run", "search")
    values: list[dict[str, float]] = []
    for run, reference in pairs:
        base = by_run.get((reference.identity, "search"))
        curve = by_run.get((run.identity, search))
        if base is None or curve is None or ef_ref not in base["ef"]:
            values.append({"difference": math.nan, "reference": math.nan, "cost": math.nan})
            continue
        at = int(np.flatnonzero(base["ef"] == ef_ref)[0])
        cost, reference_value = float(base["cost"][at]), float(base[metric][at])
        order = np.argsort(curve["ef"])
        read = value_at_cost(curve["cost"][order], curve[metric][order], cost)
        values.append({"difference": read - reference_value, "reference": reference_value, "cost": cost})
    return _rows(pairs, values)


def at_target(quality: Table, pairs: Sequence[tuple[RunRecord, RunRecord]], *, fraction: float, k: int,
              group: str, beta: float, target: float) -> Table:
    """Log ratio of the costs needed to reach a recall target (PROTOCOL.md §7.4)."""
    chosen = quality.where(fraction=fraction, k=k, group=group, beta=beta, search="search")
    by_run = chosen.split("run")
    values: list[dict[str, float]] = []
    for run, reference in pairs:
        costs: list[float] = []
        for record in (run, reference):
            curve = by_run.get((record.identity,))
            if curve is None:
                costs.append(math.nan)
                continue
            order = np.argsort(curve["ef"])
            costs.append(cost_at_value(curve["cost"][order], curve["recall"][order], target))
        values.append({"difference": math.log(costs[0] / costs[1]) if all(map(math.isfinite, costs)) else math.nan})
    return _rows(pairs, values)


def difference(table: Table, pairs: Sequence[tuple[RunRecord, RunRecord]], metric: str, *,
               log_ratio: bool = False, **where: object) -> Table:
    """Difference (or log ratio) of one column between each run and its reference, on rows matching ``where``.

    Each run must have exactly one matching row; otherwise the value is missing.
    """
    chosen = table.where(**where) if where else table
    by_run = chosen.split("run")
    values: list[dict[str, float]] = []
    for run, reference in pairs:
        own, base = by_run.get((run.identity,)), by_run.get((reference.identity,))
        if own is None or base is None or len(own) != 1 or len(base) != 1:
            values.append({"difference": math.nan})
            continue
        value, reference_value = float(own[metric][0]), float(base[metric][0])
        if log_ratio:
            result = math.log(value / reference_value) if value > 0 and reference_value > 0 else math.nan
        else:
            result = value - reference_value
        values.append({"difference": result})
    return _rows(pairs, values)


def per_class(classes: Table, pairs: Sequence[tuple[RunRecord, RunRecord]], metric: str) -> tuple[NDArray[float64], NDArray[float64], NDArray[float64]]:
    """Per-class paired differences of a column of the ``classes`` table.

    Returns
    -------
    tuple[NDArray[float64], NDArray[float64], NDArray[float64]]
        Differences of shape ``(pairs, classes)`` (``nan`` where a class is
        absent from a pair), the classes, and their mean size.
    """
    by_run = classes.split("run")
    labels = np.unique(classes.where(run=[run.identity for pair in pairs for run in pair])["class"])
    differences = np.full((len(pairs), len(labels)), np.nan)
    sizes = np.zeros(len(labels))
    seen = np.zeros(len(labels))
    for row, (run, reference) in enumerate(pairs):
        own, base = by_run.get((run.identity,)), by_run.get((reference.identity,))
        if own is None or base is None:
            continue
        common, own_at, base_at = np.intersect1d(own["class"], base["class"], return_indices=True)
        columns = np.searchsorted(labels, common)
        differences[row, columns] = own[metric][own_at] - base[metric][base_at]
        sizes[columns] += own["size"][own_at]
        seen[columns] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_sizes = sizes / seen
    return differences, labels.astype(float64), mean_sizes
