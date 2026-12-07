"""Numbers shared by the figures, computed from the per-seed rows of the tables.

Nothing in a figure computes a statistic by itself: gains, gaps, costs and
confidence intervals all come from here, so each number has one definition.
Every function keeps the seeds apart until ``summarize_seeds``, which is the
only place where seeds are averaged.

Gains and gaps are in percentage points. Cost ratios are the challenger's
distance computations per query divided by the baseline's.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy import float64
from numpy.typing import NDArray

from src.evaluation.scores import ClassGroup

from experiments.plots.layout import (GENERAL_EF, HEADLINE_KEYS,
                                      RESAMPLES)

RUN_KEYS = ["dataset", "condition", "base_fraction", "seed"]
POINT_KEYS = ["dataset", "condition", "base_fraction"]

_VALUE_COLUMNS = ("score", "distances_per_query", "nodes_visited", "hops")
_COST_VALUES = ("build_distances", "build_nodes_visited", "build_hops",
                "build_seconds")


def at_ef(table: pd.DataFrame, ef: int = GENERAL_EF) -> pd.DataFrame:
    """Keep the rows measured with one candidate list size.

    Parameters
    ----------
    table : pd.DataFrame
        Rows of a table with a ``candidates`` column.
    ef : int, default GENERAL_EF
        Candidate list size.

    Returns
    -------
    pd.DataFrame
        The rows with that size.

    Raises
    ------
    ValueError
        When the table has rows but none was measured with ``ef``.
    """
    rows = table[table["candidates"] == ef]
    if rows.empty and not table.empty:
        raise ValueError(f"no row was measured with ef = {ef}.")
    return rows


def headline(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the rows of the headline measures, see ``layout.HEADLINE_KEYS``."""
    keys = pd.MultiIndex.from_frame(table[["measure", "k"]])
    return table[keys.isin(HEADLINE_KEYS)]


def add_query_count(table: pd.DataFrame) -> pd.DataFrame:
    """Add ``n_queries``, the queries behind each score of one seed.

    It is the queries of the size range for ``scores_by_class_size``, those
    of the class group for a group, and all queries for the overall score.

    Parameters
    ----------
    table : pd.DataFrame
        Rows of ``curves``, ``reference`` or ``scores_by_class_size``.

    Returns
    -------
    pd.DataFrame
        Copy of the table with the new column.
    """
    if "bin_queries" in table.columns:
        count = table["bin_queries"]
    else:
        count = table["group_queries"].fillna(table["queries"])
    return table.assign(n_queries=count.astype(float64))


def pair_algorithms(rows: pd.DataFrame, algorithms: tuple[str, str], values: Sequence[str]) -> pd.DataFrame:
    """Put the two algorithms of each seed side by side.

    Parameters
    ----------
    rows : pd.DataFrame
        Rows of both algorithms. Every column that is not ``algorithm`` or in
        ``values`` identifies the row, and must be the same for both.
    algorithms : tuple[str, str]
        Names of the baseline and of the challenger.
    values : Sequence[str]
        Columns that differ between algorithms.

    Returns
    -------
    pd.DataFrame
        One row per identifier, with each value as ``<value>_baseline`` and
        ``<value>_challenger``.

    Raises
    ------
    ValueError
        When an algorithm has two rows with the same identifier.
    """
    keys = [column for column in rows.columns
            if column != "algorithm" and column not in values]
    first, second = (rows[rows["algorithm"] == name][[*keys, *values]]
                     for name in algorithms)
    return first.merge(second, on=keys, suffixes=("_baseline", "_challenger"),
                       validate="one_to_one")


def compare_at_ef(table: pd.DataFrame, algorithms: tuple[str, str], ef: int = GENERAL_EF) -> pd.DataFrame:
    """Pair the two algorithms at the same candidate list size, seed by seed.

    The same ``ef`` does not mean the same cost, so the cost ratio is always
    returned next to the gain.

    Parameters
    ----------
    table : pd.DataFrame
        Rows of ``curves`` or of ``scores_by_class_size``.
    algorithms : tuple[str, str]
        Names of the baseline and of the challenger.
    ef : int, default GENERAL_EF
        Candidate list size.

    Returns
    -------
    pd.DataFrame
        The identifying columns of the table, ``n_queries``, the scores and
        costs of each algorithm, ``gain_pp`` (challenger minus baseline) and
        ``cost_ratio``. In ``curves`` the distances are those of all queries;
        by class size, those of the queries of the range.
    """
    rows = add_query_count(at_ef(table, ef))
    values = [column for column in _VALUE_COLUMNS if column in rows.columns]
    paired = pair_algorithms(rows, algorithms, values)
    paired["gain_pp"] = 100.0 * (paired["score_challenger"]
                                 - paired["score_baseline"])
    paired["cost_ratio"] = (paired["distances_per_query_challenger"]
                            / paired["distances_per_query_baseline"])
    return paired


def cost_per_run(paired: pd.DataFrame, columns: Sequence[str] = ()) -> pd.DataFrame:
    """Reduce the output of ``compare_at_ef`` on ``curves`` to one row per seed.

    The search cost does not depend on the measure or on the class group, so
    those rows repeat it.

    Parameters
    ----------
    paired : pd.DataFrame
        Output of ``compare_at_ef`` on ``curves``.
    columns : Sequence[str], default ()
        Extra columns to keep, such as the one on the x axis.

    Returns
    -------
    pd.DataFrame
        The run identifiers, ``columns``, ``cost_ratio`` and
        ``extra_cost_pct``, the extra distance computations in percent.
    """
    runs = paired.drop_duplicates(
        RUN_KEYS)[[*RUN_KEYS, *columns, "cost_ratio"]]
    return runs.assign(extra_cost_pct=100.0 * (runs["cost_ratio"] - 1.0))


def build_cost_ratio(costs: pd.DataFrame, algorithms: tuple[str, str]) -> pd.DataFrame:
    """Pair the build cost of the two algorithms, seed by seed.

    Parameters
    ----------
    costs : pd.DataFrame
        Rows of ``costs``.
    algorithms : tuple[str, str]
        Names of the baseline and of the challenger.

    Returns
    -------
    pd.DataFrame
        One row per run with the four build costs of each algorithm and
        ``distances_ratio`` and ``seconds_ratio``, challenger over baseline.
    """
    paired = pair_algorithms(costs, algorithms, _COST_VALUES)
    paired["distances_ratio"] = (paired["build_distances_challenger"]
                                 / paired["build_distances_baseline"])
    paired["seconds_ratio"] = (paired["build_seconds_challenger"]
                               / paired["build_seconds_baseline"])
    return paired


def gap_to_exact(curves: pd.DataFrame, reference: pd.DataFrame, algorithm: str, ef: int = GENERAL_EF) -> pd.DataFrame:
    """Return how far one algorithm is below exact search, seed by seed.

    For purity and vote accuracy the gap can be negative, because exact
    search is a reference and not a bound.

    Parameters
    ----------
    curves : pd.DataFrame
        Rows of ``curves``.
    reference : pd.DataFrame
        Rows of ``reference``.
    algorithm : str
        Algorithm to measure.
    ef : int, default GENERAL_EF
        Candidate list size.

    Returns
    -------
    pd.DataFrame
        The rows of the algorithm with ``score_exact``, ``gap_pp`` (exact
        minus the algorithm) and ``n_queries``.
    """
    rows = add_query_count(at_ef(curves, ef))
    rows = rows[rows["algorithm"] == algorithm]
    keys = [*RUN_KEYS, "measure", "k", "group"]
    merged = rows.merge(reference[[*keys, "score"]], on=keys,
                        suffixes=("", "_exact"), validate="many_to_one")
    merged["gap_pp"] = 100.0 * (merged["score_exact"] - merged["score"])
    return merged


def frequency_gap(curves: pd.DataFrame, algorithm: str, columns: Sequence[str] = (), ef: int = GENERAL_EF) -> pd.DataFrame:
    """Return how far rare classes are behind frequent ones, seed by seed.

    Parameters
    ----------
    curves : pd.DataFrame
        Rows of ``curves``.
    algorithm : str
        Algorithm to measure.
    columns : Sequence[str], default ()
        Extra columns to keep, such as the one on the x axis.
    ef : int, default GENERAL_EF
        Candidate list size.

    Returns
    -------
    pd.DataFrame
        The run identifiers, ``measure``, ``k``, ``columns``, ``gap_pp`` (the
        score of the frequent classes minus the score of the rare ones) and
        ``n_queries``, the queries of the rare group.
    """
    rows = at_ef(curves, ef)
    rows = rows[rows["algorithm"] == algorithm]
    keys = [*RUN_KEYS, "measure", "k", *columns]
    few = rows[rows["group"] == ClassGroup.FEW.value][
        [*keys, "score", "group_queries"]]
    many = rows[rows["group"] == ClassGroup.MANY.value][[*keys, "score"]]
    merged = few.merge(many, on=keys, suffixes=("_few", "_many"),
                       validate="one_to_one")
    merged["gap_pp"] = 100.0 * (merged["score_many"] - merged["score_few"])
    return merged.rename(columns={"group_queries": "n_queries"})


def equal_cost_gains(gains: pd.DataFrame) -> pd.DataFrame:
    """Summarize the gains at equal cost, counting the seeds that could not be compared.

    Parameters
    ----------
    gains : pd.DataFrame
        Rows of ``gains``, one per seed, measure, ``k`` and group.

    Returns
    -------
    pd.DataFrame
        For each checkpoint, measure, ``k`` and group: the output of
        ``summarize_seeds`` over the seeds that were compared, plus
        ``seeds_total`` and ``not_compared``, the seeds whose curves shared no
        cost or had no data. A missing comparison is never left out silently.
    """
    keys = [*POINT_KEYS, "measure", "k", "group"]
    compared = gains[gains["status"] == "compared"]
    summary = summarize_seeds(compared, keys, ["gain_pp"])
    totals = gains.groupby(keys, as_index=False, dropna=False).agg(
        seeds_total=("seed", "nunique"))
    merged = totals.merge(summary, on=keys, how="left")
    merged["seeds"] = merged["seeds"].fillna(0).astype(int)
    merged["not_compared"] = merged["seeds_total"] - merged["seeds"]
    return merged


def summarize_seeds(table: pd.DataFrame, by: Sequence[str], values: Sequence[str]) -> pd.DataFrame:
    """Average over seeds, with a 95% bootstrap confidence interval.

    The resampling uses a fixed random generator, so the same tables always
    give the same figure. Whether an interval is drawn is decided by the
    figures, see ``layout.MIN_SEEDS_FOR_INTERVAL``.

    Parameters
    ----------
    table : pd.DataFrame
        One row per seed for each combination of ``by``. When it has an
        ``n_queries`` column, constant within a seed, the queries of all seeds
        are added up.
    by : Sequence[str]
        Columns that identify one point of a figure.
    values : Sequence[str]
        Columns to average.

    Returns
    -------
    pd.DataFrame
        The ``by`` columns, ``seeds``, ``queries_total`` when the table has
        ``n_queries`` and, for each value, its mean under the same name plus
        ``<value>_low`` and ``<value>_high``.
    """
    generator = np.random.default_rng(0)
    records: list[dict[str, Any]] = []
    for keys, rows in table.groupby(list(by), sort=False, dropna=False):
        record: dict[str, Any] = dict(zip(by, keys))
        record["seeds"] = int(rows["seed"].nunique())
        if "n_queries" in rows.columns:
            record["queries_total"] = float(
                rows.groupby("seed")["n_queries"].first().sum())
        for value in values:
            mean, low, high = _mean_interval(
                rows[value].dropna().to_numpy(dtype=float64), generator)
            record.update({value: mean, f"{value}_low": low,
                           f"{value}_high": high})
        records.append(record)
    return pd.DataFrame(records)


def spearman(x: NDArray[float64], y: NDArray[float64]) -> float:
    """Return the Spearman rank correlation, or ``nan`` when it is not defined.

    Parameters
    ----------
    x : NDArray[float64]
        First variable.
    y : NDArray[float64]
        Second variable, same length.

    Returns
    -------
    float
        Correlation in ``[-1, 1]``. ``nan`` with fewer than 3 pairs or when
        one variable is constant.
    """
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return float("nan")
    return float(frame["x"].corr(frame["y"], method="spearman"))


def _mean_interval(values: NDArray[float64], generator: np.random.Generator) -> tuple[float, float, float]:
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    mean = float(values.mean())
    if len(values) == 1:
        return mean, mean, mean
    samples = generator.choice(values, (RESAMPLES, len(values)))
    low, high = np.quantile(samples.mean(axis=1), (0.025, 0.975))
    return mean, float(low), float(high)
