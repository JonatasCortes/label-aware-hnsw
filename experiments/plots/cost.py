"""Figure 7: at what price, and does the advantage hold at equal cost?

Uses the main condition of each dataset. The first three rows are the quality
of both algorithms against the distance computations per query, one point for
each candidate list size (the number next to a point of the classic HNSW is
its ef), for each headline measure and all classes together. A curve that is
higher at the same x is better at equal cost, which is the fair comparison:
the same ef does not mean the same cost.

The fourth row is the cost of building the label-aware index relative to the
classic one, in distance computations and in seconds. The last row is the
gain at equal cost from ``gains.csv``: the mean difference over the costs
that both curves cover, for each headline measure and class group. The mark
``×n`` means that ``n`` seeds could not be compared because the curves shared
no cost, so a missing comparison is never silent. Bars are 95% intervals over
seeds, drawn from 3 seeds on.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.plots.draw import (column_values, draw_trend,
                                    interval_errors, label_first_column)
from experiments.plots.layout import (ALGORITHM_COLORS, COST_COLOR,
                                      GROUP_COLORS, GROUP_NAMES,
                                      HEADLINE_KEYS, OVERALL, SELECTIONS,
                                      add_legend, measure_label, panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import (build_cost_ratio, equal_cost_gains,
                                         headline, summarize_seeds)

_OFFSET = 0.18
_BUILD_TICKS = ["Distance computations", "Seconds"]


def cost_and_equal_cost(results: Results) -> Figure:
    """Draw the quality against cost, the build cost and the gain at equal cost.

    Parameters
    ----------
    results : Results
        Tables of every dataset.

    Returns
    -------
    Figure
        The figure.
    """
    algorithms = results.algorithms
    curves = _curve_summary(results)
    build = _build_summary(results, algorithms)
    equal = headline(equal_cost_gains(results.main_points("gains")))

    rows = len(HEADLINE_KEYS) + 2
    figure, panels = panel_grid(results.datasets, rows=rows)
    for (measure, k), row in zip(HEADLINE_KEYS, panels):
        for dataset, ax in row.items():
            _draw_curves(ax, curves, dataset, measure, k, algorithms)
            label_first_column(ax, measure_label(measure, k))
    for dataset, ax in panels[len(HEADLINE_KEYS)].items():
        _draw_build(ax, build[build["dataset"] == dataset])
        label_first_column(
            ax, f"Build cost,\n{algorithms[1]} vs {algorithms[0]} (%)")
    for dataset, ax in panels[-1].items():
        _draw_equal_cost(ax, equal[equal["dataset"] == dataset])
        label_first_column(ax, "Gain at equal cost (pp)")
    figure.suptitle(  # type: ignore
        "Price of the label-aware index, and its gain at equal cost\n"
        "top: quality against cost, numbers are the ef of the classic HNSW; "
        "bottom: ×n = seeds whose curves shared no cost")
    add_legend(figure, columns=5)
    return figure


def _curve_summary(results: Results) -> pd.DataFrame:
    rows = headline(results.main_points("curves"))
    rows = rows[rows["group"] == OVERALL]
    return summarize_seeds(
        rows, ["dataset", "algorithm", "candidates", "measure", "k"],
        ["score", "distances_per_query"])


def _build_summary(results: Results, algorithms: tuple[str, str]) -> pd.DataFrame:
    paired = build_cost_ratio(results.main_points("costs"), algorithms)
    paired = paired.assign(
        distances_pct=100.0 * (paired["distances_ratio"] - 1.0),
        seconds_pct=100.0 * (paired["seconds_ratio"] - 1.0))
    return summarize_seeds(paired, ["dataset"],
                           ["distances_pct", "seconds_pct"])


def _draw_curves(ax: Axes, curves: pd.DataFrame, dataset: str, measure: str, k: int, algorithms: tuple[str, str]) -> None:
    for name, color in zip(algorithms, ALGORITHM_COLORS):
        own = curves[(curves["dataset"] == dataset)
                     & (curves["algorithm"] == name)
                     & (curves["measure"] == measure) & (curves["k"] == k)]
        draw_trend(ax, own, "distances_per_query", "score", color, name)
        if name == algorithms[0]:
            _annotate_candidates(ax, own)
    ax.set_xscale("log")  # type: ignore
    ax.set_xlabel("Distance computations per query")  # type: ignore


def _annotate_candidates(ax: Axes, rows: pd.DataFrame) -> None:
    rows = rows.sort_values("distances_per_query")
    for x, y, candidates in zip(column_values(rows, "distances_per_query"),
                                column_values(rows, "score"),
                                column_values(rows, "candidates")):
        ax.annotate(f"{candidates:.0f}", (x, y), xytext=(2, -9),  # type: ignore
                    textcoords="offset points", fontsize=6)


def _draw_build(ax: Axes, rows: pd.DataFrame) -> None:
    for position, value in enumerate(("distances_pct", "seconds_pct")):
        ax.errorbar([position], column_values(rows, value),  # type: ignore
                    yerr=interval_errors(rows, value), fmt="o", markersize=5,
                    capsize=2, color=COST_COLOR)
    ax.axhline(0.0, color="gray", linewidth=0.8)  # type: ignore
    ax.set_xticks(range(len(_BUILD_TICKS)), _BUILD_TICKS)  # type: ignore
    ax.set_xlim(-0.5, len(_BUILD_TICKS) - 0.5)  # type: ignore
    ax.grid(False, axis="x")  # type: ignore


def _draw_equal_cost(ax: Axes, rows: pd.DataFrame) -> None:
    positions = np.arange(len(HEADLINE_KEYS))
    for number, group in enumerate(SELECTIONS):
        shift = (number - (len(SELECTIONS) - 1) / 2) * _OFFSET
        color = GROUP_COLORS[group]
        own = rows[rows["group"] == group]
        for index, (measure, k) in enumerate(HEADLINE_KEYS):
            cell = own[(own["measure"] == measure) & (own["k"] == k)]
            if cell.empty:
                continue
            x = float(positions[index] + shift)
            gain = float(column_values(cell, "gain_pp")[0])
            if np.isfinite(gain):
                ax.errorbar([x], [gain], yerr=interval_errors(cell, "gain_pp"),  # type: ignore
                            fmt="o", markersize=5, capsize=2, color=color,
                            label=GROUP_NAMES[group])
            missing = int(column_values(cell, "not_compared")[0])
            if missing > 0:
                ax.annotate(f"×{missing}", (x, gain if np.isfinite(gain) else 0.0),  # type: ignore
                            xytext=(0, -11 if np.isfinite(gain) else 4),
                            textcoords="offset points", ha="center",
                            fontsize=6, color=color)
    ax.axhline(0.0, color="gray", linewidth=1.0)  # type: ignore
    ax.set_xticks(positions, [measure_label(measure, k)  # type: ignore
                              for measure, k in HEADLINE_KEYS])
    ax.grid(False, axis="x")  # type: ignore
