"""Figure 3: does the label-aware index improve on the classic one, and for whom?

Each point is the mean gain of the label-aware index over the classic HNSW at
the general ef, for one measure, one ``k`` and one class group, with its 95%
interval over seeds and the individual seeds as faint dots. Above zero the
label-aware index is better. The same ef does not mean the same cost, so the
title of each panel gives how many more distance computations per query the
label-aware index made. Points built from fewer than ``MIN_QUERIES`` queries
are drawn faded.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.plots.draw import (column_values, interval_errors,
                                    label_first_column)
from experiments.plots.layout import (FADED_ALPHA, GENERAL_EF, GROUP_COLORS,
                                      GROUP_NAMES, MEASURE_NAMES, MIN_QUERIES,
                                      SELECTIONS, add_legend, panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import (compare_at_ef, cost_per_run,
                                         summarize_seeds)

_OFFSET = 0.18


def gain_by_group(results: Results) -> Figure:
    """Draw the gain of the label-aware index by measure, ``k`` and class group.

    Uses the main condition of each dataset, one row of panels per measure.

    Parameters
    ----------
    results : Results
        Tables of every dataset.

    Returns
    -------
    Figure
        The figure.
    """
    paired = compare_at_ef(results.main_points("curves"), results.algorithms)
    summary = summarize_seeds(paired, ["dataset", "measure", "k", "group"],
                              ["gain_pp"])
    extra = summarize_seeds(cost_per_run(paired), ["dataset"],
                            ["extra_cost_pct"])
    extra_cost = dict(zip(extra["dataset"].astype(str),
                          column_values(extra, "extra_cost_pct")))
    measures = [name for name in MEASURE_NAMES
                if name in set(paired["measure"])]
    ks = sorted(int(k) for k in paired["k"].unique())

    figure, panels = panel_grid(results.datasets, rows=len(measures))
    for measure, row in zip(measures, panels):
        for dataset, ax in row.items():
            seeds = paired[(paired["dataset"] == dataset)
                           & (paired["measure"] == measure)]
            means = summary[(summary["dataset"] == dataset)
                            & (summary["measure"] == measure)]
            _draw_panel(ax, seeds, means, ks)
            ax.set_title(f"{dataset}\ndistance computations: "  # type: ignore
                         f"{extra_cost[dataset]:+.1f}%")
            label_first_column(ax, f"{MEASURE_NAMES[measure]} gain (pp)")
    figure.suptitle(  # type: ignore
        f"Label-aware minus classic HNSW at ef = {GENERAL_EF}\n"
        "above zero: label-aware is better; faint dots are individual seeds")
    add_legend(figure)
    return figure


def _draw_panel(ax: Axes, seeds: pd.DataFrame, means: pd.DataFrame, ks: list[int]) -> None:
    positions = np.arange(len(ks))
    for number, group in enumerate(SELECTIONS):
        shift = (number - (len(SELECTIONS) - 1) / 2) * _OFFSET
        color = GROUP_COLORS[group]
        dots = seeds[seeds["group"] == group]
        ax.scatter([ks.index(int(k)) + shift for k in dots["k"]],  # type: ignore
                   column_values(dots, "gain_pp"), s=8, color=color,
                   alpha=0.3, linewidths=0)
        rows = means[means["group"] == group].set_index("k").reindex(ks)
        gain = column_values(rows, "gain_pp")
        errors = interval_errors(rows, "gain_pp")
        weak = column_values(rows, "queries_total") < MIN_QUERIES
        for index, position in enumerate(positions + shift):
            ax.errorbar([position], [gain[index]],  # type: ignore
                        yerr=errors[:, index:index + 1], fmt="o",
                        markersize=5, capsize=2, color=color,
                        alpha=FADED_ALPHA if weak[index] else 1.0,
                        label=GROUP_NAMES[group] if index == 0 else None)
    ax.axhline(0.0, color="gray", linewidth=1.0)  # type: ignore
    ax.set_xticks(positions, [f"k = {k}" for k in ks])  # type: ignore
    ax.grid(False, axis="x")  # type: ignore
