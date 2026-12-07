"""Figure 1: is there room to improve over the classic HNSW?

Each bar is the score of the classic HNSW for one class group, and the black
tick is exact search on the same queries. The number above a bar is exact
search minus HNSW in percentage points: how much of the score the index could
still recover. The height of the bars shows how far rare classes are behind
frequent ones, and the numbers show how much of that comes from the index and
not from the data. Bars drawn faded come from fewer than ``MIN_QUERIES``
queries.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.plots.draw import (column_values, interval_errors,
                                    label_first_column)
from experiments.plots.layout import (FADED_ALPHA, GENERAL_EF, GROUP_COLORS,
                                      GROUP_NAMES, GROUPS, MEASURE_NAMES,
                                      MIN_QUERIES, add_legend, panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import gap_to_exact, summarize_seeds

_BAR_WIDTH = 0.27
_TOP = 1.25


def room_to_improve(results: Results) -> Figure:
    """Draw the classic HNSW by class group against exact search.

    Uses the main condition of each dataset, one row of panels per measure
    and one group of bars per ``k``.

    Parameters
    ----------
    results : Results
        Tables of every dataset.

    Returns
    -------
    Figure
        The figure.
    """
    baseline = results.algorithms[0]
    curves = results.main_points("curves")
    gaps = gap_to_exact(curves, results.main_points("reference"), baseline)
    summary = summarize_seeds(gaps[gaps["group"].isin(GROUPS)],
                              ["dataset", "measure", "k", "group"],
                              ["score", "score_exact", "gap_pp"])
    measures = [name for name in MEASURE_NAMES
                if name in set(summary["measure"])]
    ks = sorted(int(k) for k in summary["k"].unique())
    imbalance = curves.groupby("dataset")["imbalance"].mean()

    figure, panels = panel_grid(results.datasets, rows=len(measures))
    for measure, row in zip(measures, panels):
        for dataset, ax in row.items():
            chosen = summary[(summary["dataset"] == dataset)
                             & (summary["measure"] == measure)]
            _draw_panel(ax, chosen, ks)
            ax.set_title(_title(dataset,  # type:ignore
                                float(imbalance[dataset])))
            label_first_column(ax, MEASURE_NAMES[measure])
    figure.suptitle(  # type:ignore
        f"Is there room to improve? Classic HNSW at ef = {GENERAL_EF}\n"
        "number above each bar: exact search minus HNSW (percentage points)")
    add_legend(figure)
    return figure


def _title(dataset: str, imbalance: float) -> str:
    if np.isnan(imbalance):
        return dataset
    return f"{dataset} (imbalance {imbalance:.0f}×)"


def _draw_panel(ax: Axes, chosen: pd.DataFrame, ks: list[int]) -> None:
    positions = np.arange(len(ks))
    for offset, group in enumerate(GROUPS):
        rows = chosen[chosen["group"] == group].set_index("k").reindex(ks)
        x = positions + (offset - 1) * _BAR_WIDTH
        score = column_values(rows, "score")
        exact = column_values(rows, "score_exact")
        gap = column_values(rows, "gap_pp")
        weak = column_values(rows, "queries_total") < MIN_QUERIES
        bars = ax.bar(x, score, _BAR_WIDTH,  # type:ignore
                      yerr=interval_errors(rows, "score"),
                      capsize=2, color=GROUP_COLORS[group],
                      label=GROUP_NAMES[group])
        for patch, is_weak in zip(bars.patches, weak):
            if is_weak:
                patch.set_alpha(FADED_ALPHA)
        ax.hlines(exact, x - _BAR_WIDTH / 2, x + _BAR_WIDTH / 2,  # type:ignore
                  colors="black", linewidth=1.5, label="Exact search")
        for position, height, value in zip(x, np.fmax(score, exact), gap):
            if np.isfinite(value):
                ax.annotate(f"{value:.1f}", (position, height),  # type:ignore
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", rotation=90, fontsize=6)
    ax.set_xticks(positions, [f"k = {k}" for k in ks])  # type:ignore
    ax.set_ylim(0.0, _TOP)
    ax.grid(False, axis="x")  # type:ignore
