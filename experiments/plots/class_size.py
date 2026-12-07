"""Figure 6: from which class size does the label-aware index help?

Class groups (rare, medium, frequent) change meaning with every sample of
classes, so here the queries are grouped by the absolute number of vectors
their class has in the base, in the six ranges fixed before the results
(1-7, 8-15, 16-31, 32-63, 64-127, 128+). It uses the main condition of each
dataset at the general ef.

The first three rows are the gain of the label-aware index over the classic
HNSW for each headline measure. Above zero the label-aware index is better.
The fourth row is the extra distance computations per query made on the
queries of the range, and the last row is how many queries each range has
over all seeds. The dotted line is ``MIN_QUERIES``: points below it are drawn
faded. The dotted vertical line marks the ``M`` of the index when it starts a
range.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.plots.draw import column_values, draw_trend, label_first_column
from experiments.plots.layout import (ALGORITHM_COLORS, COST_COLOR,
                                      GENERAL_EF, HEADLINE_KEYS, MIN_QUERIES,
                                      add_legend, measure_label, panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import (RUN_KEYS, compare_at_ef, headline,
                                         summarize_seeds)

_GAIN_LABEL = "Label-aware − HNSW"
_COST_LABEL = "Extra distance computations"
_QUERIES_LABEL = "Queries (all seeds)"
_BIN_KEYS = ["dataset", "bin_index", "size_bin"]
_BAR_COLOR = "#999999"


def gain_by_class_size(results: Results) -> Figure:
    """Draw the gain, the extra cost and the queries by class size range.

    Parameters
    ----------
    results : Results
        Tables of every dataset.

    Returns
    -------
    Figure
        The figure.
    """
    table = results.main_points("scores_by_class_size")
    paired = compare_at_ef(table, results.algorithms)
    starts = sorted(int(start) for start in paired["bin_start"].unique())
    index_of = {start: position for position, start in enumerate(starts)}
    paired = paired.assign(
        bin_index=paired["bin_start"].map(index_of).astype(float))
    labels = _range_labels(paired, index_of)

    gains = summarize_seeds(headline(paired),
                            [*_BIN_KEYS, "measure", "k"], ["gain_pp"])
    runs = paired.drop_duplicates([*RUN_KEYS, "bin_index"])
    runs = runs.assign(extra_cost_pct=100.0 * (runs["cost_ratio"] - 1.0))
    costs = summarize_seeds(runs, _BIN_KEYS, ["extra_cost_pct"])

    figure, panels = panel_grid(results.datasets, rows=len(HEADLINE_KEYS) + 2)
    for (measure, k), row in zip(HEADLINE_KEYS, panels):
        for dataset, ax in row.items():
            own = gains[(gains["dataset"] == dataset)
                        & (gains["measure"] == measure) & (gains["k"] == k)]
            draw_trend(ax, own, "bin_index", "gain_pp", ALGORITHM_COLORS[1],
                       _GAIN_LABEL, queries="queries_total")
            ax.axhline(0.0, color="gray", linewidth=0.8)  # type: ignore
            _set_ranges(ax, labels, starts, results.neighbors_of(dataset))
            label_first_column(ax, f"{measure_label(measure, k)} gain (pp)")
    for dataset, ax in panels[len(HEADLINE_KEYS)].items():
        own = costs[costs["dataset"] == dataset]
        draw_trend(ax, own, "bin_index", "extra_cost_pct", COST_COLOR,
                   _COST_LABEL, queries="queries_total")
        ax.axhline(0.0, color="gray", linewidth=0.8)  # type: ignore
        _set_ranges(ax, labels, starts, results.neighbors_of(dataset))
        label_first_column(ax, "Extra cost (%)")
    for dataset, ax in panels[-1].items():
        _draw_queries(ax, costs[costs["dataset"] == dataset])
        _set_ranges(ax, labels, starts, results.neighbors_of(dataset))
        ax.set_xlabel("Vectors of the class in the base")  # type: ignore
        label_first_column(ax, "Queries")
    figure.suptitle(  # type: ignore
        f"From which class size does the label-aware index help? "
        f"ef = {GENERAL_EF}\n"
        "above zero: label-aware is better; faded points have few queries")
    add_legend(figure, columns=4)
    return figure


def _range_labels(paired: pd.DataFrame, index_of: dict[int, int]) -> dict[int, str]:
    names = paired.drop_duplicates("bin_start")
    return {index_of[int(start)]: str(name)
            for start, name in zip(names["bin_start"], names["size_bin"])}


def _set_ranges(ax: Axes, labels: dict[int, str], starts: list[int], max_neighbors: int) -> None:
    positions = sorted(labels)
    ax.set_xticks(positions, [labels[position]  # type: ignore
                  for position in positions])
    ax.set_xlim(-0.5, len(positions) - 0.5)
    ax.grid(False, axis="x")  # type: ignore
    if max_neighbors in starts:
        ax.axvline(starts.index(max_neighbors) - 0.5, color="gray",  # type: ignore
                   linestyle=":", label="M (max neighbors)")


def _draw_queries(ax: Axes, rows: pd.DataFrame) -> None:
    ax.bar(column_values(rows, "bin_index"),  # type: ignore
           np.maximum(column_values(rows, "queries_total"), 0.0),
           color=_BAR_COLOR, label=_QUERIES_LABEL)
    ax.axhline(MIN_QUERIES, color="black",  # type: ignore
               linestyle=":", linewidth=1.0,
               label=f"{MIN_QUERIES} queries")
    ax.set_yscale("log")  # type: ignore
