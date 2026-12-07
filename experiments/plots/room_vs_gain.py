"""Figure 5: does the gain appear where there is room to improve?

Each point is one condition of the studies (and one fraction of the base, in
base size studies), seen on the rare classes at the general ef. The x axis is
the room left by the classic HNSW, exact search minus HNSW. The y axis is the
gain of the label-aware index over the classic one. If the label-aware index
works as intended, points with more room should have more gain. Color is the
dataset and the marker is the kind of study the point comes from. A point
that belongs to several studies is drawn once. Bars are 95% intervals over
seeds, and faded points have fewer than ``MIN_QUERIES`` queries. The Spearman
correlation over all points is written in each panel, with the number of
points and without a p-value, since the points are not independent samples.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.evaluation.scores import ClassGroup

from experiments.plots.draw import column_values, interval_errors
from experiments.plots.layout import (AXIS_VIEWS, FADED_ALPHA, GENERAL_EF,
                                      HEADLINE_KEYS, MIN_QUERIES,
                                      STUDY_MARKERS, add_legend,
                                      dataset_colors, measure_label,
                                      panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import (POINT_KEYS, RUN_KEYS, compare_at_ef,
                                         gap_to_exact, headline,
                                         spearman, summarize_seeds)

_POINT = [*POINT_KEYS, "axis", "measure", "k"]
_ROW = [*RUN_KEYS, "algorithm", "candidates", "measure", "k", "group"]


def room_vs_gain(results: Results) -> Figure | None:
    """Draw the gain of the label-aware index against the room left in rare classes.

    Parameters
    ----------
    results : Results
        Tables of every dataset.

    Returns
    -------
    Figure | None
        The figure, or ``None`` when no dataset has any study.
    """
    curves = _study_curves(results)
    if curves.empty:
        return None
    baseline = results.algorithms[0]
    gaps = summarize_seeds(
        gap_to_exact(curves, results.tables["reference"], baseline), _POINT,
        ["gap_pp"])
    gains = summarize_seeds(compare_at_ef(curves, results.algorithms), _POINT,
                            ["gain_pp"])
    points = gaps[[*_POINT, "gap_pp"]].merge(
        gains[[*_POINT, "gain_pp", "gain_pp_low", "gain_pp_high", "seeds",
               "queries_total"]], on=_POINT, validate="one_to_one")
    colors = dataset_colors(results.datasets)
    labels = [measure_label(measure, k) for measure, k in HEADLINE_KEYS]

    figure, panels = panel_grid(labels, share_y=False)
    for (measure, k), (_, ax) in zip(HEADLINE_KEYS, panels[0].items()):
        own = points[(points["measure"] == measure) & (points["k"] == k)]
        _draw_panel(ax, own, colors)
        ax.axhline(0.0, color="gray", linewidth=0.8)  # type: ignore
        ax.axvline(0.0, color="gray", linewidth=0.8)  # type: ignore
        ax.set_xlabel("Room left: exact − HNSW (pp)")  # type: ignore
        ax.set_ylabel("Gain: label-aware − HNSW (pp)")  # type: ignore
        _write_correlation(ax, own)
    _add_legend_entries(panels[0], colors, points)
    figure.suptitle(  # type: ignore
        f"Does the gain appear where there is room? Rare classes, "
        f"ef = {GENERAL_EF}\n"
        "one point per condition; bars: 95% interval over seeds; "
        "faded points have few queries")
    add_legend(figure, columns=3)
    return figure


def _study_curves(results: Results) -> pd.DataFrame:
    """Gather the rare-class rows of every study, each row once.

    A condition listed by several studies keeps the first axis in the order
    of ``AXIS_VIEWS``.
    """
    pieces = [results.study_points("curves", view.axis)
              .assign(axis=view.axis.value) for view in AXIS_VIEWS]
    curves = headline(pd.concat(pieces, ignore_index=True))
    rare = curves[curves["group"] == ClassGroup.FEW.value]
    return rare.drop_duplicates(subset=_ROW).reset_index(drop=True)


def _draw_panel(ax: Axes, points: pd.DataFrame, colors: dict[str, str]) -> None:
    x_errors = interval_errors(points.assign(gap_pp_low=points["gap_pp"],
                                             gap_pp_high=points["gap_pp"]),
                               "gap_pp")
    y_errors = interval_errors(points, "gain_pp")
    datasets = points["dataset"].astype(str).tolist()
    axes_names = points["axis"].astype(str).tolist()
    x = column_values(points, "gap_pp")
    y = column_values(points, "gain_pp")
    weak = column_values(points, "queries_total") < MIN_QUERIES
    for index in range(len(points)):
        ax.errorbar([x[index]], [y[index]],  # type: ignore
                    xerr=x_errors[:, index:index + 1],
                    yerr=y_errors[:, index:index + 1],
                    fmt=STUDY_MARKERS[axes_names[index]], markersize=5,
                    color=colors[datasets[index]], elinewidth=0.8,
                    alpha=FADED_ALPHA if weak[index] else 1.0)


def _write_correlation(ax: Axes, points: pd.DataFrame) -> None:
    rho = spearman(column_values(points, "gap_pp"),
                   column_values(points, "gain_pp"))
    text = "Spearman ρ undefined" if np.isnan(
        rho) else f"Spearman ρ = {rho:.2f}"
    ax.text(0.03, 0.97, f"{text} (n = {len(points)})",  # type: ignore
            transform=ax.transAxes, va="top", fontsize=8)


def _add_legend_entries(row: dict[str, Axes], colors: dict[str, str], points: pd.DataFrame) -> None:
    ax = next(iter(row.values()))
    for dataset in sorted(set(points["dataset"].astype(str))):
        ax.scatter([], [], color=colors[dataset],  # type: ignore
                   marker="o", label=dataset)
    for view in AXIS_VIEWS:
        if view.axis.value in set(points["axis"].astype(str)):
            ax.scatter([], [], color="black",  # type: ignore
                       marker=STUDY_MARKERS[view.axis.value],
                       label=f"Study: {view.slug.replace('_', ' ')}")
