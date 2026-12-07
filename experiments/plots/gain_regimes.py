"""Figure 4: in which regime does the label-aware index help, and at what cost?

One figure per axis the studies vary: number of classes, imbalance and mean
class size (the base size study). Each of the first three rows is the gain of
the label-aware index over the classic HNSW at the general ef, for one
headline measure and each class group. Above zero the label-aware index is
better. The last row is the extra distance computations per query at the same
ef, so a gain is never read without its price. Points built from fewer than
``MIN_QUERIES`` queries are drawn faded.
"""

from matplotlib.figure import Figure

from experiments.plots.draw import (draw_trend, label_first_column,
                                    set_regime_axis)
from experiments.plots.layout import (COST_COLOR, GENERAL_EF, GROUP_COLORS,
                                      GROUP_NAMES, HEADLINE_KEYS, SELECTIONS,
                                      AxisView, add_legend, measure_label,
                                      panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import (POINT_KEYS, compare_at_ef,
                                         cost_per_run, headline,
                                         summarize_seeds)

_COST_LABEL = "Extra distance computations"


def gain_by_regime(results: Results, view: AxisView) -> Figure | None:
    """Draw the gain and the extra cost against what one axis varies.

    Parameters
    ----------
    results : Results
        Tables of every dataset.
    view : AxisView
        The axis of the studies, which gives the x column and its label.

    Returns
    -------
    Figure | None
        The figure, or ``None`` when no dataset has a study of that axis.
    """
    curves = results.study_points("curves", view.axis)
    if curves.empty:
        return None
    paired = compare_at_ef(curves, results.algorithms)
    gains = summarize_seeds(headline(paired),
                            [*POINT_KEYS, "measure", "k", "group"],
                            ["gain_pp", view.column])
    cost = summarize_seeds(cost_per_run(paired, [view.column]), POINT_KEYS,
                           ["extra_cost_pct", view.column])
    datasets = [name for name in results.datasets
                if name in set(curves["dataset"])]

    figure, panels = panel_grid(datasets, rows=len(HEADLINE_KEYS) + 1)
    for (measure, k), row in zip(HEADLINE_KEYS, panels):
        for dataset, ax in row.items():
            own = gains[(gains["dataset"] == dataset)
                        & (gains["measure"] == measure) & (gains["k"] == k)]
            for group in SELECTIONS:
                draw_trend(ax, own[own["group"] == group], view.column,
                           "gain_pp", GROUP_COLORS[group], GROUP_NAMES[group],
                           queries="queries_total")
            set_regime_axis(ax, view, own[view.column].tolist(),
                            results.neighbors_of(dataset))
            label_first_column(ax, f"{measure_label(measure, k)} gain (pp)")
    for dataset, ax in panels[-1].items():
        own = cost[cost["dataset"] == dataset]
        draw_trend(ax, own, view.column, "extra_cost_pct", COST_COLOR,
                   _COST_LABEL)
        set_regime_axis(ax, view, own[view.column].tolist(),
                        results.neighbors_of(dataset))
        label_first_column(ax, "Extra cost (%)")
    figure.suptitle(  # type: ignore
        f"Label-aware minus classic HNSW at ef = {GENERAL_EF}, "
        f"by {view.label.lower()}\n"
        "above zero: better quality (top rows), more computation (bottom row); "
        "faded points have few queries")
    add_legend(figure, columns=3)
    return figure
