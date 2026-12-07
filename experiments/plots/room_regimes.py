"""Figure 2: how the room to improve changes with the regime of the data.

One figure per axis the studies vary: number of classes, imbalance and mean
class size (the base size study). Everything is the classic HNSW at the
general ef. Colored lines are exact search minus HNSW for each class group,
the room the index could still recover. The dashed black line is the score of
frequent classes minus that of rare classes, which mixes what comes from the
data with what comes from the index. Points built from fewer than
``MIN_QUERIES`` queries are drawn faded.
"""

import pandas as pd
from matplotlib.figure import Figure

from experiments.plots.draw import (draw_trend, label_first_column,
                                    set_regime_axis)
from experiments.plots.layout import (GENERAL_EF, GROUP_COLORS, GROUP_NAMES,
                                      GROUPS, HEADLINE_KEYS, AxisView,
                                      add_legend, measure_label, panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import (POINT_KEYS, frequency_gap,
                                         gap_to_exact, headline,
                                         summarize_seeds)

_DATA_GAP_LABEL = "HNSW: frequent − rare classes"


def room_by_regime(results: Results, view: AxisView) -> Figure | None:
    """Draw the gaps of the classic HNSW against what one axis varies.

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
    curves = headline(results.study_points("curves", view.axis))
    if curves.empty:
        return None
    baseline = results.algorithms[0]
    gaps = gap_to_exact(curves, results.tables["reference"], baseline)
    point = [*POINT_KEYS, "measure", "k"]
    index_gap = summarize_seeds(gaps[gaps["group"].isin(GROUPS)],
                                [*point, "group"], ["gap_pp", view.column])
    data_gap = summarize_seeds(frequency_gap(curves, baseline, [view.column]),
                               point, ["gap_pp", view.column])
    datasets = [name for name in results.datasets
                if name in set(curves["dataset"])]

    figure, panels = panel_grid(datasets, rows=len(HEADLINE_KEYS))
    for (measure, k), row in zip(HEADLINE_KEYS, panels):
        for dataset, ax in row.items():
            own = _select(index_gap, dataset, measure, k)
            for group in GROUPS:
                draw_trend(ax, own[own["group"] == group], view.column,
                           "gap_pp", GROUP_COLORS[group],
                           f"{GROUP_NAMES[group]}: exact − HNSW",
                           queries="queries_total")
            draw_trend(ax, _select(data_gap, dataset, measure, k), view.column,
                       "gap_pp", "black", _DATA_GAP_LABEL, "--",
                       queries="queries_total")
            set_regime_axis(ax, view, own[view.column].tolist(),
                            results.neighbors_of(dataset))
            label_first_column(ax, f"{measure_label(measure, k)} gap (pp)")
    figure.suptitle(  # type: ignore
        f"How the room to improve changes with the {view.label.lower()}\n"
        f"classic HNSW at ef = {GENERAL_EF}; faded points have few queries")
    add_legend(figure, columns=2)
    return figure


def _select(table: pd.DataFrame, dataset: str, measure: str, k: int) -> pd.DataFrame:
    return table[(table["dataset"] == dataset) & (table["measure"] == measure)
                 & (table["k"] == k)]
