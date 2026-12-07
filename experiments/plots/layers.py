"""Figure 8: why does the cost change? Nodes and build work in each layer.

Uses the main condition of each dataset, with both algorithms side by side
and a log y axis. The top row is how many nodes each layer holds, and the
bottom row is how many hops the construction spent in each layer. Layer 0
holds every node. In the classic HNSW the layers shrink quickly as they go
up. In the label-aware index every class keeps a representative in every
layer, so the upper layers stop shrinking when the classes are many. Only
measured values are drawn. Bars are means over seeds with a 95% interval
from 3 seeds on, and a faded bar means the layer exists in only some of the
seeds (the mean is over the seeds that have it).
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiments.plots.draw import (column_values, interval_errors,
                                    label_first_column)
from experiments.plots.layout import (ALGORITHM_COLORS, FADED_ALPHA,
                                      add_legend, panel_grid)
from experiments.plots.load import Results
from experiments.plots.summaries import summarize_seeds

_BAR_WIDTH = 0.38
_ROWS = (("nodes", "Nodes in the layer"),
         ("build_hops", "Build hops in the layer"))


def layer_sizes(results: Results) -> Figure:
    """Draw the nodes and the build hops of each layer, for both algorithms.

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
    layers = results.main_points("layers")
    summary = summarize_seeds(layers, ["dataset", "algorithm", "layer"],
                              [value for value, _ in _ROWS])
    totals = layers.groupby("dataset")["seed"].nunique()
    seeds_of = dict(zip(totals.index.astype(str),
                        totals.to_numpy(dtype=np.int64)))

    figure, panels = panel_grid(results.datasets, rows=len(_ROWS))
    for (value, label), row in zip(_ROWS, panels):
        for dataset, ax in row.items():
            own = summary[summary["dataset"] == dataset]
            _draw_layers(ax, own, value, algorithms, int(seeds_of[dataset]))
            label_first_column(ax, label)
    for ax in panels[-1].values():
        ax.set_xlabel("Layer (0 holds every node)")  # type: ignore
    figure.suptitle(  # type: ignore
        "Why does the cost change? Layers of the two indexes\n"
        "faded bars: the layer exists in only some seeds")
    add_legend(figure, columns=2)
    return figure


def _draw_layers(ax: Axes, rows: pd.DataFrame, value: str, algorithms: tuple[str, str], total_seeds: int) -> None:
    top = int(rows["layer"].max()) if not rows.empty else 0
    for number, (name, color) in enumerate(zip(algorithms, ALGORITHM_COLORS)):
        own = rows[rows["algorithm"] == name].sort_values("layer")
        shift = (number - 0.5) * _BAR_WIDTH
        bars = ax.bar(column_values(own, "layer") + shift,  # type: ignore
                      column_values(own, value), _BAR_WIDTH,
                      yerr=interval_errors(own, value), capsize=2,
                      color=color, label=name)
        partial = own["seeds"].to_numpy(dtype=np.int64) < total_seeds
        for patch, is_partial in zip(bars.patches, partial):
            if is_partial:
                patch.set_alpha(FADED_ALPHA)
    ax.set_yscale("log")  # type: ignore
    ax.set_xticks(range(top + 1))  # type: ignore
    ax.grid(False, axis="x")  # type: ignore
