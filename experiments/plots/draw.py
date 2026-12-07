"""Drawing helpers shared by the figures.

Every function that takes ``rows`` expects the output of
``summaries.summarize_seeds``: the mean of a value under its own name, its
``<value>_low`` and ``<value>_high`` bounds and a ``seeds`` column. A
confidence interval is drawn only when it comes from at least
``MIN_SEEDS_FOR_INTERVAL`` seeds, because with fewer it carries no
information.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy import float64
from numpy.typing import NDArray

from experiments.plots.layout import (FADED_ALPHA, MIN_QUERIES,
                                      MIN_SEEDS_FOR_INTERVAL, AxisView)
from experiments.spec import Axis

FloatColumn = NDArray[float64]


def label_first_column(ax: Axes, text: str) -> None:
    """Set the y label only on the panels of the first column.

    Parameters
    ----------
    ax : Axes
        Panel created by ``panel_grid``.
    text : str
        Text of the y label.
    """
    spec = ax.get_subplotspec()
    if spec is not None and spec.is_first_col():
        ax.set_ylabel(text)  # type: ignore


def column_values(rows: pd.DataFrame, column: str) -> FloatColumn:
    """Return a column as a float array.

    Parameters
    ----------
    rows : pd.DataFrame
        Any table.
    column : str
        Name of the column.

    Returns
    -------
    FloatColumn
        Values of the column, missing ones as ``nan``.
    """
    return rows[column].to_numpy(dtype=float64)


def interval_errors(rows: pd.DataFrame, value: str) -> FloatColumn:
    """Return the distances from the mean to the ends of its interval.

    Parameters
    ----------
    rows : pd.DataFrame
        Rows of ``summarize_seeds``.
    value : str
        Name of the averaged column.

    Returns
    -------
    FloatColumn
        Array of shape ``(2, n_rows)`` for ``Axes.errorbar``. Rows with too
        few seeds, or without an interval, get zero.
    """
    mean = column_values(rows, value)
    below = mean - column_values(rows, f"{value}_low")
    above = column_values(rows, f"{value}_high") - mean
    enough = rows["seeds"].to_numpy(dtype=float64) >= MIN_SEEDS_FOR_INTERVAL
    errors = np.stack([np.where(enough, below, 0.0),
                       np.where(enough, above, 0.0)])
    return np.clip(np.nan_to_num(errors), 0.0, None)


def draw_trend(ax: Axes, rows: pd.DataFrame, x: str, y: str, color: str, label: str, style: str = "-", queries: str | None = None) -> None:
    """Draw a mean line with its confidence band.

    Parameters
    ----------
    ax : Axes
        Panel to draw on.
    rows : pd.DataFrame
        Rows of ``summarize_seeds``, one per point of the line.
    x : str
        Column of the x positions.
    y : str
        Averaged column to draw.
    color : str
        Color of the line and of the band.
    label : str
        Legend text.
    style : str, default "-"
        Matplotlib line style.
    queries : str | None, default None
        Column with the number of queries behind each point. Points with
        fewer than ``MIN_QUERIES`` are drawn faded.
    """
    rows = rows.sort_values(x)
    if rows.empty:
        return
    positions = column_values(rows, x)
    means = column_values(rows, y)
    ax.plot(positions, means, style, color=color, label=label)  # type: ignore
    weak = (np.zeros(len(rows), dtype=bool) if queries is None
            else column_values(rows, queries) < MIN_QUERIES)
    for position, mean, is_weak in zip(positions, means, weak):
        ax.plot([position], [mean], "o", markersize=4, color=color,  # type: ignore
                alpha=FADED_ALPHA if is_weak else 1.0)
    if rows["seeds"].min() >= MIN_SEEDS_FOR_INTERVAL:
        ax.fill_between(positions, column_values(rows, f"{y}_low"),  # type: ignore
                        column_values(rows, f"{y}_high"),
                        color=color, alpha=0.15, linewidth=0)


def set_regime_axis(ax: Axes, view: AxisView, values: Sequence[float], max_neighbors: int) -> None:
    """Set up the log x axis of a figure that follows one axis of the studies.

    Parameters
    ----------
    ax : Axes
        Panel to configure.
    view : AxisView
        What the x axis shows.
    values : Sequence[float]
        Measured x positions, each one gets a tick.
    max_neighbors : int
        ``M`` of the index. In base size studies a dotted line marks it,
        because the mean class size is compared to it.
    """
    ticks = sorted({float(value) for value in values if np.isfinite(value)})
    ax.set_xscale("log")  # type: ignore
    if ticks:
        ax.set_xticks(  # type: ignore
            ticks, [f"{value:.0f}" for value in ticks]
        )
    ax.minorticks_off()
    ax.set_xlabel(view.label)  # type: ignore
    ax.axhline(0.0, color="gray", linewidth=0.8)  # type: ignore
    if view.axis is Axis.BASE_SIZE:
        ax.axvline(max_neighbors, color="gray", linestyle=":",  # type: ignore
                   label="M (max neighbors)")
