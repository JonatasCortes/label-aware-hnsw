"""Shared figure style and helpers: palette, panels, faded thin data, means with intervals over replicates.

Each colour has one meaning in every figure. ``alpha`` is ordinal, so its
values take steps of one blue ramp, with ``alpha = 0`` (HNSW, the reference)
in neutral grey; class-size groups, also ordinal, take steps of one orange
ramp; the two groups of queries (rare classes counted per class, all queries
counted per vector) are aqua and violet; the two kinds of true neighbour (of
the query's class, of other classes) are green and grey; the insertion orders
are grey (random, the reference), yellow and magenta; the controls are grey
and black dashed lines; differences use a blue (gain) to red (loss) diverging
map with a grey midpoint. Values computed from fewer than 30 queries in a
build are drawn faded.

Figures carry no title or caption: the text that cites them introduces them,
so they can be reordered freely. Legends sit outside the plotting area so
they never hide data; logarithmic axes are labelled with plain numbers (1, 2,
5, 10, 20, ...) or, where the range spans powers of ten, with the powers.
"""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter  # noqa: E402
from numpy import float64  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from src.analysis.aggregation import range_names  # noqa: E402
from src.analysis.analyses import Context  # noqa: E402
from src.analysis.statistics import paired  # noqa: E402
from src.analysis.tables import Table  # noqa: E402
from src.protocol import Condition  # noqa: E402
from src.protocol.constants import FADED_BELOW_QUERIES  # noqa: E402

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
TICKS = "#404040"
GRID = "#e6e6e6"
REFERENCE = "#8c8c8c"
RARE = "#00a888"
ALL_QUERIES = "#6a4ce2"
OWN_CLASS = "#008a17"
OTHER_CLASS = REFERENCE
ORDER_COLOURS = {"random": TEXT_SECONDARY, "rare_last": "#f2a600", "class_blocks": "#e24d8b"}
_ALPHA_STEPS = {0.25: "#84b9f3", 0.5: "#338ced", 0.75: "#1b64be", 1.0: "#0e3d7e"}
SIZE_STEPS = ("#f29052", "#e0641f", "#a9480f", "#6b2c07")
DIVERGING = LinearSegmentedColormap.from_list("loss_gain", ["#ec4647", "#efefef", "#257de0"])
FADED = 0.3
CONTROLS = {"no_hierarchy": ("no hierarchy", REFERENCE, ":"), "best_entry": ("best entry", TEXT, "--")}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5,
    "legend.title_fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": TICKS, "axes.labelcolor": TEXT, "xtick.color": TICKS, "ytick.color": TICKS,
    "legend.labelcolor": TEXT, "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "lines.markersize": 4, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})


def alpha_color(alpha: float) -> str:
    """Colour of an ``alpha`` value: grey for 0, darker blue for stronger adjustment."""
    if alpha == 0.0:
        return TEXT_SECONDARY
    return _ALPHA_STEPS.get(alpha, _ALPHA_STEPS[1.0])


def alpha_label(alpha: float) -> str:
    """Legend label of an ``alpha`` value."""
    return "α = 0 (HNSW)" if alpha == 0.0 else f"α = {alpha:g}"


def panels(rows: int, columns: int, width: float = 3.0, height: float = 2.4) -> tuple[Figure, list[list[Axes]]]:
    """A figure with a grid of panels, returned as rows of axes."""
    figure, grid = plt.subplots(rows, columns, figsize=(width * columns, height * rows), squeeze=False)
    axes: list[list[Axes]] = [[grid[row][column] for column in range(columns)] for row in range(rows)]
    return figure, axes


def save(figure: Figure, context: Context, name: str) -> list[Path]:
    """Write the figure in the configured format and close it."""
    path = context.output("figures", name, context.settings.image_format)
    figure.savefig(path)
    plt.close(figure)
    return [path]


def mean_interval(values: Iterable[float]) -> tuple[float, float, float]:
    """Mean over replicates and its 95% t interval (the mean twice when there is one value)."""
    summary = paired(np.fromiter(values, dtype=float64))
    if summary.count < 2:
        return summary.mean, summary.mean, summary.mean
    return summary.mean, summary.low, summary.high


def over_replicates(table: Table, by: tuple[str, ...], column: str) -> dict[tuple[Any, ...], tuple[float, float, float, float]]:
    """Mean, interval and the smallest query count of a column for each group of rows (one row per replicate)."""
    result: dict[tuple[Any, ...], tuple[float, float, float, float]] = {}
    for key, rows in table.split(*by).items():
        mean, low, high = mean_interval(rows[column])
        queries = float(rows["queries"].min()) if "queries" in rows.columns else float("inf")
        result[key] = (mean, low, high, queries)
    return result


def populated(table: Table) -> Table:
    """Rows computed from at least one query."""
    return table.rows(table["queries"] > 0)


def short_label(condition: Condition) -> str:
    """A short name for a condition in panel titles: the dataset and the parameter that varies."""
    names = {"inaturalist": "iNaturalist", "places_lt": "Places-LT", "cifar100": "CIFAR-100-LT",
             "synthetic": "synthetic"}
    name = names.get(condition.dataset, condition.dataset)
    details: list[str] = []
    if "spread" in condition.dataset_params:
        details.append(f"σ = {condition.dataset_params['spread']:g}")
    if "ratio" in condition.transform_params:
        details.append(f"ratio {condition.transform_params['ratio']:g}")
    if "count" in condition.transform_params:
        details.append(f"{condition.transform_params['count']:g} classes")
    return ", ".join([name, *details])


def range_positions(groups: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    """The size ranges present, in size order, and the x position of each."""
    present = set(groups)
    ordered = [name for name in range_names() if name in present]
    return ordered, {name: position for position, name in enumerate(ordered)}


def errorbar(axes: Axes, x: NDArray[Any] | Sequence[float], points: list[tuple[float, float, float, float]], color: str,
             label: str, offset: float = 0.0, line: bool = True) -> None:
    """Means with interval bars; points from fewer than 30 queries are faded."""
    xs = np.asarray(x, dtype=float64) + offset
    means = np.array([point[0] for point in points])
    if line:
        axes.plot(xs, means, color=color, label=label, zorder=2)
    else:
        axes.plot([], [], color=color, marker="o", linestyle="none", label=label)
    for position, (mean, low, high, queries) in zip(xs, points, strict=True):
        shade = FADED if queries < FADED_BELOW_QUERIES else 1.0
        axes.plot([position, position], [low, high], color=color, alpha=shade, linewidth=1.0, zorder=2)
        axes.plot(position, mean, marker="o", color=color, alpha=shade, zorder=3,
                  markeredgecolor="white", markeredgewidth=0.8)


def plain_number(value: float, percent: bool = False) -> str:
    """A tick label without powers of ten: 0.5, 2, 1,000, or 0.5% and 20% for fractions."""
    if percent:
        value *= 100
    text = f"{value:,.0f}" if value >= 1 else f"{value:.3g}"
    return text + ("%" if percent else "")


def log_scale(axes: Axes, x: bool = True, y: bool = False, percent_y: bool = False, powers: bool = False) -> None:
    """Logarithmic axes labelled in plain numbers, as densely as the range allows.

    Call after plotting: ticks sit at 1, 2, 3, 5 and 7 times each power of ten
    within one power of ten, at 1, 2 and 5 over a short range, at 1 and 3 over
    a few powers of ten, at powers of ten beyond that. With ``powers``, the x
    axis is labelled 10⁰, 10¹, 10², ... with unlabelled minor ticks between.
    """
    limits = axes.dataLim
    for wanted, axis, percent, (low, high) in (
            (x, axes.xaxis, False, (float(limits.x0), float(limits.x1))),
            (y, axes.yaxis, percent_y, (float(limits.y0), float(limits.y1)))):
        if not wanted:
            continue
        if axis is axes.xaxis:
            axes.set_xscale("log")
        else:
            axes.set_yscale("log")
        if powers and axis is axes.xaxis:
            axis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            axis.set_major_formatter(FuncFormatter(_power_label))
            axis.set_minor_locator(LogLocator(base=10, subs=tuple(float(step) for step in range(2, 10))))
            axis.set_minor_formatter(NullFormatter())
            continue
        decades = math.log10(high / low) if low > 0 and high > low else 1.0
        subs = ((1.0, 2.0, 3.0, 5.0, 7.0) if decades <= 1.0 else (1.0, 2.0, 5.0) if decades <= 1.5
                else (1.0, 3.0) if decades <= 3.5 else (1.0,))
        axis.set_major_locator(LogLocator(base=10, subs=subs))
        axis.set_major_formatter(FuncFormatter(_plain_formatter(percent)))
        axis.set_minor_formatter(NullFormatter())


def percent_axis(axes: Axes, signed: bool = False) -> None:
    """Label the y axis of fractions as percentages (with a sign for changes)."""
    form = "{:+.0f}%" if signed else "{:.0f}%"

    def label(value: float, _: object) -> str:
        return form.format(value * 100)

    axes.yaxis.set_major_formatter(FuncFormatter(label))


def _power_label(value: float, _: object) -> str:
    return f"$10^{{{round(math.log10(value))}}}$" if value > 0 else ""


def _plain_formatter(percent: bool) -> Callable[[float, object], str]:
    def label(value: float, _: object) -> str:
        return plain_number(value, percent)

    return label


def legend_outside(axes: Axes, title: str | None = None, handles: Sequence[Any] | None = None) -> None:
    """The legend of a panel, placed to its right, outside the plotting area, so it never hides data."""
    if handles is None:
        found, labels = axes.get_legend_handles_labels()
        if not found:
            return
        axes.legend(found, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                    title=title, alignment="left")
        return
    axes.legend(handles=list(handles), loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                title=title, alignment="left")


def swatch(color: str, label: str) -> Patch:
    """A legend entry for a filled mark (bar, stacked segment)."""
    return Patch(facecolor=color, edgecolor="none", label=label)


def note(axes: Axes, text: str) -> None:
    """A short explanation in the corner of a panel, outside the data area (below the x axis label)."""
    axes.annotate(text, xy=(0.0, 0.0), xycoords="axes fraction", xytext=(0, -38), textcoords="offset points",
                  ha="left", va="top", fontsize=8, color=TICKS)


def integer_axis(axes: Axes) -> None:
    """Only whole numbers on the x axis (layers)."""
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))


def categorical_axis(axes: Axes, names: list[str], label: str) -> None:
    """Label an axis of categories."""
    axes.set_xticks(range(len(names)), names, rotation=30, ha="right")
    axes.set_xlabel(label)
