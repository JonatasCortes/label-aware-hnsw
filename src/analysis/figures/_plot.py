"""Shared figure style and helpers: palette, panels, faded thin data, means with intervals over replicates.

Colours follow the job they do. ``alpha`` is ordinal, so its values take
steps of one blue ramp, with ``alpha = 0`` (HNSW, the reference) in neutral
grey; the controls are grey and black dashed lines; differences use a
blue (gain) to red (loss) diverging map with a grey midpoint; unordered
categories (insertion orders, aggregates) take the first categorical hues
in a fixed order. Values computed from fewer than 30 queries in a build are
drawn faded (PLANNING.md §7.4).
"""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import LogFormatterSciNotation, MaxNLocator, NullFormatter  # noqa: E402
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
GRID = "#e6e6e6"
REFERENCE = "#8c8c8c"
CATEGORICAL = ("#257de0", "#f47230", "#00b894")
_ALPHA_STEPS = {0.25: "#84b9f3", 0.5: "#338ced", 0.75: "#1b64be", 1.0: "#0e3d7e"}
DIVERGING = LinearSegmentedColormap.from_list("loss_gain", ["#ec4647", "#efefef", "#257de0"])
FADED = 0.3
CONTROLS = {"no_hierarchy": ("no hierarchy", REFERENCE, ":"), "best_entry": ("best entry", TEXT, "--")}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT, "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "lines.markersize": 4, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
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


def save(figure: Figure, context: Context, name: str, title: str) -> list[Path]:
    """Title the figure, write it in the configured format, and close it."""
    figure.suptitle(title, color=TEXT, fontsize=10, x=0.01, ha="left")
    figure.tight_layout()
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
    names = {"inaturalist": "iNaturalist", "cifar100": "CIFAR-100-LT", "synthetic": "synthetic"}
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


def log_scale(axes: Axes, x: bool = True, y: bool = False) -> None:
    """Logarithmic axes with labels only at powers of ten."""
    if x:
        axes.set_xscale("log")
    if y:
        axes.set_yscale("log")
    for wanted, axis in ((x, axes.xaxis), (y, axes.yaxis)):
        if wanted:
            axis.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=True))
            axis.set_minor_formatter(NullFormatter())


def integer_axis(axes: Axes) -> None:
    """Only whole numbers on the x axis (layers)."""
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))


def categorical_axis(axes: Axes, names: list[str], label: str) -> None:
    """Label an axis of categories."""
    axes.set_xticks(range(len(names)), names, rotation=30, ha="right")
    axes.set_xlabel(label)
