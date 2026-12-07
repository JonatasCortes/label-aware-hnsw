"""Fixed look and fixed decisions of every figure.

Everything that must not depend on the results lives here: the measures that
headline the regime figures, the candidate list size of the general
comparisons, the colors and the minimum amount of evidence. The article can
state that none of it was tuned after seeing the data.

Colors follow the Okabe-Ito palette, which stays distinguishable under the
common forms of color blindness.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.evaluation.scores import ClassGroup, Measure

from experiments.spec import RESULTS_ROOT, Axis

FIGURES_FOLDER = RESULTS_ROOT / "figures"
GENERAL_EF = 10
MIN_QUERIES = 30
MIN_SEEDS_FOR_INTERVAL = 3
RESAMPLES = 10_000
FADED_ALPHA = 0.35

OVERALL = "overall"
GROUPS = (ClassGroup.FEW.value, ClassGroup.MEDIUM.value, ClassGroup.MANY.value)
SELECTIONS = (OVERALL, *GROUPS)
GROUP_NAMES = {OVERALL: "All classes",
               ClassGroup.FEW.value: "Rare classes",
               ClassGroup.MEDIUM.value: "Medium classes",
               ClassGroup.MANY.value: "Frequent classes"}
GROUP_COLORS = {OVERALL: "#000000",
                ClassGroup.FEW.value: "#E69F00",
                ClassGroup.MEDIUM.value: "#56B4E9",
                ClassGroup.MANY.value: "#009E73"}

ALGORITHM_COLORS = ("#0072B2", "#D55E00")
COST_COLOR = "#CC79A7"
DATASET_PALETTE = ("#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442",
                   "#000000")
STUDY_MARKERS = {Axis.CLASSES.value: "o",
                 Axis.IMBALANCE.value: "s",
                 Axis.BASE_SIZE.value: "^"}

MEASURE_NAMES = {Measure.RECALL.name: "Recall",
                 Measure.PURITY.name: "Purity",
                 Measure.VOTE_ACCURACY.name: "Vote accuracy"}
HEADLINE_KEYS = ((Measure.RECALL.name, 10), (Measure.PURITY.name, 10),
                 (Measure.VOTE_ACCURACY.name, 1))


@dataclass(frozen=True)
class AxisView:
    """How the studies of one axis are drawn.

    Attributes
    ----------
    axis : Axis
        What the studies vary.
    column : str
        Column of the tables that goes on the x axis.
    label : str
        Text of the x axis.
    slug : str
        Short name used in file names.
    """

    axis: Axis
    column: str
    label: str
    slug: str


AXIS_VIEWS = (
    AxisView(Axis.CLASSES, "classes", "Number of classes", "classes"),
    AxisView(Axis.IMBALANCE, "imbalance",
             "Imbalance (largest / smallest class)", "imbalance"),
    AxisView(Axis.BASE_SIZE, "mean_class_size", "Mean vectors per class",
             "base_size"),
)

_MAX_COLUMNS = 3
_PANEL_WIDTH = 3.6
_PANEL_HEIGHT = 2.8
_MIN_WIDTH = 7.0
_MARGIN_HEIGHT = 1.1
_DPI = 200
_STYLE: dict[str, Any] = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
}


def apply_style() -> None:
    """Set the style of every figure created afterwards."""
    matplotlib.rcParams.update(_STYLE)  # type: ignore


def measure_label(measure: str, k: int) -> str:
    """Return the name of a measure at ``k``, such as ``Purity@10``.

    Parameters
    ----------
    measure : str
        Value of the ``measure`` column, a name of ``Measure``.
    k : int
        Number of neighbors read.

    Returns
    -------
    str
        Text for axes and titles.
    """
    return f"{MEASURE_NAMES[measure]}@{k}"


def dataset_colors(datasets: Sequence[str]) -> dict[str, str]:
    """Give each dataset its own color, in the order they are listed.

    Parameters
    ----------
    datasets : Sequence[str]
        Dataset names.

    Returns
    -------
    dict[str, str]
        Color of each dataset. Colors repeat only after the palette ends.
    """
    return {name: DATASET_PALETTE[position % len(DATASET_PALETTE)]
            for position, name in enumerate(datasets)}


def panel_grid(datasets: Sequence[str], rows: int = 1, share_y: bool = True) -> tuple[Figure, list[dict[str, Axes]]]:
    """Create one panel per dataset in each logical row, wrapping when many.

    The size of the figure follows the number of datasets and of rows, so
    adding a dataset needs no change in any figure.

    Parameters
    ----------
    datasets : Sequence[str]
        Datasets, one panel each in every logical row.
    rows : int, default 1
        Logical rows, such as one per measure.
    share_y : bool, default True
        Whether the panels of a logical row share the y axis, which makes
        datasets comparable.

    Returns
    -------
    tuple[Figure, list[dict[str, Axes]]]
        The figure and, for each logical row, the panel of each dataset.
    """
    columns = min(len(datasets), _MAX_COLUMNS)
    blocks = math.ceil(len(datasets) / columns)
    size = (max(_PANEL_WIDTH * columns, _MIN_WIDTH),
            _PANEL_HEIGHT * rows * blocks + _MARGIN_HEIGHT)
    figure = Figure(figsize=size, layout="constrained")
    grid = figure.add_gridspec(rows * blocks, columns)  # type: ignore
    panels: list[dict[str, Axes]] = []
    for row in range(rows):
        axes: dict[str, Axes] = {}
        first: Axes | None = None
        for position, dataset in enumerate(datasets):
            block, column = divmod(position, columns)
            ax = figure.add_subplot(grid[block * rows + row, column],
                                    sharey=first if share_y else None)
            first = ax if first is None else first
            ax.set_title(dataset)  # type: ignore
            axes[dataset] = ax
        panels.append(axes)
    return figure, panels


def add_legend(figure: Figure, columns: int = 4) -> None:
    """Add one legend below the panels, with each label once.

    Parameters
    ----------
    figure : Figure
        Figure whose panels are searched for labeled artists.
    columns : int, default 4
        Columns of the legend.
    """
    entries: dict[str, Artist] = {}
    for ax in figure.axes:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            entries.setdefault(label, handle)
    if entries:
        figure.legend(list(entries.values()), list(entries),  # type: ignore
                      loc="outside lower center", ncols=columns)


def save_figure(figure: Figure, name: str, folder: Path = FIGURES_FOLDER) -> Path:
    """Save a figure as PNG.

    Parameters
    ----------
    figure : Figure
        Figure to save.
    name : str
        File name without extension.
    folder : Path, default FIGURES_FOLDER
        Destination folder, created if needed.

    Returns
    -------
    Path
        The file written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    figure.savefig(path, dpi=_DPI)  # type: ignore
    return path
