"""``python -m experiments.plots`` draws every figure from the results folder.

Nothing is read from the command line. The figures are PNG files in
``results/figures``, from the tables written by ``python -m experiments``.
A figure that fails is reported with its traceback and the others are still
drawn. A figure whose study no dataset has is skipped with a message.
"""

import logging
import sys
from collections.abc import Callable
from functools import partial

from matplotlib.figure import Figure

from experiments.plots.class_size import gain_by_class_size
from experiments.plots.cost import cost_and_equal_cost
from experiments.plots.gain import gain_by_group
from experiments.plots.gain_regimes import gain_by_regime
from experiments.plots.layers import layer_sizes
from experiments.plots.layout import AXIS_VIEWS, apply_style, save_figure
from experiments.plots.load import Results, load_results
from experiments.plots.room import room_to_improve
from experiments.plots.room_regimes import room_by_regime
from experiments.plots.room_vs_gain import room_vs_gain

logger = logging.getLogger(__name__)

FIGURES: dict[str, Callable[[Results], Figure | None]] = {
    "1_room_to_improve": room_to_improve,
    **{f"2_room_by_{view.slug}": partial(room_by_regime, view=view)
       for view in AXIS_VIEWS},
    "3_gain_by_group": gain_by_group,
    **{f"4_gain_by_{view.slug}": partial(gain_by_regime, view=view)
       for view in AXIS_VIEWS},
    "5_room_vs_gain": room_vs_gain,
    "6_gain_by_class_size": gain_by_class_size,
    "7_cost_and_equal_cost": cost_and_equal_cost,
    "8_layers": layer_sizes,
}


def main() -> int:
    """Draw every figure and return the number of figures that failed."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    apply_style()
    results = load_results()
    failures: list[str] = []
    for name, draw in FIGURES.items():
        try:
            figure = draw(results)
        except Exception:
            logger.exception("figure %s failed", name)
            failures.append(name)
            continue
        if figure is None:
            logger.info("skipped %s: no dataset has the study it needs", name)
            continue
        logger.info("wrote %s", save_figure(figure, name))
    if failures:
        logger.error("%d figure(s) failed: %s", len(failures),
                     ", ".join(failures))
    return len(failures)


if __name__ == "__main__":
    sys.exit(main())
