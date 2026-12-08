"""X4b, base size: searches after inserting 10% and 30% of the base, on builds of the main experiment.

These builds are the alpha 0 and 1 builds of replicates 0-4 of
``main_inaturalist``; the execution runs each index once and adds these
measurements to it, so this experiment adds no build.
"""

from src.protocol import Condition, Experiment, Measurement
from src.protocol.constants import PREFIX_EF_GRID

EXPERIMENT = Experiment(
    name="base_size_inaturalist",
    question="At a fixed number of classes, how does the effect change with the number of vectors?",
    hypotheses=("E4", "M3"),
    priority=4,
    conditions=(Condition("inaturalist"),),
    replicates={0.0: 5, 1.0: 5},
    measurements=(
        Measurement(0.1, PREFIX_EF_GRID, controls=False),
        Measurement(0.3, PREFIX_EF_GRID, controls=False),
    ),
)
