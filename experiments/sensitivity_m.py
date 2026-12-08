"""X6, sensitivity to M: the main contrast with 8 and 32 links per node; M = 16 is the main experiment.

Droppable: if it is cut, efficacy conclusions are stated for M = 16 only
(PLANNING.md §5.6); the order of execution puts it last.
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="sensitivity_m",
    question="Is the effect specific to M = 16?",
    hypotheses=("E4",),
    priority=6,
    conditions=(Condition("inaturalist"),),
    replicates={0.0: 3, 1.0: 3},
    max_neighbors=(8, 32),
    droppable=True,
)
