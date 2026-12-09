"""X6, sensitivity to M: the main contrast with 8 and 32 links per node; M = 16 is the main experiment.

Droppable: if it is cut, efficacy conclusions are stated for M = 16 only
(docs/PROTOCOL.md §5); the order of execution puts it last.

Round 1 ran 3 replicates; round 2 extends them to 10 (PROTOCOL.md §11).
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="sensitivity_m",
    question="Is the effect specific to M = 16?",
    hypotheses=("E4",),
    priority=6,
    conditions=(Condition("inaturalist"),),
    replicates={0.0: 10, 1.0: 10},
    max_neighbors=(8, 32),
    droppable=True,
)
