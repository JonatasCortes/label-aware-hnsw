"""X5a, insertion order on the policy alone: layers drawn from the iNaturalist labels without building a graph.

Also the reference distribution of promotion for M1.
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="order_policy",
    question="How much does each insertion order distort promotion and layer sizes?",
    hypotheses=("M1", "M4"),
    priority=1,
    conditions=(Condition("inaturalist"),),
    replicates={0.0: 10, 0.25: 10, 0.5: 10, 0.75: 10, 1.0: 10},
    kind="simulation",
    max_neighbors=(8, 16, 32),
    orders=("random", "rare_last", "class_blocks"),
    measurements=(),
)
