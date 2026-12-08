"""X5b, insertion order on the full index: rare classes last and class blocks.

Random order is covered by the main experiment. If time runs short, the plan
(§5.8) allows replacing the condition by a stratified subset of 2,000 classes.
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="order_index",
    question="Does the distortion caused by the order change build cost, search cost and quality?",
    hypotheses=("M4", "E5"),
    priority=5,
    conditions=(Condition("inaturalist"),),
    replicates={0.0: 3, 1.0: 3},
    orders=("rare_last", "class_blocks"),
)
