"""X4a, number of classes: stratified subsets of iNaturalist that keep the shape of the class sizes.

All classes are covered by the main experiment, which this one is compared with.
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="classes_inaturalist",
    question="How does the effect change with the number of classes at constant mean class size?",
    hypotheses=("E4", "M3"),
    priority=4,
    conditions=(
        Condition("inaturalist", "stratified_classes", {"count": 100}),
        Condition("inaturalist", "stratified_classes", {"count": 1000}),
        Condition("inaturalist", "stratified_classes", {"count": 3000}),
    ),
    replicates={0.0: 5, 0.5: 5, 1.0: 5},
)
