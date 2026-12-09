"""X4a, number of classes: stratified subsets of iNaturalist that keep the shape of the class sizes.

All classes are covered by the main experiment, which this one is compared with.
Round 1 declared 100, 1,000 and 3,000 classes with 5 replicates; round 2
(PROTOCOL.md §11) adds 30 and 300 classes and extends every count to 10
replicates. Replicates 0-4 of round 1 are reused unchanged.
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="classes_inaturalist",
    question="How does the effect change with the number of classes at constant mean class size?",
    hypotheses=("E4", "M3"),
    priority=4,
    conditions=tuple(Condition("inaturalist", "stratified_classes", {"count": count})
                     for count in (30, 100, 300, 1000, 3000)),
    replicates={0.0: 10, 0.5: 10, 1.0: 10},
)
