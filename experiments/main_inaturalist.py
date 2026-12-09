"""X1, main experiment: the policy on realistic data, with the confirmatory tests (docs/PROTOCOL.md §5 and §9.1)."""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="main_inaturalist",
    question="Does the policy work as specified, and does it help rare classes at equal cost on realistic data?",
    hypotheses=("M1", "M2", "M3", "M5", "M6", "E0", "E1",
                "E2", "E5", "C1", "C2", "C3", "C4"),
    priority=1,
    conditions=(Condition("inaturalist"),),
    replicates={0.0: 10, 0.25: 5, 0.5: 5, 0.75: 5, 1.0: 10},
    pilot=(0.0, 1.0),
)
