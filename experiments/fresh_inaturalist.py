"""X8, new iNaturalist replicates: the low-budget effect on builds that played no part in finding it.

Replicates 10-19 were never used in round 1, so their insertion orders and
promotion draws are new. Tests C5 and C6 (PROTOCOL.md §9.2) run on the
alpha 1 against alpha 0 pairs; alpha 0.5 is estimated alongside.
"""

from src.protocol import Condition, Experiment

FRESH = range(10, 20)

EXPERIMENT = Experiment(
    name="fresh_inaturalist",
    question="Does the gain of rare classes at low search budget hold on new iNaturalist builds?",
    hypotheses=("E1", "E2", "C5", "C6"),
    priority=1,
    conditions=(Condition("inaturalist"),),
    replicates={0.0: FRESH, 0.5: FRESH, 1.0: FRESH},
)
