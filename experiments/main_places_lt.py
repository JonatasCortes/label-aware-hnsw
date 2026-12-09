"""X7, Places-LT: the main experiment on a second long-tailed dataset.

Tests C7 and C8 (PROTOCOL.md §9.2) run on the alpha 1 against alpha 0 pairs;
C1 to C4 are repeated here as estimates. ``policy_places_lt`` draws the
same layers without building, for the manipulation check M1.
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="main_places_lt",
    question="Does the gain of rare classes at low search budget hold on another long-tailed dataset?",
    hypotheses=("M1", "M2", "M5", "E0", "E1", "E2", "E5", "C7", "C8"),
    priority=1,
    conditions=(Condition("places_lt"),),
    replicates={0.0: 10, 0.25: 10, 0.5: 10, 0.75: 10, 1.0: 10},
)
