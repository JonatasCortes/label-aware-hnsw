"""X7, Places-LT policy alone: the layers of ``main_places_lt`` drawn without building a graph.

Each simulation shares its streams with one build of ``main_places_lt``, so
both must draw the same layers (manipulation check M1).
"""

from src.protocol import Condition, Experiment

EXPERIMENT = Experiment(
    name="policy_places_lt",
    question="Does the policy promote as specified on Places-LT, and do the builds match it?",
    hypotheses=("M1",),
    priority=1,
    conditions=(Condition("places_lt"),),
    replicates={0.0: 10, 0.25: 10, 0.5: 10, 0.75: 10, 1.0: 10},
    kind="simulation",
    measurements=(),
)
