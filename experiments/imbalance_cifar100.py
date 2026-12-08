"""X2, imbalance: CIFAR-100-LT at three imbalance ratios with the same base size; ratio 1 is the placebo."""

from src.protocol import Condition, Experiment
from src.protocol.constants import MATCHED_BASE_SIZE

EXPERIMENT = Experiment(
    name="imbalance_cifar100",
    question="Does the effect require imbalance and grow with it?",
    hypotheses=("E3", "E1", "E2"),
    priority=2,
    conditions=(
        Condition("cifar100", "matched_long_tail", {"ratio": 1, "total": MATCHED_BASE_SIZE}),
        Condition("cifar100", "matched_long_tail", {"ratio": 10, "total": MATCHED_BASE_SIZE}),
        Condition("cifar100", "matched_long_tail", {"ratio": 100, "total": MATCHED_BASE_SIZE}),
    ),
    replicates={0.0: 10, 0.25: 10, 0.5: 10, 0.75: 10, 1.0: 10},
    pilot=(0.0,),
)
