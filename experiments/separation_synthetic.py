"""X3, separation: synthetic Gaussian classes, well separated and mixed, with the CIFAR-100-LT ratio-100 profile.

The two spreads were calibrated once (PLANNING.md §5.2 and §11, point 2) so
that the macro normalised purity@10 of exact cosine search on the ratio-100
base is 0.90 ("separated") and 0.35 ("mixed"). Calibration used bisection on
the mean over three seeds that no replicate uses (900001-900003), giving
spread 1.24 -> purity 0.900 and spread 0.688 -> purity 0.349; the per-seed
values varied by about +-0.013. ``tests/experiments`` checks both values.
"""

from src.protocol import Condition, Experiment
from src.protocol.constants import MATCHED_BASE_SIZE

EXPERIMENT = Experiment(
    name="separation_synthetic",
    question="Does the effect depend on the geometric separation of classes?",
    hypotheses=("E3",),
    priority=3,
    conditions=(
        Condition("synthetic", "matched_long_tail", {"ratio": 100, "total": MATCHED_BASE_SIZE},
                  {"spread": 1.24}),
        Condition("synthetic", "matched_long_tail", {"ratio": 100, "total": MATCHED_BASE_SIZE},
                  {"spread": 0.688}),
    ),
    replicates={0.0: 10, 0.25: 10, 0.5: 10, 0.75: 10, 1.0: 10},
    pilot=(0.0,),
)
