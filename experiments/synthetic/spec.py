"""Synthetic Gaussian clusters: a quick smoke test of the whole pipeline.

Small on purpose. It exercises the three kinds of study, the base fractions,
the sharing of a condition between studies, the several values of ``k``, the
two worker processes, the storage and the reports, in a few minutes. Run it
before spending hours on the real datasets. Its numbers say nothing about
the real data.
"""

from src.config import IndexConfig
from src.core.space import Metric
from src.core.types import LabeledVectors
from src.evaluation.benchmark import BenchmarkSettings
from src.evaluation.datasets import make_gaussian_clusters

from experiments.spec import ExperimentSpec
from experiments.studies import (base_size_study, class_count_study,
                                 imbalance_study)

CLASSES = 60
PER_CLASS = 500
DIMENSION = 32
SEPARATION = 0.7
TAIL_RATIO = 100.0
FRACTIONS = (0.1, 0.25, 0.5, 1.0)


def load_base(seed: int) -> LabeledVectors:
    return make_gaussian_clusters([PER_CLASS] * CLASSES, DIMENSION, seed,
                                  SEPARATION)


SPEC = ExperimentSpec(
    name="synthetic",
    load_base=load_base,
    index=IndexConfig(DIMENSION, Metric.COSINE, max_neighbors=16,
                      construction_candidates=200),
    settings=BenchmarkSettings(),
    seeds=(0, 1),
    studies=(
        class_count_study("classes", (10, 30, None), TAIL_RATIO,
                          checkpoints={None: FRACTIONS}),
        base_size_study("base_size", None, FRACTIONS, TAIL_RATIO),
        imbalance_study("imbalance", (1.0, 10.0, TAIL_RATIO),
                        checkpoints={TAIL_RATIO: FRACTIONS}),
    ),
    query_fraction=0.1,
    workers=2,
)
