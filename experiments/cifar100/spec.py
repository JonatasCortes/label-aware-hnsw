"""CIFAR-100 embeddings: balanced classes, long tail made by ``make_long_tail``.

The base is the train split (500 vectors per class). The queries are the
official test split, 100 per class, so every class weighs the same. The
classes are balanced, so the tail comes from ``make_long_tail``: a ratio of
100 leaves classes from 500 down to 5 vectors.

The studies and the seeds are fixed before seeing any result and are not
changed afterwards. Asking for more classes than the dataset has (100 here,
as ``None``) is an error caught before anything runs.
"""

from pathlib import Path

from src.config import IndexConfig
from src.core.space import Metric
from src.core.types import LabeledVectors
from src.evaluation.benchmark import BenchmarkSettings
from src.evaluation.datasets import load_npz

from experiments.spec import ExperimentSpec
from experiments.studies import (base_size_study, class_count_study,
                                 imbalance_study)

DATA_DIR = Path("data")
DIMENSION = 384
TAIL_RATIO = 100.0
FRACTIONS = (0.1, 0.25, 0.5, 1.0)


def load_base(seed: int) -> LabeledVectors:
    return load_npz(DATA_DIR / "cifar100_train.npz")


def load_queries(seed: int) -> LabeledVectors:
    return load_npz(DATA_DIR / "cifar100_test.npz")


SPEC = ExperimentSpec(
    name="cifar100",
    load_base=load_base,
    index=IndexConfig(DIMENSION, Metric.COSINE, max_neighbors=16,
                      construction_candidates=200),
    settings=BenchmarkSettings(),
    seeds=tuple(range(10)),
    studies=(
        class_count_study("classes", (10, 25, 50, None), TAIL_RATIO,
                          checkpoints={None: FRACTIONS}),
        base_size_study("base_size", None, FRACTIONS, TAIL_RATIO),
        imbalance_study("imbalance", (1.0, 10.0, TAIL_RATIO),
                        checkpoints={TAIL_RATIO: FRACTIONS}),
    ),
    load_queries=load_queries,
    workers=2,
)
