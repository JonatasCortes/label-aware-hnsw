"""iNaturalist 2018 embeddings: natural long tail, held-out species queries.

The class sizes are the natural ones (no ``make_long_tail``): the median is
25 vectors, 75% of the species have at most 33 and the largest has about
1000. The queries are the 3 images per species held out by ``build_npz``.

The class count study draws species with ``select_classes``, which spans the
whole range of class sizes, and keeps every vector of the drawn species. The
base grows with the number of classes, so the mean class size stays near 54
and what varies is the number of classes. The base size study uses 1000
classes, the same condition as the class study, so it costs no extra run.

The studies and the seeds are fixed before seeing any result and are not
changed afterwards.
"""

from pathlib import Path

from src.config import IndexConfig
from src.core.space import Metric
from src.core.types import LabeledVectors
from src.evaluation.benchmark import BenchmarkSettings
from src.evaluation.datasets import load_npz

from experiments.spec import ExperimentSpec
from experiments.studies import base_size_study, class_count_study

DATA_DIR = Path("data")
DIMENSION = 384
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
BASE_SIZE_CLASSES = 1000


def load_base(seed: int) -> LabeledVectors:
    return load_npz(DATA_DIR / "inaturalist_train.npz")


def load_queries(seed: int) -> LabeledVectors:
    return load_npz(DATA_DIR / "inaturalist_val.npz")


SPEC = ExperimentSpec(
    name="inaturalist",
    load_base=load_base,
    index=IndexConfig(DIMENSION, Metric.COSINE, max_neighbors=16,
                      construction_candidates=200),
    settings=BenchmarkSettings(),
    seeds=tuple(range(10)),
    studies=(
        class_count_study("classes", (30, 100, 300, 1000, 3000, None),
                          checkpoints={BASE_SIZE_CLASSES: FRACTIONS}),
        base_size_study("base_size", BASE_SIZE_CLASSES, FRACTIONS),
    ),
    load_queries=load_queries,
    workers=2,
)
