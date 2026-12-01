"""Synthetic Gaussian clusters: fast experiment to validate the pipeline."""

from src.config import IndexConfig
from src.core.space import Metric
from src.core.types import LabeledVectors
from src.evaluation.benchmark import BenchmarkSettings
from src.evaluation.datasets import make_gaussian_clusters

from experiments.spec import ExperimentSpec


def build(classes: int = 100, per_class: int = 2000, dimension: int = 32,
          separation: float = 0.7, max_neighbors: int = 16,
          construction_candidates: int = 200,
          query_fraction: float = 0.1) -> ExperimentSpec:
    """Create the spec. Every argument can be overridden with ``--set``.

    Parameters
    ----------
    classes : int, default 100
        Number of classes.
    per_class : int, default 2000
        Vectors per class before the long tail is applied.
    dimension : int, default 32
        Number of components of each vector.
    separation : float, default 0.7
        Spread of the class centers. Lower values overlap the classes more.
    max_neighbors : int, default 16
        ``max_neighbors`` of the index, also used as the growth factor.
    construction_candidates : int, default 200
        ``construction_candidates`` of the index.
    query_fraction : float, default 0.1
        Fraction of each class held out as queries.
    """
    def load(seed: int) -> LabeledVectors:
        return make_gaussian_clusters([per_class] * classes, dimension,
                                      seed, separation)

    config = IndexConfig(dimension, Metric.COSINE, max_neighbors,
                         construction_candidates)
    return ExperimentSpec("synthetic", load, config, BenchmarkSettings(),
                          ratios=(100.0,), query_fraction=query_fraction)
