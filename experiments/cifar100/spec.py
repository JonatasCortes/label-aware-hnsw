"""CIFAR-100 embeddings: long-tailed base and balanced official test queries."""

from pathlib import Path

from src.config import IndexConfig
from src.core.space import Metric
from src.core.types import LabeledVectors
from src.evaluation.benchmark import BenchmarkSettings
from src.evaluation.datasets import load_npz

from experiments.spec import ExperimentSpec


def build(data_dir: str = "data", dimension: int = 384, max_neighbors: int = 16,
          construction_candidates: int = 200) -> ExperimentSpec:
    """Create the spec. Every argument can be overridden with ``--set``.

    The base is the train split with the long tail applied, so a ratio of
    100 leaves classes from 500 down to 5 examples. The queries are the
    official test split, with 100 per class, so every class weighs the same
    in the recall.

    Parameters
    ----------
    data_dir : str, default "data"
        Folder with ``cifar100_train.npz`` and ``cifar100_test.npz``.
    dimension : int, default 384
        Number of components of each embedding.
    max_neighbors : int, default 16
        ``max_neighbors`` of the index, also used as the growth factor.
    construction_candidates : int, default 200
        ``construction_candidates`` of the index.
    """
    folder = Path(data_dir)

    def load(seed: int) -> LabeledVectors:
        return load_npz(folder / "cifar100_train.npz")

    def load_queries(seed: int) -> LabeledVectors:
        return load_npz(folder / "cifar100_test.npz")

    config = IndexConfig(dimension, Metric.COSINE, max_neighbors,
                         construction_candidates)
    return ExperimentSpec("cifar100", load, config, BenchmarkSettings(),
                          ratios=(1.0, 10.0, 100.0), load_queries=load_queries)
