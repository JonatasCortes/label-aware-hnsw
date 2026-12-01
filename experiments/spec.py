"""Declarative description of one experiment.

An experiment differs from another only in where its vectors come from and
in a few parameters. Everything else (running, pooling, reporting) is shared.
"""

from collections.abc import Callable
from dataclasses import dataclass

from src.config import IndexConfig
from src.core.types import LabeledVectors
from src.evaluation.benchmark import BenchmarkSettings


@dataclass(frozen=True)
class ExperimentSpec:
    """Everything that defines an experiment.

    Attributes
    ----------
    name : str
        Folder name under ``results/``.
    load : Callable[[int], LabeledVectors]
        Returns the dataset for a seed. Real datasets ignore the seed. When
        ``load_queries`` is not given, queries are held out from this data.
    index_config : IndexConfig
        Index settings shared by both algorithms.
    settings : BenchmarkSettings
        Neighbors and candidate list sizes.
    ratios : tuple[float | None, ...]
        Imbalance ratios to run by default. ``None`` keeps the dataset as it
        is, for datasets that already have a natural long tail.
    query_fraction : float, default 0.1
        Fraction of each class held out as queries. Ignored when
        ``load_queries`` is given.
    load_queries : Callable[[int], LabeledVectors] | None, default None
        Returns a separate query set for a seed, such as an official test
        split. The long tail is applied only to ``load``, so the queries keep
        every class at its original size.
    """

    name: str
    load: Callable[[int], LabeledVectors]
    index_config: IndexConfig
    settings: BenchmarkSettings
    ratios: tuple[float | None, ...]
    query_fraction: float = 0.1
    load_queries: Callable[[int], LabeledVectors] | None = None
