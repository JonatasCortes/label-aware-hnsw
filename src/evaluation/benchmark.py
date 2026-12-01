"""Runs several algorithms on the same data and collects recall against cost."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy import int32
from numpy.typing import NDArray

from src.config import IndexConfig, SearchConfig
from src.core.index import HnswIndex, QueryResult
from src.core.stats import SearchStats
from src.core.types import FloatArray, IndexArray, LabeledVectors, RecallReport
from src.evaluation.ground_truth import exact_neighbors
from src.evaluation.metrics import measure_recall, recall_per_query
from src.policies.base import LevelPolicy

CountArray = NDArray[int32]


@dataclass(frozen=True)
class Algorithm:
    """An algorithm to benchmark, defined by its level policy.

    Attributes
    ----------
    name : str
        Label used in reports.
    make_policy : Callable[[], LevelPolicy]
        Creates a fresh policy. A factory is needed because policies keep
        state, so each run must start with a new one.
    """

    name: str
    make_policy: Callable[[], LevelPolicy]


@dataclass(frozen=True)
class BenchmarkSettings:
    """Settings of the queries.

    Attributes
    ----------
    neighbors : int, default 10
        How many neighbors each query asks for (the ``k`` of recall@k).
    candidates : tuple[int, ...]
        Candidate list sizes (``ef``) to try. Each one gives a point of the
        recall against cost curve.
    """

    neighbors: int = 10
    candidates: tuple[int, ...] = (10, 20, 40, 80, 160, 320)

    def __post_init__(self) -> None:
        if self.neighbors < 1:
            raise ValueError("neighbors must be at least 1.")
        if not self.candidates or min(self.candidates) < self.neighbors:
            raise ValueError(
                "candidates must be non-empty and not smaller than neighbors.")


@dataclass(frozen=True)
class CurvePoint:
    """Result of all queries for one candidate list size.

    Attributes
    ----------
    candidates : int
        Candidate list size used by the queries.
    recall : RecallReport
        Overall recall and recall by class group.
    mean_distance_computations : float
        Distances computed per query, on average. Main cost metric.
    mean_nodes_visited : float
        Nodes reached per query, on average.
    mean_hops : float
        Nodes expanded per query, on average, summed over layers.
    """

    candidates: int
    recall: RecallReport
    mean_distance_computations: float
    mean_nodes_visited: float
    mean_hops: float


@dataclass(frozen=True, eq=False)
class PerQuery:
    """Measurements of every query, one row per candidate list size.

    Attributes
    ----------
    recalls : FloatArray
        Recall@k of each query, shape ``(n_points, n_queries)``.
    distances : CountArray
        Distance computations spent by each query, same shape.
    """

    recalls: FloatArray
    distances: CountArray

    def __post_init__(self) -> None:
        if self.recalls.ndim != 2 or self.recalls.shape != self.distances.shape:
            raise ValueError(
                "recalls and distances must be matrices of the same shape.")


@dataclass(frozen=True)
class AlgorithmResult:
    """Everything measured for one algorithm.

    Attributes
    ----------
    name : str
        Name of the algorithm.
    build_stats : SearchStats
        Steps spent building the index.
    build_seconds : float
        Wall-clock time spent building the index.
    curve : tuple[CurvePoint, ...]
        One point per candidate list size, in the order of the settings.
    per_query : PerQuery | None
        Result of every single query. ``None`` for runs saved before this
        was recorded. Not used when comparing results.
    """

    name: str
    build_stats: SearchStats
    build_seconds: float
    curve: tuple[CurvePoint, ...]
    per_query: PerQuery | None = field(default=None, compare=False)


def run_benchmark(algorithms: Sequence[Algorithm], config: IndexConfig, base: LabeledVectors, queries: LabeledVectors, settings: BenchmarkSettings) -> list[AlgorithmResult]:
    """Benchmark each algorithm on the same base, queries and exact answers.

    The base is inserted in the order it is given, so shuffle it before
    calling if class order must not matter. When both datasets are labeled,
    recall is also reported by class group (the smallest, middle and largest
    third of the classes of the base); otherwise only overall recall.

    Parameters
    ----------
    algorithms : Sequence[Algorithm]
        Algorithms to compare.
    config : IndexConfig
        Index settings shared by every algorithm.
    base : LabeledVectors
        Vectors to index.
    queries : LabeledVectors
        Query vectors, not present in the base.
    settings : BenchmarkSettings
        Number of neighbors and candidate list sizes.

    Returns
    -------
    list[AlgorithmResult]
        One result per algorithm, in the same order.
    """
    truth = exact_neighbors(base.vectors, queries.vectors,
                            settings.neighbors, config.metric)
    return [_run_algorithm(algorithm, config, base, queries, truth, settings)
            for algorithm in algorithms]


def _run_algorithm(algorithm: Algorithm, config: IndexConfig, base: LabeledVectors, queries: LabeledVectors, truth: IndexArray, settings: BenchmarkSettings) -> AlgorithmResult:
    index = HnswIndex(config, algorithm.make_policy())
    started = time.perf_counter()
    index.add(base.vectors, base.labels)
    build_seconds = time.perf_counter() - started
    measured = [_measure_point(index, base, queries, truth, candidates, settings)
                for candidates in settings.candidates]
    per_query = PerQuery(np.stack([recalls for _, recalls, _ in measured]),
                         np.stack([distances for _, _, distances in measured]))
    curve = tuple(point for point, _, _ in measured)
    return AlgorithmResult(algorithm.name, index.build_stats, build_seconds,
                           curve, per_query)


def _measure_point(index: HnswIndex, base: LabeledVectors, queries: LabeledVectors, truth: IndexArray, candidates: int, settings: BenchmarkSettings) -> tuple[CurvePoint, FloatArray, CountArray]:
    query_vectors: list[FloatArray] = list(queries.vectors)
    results = index.query_many(
        query_vectors, SearchConfig(settings.neighbors, candidates))
    recalls = recall_per_query([result.ids for result in results], truth)
    total = _sum_stats(results)
    count = len(results)

    if base.labels is None or queries.labels is None:
        recall = RecallReport(float(recalls.mean()), {})
    else:
        recall = measure_recall(recalls, queries.labels, base.labels)
    point = CurvePoint(candidates, recall,
                       total.distance_computations / count,
                       total.nodes_visited / count,
                       total.total_hops / count)
    distances: CountArray = np.array(
        [result.stats.distance_computations for result in results], dtype=int32)
    return point, recalls, distances


def _sum_stats(results: Sequence[QueryResult]) -> SearchStats:
    return sum((result.stats for result in results), SearchStats())
