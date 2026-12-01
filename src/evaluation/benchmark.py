"""Runs several algorithms on the same data and collects recall against cost."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.config import IndexConfig, SearchConfig
from src.core.index import HnswIndex, QueryResult
from src.core.stats import SearchStats
from src.core.types import FloatArray, IndexArray, LabeledVectors, RecallReport
from src.evaluation.ground_truth import exact_neighbors
from src.evaluation.metrics import measure_recall, recall_per_query
from src.policies.base import LevelPolicy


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
    """Settings of the queries and of the recall report.

    Attributes
    ----------
    neighbors : int, default 10
        How many neighbors each query asks for (the ``k`` of recall@k).
    candidates : tuple[int, ...]
        Candidate list sizes (``ef``) to try. Each one gives a point of the
        recall against cost curve.
    few_below : int, default 20
        Classes with fewer examples than this are in the ``FEW`` group.
    many_above : int, default 100
        Classes with more examples than this are in the ``MANY`` group.
    """

    neighbors: int = 10
    candidates: tuple[int, ...] = (10, 20, 40, 80, 160, 320)
    few_below: int = 20
    many_above: int = 100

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
    """

    name: str
    build_stats: SearchStats
    build_seconds: float
    curve: tuple[CurvePoint, ...]


def run_benchmark(algorithms: Sequence[Algorithm], config: IndexConfig, base: LabeledVectors, queries: LabeledVectors, settings: BenchmarkSettings) -> list[AlgorithmResult]:
    """Benchmark each algorithm on the same base, queries and exact answers.

    The base is inserted in the order it is given, so shuffle it before
    calling if class order must not matter. When both datasets are labeled,
    recall is also reported by class group; otherwise only overall recall.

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
        Number of neighbors, candidate list sizes and group limits.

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
    curve = tuple(_measure_point(index, base, queries, truth, candidates, settings)
                  for candidates in settings.candidates)
    return AlgorithmResult(algorithm.name, index.build_stats, build_seconds, curve)


def _measure_point(index: HnswIndex, base: LabeledVectors, queries: LabeledVectors, truth: IndexArray, candidates: int, settings: BenchmarkSettings) -> CurvePoint:
    query_vectors: list[FloatArray] = list(queries.vectors)
    results = index.query_many(
        query_vectors, SearchConfig(settings.neighbors, candidates))
    recalls = recall_per_query([result.ids for result in results], truth)
    total = _sum_stats(results)
    count = len(results)

    if base.labels is None or queries.labels is None:
        recall = RecallReport(float(recalls.mean()), {})
    else:
        recall = measure_recall(recalls, queries.labels, base.labels,
                                settings.few_below, settings.many_above)
    return CurvePoint(candidates, recall,
                      total.distance_computations / count,
                      total.nodes_visited / count,
                      total.total_hops / count)


def _sum_stats(results: Sequence[QueryResult]) -> SearchStats:
    return sum((result.stats for result in results), SearchStats())
