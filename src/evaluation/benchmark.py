"""Runs several algorithms on the same data and collects quality against cost."""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from numpy import int32, int64, intp
from numpy.typing import NDArray

from src.config import IndexConfig, SearchConfig
from src.core.index import HnswIndex, QueryResult
from src.core.stats import SearchStats
from src.core.types import FloatArray, IndexArray, LabeledVectors, Labels
from src.evaluation.ground_truth import exact_neighbors
from src.evaluation.metrics import LabelContext, score_queries, summarize_scores
from src.evaluation.scores import Measure, MeasureAt, ScoreSummary
from src.policies.base import LevelPolicy

CountArray = NDArray[int32]

logger = logging.getLogger(__name__)

_PROGRESS_STEPS = 20


@dataclass(frozen=True)
class Algorithm:
    """An algorithm to benchmark, defined by its level policy.

    Attributes
    ----------
    name : str
        Label used in reports.
    make_policy : Callable[[], LevelPolicy]
        Creates a fresh policy. A factory is needed because policies keep
        state, so each run must start with a new one. To run algorithms in
        separate processes it must be picklable (a module-level function, a
        class or a ``functools.partial``, not a lambda).
    """

    name: str
    make_policy: Callable[[], LevelPolicy]


@dataclass(frozen=True)
class BenchmarkSettings:
    """Settings of the queries and of the moments where they are measured.

    Attributes
    ----------
    ks : tuple[int, ...]
        Values of ``k`` to score, strictly increasing. Every measure is read
        at each of them from the same search, which asks for ``max(ks)``
        neighbors, so several values cost no extra search.
    candidates : tuple[int, ...]
        Candidate list sizes (``ef``) to try. Each one gives a point of the
        quality against cost curve.
    base_fractions : tuple[float, ...]
        Fractions of the base at which the index is measured, strictly
        increasing and ending in 1. The base is inserted once, in order, and
        the index is measured when it holds each fraction, which is the same
        as building one index per fraction. The default measures only the
        complete base.
    """

    ks: tuple[int, ...] = (1, 5, 10)
    candidates: tuple[int, ...] = (10, 20, 40, 80, 160, 320)
    base_fractions: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        if not self.ks or self.ks[0] < 1 or any(
                later <= earlier for earlier, later in zip(self.ks, self.ks[1:])):
            raise ValueError(
                "ks must be non-empty, positive and strictly increasing.")
        if not self.candidates or min(self.candidates) < self.max_k:
            raise ValueError(
                "candidates must be non-empty and not smaller than the largest k.")
        if (not self.base_fractions or self.base_fractions[0] <= 0.0
                or self.base_fractions[-1] != 1.0
                or any(later <= earlier for earlier, later
                       in zip(self.base_fractions, self.base_fractions[1:]))):
            raise ValueError(
                "base_fractions must be strictly increasing, positive and end in 1.")

    @property
    def max_k(self) -> int:
        """Return the number of neighbors each query asks the index for."""
        return self.ks[-1]


@dataclass(frozen=True)
class CurvePoint:
    """Result of all queries for one candidate list size.

    Attributes
    ----------
    candidates : int
        Candidate list size used by the queries.
    quality : Mapping[MeasureAt, ScoreSummary]
        Overall score and score by class group of each measure at each ``k``.
        Recall is always present; purity and vote accuracy only for labeled
        data.
    mean_distance_computations : float
        Distances computed per query, on average. Main cost metric.
    mean_nodes_visited : float
        Nodes reached per query, on average.
    mean_hops : float
        Nodes expanded per query, on average, summed over layers.
    mean_hops_per_layer : tuple[float, ...]
        Nodes expanded per query, on average, in each layer from layer 0
        upwards, with one entry per layer of the index. Shows where the
        cost goes: the upper layers against layer 0. Its sum is
        ``mean_hops``.
    """

    candidates: int
    quality: Mapping[MeasureAt, ScoreSummary]
    mean_distance_computations: float
    mean_nodes_visited: float
    mean_hops: float
    mean_hops_per_layer: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class PerQuery:
    """Measurements of every query, one row per candidate list size.

    Attributes
    ----------
    scores : Mapping[MeasureAt, FloatArray]
        Score of each query for each measure and ``k``, every array with shape
        ``(n_points, n_queries)``. Must include recall at every ``k``.
    distances : CountArray
        Distance computations spent by each query, same shape.
    """

    scores: Mapping[MeasureAt, FloatArray]
    distances: CountArray

    def __post_init__(self) -> None:
        recall_ks = {key.k for key in self.scores
                     if key.measure is Measure.RECALL}
        if not recall_ks or {key.k for key in self.scores} != recall_ks:
            raise ValueError("scores must include recall at every k.")
        if self.distances.ndim != 2 or any(
                matrix.shape != self.distances.shape
                for matrix in self.scores.values()):
            raise ValueError(
                "scores and distances must be matrices of the same shape.")


@dataclass(frozen=True)
class AlgorithmResult:
    """Everything measured for one algorithm at one size of the base.

    Attributes
    ----------
    name : str
        Name of the algorithm.
    build_stats : SearchStats
        Steps spent building the index up to this size of the base.
    build_seconds : float
        Wall-clock time spent inserting vectors up to this size of the base.
        The time spent measuring queries is not included.
    layer_sizes : tuple[int, ...]
        Number of nodes in each layer, from layer 0 upwards.
    curve : tuple[CurvePoint, ...]
        One point per candidate list size, in the order of the settings.
    per_query : PerQuery
        Result of every single query. Not used when comparing results.
    """

    name: str
    build_stats: SearchStats
    build_seconds: float
    layer_sizes: tuple[int, ...]
    curve: tuple[CurvePoint, ...]
    per_query: PerQuery = field(compare=False)


@dataclass(frozen=True, eq=False)
class CheckpointReport:
    """Every algorithm measured when the index holds one fraction of the base.

    Attributes
    ----------
    base_fraction : float
        Fraction of the base that had been inserted.
    base_size : int
        Number of vectors that had been inserted.
    classes : Labels
        Classes present in the inserted part of the base, in increasing
        order. Empty for unlabeled data.
    class_sizes : Labels
        Number of inserted vectors of each class, aligned with ``classes``.
    query_positions : IndexArray
        Positions, in the query set given to the benchmark, of the queries
        used here. Queries whose class has no vector in the inserted part of
        the base are left out, so smaller fractions can have fewer queries.
        The complete base keeps every query.
    query_class_sizes : Labels
        Number of inserted vectors of the class of each query, aligned with
        ``query_positions`` and with the columns of ``PerQuery``. Empty for
        unlabeled data.
    exact_reference : Mapping[MeasureAt, ScoreSummary]
        The same measures computed on the exact neighbors. Recall is 1 by
        definition, so it bounds the recall of any index. Purity and vote
        accuracy show what exact search gets from these embeddings; they are
        a reference and not a bound, since an approximate search can score
        above it. Absent for unlabeled data. Class groups are taken from the
        class sizes in the inserted part of the base.
    results : tuple[AlgorithmResult, ...]
        One result per algorithm, in the order they were given.
    """

    base_fraction: float
    base_size: int
    classes: Labels
    class_sizes: Labels
    query_positions: IndexArray
    query_class_sizes: Labels
    exact_reference: Mapping[MeasureAt, ScoreSummary]
    results: tuple[AlgorithmResult, ...]

    def __post_init__(self) -> None:
        if self.classes.shape != self.class_sizes.shape:
            raise ValueError(
                "classes and class_sizes must have the same shape.")
        if len(self.classes) and int(self.class_sizes.sum()) != self.base_size:
            raise ValueError("class_sizes must add up to base_size.")
        if len(self.query_class_sizes) not in (0, len(self.query_positions)):
            raise ValueError(
                "query_class_sizes must have one entry per query.")

    @property
    def query_count(self) -> int:
        """Return how many queries were measured."""
        return len(self.query_positions)

    @property
    def mean_class_size(self) -> float | None:
        """Return the mean number of vectors per class, or ``None`` without labels."""
        if len(self.classes) == 0:
            return None
        return self.base_size / len(self.classes)

    @property
    def imbalance(self) -> float | None:
        """Return the largest class size divided by the smallest, or ``None`` without labels."""
        if len(self.class_sizes) == 0:
            return None
        return float(self.class_sizes.max() / self.class_sizes.min())


@dataclass(frozen=True)
class BenchmarkReport:
    """Everything a benchmark produced.

    Attributes
    ----------
    checkpoints : tuple[CheckpointReport, ...]
        One report per fraction of ``BenchmarkSettings.base_fractions``, in
        increasing order. The last one is the complete base.
    """

    checkpoints: tuple[CheckpointReport, ...]

    def __post_init__(self) -> None:
        if not self.checkpoints:
            raise ValueError(
                "a benchmark report needs at least one checkpoint.")

    @property
    def final(self) -> CheckpointReport:
        """Return the checkpoint of the complete base."""
        return self.checkpoints[-1]


@dataclass(frozen=True, eq=False)
class _Plan:
    """What is measured at one fraction of the base, computed once for all algorithms."""

    fraction: float
    base_size: int
    classes: Labels
    class_sizes: Labels
    query_positions: IndexArray
    query_class_sizes: Labels
    truth: IndexArray
    context: LabelContext | None


@dataclass(frozen=True, eq=False)
class _Measurement:
    """All queries of one candidate list size: the point, per-query scores and costs."""

    point: CurvePoint
    scores: Mapping[MeasureAt, FloatArray]
    distances: CountArray


def run_benchmark(algorithms: Sequence[Algorithm], config: IndexConfig, base: LabeledVectors, queries: LabeledVectors, settings: BenchmarkSettings, workers: int = 1, initializer: Callable[[], None] | None = None) -> BenchmarkReport:
    """Benchmark each algorithm on the same base, queries and exact answers.

    The base is inserted once, in the order it is given, and measured when it
    holds each fraction of ``settings.base_fractions``. Shuffle it before
    calling: the inserted part is then a random sample of the base, and class
    order does not matter. When both datasets are labeled, purity and vote
    accuracy are measured besides recall, and every measure is also reported
    by class group (the smallest, middle and largest third of the classes of
    the inserted base); otherwise only overall recall.

    Everything that does not depend on the algorithm (which queries are used,
    their exact neighbors, the class groups) is computed first, for all
    checkpoints, so a problem in the data fails before any index is built.

    Parameters
    ----------
    algorithms : Sequence[Algorithm]
        Algorithms to compare.
    config : IndexConfig
        Index settings shared by every algorithm.
    base : LabeledVectors
        Vectors to index.
    queries : LabeledVectors
        Query vectors, not present in the base. Every class of the queries
        must exist in the complete base.
    settings : BenchmarkSettings
        Values of ``k``, candidate list sizes and fractions of the base.
    workers : int, default 1
        Number of processes. Each algorithm runs in one process, so more
        workers than algorithms are not used. Each process holds its own
        index, and receives ``base`` and ``queries`` by copy when processes
        are not forked.
    initializer : Callable[[], None] | None, default None
        Called once in each worker process when it starts, for example to
        configure logging. Must be picklable. Not used with one worker.

    Returns
    -------
    BenchmarkReport
        One checkpoint per fraction, each with one result per algorithm in
        the order they were given, and the exact reference.
    """
    if not algorithms:
        raise ValueError("at least one algorithm is required.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    logger.info("benchmark: %d algorithms, base of %d vectors, %d queries, "
                "ks=%s, candidates=%s, base fractions=%s, %d worker(s)",
                len(algorithms), len(base), len(queries), settings.ks,
                settings.candidates, settings.base_fractions, workers)
    plans = _plan_checkpoints(config, base, queries, settings)

    if workers == 1 or len(algorithms) == 1:
        runs = [_run_algorithm(algorithm, config, base, queries, plans, settings)
                for algorithm in algorithms]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(algorithms)), initializer=initializer) as pool:
            futures = [pool.submit(_run_algorithm, algorithm, config, base,
                                   queries, plans, settings)
                       for algorithm in algorithms]
            runs = [future.result() for future in futures]

    checkpoints = tuple(
        CheckpointReport(
            plan.fraction, plan.base_size, plan.classes, plan.class_sizes,
            plan.query_positions, plan.query_class_sizes,
            _summarize_all(score_queries(plan.truth.tolist(), plan.truth,
                                         plan.context, settings.ks),
                           plan.context),
            tuple(run[position] for run in runs))
        for position, plan in enumerate(plans))
    return BenchmarkReport(checkpoints)


def _plan_checkpoints(config: IndexConfig, base: LabeledVectors, queries: LabeledVectors, settings: BenchmarkSettings) -> tuple[_Plan, ...]:
    plans: list[_Plan] = []
    for fraction in settings.base_fractions:
        size = len(base) if fraction == 1.0 else max(
            1, round(fraction * len(base)))
        if size < settings.max_k:
            raise ValueError(
                f"fraction {fraction} leaves {size} vectors, fewer than "
                f"k={settings.max_k}.")
        if plans and size <= plans[-1].base_size:
            raise ValueError(
                f"fractions {plans[-1].fraction} and {fraction} give the same "
                f"base size ({size}).")
        classes, class_sizes = _class_sizes(
            None if base.labels is None else base.labels[:size])
        positions, context = _checkpoint_queries(base, queries, size)
        started = time.perf_counter()
        truth = exact_neighbors(base.vectors[:size], queries.vectors[positions],
                                settings.max_k, config.metric)
        logger.info("exact neighbors of %d queries over %d vectors "
                    "(fraction %.2f) in %.1fs",
                    len(positions), size, fraction, time.perf_counter() - started)
        plans.append(_Plan(fraction, size, classes, class_sizes, positions,
                           _query_class_sizes(classes, class_sizes, context),
                           truth, context))
    return tuple(plans)


def _class_sizes(labels: Labels | None) -> tuple[Labels, Labels]:
    if labels is None:
        empty: Labels = np.empty(0, dtype=int64)
        return empty, empty
    classes, sizes = np.unique(labels, return_counts=True)
    return classes.astype(int64), sizes.astype(int64)


def _query_class_sizes(classes: Labels, class_sizes: Labels, context: LabelContext | None) -> Labels:
    if context is None:
        empty: Labels = np.empty(0, dtype=int64)
        return empty
    return class_sizes[np.searchsorted(classes, context.query_labels)]


def _checkpoint_queries(base: LabeledVectors, queries: LabeledVectors, size: int) -> tuple[IndexArray, LabelContext | None]:
    if base.labels is None or queries.labels is None:
        return np.arange(len(queries), dtype=intp), None
    if size == len(base):
        positions = np.arange(len(queries), dtype=intp)
    else:
        positions = np.flatnonzero(
            np.isin(queries.labels, base.labels[:size])).astype(intp)
        if len(positions) == 0:
            raise ValueError(
                f"no query has its class among the first {size} vectors of the base.")
    context = LabelContext.from_labels(
        base.labels[:size], queries.labels[positions])
    return positions, context


def _run_algorithm(algorithm: Algorithm, config: IndexConfig, base: LabeledVectors, queries: LabeledVectors, plans: Sequence[_Plan], settings: BenchmarkSettings) -> tuple[AlgorithmResult, ...]:
    name = algorithm.name
    index = HnswIndex(config, algorithm.make_policy())
    total = plans[-1].base_size
    chunk = max(1, total // _PROGRESS_STEPS)
    inserted = 0
    build_seconds = 0.0
    results: list[AlgorithmResult] = []
    logger.info("[%s] building: %d vectors in steps of %d", name, total, chunk)
    for plan in plans:
        for stop in _stops(inserted, plan.base_size, chunk):
            started = time.perf_counter()
            index.add(base.vectors[inserted:stop],
                      None if base.labels is None else base.labels[inserted:stop])
            build_seconds += time.perf_counter() - started
            inserted = stop
            remaining = build_seconds / inserted * (total - inserted)
            logger.info("[%s] inserted %d/%d (%.0f%%), build %s, about %s left",
                        name, inserted, total, 100.0 * inserted / total,
                        _duration(build_seconds), _duration(remaining))
        logger.info("[%s] measuring at %d vectors (fraction %.2f), layers %s",
                    name, inserted, plan.fraction, tuple(index.layer_sizes()))
        results.append(_measure_checkpoint(
            name, index, queries, plan, settings, build_seconds))
    return tuple(results)


def _stops(start: int, end: int, chunk: int) -> list[int]:
    return [*range(start + chunk, end, chunk), end]


def _measure_checkpoint(name: str, index: HnswIndex, queries: LabeledVectors, plan: _Plan, settings: BenchmarkSettings, build_seconds: float) -> AlgorithmResult:
    query_vectors: list[FloatArray] = list(
        queries.vectors[plan.query_positions])
    measurements = [_measure_point(name, index, query_vectors, plan, candidates, settings)
                    for candidates in settings.candidates]
    per_query = PerQuery(
        {key: np.stack([measurement.scores[key]
                        for measurement in measurements])
         for key in measurements[0].scores},
        np.stack([measurement.distances for measurement in measurements]))
    curve = tuple(measurement.point for measurement in measurements)
    return AlgorithmResult(name, index.build_stats.copy(), build_seconds,
                           tuple(index.layer_sizes()), curve, per_query)


def _measure_point(name: str, index: HnswIndex, query_vectors: list[FloatArray], plan: _Plan, candidates: int, settings: BenchmarkSettings) -> _Measurement:
    started = time.perf_counter()
    results = index.query_many(
        query_vectors, SearchConfig(settings.max_k, candidates))
    seconds = time.perf_counter() - started
    scores = score_queries([result.ids for result in results], plan.truth,
                           plan.context, settings.ks)
    total = _sum_stats(results)
    count = len(results)
    layers = len(index.layer_sizes())
    point = CurvePoint(candidates,
                       _summarize_all(scores, plan.context),
                       total.distance_computations / count,
                       total.nodes_visited / count,
                       total.total_hops / count,
                       tuple(total.hops_per_layer[layer] / count
                             for layer in range(layers)))
    distances: CountArray = np.array(
        [result.stats.distance_computations for result in results], dtype=int32)
    _log_point(name, plan, point, settings, seconds)
    return _Measurement(point, scores, distances)


def _log_point(name: str, plan: _Plan, point: CurvePoint, settings: BenchmarkSettings, seconds: float) -> None:
    parts = [f"{key.label}={point.quality[key].overall:.3f}"
             for key in (MeasureAt(measure, settings.max_k) for measure in Measure)
             if key in point.quality]
    logger.info("[%s] n=%d ef=%d: %.1f distances/query, %s (%d queries in %.1fs)",
                name, plan.base_size, point.candidates,
                point.mean_distance_computations, ", ".join(parts),
                len(plan.query_positions), seconds)


def _summarize_all(scores: Mapping[MeasureAt, FloatArray], context: LabelContext | None) -> dict[MeasureAt, ScoreSummary]:
    return {key: summarize_scores(values, context)
            for key, values in scores.items()}


def _sum_stats(results: Sequence[QueryResult]) -> SearchStats:
    return sum((result.stats for result in results), SearchStats())


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{rest:02d}s" if minutes else f"{rest}s"
