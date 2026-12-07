"""Prepares the data of a condition, runs the benchmark and saves the result.

The preparation order is fixed: choose the classes, apply the long tail,
separate the queries, shuffle the base, limit the queries. Everything is a
function of the dataset, the condition and the seed, and never of the
algorithms, so the algorithms cannot influence which data they are given.
"""

import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from numpy import intp

from src.config import IndexConfig
from src.core.types import LabeledVectors, Labels
from src.evaluation.benchmark import Algorithm, run_benchmark
from src.evaluation.datasets import (keep_classes, make_long_tail,
                                     select_classes, split_queries)
from src.policies.classic import ClassicPolicy
from src.policies.label_aware import LabelAwarePolicy

from experiments.spec import Condition, ExperimentSpec
from experiments.storage import RunRecord, load_run, save_run

logger = logging.getLogger(__name__)

# Change it when the policies or their parameters change, so that saved runs
# made with the old ones are refused instead of mixed with new ones.
POLICIES_VERSION = "1"


@dataclass(frozen=True, eq=False)
class PreparedData:
    """Base and queries of one run, after all the preparation.

    Attributes
    ----------
    base : LabeledVectors
        Vectors to index, shuffled.
    queries : LabeledVectors
        Query vectors.
    """

    base: LabeledVectors
    queries: LabeledVectors


def make_algorithms(index: IndexConfig, seed: int) -> tuple[Algorithm, ...]:
    """Return the algorithms compared in every experiment, the baseline first.

    The factories are ``functools.partial`` of classes, so they can be sent to
    other processes. ``max_neighbors`` is also the growth factor of the
    label-aware policy, as in the classic one.

    Parameters
    ----------
    index : IndexConfig
        Index settings of the experiment.
    seed : int
        Seed of the random level draws of the classic policy.

    Returns
    -------
    tuple[Algorithm, ...]
        The classic HNSW and the label-aware HNSW.
    """
    return (Algorithm("hnsw", partial(ClassicPolicy, index.max_neighbors, seed)),
            Algorithm("label-aware", partial(LabelAwarePolicy, index.max_neighbors)))


def run_fingerprint(spec: ExperimentSpec, condition: Condition) -> str:
    """Return the fingerprint of a condition including the algorithms used."""
    names = [algorithm.name for algorithm in make_algorithms(spec.index, 0)]
    text = repr((spec.fingerprint(condition), names, POLICIES_VERSION))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def plan_labels(spec: ExperimentSpec) -> Labels:
    """Return the class of every vector of the dataset, to validate the plan.

    Needs the base to be labeled. Class sizes do not depend on the seed, so the
    first seed is used.
    """
    return spec.load_base(spec.seeds[0]).require_labels()


def prepare_data(spec: ExperimentSpec, condition: Condition, seed: int) -> PreparedData:
    """Build the base and the queries of a condition.

    Parameters
    ----------
    spec : ExperimentSpec
        Experiment the condition belongs to.
    condition : Condition
        Condition to prepare.
    seed : int
        Seed of every random choice.

    Returns
    -------
    PreparedData
        Shuffled base and queries. When ``spec.max_queries`` is set and there
        are more queries, a subset with the same number per class.
    """
    base = spec.load_base(seed)
    separate = None if spec.load_queries is None else spec.load_queries(seed)

    if condition.classes is not None:
        chosen = select_classes(base.require_labels(), condition.classes, seed)
        base = keep_classes(base, chosen)
        if separate is not None:
            separate = keep_classes(separate, chosen)
        logger.info("drew %d classes, %d vectors in the base",
                    condition.classes, len(base))
    if condition.tail_ratio is not None:
        base = make_long_tail(base, condition.tail_ratio, seed)
        logger.info("long tail %g: %d vectors in the base",
                    condition.tail_ratio, len(base))

    if spec.query_fraction is not None:
        base, queries = split_queries(base, spec.query_fraction, seed)
    else:
        assert separate is not None
        queries = separate
    base = base.subset(np.random.default_rng(seed).permutation(len(base)))

    if spec.max_queries is not None:
        queries = _limit_queries(queries, spec.max_queries, seed)
    logger.info("data ready: %d vectors in the base, %d queries",
                len(base), len(queries))
    return PreparedData(base, queries)


def run_condition(spec: ExperimentSpec, condition: Condition, seed: int, worker_init: Callable[[], None] | None = None) -> RunRecord:
    """Run one condition with one seed, without touching the disk.

    Parameters
    ----------
    spec : ExperimentSpec
        Experiment the condition belongs to.
    condition : Condition
        Condition to run.
    seed : int
        Seed of the run.
    worker_init : Callable[[], None] | None, default None
        Called once in each worker process when it starts, for example to
        configure logging. Must be picklable. Not used with one worker.

    Returns
    -------
    RunRecord
        Complete result, ready to be saved.
    """
    started = time.perf_counter()
    data = prepare_data(spec, condition, seed)
    settings = spec.settings_for(condition)
    report = run_benchmark(make_algorithms(spec.index, seed), spec.index,
                           data.base, data.queries, settings, spec.workers,
                           worker_init)
    return RunRecord(spec.name, condition, seed, run_fingerprint(spec, condition),
                     spec.index, settings, time.perf_counter() - started, report)


def ensure_run(spec: ExperimentSpec, condition: Condition, seed: int, root: Path, worker_init: Callable[[], None] | None = None) -> tuple[RunRecord, bool]:
    """Load a saved run, or run it and save it.

    Parameters
    ----------
    spec : ExperimentSpec
        Experiment the condition belongs to.
    condition : Condition
        Condition to run.
    seed : int
        Seed of the run.
    root : Path
        Results folder.
    worker_init : Callable[[], None] | None, default None
        Called once in each worker process when it starts, for example to
        configure logging. Must be picklable. Not used with one worker.

    Returns
    -------
    tuple[RunRecord, bool]
        The run and whether it was reused from disk.

    Raises
    ------
    StaleRunError
        When a saved run was made with another configuration.
    """
    saved = load_run(root, spec.name, condition, seed,
                     run_fingerprint(spec, condition))
    if saved is not None:
        return saved, True
    record = run_condition(spec, condition, seed, worker_init)
    save_run(root, record)
    return record, False


def _limit_queries(queries: LabeledVectors, limit: int, seed: int) -> LabeledVectors:
    """Keep about ``limit`` queries with the same number per class (at least one each)."""
    if len(queries) <= limit:
        return queries
    order = np.random.default_rng(seed).permutation(len(queries))
    if queries.labels is None:
        return queries.subset(np.sort(order[:limit]).astype(intp))
    shuffled_labels = queries.labels[order]
    grouped = order[np.argsort(shuffled_labels, kind="stable")]
    _, counts = np.unique(shuffled_labels, return_counts=True)
    rank = np.arange(len(grouped)) - \
        np.repeat(np.cumsum(counts) - counts, counts)
    quota = max(1, limit // len(counts))
    return queries.subset(np.sort(grouped[rank < quota]).astype(intp))
