"""Runs one experiment for one ratio and one seed, and stores the result."""

from pathlib import Path

import numpy as np
from numpy import intp

from src.core.types import LabeledVectors, IndexArray, Labels
from src.evaluation.benchmark import Algorithm, run_benchmark
from src.evaluation.datasets import make_long_tail, split_queries
from src.policies.classic import ClassicPolicy
from src.policies.label_aware import LabelAwarePolicy

from experiments.spec import ExperimentSpec
from experiments.storage import RunRecord, load_run, run_path, save_run


def make_algorithms(spec: ExperimentSpec, seed: int) -> list[Algorithm]:
    """Return the two algorithms compared, the baseline first.

    The label-aware growth factor equals ``max_neighbors``, which is what
    defines how fast the layers shrink in the classic policy.
    """
    max_neighbors = spec.index_config.max_neighbors
    return [
        Algorithm("hnsw", lambda: ClassicPolicy(max_neighbors, seed)),
        Algorithm("label-aware", lambda: LabelAwarePolicy(max_neighbors)),
    ]


def prepare_data(spec: ExperimentSpec, ratio: float | None, seed: int) -> tuple[LabeledVectors, LabeledVectors]:
    """Load the dataset, apply the long tail and obtain base and queries.

    Queries come from ``spec.load_queries`` when it is given, and are held
    out from the base otherwise. A separate query set is not affected by the
    long tail. ``make_long_tail`` already shuffles its output, so the base is
    shuffled here only when it keeps its natural distribution.
    """
    data = spec.load(seed)
    if ratio is not None:
        data = make_long_tail(data, ratio, seed)
    if spec.load_queries is None:
        return split_queries(data, spec.query_fraction, seed)
    base = data if ratio is not None else _shuffled(data, seed)
    return base, spec.load_queries(seed)


def _shuffled(data: LabeledVectors, seed: int) -> LabeledVectors:
    order = np.random.default_rng(seed).permutation(len(data)).astype(intp)
    return data.subset(order)


def run_seed(spec: ExperimentSpec, ratio: float | None, seed: int, directory: Path, force: bool = False) -> RunRecord:
    """Run both algorithms for a ratio and a seed.

    A run that is already saved in ``directory`` is loaded instead of being
    repeated, so an interrupted experiment can be resumed.

    Parameters
    ----------
    spec : ExperimentSpec
        Experiment to run.
    ratio : float | None
        Imbalance ratio, or ``None`` for the natural distribution.
    seed : int
        Seed of the data, the split and the classic policy.
    directory : Path
        Folder of the raw results of this experiment variant.
    force : bool, default False
        Run again even when a saved result exists.

    Returns
    -------
    RunRecord
        The saved result.
    """
    path = run_path(directory, ratio, seed)
    if path.exists() and not force:
        return load_run(path)

    base, queries = prepare_data(spec, ratio, seed)
    results = run_benchmark(make_algorithms(spec, seed), spec.index_config,
                            base, queries, spec.settings)
    record = RunRecord(seed, ratio, len(base), len(queries), tuple(results),
                       *_class_summary(base, queries))
    save_run(path, record)
    return record


def _class_summary(base: LabeledVectors, queries: LabeledVectors) -> tuple[Labels | None, Labels | None, IndexArray | None]:
    if base.labels is None or queries.labels is None:
        return None, None, None
    classes, sizes = np.unique(base.labels, return_counts=True)
    return queries.labels, classes, sizes
