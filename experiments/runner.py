"""Runs one experiment for one ratio and one seed, and stores the result."""

from pathlib import Path

from src.core.types import LabeledVectors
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
    """Load the dataset, apply the long tail and split base from queries."""
    data = spec.load(seed)
    if ratio is not None:
        data = make_long_tail(data, ratio, seed)
    return split_queries(data, spec.query_fraction, seed)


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
    record = RunRecord(seed, ratio, len(base), len(queries), tuple(results))
    save_run(path, record)
    return record
