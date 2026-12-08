"""The plan: every job the declared experiments need, with identities, dependencies and estimates.

The plan is always made from **all** declared experiments, and a selection
only filters it. This keeps identities independent of which experiments a
command names: a build shared by two experiments (the base-size study reuses
the main builds) has the union of their measurements whether one or both are
run.

- A ``ConditionJob`` materialises a condition and computes its exact answers.
  Its identity is its content, so replicates with the same selection share it.
- A ``RunJob`` is one build or one policy simulation. Its folder is named by
  the hash of its spec; its fingerprint adds the condition identity and the
  versions, so a changed dataset or version makes the folder stale instead of
  silently reusing it.
"""

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from src.datasets import order_names, source_names, transform_names
from src.execution.conditions import IDENTITY_LENGTH, condition_identity, materialize
from src.protocol import BuildSpec, Condition, Experiment, Measurement, RunSpec, canonical_json
from src.protocol.constants import CORE_VERSION, PROTOCOL_VERSION

_BYTES_PER_FLOAT = 4
_FIXED_MEMORY = 400 * 2**20


@dataclass(frozen=True)
class ConditionJob:
    """Materialise one condition and compute its exact answers.

    Attributes
    ----------
    identity : str
        Content identity, also the folder name under ``conditions/``.
    condition : Condition
        The declared condition.
    data_seed : int
        Data stream used to materialise it (any replicate with the same
        selection gives the same content).
    dataset_fingerprint : str
        Fingerprint of the dataset when the plan was made.
    base : int
        Number of base vectors.
    queries : int
        Number of queries.
    dimension : int
        Vector dimension.
    """

    identity: str
    condition: Condition
    data_seed: int
    dataset_fingerprint: str
    base: int
    queries: int
    dimension: int


@dataclass(frozen=True)
class RunJob:
    """One build or one simulation, ready to schedule.

    Attributes
    ----------
    identity : str
        Hash of the spec, also the folder name under ``jobs/``.
    fingerprint : str
        Identity plus condition identity and versions; recorded in the
        manifest and compared to decide whether stored results are current.
    spec : RunSpec
        A ``BuildSpec`` (with the union of the measurements requested by
        every experiment that shares it) or a ``SimulationSpec``.
    condition : ConditionJob
        The condition the run needs.
    experiments : tuple[str, ...]
        Experiments that need this run.
    priority : int
        Best (lowest) priority among those experiments.
    memory_bytes : int
        Estimated peak memory.
    cost : float
        Relative duration estimate, used only to start long jobs first.
    """

    identity: str
    fingerprint: str
    spec: RunSpec
    condition: ConditionJob
    experiments: tuple[str, ...]
    priority: int
    memory_bytes: int
    cost: float

    @property
    def is_build(self) -> bool:
        """Return whether the run builds an index (otherwise it simulates the policy)."""
        return isinstance(self.spec, BuildSpec)


@dataclass(frozen=True)
class Plan:
    """Every job of every declared experiment.

    Attributes
    ----------
    experiments : tuple[Experiment, ...]
        Declared experiments, by priority.
    conditions : tuple[ConditionJob, ...]
        Distinct conditions.
    runs : tuple[RunJob, ...]
        Distinct runs, ordered by priority and then by decreasing cost.
    """

    experiments: tuple[Experiment, ...]
    conditions: tuple[ConditionJob, ...]
    runs: tuple[RunJob, ...]

    def runs_of(self, names: Iterable[str]) -> tuple[RunJob, ...]:
        """Return the runs needed by the named experiments, in plan order."""
        wanted = set(names)
        unknown = wanted - {experiment.name for experiment in self.experiments}
        if unknown:
            raise KeyError(f"unknown experiments: {', '.join(sorted(unknown))}.")
        return tuple(run for run in self.runs if wanted & set(run.experiments))

    def pilot_runs(self, names: Iterable[str]) -> tuple[RunJob, ...]:
        """Return the runs that are pilot builds of the named experiments."""
        wanted = set(names)
        pilot_keys = {build.build_key for experiment in self.experiments
                      if experiment.name in wanted for build in experiment.pilot_builds()}
        return tuple(run for run in self.runs
                     if isinstance(run.spec, BuildSpec) and run.spec.build_key in pilot_keys)


def make_plan(experiments: tuple[Experiment, ...], data_dir: Path) -> Plan:
    """Expand every experiment into jobs.

    Parameters
    ----------
    experiments : tuple[Experiment, ...]
        All declared experiments.
    data_dir : Path
        Root of the prepared datasets, read to materialise conditions.

    Returns
    -------
    Plan
        The jobs.

    Raises
    ------
    ValueError
        When a declaration names an unknown dataset, transformation or order.
    """
    _check_names(experiments)
    priority = {experiment.name: experiment.priority for experiment in experiments}
    requested: dict[str, tuple[RunSpec, list[str]]] = {}
    for experiment in experiments:
        for spec in (*experiment.builds(), *experiment.simulations()):
            key = spec.build_key if isinstance(spec, BuildSpec) else spec.key
            if key in requested:
                known, names = requested[key]
                if isinstance(known, BuildSpec) and isinstance(spec, BuildSpec):
                    known = replace(known, measurements=merge_measurements(
                        known.measurements + spec.measurements))
                requested[key] = (known, [*names, experiment.name])
            else:
                requested[key] = (spec, [experiment.name])

    conditions: dict[tuple[str, int], ConditionJob] = {}
    runs: list[RunJob] = []
    for spec, names in requested.values():
        data_seed = spec.streams.data
        lookup = (spec.condition.key, data_seed)
        if lookup not in conditions:
            conditions[lookup] = _condition_job(spec.condition, data_seed, data_dir)
        runs.append(_run_job(spec, conditions[lookup], tuple(names), min(priority[name] for name in names)))
    distinct = {job.identity: job for job in conditions.values()}
    runs.sort(key=lambda run: (run.priority, -run.cost, run.identity))
    return Plan(experiments, tuple(distinct.values()), tuple(runs))


def merge_measurements(measurements: Iterable[Measurement]) -> tuple[Measurement, ...]:
    """Unite measurements: one per fraction, with the union of grids and of controls."""
    by_fraction: dict[float, Measurement] = {}
    for measurement in measurements:
        known = by_fraction.get(measurement.fraction)
        if known is not None:
            measurement = Measurement(measurement.fraction,
                                      tuple(sorted(set(known.ef_grid) | set(measurement.ef_grid))),
                                      known.controls or measurement.controls)
        by_fraction[measurement.fraction] = measurement
    return tuple(by_fraction[fraction] for fraction in sorted(by_fraction))


def _check_names(experiments: tuple[Experiment, ...]) -> None:
    problems: list[str] = []
    for experiment in experiments:
        for condition in experiment.conditions:
            if condition.dataset not in source_names():
                problems.append(f"{experiment.name}: unknown dataset {condition.dataset!r}")
            if condition.transform not in transform_names():
                problems.append(f"{experiment.name}: unknown transformation {condition.transform!r}")
        for name in experiment.orders:
            if name not in order_names():
                problems.append(f"{experiment.name}: unknown order {name!r}")
    if problems:
        raise ValueError("invalid names in experiment declarations:\n  " + "\n  ".join(problems))


def _condition_job(condition: Condition, data_seed: int, data_dir: Path) -> ConditionJob:
    dataset, selection = materialize(condition, data_seed, data_dir)
    return ConditionJob(condition_identity(dataset, selection), condition, data_seed,
                        dataset.fingerprint, len(selection.base_ids), len(selection.query_ids),
                        dataset.dimension)


def _run_job(spec: RunSpec, condition: ConditionJob, experiments: tuple[str, ...], priority: int) -> RunJob:
    identity = _digest(spec.key)
    fingerprint = _digest(canonical_json({"identity": identity, "condition": condition.identity,
                                          "protocol": PROTOCOL_VERSION, "core": CORE_VERSION}))
    if isinstance(spec, BuildSpec):
        vectors = condition.base * condition.dimension * _BYTES_PER_FLOAT
        links = condition.base * 2 * spec.max_neighbors * _BYTES_PER_FLOAT
        queries = condition.queries * condition.dimension * _BYTES_PER_FLOAT
        memory = 3 * vectors + 2 * links + 2 * queries + _FIXED_MEMORY
        cost = condition.base * math.log(condition.base + 1) * spec.max_neighbors
    else:
        memory = _FIXED_MEMORY
        cost = float(condition.base)
    return RunJob(identity, fingerprint, spec, condition, experiments, priority, memory, cost)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:IDENTITY_LENGTH]
