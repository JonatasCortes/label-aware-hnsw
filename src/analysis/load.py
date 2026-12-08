"""Finding and reading stored results: the catalogue of the plan, conditions, builds and simulations.

The execution writes its plan to ``results/plan.json`` every time it plans.
The **catalogue** is that record, typed: which runs each experiment needs,
with the fingerprint a complete run must carry. A run counts only when its
folder is complete for that fingerprint, so results of an older version are
never mixed in.

Labels are not stored with the results: they come from the dataset (the
prepared files, or the generator with the condition's data seed), checked
against the dataset fingerprint the condition recorded.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy import float32, int8, int32, int64
from numpy.typing import NDArray

from src.datasets import source
from src.execution.storage import (CONDITIONS, JOBS, Status, job_directory, load_arrays, read_plan,
                                   status)
from src.protocol import Condition
from src.protocol.constants import CORE_VERSION, PROTOCOL_VERSION

Ids = NDArray[int32]
Labels = NDArray[int64]
Arrays = dict[str, NDArray[Any]]

SEARCHES = ("search", "no_hierarchy", "best_entry")


@dataclass(frozen=True)
class ExperimentRecord:
    """An experiment as planned.

    Attributes
    ----------
    name, question : str
        Identifier and question.
    hypotheses : tuple[str, ...]
        Hypotheses addressed.
    priority : int
        Execution priority.
    kind : str
        ``"index"`` or ``"simulation"``.
    droppable : bool
        Whether the plan allows dropping it.
    fractions : tuple[float, ...]
        Measurement points the experiment declared (empty for simulations).
    runs : tuple[str, ...]
        Identities of its runs.
    """

    name: str
    question: str
    hypotheses: tuple[str, ...]
    priority: int
    kind: str
    droppable: bool
    fractions: tuple[float, ...]
    runs: tuple[str, ...]


@dataclass(frozen=True)
class ConditionRecord:
    """A materialised condition as planned.

    Attributes
    ----------
    identity : str
        Content identity (folder under ``conditions/``).
    condition : Condition
        The declared condition.
    data_seed : int
        Data stream that materialised it.
    dataset_fingerprint : str
        Fingerprint of the dataset it was computed from.
    base, queries : int
        Sizes.
    """

    identity: str
    condition: Condition
    data_seed: int
    dataset_fingerprint: str
    base: int
    queries: int


@dataclass(frozen=True)
class RunRecord:
    """A build or simulation as planned.

    Attributes
    ----------
    identity, fingerprint : str
        Folder name under ``jobs/`` and the fingerprint a current result carries.
    kind : str
        ``"build"`` or ``"simulation"``.
    condition : str
        Identity of its condition.
    declared : Condition
        The declared condition. Replicates of one declared condition may have
        different materialised conditions (the data stream draws the classes).
    alpha : float
        Strength of the class adjustment.
    replicate : int
        Replicate index.
    max_neighbors : int
        ``M``.
    order : str
        Insertion order type.
    fractions : tuple[float, ...]
        Measurement points of a build, in the order of its ``m<i>_`` arrays.
    ef_grids : tuple[tuple[int, ...], ...]
        The ``ef`` grid of each measurement point.
    experiments : tuple[str, ...]
        Experiments that use it.
    """

    identity: str
    fingerprint: str
    kind: str
    condition: str
    declared: Condition
    alpha: float
    replicate: int
    max_neighbors: int
    order: str
    fractions: tuple[float, ...]
    ef_grids: tuple[tuple[int, ...], ...]
    experiments: tuple[str, ...]

    @property
    def label(self) -> str:
        """Readable name of the declared condition."""
        return self.declared.label

    @property
    def pair_key(self) -> tuple[str, str, int, int]:
        """What runs paired across ``alpha`` share: declared condition, order, ``M`` and replicate."""
        return (self.declared.key, self.order, self.max_neighbors, self.replicate)

    def describe(self) -> dict[str, Any]:
        """Columns that describe the run in derived tables."""
        return {"run": self.identity, "condition": self.label, "order": self.order,
                "max_neighbors": self.max_neighbors, "alpha": self.alpha, "replicate": self.replicate}


@dataclass(frozen=True)
class Catalogue:
    """The plan last written by the execution, and the state of its runs on disk.

    Attributes
    ----------
    results_dir : Path
        Results root.
    written_at : str
        When the plan was written.
    experiments : Mapping[str, ExperimentRecord]
        By name, in priority order.
    conditions : Mapping[str, ConditionRecord]
        By identity.
    runs : Mapping[str, RunRecord]
        By identity.
    """

    results_dir: Path
    written_at: str
    experiments: Mapping[str, ExperimentRecord]
    conditions: Mapping[str, ConditionRecord]
    runs: Mapping[str, RunRecord]
    _complete: dict[str, bool] = field(default_factory=dict[str, bool], repr=False, compare=False)

    @classmethod
    def read(cls, results_dir: Path) -> "Catalogue":
        """Read the plan of ``results_dir``.

        Raises
        ------
        FileNotFoundError
            When no plan was written (``run.py`` writes it, even with ``--list``).
        ValueError
            When the plan was made by another protocol or index version.
        """
        plan = read_plan(results_dir)
        if plan is None:
            raise FileNotFoundError(f"no plan in {results_dir}; run `python run.py --list` to write it.")
        if (plan["protocol_version"], plan["core_version"]) != (PROTOCOL_VERSION, CORE_VERSION):
            raise ValueError("the stored plan comes from another version; run `python run.py --list`.")
        experiments = {entry["name"]: ExperimentRecord(
            entry["name"], entry["question"], tuple(entry["hypotheses"]), entry["priority"], entry["kind"],
            entry["droppable"], tuple(entry["fractions"]), tuple(entry["runs"]))
            for entry in sorted(plan["experiments"], key=lambda entry: (entry["priority"], entry["name"]))}
        conditions = {entry["identity"]: ConditionRecord(
            entry["identity"], _condition(entry["condition"]), entry["data_seed"],
            entry["dataset_fingerprint"], entry["base"], entry["queries"]) for entry in plan["conditions"]}
        runs: dict[str, RunRecord] = {}
        for entry in plan["runs"]:
            spec = entry["spec"]
            measurements = spec.get("measurements", ())
            runs[entry["identity"]] = RunRecord(
                entry["identity"], entry["fingerprint"], spec["run"], entry["condition_identity"],
                _condition(spec["condition"]), float(spec["alpha"]), int(spec["replicate"]),
                int(spec["max_neighbors"]), spec["order"],
                tuple(float(m["fraction"]) for m in measurements),
                tuple(tuple(int(ef) for ef in m["ef_grid"]) for m in measurements),
                tuple(entry["experiments"]))
        return cls(results_dir, plan["written_at"], MappingProxyType(experiments),
                   MappingProxyType(conditions), MappingProxyType(runs))

    def runs_of(self, experiment: str) -> tuple[RunRecord, ...]:
        """Return the runs of an experiment."""
        return tuple(self.runs[identity] for identity in self.experiments[experiment].runs)

    def is_complete(self, run: RunRecord) -> bool:
        """Return whether the run's folder holds a current result."""
        if run.identity not in self._complete:
            directory = job_directory(self.results_dir, JOBS, run.identity)
            self._complete[run.identity] = status(directory, run.fingerprint) is Status.COMPLETE
        return self._complete[run.identity]

    def missing(self, experiments: Iterable[str]) -> tuple[RunRecord, ...]:
        """Return the runs of the experiments that are not complete."""
        wanted = {identity for name in experiments for identity in self.experiments[name].runs}
        return tuple(self.runs[identity] for identity in sorted(wanted) if not self.is_complete(self.runs[identity]))

    def complete_runs(self) -> tuple[RunRecord, ...]:
        """Return every complete run, simulations first."""
        done = [run for run in self.runs.values() if self.is_complete(run)]
        return tuple(sorted(done, key=lambda run: (run.kind != "simulation", run.identity)))


@dataclass(frozen=True, eq=False)
class ConditionData:
    """A condition's stored outputs with the labels of its dataset.

    Attributes
    ----------
    record : ConditionRecord
        The planned condition.
    labels : Labels
        Class of every dataset row (ids are in dataset numbering).
    base_ids, query_ids : Ids
        Selected rows.
    exact_ids : Ids
        Exact top-100 of each query, shape ``(queries, 100)``.
    exact_distances : NDArray[float32]
        Their distances.
    class_exact_ids : Ids
        Exact top-10 within the query's class, ``-1`` where the class is smaller.
    sample_distances : NDArray[float32]
        Sorted distances from each query to the shared entry-rank sample,
        shape ``(queries, R)``.
    """

    record: ConditionRecord
    labels: Labels
    base_ids: Ids
    query_ids: Ids
    exact_ids: Ids
    exact_distances: NDArray[float32]
    class_exact_ids: Ids
    sample_distances: NDArray[float32]

    @property
    def query_labels(self) -> Labels:
        """Class of each query."""
        return self.labels[self.query_ids]


@dataclass(frozen=True, eq=False)
class MeasurementData:
    """What a build stored at one measurement point.

    Attributes
    ----------
    fraction : float
        Fraction of the base inserted.
    inserted : Ids
        Dataset ids of the inserted nodes, in insertion order.
    exact_ids, exact_distances, class_exact_ids
        Exact answers among the inserted part (the condition's at the full base).
    top_layers : NDArray[int8]
        Top layer of each inserted node.
    ef_grid : tuple[int, ...]
        ``ef`` values searched.
    arrays : Arrays
        Every array of the point, without its ``m<i>_`` prefix.
    """

    fraction: float
    inserted: Ids
    exact_ids: Ids
    exact_distances: NDArray[float32]
    class_exact_ids: Ids
    top_layers: NDArray[int8]
    ef_grid: tuple[int, ...]
    arrays: Arrays

    @property
    def searches(self) -> tuple[str, ...]:
        """Searches stored at this point: the normal one, and the controls when measured."""
        return tuple(name for name in SEARCHES if f"{name}_ids" in self.arrays)


@dataclass(frozen=True, eq=False)
class BuildData:
    """A build's stored outputs.

    Attributes
    ----------
    record : RunRecord
        The planned run.
    node_ids : Ids
        Dataset id of each node, in insertion order.
    measurements : tuple[MeasurementData, ...]
        One per measurement point, by increasing fraction.
    counters : Arrays
        ``build_*`` arrays (final construction counters).
    """

    record: RunRecord
    node_ids: Ids
    measurements: tuple[MeasurementData, ...]
    counters: Arrays


def read_condition(catalogue: Catalogue, identity: str, data_dir: Path) -> ConditionData:
    """Read a condition and the labels of its dataset.

    Raises
    ------
    ValueError
        When the dataset no longer has the fingerprint the condition was computed from.
    """
    record = catalogue.conditions[identity]
    arrays = load_arrays(job_directory(catalogue.results_dir, CONDITIONS, identity))
    condition = record.condition
    dataset = source(condition.dataset).load(data_dir, np.random.default_rng(record.data_seed),
                                             **condition.dataset_params)
    if dataset.fingerprint != record.dataset_fingerprint:
        raise ValueError(f"dataset {dataset.name} changed since condition {identity} was computed.")
    return ConditionData(record, np.asarray(dataset.labels), arrays["base_ids"], arrays["query_ids"],
                         arrays["exact_ids"], arrays["exact_distances"], arrays["class_exact_ids"],
                         arrays["sample_distances"])


def read_build(catalogue: Catalogue, run: RunRecord, condition: ConditionData) -> BuildData:
    """Read a complete build, one ``MeasurementData`` per measurement point."""
    arrays = load_arrays(job_directory(catalogue.results_dir, JOBS, run.identity))
    node_ids: Ids = arrays["node_ids"]
    measurements: list[MeasurementData] = []
    for position, fraction in enumerate(run.fractions):
        prefix = f"m{position}_"
        own = {key.removeprefix(prefix): value for key, value in arrays.items() if key.startswith(prefix)}
        top_layers: NDArray[int8] = own["top_layers"]
        if "exact_ids" in own:
            exact = (own["exact_ids"], own["exact_distances"], own["class_exact_ids"])
        else:
            exact = (condition.exact_ids, condition.exact_distances, condition.class_exact_ids)
        if len(own["search_ids"]) != len(run.ef_grids[position]):
            raise ValueError(f"run {run.identity}: the stored searches do not match the planned grid.")
        measurements.append(MeasurementData(fraction, node_ids[:len(top_layers)], *exact, top_layers,
                                            run.ef_grids[position], own))
    counters = {key: value for key, value in arrays.items() if key.startswith("build_")}
    return BuildData(run, node_ids, tuple(measurements), counters)


def read_promoted(catalogue: Catalogue, run: RunRecord) -> tuple[Labels, NDArray[int32]]:
    """Read a simulation: the classes and the promoted nodes per class and layer ``>= 1``."""
    arrays = load_arrays(job_directory(catalogue.results_dir, JOBS, run.identity))
    return arrays["classes"], arrays["promoted"]


def read_top_layers(catalogue: Catalogue, run: RunRecord) -> tuple[Ids, NDArray[int8]]:
    """Read only the node ids and the top layers at the last measurement point of a build."""
    path = job_directory(catalogue.results_dir, JOBS, run.identity) / "arrays.npz"
    with np.load(path) as archive:
        return archive["node_ids"], archive[f"m{len(run.fractions) - 1}_top_layers"]


def pairs(runs: Iterable[RunRecord], baseline: float = 0.0) -> list[tuple[RunRecord, RunRecord]]:
    """Pair every run with the run of the same replicate at the baseline ``alpha``.

    Parameters
    ----------
    runs : Iterable[RunRecord]
        Runs of one kind.
    baseline : float, default 0.0
        ``alpha`` of the reference.

    Returns
    -------
    list[tuple[RunRecord, RunRecord]]
        ``(run, reference)`` for every run with another ``alpha`` whose
        reference is among ``runs``, ordered by condition, order, ``M``,
        ``alpha`` and replicate.
    """
    chosen = list(runs)
    references = {run.pair_key: run for run in chosen if run.alpha == baseline}
    found = [(run, references[run.pair_key]) for run in chosen
             if run.alpha != baseline and run.pair_key in references]
    return sorted(found, key=lambda pair: (pair[0].label, pair[0].order, pair[0].max_neighbors,
                                           pair[0].alpha, pair[0].replicate))


def _condition(entry: Mapping[str, Any]) -> Condition:
    return Condition(entry["dataset"], entry["transform"], entry["transform_params"], entry["dataset_params"])
