"""Experiments as data, the runs they expand into, and the random streams of each run.

An ``Experiment`` declares a grid (conditions x orders x ``M`` x ``alpha`` x
replicates) and what to measure. ``Experiment.builds`` and
``Experiment.simulations`` expand it into one ``BuildSpec`` or
``SimulationSpec`` per run. Each spec has a canonical JSON form, the basis of
job identity, and derives its random streams from its condition and
replicate only, never from ``alpha``, ``M`` or the order type, so runs that
differ only in those are paired: same data, same order, same random numbers.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Literal

import numpy as np

from src.protocol.constants import DEFAULT_MAX_NEIGHBORS, EF_GRID, HYPOTHESES

Number = int | float
Params = Mapping[str, Number]
Kind = Literal["index", "simulation"]

ROOT_SEED = 20_261_207
_NAME = re.compile(r"[a-z][a-z0-9_]*")


def canonical_json(value: Any) -> str:
    """Return the one JSON text of ``value``: sorted keys, no spaces.

    Parameters
    ----------
    value : Any
        JSON-compatible value.

    Returns
    -------
    str
        Text that is equal for equal values, used for identity and hashing.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _frozen_params(params: Mapping[str, object]) -> Params:
    """Copy parameters into a read-only mapping; whole numbers become int."""
    normalised: dict[str, Number] = {}
    for key in sorted(params):
        value: object = params[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"parameter {key!r} must be a number.")
        normalised[key] = int(value) if float(value).is_integer() else float(value)
    return MappingProxyType(normalised)


def replicate_range(declared: int | range) -> range:
    """Return the replicates a declaration names: ``range(n)`` for a count ``n``, the range itself otherwise."""
    return range(declared) if isinstance(declared, int) else declared


@dataclass(frozen=True, eq=False)
class Condition:
    """A dataset and the rows an experiment takes from it.

    Attributes
    ----------
    dataset : str
        Name of a dataset source.
    transform : str, default "all"
        Name of the transformation that selects base and query rows.
    transform_params : Params
        Keyword arguments of the transformation.
    dataset_params : Params
        Parameters of a generated dataset (empty for prepared ones).
    """

    dataset: str
    transform: str = "all"
    transform_params: Params = field(default_factory=dict[str, Number])
    dataset_params: Params = field(default_factory=dict[str, Number])

    def __post_init__(self) -> None:
        for name in (self.dataset, self.transform):
            if not _NAME.fullmatch(name):
                raise ValueError(f"invalid name {name!r}: use lowercase letters, digits, '_'.")
        object.__setattr__(self, "transform_params", _frozen_params(self.transform_params))
        object.__setattr__(self, "dataset_params", _frozen_params(self.dataset_params))

    def as_dict(self) -> dict[str, Any]:
        """Return the condition as plain JSON-compatible values."""
        return {"dataset": self.dataset, "dataset_params": dict(self.dataset_params),
                "transform": self.transform, "transform_params": dict(self.transform_params)}

    @property
    def key(self) -> str:
        """Canonical JSON of the condition: its identity and the root of its streams."""
        return canonical_json(self.as_dict())

    @property
    def label(self) -> str:
        """Short readable name, such as ``cifar100/matched_long_tail(ratio=10,total=10899)``."""
        def describe(name: str, params: Params) -> str:
            inside = ",".join(f"{key}={value}" for key, value in params.items())
            return f"{name}({inside})" if params else name
        return f"{describe(self.dataset, self.dataset_params)}/{describe(self.transform, self.transform_params)}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Condition) and other.key == self.key

    def __reduce__(self) -> tuple[type["Condition"], tuple[str, str, dict[str, Number], dict[str, Number]]]:
        """Pickle through plain dictionaries; read-only mappings cannot be pickled."""
        return (Condition, (self.dataset, self.transform, dict(self.transform_params),
                            dict(self.dataset_params)))

    def __hash__(self) -> int:
        return hash(self.key)


@dataclass(frozen=True)
class Measurement:
    """One point during insertion at which searches run.

    Attributes
    ----------
    fraction : float, default 1.0
        Fraction of the base inserted when the searches run; 1 is the full
        base.
    ef_grid : tuple[int, ...], default EF_GRID
        List sizes searched, increasing.
    controls : bool, default True
        Whether the no-hierarchy and best-entry controls also run.
    """

    fraction: float = 1.0
    ef_grid: tuple[int, ...] = EF_GRID
    controls: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError("fraction must be in (0, 1].")
        if not self.ef_grid or self.ef_grid[0] < 1 or list(self.ef_grid) != sorted(set(self.ef_grid)):
            raise ValueError("ef_grid must be positive, increasing and without repeats.")

    def as_dict(self) -> dict[str, Any]:
        """Return the measurement as plain JSON-compatible values."""
        return {"fraction": self.fraction, "ef_grid": list(self.ef_grid), "controls": self.controls}


FULL = Measurement()


@dataclass(frozen=True)
class Streams:
    """Seeds of the three independent random streams of one run.

    Attributes
    ----------
    data : int
        Which classes and vectors enter (subsets, long tail, synthetic draws).
    order : int
        The insertion permutation.
    policy : int
        The uniform numbers that decide the top layers.
    """

    data: int
    order: int
    policy: int

    @staticmethod
    def derive(condition: Condition, replicate: int) -> "Streams":
        """Derive the streams of a replicate of a condition.

        The condition key is hashed into the entropy of a seed sequence whose
        spawn key is the replicate index; its three children give the three
        seeds. Nothing else enters, so every ``alpha``, ``M`` and order type
        of the same replicate share all three streams.

        Parameters
        ----------
        condition : Condition
            Condition of the run.
        replicate : int
            Replicate index, from 0.

        Returns
        -------
        Streams
            Three 64-bit seeds for ``numpy.random.default_rng``.
        """
        digest = hashlib.sha256(f"{ROOT_SEED}:{condition.key}".encode()).digest()
        sequence = np.random.SeedSequence(int.from_bytes(digest[:16], "little"),
                                          spawn_key=(replicate,))
        data, order, policy = (int(child.generate_state(1, np.uint64)[0])
                               for child in sequence.spawn(3))
        return Streams(data, order, policy)


@dataclass(frozen=True)
class RunSpec:
    """What every run shares: the data, the replicate and the policy settings.

    Attributes
    ----------
    condition : Condition
        Data of the run.
    replicate : int
        Replicate index, from 0.
    alpha : float
        Strength of the class adjustment.
    max_neighbors : int
        ``M``.
    order : str
        Insertion order type.
    """

    RUN: ClassVar[str] = "run"

    condition: Condition
    replicate: int
    alpha: float
    max_neighbors: int
    order: str

    @property
    def streams(self) -> Streams:
        """Return the random streams of this run."""
        return Streams.derive(self.condition, self.replicate)

    def as_dict(self) -> dict[str, Any]:
        """Return the spec as plain JSON-compatible values, including its kind."""
        return {"run": self.RUN, "condition": self.condition.as_dict(),
                "replicate": self.replicate, "alpha": self.alpha,
                "max_neighbors": self.max_neighbors, "order": self.order}

    @property
    def key(self) -> str:
        """Canonical JSON of the spec, the basis of job identity."""
        return canonical_json(self.as_dict())


@dataclass(frozen=True)
class SimulationSpec(RunSpec):
    """One draw of the layer policy alone, on the labels of the condition, without a graph."""

    RUN: ClassVar[str] = "simulation"


@dataclass(frozen=True)
class BuildSpec(RunSpec):
    """One index build and the searches to run on it.

    Attributes
    ----------
    measurements : tuple[Measurement, ...]
        Points during insertion at which searches run, by increasing
        fraction. Builds with the same ``build_key`` in several experiments
        are the same index; execution runs them once with the union of their
        measurements.
    """

    RUN: ClassVar[str] = "build"

    measurements: tuple[Measurement, ...] = (FULL,)

    @property
    def build_key(self) -> str:
        """Canonical JSON of the index alone, without the measurements."""
        return canonical_json(super().as_dict())

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(),
                "measurements": [measurement.as_dict() for measurement in self.measurements]}


@dataclass(frozen=True)
class Experiment:
    """A question answered by a grid of runs; declared as literals in ``experiments/<name>.py``.

    Attributes
    ----------
    name : str
        Identifier, equal to the file name of the declaration.
    question : str
        The question the experiment answers, in one sentence.
    hypotheses : tuple[str, ...]
        Hypotheses addressed (docs/PROTOCOL.md §3 and §9), such as ``"M1"`` or ``"C2"``.
    priority : int
        Lower runs first.
    conditions : tuple[Condition, ...]
        Datasets and selections.
    replicates : Mapping[float, int | range]
        Replicates of each ``alpha``: a count ``n`` means replicates ``0`` to
        ``n - 1``, so smaller counts are a prefix of larger ones and stay
        paired; a ``range`` names other replicates, such as ``range(10, 20)``
        for replicates never used before.
    kind : {"index", "simulation"}, default "index"
        Build indexes and search them, or only draw the layers of the policy.
    max_neighbors : tuple[int, ...], default (16,)
        Values of ``M``.
    orders : tuple[str, ...], default ("random",)
        Insertion order types.
    measurements : tuple[Measurement, ...], default (FULL,)
        Searches of each build; empty for a simulation.
    pilot : tuple[float, ...], default ()
        ``alpha`` values run as pilot builds: the first replicate of the
        first condition, order and ``M``.
    droppable : bool, default False
        Whether the plan allows dropping the experiment when time runs out.
    """

    name: str
    question: str
    hypotheses: tuple[str, ...]
    priority: int
    conditions: tuple[Condition, ...]
    replicates: Mapping[float, int | range]
    kind: Kind = "index"
    max_neighbors: tuple[int, ...] = (DEFAULT_MAX_NEIGHBORS,)
    orders: tuple[str, ...] = ("random",)
    measurements: tuple[Measurement, ...] = (FULL,)
    pilot: tuple[float, ...] = ()
    droppable: bool = False

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"invalid experiment name {self.name!r}.")
        unknown = set(self.hypotheses) - HYPOTHESES
        if unknown:
            raise ValueError(f"unknown hypotheses {sorted(unknown)}.")
        if not self.conditions or not self.orders or not self.max_neighbors or not self.replicates:
            raise ValueError("conditions, orders, max_neighbors and replicates must not be empty.")
        for order in self.orders:
            if not _NAME.fullmatch(order):
                raise ValueError(f"invalid order name {order!r}.")
        if any(m < 2 for m in self.max_neighbors):
            raise ValueError("every M must be at least 2.")
        replicates = {float(alpha): replicate_range(declared)
                      for alpha, declared in sorted(self.replicates.items())}
        if any(not 0.0 <= alpha <= 1.0 for alpha in replicates):
            raise ValueError("alpha must be in [0, 1].")
        if any(len(chosen) == 0 or chosen.start < 0 or chosen.step != 1 for chosen in replicates.values()):
            raise ValueError("replicates must be a positive count or a non-empty range of indexes from 0, step 1.")
        object.__setattr__(self, "replicates", MappingProxyType(replicates))
        if self.kind == "simulation" and (self.measurements or self.pilot):
            raise ValueError("a simulation has no measurements and no pilot.")
        if self.kind == "index" and not self.measurements:
            raise ValueError("an index experiment needs at least one measurement.")
        fractions = [measurement.fraction for measurement in self.measurements]
        if fractions != sorted(set(fractions)):
            raise ValueError("measurements must have increasing, distinct fractions.")
        if set(map(float, self.pilot)) - set(replicates):
            raise ValueError("pilot alpha values must be among the declared ones.")

    def simulations(self) -> tuple[SimulationSpec, ...]:
        """Expand a simulation experiment into one spec per run.

        Returns
        -------
        tuple[SimulationSpec, ...]
            Runs ordered by condition, order, ``M``, ``alpha`` and replicate.
        """
        if self.kind != "simulation":
            return ()
        return tuple(SimulationSpec(condition, replicate, alpha, m, order)
                     for condition, order, m, alpha, replicate in self.__grid())

    def builds(self) -> tuple[BuildSpec, ...]:
        """Expand an index experiment into one spec per build.

        Returns
        -------
        tuple[BuildSpec, ...]
            Builds ordered by condition, order, ``M``, ``alpha`` and replicate.
        """
        if self.kind != "index":
            return ()
        return tuple(BuildSpec(condition, replicate, alpha, m, order, self.measurements)
                     for condition, order, m, alpha, replicate in self.__grid())

    def pilot_builds(self) -> tuple[BuildSpec, ...]:
        """Return the pilot builds: the first replicate of the first grid cell, for each pilot ``alpha``."""
        return tuple(BuildSpec(self.conditions[0], replicate_range(self.replicates[float(alpha)]).start,
                               float(alpha), self.max_neighbors[0], self.orders[0], self.measurements)
                     for alpha in self.pilot)

    def __grid(self) -> list[tuple[Condition, str, int, float, int]]:
        return [(condition, order, m, alpha, replicate)
                for condition in self.conditions
                for order in self.orders
                for m in self.max_neighbors
                for alpha, declared in self.replicates.items()
                for replicate in replicate_range(declared)]
