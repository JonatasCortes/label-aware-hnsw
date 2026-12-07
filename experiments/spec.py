"""Fixed description of an experiment: dataset, index settings, studies and seeds."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import numpy as np

from src.config import IndexConfig
from src.core.types import LabeledVectors, Labels
from src.evaluation.benchmark import BenchmarkSettings

RESULTS_ROOT = Path("results")


class Axis(Enum):
    """What a study varies, which tells how its results are laid out on a plot."""

    CLASSES = "classes"
    BASE_SIZE = "base_size"
    IMBALANCE = "imbalance"


@dataclass(frozen=True)
class Condition:
    """One point of an experiment: how the data is prepared before the benchmark.

    The preparation order is always: choose the classes, apply the long tail,
    separate the queries and shuffle. The same condition is run once and shared
    by every study that lists it.

    Attributes
    ----------
    classes : int | None, default None
        Number of classes drawn with ``select_classes``, or ``None`` for every
        class of the dataset. Asking for as many classes as the dataset has is
        an error: that is ``None``.
    tail_ratio : float | None, default None
        Ratio between the largest and the smallest class applied with
        ``make_long_tail``, or ``None`` to keep the natural class sizes.
    base_fractions : tuple[float, ...], default (1.0,)
        Fractions of the base at which the index is measured, see
        ``BenchmarkSettings.base_fractions``.
    """

    classes: int | None = None
    tail_ratio: float | None = None
    base_fractions: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        if self.classes is not None and self.classes < 3:
            raise ValueError(
                "classes must be at least 3, one per class group.")
        if self.tail_ratio is not None and self.tail_ratio < 1:
            raise ValueError("tail_ratio must be at least 1.")
        fractions = self.base_fractions
        if (not fractions or fractions[0] <= 0.0 or fractions[-1] != 1.0
                or any(later <= earlier
                       for earlier, later in zip(fractions, fractions[1:]))):
            raise ValueError(
                "base_fractions must be strictly increasing, positive and end in 1.")

    @property
    def key(self) -> str:
        """Return the name of the condition, used in file names and tables."""
        classes = "all" if self.classes is None else str(self.classes)
        tail = "natural" if self.tail_ratio is None else f"{self.tail_ratio:g}"
        fractions = ("" if self.base_fractions == (1.0,) else
                     "_base" + "-".join(f"{f:g}" for f in self.base_fractions))
        return f"classes-{classes}_tail-{tail}{fractions}"


@dataclass(frozen=True)
class Study:
    """A named list of conditions that answers one question.

    Attributes
    ----------
    name : str
        Short name, used in file names.
    question : str
        What the study tries to find out.
    axis : Axis
        What varies between its conditions.
    conditions : tuple[Condition, ...]
        Conditions of the study, in the order they are reported.
    """

    name: str
    question: str
    axis: Axis
    conditions: tuple[Condition, ...]

    def __post_init__(self) -> None:
        if not self.conditions:
            raise ValueError("a study needs at least one condition.")
        keys = [condition.key for condition in self.conditions]
        if len(set(keys)) != len(keys):
            raise ValueError(f"study {self.name} repeats a condition.")


@dataclass(frozen=True)
class ExperimentSpec:
    """Everything fixed about the experiments of one dataset.

    Nothing here is read from the command line: reproducing an experiment
    means running the same code. The seeds and the studies are chosen before
    seeing any result and are not changed afterwards.

    Attributes
    ----------
    name : str
        Name of the dataset, used as the results folder.
    load_base : Callable[[int], LabeledVectors]
        Loads the vectors to index, given the seed (only synthetic data uses it).
    index : IndexConfig
        Index settings shared by every algorithm.
    settings : BenchmarkSettings
        Values of ``k`` and candidate list sizes. Its ``base_fractions`` are
        ignored: each condition has its own, see ``settings_for``.
    seeds : tuple[int, ...]
        Seeds of every condition, the same for all of them.
    studies : tuple[Study, ...]
        Studies to run, in order.
    load_queries : Callable[[int], LabeledVectors] | None, default None
        Loads a separate query set (such as an official test split). When
        ``None``, ``query_fraction`` of each class is held out from the base.
    query_fraction : float | None, default None
        Fraction of each class held out as queries. Exactly one of
        ``load_queries`` and ``query_fraction`` must be given.
    workers : int, default 2
        Processes used per run, see ``run_benchmark``. Does not change results.
    max_queries : int | None, default None
        Target number of queries per run, drawn with the same number per
        class: ``max_queries // classes`` of each and at least one, so the
        total exceeds it when there are more classes than that. ``None``
        uses every query.
    """

    name: str
    load_base: Callable[[int], LabeledVectors]
    index: IndexConfig
    settings: BenchmarkSettings
    seeds: tuple[int, ...]
    studies: tuple[Study, ...]
    load_queries: Callable[[int], LabeledVectors] | None = None
    query_fraction: float | None = None
    workers: int = 2
    max_queries: int | None = None

    def __post_init__(self) -> None:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError(
                "seeds must be non-empty and without repetitions.")
        if not self.studies:
            raise ValueError("an experiment needs at least one study.")
        names = [study.name for study in self.studies]
        if len(set(names)) != len(names):
            raise ValueError("study names must be unique.")
        if (self.load_queries is None) == (self.query_fraction is None):
            raise ValueError(
                "give exactly one of load_queries and query_fraction.")
        if self.workers < 1:
            raise ValueError("workers must be at least 1.")
        if self.max_queries is not None and self.max_queries < 1:
            raise ValueError("max_queries must be at least 1.")

    @property
    def conditions(self) -> tuple[Condition, ...]:
        """Return the distinct conditions of all studies, in order of appearance."""
        distinct: dict[str, Condition] = {}
        for study in self.studies:
            for condition in study.conditions:
                distinct.setdefault(condition.key, condition)
        return tuple(distinct.values())

    def settings_for(self, condition: Condition) -> BenchmarkSettings:
        """Return the benchmark settings of a condition (its own base fractions)."""
        return replace(self.settings, base_fractions=condition.base_fractions)

    def fingerprint(self, condition: Condition) -> str:
        """Return a short hash of everything that changes the result of a run.

        It covers the dataset name, index, settings, query rules and
        condition, but not the seed, the number of workers or the content of
        the data files. A saved run whose fingerprint differs from the current
        one must not be reused.
        """
        text = repr((self.name, self.index, self.settings_for(condition),
                     self.query_fraction, self.max_queries, condition))
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def check_plan(self, labels: Labels) -> None:
        """Fail before running anything when a condition cannot be built.

        Parameters
        ----------
        labels : Labels
            Class of every vector of the base, before any preparation.

        Raises
        ------
        ValueError
            Listing every problem found, so they are fixed in one go.
        """
        classes, sizes = np.unique(labels, return_counts=True)
        total, smallest = len(classes), int(sizes.min())
        problems: list[str] = []
        for study in self.studies:
            for condition in study.conditions:
                where = f"{study.name} / {condition.key}"
                if condition.classes is not None:
                    if condition.classes > total:
                        problems.append(
                            f"{where}: asks for {condition.classes} classes, "
                            f"the dataset has {total}.")
                    elif condition.classes == total:
                        problems.append(
                            f"{where}: asks for every class, use None.")
                if condition.tail_ratio is not None and condition.tail_ratio > smallest:
                    problems.append(
                        f"{where}: tail ratio {condition.tail_ratio:g} needs "
                        f"classes of at least that size, the smallest has {smallest}.")
        if problems:
            raise ValueError("invalid experiment plan:\n- " +
                             "\n- ".join(problems))
