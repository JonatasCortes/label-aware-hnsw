"""Who counts and how much: class sizes, size ranges, the tail, and query weights (PROTOCOL.md §7.5).

Every per-query value becomes one number per build through an **aggregate**:
a group of queries (all, the tail, or one size range) and a weighting. A
query of class ``c`` gets weight ``n_c^beta / m_c``, where ``n_c`` is the
class size in the inserted base and ``m_c`` the number of queries of the
class: ``beta = 0`` is the macro aggregate (every class counts equally),
``beta = 1`` the micro one (queries follow the data). Size ranges and the
tail are computed on the inserted base, so a measurement after 10% of the
insertion uses the class sizes of that 10%; queries of classes not yet
inserted are left out.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy import float64, int64
from numpy.typing import NDArray

from src.datasets import tail_classes
from src.protocol.constants import BETAS, SIZE_RANGES

MICRO = 1.0
MACRO = 0.0
ALL = "all"
TAIL = "tail"


def range_names() -> tuple[str, ...]:
    """Names of the fixed size ranges, such as ``"2-3"`` and ``"256+"``."""
    return tuple(f"{low}+" if high is None else f"{low}-{high}" for low, high in SIZE_RANGES)


def size_range(sizes: NDArray[np.integer]) -> NDArray[np.intp]:
    """Index of the size range of each class size, ``-1`` below the first range."""
    lows = np.array([low for low, _ in SIZE_RANGES])
    index: NDArray[np.intp] = np.searchsorted(lows, sizes, side="right") - 1
    return index


@dataclass(frozen=True, eq=False)
class Aggregates:
    """The aggregates of one measurement point and the weight each gives to each query.

    Attributes
    ----------
    groups : tuple[str, ...]
        Group of each aggregate: ``"all"``, ``"tail"`` or a range name.
    betas : tuple[float, ...]
        Weighting exponent of each aggregate.
    weights : NDArray[float64]
        Shape ``(aggregates, queries)``; zero outside the group and for
        queries of classes absent from the inserted base.
    class_sizes : NDArray[int64]
        Inserted-base size of each query's class (0 when absent).
    """

    groups: tuple[str, ...]
    betas: tuple[float, ...]
    weights: NDArray[float64]
    class_sizes: NDArray[int64]

    @classmethod
    def of(cls, base_labels: NDArray[int64], query_labels: NDArray[int64]) -> "Aggregates":
        """Make the aggregates for a base and its queries.

        Every group gets the micro and macro weightings; the group of all
        queries also gets every ``beta`` of the plan (Section 7.4, F8).

        Parameters
        ----------
        base_labels : NDArray[int64]
            Class of every inserted base vector.
        query_labels : NDArray[int64]
            Class of every query.
        """
        classes, sizes = np.unique(base_labels, return_counts=True)
        position = np.clip(np.searchsorted(classes, query_labels), 0, len(classes) - 1)
        present = classes[position] == query_labels
        query_sizes = np.where(present, sizes[position], 0).astype(int64)
        _, inverse, per_class = np.unique(query_labels, return_inverse=True, return_counts=True)
        queries_of_class = np.where(present, per_class[inverse], 1)
        in_tail = present & np.isin(query_labels, tail_classes(base_labels))
        ranges = np.where(present, size_range(query_sizes), -1)

        members: list[tuple[str, NDArray[np.bool_]]] = [(ALL, present), (TAIL, in_tail)]
        members += [(name, ranges == index) for index, name in enumerate(range_names())]
        groups: list[str] = []
        betas: list[float] = []
        rows: list[NDArray[float64]] = []
        for group, member in members:
            extra = [beta for beta in BETAS if beta not in (MACRO, MICRO)] if group == ALL else []
            for beta in (MACRO, MICRO, *extra):
                weight = np.where(member, np.power(np.maximum(query_sizes, 1), beta) / queries_of_class, 0.0)
                groups.append(group)
                betas.append(beta)
                rows.append(weight)
        return cls(tuple(groups), tuple(betas), np.vstack(rows), query_sizes)

    def __len__(self) -> int:
        return len(self.groups)

    def mean(self, values: NDArray[Any], eligible: NDArray[np.bool_] | None = None) -> NDArray[float64]:
        """Weighted mean of per-query values for every aggregate.

        Parameters
        ----------
        values : NDArray
            Shape ``(..., queries)``.
        eligible : NDArray[bool], optional
            Same shape; queries where the value is defined. Each aggregate
            is normalised over its eligible queries only.

        Returns
        -------
        NDArray[float64]
            Shape ``(..., aggregates)``; ``nan`` where no query is eligible.
        """
        values = np.asarray(values, dtype=float64)
        mask = np.ones(values.shape, dtype=float64) if eligible is None else eligible.astype(float64)
        numerator = np.where(mask > 0, values, 0.0) @ self.weights.T
        denominator = mask @ self.weights.T
        with np.errstate(invalid="ignore", divide="ignore"):
            result: NDArray[float64] = np.where(denominator > 0, numerator / denominator, np.nan)
        return result

    def counts(self, eligible: NDArray[np.bool_] | None = None) -> NDArray[int64]:
        """Number of (eligible) queries in each aggregate."""
        inside = (self.weights > 0).astype(int64)
        if eligible is None:
            return inside.sum(axis=1)
        result: NDArray[int64] = eligible.astype(int64) @ inside.T
        return result

    def median(self, values: NDArray[Any]) -> NDArray[float64]:
        """Weighted median of one per-query value for every aggregate (lower median on ties)."""
        order = np.argsort(values, kind="stable")
        sorted_values = np.asarray(values, dtype=float64)[order]
        result = np.full(len(self), np.nan)
        for position, weight in enumerate(self.weights[:, order]):
            total = weight.sum()
            if total > 0:
                result[position] = sorted_values[np.searchsorted(np.cumsum(weight), total / 2)]
        return result
