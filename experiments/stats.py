"""Small statistics helpers with no third-party dependency."""

import math
from collections import defaultdict
from collections.abc import Sequence


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean and the sample standard deviation of the values.

    The deviation is 0 for a single value.
    """
    if not values:
        raise ValueError("values must not be empty.")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def wilcoxon_p(differences: Sequence[float]) -> float | None:
    """Two-sided exact p-value of the Wilcoxon signed-rank test.

    Tests whether paired differences are centered at zero. Zeros are
    dropped and tied magnitudes share their average rank. The distribution
    is computed exactly, which is cheap for the few seeds used here.

    Parameters
    ----------
    differences : Sequence[float]
        Paired differences, one per seed.

    Returns
    -------
    float | None
        The p-value, or ``None`` when every difference is zero.
    """
    nonzero = [value for value in differences if value != 0.0]
    if not nonzero:
        return None
    doubled_ranks = _doubled_ranks([abs(value) for value in nonzero])
    observed = sum(rank for value, rank in zip(nonzero, doubled_ranks)
                   if value > 0)

    counts: dict[int, int] = {0: 1}
    for rank in doubled_ranks:
        updated: defaultdict[int, int] = defaultdict(int)
        for total, ways in counts.items():
            updated[total] += ways
            updated[total + rank] += ways
        counts = dict(updated)

    lower = sum(ways for total, ways in counts.items() if total <= observed)
    upper = sum(ways for total, ways in counts.items() if total >= observed)
    return min(1.0, 2.0 * min(lower, upper) / 2 ** len(nonzero))


def _doubled_ranks(magnitudes: Sequence[float]) -> list[int]:
    """Average ranks multiplied by two, so ties still give integers."""
    order = sorted(range(len(magnitudes)), key=lambda index: magnitudes[index])
    ranks = [0] * len(magnitudes)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and math.isclose(
                magnitudes[order[stop + 1]], magnitudes[order[start]],
                rel_tol=1e-9, abs_tol=1e-12):
            stop += 1
        for position in range(start, stop + 1):
            ranks[order[position]] = (start + 1) + (stop + 1)
        start = stop + 1
    return ranks
