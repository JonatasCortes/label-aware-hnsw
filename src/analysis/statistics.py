"""Statistics over builds: paired differences, intervals, tests, Holm, relevance, power (PLANNING.md §9).

The experimental unit is the build. Every function here takes one number per
replicate (a paired difference ``D_s = estimate(alpha, s) - estimate(0, s)``,
or the logarithm of a ratio) and never per-query values; the class bootstrap
is the only exception and is descriptive.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy import float64
from numpy.typing import NDArray
from scipy import stats  # pyright: ignore[reportMissingTypeStubs]

_BOOTSTRAP_DRAWS = 2_000


def t_quantile(probability: float, degrees: int) -> float:
    """Quantile of Student's t distribution."""
    return float(stats.t.ppf(probability, degrees))  # pyright: ignore[reportUnknownMemberType]


def _t_cdf(value: float, degrees: int) -> float:
    return float(stats.t.cdf(value, degrees))  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class Paired:
    """Summary of the paired differences of one contrast.

    Attributes
    ----------
    count : int
        Replicates ``B``.
    mean, sd, se : float
        ``D̄``, ``s_D`` and ``s_D / √B``.
    low, high : float
        Two-sided 95% t interval.
    effect : float
        Standardised paired effect ``d_z = D̄ / s_D``.
    positive : float
        Fraction of replicates with ``D_s > 0``.
    """

    count: int
    mean: float
    sd: float
    se: float
    low: float
    high: float
    effect: float
    positive: float


def paired(differences: NDArray[np.floating], level: float = 0.95) -> Paired:
    """Summarise paired differences with a two-sided t interval (PLANNING.md §9.2).

    Missing values (``nan``) are dropped. With fewer than two values the
    spread and the interval are ``nan``.

    Examples
    --------
    ``B = 10``, ``D̄ = 0.6``, ``s_D = 0.4`` give the interval ``[0.31, 0.89]``.
    """
    values = np.asarray(differences, dtype=float64)
    values = values[np.isfinite(values)]
    count = len(values)
    if count == 0:
        return Paired(0, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)
    mean = float(values.mean())
    positive = float((values > 0).mean())
    if count < 2:
        return Paired(count, mean, math.nan, math.nan, math.nan, math.nan, math.nan, positive)
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(count)
    half = t_quantile(0.5 + level / 2, count - 1) * se
    effect = mean / sd if sd > 0 else math.nan
    return Paired(count, mean, sd, se, mean - half, mean + half, effect, positive)


def one_sided_bound(summary: Paired, level: float, lower: bool = True) -> float:
    """Lower (or upper) bound of the one-sided interval at confidence ``1 - level``."""
    if summary.count < 2:
        return math.nan
    half = t_quantile(1 - level, summary.count - 1) * summary.se
    return summary.mean - half if lower else summary.mean + half


def superiority(summary: Paired, greater: bool = True, margin: float = 0.0) -> float:
    """One-sided paired t-test; returns the p-value.

    With ``margin = 0`` the null hypothesis is ``mean <= 0`` (or ``>= 0``
    when ``greater`` is false). A positive margin tests superiority over a
    relevant gain: ``H0: mean <= margin``, so passing means the gain exceeds
    the margin, not merely zero.
    """
    return _one_sided(summary, margin if greater else -margin, greater)


def non_inferiority(summary: Paired, margin: float) -> float:
    """p-value of the one-sided test of ``H0: mean <= -margin``."""
    return _one_sided(summary, -margin, True)


def equivalence(log_ratios: Paired, margin: float) -> float:
    """p-value of two one-sided tests that the ratio lies within ``[1 - margin, 1 + margin]``.

    ``log_ratios`` summarises ``ln(ratio)`` per replicate; the p-value is the
    larger of the two one-sided ones.
    """
    lower = _one_sided(log_ratios, math.log(1 - margin), True)
    upper = _one_sided(log_ratios, math.log(1 + margin), False)
    return max(lower, upper)


def _one_sided(summary: Paired, null: float, greater: bool) -> float:
    if summary.count < 2 or not summary.se > 0:
        return math.nan
    statistic = (summary.mean - null) / summary.se
    below = _t_cdf(statistic, summary.count - 1)
    return 1.0 - below if greater else below


def holm(p_values: NDArray[np.floating], level: float) -> tuple[NDArray[float64], NDArray[np.bool_]]:
    """Holm's step-down procedure (PLANNING.md §9.4).

    Parameters
    ----------
    p_values : NDArray
        One p-value per test of the family; ``nan`` counts as 1.
    level : float
        Family level.

    Returns
    -------
    tuple[NDArray[float64], NDArray[bool]]
        Adjusted p-values (in the input order) and whether each test is
        significant: the ``j``-th smallest p-value is compared with
        ``level / (m - j + 1)``, stopping at the first failure.

    Examples
    --------
    ``0.004, 0.011, 0.030, 0.20`` at 0.05: the first two are significant.
    """
    values = np.nan_to_num(np.asarray(p_values, dtype=float64), nan=1.0)
    count = len(values)
    order = np.argsort(values, kind="stable")
    scaled = np.minimum(1.0, values[order] * (count - np.arange(count)))
    adjusted = np.empty(count)
    adjusted[order] = np.maximum.accumulate(scaled)
    return adjusted, adjusted <= level


def relevance(low: float, high: float, margin: float) -> str:
    """Judge an interval against a margin of practical relevance (PLANNING.md §9.5).

    Returns
    -------
    str
        ``"relevant gain"`` or ``"relevant loss"`` when the interval lies
        entirely beyond the margin, ``"negligible"`` when it lies within
        ``±margin``, ``"inconclusive"`` otherwise (or without an interval).
    """
    if not (math.isfinite(low) and math.isfinite(high)):
        return "inconclusive"
    if low > margin:
        return "relevant gain"
    if high < -margin:
        return "relevant loss"
    if -margin <= low and high <= margin:
        return "negligible"
    return "inconclusive"


def significance_threshold(sd: float, count: int, level: float) -> float:
    """Smallest mean difference declared significant by a one-sided test: ``t(1-a, B-1) s_D / √B``."""
    return t_quantile(1 - level, count - 1) * sd / math.sqrt(count)


def detectable_effect(sd: float, count: int, level: float, power: float = 0.80) -> float:
    """Effect detected with the given power: ``(t(1-a, B-1) + t(power, B-1)) s_D / √B`` (PLANNING.md §9.6)."""
    return (t_quantile(1 - level, count - 1) + t_quantile(power, count - 1)) * sd / math.sqrt(count)


def weighted_slope(x: NDArray[np.floating], y: NDArray[np.floating], weights: NDArray[np.floating]) -> float:
    """Slope of the weighted least-squares line of ``y`` on ``x``; ``nan`` without two distinct points."""
    keep = np.isfinite(x) & np.isfinite(y) & (weights > 0)
    xs, ys, ws = (np.asarray(a, dtype=float64)[keep] for a in (x, y, weights))
    if len(np.unique(xs)) < 2:
        return math.nan
    x_mean = (ws * xs).sum() / ws.sum()
    y_mean = (ws * ys).sum() / ws.sum()
    return float((ws * (xs - x_mean) * (ys - y_mean)).sum() / (ws * (xs - x_mean) ** 2).sum())


def class_bootstrap(differences: NDArray[np.floating], weights: NDArray[np.floating], level: float = 0.95,
                    seed: int = 0) -> tuple[float, float]:
    """Descriptive interval of an aggregate when the classes are resampled (PLANNING.md §9.7).

    Parameters
    ----------
    differences : NDArray
        Per-class paired differences, shape ``(replicates, classes)``;
        classes with a missing value in any replicate are dropped.
    weights : NDArray
        Weight of each class in the aggregate (1 for macro).
    level : float, default 0.95
        Coverage of the percentile interval.
    seed : int, default 0
        Seed of the resampling.

    Returns
    -------
    tuple[float, float]
        Percentile interval of the mean over replicates of the weighted mean
        over resampled classes. Never used for decisions.
    """
    values = np.asarray(differences, dtype=float64)
    keep = np.isfinite(values).all(axis=0) & (weights > 0)
    values, chosen_weights = values[:, keep], np.asarray(weights, dtype=float64)[keep]
    if values.shape[1] == 0:
        return math.nan, math.nan
    generator = np.random.default_rng(seed)
    per_class = values.mean(axis=0)
    draws = generator.integers(0, len(per_class), size=(_BOOTSTRAP_DRAWS, len(per_class)))
    sampled_weights = chosen_weights[draws]
    estimates = (per_class[draws] * sampled_weights).sum(axis=1) / sampled_weights.sum(axis=1)
    low, high = np.quantile(estimates, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)
