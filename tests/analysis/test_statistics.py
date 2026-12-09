"""Statistics of PLANNING.md §9 against the worked examples of the plan."""

import math

import numpy as np
import pytest

from src.analysis.statistics import (Paired, class_bootstrap, detectable_effect, equivalence, holm,
                                     non_inferiority, paired, relevance, significance_threshold, superiority,
                                     t_quantile, weighted_slope)


def with_moments(mean: float, sd: float, count: int) -> np.ndarray:
    """Values with an exact mean and sample standard deviation."""
    values = np.random.default_rng(0).normal(size=count)
    values = (values - values.mean()) / values.std(ddof=1)
    return mean + sd * values


def test_paired_interval() -> None:
    # Section 9.2: B = 10, mean 0.6, s_D 0.4 gives [0.31, 0.89].
    summary = paired(with_moments(0.6, 0.4, 10))
    assert (summary.low, summary.high) == (pytest.approx(0.314, abs=1e-3), pytest.approx(0.886, abs=1e-3))
    assert summary.effect == pytest.approx(1.5)
    assert paired(np.array([1.0, math.nan])).count == 1


def test_holm() -> None:
    # Section 9.4: 0.004 and 0.011 are significant, 0.030 and 0.20 are not.
    adjusted, significant = holm(np.array([0.030, 0.004, 0.20, 0.011]), 0.05)
    assert significant.tolist() == [False, True, False, True]
    np.testing.assert_allclose(adjusted, [0.06, 0.016, 0.20, 0.033])


@pytest.mark.parametrize(("sd", "count", "threshold", "effect"),
                         [(0.2, 5, 0.31, 0.40), (0.2, 10, 0.17, 0.23), (0.4, 5, 0.63, 0.79), (0.4, 10, 0.34, 0.45)])
def test_threshold_and_power(sd: float, count: int, threshold: float, effect: float) -> None:
    # Section 9.6, strictest Holm step a = 0.0125.
    assert significance_threshold(sd, count, 0.0125) == pytest.approx(threshold, abs=0.01)
    assert detectable_effect(sd, count, 0.0125) == pytest.approx(effect, abs=0.01)
    assert t_quantile(0.9875, 9) == pytest.approx(2.69, abs=0.01)


def test_one_sided_tests() -> None:
    gain = paired(with_moments(0.01, 0.004, 10))
    assert superiority(gain) < 0.001 and superiority(gain, greater=False) > 0.999
    # A gain of 1 point with s_D = 0.4 points clears a 0.5-point margin; one of 0.6 points does not.
    assert superiority(gain, margin=0.005) < 0.01
    assert superiority(paired(with_moments(0.006, 0.004, 10)), margin=0.005) > 0.2
    # Testing against a margin is testing the differences minus the margin against zero.
    values = with_moments(0.01, 0.004, 10)
    assert superiority(paired(values), margin=0.005) == pytest.approx(superiority(paired(values - 0.005)))
    assert non_inferiority(paired(with_moments(-0.001, 0.002, 10)), 0.005) < 0.001
    assert non_inferiority(paired(with_moments(-0.006, 0.002, 10)), 0.005) > 0.5
    assert equivalence(paired(with_moments(0.0, 0.005, 10)), 0.03) < 0.001
    assert equivalence(paired(with_moments(0.05, 0.005, 10)), 0.03) > 0.5
    assert math.isnan(superiority(Paired(1, 0.1, math.nan, math.nan, math.nan, math.nan, math.nan, 1.0)))


def test_relevance() -> None:
    assert relevance(0.006, 0.01, 0.005) == "relevant gain"
    assert relevance(-0.01, -0.006, 0.005) == "relevant loss"
    assert relevance(-0.004, 0.004, 0.005) == "negligible"
    assert relevance(-0.001, 0.008, 0.005) == "inconclusive"


def test_weighted_slope_and_bootstrap() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0])
    assert weighted_slope(x, 2 * x + 1, np.ones(4)) == pytest.approx(2.0)
    assert math.isnan(weighted_slope(np.ones(3), np.arange(3.0), np.ones(3)))
    low, high = class_bootstrap(np.full((3, 50), 0.2), np.ones(50))
    assert low == pytest.approx(0.2) and high == pytest.approx(0.2)
