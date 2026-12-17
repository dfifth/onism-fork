"""The bounds are checked against their defining equations, evaluated a second way with exact rational arithmetic."""

from fractions import Fraction
from math import comb

import pytest

from onism.errors import ConfigError
from onism.stats import binom_cdf_le, binom_sf_ge, cp_lower, cp_upper, min_scored_calls, quantile

CASES = [(1, 10), (5, 10), (8, 10), (9, 10), (17, 20), (19, 20), (3, 7), (40, 60), (57, 60), (0, 10), (10, 10), (20, 20)]


def exact_tail_ge(k, n, p):
    """P(X >= k) with p taken as the exact rational value of the float, no logarithms involved."""
    q = Fraction(p)
    return float(sum(comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k, n + 1)))


def exact_tail_le(k, n, p):
    q = Fraction(p)
    return float(sum(comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(0, k + 1)))


@pytest.mark.parametrize("k,n", [c for c in CASES if 0 < c[0]])
def test_lower_bound_solves_its_defining_equation(k, n):
    assert exact_tail_ge(k, n, cp_lower(k, n, 0.025)) == pytest.approx(0.025, abs=1e-9)


@pytest.mark.parametrize("k,n", [c for c in CASES if c[0] < c[1]])
def test_upper_bound_solves_its_defining_equation(k, n):
    assert exact_tail_le(k, n, cp_upper(k, n, 0.025)) == pytest.approx(0.025, abs=1e-9)


def test_the_equation_check_can_fail():
    """A bound moved by one percent must not satisfy the equation, so the tests above are able to fail."""
    shifted = cp_lower(8, 10, 0.025) * 1.01
    assert abs(exact_tail_ge(8, 10, shifted) - 0.025) > 1e-4


@pytest.mark.parametrize(
    "k,n,low,high",
    [
        (5, 10, 0.1871, 0.8129),   # standard 95% exact interval, four decimals
        (8, 10, 0.4439, 0.9748),
        (17, 20, 0.6211, 0.9679),
    ],
)
def test_known_two_sided_95_intervals(k, n, low, high):
    assert cp_lower(k, n, 0.025) == pytest.approx(low, abs=5e-5)
    assert cp_upper(k, n, 0.025) == pytest.approx(high, abs=5e-5)


def test_closed_forms_at_the_edges():
    assert cp_lower(0, 10, 0.025) == 0.0
    assert cp_upper(10, 10, 0.025) == 1.0
    # all successes: L solves L**n = alpha, so L = alpha ** (1/n)
    assert cp_lower(20, 20, 0.025) == pytest.approx(0.025 ** (1 / 20), abs=1e-12)
    assert cp_lower(10, 10, 0.025) == pytest.approx(0.025 ** (1 / 10), abs=1e-12)
    # no successes: U solves (1 - U)**n = alpha
    assert cp_upper(0, 10, 0.025) == pytest.approx(1 - 0.025 ** (1 / 10), abs=1e-12)


def test_a_perfect_score_needs_seventeen_calls_to_clear_a_point_eight_bar():
    # 0.025 ** (1/n) >= 0.8 needs n >= ln(0.025) / ln(0.8) = 16.53, so 17: the reason replay samples are not tiny
    assert cp_lower(10, 10, 0.025) < 0.8 < cp_lower(20, 20, 0.025)
    assert cp_lower(16, 16, 0.025) < 0.8 <= cp_lower(17, 17, 0.025)


def test_bounds_are_ordered_and_monotone():
    for n in (5, 12, 30):
        lows = [cp_lower(k, n, 0.025) for k in range(n + 1)]
        highs = [cp_upper(k, n, 0.025) for k in range(n + 1)]
        assert lows == sorted(lows) and highs == sorted(highs)
        assert all(low <= k / n <= high for k, (low, high) in enumerate(zip(lows, highs)))


@pytest.mark.parametrize("args", [(-1, 10, 0.025), (11, 10, 0.025), (1, 0, 0.025), (1.5, 10, 0.025), (1, 10, 0.0), (1, 10, 0.5), (True, 10, 0.025)])
def test_bad_inputs_stop_the_run(args):
    with pytest.raises(ConfigError):
        cp_lower(*args)
    with pytest.raises(ConfigError):
        cp_upper(*args)


def test_tails_add_up():
    for k in range(1, 12):
        assert binom_sf_ge(k, 11, 0.3) + binom_cdf_le(k - 1, 11, 0.3) == pytest.approx(1.0, abs=1e-12)


def test_quantile_matches_the_usual_definition():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert quantile(data, 0.5) == 3.0
    assert quantile(data, 0.95) == pytest.approx(4.8)
    assert quantile(data, 0.0) == 1.0 and quantile(data, 1.0) == 5.0
    with pytest.raises(ConfigError):
        quantile([], 0.5)


def test_fewest_calls_for_a_perfect_score_to_reach_tau():
    assert min_scored_calls(0.8, 0.025) == 17          # 0.025 ** (1/17) = 0.805; 0.025 ** (1/16) = 0.794
    for tau, alpha in ((0.8, 0.025), (0.9, 0.025), (0.5, 0.05), (0.95, 0.1)):
        n = min_scored_calls(tau, alpha)
        assert n > 1
        assert cp_lower(n, n, alpha) >= tau          # n calls can reach tau ...
        assert cp_lower(n - 1, n - 1, alpha) < tau   # ... and one call fewer cannot


@pytest.mark.parametrize("tau,alpha", [(1.0, 0.025), (0.0, 0.025), (1.2, 0.025), (0.8, 0.5), (0.8, 0.0)])
def test_min_scored_calls_rejects_impossible_settings(tau, alpha):
    with pytest.raises(ConfigError):
        min_scored_calls(tau, alpha)


def test_min_scored_calls_edges():
    assert min_scored_calls(0.01, 0.025) == 1                          # one perfect call already bounds the rate above 0.01
    assert min_scored_calls(cp_lower(17, 17, 0.025), 0.025) == 17      # a bound exactly at tau counts
    assert min_scored_calls(cp_lower(17, 17, 0.025) + 1e-9, 0.025) == 18
