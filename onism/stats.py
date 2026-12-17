"""Exact binomial (Clopper-Pearson) bounds, standard library only.

For k successes in n trials and a tail probability alpha:

* the lower bound L solves  P(X >= k | p = L) = alpha   (L = 0 when k = 0),
* the upper bound U solves  P(X <= k | p = U) = alpha   (U = 1 when k = n).

`cp_lower(k, n, 0.025)` is a one-sided 97.5% lower bound and also the lower end of the two-sided 95% interval.
Both are found by bisection on the binomial tail, which is monotone in p, so the answer is exact up to the
stated tolerance. The tests check the defining equations, not only a table of remembered values.
"""

import math
from functools import lru_cache

from .errors import ConfigError

TOLERANCE = 1e-13


def _check(k, n, alpha):
    if not isinstance(k, int) or not isinstance(n, int) or isinstance(k, bool) or isinstance(n, bool):
        raise ConfigError(f"k and n must be integers, got {k!r} and {n!r}")
    if n < 1 or k < 0 or k > n:
        raise ConfigError(f"need 0 <= k <= n and n >= 1, got k={k}, n={n}")
    if not 0.0 < alpha < 0.5:
        raise ConfigError(f"alpha must be in (0, 0.5), got {alpha!r}")


def _log_comb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binom_pmf(k, n, p):
    """P(X = k) for X ~ Binomial(n, p)."""
    if not 0.0 <= p <= 1.0:
        raise ConfigError(f"p must be in [0, 1], got {p!r}")
    if p == 0.0:
        return 1.0 if k == 0 else 0.0
    if p == 1.0:
        return 1.0 if k == n else 0.0
    return math.exp(_log_comb(n, k) + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_sf_ge(k, n, p):
    """P(X >= k)."""
    return min(1.0, math.fsum(binom_pmf(i, n, p) for i in range(k, n + 1)))


def binom_cdf_le(k, n, p):
    """P(X <= k)."""
    return min(1.0, math.fsum(binom_pmf(i, n, p) for i in range(0, k + 1)))


def cp_lower(k, n, alpha):
    """Clopper-Pearson lower bound: the p at which P(X >= k) equals alpha."""
    _check(k, n, alpha)  # before the cache: True == 1 and 1.0 == 1 would otherwise hit a cached entry unchecked
    return _cp_lower(k, n, alpha)


def cp_upper(k, n, alpha):
    """Clopper-Pearson upper bound: the p at which P(X <= k) equals alpha."""
    _check(k, n, alpha)
    return _cp_upper(k, n, alpha)


@lru_cache(maxsize=None)
def _cp_lower(k, n, alpha):
    if k == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while hi - lo > TOLERANCE:
        mid = (lo + hi) / 2.0
        if binom_sf_ge(k, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


@lru_cache(maxsize=None)
def _cp_upper(k, n, alpha):
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > TOLERANCE:
        mid = (lo + hi) / 2.0
        if binom_cdf_le(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def min_scored_calls(tau, alpha):
    """The smallest n for which a perfect score (n of n) has an exact lower bound of at least tau.

    A perfect score is the best a sample can do, and its bound is alpha ** (1 / n), so a replay of fewer calls than
    this can never reach tau whatever the model answers. Needs 0 < tau < 1: no finite sample bounds a rate at 1.
    """
    if not 0.0 < tau < 1.0:
        raise ConfigError(f"tau must be in (0, 1) for a lower bound to be able to reach it, got {tau!r}")
    if not 0.0 < alpha < 0.5:
        raise ConfigError(f"alpha must be in (0, 0.5), got {alpha!r}")
    # cp_lower(n, n, alpha) = alpha ** (1 / n) rises with n, so search by doubling and then bisection
    hi = 2
    while cp_lower(hi, hi, alpha) < tau:
        hi *= 2
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cp_lower(mid, mid, alpha) >= tau:
            hi = mid
        else:
            lo = mid + 1
    return lo


def quantile(sorted_values, q):
    """Linear-interpolation quantile of an already sorted list (the usual 'type 7' definition)."""
    if not sorted_values:
        raise ConfigError("quantile of an empty list")
    if not 0.0 <= q <= 1.0:
        raise ConfigError(f"q must be in [0, 1], got {q!r}")
    pos = (len(sorted_values) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (pos - lower)
