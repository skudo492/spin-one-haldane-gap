"""Elementary rational enclosures. No binary floats are used for decisions."""

from fractions import Fraction as F
from functools import lru_cache
from math import isqrt

Q = 10**40


def dn(x, s=Q):
    return F((x * s) // 1, s)


def up(x, s=Q):
    return -dn(-x, s)


def root(x, upper=True):
    assert isinstance(x, F) and x >= 0
    v = isqrt(x.numerator * Q**2 // x.denominator)
    return F(v + int(upper), Q)


def ratio74(x, upper=True):
    assert x >= 0
    return root(root(F(x) ** 7, upper), upper)


@lru_cache(None)
def exp_bounds(x):
    x = F(x)
    if not x:
        return F(1), F(1)
    if x < 0:
        low, h = exp_bounds(-x)
        return dn(1 / h), up(1 / low)
    if x > 1:
        a, b = exp_bounds(x / 2)
        return dn(a * a), up(b * b)
    # x in (0,1]. Use separate dyadic powers only after rounding out.
    y = z = F(1)
    for j in range(1, 44):
        y *= x / j
        z += y
    return dn(z), up(z + y * x / (44 - x))


def exp_hi(x):
    return exp_bounds(x)[1]


def exp_lo(x):
    return exp_bounds(x)[0]


def exp_m1_upper(x):
    # For steps with very small pressure losses, avoid cancellation.
    assert 0 <= x < 1
    return x + x * x / 2 + x**3 / (6 * (1 - x / 4))


def purity_upper(x):
    # 1-exp(-x) <= x-x^2/2+x^3/6, then use the decreasing square root.
    assert 0 <= x < F(3, 5)
    w = x - x * x / 2 + x**3 / 6
    return 2 * w / (1 + root(1 - 2 * w, False)) ** 2


def counts(n, k):
    assert n >= 4 and 0 < k < n // 2
    # k is the number of listed energies at momenta ceil(n/2)+j.
    return (3 if n % 2 == 0 else 6,) + (6,) * (k - 1)


def weights(n, b, table):
    return tuple(exp_lo(-b * F(y, 10**9)) for y in table)


def summed(n, values):
    return sum(c * x for c, x in zip(counts(n, len(values)), values))


def absolute_power(n, u, ell):
    # Exponent 7/4, leaving the unlisted ground slot free.
    s = u - summed(n, ell)
    assert s >= max(ell) > 0
    return ratio74(s) + summed(n, tuple(ratio74(y) for y in ell))


def hot_ratio(n, mass, ell, seven=False):
    assert all(0 < x <= ell[0] for x in ell)
    w = mass - summed(n, ell)
    assert w >= 0
    if seven:
        allp = summed(n, tuple(ratio74(x) for x in ell))
        rise = 3 * (ratio74(ell[0] + w / 3) - ratio74(ell[0], False))
        return allp + max(ratio74(w), rise)
    return summed(n, tuple(x * x for x in ell)) + max(w * w, 2 * ell[0] * w + w * w / 3)
