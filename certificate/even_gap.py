"""Rational checks for the 37/100 addendum. Read the proof of the
multiplicity lemma in the addendum before interpreting these checks.
This module runs after the base calculations (including both radius cases).
"""

from decimal import Decimal
from fractions import Fraction as F
from itertools import product
from math import isqrt

from initial import B1, COLD_MAX, cap, small_ground, upper
from ladder import CUT, G_HI, RHO1, SCA, TAU1, powup, step0
from numbers_exact import (
    dn,
    exp_hi,
    exp_lo,
    exp_m1_upper,
    purity_upper,
    ratio74,
    summed,
    up,
    weights,
)
from refinement import COST, HI, LEVELS, TOP, first_with_variance
from thermal_poly import BETA, SHIFT

TARGET = F(37, 100)
LENGTHS = (
    404,
    448,
    496,
    540,
    602,
    684,
    762,
    850,
    948,
    1058,
    1170,
    1324,
    1480,
    1656,
    1854,
    2078,
    2318,
    2614,
    2932,
    3288,
    3690,
    4140,
    4638,
    5224,
    5866,
    6588,
    7402,
    8316,
    9334,
)
N = 9400


def shown(x):
    # Decimal for display only
    return f"{Decimal(x.numerator) / Decimal(x.denominator):.10g}"


def rounded(x):
    return up(x, SCA)


def power98(x):
    """Round x^(9/8) up to an absolute grid of 10^(-560)."""
    assert x > 0
    z = x**9
    v = z.numerator * SCA**8
    k = isqrt(isqrt(isqrt(v // z.denominator)))
    assert k**8 * z.denominator <= v < (k + 1) ** 8 * z.denominator
    return F(k + 1, SCA)


def envelopes():
    # In the main call, the sharper ladder has already proved the two
    # endpoint bounds for each of these strips. Check the interpolation
    # conditions explicitly using the larger pressure cap.
    b, r, h, first, half = B1, RHO1, TAU1, 48, 18
    regions = []
    for step in LEVELS:
        m, u, D = step.m, step.u, step.da
        assert 0 < step.db <= D and first <= m and half <= u <= m
        x = 3 * r**m
        y = h**u
        assert x + (1 + x) * exp_m1_upper(m * D / 2) < 3 * step.rho**m < 1
        assert y + (1 + y) * exp_m1_upper(u * D / 2) < step.tau**u
        assert step.tau <= step.rho < 1
        regions.append((b, first, r, D, m, step.rho))
        b, r, h, first, half = 2 * b, step.rho, step.tau, m, u
    return regions


def spatial(regions, b, n, all_larger=False):
    """Upper bound for r_b(n) at even n. When all_larger, also controls
    absolute remainders at every larger length, with either parity."""
    assert n % 2 == 0
    for a, first, r, D, m, front in regions:
        if a <= b <= 2 * a:
            if n >= m:
                return 3 * powup(front, n)
            assert not all_larger and n >= first
            # Apply the exponent b/a directly at length n and enlarge it
            # to 2 in the upper bound. No bound is extrapolated backward.
            y = 3 * powup(r, n)
            return rounded(2 * y + y * y + (1 + y) ** 2 * exp_m1_upper(n * D))
    raise AssertionError("temperature outside the proved strips")


def quadratic_start(rings, g):
    # Section 7.1 of the base manuscript proves the three excess caps.
    # Recheck them before reusing the same box at exponent two.
    first_with_variance(rings, g, False)
    n = 112
    e = [1000 * x for x in HI] + rings[n][1][len(HI) :]
    v = weights(n, BETA, e)
    w = cap(n) - g - summed(n, v)
    assert min(v) > 0 and max(v[3:]) == v[3] and w > sum(TOP)
    best = 0
    for y in product(*[(F(0), z) for z in TOP]):
        a = w - sum(y)
        value = sum(
            2 * v[i] * p + p * p / c
            for i, (p, c) in enumerate(zip(y, COST, strict=True))
        )
        value += max(a * a, 2 * v[3] * a + a * a / 6)
        best = max(best, value)
    return 2 * (summed(n, tuple(x * x for x in v)) + best) / (g * g)


def reserve(n, b, r, d, rcap, table, t):
    # Top three equal weights majorize all excess by sharing it equally.
    # The sorted list of trial floors has exactly three leading entries
    # reserved at the largest lower bound, with energy table[0].
    assert n % 2 == 0 and (n, b, t) in ((192, 25, F(7, 4)), (328, F(175, 4), 2))
    s = purity_upper(n * d + 2 * r)
    whi = powup(rcap, n) * (1 + r)
    lower = tuple(dn(z / whi) for z in weights(n, b, table))
    assert min(lower) > 0 and max(lower) == lower[0]
    w = s - summed(n, lower)
    assert w >= 0
    z = (lower[0] + w / 3, *lower[1:])
    assert summed(n, z) == s
    p = ratio74 if t == F(7, 4) else lambda x: x * x
    return 2 * summed(n, tuple(p(x) for x in z))


def start_case(rings, g, large, regions, verbose):
    rc = COLD_MAX if large else CUT
    rc25 = F("1.000143" if large else "1.000077")
    assert 7 * 25 == 8 * B1 and rc25**7 >= rc**8
    # 12.5 to 25, with an enclosure for the residual at 50
    n = 112
    r = 3 * powup(F(".88770"), n)
    assert LEVELS[0].rho == F(".88770") and LEVELS[0].m <= n
    assert LEVELS[1].da <= F("2.05e-9") and 2 * B1 == F(175, 4)
    # (1+r)^(8/7) <= 1+(8/7)r+(4/49)r^2
    p = 8 * r / 7 + 4 * r * r / 49
    r50 = p + (1 + p) * exp_m1_upper(n * F(4, 7) * LEVELS[1].da)
    d25 = rounded((quadratic_start(rings, g) + r50) / n)
    n = 192
    q = reserve(n, F(25), spatial(regions, F(25), n), d25, rc25, rings[n][1], F(7, 4))
    d2 = rounded((q + spatial(regions, F(175, 2), n)) / n)
    n = 328
    q = reserve(n, 2 * B1, spatial(regions, 2 * B1, n), d2, rc**2, rings[n][1], 2)
    d3 = rounded((q + spatial(regions, 8 * B1, n)) / n)
    if verbose:
        print(
            "initial branch", "B" if large else "A", *(shown(x) for x in (d25, d2, d3))
        )
    assert d2 < F("1.968e-9") and d3 < F("4.66e-17")
    return d2, d3


def propagate(regions, initial, verbose=False):
    b, d = 4 * B1, initial
    rows = [(b, d)]
    assert len(LENGTHS) == 29
    for i, n in enumerate(LENGTHS, 1):
        assert n % 2 == 0
        t = b * F(9, 8)
        x = n * d + 2 * spatial(regions, b, n)
        assert 0 < x < F("0.0001")
        # M_b <= x / (2(1-x)^2). The three equal largest ratios bound
        # every ratio by M_b/3. Only ordinary periodic rings are used.
        m = rounded(x / (2 * (1 - x) ** 2))
        q = 6 * power98(m / 3)
        d = rounded((q + spatial(regions, 2 * t, n)) / n)
        b = t
        rows.append((b, d))
        if verbose:
            print("9/8", i, n, shown(b), shown(d))
    return rows


def short_even(thermal, tab, rings, goal):
    tests = []
    for n in range(4, 171, 2):
        u = upper(n, thermal, tab)
        if n < 8:
            g = exp_lo(-BETA * small_ground(n))
        else:
            e, vals = rings[n]
            g = exp_lo(BETA * n * (F(e, 10**12) - SHIFT))
        assert 0 < g < u < 2 * g
        if n <= 14:
            peak = (u - g) / 3
        else:
            ell = weights(n, BETA, vals)
            w = u - g - summed(n, ell)
            assert w >= 0 and min(ell) > 0
            peak = max(ell) + w / 3
        tests.append((exp_hi(BETA * goal) * peak / g, n))
    assert max(tests)[0] < 1
    return max(tests)


def coverage(rows, regions, d2, goal, verbose=True):
    # For this intermediate inverse temperature use the pressure inequality
    # already checked in refinement.bridge for the corresponding radius case.
    caps = [(172, 254, 2 * B1, d2), (256, 308, F(875, 16), F("2.52e-11"))]
    caps.extend(
        (lo, hi, *rows[i])
        for lo, hi, i in [(310, 700, 0), (702, 1700, 6), (1702, 2302, 12)]
    )
    last = 170
    for lo, hi, b, d in caps:
        assert lo == last + 2 and lo % 2 == hi % 2 == 0 and lo <= hi
        x = hi * d + 2 * spatial(regions, b, lo, True)
        t = exp_hi(b * goal) * purity_upper(x) / 3
        if verbose:
            print("periodic even", lo, hi, shown(t))
        assert t < 1
        last = hi
    # Even the sign-free estimate covers the requested domain. This block
    # uses no multiplicity on the final ring and applies to every rotation.
    assert last == 2302
    last = 2303
    for lo, hi, i in [(2304, 4439, 16), (4440, N, 21)]:
        assert lo == last + 1 and lo <= hi
        b, d = rows[i]
        assert lo % 2 == 0
        r = spatial(regions, b, lo, True)
        y = spatial(regions, 2 * b, lo, True)
        assert 0 <= y < 1
        x = hi * d + 2 * r + y / (1 - y)
        t = exp_hi(b * goal) * purity_upper(x)
        if verbose:
            print("all rotations", lo, hi, shown(t))
        assert t < 1
        last = hi
    b, d = rows[-1]
    x = F("5e-430")
    assert last == N and N % 2 == 0
    assert 0 < x <= F("0.0001") and N * d <= x
    assert spatial(regions, b, N, True) <= x / 8
    tail = 16 * x * exp_hi(b * goal)
    if verbose:
        print("induction", N, "Nd/x", shown(N * d / x), "last test", shown(tail))
    assert tail < 1


def check(thermal, tab, rings, verbose=True):
    # Call after refinement.sharpen (which includes both endpoint chains,
    # both bridge inequalities, and the analytic tail's original inputs).
    regions = envelopes()
    g = step0(thermal, tab, rings, False)
    values = [
        start_case(rings, w, flag, regions, verbose)
        for w, flag in [(g, False), (G_HI, True)]
    ]
    d2, d3 = (max(z) for z in zip(*values, strict=True))
    rows = propagate(regions, d3, verbose)
    near, n = short_even(thermal, tab, rings, TARGET)
    if verbose:
        print("largest short even test", shown(near), "at", n)
    coverage(rows, regions, d2, TARGET, verbose)
    return rows
