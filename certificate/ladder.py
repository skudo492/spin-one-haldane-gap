"""Rational pressure and finite-interval checks. All constants here are proposed
inequalities. None of them replaces the result of a computation."""

from dataclasses import dataclass
from decimal import Decimal
from math import gcd

from initial import B1, COLD_MAX, COLD_MIN, N0, C, cap, first_radius, j0, r0, upper
from numbers_exact import (
    F,
    absolute_power,
    dn,
    exp_hi,
    exp_lo,
    exp_m1_upper,
    hot_ratio,
    purity_upper,
    ratio74,
    summed,
    up,
    weights,
)
from thermal_poly import BETA, SHIFT

# Level k=1 starts at inverse temperature 175/8.
SCA = 10**560
CUT = F("1.000067")
G_HI = F("1.00355")


@dataclass(frozen=True)
class Level:
    n: int  # length for the upper bound on F_b
    m: int  # length controlling the next untwisted trace
    u: int  # length controlling the next half-turn average
    da: F  # proposed upper bound on d_b in the small-radius case
    db: F  # proposed upper bound in the large-radius case
    rho: F  # NEXT level, valid for lengths >= m
    tau: F  # NEXT level, valid for lengths >= u


def level(n, m, u, a, r, t, b=None):
    return Level(n, m, u, F(a), F(b or a), F(r), F(t))


STEPS = [
    level(112, 48, 48, "2.070e-5", ".88770", ".8753", "2.020e-5"),
    level(180, 120, 96, "2.745e-9", ".8936", ".8825", "2.60e-9"),
    level(328, 256, 216, "2.85e-16", ".8964", ".8859"),
    level(624, 528, 456, "2.60e-29", ".898", ".8875"),
    level(1216, 1088, 944, "4.25e-55", ".89895", ".8885"),
    level(2368, 2192, 1920, "2.20e-106", ".8996", ".8895"),
    level(4680, 4440, 3840, "1.20e-208", ".9015", ".890"),
]
RHO1 = F(".87466")
TAU1 = F(".846")
PREV = F(".00121")


def powup(x, n):
    assert x >= 0
    return up(x**n, SCA)


def powlo(x, n):
    assert x >= 0
    return dn(x**n, SCA)


def step0(thermal, tab, rings, verbose):
    g = first_radius(thermal, tab, rings, verbose)
    assert 2 * (C - 1) < PREV
    n = 48
    r = (
        absolute_power(n, upper(n, thermal, tab), weights(n, BETA, rings[n][1]))
        / COLD_MIN**n
        - 1
    )
    assert 0 < r < 3 * RHO1**n < 1
    k = 18

    def f(x):
        return ratio74(C**k * (1 + x)) / COLD_MIN**k - 1

    j = (f(r0(k)) + 3 * f((4 * j0(k) - r0(k)) / 3)) / 4
    assert 0 < j < TAU1**k and TAU1 < RHO1
    if verbose:
        print("initial spatial tests", float(r / (3 * RHO1**n)), float(j / TAU1**k))
    return g


def estimate_F(k, b, n, rho, d, rcap, g, rings):
    if k == 1:
        assert b == B1 and n == N0
        scaled = tuple(x / g for x in weights(n, BETA, rings[n][1]))
        return 2 * hot_ratio(n, (cap(n) - g) / g, scaled, True)
    r = 3 * powup(rho, n)
    # rho is the envelope at the PREVIOUS level.
    mass = purity_upper(n * d + 2 * r)
    if k > 3:
        return up(2 * mass**2, SCA)
    prev = b / 2
    assert prev == B1 * 2 ** (k - 2)
    ground_hi = powup(rcap, n * 2 ** (k - 2)) * (1 + r)
    relative = tuple(dn(x / ground_hi) for x in weights(n, prev, rings[n][1]))
    return up(2 * hot_ratio(n, mass, relative), SCA)


def thermal_caps(k, b, m, u, rho, tau, rcap, rings):
    # Construct convex functions f(x),g(x) on a proposed interval for d_b.
    # Evaluate their upper bounds only at its endpoints.
    r = 3 * powup(rho, m)
    s = 3 * powup(rho, u)
    j = powup(tau, u)
    assert 0 <= j <= s < 1 and r < 1
    if k == 1:
        e, vals = rings[m]
        den = rcap**m
        ell = tuple(dn(x / den) for x in weights(m, b, vals))
        assert exp_lo(b * m * (F(e, 10**12) - SHIFT)) > max(weights(m, b, vals))
        z = r - summed(m, ell)
        assert z > 0
        a = 2 * z + z * z + summed(m, tuple(y * y for y in ell))
    else:
        a = 2 * r + r * r
    h = 2 * j + j * j + (s - j) ** 2 / 3

    def evaluate(x):
        return (a + (1 + a) * exp_m1_upper(m * x), h + (1 + h) * exp_m1_upper(u * x))

    return evaluate


def upper_endpoint(q, m, u, n, D, f, g):
    # Given f(D),g(D) <= w < 1 and u <= m, both terms at D are at most
    # 3*w^(n/m). Compare by taking the reduced integer power.
    w = 2 * m * D
    assert max(f, g) <= w < 1 and q < n * D / 2 and u <= m < n
    a = gcd(n, m)
    assert w ** (n // a) < (n * D / 6) ** (m // a)


def branch(large, g0, rings, verbose=True, *, steps=STEPS, first_bound=None):
    rcap = COLD_MAX if large else CUT
    g = G_HI if large else g0
    b = B1
    active = RHO1
    half = TAU1
    mmin = 48
    umin = 18
    old = PREV
    result = []
    prev = None
    prev_mmin = 0
    for k, step in enumerate(steps, 1):
        n, m, u = step.n, step.m, step.u
        D = step.db if large else step.da
        assert 0 < D < old and mmin <= u <= m <= n and umin <= u
        if k > 1:
            assert n >= prev_mmin
        if k == 1 and first_bound is not None:
            assert n == N0
            q = first_bound(g)
        else:
            q = estimate_F(k, b, n, None if k == 1 else prev, old, rcap, g, rings)
        if k == 1 and not large:
            # If the actual ground weight is below G_HI then R_1 <= CUT.
            assert ratio74(G_HI) * (1 + q / 2) < CUT**n
        cal = thermal_caps(k, b, m, u, active, half, rcap, rings)
        upper_endpoint(q, m, u, n, old, *cal(old))
        f, h = cal(D)
        rr = 3 * powlo(step.rho, m)
        hh = powlo(step.tau, u)
        assert 0 < step.tau <= step.rho < 1
        total = q + 3 * powup(step.rho, n)
        tests = [f / rr, h / hh, total / (n * D)]
        if verbose:
            print(
                "step",
                k,
                "B" if large else "A",
                "b",
                str(b),
                f"Q {Decimal(q.numerator) / Decimal(q.denominator):.8g}",
                "ratios",
                *(f"{float(x):.9f}" for x in tests),
            )
        assert all(0 < x < 1 for x in tests), (k, [float(x) for x in tests])
        result.append((b, D, active, step.rho, mmin, m))
        prev, prev_mmin = active, mmin
        mmin, umin = m, u
        active = step.rho
        half = step.tau
        old = D
        b *= 2
    return result


def cover(result, verbose=True):
    # Every integer including odd lengths. The sign of each spatial tail is
    # irrelevant because absolute moments bound both corrections.
    lo = 193
    for k, hi in enumerate((310, 628, 1216, 2368, 4680), 2):
        b, d, r, s, mp, mq = result[k - 1]
        assert max(mp, mq) <= lo <= hi
        e = 3 * powup(s, lo)
        assert e < 1
        x = hi * d + 6 * powup(r, lo) + e / (1 - e)
        ratio = purity_upper(x) * exp_hi(b / 3)
        if verbose:
            print("covered", lo, hi, "ratio %.10f" % float(ratio))
        assert ratio < 1
        lo = hi + 1
    b, d, r, s, mp, mq = result[-1]
    n = 4680
    x = F("6e-205")
    assert mp <= n < lo and b == 1400 and n * d <= x and 3 * powup(r, n) <= x / 8
    assert 16 * x * exp_hi(b / 3) < 1 and 0 < x <= F(1, 10000)
    if verbose:
        print(
            "infinite tail starts", b, n, "ratio %.10f" % float(16 * x * exp_hi(b / 3))
        )


def ladder(thermal, tab, rings, verbose=True):
    g = step0(thermal, tab, rings, verbose)
    assert G_HI > g and CUT < COLD_MAX
    assert all(s.da >= s.db for s in STEPS)
    a = branch(False, g, rings, verbose)
    b = branch(True, g, rings, verbose)
    assert all(x[0] == y[0] and x[1] >= y[1] and x[2:] == y[2:] for x, y in zip(a, b))
    cover(a, verbose)
