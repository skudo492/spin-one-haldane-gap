"""Additional proof with a variance bound. The 1/3 route never needs this file."""

import json
from fractions import Fraction as F
from pathlib import Path

from initial import B1, COLD_MAX, N0, cap, check_short
from ladder import CUT, branch, level, powup, step0
from numbers_exact import (
    dn,
    exp_hi,
    exp_lo,
    exp_m1_upper,
    purity_upper,
    ratio74,
    root,
    summed,
    weights,
)
from thermal_poly import BETA

GOAL = F(7, 20)
# Mean intervals [(h-1)/10^6,h/10^6], variance upper bounds in 10^-6.
HI = (410300, 432984, 494658, 582616, 686180)
VAR = (290, 300, 330)
TOP = tuple(map(F, (".00055", ".00066", ".00058")))
LEFT = tuple(map(F, (".40788", ".43106", ".49105")))
RIGHT = tuple(map(F, (".5322", ".5900", ".5883")))
COST = (3, 6, 6)
LEVELS = [
    level(112, 48, 48, "1.898e-5", ".88770", ".8753", "1.87e-5"),
    level(180, 120, 96, "2.05e-9", ".8936", ".8825", "1.995e-9"),
    level(328, 256, 216, "7.45e-17", ".8961", ".886"),
    level(624, 528, 456, "1.76e-30", ".8973", ".888"),
    level(1216, 1088, 944, "1.91e-57", ".8979", ".889"),
    level(2368, 2192, 1920, "4.35e-111", ".8982", ".89"),
    level(4680, 4440, 3840, "4.5e-218", ".8984", ".891"),
    level(9360, 9000, 7680, "9.7e-432", ".8985", ".892"),
]


def check_variance(recompute):
    recorded = json.loads(Path("moments112.json").read_text())
    assert len(recorded) == 11
    assert all(type(x) is int for row in recorded for x in row)
    assert all(lo + 1 == hi and w > 0 for hi, lo, w in recorded)
    if recompute:
        from variance import variance

        data = json.loads(Path("tensors30.json").read_text())
        result = variance(data, N0, 10, True)
        for (e, v), (hi, lo, w) in zip(result, recorded, strict=True):
            assert lo < e * 10**9 < hi and v * 10**9 < w
    for (h, lower, v), t in zip(recorded, HI):
        assert (t - 1) * 1000 <= lower < h <= t * 1000
    for (h, lower, v), w in zip(recorded, VAR):
        assert 0 < v <= w * 1000


def rise74(x, m, c):
    return c * (ratio74(x + m / c) - ratio74(x, False))


def first_with_variance(rings, g, verbose):
    # Absolute weights, including the upper bound on the sum of unlisted
    # weights. Use the five improved trial bounds and original higher momenta.
    ers = [1000 * t for t in HI] + rings[N0][1][len(HI) :]
    ell = weights(N0, BETA, ers)
    assert min(ell) > 0 and all(x <= ell[3] for x in ell[3:])
    w = cap(N0) - g - summed(N0, ell)
    assert sum(TOP) < w < F(".00442")
    # Exclude any larger weight on the lowest S^z=1 eigenvalue of a listed
    # momentum. A second eigenvalue would require another full set of slots.
    for i, (lower, h, z, c) in enumerate(zip(LEFT, RIGHT, TOP, COST, strict=True)):
        low = F(HI[i] - 1, 10**6)
        high = F(HI[i], 10**6)
        assert lower < low < high < h
        assert exp_hi(-BETA * lower) < ell[i] + z / c
        assert w - z < c * exp_lo(-BETA * h)
        assert (low - lower) * (h - high) > F(VAR[i], 10**6)
    # The three assigned excess masses range over a box. A convex function
    # on it is at most its largest vertex value. All remaining listed groups
    # have six members.
    peak = F(0)
    for mask in range(8):
        active = [i for i in range(3) if (mask >> i) & 1]
        remainder = w - sum(TOP[i] for i in active)
        increment = sum(rise74(ell[i], TOP[i], COST[i]) for i in active)
        increment += max(ratio74(remainder), rise74(ell[3], remainder, 6))
        peak = max(peak, increment)
    q = 2 * (summed(N0, tuple(ratio74(v) for v in ell)) + peak) / ratio74(g, False)
    if verbose:
        print(
            "variance step, excess %.10g upper bound on F %.12g" % (float(w), float(q))
        )
    return q


def power54(x, upper=True):
    return root(root(x**5, upper), upper)


def bridge(rings, result, rcap, verbose):
    # Inverse temperature 5/4 of b2 fills the short join of the intervals.
    b, d, rho, rs, m1, m2 = result[1]
    b3, d3, r3, r4, u1, u2 = result[2]
    assert b == 2 * B1 and b3 == 2 * b and m1 <= 210 and m2 == u1 <= 210 and r3 == rs
    n = 328
    # The step from b2 to 2*b2 has no trial subtraction in its spatial
    # inequality. Convexity in t gives the same spatial envelope for 5*b2/4.
    assert LEVELS[1].m == m2
    r = 3 * powup(rho, n)
    s = purity_upper(n * d + 2 * r)
    g = powup(rcap, 2 * n) * (1 + r)
    ell = tuple(dn(x / g) for x in weights(n, b, rings[n][1]))
    v = s - summed(n, ell)
    assert v > 0 and max(ell) == ell[0]
    peak = max(power54(v), 3 * (power54(ell[0] + v / 3) - power54(ell[0], False)))
    q = 2 * (summed(n, tuple(power54(x) for x in ell)) + peak)

    # For 2*(5*b2/4) interpolate directly from b3 at the chosen even length.
    def spatial(n):
        assert n % 2 == 0 and n >= u1
        y = 3 * powup(r3, n)
        return 2 * y + y * y + (1 + y) ** 2 * exp_m1_upper(n * d3)

    dstar = F("2.52e-11")
    assert (q + spatial(n)) / n < dstar
    lo = 210
    hi = 310
    v = spatial(lo)
    assert v < 1
    x = hi * dstar + 6 * powup(rs, lo) + v / (1 - v)
    test = purity_upper(x) * exp_hi(b * F(5, 4) * GOAL)
    if verbose:
        print(
            "bridge D ratio %.9f, length test %.9f"
            % (float((q + spatial(n)) / (n * dstar)), float(test))
        )
    assert test < 1


def ranges(result, verbose):
    segments = [
        (2, 176, 199),
        (2, 200, 209),
        (3, 311, 628),
        (4, 629, 1216),
        (5, 1217, 2368),
        (6, 2369, 4680),
        (7, 4681, 9360),
    ]
    for k, lo, hi in segments:
        b, d, r, s, mp, mq = result[k - 1]
        assert max(mp, mq) <= lo <= hi
        e = 3 * powup(s, lo)
        assert e < 1
        x = hi * d + 6 * powup(r, lo) + e / (1 - e)
        test = purity_upper(x) * exp_hi(b * GOAL)
        if verbose:
            print("7/20 range", lo, hi, "ratio %.10f" % float(test))
        assert test < 1
    b, d, r, s, mp, mq = result[-1]
    n = 9360
    x = F("1.0e-427")
    assert mp <= n and b == 2800 and n * d <= x and 3 * powup(r, n) <= x / 8
    assert 16 * x * exp_hi(b * GOAL) < 1 and 0 < x <= F(1, 10000)
    if verbose:
        print("7/20 tail", n, float(16 * x * exp_hi(b * GOAL)))


def sharpen(thermal, tab, rings, verbose=True):
    from rotations import rotation_tests

    g = step0(thermal, tab, rings, False)
    check_short(thermal, tab, rings, last=175, verbose=False, gap=GOAL)
    assert all(s.da >= s.db for s in LEVELS)
    for large in (False, True):
        result = branch(
            large,
            g,
            rings,
            verbose,
            steps=LEVELS,
            first_bound=lambda y: first_with_variance(rings, y, verbose),
        )
        bridge(rings, result, COLD_MAX if large else CUT, verbose)
        ranges(result, verbose)
        assert LEVELS[0].tau == F(".8753") and LEVELS[1].tau == F(".8825")
        assert (LEVELS[0].u, LEVELS[1].u) == (48, 96)
        rotation_tests(rings, result, large, verbose)
