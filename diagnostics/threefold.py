"""Second calculation of the 37/100 inequalities, using 3072-bit Arb.
Uses the base manuscript's envelopes and two cases. No certificate code.
Run finite_from_tex.py for the short even rings as well.
"""

import json
from itertools import product
from pathlib import Path

from flint import arb as R
from flint import ctx
from pressure_from_tex import E, g0, hi, hot, rho1, split, steps, tau1

ctx.prec = 3072
base = Path(__file__).resolve().parents[1]
# Keep the schedule independent of the Fraction calculation.
lengths = (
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
meta = steps("refinement")
E[192] = [
    R(z) / 10**9
    for z in json.loads((base / "certificate" / "rings.json").read_text())["192"][1]
]
goal = R(37) / 100
t0 = R(175) / 8


def strip(t, n, uniform=False):
    r, j = rho1, tau1
    lower, lower_j = 48, 18
    for b, _, m, u, D, other, p, h in meta:
        assert lower <= m and lower_j <= u <= m and (other.overlaps(D) or other < D)
        assert ((m * D / 2).exp() * (1 + 3 * r**m) - 1) < 3 * p**m < 1
        assert ((u * D / 2).exp() * (1 + j**u) - 1) < h**u and h < p
        if b <= t <= 2 * b:
            assert n % 2 == 0 and n >= lower
            if n >= m:
                return 3 * p**n
            assert not uniform
            return (n * D + 2 * (1 + 3 * r**n).log()).expm1()
        r, j, lower, lower_j = p, h, m, u
    raise AssertionError(t)


def mass(x):
    assert 0 < x < R(".6")
    z = (2 * (-x).exp() - 1).sqrt()
    return (1 - z) / (1 + z)


def initial(g):
    # Explicitly list all guaranteed entries and evaluate both competing
    # extreme allocations of the residual at each vertex.
    starts = [R(v) / 10**6 for v in (410300, 432984, 494658, 582616, 686180)]
    ell = [(-R("12.5") * y).exp() for y in starts + E[112][5:]]
    counts = [3] + [6] * (len(ell) - 1)
    peak = R(0)
    for y0, y1, y2 in product([0, 55], [0, 66], [0, 58]):
        adjusted = ell.copy()
        for i, x in enumerate([y0, y1, y2]):
            adjusted[i] += R(x) / (100000 * counts[i])
        r = hot(112) - g - sum(k * x for k, x in zip(counts, adjusted, strict=True))
        assert r > 0
        case1 = sum(k * x * x for k, x in zip(counts, adjusted, strict=True)) + r * r
        adjusted[3] += r / 6
        case2 = sum(k * x * x for k, x in zip(counts, adjusted, strict=True))
        peak = peak.max(case1).max(case2)
    r50 = (
        R(112) * meta[1][4] * 4 / 7 + R(8) / 7 * (1 + 3 * meta[0][6] ** 112).log()
    ).expm1()
    return (2 * peak / g**2 + r50) / 112


def redistribute(d, b, t, n, c):
    r = strip(b, n)
    a = mass(n * d + 2 * r)
    z = (1 + r) * c**n
    # All entries after the first three are kept at their floors.
    tail = [(-b * x).exp() / z for x in E[n][1:]]
    reserve = (a - 6 * sum(tail)) / 3
    assert reserve > (-b * E[n][0]).exp() / z
    q = 6 * reserve**t + 12 * sum(x**t for x in tail)
    return (q + strip(2 * b * t, n)) / n


def run():
    screens = []
    for g, c, c25 in [(g0, split, R("1.000077")), (R("1.00355"), hi, R("1.000143"))]:
        assert c25 > c ** (R(8) / 7)
        d1 = initial(g)
        d2 = redistribute(d1, R(25), R(7) / 4, 192, c25)
        d3 = redistribute(d2, 2 * t0, R(2), 328, c**2)
        print("Initial pressures", *[float(x) for x in (d1, d2, d3)])
        assert d2 < R("1.968e-9") and d3 < R("4.66e-17")
        screens.append((d2, d3))
    second, third = (a.max(b) for a, b in zip(*screens, strict=True))
    schedule = [(4 * t0, third)]
    for n in lengths:
        b, d = schedule[-1]
        B = 9 * b / 8
        xx = n * d + 2 * strip(b, n)
        assert xx < R("1e-4")
        # Same elementary upper estimate as the manuscript, with real powers.
        u = xx / (2 * (1 - xx) ** 2)
        nd = (6 * (u / 3) ** (R(9) / 8) + strip(2 * B, n)) / n
        schedule.append((B, nd))
    assert len(schedule) == 30
    pieces = [(172, 254, (2 * t0, second)), (256, 308, (R(875) / 16, R("2.52e-11")))]
    pieces.extend(
        (low, high, schedule[i])
        for low, high, i in (
            (310, 700, 0),
            (702, 1700, 6),
            (1702, 2302, 12),
            (2304, 4439, 16),
            (4440, 9400, 21),
        )
    )
    for start, stop, (b, d) in pieces:
        x = stop * d + 2 * strip(b, start, True)
        if start >= 2304:
            y = strip(2 * b, start, True)
            x += y / (1 - y)
        val = mass(x) * (b * goal).exp() / (1 if start >= 2304 else 3)
        assert val < 1
        print("interval", start, stop, float(val))
    b, d = schedule[-1]
    x = R("5e-430")
    assert 9400 * d < x and 8 * strip(b, 9400, True) < x
    assert 16 * x < (-b * goal).exp()
    print("induction", float(9400 * d / x), float(16 * x * (b * goal).exp()))
    print("PASS: extended pressure and coverage inequalities using Arb.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    run()
