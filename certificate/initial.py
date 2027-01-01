"""Acceptance tests for the initial pressure, short chains, and moment bounds."""

from itertools import product
from math import comb
from pathlib import Path

from numbers_exact import F, absolute_power, exp_hi, exp_lo, summed, up, weights
from thermal_check import enclose, sector, totals
from thermal_poly import BETA, SHIFT

C = F("1.00060246")
B = F(".544")
E = F(".714")
V = F(".855")
Vp = F(".699")
Ar = F(".738")
Vr = F(".812")
COLD_MIN = F("1.000052")
COLD_MAX = F("1.000125")
T = F(7, 4)
B1 = T * BETA
N0 = 112
G0 = 1401484016598
# Coefficients in increasing order, with irrelevant overall scales.
FILTERS = [
    ("A", C, (-17376, 551852, 1056610, -8095066, -5249484, 21713673)),
    ("V", Vp, (411244, 1146411, -16961515, -25801617, 56096747, 74876612)),
    ("V", -V, (22184, -4392855, 1139543, 50876799, -8662518, -91522334)),
]
ODD = {
    "A": (C, (-490947, -256016, 30155, 342979, 615589)),
    "B": (B, (-497843, -324142, -92231, 124188, 320254)),
    "E": (E, (-479963, -258998, 2733, 280430, 577352)),
    "V": (Vp, (-815195, -501857, -141694, 178364, 531194)),
}
EVEN = (-715363, -333125, 5058, 319609, 629172)


def mul(a, b):
    q = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            q[i + j] += x * y
    return q


def lin_up(coef, tab):
    return sum(c * t[int(c >= 0)] for c, t in zip(coef, tab, strict=True))


def ray(coeff, c, tab):
    s = 1 if c > 0 else -1
    q = [
        sum(x * comb(i, j) * c ** (i - j) * s**j for i, x in enumerate(coeff) if i >= j)
        for j in range(len(coeff))
    ]
    assert q[0] != 0 and all(t * q[0] >= 0 for t in q)
    u = lin_up(mul(coeff, coeff), tab)
    assert u < c**4 * q[0] ** 2
    return (c**4 * q[0] ** 2 - u) / q[0] ** 2


def remainder_bound(n, tab, end, nodes):
    # Divide x^(n-4) by a monic polynomial with five double zeros and
    # one endpoint. The quotient is the complete homogeneous polynomial
    # of degree n-15 in the 11 roots and the evaluation variable.
    assert n >= 15
    p = [-end, F(1)]
    for k in nodes:
        r = [F(-k, 10**6), F(1)]
        p = mul(mul(p, r), r)
    assert len(p) == 12 and p[-1] == 1
    a = [F(0)] * (n - 4) + [F(1)]
    q = F(0)
    for i in range(n - 4, 10, -1):
        x = a[i]
        q = q * Vp + x
        for j, y in enumerate(p):
            a[i - 11 + j] -= x * y
    assert not any(a[11:])
    if n % 2 == 0:
        # Odd-degree complete homogeneous polynomial increases in x.
        assert end == -V and q <= 0
    return lin_up(a[:11], tab)


def enclosures(folder=Path("raw")):
    raw = {}
    for n in range(4, 15):
        raw[n] = enclose(n, totals(folder, n))
    return raw


def check_table(thermal, verbose=True):
    assert BETA == F(25, 2) and SHIFT == F("1.401482")
    assert set(thermal) == set(range(4, 15))
    ss = [sector(thermal[n]) for n in range(4, 15)]
    tab = {k: [r[k] for r in ss] for k in "ABEV"}
    for code, c, pol in FILTERS:
        margin = ray(pol, c, tab[code])
        if verbose:
            print("ray", code, float(c), "polynomial margin", float(margin))
    for k, u in zip("ABEV", (1 + Ar**14, B**14, E**14, V**14 + Vr**14)):
        assert tab[k][-1][1] < u
    return tab


def r0(n):
    return Ar**n + 4 * B**n + 5 * E**n + 3 * (V**n + Vr**n)


def j0(n):
    return Ar**n + B**n + 2 * E**n


def cap(n):
    return C**n + r0(n)


def upper(n, thermal, tab):
    if n <= 14:
        return thermal[n][0][1]
    if n <= 39 and n % 2:
        return sum(
            c * remainder_bound(n, tab[k], *ODD[k])
            for k, c in zip("ABEV", (1, 4, 5, 3))
        )
    if n <= 48 and not n % 2:
        return (
            C**n
            + Ar**n
            + 4 * B**n
            + 5 * E**n
            + 3 * remainder_bound(n, tab["V"], -V, EVEN)
        )
    return cap(n)


def small_ground(n):
    # Exact Rayleigh quotient in the weight zero subspace.
    words = [w for w in product((-1, 0, 1), repeat=n) if sum(w) == 0]
    ids = {w: i for i, w in enumerate(words)}
    edges = []
    diag = []
    for w in words:
        diag.append(sum(w[i - 1] * w[i] for i in range(n)))
        row = []
        for i in range(n):
            for d in (1, -1):
                v = list(w)
                v[i - 1] += d
                v[i] -= d
                if abs(v[i - 1]) <= 1 and abs(v[i]) <= 1:
                    row.append(ids[tuple(v)])
        edges.append(row)
    x = [0] * len(words)
    x[ids[tuple([1, -1] * (n // 2) + [0] * (n % 2))]] = 1
    for _ in range(110):
        x = [(n - diag[i]) * v - sum(x[j] for j in edges[i]) for i, v in enumerate(x)]
    a = sum((diag[i] * v + sum(x[j] for j in edges[i])) * v for i, v in enumerate(x))
    b = sum(v * v for v in x)
    assert b > 0
    return up(F(a, b) + SHIFT * n, 10**12)


def check_short(thermal, tab, rings, last=192, verbose=True, gap=F(1, 3)):
    target = exp_hi(BETA * gap)
    close = (F(0), 0)
    for n in range(4, last + 1):
        u = upper(n, thermal, tab)
        if n < 8:
            g = exp_lo(-BETA * small_ground(n))
        else:
            e, values = rings[n]
            g = exp_lo(BETA * n * (F(e, 10**12) - SHIFT))
        assert 0 < g < u < 2 * g
        x = u - g
        if n >= 15:
            ell = weights(n, BETA, values)
            assert max(ell) < g and min(ell) > 0
            w = u - g - summed(n, ell)
            assert w >= 0
            x = max(w, max(ell) + w / 3)
        lhs = target * x / g
        if verbose and (n <= 25 or n % 16 == 0):
            print(
                "finite",
                n,
                "Z upper %.10f trial %.10f normalized test %.8f"
                % (float(u), float(g), float(lhs)),
            )
        assert lhs < 1, (n, float(lhs))
        close = max(close, (lhs, n))
    if verbose:
        print("largest finite test %.10f at n=%d" % (float(close[0]), close[1]))
    return close


def first_radius(thermal, tab, rings, verbose=True):
    # Spatial lower bounds at b,2b,7b/4. Trial energy G0 is checked separately.
    g = exp_lo(BETA * N0 * (F(G0, 10**12) - SHIFT))
    assert g > 1 + r0(N0)
    assert 1 + (cap(28) ** 2 - 1) ** 4 < g * g
    # At b1, an upper bound at length 48 with known triplets removed.
    e, vals = rings[48]
    ell = weights(48, BETA, vals)
    assert exp_lo(BETA * 48 * (F(e, 10**12) - SHIFT)) > max(ell)
    a = absolute_power(48, upper(48, thermal, tab), ell)
    lo = exp_lo(B1 * N0 * (F(G0, 10**12) - SHIFT)) + summed(
        N0, weights(N0, B1, rings[N0][1])
    )
    c = COLD_MIN
    assert c**48 < a < 2 * c**48
    assert lo > c**N0 and (lo - c**N0) ** 3 > (a - c**48) ** 7
    hi = absolute_power(N0, cap(N0), weights(N0, BETA, rings[N0][1]))
    assert COLD_MAX**N0 > hi
    if verbose:
        print(
            "colder partition lower at 112, upper at 48, upper at 112",
            *[float(x) for x in (lo, a, hi)],
        )
    return g
