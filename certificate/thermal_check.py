"""Exact interval enclosures for the 44 shifted traces. No external libraries."""

import sys
from fractions import Fraction as F
from math import isqrt
from pathlib import Path

from generate import dim, parsefile
from thermal_poly import BETA, SCALE, SHIFT, coefs, spec

Q10 = 10**36


def floor(x):
    return F((x * Q10) // 1, Q10)


def ceil(x):
    return -floor(-x)


def sqrt_f(x, up):
    r = isqrt(x.numerator * Q10**2 // x.denominator)
    return F(r + int(up), Q10)


def exp01(x, k=180):
    assert 0 <= x < 30
    p = F(1)
    y = F(1)
    for i in range(1, k + 1):
        p *= x / i
        y += p
    return floor(y), ceil(y + p * x / (k + 1 - x))


def totals(path, n):
    bytwist = []
    for w in range(4):
        zs = []
        for m in range(n + 1):
            raw = path / f"t{n}_{m}_{w}.txt"
            pos, cnt, mass, value = parsefile(raw, n, m, w)
            if not cnt or pos != cnt:
                raise ValueError("missing representatives")
            zs.append(value)
        bytwist.append(zs)
    return bytwist


def enclose(n, tot):
    if not 4 <= n <= 14 or len(tot) != 4 or any(len(r) != n + 1 for r in tot):
        raise ValueError("wrong shape")
    A, B = spec(n)
    assert n * A - B <= 64 and 64 - B > 0
    t = BETA * 32 / A
    c, dc = coefs(A)
    K = len(c) - 1
    assert t <= 163 and K <= 106 and dc < F(1, 10**13)
    # The entrywise iteration noise is bounded by 1 in complex absolute value.
    # For k>=1 the exact U-polynomial expansion costs at most sqrt(t).
    assert F(64, 5) ** 2 >= t
    dmax = dim(n, 0)
    assert dmax == max(dim(n, m) for m in range(n + 1)) <= 616227
    assert F(64, 5) + F((K + 1) ** 2 * (1 + isqrt(dmax)), SCALE) < F(129, 10)
    assert (F(129, 10) ** 2) * F(4, 3) < 15**2
    assert 64 * 15 * SCALE + 16 < 2**63
    assert (abs(B) + n * A) * 15 * SCALE + 16 < 2**63
    assert 4 * 6 * 15 * SCALE < 2**63
    assert 2 * n <= 28
    assert sum(dim(n, m) * (1 + (m > 0)) for m in range(n + 1)) == 3**n
    sq_noise = F(0)
    for m in range(n + 1):
        d = dim(n, m)
        er = dc + F(K + 1, SCALE) * sqrt_f(F(d), True)
        assert er < F(1, 10**9)
        sq_noise += d * (1 + (m > 0)) * er**2
    eps = sqrt_f(sq_noise, True)
    mult = exp01(BETA * (F(64 - B, A) - SHIFT * n))
    zz = []
    for w in range(4):
        assert all(
            isinstance(z, int) and 0 <= z < dim(n, m) * 2**111
            for m, z in enumerate(tot[w])
        )
        # raw total = 2 sum_{all columns} |2*Q*Clenshaw_output|^2
        a = F(sum(tot[w]), 8 * SCALE**2)
        low = max(F(0), sqrt_f(a, False) - eps)
        h = sqrt_f(a, True) + eps
        zz.append((floor(mult[0] * low**2), ceil(mult[1] * h**2)))
    return zz


def sector(zz):
    cf = {
        "A": (1, 9, 8, 6),
        "B": (1, -3, 8, -6),
        "E": (2, 6, -8, 0),
        "V": (3, -9, 0, 6),
    }
    return {
        s: tuple(sum(z[k ^ int(r < 0)] * r for z, r in zip(zz, p)) / 24 for k in (0, 1))
        for s, p in cf.items()
    }


def ingest(limit=14):
    data = {}
    for n in range(4, limit + 1):
        a = totals(Path("raw"), n)
        data[str(n)] = a
        u = enclose(n, a)
        print(
            n,
            "centres",
            *[f"{float((lo + hi) / 2):.10g}" for lo, hi in u],
            "max width",
            f"{max(float(u1 - u0) for u0, u1 in u):.3g}",
        )
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    r = ingest(int(sys.argv[1]) if len(sys.argv) > 1 else 14)
