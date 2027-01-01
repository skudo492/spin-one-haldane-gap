"""Alternative check on the thermal inputs. No code is loaded from certificate/.
It uses the unconditioned Bessel expansion to bound the coefficient discrepancy,
and the saved exact column totals. It assumes the positive-vector comparisons
and the integer generation algorithm as documented in the paper.
"""

import argparse
import re
from pathlib import Path

from flint import arb, ctx

ctx.prec = 320
here = Path(__file__).resolve().parents[1]


def coeffs(folder, n):
    k, a, b, h, *c = map(int, (folder / "input" / f"c{n}.txt").read_text().split())
    assert k == n and len(c) == h
    assert (
        a == (4 if n < 14 else 3)
        and b == [39, 35, 29, 24, 18, 13, 7, 2, -4, -9, 5][n - 4]
    )
    assert a * n - b <= 64 and abs(b) + a * n <= 64
    Q = 2**53
    t = arb(400) / a
    exact = [(-t).exp() * t.bessel_i(i) * (1 + (i > 0)) for i in range(h)]
    # exp(t(cos(theta)-1)) has coefficient exp(-t) I_0(t) at zero and
    # twice exp(-t) I_j(t) at positive j. All coefficients sum to one.
    tail = 1 - sum(exact)
    assert tail > 0
    err = tail + sum(abs(w - arb(v) / Q) for w, v in zip(exact, c))
    assert err < arb("1e-13") and sum(i * u for i, u in enumerate(c)) < Q * arb("12.9")
    return (arb(64) - b) / a, h, err


def dimensions(n):
    p = [1]
    for j in range(n):
        a = [0] * (len(p) + 2)
        for i, k in enumerate(p):
            for offset in range(3):
                a[i + offset] += k
        p = a
    return p[n:]


def batch(path, n, m, t, dim, reps):
    pos = mass = total = 0
    for line in (path / "raw" / f"t{n}_{m}_{t}.txt").read_text().splitlines():
        a, b, c, d, e, f, width, mu, x, y = map(int, line.split())
        assert (a, b, c, d, e, f) == (n, m, t, dim, reps, pos)
        assert 0 < width <= 128 and width <= mu <= 4 * n * width
        assert 0 <= x < 2**64 and 0 <= y < 2**64
        value = (x << 64) | y
        assert value < mu * 2**110
        pos += width
        mass += mu
        total += value
    assert pos == reps and mass == dim * (1 + (m > 0))
    return total


def inspect(folder, printed, limit):
    recs = {}
    for row in (folder / "floors.log").read_text().splitlines():
        n, m, d, c, k, z = map(int, row.split())
        recs[n, m] = (d, c)
    assert len(recs) == 110
    records = 0
    for n in range(4, limit + 1):
        a, h, delta = coeffs(folder, n)
        ds = dimensions(n)
        assert ds[0] + 2 * sum(ds[1:]) == 3**n
        noise = arb(0)
        raw = [0] * 4
        for m, d in enumerate(ds):
            count, reps = recs[n, m]
            assert d == count
            # A slightly tighter accumulated rounding bound uses a half-unit
            # in the final iteration and h-1 full units in the others.
            eps = delta + (arb(h) - arb(1) / 2) * arb(d).sqrt() / 2**53
            noise += d * (1 + (m > 0)) * eps**2
            for t in range(4):
                raw[t] += batch(folder, n, m, t, d, reps)
            records += 4
        error = noise.sqrt()
        scale = ((a - arb("1.401482") * n) * arb("6.25")).exp()
        margins = []
        for t, w in enumerate(raw):
            z = (arb(w) / 2**109).sqrt()
            assert z > error
            center = printed[n][t]
            low = ((z - error) * scale) ** 2
            high = ((z + error) * scale) ** 2
            margin = arb("1e-7") - abs(center - low).max(abs(high - center))
            assert margin > 0
            margins.append(float(margin))
        print("n", n, "minimum remaining width", min(margins))
    print(
        "Rechecked", records, "integer subtotals against the printed trace intervals."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without optimization")
    p = argparse.ArgumentParser()
    p.add_argument("--certificate", type=Path, default=here / "certificate")
    p.add_argument("--paper", type=Path, default=here / "paper")
    p.add_argument("--limit", type=int, default=14)
    args = p.parse_args()
    assert 4 <= args.limit <= 14
    printed = {}
    for line in (args.paper / "data.tex").read_text().splitlines():
        if re.match(r"^\d+ & \d+\.", line):
            n, *els = line.rstrip("\\").split("&")
            printed[int(n)] = [arb(x.strip()) for x in els]
    inspect(args.certificate, printed, args.limit)
