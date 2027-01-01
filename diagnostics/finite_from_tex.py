"""Independent finite checks on the printed input tables using Arb.

The interpolation polynomial here is obtained from value and derivative
conditions, rather than polynomial division. Assumes the variational tables.
"""

import json
import re
import sys
from itertools import product
from math import comb
from pathlib import Path

from flint import arb as R
from flint import arb_mat, ctx, fmpq_mat

ctx.prec = 352
root = Path(__file__).resolve().parents[1]
paper = root / "paper"
if len(sys.argv) == 2:
    paper = Path(sys.argv[1])


def traces():
    t = {}
    for s in (paper / "data.tex").read_text(encoding="ascii").splitlines():
        if not re.match(r"^\d+ & \d+\.", s):
            continue
        n, *v = s.rstrip("\\").split("&")
        t[int(n)] = [R(a.strip(), R("1e-7")) for a in v]
    assert set(t) == set(range(4, 15))
    # Invert over Q before applying to the interval RHS. Using the same
    # input interval repeatedly in elimination can obscure cancellations.
    H = fmpq_mat([[1, 4, 5, 3], [1, 0, 1, -1], [1, 1, -1, 0], [1, -2, -1, 1]])
    sol = arb_mat(H.inv()) * arb_mat([t[n] for n in range(4, 15)]).transpose()
    return t, {s: [sol[i, j] for j in range(11)] for i, s in enumerate("ABEV")}


def verify_filters(moment):
    ends = {"A": R("1.00060246"), "B": R(".544"), "E": R(".714"), "V": R(".699")}
    neg = R("-.855")
    nodes = {}
    filters = 0
    lines = (paper / "tabular.tex").read_text(encoding="ascii").splitlines()
    for line in lines:
        if not re.match(r"^\$[ABEV]", line):
            continue
        key, *data = [z.strip().strip("$") for z in line.rstrip("\\").split("&")]
        s = key[0]
        if key.endswith("odd") or key.endswith("even"):
            par = key.endswith("odd")
            if not par:
                assert s == "V"
            nodes[s, par] = [(ends[s] if par else neg)] + [
                R(x) / 10**6 for x in data[1:]
            ]
            continue
        c = neg if s == "V" and "-" in key else ends[s]
        v = list(map(int, data))
        assert len(v) == 6
        direction = 1 if c > 0 else -1
        shifts = [
            sum(comb(i, j) * v[i] * c ** (i - j) * direction**j for i in range(j, 6))
            for j in range(6)
        ]
        assert all(x * shifts[0] > 0 for x in shifts)
        # Merge equal powers before substituting the moment intervals.
        total = R(0)
        for k in range(11):
            w = sum(v[i] * v[k - i] for i in range(6) if 0 <= k - i < 6)
            total += w * moment[s][k]
        assert total < c**4 * shifts[0] ** 2
        filters += 1
    assert filters == 3 and len(nodes) == 5
    for key, u in zip(
        "ABEV",
        [
            1 + R(".738") ** 14,
            ends["B"] ** 14,
            ends["E"] ** 14,
            neg**14 + R(".812") ** 14,
        ],
    ):
        assert moment[key][-1] < u
    return nodes


def hermite(n, values, grid):
    c, *xs = grid
    k = n - 4

    def v(x):
        return [x**i for i in range(11)]

    rows = [v(c)]
    rhs = [c**k]
    for x in xs:
        rows.append(v(x))
        rows.append([0] + [i * x ** (i - 1) for i in range(1, 11)])
        rhs.extend([x**k, k * x ** (k - 1)])
    coeff = arb_mat(rows).solve(arb_mat([[x] for x in rhs]))
    if n % 2 == 0:
        # At x=0.699 the divisor has positive sign.
        y = R(".699")
        assert sum(y**i * coeff[i, 0] for i in range(11)) > y**k
    return sum(v * coeff[i, 0] for i, v in enumerate(values))


def exact_small(n):
    # Separate enumeration for (n-H)^120 in the subspace of charge zero.
    q = {s: 0 for s in product(range(3), repeat=n) if sum(s) == n}
    q[(2, 0) * (n // 2) + (1,) * (n % 2)] = 1

    def step(z):
        t = dict.fromkeys(z, 0)
        for v, a in z.items():
            for j in range(n):
                x, y = v[j], v[j - 1]
                t[v] += a * (1 - (x - 1) * (y - 1))
                if x < 2 and y > 0:
                    w = list(v)
                    w[j] += 1
                    w[j - 1] -= 1
                    w = tuple(w)
                    t[w] -= a
                    t[v] -= z[w]
        return t

    for _ in range(120):
        q = step(q)
    y = step(q)
    shift = R("1.401482")
    return n * (1 + shift) - R(sum(q[v] * y[v] for v in q)) / sum(
        x * x for x in q.values()
    )


def main():
    z, mu = traces()
    grid = verify_filters(mu)
    trials = json.loads((root / "certificate" / "rings.json").read_text())
    radii = tuple(map(R, [".738", ".544", ".714", ".855", ".812"]))

    def trace(n):
        if n <= 14:
            return z[n][0]
        if n <= 39 and n % 2:
            return sum(
                h * hermite(n, mu[s], grid[s, True])
                for h, s in zip((1, 4, 5, 3), "ABEV")
            )
        x, y, u, v, w = [q**n for q in radii]
        rest = (
            hermite(n, mu["V"], grid["V", False]) if n % 2 == 0 and n <= 48 else v + w
        )
        return R("1.00060246") ** n + x + 4 * y + 5 * u + 3 * rest

    assert trace(48) < R("1.030959")
    b = R("12.5")
    peak = 0
    even_peak = 0
    for n in range(4, 193):
        f = trace(n)
        if n <= 7:
            en = exact_small(n)
        else:
            eg, es = trials[str(n)]
            en = n * (R("1.401482") - R(eg) / 10**12)
        g = (-b * en).exp()
        assert f < 2 * g
        value = f - g
        if n >= 15:
            w = [(-b * R(e) / 10**9).exp() for e in es]
            assert all(y < w[0] for y in w[1:])
            spare = f - g - 6 * sum(w) + (0 if n % 2 else 3 * w[0])
            value = spare.max(w[0] + spare / 3)
        if n % 2 == 0 and n <= 170:
            q = (f - g) / 3
            if n > 14:
                q -= 2 * sum(w[1:])
            test = q * (b * 37 / 100).exp() / g
            assert 0 < test < 1, n
            even_peak = max(even_peak, float(test.upper()))
        goal = R(7) / 20 if n <= 175 else R(1) / 3
        assert value < g * (-b * goal).exp(), n
        peak = max(peak, float((value * (b * goal).exp() / g).upper()))
    print("Printed filter data, 48-site input and all lengths 4 through 192 passed.")
    print("Maximum normalized short-length test", peak)
    print("Maximum short even test for 37/100", even_peak)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be on")
    main()
