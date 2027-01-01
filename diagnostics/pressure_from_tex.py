"""Second implementation of the long-ring calculation, using Arb instead of
the Fraction checker. Reads the manuscript's two pressure tables and the
four columns of trial energy bounds directly. Assumes the initial spectral
estimates, Z*(48) < 1.030959, and the trial inequalities, including variances.
No imports from certificate/. Run from any directory with python-flint 0.9.
"""

import sys
from itertools import product
from pathlib import Path

from flint import arb as R
from flint import ctx

ctx.prec = 2304
paper = Path(__file__).resolve().parents[1] / "paper"
if len(sys.argv) == 2:
    paper = Path(sys.argv[1])


def text(name):
    return (paper / (name + ".tex")).read_text(encoding="utf-8")


def readreal(token):
    s = token.strip("$ ").replace(r"\cdot10^{", "e").replace("}", "")
    return R(s)


def steps(name):
    out = []
    for row in text(name).splitlines():
        cols = row.rstrip("\\").split("&")
        if len(cols) != 9 or not cols[0].isdigit():
            continue
        idx, temp, n, m, u, ca, cb, r, j = cols
        if cb == "same":
            cb = ca
        assert int(idx) == len(out) + 1
        b = (
            R(175) * 2 ** (len(out) - 3)
            if len(out) >= 3
            else R(175) / 2 ** (3 - len(out))
        )
        assert b == readreal(temp)
        out.append((b, int(n), int(m), int(u), readreal(ca), readreal(cb), R(r), R(j)))
    return out


def readtrials():
    sizes = (48, 112, 180, 328)
    d = {n: [] for n in sizes}
    for line in text("data").splitlines():
        fields = [e.strip() for e in line.rstrip("\\").split("&")]
        if len(fields) != 5 or not fields[0].isdigit() or not fields[-1].isdigit():
            continue
        for n, v in zip(sizes, fields[1:]):
            if v:
                assert int(fields[0]) == len(d[n])
                d[n].append(R(v) / 10**9)
    assert [len(d[n]) for n in sizes] == [6, 11, 17, 20]
    return d


def big(a, b):
    return (a + b + abs(a - b)) / 2


def atmost(x, y, label):
    if not x < y:
        raise AssertionError((label, str(x)[:75], str(y)[:75]))


def pop(a):
    return 3 * a[0] + 6 * sum(a[1:])


def powpop(a, t):
    return pop([x**t for x in a])


def rise(z, floor, c, t):
    return c * ((floor + z / c) ** t - floor**t)


def remaining(r, s, t):
    e = r - pop(s)
    assert e > 0
    return powpop(s, t) + big(e**t, rise(e, s[0], 3, t))


def purity(y):
    assert y.exp() < 2
    z = (2 * (-y).exp() - 1).sqrt()
    return (1 - z) / (1 + z)


def heatweights(n, b):
    return [(-b * x).exp() for x in E[n]]


def base(n):
    cr = [R(x) ** n for x in ("0.738", "0.544", "0.714", "0.855", "0.812")]
    a, z, e, v, w = cr
    return a + 4 * z + 5 * e + 3 * (v + w), a + z + 2 * e


def hot(n):
    return R("1.00060246") ** n + base(n)[0]


E = readtrials()
g0 = (R(112) * R("12.5") * R(".000002016598")).exp()
b0 = R("12.5")
t0 = R(7) / 4
prior = R(".00121")
lo = R("1.000052")
split = R("1.000067")
hi = R("1.000125")
rho1 = R(".87466")
tau1 = R(".846")


def prepare():
    assert g0 > 1 + base(112)[0] and g0**2 > 1 + (hot(28) ** 2 - 1) ** 4
    a = heatweights(48, b0)
    z48 = (R("1.030959") - pop(a)) ** t0 + powpop(a, t0)
    assert z48 > lo**48 and lo**112 + (z48 - lo**48) ** (R(7) / 3) < g0**t0 + pop(
        heatweights(112, b0 * t0)
    )
    c = heatweights(112, b0)
    assert hi**112 > (hot(112) - pop(c)) ** t0 + powpop(c, t0)
    assert z48 / lo**48 - 1 < 3 * rho1**48 < 1
    s, j = base(18)
    assert ((1 + s) ** t0 + 3 * (1 + (4 * j - s) / 3) ** t0) * (
        R("1.00060246") ** t0 / lo
    ) ** 18 / 4 - 1 < tau1**18


def seed(g, sharp):
    a = heatweights(112, b0)
    if not sharp:
        return 2 * remaining(hot(112) - g, a, t0) / (g**t0)
    grid = [410300, 432984, 494658, 582616, 686180]
    a[:5] = [(-b0 * y / 10**6).exp() for y in grid]
    w = hot(112) - g - pop(a)
    A = tuple(map(R, (".40788", ".43106", ".49105")))
    B = tuple(map(R, (".5322", ".5900", ".5883")))
    z = tuple(map(R, (".00055", ".00066", ".00058")))
    v = [290, 300, 330]
    assert w > sum(z)
    for i, c in enumerate((3, 6, 6)):
        assert a[i] + z[i] / c > (-b0 * A[i]).exp()
        assert (w - z[i]) / c < (-b0 * B[i]).exp()
        x = R(grid[i] - 1) / 10**6
        y = R(grid[i]) / 10**6
        assert A[i] < x < y < B[i]
        assert (x - A[i]) * (B[i] - y) > R(v[i]) / 10**6
    top = R(0)
    for flags in product((0, 1), repeat=3):
        extra = 0
        r = w
        for i, c in enumerate((3, 6, 6)):
            if flags[i]:
                extra += rise(z[i], a[i], c, t0)
                r -= z[i]
        top = big(top, extra + big(r**t0, rise(r, a[3], 6, t0)))
    return 2 * (powpop(a, t0) + top) / (g**t0)


def fbound(temp, n, e, press, rcap, t):
    p = purity(n * press + 2 * (1 + 3 * e**n).log())
    if n > 328:
        return 2 * p**t
    g = rcap ** (n * temp / (b0 * t0)) * (1 + 3 * e**n)
    return 2 * remaining(p, [w / g for w in heatweights(n, temp)], t)


def rotations(tested, rates, rg):
    t = R(15) / 8
    a, c = R(".88661"), R(".89311")
    for i, proposed in enumerate((a, c)):
        _, d, _, _ = tested[i]
        r, h, m0, u0 = rates[i]
        s, j, m, u = rates[i + 1]
        assert m0 <= m and u0 <= u <= m and j < proposed
        x = (2 - t) * (m * d / 2 + (1 + 3 * r**m).log()).exp() + (t - 1) * (
            1 + 3 * s**m
        )
        y = (u * d / 2 + (1 + h**u).log()).exp()
        assert x < 1 + 3 * proposed**m < 2 and y < 1 + j**u
    b, d, r, _ = tested[0]
    q = fbound(b, 180, r, d, rg, t)
    bound = (q + (1 + 3 * c**180).log()) / 180
    assert bound < R("6.25e-9")
    vals = []
    for n in range(150, 176):
        x = n * R("6.25e-9") + 2 * (1 + 3 * a**n).log() - (1 - 3 * c**n).log()
        p = purity(x) * (b * t * R(7) / 20).exp()
        assert p < R(".995")
        vals.append(float(p))
    print("Arb rotations, pressure and maximum ratio", float(bound), max(vals))


def walk(sharp, Bcase):
    rows = steps("refinement" if sharp else "finish")
    assert len(rows) == 7 + int(sharp)
    rg = hi if Bcase else split
    g = R("1.00355") if Bcase else g0
    # At each endpoint directly test the two powers, before replacing
    # either with the rate of the following row.
    D = prior
    rates = [(rho1, tau1, 48, 18)]
    tested = []
    for i, (b, n, m, u, d1, d2, front, half) in enumerate(rows):
        rho, tau, ma, ua = rates[-1]
        assert max(ma, ua) <= u <= m < n and n % 2 == m % 2 == u % 2 == 0
        if i:
            assert rates[i - 1][2] <= n
            q = fbound(b / 2, n, rates[i - 1][0], D, rg, R(2))
        else:
            q = seed(g, sharp)
            if not Bcase:
                assert (R("1.00355") ** t0) * (1 + q / 2) < split**112
        d = d2 if Bcase else d1
        assert 0 < d < D
        P = 1 + 3 * rho**m
        if not i:
            w = [x / rg**m for x in heatweights(m, b)]
            X = (P - pop(w)) ** 2 + powpop(w, R(2))
        else:
            X = P**2
        Y = 1 + 3 * rho**u
        avg = (Y**2 + 3 * ((4 * (1 + tau**u) - Y) / 3) ** 2) / 4
        for left, x in enumerate((D, d)):
            f = (m * x).exp() * X - 1
            j = (u * x).exp() * avg - 1
            assert 0 < f < 1 and j > 0
            z = 3 * big((f / 3) ** (R(n) / m), j ** (R(n) / u))
            atmost(q + z, n * x, (i, left, "pressure"))
            if left:
                assert f < 3 * front**m and j < half**u and half < front
                atmost(q + 3 * front**n, n * x, (i, "rounded rate"))
        print(
            "Arb",
            "7/20" if sharp else "1/3",
            "B" if Bcase else "A",
            i + 1,
            "upper ratio",
            float((q + 3 * front**n) / (n * d)),
        )
        rates.append((front, half, m, u))
        tested.append((b, d, rho, front))
        D = d

    goal = R(7) / 20 if sharp else R(1) / 3
    if sharp:
        rotations(tested, rates, rg)
        seg = [
            (176, 199, 1),
            (200, 209, 1),
            (210, 310, None),
            (311, 628, 2),
            (629, 1216, 3),
            (1217, 2368, 4),
            (2369, 4680, 5),
            (4681, 9360, 6),
        ]
    else:
        seg = [
            (193, 310, 1),
            (311, 628, 2),
            (629, 1216, 3),
            (1217, 2368, 4),
            (2369, 4680, 5),
        ]
    for low, h, i in seg:
        if i is None:
            b, d, r, s = tested[1]
            b3, d3, _, _ = tested[2]
            t = R(5) / 4
            q = fbound(b, 328, r, d, rg, t)

            def corr(n):
                return (t * d3 * n / 2).exp() * (1 + 3 * s**n) ** t - 1

            assert (q + corr(328).log1p()) / 328 < R("2.52e-11")
            b *= t
            rp = 3 * s**low
            rpp = corr(low)
            d = R("2.52e-11")
        else:
            b, d, r, s = tested[i]
            assert low >= max(rates[i][2], rates[i + 1][2])
            rp = 3 * r**low
            rpp = 3 * s**low
        x = h * d + 2 * (1 + rp).log() - (1 - rpp).log()
        atmost(purity(x), (-b * goal).exp(), ("cover", low, h))
    n = seg[-1][1]
    b, d, r, _ = tested[-1]
    v = R("1e-427" if sharp else "6e-205")
    assert n * d < v and 3 * r**n < v / 8 and 16 * v < (-b * goal).exp()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be on")
    prepare()
    for sharp in (False, True):
        for case in (False, True):
            walk(sharp, case)
    print(
        "The manuscript pressure tests were reproduced with Arb at", ctx.prec, "bits."
    )
