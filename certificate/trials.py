"""Check finite-periodic variational inequalities with rigorous Arb ball arithmetic.
The dyadic tensors are data, not rounded observations to be trusted.
"""

import json
import sys
import time
from functools import lru_cache
from itertools import product
from pathlib import Path

from flint import arb, arb_mat, ctx

ctx.prec = 144
S = range(3)  # index s corresponds to the physical label s-1
H = []
for s, t in product([0, 2], repeat=2):
    H.append((s, t, s, t, (s - 1) * (t - 1)))
for s, t in product([0, 1], [1, 2]):
    H.extend(((s, t, s + 1, t - 1, 1), (s + 1, t - 1, s, t, 1)))


def decode(doc, name):
    q = doc["q"]
    d = len(q)
    a = [arb_mat(d, d) for _ in S]
    for s, i, j, x in doc[name]:
        assert 0 <= s < 3 and 0 <= i < d and 0 <= j < d
        assert q[j] - q[i] == 2 * (s - 1 - (name == "B"))
        assert a[s][i, j] == 0 and type(x) is int
        a[s][i, j] = arb((x, -28))
    return tuple(a)


def blocks(q):
    b = {}
    for i, j in product(range(len(q)), repeat=2):
        b.setdefault(q[i] - q[j], []).append((i, j))
    return b


def product_block(terms, r, c):
    def piece(x, y):
        return arb_mat(len(r), len(c), [x[i, u] * y[j, v] for i, j in r for u, v in c])

    it = iter(terms)
    out = piece(*next(it))
    for x, y in it:
        out += piece(x, y)
    return out


def T(a, b, r, c):
    return product_block(zip(a, b), r, c)


def bond(a, b, d, e, r, c):
    return product_block(
        ((a[s] * d[t], (b[u] * e[v]) * h) for s, t, u, v, h in H), r, c
    )


def ident(n):
    a = arb_mat(n, n)
    for i in range(n):
        a[i, i] = 1
    return a


def ground(doc, L, verbose=False):
    a = decode(doc, "A")
    nor = arb(0)
    en = arb(0)
    for delta, r in sorted(blocks(doc["q"]).items()):
        t = T(a, a, r, r)
        o = bond(a, a, a, a, r, r)
        p = t ** (L - 2)
        nor += (p * (t * t)).trace()
        en += (p * o).trace()
        if verbose:
            print("ground", L, delta, len(r), nor, en, flush=True)
    assert nor > 0
    return en / nor


def segment(t, o):
    # Output products and one internal bond sum, in a homogeneous stretch.
    # Splitting near the middle reduces radii growth of ball enclosures.
    n = t.nrows()

    @lru_cache(maxsize=26)
    def get(d):
        if d == 0:
            return ident(n), arb_mat(n, n)
        if d == 1:
            return t, arb_mat(n, n)
        if d == 2:
            return t * t, o
        a = d // 2
        b = d - a
        p, x = get(a)
        q, y = get(b)
        return p * q, x * q + p * y + get(a - 1)[0] * o * get(b - 1)[0]

    return get


def corr(delta, bl, a, b, L, nor, en):
    # The first layer has its B at zero, the second at d.
    # m is the charge after site zero when d>0.
    r = bl[delta]
    prev = segment(T(a, a, r, r), bond(a, a, a, a, r, r))
    p, g = prev(L - 1)
    same = T(b, b, r, r)
    edge = bond(b, b, a, a, r, r) + bond(a, a, b, b, r, r)
    nor[0] += (same * p).trace()
    en[0] += (same * g + edge * prev(L - 2)[0]).trace()
    if delta - 2 not in bl:
        # An exchange straddling both defects need not have an m cut.
        en[1] += (bond(b, a, a, b, r, r) * prev(L - 2)[0]).trace()
        prev.cache_clear()
        return
    m = bl[delta - 2]
    mid = segment(T(a, a, m, m), bond(a, a, a, a, m, m))
    # K: row r to column m. J: row m to column r.
    k = T(b, a, r, m)
    j = T(a, b, m, r)
    kl = bond(a, a, b, a, r, m)
    kr = bond(b, a, a, a, r, m)
    jl = bond(a, a, a, b, m, r)
    jr = bond(a, b, a, a, m, r)
    kj = bond(b, a, a, b, r, r)
    for d in range(1, L // 2 + 1):
        x = d - 1
        y = L - d - 1
        f, u = mid(x)
        p, g = prev(y)
        kf = k * f
        c = kf * j
        nor[d] += (c * p).trace()
        inside = (
            kj
            if x == 0
            else k * u * j + kr * mid(x - 1)[0] * j + k * mid(x - 1)[0] * jl
        )
        outside = kl * f * j + kf * jr
        en[d] += (inside * p + c * g + outside * prev(y - 1)[0]).trace()
    mid.cache_clear()
    prev.cache_clear()


def fourier(arr, L, k):
    # For real amplitudes symmetry gives a[L-d]=a[d].
    assert L % 2 == 0
    return (
        arr[0]
        + (-1) ** k * arr[-1]
        + 2 * sum(arr[d] * (arb(2 * k * d) / L).cos_pi() for d in range(1, L // 2))
    )


def magnon(doc, L, K, verbose=False):
    assert L >= 6 and L % 2 == 0 and 0 <= K < L // 2
    a = decode(doc, "A")
    b = decode(doc, "B")
    bl = blocks(doc["q"])
    nor = [arb(0) for _ in range(L // 2 + 1)]
    en = [arb(0) for _ in range(L // 2 + 1)]
    tic = time.monotonic()
    for delta in sorted(bl):
        corr(delta, bl, a, b, L, nor, en)
        if verbose:
            print(
                "corr",
                L,
                delta,
                len(bl[delta]),
                round(time.monotonic() - tic, 2),
                nor[0],
                en[0],
                flush=True,
            )
    out = []
    for k in range(L // 2, L // 2 + K + 1):
        v = fourier(nor, L, k)
        w = fourier(en, L, k)
        assert v > 0
        y = w / v + arb(700741 * L) / 500000
        if verbose:
            print("k", k, "norm/L", v, "shifted energy", y, flush=True)
        out.append(y)
    return out


def round_up(v, scale):
    k = int((v * scale).upper().ceil().unique_fmpz())
    assert v * scale < k or v * scale == k
    return k


def check_ground(doc, L, amt, verbose=False):
    y = ground(doc["ground"], L, verbose)
    assert y * 10**12 < -amt
    return y


def check_magnons(doc, L, values, verbose=False):
    x = magnon(doc["magnon"], L, len(values) - 1, verbose)
    assert all(y * 10**9 < a for a, y in zip(values, x))
    return x


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be on")
    doc = json.loads(Path(sys.argv[1]).read_text())
    L = int(sys.argv[2])
    if len(sys.argv) == 3:
        v = ground(doc["ground"], L, True)
        print("ground", L, v, "lower bound on -E/L x 10^12", -round_up(v, 10**12))
    else:
        vals = magnon(doc["magnon"], L, int(sys.argv[3]), True)
        print("magnon", L, [round_up(x, 10**9) for x in vals])
