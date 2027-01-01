"""Many finite rings at once. Same contractions as trials.py, batched by distance.
The two homogeneous arcs between defects have independent lengths x,y.
Only the final Fourier sum requires specifying the total chain length L.
"""

import json
import sys
from pathlib import Path
from time import monotonic

from flint import arb, arb_mat

from trials import T, blocks, bond, decode, round_up, segment


def pack(rows):
    # Row-major vectorization. A product with vec(B^T) gives tr(A B).
    n = rows[0].nrows()
    data = []
    for a in rows:
        assert a.nrows() == a.ncols() == n
        data.extend(a.entries())
    return arb_mat(len(rows), n * n, data)


def left_chunks(a, b, r, m, end, chunk=10):
    # d=0 uses one shared site and r-labels on both sides.
    same = T(b, b, r, r)
    edge = bond(b, b, a, a, r, r) + bond(a, a, b, b, r, r)
    zero = arb_mat(len(r), len(r))
    if not m:
        # The common bond still exists when the unperturbed cut is empty.
        yield 0, 2, pack([same, zero, zero, bond(b, a, a, b, r, r), edge, zero])
        return
    mid = segment(T(a, a, m, m), bond(a, a, a, a, m, m))
    k = T(b, a, r, m)
    j = T(a, b, m, r)
    kl = bond(a, a, b, a, r, m)
    kr = bond(b, a, a, a, r, m)
    jl = bond(a, a, a, b, m, r)
    jr = bond(a, b, a, a, m, r)
    kj = bond(b, a, a, b, r, r)
    for start in range(0, end, chunk):
        c = []
        u = []
        w = []
        for d in range(start, min(end, start + chunk)):
            if d == 0:
                c.append(same)
                u.append(zero)
                w.append(edge)
            else:
                x = d - 1
                p, g = mid(x)
                kp = k * p
                c.append(kp * j)
                w.append(kl * p * j + kp * jr)
                if x == 0:
                    u.append(kj)
                else:
                    z = mid(x - 1)[0]
                    u.append(k * g * j + kr * z * j + k * z * jl)
        yield start, len(c), pack(c + u + w)
    mid.cache_clear()


def batch(bl, delta, a, b, lo, hi, gn, ge, ns, hs, verbose=False):
    r = bl[delta]
    m = bl.get(delta - 2)
    cut = hi // 2 + 1
    left = list(left_chunks(a, b, r, m, cut))
    if verbose:
        print("built left factors", delta, len(r), flush=True)
    # For length n and distance d we need right factors at y=n-1-d
    # and y-1. Extend each block by one on the left.
    o = bond(a, a, a, a, r, r)
    t = T(a, a, r, r)
    get = segment(t, o)
    step = 16
    for start in range(lo // 2 - 1, hi, step):
        stop = min(start + step, hi)
        cols = stop - start
        p = [get(y)[0].transpose() for y in range(start - 1, stop)]
        z = [get(y)[1].transpose() for y in range(start, stop)]
        for n in range(max(lo, start), min(hi + 1, stop)):
            gn[n] += get(n)[0].trace()
            # The n-1 possible bonds in an open segment have equal trace.
            ge[n] += get(n)[1].trace() / (n - 1)
        pp = pack(p).transpose()
        zz = pack(z).transpose()
        for d0, c, v in left:
            if d0 + start + 1 > hi or d0 + c + stop - 1 < lo:
                continue
            f = v * pp
            # Only the first c rows enter the U_y term.
            vf = arb_mat(
                c, v.ncols(), [v[i, j] for i in range(c) for j in range(v.ncols())]
            )
            g = vf * zz
            for i in range(c):
                d = d0 + i
                for j in range(cols):
                    n = d + 1 + start + j
                    if lo <= n <= hi and d <= n // 2:
                        ns[n][d] += f[i, j + 1]
                        hs[n][d] += f[i + c, j + 1] + f[i + 2 * c, j] + g[i, j]
    gn[hi] += get(hi)[0].trace()
    ge[hi] += get(hi)[1].trace() / (hi - 1)
    get.cache_clear()


def project(arr, n, k):
    # Real trial data and reflection of the separation give equal entries at d,n-d.
    s = arr[0]
    if n % 2 == 0:
        s += (-1) ** k * arr[n // 2]
    return s + 2 * sum(
        arr[d] * (arb(2 * k * d) / n).cos_pi() for d in range(1, (n + 1) // 2)
    )


def all_sizes(doc, lo, hi, verbose=False):
    assert 8 <= lo <= hi
    a = decode(doc, "A")
    b = decode(doc, "B")
    bl = blocks(doc["q"])
    gn = [arb(0) for _ in range(hi + 1)]
    ge = [arb(0) for _ in range(hi + 1)]
    ns = [[arb(0) for _ in range(n // 2 + 1)] for n in range(hi + 1)]
    hs = [[arb(0) for _ in range(n // 2 + 1)] for n in range(hi + 1)]
    tic = monotonic()
    for delta in sorted(bl):
        batch(bl, delta, a, b, lo, hi, gn, ge, ns, hs, verbose)
        if verbose:
            print(
                "block",
                delta,
                len(bl[delta]),
                round(monotonic() - tic, 2),
                gn[hi],
                ns[hi][0],
                flush=True,
            )
    data = {}
    for n in range(lo, hi + 1):
        assert gn[n] > 0
        e0 = ge[n] / gn[n]
        # Only k=ceil(n/2)+j. Reflections have identical energies.
        vals = []
        for j in range(min((n - 1) // 2, 1 + n // 12) + 1):
            k = (n + 1) // 2 + j
            assert k < n
            v = project(ns[n], n, k)
            w = project(hs[n], n, k)
            assert v > 0
            y = w / v + arb(700741 * n) / 500000
            vals.append(round_up(y, 10**9))
        data[str(n)] = [-round_up(e0, 10**12), vals]
        if verbose:
            print(n, *data[str(n)], flush=True)
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be on")
    doc = json.loads(Path(sys.argv[1]).read_text())
    result = all_sizes(doc["magnon"], int(sys.argv[2]), int(sys.argv[3]), True)
    Path(sys.argv[4]).write_text(json.dumps(result, indent=1) + "\n", encoding="ascii")
