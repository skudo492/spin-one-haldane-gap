"""Variances of momentum trials via ordered products of zero, one or two bonds.
For positive orders, overlapping bonds are grouped into one connected tile.
"""

import json
import sys
import time
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from flint import arb, arb_mat

from trials import blocks, decode, fourier, ident, product_block, round_up

# (number of sites, derivative order) -> positions of the applied ordered bonds
OPTIONS = {(1, 0): [()], (2, 1): [(0,)], (2, 2): [(0, 0)], (3, 2): [(0, 1), (1, 0)]}


def moves(word, i):
    a, b = word[i : i + 2]
    if a * b:
        yield word, a * b
    for v in (-1, 1):
        if abs(a + v) <= 1 and abs(b - v) <= 1:
            yield word[:i] + (a + v, b - v) + word[i + 2 :], 1


def apply_local(word, seq):
    if not seq:
        yield word, 1
        return
    for w, c in moves(word, seq[0]):
        for v, d in apply_local(w, seq[1:]):
            yield v, c * d


def local_matrix(length, order):
    table = []
    for w in product((-1, 0, 1), repeat=length):
        row = defaultdict(int)
        for seq in OPTIONS[length, order]:
            for v, a in apply_local(w, seq):
                row[v] += a
        table.append((w, tuple((v, a) for v, a in row.items() if a)))
    return table


LOCAL = {p: local_matrix(*p) for p in OPTIONS}


def marks(letter):
    # For each tile containing one designated site give the number of sites
    # to its left and right, the order, and the local trial pattern.
    return [
        (i, length - 1 - i, s, "a" * i + letter + "a" * (length - 1 - i))
        for length, s in OPTIONS
        for i in range(length)
    ]


def local_transfers(doc):
    a, b = decode(doc, "A"), decode(doc, "B")
    sectors = blocks(doc["q"])
    pairs = {"a": (a, a), "x": (b, a), "y": (a, b), "z": (b, b)}

    @lru_cache(None)
    def word_product(pattern, layer, w):
        if len(pattern) == 1:
            return pairs[pattern][layer][w[0] + 1]
        return (
            word_product(pattern[:-1], layer, w[:-1])
            * pairs[pattern[-1]][layer][w[-1] + 1]
        )

    @lru_cache(None)
    def entries(pattern, s):
        out = []
        for w, row in LOCAL[len(pattern), s]:
            if not row:
                continue
            z = arb_mat(len(doc["q"]), len(doc["q"]))
            for v, c in row:
                z += word_product(pattern, 1, v) * c
            out.append((word_product(pattern, 0, w), z))
        return tuple(out)

    @lru_cache(None)
    def loc(delta, pattern, s):
        e = delta - 2 * pattern.count("x") + 2 * pattern.count("y")
        return product_block(entries(pattern, s), sectors[delta], sectors[e])

    return loc, sectors


def arc(loc, delta):
    # Triple at length r = identity weight, H_open, H_open squared.
    t = loc(delta, "a", 0)
    o = loc(delta, "aa", 1)
    d2 = loc(delta, "aa", 2)
    d3 = loc(delta, "aaa", 2)
    d = t.nrows()
    zero = arb_mat(d, d)

    @lru_cache(maxsize=22)
    def get(n):
        assert n >= 0
        if n == 0:
            return ident(d), zero, zero
        if n == 1:
            return t, zero, zero
        if n == 2:
            return t * t, o, d2
        a = n // 2
        b = n - a
        p, h, w = get(a)
        q, g, u = get(b)
        shorter_left, k, _ = get(a - 1)
        r, j, _ = get(b - 1)
        cross = shorter_left * o
        v = (
            w * q
            + p * u
            + 2 * (h * g + k * o * r + cross * j)
            + shorter_left * d2 * r
            + shorter_left * d3 * get(b - 2)[0]
        )
        if a >= 2:
            v += get(a - 2)[0] * d3 * r
        return p * q, h * q + p * g + cross * r, v

    return get


def variance(doc, n, last=10, verbose=False):
    assert n >= 8 and n % 2 == 0 and 0 <= last < n // 2 - 1
    loc, sec = local_transfers(doc)
    result = [[arb(0) for d in range(n // 2 + 1)] for s in range(3)]
    t0 = time.monotonic()
    for delta in sorted(sec):
        right = arc(loc, delta)

        # A connected tile contains both distinguished sites. This also
        # handles the coincident case with the single marked letter z.
        def joint(d, i, j, degree, name):
            a = loc(delta, name, degree)
            y = n - len(name)
            for c in range(3 - degree):
                weight = 2 if c == degree == 1 else 1
                result[degree + c][d] += weight * (a * right(y)[c]).trace()

        for info in marks("z"):
            joint(0, *info)
        for d in (1, 2):
            for length, s in OPTIONS:
                for i in range(length - d):
                    j = length - d - 1 - i
                    joint(d, i, j, s, "a" * i + "x" + "a" * (d - 1) + "y" + "a" * j)
        middle = delta - 2
        if middle in sec:
            left = arc(loc, middle)
            # Every other contribution contains separate tiles at the two
            # defects. Only a crossing from r to r-2 and back is needed.
            for d in range(1, n // 2 + 1):
                x = d - 1
                y = n - 1 - d
                # Contract the right arc after grouping terms with the
                # same degree and the same number of removed right sites.
                grouped = {}
                for i, j, p, name in marks("x"):
                    if j > x:
                        continue
                    a = loc(delta, name, p)
                    store = {}
                    for h, k, q, other in marks("y"):
                        if p + q > 2 or j + h > x or i + k > y:
                            continue
                        b = loc(middle, other, q)
                        for u in range(3 - p - q):
                            key = (x - j - h, u)
                            if key not in store:
                                store[key] = a * left(key[0])[u]
                            v = store[key] * b
                            deg = p + q + u
                            # Two disjoint first-order insertions have two orders.
                            if deg == 2 and max(p, q, u) == 1:
                                v *= 2
                            name2 = (y - i - k, deg)
                            if name2 in grouped:
                                grouped[name2] += v
                            else:
                                grouped[name2] = v
                for (r, s), c in grouped.items():
                    for j in range(3 - s):
                        weight = 2 if j == s == 1 else 1
                        result[j + s][d] += weight * (c * right(r)[j]).trace()
            left.cache_clear()
            del left
        right.cache_clear()
        loc.cache_clear()
        if verbose:
            print(
                "sector",
                delta,
                len(sec[delta]),
                round(time.monotonic() - t0, 1),
                result[2][0],
                flush=True,
            )
    res = []
    for k in range(n // 2, n // 2 + last + 1):
        v, h, g = [fourier(z, n, k) for z in result]
        assert v > 0
        shift = h / v + arb(700741 * n) / 500000
        var = g / v - (h / v) ** 2
        if verbose:
            print("k", k, "energy", shift, "variance", var, flush=True)
        assert var > 0
        res.append((shift, var))
    return res


def main():
    doc = json.loads(Path("tensors30.json").read_text())
    n = int(sys.argv[1])
    z = variance(doc, n, int(sys.argv[2]), True)
    data = [
        [round_up(e, 10**9), -round_up(-e, 10**9), round_up(v, 10**9)] for e, v in z
    ]
    print(n, json.dumps(data), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    main()
