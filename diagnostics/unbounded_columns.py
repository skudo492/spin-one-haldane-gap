"""Independent Python calculation of all small-ring batch integers.

Use spin tuples, explicit orbits, and ordinary sparse integer matrices. The
third- and quarter-turn cases are realified as block matrices of twice the
physical dimension. All arithmetic, including the rounding division, uses
unbounded Python integers. No imports from the proof programs.
"""

from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "certificate"


def columns(words):
    present = set()
    for i, word in enumerate(words):
        if word in present:
            continue
        orbit = set()
        for s in (word, word[::-1]):
            for j in range(len(s)):
                rotation = s[j:] + s[:j]
                orbit.add(rotation)
                orbit.add(tuple(-x for x in rotation))
        assert not present.intersection(orbit)
        present.update(orbit)
        yield i, len(orbit)
    assert len(present) == len(words) * (1 + (sum(words[0]) > 0))


def rotation(t):
    if t == 0:
        return ((1,),)
    if t == 1:
        return ((-1,),)
    if t == 2:
        return ((0, -1), (1, -1))
    return ((0, -1), (1, 0))


def matrix(words, twist, a, b):
    # Coefficients of b I - a H in the column basis [u] or [u | v].
    # The first spin of the lexicographic tuple has the highest place value.
    d = len(words)
    n = len(words[0])
    ids = {w: i for i, w in enumerate(words)}
    turn = rotation(twist)
    width = len(turn)
    inverse = turn if width == 1 else ((turn[1][1], 1), (-1, 0))
    identity = ((1,),) if width == 1 else ((1, 0), (0, 1))
    entries = [[] for _ in range(width * d)]
    for i, word in enumerate(words):
        diag = b - a * sum(word[j - 1] * word[j] for j in range(n))
        for s in range(width):
            entries[i + s * d].append((i + s * d, diag))
        for j in range(n):
            for step in (-1, 1):
                new = list(word)
                new[j] += step
                new[j - 1] -= step
                dest = ids.get(tuple(new))
                if dest is None:
                    continue
                unit = identity if j else (turn if step > 0 else inverse)
                for s in range(width):
                    for h, c in enumerate(unit[s]):
                        if c:
                            entries[i + s * d].append((dest + h * d, -a * c))
    return entries


def evaluate(entries, twist, coeff, col):
    x = [0] * len(entries)
    y = [0] * len(entries)
    for k in reversed(range(len(coeff))):
        factor = 2 if k == 0 else 1
        z = []
        for row, old in zip(entries, y, strict=True):
            dot = 0
            for j, val in row:
                dot += val * x[j]
            z.append((dot + 16) // 32 - factor * old)
        z[col] += factor * coeff[k]
        x, y = z, x
    q = sum(v * v for v in x)
    if twist == 2:
        d = len(x) // 2
        q -= sum(u * v for u, v in zip(x[:d], x[d:], strict=True))
    return 2 * q


def verify(n):
    index, a, b, length, *c = map(
        int, (ROOT / "input" / f"c{n}.txt").read_text().split()
    )
    assert n == index and length == len(c)
    sectors = [[] for _ in range(n + 1)]
    for w in product((-1, 0, 1), repeat=n):
        if sum(w) >= 0:
            sectors[sum(w)].append(w)
    count = mass = batches = 0
    for m, words in enumerate(sectors):
        reps = list(columns(words))
        for twist in range(4):
            entries = matrix(words, twist, a, b)
            lines = (ROOT / "raw" / f"t{n}_{m}_{twist}.txt").read_text().splitlines()
            cursor = 0
            for line in lines:
                i, j, t, d, r, start, width, weight, hi, lo = map(int, line.split())
                assert (i, j, t, d, r, start) == (
                    n,
                    m,
                    twist,
                    len(words),
                    len(reps),
                    cursor,
                )
                batch = reps[cursor : cursor + width]
                assert width == len(batch) and sum(w for _, w in batch) == weight
                total = sum(w * evaluate(entries, twist, c, s) for s, w in batch)
                assert total == hi * 2**64 + lo, (n, m, twist, start)
                mass += weight
                count += width
                cursor += width
                batches += 1
            assert cursor == len(reps)
    assert mass == 4 * 3**n
    print(
        "n", n, "columns", count, "batches", batches, "physical mass", mass, flush=True
    )
    return count, batches


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without optimization")
    cols, batches = zip(*(verify(n) for n in range(4, 9)), strict=True)
    print(
        "Exact match with unbounded integers for",
        sum(cols),
        "columns in",
        sum(batches),
        "batches.",
    )
