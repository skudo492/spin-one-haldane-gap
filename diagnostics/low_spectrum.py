"""Floating-point diagnostic for n=9,...,14. No inputs to the proof.

Move each boundary angle uniformly onto the bonds by a diagonal change of
basis. Project onto momenta of this translation-invariant Hamiltonian. Within
each momentum and each |magnetization| up to three include at least the eight
lowest numerical energies, unless the block is smaller. Truncation and solver
errors in this independent diagnostic are not bounded rigorously.
"""

import os
from math import exp, fsum, pi
from pathlib import Path

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "certificate"
ANGLES = (0, pi, 2 * pi / 3, pi / 2)
SHIFT, BETA = 1.401482, 12.5


def raw_approximation(n, w):
    total = 0
    for m in range(n + 1):
        lines = (ROOT / "raw" / f"t{n}_{m}_{w}.txt").read_text().splitlines()
        for line in lines:
            hi, lo = map(int, line.split()[-2:])
            total += (hi << 64) + lo
    floor = {9: 51 / 4, 10: 57 / 4, 11: 62 / 4, 12: 68 / 4, 13: 73 / 4, 14: 59 / 3}[n]
    return (total / 2**109) * exp(BETA * (floor - n * SHIFT))


def momenta(n, m):
    # Base-3 digits shifted up by one from their spin labels.
    z = 3**n

    def translate(x):
        return x // 3 + (x % 3) * (z // 3)

    charges = np.zeros(z, np.int8)
    for j in range(n):
        s = 3**j
        charges[s : 2 * s] = charges[:s] + 1
        charges[2 * s : 3 * s] = charges[:s] + 2
    words = np.flatnonzero(charges == n + m).astype(np.int32)
    representative = np.ones(len(words), bool)
    x = words.copy()
    for j in range(1, n):
        x = translate(x)
        representative &= x >= words
    reps = words[representative]
    d = len(reps)
    which = np.full(z, -1, np.int32)
    offset = np.zeros(z, np.int8)
    period = np.full(d, n, np.int32)
    x = reps.copy()
    for j in range(n):
        if j > 0:
            period[(x == reps) & (period > j)] = j
        which[x] = np.arange(d)
        offset[x] = j
        x = translate(x)
    assert np.all(x == reps) and period.sum() == len(words)
    diag = np.zeros(d)
    rows, cols, translations, moves = [], [], [], []
    for j in range(n):
        a, b = 3**j, 3 ** ((j + 1) % n)
        left, right = (reps // a) % 3 - 1, (reps // b) % 3 - 1
        diag += left * right
        for step in (-1, 1):
            i = np.flatnonzero((left != step) & (right != -step))
            target = reps[i] + (a - b) * step
            rows.append(which[target])
            cols.append(i)
            translations.append(offset[target])
            moves.append(np.full_like(target, step))
    r, c, g, h = map(np.concatenate, (rows, cols, translations, moves))
    assert (r >= 0).all()
    factors = np.sqrt(period[c] / period[r])
    # A normalized orbit Fourier sum exists at momentum k only when
    # k * period is divisible by n. Repeated offsets then give the same phase.
    dim = 0
    for k in range(n):
        selected = (period * k) % n == 0
        ok = selected[r] & selected[c]
        local = np.cumsum(selected) - 1
        size = selected.sum()
        dim += size
        indices = local[r[ok]], local[c[ok]]
        for t, theta in enumerate(ANGLES):
            phase = (2 * pi * k * g[ok] + theta * h[ok]) / n
            values = factors[ok] * np.exp(1j * phase)
            matrix = coo_matrix((values, indices), shape=(size, size)).tocsr()
            matrix.setdiag(matrix.diagonal() + diag[selected])
            matrix.sum_duplicates()
            assert np.max(np.abs((matrix - matrix.getH()).data), initial=0) < 1.0e-10
            if t == 0 and 2 * k % n == 0:
                matrix = matrix.real
            yield t, matrix
    assert dim == len(words)


def compare(n):
    rng = np.random.default_rng(20270101 + n)
    parts = [[] for _ in ANGLES]
    for m in range(4):
        for t, mat in momenta(n, m):
            d = mat.shape[0]
            if d <= 64:
                vals = np.linalg.eigvalsh(mat.toarray())
            else:
                vals = eigsh(
                    mat,
                    k=8,
                    which="SA",
                    ncv=36,
                    v0=rng.normal(size=d),
                    tol=1e-11,
                    return_eigenvectors=False,
                )
            # Spin reversal followed by conjugation interchanges +/-m.
            parts[t].extend(
                (1 + int(m > 0)) * exp(-BETA * (v + n * SHIFT)) for v in vals
            )
        print("finished length", n, "magnetization", m, flush=True)
    errors = []
    for t in range(len(ANGLES)):
        numerical = fsum(parts[t])
        target = raw_approximation(n, t)
        errors.append(abs(numerical - target))
        print(
            f"n {n} twist {t} partial {numerical:.14f} integer estimate {target:.14f} "
            f"absolute difference {errors[-1]:.6g}",
            flush=True,
        )
    return max(errors)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without optimization")
    worst = max(compare(n) for n in range(9, 15))
    print("Largest discrepancy across 24 traces", worst)
    assert worst < 1.0e-9
