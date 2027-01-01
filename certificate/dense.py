"""Independent floating-point check on small chains. For diagnostics only.
Numpy reconstructs the Hamiltonian from the physical spin raising matrix.
No Chebyshev recurrence, translation or reflection reduction is used here.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from itertools import product
from math import pi
from pathlib import Path

import numpy as np

from thermal_check import BETA, SHIFT, enclose, totals


def spectra(n):
    by_charge = {}
    for x in product((-1, 0, 1), repeat=n):
        by_charge.setdefault(sum(x), []).append(x)
    out = np.zeros(4)
    for states in by_charge.values():
        row = {w: i for i, w in enumerate(states)}
        diagonal = [sum(x[i] * x[(i + 1) % n] for i in range(n)) for x in states]
        body = np.diag(diagonal).astype(complex)
        plus = np.zeros_like(body)
        for col, x in enumerate(states):
            for i in range(n):
                j = (i + 1) % n
                if x[i] < 1 and x[j] > -1:
                    v = list(x)
                    v[i] += 1
                    v[j] -= 1
                    at = row[tuple(v)]
                    if j == 0:
                        plus[at, col] = 1
                    else:
                        body[at, col] = body[col, at] = 1
        for tw, theta in enumerate((0.0, pi, 2 * pi / 3, pi / 2)):
            w = np.exp(1j * theta) * plus
            E = np.linalg.eigvalsh(body + w + w.conj().T)
            out[tw] += np.exp(-float(BETA) * (E + float(SHIFT) * n)).sum()
    return out


if __name__ == "__main__":
    for n in range(4, 9):
        intervals = enclose(n, totals(Path("raw"), n))
        x = spectra(n)
        for z, (low, h) in zip(x, intervals):
            # Roundoff here is uncontrolled. Compare with a diagnostic tolerance.
            assert float(low) - 2e-10 <= z <= float(h) + 2e-10
        print(
            "dense",
            n,
            x,
            "maximum difference from midpoint",
            max(abs(z - float((low + h) / 2)) for z, (low, h) in zip(x, intervals)),
            flush=True,
        )
