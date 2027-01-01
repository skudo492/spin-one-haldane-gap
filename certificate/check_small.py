"""Optional independent consistency test. Never used in acceptance."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import sys
from pathlib import Path

import numpy as np


def load(entry):
    d = len(entry["q"])

    def read(x):
        m = np.zeros((3, d, d))
        for s, i, j, w in entry[x]:
            m[s, i, j] = w / 2**28
        return m

    return read("A"), read("B")


def amplitudes(A, B, N):
    def product(v, length):
        for _ in range(length - 1):
            v = (v[:, None] @ A[None, :]).reshape(-1, len(A[0]), len(A[0]))
        return v

    u = product(B, N // 2)
    v = product(A, N - N // 2)
    return (u.reshape(len(u), -1) @ v.transpose(0, 2, 1).reshape(len(v), -1).T).reshape(
        (3,) * N
    )


def energy(x):
    n = x.ndim
    y = np.zeros_like(x)
    for i in range(n):
        u = np.moveaxis(x, (i, (i + 1) % n), (0, 1))
        v = np.moveaxis(y, (i, (i + 1) % n), (0, 1))
        for s in range(3):
            for t in range(3):
                v[s, t] += (s - 1) * (t - 1) * u[s, t]
                if s < 2 and t > 0:
                    v[s, t] += u[s + 1, t - 1]
                if s > 0 and t < 2:
                    v[s, t] += u[s - 1, t + 1]
    return (np.vdot(x, y) / np.vdot(x, x)).real


def main(path, tables):
    a, b = load(json.loads(Path(path).read_text())["magnon"])
    data = json.loads(Path(tables).read_text())
    for n in (8, 9, 10, 11, 12):
        g, vals = data[str(n)]
        e = energy(amplitudes(a, a, n)) / n
        assert abs(e + g * 1.0e-12) < 1.2e-12
        raw = amplitudes(a, b, n)
        err = []
        for i, v in enumerate(vals):
            k = (n + 1) // 2 + i
            w = np.exp(2j * np.pi * k / n)
            y = sum(
                (w**offset) * raw.transpose(np.roll(np.arange(n), offset))
                for offset in range(n)
            )
            dx = energy(y) + n * 1.401482 - v * 1.0e-9
            assert abs(dx) < 1.1e-9
            err.append(float(dx))
        print(n, e, err, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
