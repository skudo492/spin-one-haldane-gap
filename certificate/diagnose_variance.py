"""Small-ring direct Hamiltonian check of the cluster expansion for H^2."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from check_small import amplitudes, load
from variance import Path, json, variance


def direct(y):
    n = y.ndim
    H = np.zeros_like(y)
    for i in range(n):
        ix = (i, (i + 1) % n)
        z = np.moveaxis(y, ix, (0, 1))
        q = np.moveaxis(H, ix, (0, 1))
        q[0, 0] += z[0, 0]
        q[2, 2] += z[2, 2]
        q[0, 2] -= z[0, 2]
        q[2, 0] -= z[2, 0]
        q[0:2, 1:3] += z[1:3, 0:2]
        q[1:3, 0:2] += z[0:2, 1:3]
    v = np.vdot(y, y).real
    E = np.vdot(y, H).real / v
    res = H - E * y
    return E + 1.401482 * n, np.vdot(res, res).real / v


def test(d, n):
    doc = json.loads(Path("tensors30.json").read_text())
    new = {
        k: (v[:d] if k == "q" else [y for y in v if max(y[1:3]) < d])
        for k, v in doc.items()
    }
    a, b = load(new)
    z = amplitudes(a, b, n)
    vals = variance(new, n, 2)
    for j, (e, t) in enumerate(vals):
        phase = np.exp(2j * np.pi * (n // 2 + j) / n)
        y = sum((phase**u) * z.transpose(np.roll(np.arange(n), u)) for u in range(n))
        g, f = direct(y)
        dx, dy = abs(float(e) - g), abs(float(t) - f)
        print("d", d, "n", n, "j", j, "errors", dx, dy, flush=True)
        assert dx < 1.0e-10 and dy < 1.0e-10


if __name__ == "__main__":
    test(8, 8)
    test(14, 10)
