"""Optional reproduction of the floating-point trial design step.
Run from search/. This program has no write access in its logic. It never
supplies numbers to the checker, which uses the frozen dyadic tensors.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ansatz import Energy, Vari, getA


def compare(tensor, record):
    encoded = np.zeros(tensor.shape, dtype=np.int64)
    for s, i, j, w in record:
        encoded[s, i, j] = w
    new = np.rint(tensor * 2**28).astype(np.int64)
    return int(np.max(np.abs(encoded - new)))


def run(d, extra):
    src = Path(f"parameters{d}.json")
    raw = json.loads(src.read_text())
    params = np.array(raw["p"])
    ans = Energy(tuple(raw["l"]))
    p = ans.scale * params
    e, gradient = ans(p)
    print("D", d, "bulk energy estimate", e, "gradient norm", np.linalg.norm(gradient))
    if extra:
        res = minimize(
            ans,
            p,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=extra, maxcor=50, gtol=1.0e-13, ftol=1.0e-15),
        )
        print("After additional steps", res.nit, res.fun)
    ref = json.loads(
        Path(
            "../certificate", "tensors30.json" if d == 30 else "tensors70.json"
        ).read_text()
    )
    if d != 30:
        ref = ref["ground" if d == 70 else "magnon"]
    a, q, _, _ = getA(src)
    assert q.tolist() == ref["q"]
    print("A discrepancy in dyadic units", compare(a, ref["A"]))
    if d != 70:
        op = Vari(src)
        value, x = op.solve(np.pi)
        b = op.trial(x).real
        print("Approximate tangent energy above bulk at pi", value)
        print("B discrepancy in dyadic units", compare(b, ref["B"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=0)
    opt = p.parse_args()
    for d in [26, 30, 70]:
        run(d, opt.steps)
