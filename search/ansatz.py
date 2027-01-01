"""Floating point tensor search. This file is not part of a proof."""

import json
import os
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np  # noqa: E402
import scipy.linalg as la  # noqa: E402


# Ground-state parametrization following the trial construction in OpenAI,
# The periodic spin-one Haldane gap. See SEARCH.md.
def terms():
    for s in [0, 2]:
        for t in [0, 2]:
            yield s, t, s, t, (s - 1) * (t - 1)
    for s in [0, 1]:
        for t in [1, 2]:
            yield s, t, s + 1, t - 1, 1
            yield s + 1, t - 1, s, t, 1


H = list(terms())


def charges(spins):
    return np.concatenate([np.arange(-x, x + 1, 2) for x in spins])


def pa(spins):
    return [(i, i) for i, x in enumerate(spins)] + [
        (i, j) for i, x in enumerate(spins) for j, y in enumerate(spins) if y == x + 2
    ]


def tensor(spins):
    import math

    q = charges(spins)
    st = [(i, x, d) for i, x in enumerate(spins) for d in range(-x, x + 1, 2)]
    pairs = pa(spins)
    D = len(q)
    M = np.zeros((len(pairs), 3, D, D), dtype=np.int64)
    for a, (i, x, d) in enumerate(st):
        u = (x + d) // 2
        for b, (j, y, e) in enumerate(st):
            if abs(e - d) > 2 or abs(x - y) > 2 or (x == y and i != j):
                continue
            r = (e - d) // 2
            if x == y:
                par = (i, i)
                fac = [2 * (x - u + 1), d, -(u + 1)]
            elif x < y:
                par = (i, j)
                fac = [
                    2 * (x + 1 - u) * (x + 2 - u),
                    2 * (u + 1) * (x - u + 1),
                    (u + 1) * (u + 2),
                ]
            else:
                par = (j, i)
                fac = [-2, 2, -1]
            M[pairs.index(par), r + 1, a, b] = fac[r + 1]
    g = np.array(
        [
            (
                2 ** ((x + d) // 2 - (x - 1) // 2)
                / (math.factorial((x + d) // 2) * math.factorial((x - d) // 2))
            )
            ** 0.5
            for i, x, d in st
        ]
    )
    A = M * (g[None, :] / g[:, None])
    assert np.allclose(A[:, 0], -A[:, 2].transpose(0, 2, 1))
    assert np.allclose(A[:, 1], A[:, 1].transpose(0, 2, 1))
    return A


def kronsect(A, B, r, c=None):
    i, j = r
    u, v = r if c is None else c
    return A[i[:, None], u] * B[j[:, None], v]


def T(A, B, r, c=None):
    return sum(kronsect(x, y, r, c) for x, y in zip(A, B))


def insert_h(A, B, C, D, r, c=None):
    return sum(h * kronsect(A[s] @ C[t], B[u] @ D[v], r, c) for s, t, u, v, h in H)


class Energy:
    """Energy per bond and analytic gradient for the bulk variational search."""

    def __init__(self, spins):
        self.M = tensor(spins)
        self.D = self.M.shape[2]
        self.pairs = pa(spins)
        q = charges(spins)
        self.r = np.where(q[:, None] == q[None, :])
        self.fl = self.M.reshape((self.M.shape[0], -1))
        self.scale = np.sqrt(np.sum(self.fl**2, axis=1)) / ((self.D * 500**2) ** 0.5)

    def __call__(self, p):
        A = ((p / self.scale) @ self.fl).reshape(3, self.D, self.D)
        r = self.r
        t = T(A, A, r)
        ev, U = la.eigh(t, driver="evd")
        e = ev[-1]
        v = U[:, -1]
        V = np.zeros_like(A[0])
        V[r] = v
        o = np.zeros_like(V)
        As = A[:, None] @ A[None, :]
        grad = np.zeros_like(A)
        for s, t, x, y, h in H:
            a = As[s, t]
            b = As[x, y]
            o += h * a @ V @ b.T
            z = h * V @ b @ V.T
            grad[s] += z @ A[t].T
            grad[t] += A[s].T @ z
        w = o[r]
        en = (w @ v) / e**2
        W = np.zeros_like(V)
        W[r] = U[:, :-1] @ ((U[:, :-1].T @ w) / (e - ev[:-1]))
        grad += 2 * ((W - e * en * V) @ A @ V.T)
        self.v = V
        self.A = A / e**0.5
        return en, 2 / e**2 * (self.fl @ grad.ravel()) / self.scale


def getA(filename):
    f = json.loads(Path(filename).read_text())
    spins, p = tuple(f["l"]), np.asarray(f["p"])
    E = Energy(spins)
    a, _ = E(E.scale * p)
    return E.A, charges(spins), E.v, a


def basis(q):
    return np.where(
        q[None, None, :] - q[None, :, None] == 2 * np.arange(-2, 1)[:, None, None]
    )


class Vari:
    """Approximate tangent-space Rayleigh problem with momentum k."""

    def __init__(self, filename):
        A, q, V, e = self.A, self.q, self.V, self.e = getA(filename)
        D = len(V)
        unit = np.eye(D)
        r = np.where(q[:, None] == q[None, :])
        m = np.where(q[:, None] - q[None, :] == -2)
        R0 = T(A, A, r)
        R1 = T(A, A, m)
        v = V[r]
        y = insert_h(A, A, A, A, r) @ v - e * v
        W = np.zeros_like(V)
        W[r] = la.solve(np.eye(len(v)) - R0 + np.outer(v, v), y, assume_a="sym")
        self.R = R1
        self.insert_h = insert_h(A, A, A, A, m) - e * R1 @ R1
        s, i, j = basis(q)
        self.ids = s, i, j
        self.n = len(s)
        ix = [np.nonzero(s == z)[0] for z in range(3)]

        def ess(v, w):
            return np.where(s[:, None] == s, v[i[:, None], i] * w[j[:, None], j], 0)

        def xy(mat, s, t, L, R):
            a, b = ix[s], ix[t]
            mat[np.ix_(a, b)] += L[i[a, None], i[b]] * R[j[a, None], j[b]]

        N = ess(V, V)
        E = ess(W, V) + ess(V, W)
        C = np.zeros_like(N)

        def lr(U, side, cs):
            x, y = m if side == 0 else m[::-1]
            f = np.zeros((self.n, len(x)))
            for s, L, R, Y in cs:
                a = ix[s]
                if side == 0:
                    f[a] += R[j[a, None], x] * (L.T @ U @ Y)[i[a, None], y]
                else:
                    f[a] += L[x, i[a, None]] * (R @ U.T @ Y.T)[j[a, None], y]
            return f

        ks = [(s, unit, unit, A[s]) for s in range(3)]
        kl = []
        kr = []
        jl = []
        jr = []
        hh = H + [(x, y, x, y, -e) for x in range(3) for y in range(3)]
        for s0, t, u, v, h in hh:
            xy(E, s0, u, h * V, A[t] @ V @ A[v].T)
            xy(E, t, v, h * A[s0].T @ V @ A[u], V)
            xy(C, s0, v, h * V @ A[u], A[t] @ V)
            kl.append((t, A[s0], unit, h * A[u] @ A[v]))
            kr.append((s0, unit, A[t], h * A[u] @ A[v]))
            jl.append((v, A[u], unit, h * A[s0] @ A[t]))
            jr.append((u, unit, A[v], h * A[s0] @ A[t]))
        self.N = N
        self.E = E
        self.C = C
        self.L = lr(V, 0, ks)
        self.J = lr(V, 1, ks)
        self.HL = lr(W, 0, ks) + lr(V, 0, kl)
        self.HJ = lr(W, 1, ks) + lr(V, 1, jr)
        self.IL = lr(V, 0, kr)
        self.IJ = lr(V, 1, jl)

    def mat(self, k):
        z = np.exp(1j * k)
        r = z * la.inv(np.eye(len(self.R)) - z * self.R)
        a = self.L @ r
        b = r @ self.J.T
        n = a @ self.J.T
        h = (
            (self.HL + z * self.IL + a @ self.insert_h * z) @ b
            + a @ (self.HJ + z * self.IJ).T
            + z * self.C
        )
        return self.N + n + n.conj().T, self.E + h + h.conj().T

    def solve(self, k, info=False):
        n, h = self.mat(k)
        g, X = la.eigh(n, driver="evd")
        x = g > max(1.0e-13, 1.0e-13 * g[-1])
        Y = X[:, x] / np.sqrt(g[x])[None, :]
        a = Y.conj().T @ h @ Y
        ee, uu = la.eigh(a, subset_by_index=(0, 5))
        if info:
            print(
                "N",
                g[0],
                g[x][0],
                g[-1],
                sum(x),
                "error",
                np.max(abs(a - a.conj().T)),
                ee,
            )
        b = Y @ uu[:, 0]
        b /= (
            np.sign(b[np.argmax(abs(b))])
            if float(np.__version__.split(".")[0]) >= 2
            else b[np.argmax(abs(b))] / abs(b).max()
        )
        return ee[0], b

    def trial(self, b):
        out = np.zeros_like(self.A, dtype=complex)
        out[self.ids] = b
        return out
