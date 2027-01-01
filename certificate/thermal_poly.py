"""Exact coefficients for Z_n(beta), for the spin-one chain in this release.
The evaluation engine uses only the generated integer list. Python >=3.10.
"""

from fractions import Fraction as F
from functools import lru_cache
from math import factorial
from pathlib import Path

BETA = F(25, 2)
SHIFT = F(700741, 500000)
SCALE = 2**53
J = 512
DEN = 32


# a = (64-B)/A, X=(B I-A H)/64. Check H>=-a by a positive-vector test.
def spec(n):
    if not 4 <= n <= 14:
        raise ValueError("4 <= n <= 14 required")
    A = 4 if n <= 13 else 3
    B = {4: 39, 5: 35, 6: 29, 7: 24, 8: 18, 9: 13, 10: 7, 11: 2, 12: -4, 13: -9, 14: 5}[
        n
    ]
    return A, B


@lru_cache(None)
def coefs(A, beta=BETA):
    # Independent signs with Poisson(t) many steps, conditioned to j<=J.
    # cnt[j] is scaled by a common denominator 2^J*den(t)^J*J!.
    t = beta * DEN / A
    u = t.numerator
    v = t.denominator
    s = factorial(J) * (2 * v) ** J
    acc = [0] * (J + 1)
    total = 0
    for j in range(J + 1):
        total += s << j
        b = 1
        for r in range(j // 2 + 1):
            y = j - 2 * r
            acc[y] += s * b * (2 if y else 1)
            b = b * (j - r) // (r + 1)
        if j < J:
            s, rem = divmod(s * u, 2 * v * (j + 1))
            assert rem == 0
    assert total == sum(acc) and t < J + 2
    # The missing Poisson weights start with F_J * t/(J+1).
    ptail = F(s << J, total) * t / (J + 1) / (1 - t / (J + 2))
    assert ptail < F(1, 10**80)
    c = [x * SCALE // total for x in acc]
    assert (
        sum(c) <= SCALE and sum(k * x for k, x in enumerate(acc)) ** 2 <= t * total**2
    )
    last = max(i for i, v in enumerate(c) if v)
    error = F(1) - F(sum(c), SCALE) + 2 * ptail
    assert error < F(1, 10**13)
    return c[: last + 1], error


def write_input(folder, n):
    A, B = spec(n)
    c, err = coefs(A)
    (folder / f"c{n}.txt").write_text(
        f"{n} {A} {B} {len(c)}\n" + " ".join(str(x) for x in c) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    folder = Path("input")
    folder.mkdir(exist_ok=True)
    for n in range(4, 15):
        write_input(folder, n)
        a, b = spec(n)
        c, err = coefs(a)
        print(n, a, b, "degree", len(c) - 1, "coeff error below 1e-13", "last", c[-1])
