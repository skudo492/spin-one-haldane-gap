"""Finite tests for every SO(3) rotation on the closing bond.

The unrotated bounds must be established first. Nothing in this calculation
assumes spin degeneracy for the rotated Hamiltonian. The temperature at which
the new estimates are used is 15/8 times 175/8.
"""

from fractions import Fraction as F
from math import isqrt

from ladder import CUT, RHO1, TAU1, powup
from initial import B1, COLD_MAX
from numbers_exact import dn, exp_hi, purity_upper, summed, weights


def power(x, upper=True):
    assert x > 0
    scale = 10**40
    p = x**15
    y = isqrt(isqrt(isqrt((p.numerator * scale**8) // p.denominator)))
    assert y**8 * p.denominator <= p.numerator * scale**8 < (y + 1) ** 8 * p.denominator
    return F(y + int(upper), scale)


def rotation_tests(rings, result, large, verbose):
    b, d, rho, rho_next, start, m1 = result[0]
    b2, d2, rho2, rho_after, start2, m2 = result[1]
    assert b == B1 and b2 == 2 * b and rho == RHO1 and rho_next == rho2
    assert (m1, m2) == (48, 120) and start <= m1 and start2 <= 96
    assert TAU1 < RHO1 and rho_next == F(".88770") and rho_after == F(".8936")
    t = F(15, 8)
    a, c = F(".88661"), F(".89311")
    # Convexity of the normalized physical powers between exponents 1 and 2.
    # At 1 use exp(mD/2). At 2 use the already proved residual bound.
    for m, j, D, r, u, v, tau, tau2 in [
        (m1, 48, d, rho, rho_next, a, TAU1, F(".8753")),
        (m2, 96, d2, rho2, rho_after, c, F(".8753"), F(".8825")),
    ]:
        first = exp_hi(m * D / 2) * (1 + 3 * r**m) - 1
        second = 3 * u**m
        assert 0 < tau < tau2 < v < u < 1 and j <= m
        assert exp_hi(j * D / 2) * (1 + tau**j) - 1 <= tau2**j
        assert (2 - t) * first + (t - 1) * second < 3 * v**m < 1
    # Use the periodic 180-site trial populations only here.
    n = 180
    prev = 3 * powup(rho, n)
    mass = purity_upper(n * d + 2 * prev)
    ceiling = (COLD_MAX if large else CUT) ** n * (1 + prev)
    ell = tuple(dn(x / ceiling) for x in weights(n, b, rings[n][1]))
    w = mass - summed(n, ell)
    assert min(ell) > 0 and ell[0] == max(ell) and w > 0
    extra = max(power(w), 3 * (power(ell[0] + w / 3) - power(ell[0], False)))
    q = 2 * (summed(n, tuple(power(e) for e in ell)) + extra)
    dstar = F("6.25e-9")
    cap = (q + 3 * c**n) / n
    if verbose:
        print(
            "rotation branch",
            "B" if large else "A",
            "new pressure bound",
            float(cap),
            flush=True,
        )
    assert cap < dstar
    tests = []
    assert m2 <= 150
    for L in range(150, 176):
        tail = 3 * c**L
        assert tail < 1
        x = L * dstar + 6 * a**L + tail / (1 - tail)
        tests.append((exp_hi(t * b * F(7, 20)) * purity_upper(x), L))
    test, k = max(tests)
    if verbose:
        print("SO(3) lengths 150 to 175, maximum test", float(test), "at", k)
    assert test < F(".995")
