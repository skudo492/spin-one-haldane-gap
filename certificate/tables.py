"""Reproduce the two printed tables from the numerical data.
The decimal trace enclosures are checked again against all downstream tests.
"""

import argparse
from fractions import Fraction as F
from pathlib import Path

from initial import check_short, check_table, enclosures
from ladder import ladder
from refinement import check_variance, sharpen
from verify import check_inputs, variational


def emit(thermal, rings):
    printed = {}
    lines = [
        r"\begin{center}\small",
        r"\begin{tabular}{rrrrr}",
        r"\toprule $n$ & $Z_n$ & $Z_n(P)$ & $Z_n(C)$ & $Z_n(Q)$ \\ \midrule",
    ]
    for n, record in thermal.items():
        p = []
        vals = []
        for low, high in record:
            c = round((low + high) / 2 * 10**9)
            x = F(c, 10**9)
            a = x - F(1, 10**7)
            b = x + F(1, 10**7)
            assert a <= low <= high <= b
            p.append((a, b))
            vals.append(f"{c // 10**9}.{c % 10**9:09d}")
        printed[n] = p
        lines.append(" & ".join([str(n)] + vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    lines.extend(
        [
            r"\medskip",
            r"\noindent\textbf{Shifted energies at the four selected lengths.} The entries below are upper bounds in units of $10^{-9}$ for the momentum trials. A blank indicates an unused momentum.",
            r"\begin{center}\small",
            r"\begin{tabular}{rrrrr}",
            r"\toprule $j$ & $48$ & $112$ & $180$ & $328$ \\ \midrule",
        ]
    )
    for j in range(20):
        row = [str(j)]
        for n in (48, 112, 180, 328):
            v = rings[n][1]
            row.append(str(v[j]) if len(v) > j else "")
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    return printed, "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare", type=Path, default=Path("../paper/data.tex"))
    ap.add_argument("--raw", type=Path, default=Path("raw"))
    a = ap.parse_args()
    check_inputs()
    rings = variational(False)
    printed, tex = emit(enclosures(a.raw), rings)
    tab = check_table(printed, False)
    check_short(printed, tab, rings, verbose=False)
    ladder(printed, tab, rings, verbose=False)
    check_variance(False)
    sharpen(printed, tab, rings, verbose=False)
    from even_gap import check as check_extension

    check_extension(printed, tab, rings, verbose=False)
    assert a.compare.read_text(encoding="ascii").splitlines() == tex.splitlines()
    print(
        "Both printed tables agree. All downstream checks pass on the wider trace intervals."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be on")
    main()
