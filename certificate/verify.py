"""Check the 1/3 bound and its 7/20 refinement. Use --trials to also recompute all variational inputs.
A fresh thermal computation is a separate (possibly long) step. Select its
directory with --raw or compare it with the shipped batches via replay.py.
"""

import json
import subprocess
from argparse import ArgumentParser
from pathlib import Path

from generate import dim, parsefile
from initial import G0, N0, check_short, check_table, enclosures
from ladder import ladder
from thermal_poly import coefs, spec


def check_inputs():
    for n in range(4, 15):
        a, b = spec(n)
        c, _ = coefs(a)
        given = list(map(int, Path("input", f"c{n}.txt").read_text().split()))
        assert given == [n, a, b, len(c), *c]


def variational(reconstruct):
    rings = {int(k): v for k, v in json.loads(Path("rings.json").read_text()).items()}
    assert set(rings) == set(range(8, 193))
    high = json.loads(Path("magnon328.json").read_text())
    assert len(high) == 20
    assert all(type(t) is int for t in high)
    for n, (g, v) in rings.items():
        assert type(g) is int and len(v) == min((n - 1) // 2, 1 + n // 12) + 1
        assert all(type(t) is int for t in v)
    if reconstruct:
        from batch_trials import all_sizes
        from trials import check_ground, check_magnons

        doc = json.loads(Path("tensors70.json").read_text())
        e = check_ground(doc, N0, G0)
        print("70-dimensional ground-state calculation at", N0, e, flush=True)
        check_magnons(doc, 328, high, True)
        tab = all_sizes(doc["magnon"], 8, 192, True)
        assert set(tab) == {str(n) for n in rings}
        for n, (g, v) in rings.items():
            x, y = tab[str(n)]
            assert x >= g and all(a <= b for a, b in zip(y, v, strict=True)), n
        print("All trial bounds recomputed and checked.", flush=True)
    else:
        print("Using recorded trial bounds. Use --trials to reconstruct them.")
    rings[328] = (None, high)
    return rings


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--trials", action="store_true")
    p.add_argument("--base-only", action="store_true", help="omit the 37/100 addendum")
    p.add_argument(
        "--basic-only",
        action="store_true",
        help="stop after the independent 1/3 calculation",
    )
    p.add_argument("--floors", type=Path, help="compiled positive-vector checker")
    p.add_argument("--raw", type=Path, default=Path("raw"))
    a = p.parse_args()
    check_inputs()
    if a.floors:
        out = subprocess.run(
            [str(a.floors.resolve())], check=True, capture_output=True, text=True
        )
        lines = out.stdout.splitlines()
    else:
        lines = Path("floors.log").read_text().splitlines()
        print("Using recorded positive-vector run. Use --floors to rerun it.")
    rec = [list(map(int, s.split())) for s in lines]
    assert [(v[0], v[1]) for v in rec] == [
        (n, m) for n in range(4, 15) for m in range(n + 1)
    ]
    assert all(len(v) == 6 and min(v[2:]) > 0 and v[-1] < 2**55 for v in rec)
    for n, m, d, reps, _, _ in rec:
        assert d == dim(n, m)
        for tw in range(4):
            batch = a.raw / f"t{n}_{m}_{tw}.txt"
            end, count, mass, _ = parsefile(batch, n, m, tw)
            assert end == count == reps and mass == d * (1 + (m > 0))
    print("Aggregating thermal evidence in", a.raw)
    thermal = enclosures(a.raw)
    for n, row in thermal.items():
        print(
            "thermal",
            n,
            *(f"{float((x + y) / 2):.11g}" for x, y in row),
            "max width %.4g" % float(max(y - x for x, y in row)),
        )
    tab = check_table(thermal)
    rings = variational(a.trials)
    check_short(thermal, tab, rings)
    ladder(thermal, tab, rings)
    print("PASS: finite inequalities for the 1/3 bound.")
    if not a.basic_only:
        from refinement import check_variance, sharpen

        check_variance(a.trials)
        sharpen(thermal, tab, rings)
        print("PASS: finite inequalities for the 7/20 bound.")
        print(
            "PASS: additional inequalities for all closing-bond rotations from L=150."
        )
        if not a.base_only:
            from even_gap import check as check_extension

            check_extension(thermal, tab, rings)
            print("PASS: 37/100 finite checks for every even periodic length L >= 2.")
            print(
                "PASS: 37/100 finite checks for all rotations at all lengths L >= 2304."
            )
    print("The program verifies numerical inequalities. The analytic argument and")
    print("the implementation of the trace generator require separate review.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or -OO")
    main()
