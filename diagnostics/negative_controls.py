"""Check that six bad variants are rejected, altering only in-memory copies.
Run from certificate/. These are regression tests, not proof inputs.
"""

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "certificate"))
from initial import enclosures, check_table
from verify import variational
from ladder import branch, step0, STEPS
from refinement import LEVELS, first_with_variance, check_variance
from numbers_exact import F
from even_gap import TARGET, envelopes, start_case, propagate, coverage


def must_fail(name, fn):
    try:
        fn()
    except AssertionError:
        print("Rejected:", name)
        return
    raise RuntimeError("Bad variant accepted: " + name)


def main():
    data = enclosures()
    tab = check_table(data, False)
    rings = variational(False)
    check_variance(False)
    g = step0(data, tab, rings, False)
    # An increased upper endpoint should spoil the support calculation.
    changed = dict(data)
    row = list(changed[14])
    a, b = row[0]
    row[0] = (a, b + F(1, 100))
    changed[14] = row
    must_fail("inflated upper endpoint for Z14", lambda: check_table(changed, False))
    # Removing the 48-site excited-state information should spoil the
    # sharper first-temperature estimate.
    other = dict(rings)
    other[48] = (rings[48][0], [4 * 10**9] * len(rings[48][1]))
    must_fail("discarded 48-site momentum data", lambda: step0(data, tab, other, False))
    # Keep the computed inputs, but propose an overoptimistic pressure cap.
    for stages, label in [(STEPS, "basic"), (LEVELS, "variance")]:
        first = (
            None if stages is STEPS else lambda x: first_with_variance(rings, x, False)
        )
        branch(False, g, rings, False, steps=stages, first_bound=first)
        candidate = [replace(stages[0], da=stages[0].da / 2), *stages[1:]]
        must_fail(
            "halved pressure cap, " + label,
            lambda: branch(False, g, rings, False, steps=candidate, first_bound=first),
        )
    # The addendum needs the 192-site weights and sufficient margin in
    # the final induction. Keep the same data for a deliberately higher goal.
    regions = envelopes()
    d2, d3 = start_case(rings, g, False, regions, False)
    rows = propagate(regions, d3)
    coverage(rows, regions, d2, TARGET, False)
    weakened = dict(rings)
    weakened[192] = (rings[192][0], [2 * 10**9] * len(rings[192][1]))
    must_fail(
        "discarded 192-site trial information",
        lambda: start_case(weakened, g, False, regions, False),
    )
    must_fail(
        "unjustified 0.38 target", lambda: coverage(rows, regions, d2, F(".38"), False)
    )
    print("All six negative controls were rejected. The saved data were unchanged.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be on")
    main()
