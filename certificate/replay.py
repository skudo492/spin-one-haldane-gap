"""Compare an independent trace run or sample CPU batches, without changing data.

python replay.py --other NEW_RAW
python replay.py --sample ./scalar --min 4 --max 14
"""

import argparse
import subprocess
from pathlib import Path

from generate import parsefile
from thermal_check import totals
from verify import check_inputs


def spot(cpu, n, m, w, how):
    src = Path("raw") / f"t{n}_{m}_{w}.txt"
    pos, cnt, _, _ = parsefile(src, n, m, w)
    assert pos == cnt and pos > 0
    rows = [
        list(map(int, x.split())) for x in src.read_text().splitlines() if x.strip()
    ]
    choices = {"first": 0, "last": len(rows) - 1, "middle": len(rows) // 2}
    for i in {choices[x] for x in how}:
        x = rows[i]
        begin, length = x[5:7]
        res = subprocess.run(
            [str(cpu.resolve()), *map(str, (n, m, w, begin, length))],
            capture_output=True,
            text=True,
            check=True,
        )
        mass = total = 0
        p = begin
        for s in res.stdout.splitlines():
            v = list(map(int, s.split()))
            assert v[:5] == x[:5] and v[5] == p
            p += v[6]
            mass += v[7]
            total += v[8] * 2**64 + v[9]
        assert p == begin + length and mass == x[7] and total == x[8] * 2**64 + x[9], (
            n,
            m,
            w,
            i,
        )
        print("identical", n, m, w, "range", begin, begin + length, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--other", type=Path)
    mode.add_argument("--sample", type=Path)
    p.add_argument("--min", type=int, default=4)
    p.add_argument("--max", type=int, default=14)
    p.add_argument("--m", type=int, nargs="+")
    p.add_argument(
        "--where", nargs="+", choices=("first", "middle", "last"), default=["middle"]
    )
    a = p.parse_args()
    assert 4 <= a.min <= a.max <= 14
    check_inputs()
    for n in range(a.min, a.max + 1):
        if a.other:
            assert a.other.resolve() != Path("raw").resolve()
            assert totals(a.other, n) == totals(Path("raw"), n), n
            print("matching integer subtotals at n", n)
        else:
            for m in range(n + 1):
                if a.m is not None and m not in a.m:
                    continue
                for w in range(4):
                    spot(a.sample, n, m, w, a.where)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be on")
    main()
