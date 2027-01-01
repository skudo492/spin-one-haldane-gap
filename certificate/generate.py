"""Generate the integer evidence. By default use a CPU build named cpu (cpu.exe on Windows).
Run inside this folder. The coefficient files are recomputed and compared.
The output folder defaults to fresh, separate from the saved evidence.
"""

import argparse
import math
import os
import subprocess
import time
from pathlib import Path

from thermal_poly import coefs, spec


def dim(n, m):
    # coefficient of x^(n+m) in (1+x+x^2)^n
    return sum(
        math.comb(n, k) * math.comb(n - k, n + m - 2 * k)
        for k in range(n + 1)
        if 0 <= n + m - 2 * k <= n - k
    )


def parsefile(p, n, m, t):
    rows = []
    for line in p.read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        x = list(map(int, line.split()))
        if len(x) != 10:
            raise ValueError(f"bad row {line!r}")
        i, j, w, d, c, b, lanes, h, hi, lo = x
        if (
            (i, j, w, d) != (n, m, t, dim(n, m))
            or min(lanes, h) <= 0
            or b < 0
            or b + lanes > c
            or max(hi, lo) >= 2**64
            or min(hi, lo) < 0
        ):
            raise ValueError(f"bad fields {line}")
        rows.append((c, b, lanes, h, hi * 2**64 + lo))
    pos = 0
    mass = 0
    total = 0
    for c, b, lanes, h, v in rows:
        if (
            pos != b
            or c != rows[0][0]
            or h > 4 * n * lanes
            or v > lanes * 4 * n * 2**110
        ):
            raise ValueError("invalid batch")
        pos += lanes
        mass += h
        total += v
    if rows and pos == rows[0][0] and mass != dim(n, m) * (1 + (m > 0)):
        raise ValueError("invalid mass")
    return pos, (rows[0][0] if rows else None), mass, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="cpu.exe" if os.name == "nt" else "cpu")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--min", type=int, default=4)
    ap.add_argument("--max", type=int, default=14)
    ap.add_argument("--raw", type=Path, default=Path("fresh"))
    a = ap.parse_args()
    if a.raw.resolve() == Path("raw").resolve():
        raise SystemExit("Choose another output directory for the independent run.")
    if not 4 <= a.min <= a.max <= 14:
        raise SystemExit("Require 4 <= min <= max <= 14")
    a.raw.mkdir(exist_ok=True)
    ip = Path("input")
    ti = time.monotonic()
    for n in range(a.min, a.max + 1):
        A, B = spec(n)
        coeff, _ = coefs(A)
        given = list(map(int, (ip / f"c{n}.txt").read_text().split()))
        if given != [n, A, B, len(coeff), *coeff]:
            raise ValueError("Incorrect polynomial input")
        for m in range(n + 1):
            binary = a.gpu if a.gpu and dim(n, m) >= 1650 else a.cpu
            for t in range(4):
                p = a.raw / f"t{n}_{m}_{t}.txt"
                p.touch(exist_ok=True)
                first, count, mass, total = parsefile(p, n, m, t)
                if first == count:
                    continue
                start = time.monotonic()
                print(f"START n={n} m={m} t={t} at {first} using {binary}", flush=True)
                with p.open("ab") as fd:
                    subprocess.run(
                        [
                            str(Path(binary).resolve()),
                            str(n),
                            str(m),
                            str(t),
                            str(first),
                        ],
                        stdout=fd,
                        check=True,
                    )
                pos, cnt, mass, total = parsefile(p, n, m, t)
                if not cnt or cnt != pos:
                    raise ValueError("incomplete sector")
                print(
                    f"DONE {n} {m} {t} reps={cnt} mass={mass} total={total} in {time.monotonic() - start:.2f}s, cumulative {time.monotonic() - ti:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without optimization")
    main()
