"""Check the extracted files against SHA256SUMS, using the standard library.

This detects omissions and accidental changes. The local manifest is not a
digital signature, and this check does not address the mathematical claims.
"""

import hashlib
from pathlib import Path, PurePosixPath


def main():
    root = Path(__file__).resolve().parent
    seen = set()
    for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, relative = line.split("  ", 1)
        name = PurePosixPath(relative)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path in seen:
            raise SystemExit(f"Unexpected path in manifest: {name}")
        seen.add(path)
        if not path.is_file():
            raise SystemExit(f"Missing file: {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"File differs: {name}")
    if not seen:
        raise SystemExit("Empty manifest")
    print(f"All {len(seen)} files listed in SHA256SUMS match.")


if __name__ == "__main__":
    main()
