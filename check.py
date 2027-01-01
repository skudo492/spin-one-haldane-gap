"""Replay the submission from a clean clone, offline, with Python 3.10+."""

from pathlib import Path
import subprocess
import sys


def invoke(here, *args):
    print("Checking", args[0], flush=True)
    subprocess.run([sys.executable, "-B", "-E", "-s", *args], cwd=here, check=True)


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Use Python 3.10 or newer with assertions enabled.")
    root = Path(__file__).resolve().parent
    invoke(root, "verify_integrity.py")
    invoke(root / "certificate", "verify.py")
    invoke(root / "certificate", "tables.py")
    print("PASS: saved evidence and finite tests for gamma_L > 37/100.")
    print("Full input regeneration and analytic review are separate. See REPRODUCE.md.")


if __name__ == "__main__":
    main()
