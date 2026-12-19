"""Negative controls: the same full search on fixed-composition shuffles of K4.

Usage: python shuffle_controls.py <first_index> <count> [threads] [trans] [wmax]
Each shuffle i uses random.Random(SEED + i).
Outputs runs/shuffle_<i>_* (columnar) or runs/<trans>_shuffle_<i>_* (other transpositions).
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from k4.data import K4_CIPHERTEXT  # noqa: E402

SOLVER = HERE / "solver_rs" / "target" / "release" / "ct_error_solver"
SEED = 2026120850


def shuffled(i: int) -> str:
    letters = list(K4_CIPHERTEXT)
    random.Random(SEED + i).shuffle(letters)
    return "".join(letters)


def main() -> None:
    first, count = int(sys.argv[1]), int(sys.argv[2])
    threads = sys.argv[3] if len(sys.argv) > 3 else "12"
    trans = sys.argv[4] if len(sys.argv) > 4 else "col"
    wmax = sys.argv[5] if len(sys.argv) > 5 else "14"
    wmin = "2" if trans == "col" else "3"
    for i in range(first, first + count):
        name = f"shuffle_{i}" if trans == "col" else f"{trans}_shuffle_{i}"
        out = HERE / "runs" / name
        subprocess.run([str(SOLVER), f"ct={shuffled(i)}", f"threads={threads}", f"trans={trans}",
                        f"wmin={wmin}", f"wmax={wmax}", f"out={out}"], check=True)
        print("done", i, flush=True)


if __name__ == "__main__":
    main()
