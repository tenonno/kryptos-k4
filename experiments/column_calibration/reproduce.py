#!/usr/bin/env python3
"""
End-to-end reproduction script for the Column-Only Extended Calibration.

1. Compiles `src/col_only_sa.rs` with verbatim upstream `common.rs` into `%TEMP%/col_cal_build`.
2. Verifies the 80-pair dataset independently (`verify_dataset.py`).
3. Verifies pre-frozen hashes in `protocol_frozen.json`.
4. Runs `primary`, `rep1`, and `rep2` (resumes automatically if checkpoints already exist).
5. Runs `analyze_results.py` to regenerate `results/summary.json` and `REPORT.md`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    base = Path(__file__).resolve().parent
    repo = base.parent.parent
    build_dir = Path(os.environ["TEMP"]) / "col_cal_build"
    build_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(repo / "experiments/goal_lab/k4_rust_lab/src/common.rs", build_dir / "common.rs")
    shutil.copy2(base / "src/col_only_sa.rs", build_dir / "col_only_sa.rs")
    exe = build_dir / "col_only_sa.exe"
    run(
        [
            "rustc",
            "--edition=2021",
            "-C",
            "opt-level=3",
            "-C",
            "lto=yes",
            "-C",
            "codegen-units=1",
            "-Awarnings",
            str(build_dir / "col_only_sa.rs"),
            "-o",
            str(exe),
        ]
    )

    py = sys.executable
    run([py, str(base / "verify_dataset.py")])
    run([py, str(base / "run_calibration.py"), "primary", "rep1", "rep2"])
    run([py, str(base / "analyze_results.py")])


if __name__ == "__main__":
    main()
