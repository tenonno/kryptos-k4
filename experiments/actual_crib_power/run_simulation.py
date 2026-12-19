#!/usr/bin/env python3
"""Checkpointed runner for experiments/actual_crib_power.

Reads ONLY protocol_frozen.json and dataset/public.tsv (NEVER touches dataset/truth.json).
Executes the unchanged frozen col_only_sa.exe at fixed rep1 budget/seed (one run per sample)
using <= 2 concurrent single-core processes, checkpointing atomically after every trial.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.column_calibration_k4.run_k4_frozen import locate_frozen_exe


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one_trial(row: dict, exe: Path, cfg: dict) -> dict:
    t0 = time.time()
    out = subprocess.check_output(
        [
            str(exe),
            row["ciphertext"],
            row["crib"],
            "1",
            str(cfg["steps_per_restart"]),
            str(cfg["restarts_per_schedule"]),
            str(cfg["base_seed"]),
        ],
        text=True,
    ).strip()
    wall = time.time() - t0
    res = json.loads(out)
    assert res["evals"] == cfg["evals_per_case"], f"Eval mismatch on {row['trial_id']}"
    return {
        "trial_id": row["trial_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_secs": round(wall, 4),
        "result": res,
    }


def main() -> None:
    proto = json.loads((EXP_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    public_path = EXP_DIR / "dataset/public.tsv"
    assert sha256_file(public_path) == proto["archived_hashes_sha256"]["public_tsv"]

    cfg = proto["frozen_solver"]
    exe = locate_frozen_exe(cfg["compiled_col_only_sa_exe_sha256"])

    with public_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 64

    res_dir = EXP_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = res_dir / "trials_checkpoint.jsonl"

    done_ids: set[str] = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["trial_id"])

    pending = [r for r in rows if r["trial_id"] not in done_ids]
    max_workers = min(2, int(cfg["max_concurrent_processes"]))
    print(
        f"[sim] Starting: {len(done_ids)}/64 done, {len(pending)} pending | "
        f"budget={cfg['budget_name']} workers={max_workers} (1 thread each)",
        flush=True,
    )

    t_start = time.time()
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(run_one_trial, r, exe, cfg): r["trial_id"] for r in pending}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with ckpt_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            completed += 1
            if completed % 8 == 0 or len(done_ids) + completed == 64:
                raw = rec["result"]["raw"]
                print(
                    f"[sim] Checkpointed {len(done_ids) + completed}/64 ({rec['trial_id']}, "
                    f"{rec['wall_secs']:.1f}s) | raw sc={raw['score']}/24 eng73={raw['eng73']:.2f} | "
                    f"elapsed={(time.time() - t_start)/60:.1f}m",
                    flush=True,
                )

    print(f"[sim] COMPLETE (64/64) in {(time.time() - t_start)/60:.2f}m | SHA256={sha256_file(ckpt_path)}", flush=True)


if __name__ == "__main__":
    main()
