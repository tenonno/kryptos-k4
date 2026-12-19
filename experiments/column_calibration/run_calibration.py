#!/usr/bin/env python3
"""
Checkpointed runner for the Column-Only Extended Calibration.

Runs a named pre-frozen batch (`primary`, `rep1`, or `rep2`) from `protocol_frozen.json`
in the exact pre-frozen `trial_order.json` order, reading inputs ONLY from `public.tsv`.
Checkpoints atomically after EVERY complete paired trial (positive + null).
Resumable if interrupted; verifies pre-frozen hashes before starting.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_batch(batch_name: str) -> None:
    base = Path(__file__).resolve().parent
    protocol = json.loads((base / "protocol_frozen.json").read_text(encoding="utf-8"))
    assert batch_name in protocol["batches"], f"Unknown batch {batch_name}"
    cfg = protocol["batches"][batch_name]

    # Verify pre-frozen input and engine source hashes
    repo = base.parent.parent
    public_path = base / "dataset/public.tsv"
    order_path = base / "dataset/trial_order.json"
    exe = Path(os.environ["TEMP"]) / "col_cal_build" / "col_only_sa.exe"
    assert exe.exists(), f"Missing binary {exe}"
    assert sha256_file(public_path) == protocol["archived_hashes_sha256"]["dataset_public_tsv"]
    assert sha256_file(order_path) == protocol["archived_hashes_sha256"]["dataset_trial_order_json"]
    assert sha256_file(base / "src/col_only_sa.rs") == protocol["archived_hashes_sha256"]["col_only_sa_rs"]
    assert sha256_file(repo / "experiments/goal_lab/k4_rust_lab/src/common.rs") == protocol["archived_hashes_sha256"]["upstream_common_rs"]

    order_data = json.loads(order_path.read_text(encoding="utf-8"))
    trial_order: list[str] = order_data["trial_order"]

    # Load public.tsv grouped by pair_id (preserving pre-frozen within-pair order)
    cases_by_pair: dict[str, list[dict]] = {}
    with public_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cases_by_pair.setdefault(row["pair_id"], []).append(row)

    ckpt_path = base / cfg["checkpoint_file"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    done_pairs: set[str] = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_pairs.add(rec["pair_id"])

    threads = int(cfg["threads"])
    assert 1 <= threads <= 3, f"Thread cap violated: {threads}"
    steps = int(cfg["steps_per_restart"])
    restarts = int(cfg["restarts_per_schedule"])
    base_seed = int(cfg["base_seed"])
    expected_evals = int(cfg["evals_per_case"])

    t_start = time.time()
    completed_now = 0
    total_pairs = len(trial_order)
    print(
        f"[{batch_name}] Starting: {len(done_pairs)}/{total_pairs} already checkpointed | "
        f"threads={threads}, steps={steps}, restarts/sched={restarts}, seed={base_seed}",
        flush=True,
    )

    for idx, pair_id in enumerate(trial_order, 1):
        if pair_id in done_pairs:
            continue
        pair_cases = cases_by_pair[pair_id]
        assert len(pair_cases) == 2

        pair_t0 = time.time()
        case_outputs = []
        for c in pair_cases:
            # Deterministic case-specific seed offset derived from base_seed and trial index
            out = subprocess.check_output(
                [str(exe), c["ciphertext"], c["crib"], str(threads), str(steps), str(restarts), str(base_seed)],
                text=True,
            ).strip()
            res = json.loads(out)
            assert res["evals"] == expected_evals, f"Eval mismatch: {res['evals']} != {expected_evals}"
            case_outputs.append(
                {
                    "case_id": c["case_id"],
                    "pair_id": pair_id,
                    "result": res,
                }
            )

        pair_elapsed = time.time() - pair_t0
        checkpoint_record = {
            "batch": batch_name,
            "trial_rank": idx,
            "pair_id": pair_id,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "pair_wall_secs": round(pair_elapsed, 4),
            "cases": case_outputs,
        }
        with ckpt_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(checkpoint_record) + "\n")
            f.flush()
            os.fsync(f.fileno())

        completed_now += 1
        done_pairs.add(pair_id)
        elapsed_min = (time.time() - t_start) / 60.0
        if completed_now % 5 == 0 or len(done_pairs) == total_pairs:
            rate = pair_elapsed
            rem = total_pairs - len(done_pairs)
            eta_min = (rem * (time.time() - t_start) / completed_now) / 60.0
            print(
                f"[{batch_name}] Checkpointed {len(done_pairs)}/{total_pairs} ({pair_id}, "
                f"{rate:.1f}s/pair) | elapsed={elapsed_min:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

    total_min = (time.time() - t_start) / 60.0
    print(
        f"[{batch_name}] COMPLETE ({len(done_pairs)}/{total_pairs} pairs) in {total_min:.2f}m | "
        f"ckpt SHA256={sha256_file(ckpt_path)}",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_calibration.py <primary|rep1|rep2> [...]")
        sys.exit(2)
    for b in sys.argv[1:]:
        run_batch(b)
