#!/usr/bin/env python3
"""Deterministic 40-shuffle K4-composition negative control generator and checkpointed runner.

Pre-defined specification (matching k4_run_spec.json):
  - 40 Fisher-Yates shuffles of the 97-char K4_CIPHERTEXT (preserving exact letter
    multiplicities), retaining the actual 24-letter official crib "EASTNORTHEASTBERLINCLOCK".
  - Fixed PRNG seed: 0x4B34540F20260040 (Python random.Random Fisher-Yates).
  - For each shuffle case, runs primary, rep1, and rep2 using the EXACT same base seeds
    and budgets as real K4 (threads=1 per worker, max 2 concurrent workers => <=2 threads total).
  - Atomic checkpoint after every completed case (all 3 budgets) to k4_shuffles_checkpoint.jsonl.
  - Distinguishes 3 runs on the same input from independent observations by applying
    max-across-3-seeds (and any-gate-across-3-seeds) identically to each control case and to K4.

Usage:
  python run_k4_shuffles.py --generate-only   # Writes k4_shuffles_manifest.json deterministically
  python run_k4_shuffles.py --workers 2       # Runs/resumes all 40 controls (<=2 threads total)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.column_calibration_k4.run_k4_frozen import (
    OFFICIAL_CRIB_24,
    evaluate_gates,
    locate_frozen_exe,
    sha256_file,
)
from k4.data import K4_CIPHERTEXT

SHUFFLE_SEED = 0x4B34540F20260040
NUM_SHUFFLES = 40


def generate_shuffles() -> list[dict]:
    rng = random.Random(SHUFFLE_SEED)
    base_counts = Counter(K4_CIPHERTEXT)
    seen: set[str] = {K4_CIPHERTEXT}
    cases: list[dict] = []
    for idx in range(NUM_SHUFFLES):
        chars = list(K4_CIPHERTEXT)
        # Explicit Fisher-Yates shuffle
        for i in range(len(chars) - 1, 0, -1):
            j = rng.randrange(i + 1)
            chars[i], chars[j] = chars[j], chars[i]
        ct = "".join(chars)
        assert Counter(ct) == base_counts, "Multiplicity check failed"
        assert ct not in seen, "Duplicate shuffle generated"
        seen.add(ct)
        cases.append(
            {
                "case_id": f"k4_shuf_{idx:02d}",
                "index": idx,
                "ciphertext": ct,
                "crib_24": OFFICIAL_CRIB_24,
                "sha256": hashlib.sha256(ct.encode("ascii")).hexdigest(),
            }
        )
    return cases


def write_manifest() -> Path:
    cases = generate_shuffles()
    manifest = {
        "manifest_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_ciphertext": K4_CIPHERTEXT,
        "crib_24_retained": OFFICIAL_CRIB_24,
        "num_shuffles": NUM_SHUFFLES,
        "prng": "Python random.Random explicit Fisher-Yates",
        "seed_int": SHUFFLE_SEED,
        "seed_hex": hex(SHUFFLE_SEED),
        "cases": cases,
    }
    path = EXP_DIR / "k4_shuffles_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def run_one_case(case: dict, exe: Path, batch_specs: dict) -> dict:
    t0 = time.time()
    runs = {}
    for bname in ("primary", "rep1", "rep2"):
        b = batch_specs[bname]
        out = subprocess.check_output(
            [
                str(exe),
                case["ciphertext"],
                case["crib_24"],
                "1",
                str(b["steps_per_restart"]),
                str(b["restarts_per_schedule"]),
                str(b["base_seed"]),
            ],
            text=True,
        ).strip()
        res = json.loads(out)
        assert res["evals"] == b["evals_per_case"]
        runs[bname] = {"gates": evaluate_gates(res), "result": res}

    # Apply max-across-3-seeds identically to real K4
    max_across_seeds = {
        "max_raw_score": max(runs[b]["result"]["raw"]["score"] for b in ("primary", "rep1", "rep2")),
        "max_raw_energy97": max(runs[b]["result"]["raw"]["energy97"] for b in ("primary", "rep1", "rep2")),
        "max_raw_eng73": max(runs[b]["result"]["raw"]["eng73"] for b in ("primary", "rep1", "rep2")),
        "max_raw_bg73": max(runs[b]["result"]["raw"]["bg73"] for b in ("primary", "rep1", "rep2")),
        "max_raw_ioc73": max(runs[b]["result"]["raw"]["ioc73"] for b in ("primary", "rep1", "rep2")),
        "any_orig_col_gate": any(runs[b]["gates"]["orig_col_gate"] for b in ("primary", "rep1", "rep2")),
        "any_fixed_eng73": any(runs[b]["gates"]["fixed_eng73"] for b in ("primary", "rep1", "rep2")),
        "any_eng73_only_38": any(runs[b]["gates"]["eng73_only_38"] for b in ("primary", "rep1", "rep2")),
        "any_gate_passed": any(runs[b]["gates"]["any_gate_passed"] for b in ("primary", "rep1", "rep2")),
    }
    return {
        "case_id": case["case_id"],
        "index": case["index"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_secs": round(time.time() - t0, 4),
        "max_across_3_seeds": max_across_seeds,
        "runs": runs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    manifest_path = EXP_DIR / "k4_shuffles_manifest.json"
    if not manifest_path.exists():
        write_manifest()
        print(f"[shuffles] Wrote {manifest_path} (SHA256={sha256_file(manifest_path)})", flush=True)
    if args.generate_only:
        return

    workers = max(1, min(2, args.workers))
    spec = json.loads((EXP_DIR / "k4_run_spec.json").read_text(encoding="utf-8"))
    exe = locate_frozen_exe(spec["verified_hashes_sha256"]["compiled_col_only_sa_exe"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpt_path = EXP_DIR / "k4_shuffles_checkpoint.jsonl"

    done_ids: set[str] = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["case_id"])

    pending = [c for c in manifest["cases"] if c["case_id"] not in done_ids]
    print(f"[shuffles] Pending: {len(pending)}/{NUM_SHUFFLES} | workers={workers} (1 thread each)", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_one_case, c, exe, spec["runs_exact_once_each"]): c["case_id"] for c in pending}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with ckpt_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            m = rec["max_across_3_seeds"]
            print(
                f"[shuffles] Checkpointed {rec['case_id']} ({rec['wall_secs']:.1f}s) | "
                f"max_sc={m['max_raw_score']}/24 max_eng73={m['max_raw_eng73']:.2f} any_gate={m['any_gate_passed']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
