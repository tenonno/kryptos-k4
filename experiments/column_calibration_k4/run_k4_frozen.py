#!/usr/bin/env python3
"""Freeze and execute the pre-registered column_calibration protocol on real K4.

Strict chronological & isolation guarantees:
  1. Read-only reference to experiments/column_calibration/protocol_frozen.json,
     src/col_only_sa.rs, upstream common.rs, and the frozen compiled col_only_sa.exe.
     Does NOT modify anything in experiments/column_calibration/ or registry.
  2. Verifies all archived SHA-256 hashes before freezing k4_run_spec.json.
  3. Writes k4_run_spec.json (with UTC timestamp and SHA-256) BEFORE invoking the
     solver on real K4.
  4. Runs primary, rep1, and rep2 on real K4 with threads=1 (1 CPU), original base
     seeds, and both official crib segments ("EASTNORTHEASTBERLINCLOCK"), EXACTLY
     ONCE EACH, checkpointing atomically after each run to k4_runs.jsonl.
  5. Evaluates the exact pre-frozen acceptance gates from analyze_results.py
     (orig_col_gate, fixed_eng73, eng73_only_38) without tuning.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
CAL_DIR = REPO / "experiments/column_calibration"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.column_calibration.analyze_results import pass_eng73_only_38, pass_fixed_eng73
from k4.data import CRIBS, K4_CIPHERTEXT

FROZEN_EXE_DEFAULT = Path(tempfile.gettempdir()) / "col_cal_build" / "col_only_sa.exe"
OFFICIAL_CRIB_24 = CRIBS[21] + CRIBS[63]
assert OFFICIAL_CRIB_24 == "EASTNORTHEASTBERLINCLOCK" and len(OFFICIAL_CRIB_24) == 24
assert len(K4_CIPHERTEXT) == 97


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate_frozen_exe(expected_sha: str) -> Path:
    candidates = [
        FROZEN_EXE_DEFAULT,
        Path(os.environ.get("TEMP", "")) / "col_cal_build" / "col_only_sa.exe",
    ]
    for p in candidates:
        if p.exists() and sha256_file(p) == expected_sha:
            return p
    raise FileNotFoundError(
        f"Frozen col_only_sa.exe with SHA-256 {expected_sha} not found in {candidates}"
    )


def evaluate_gates(res: dict) -> dict:
    raw = res["raw"]
    orig_gated = res["orig_gated"]
    return {
        "orig_col_gate": bool(orig_gated["accepted"]),
        "fixed_eng73": bool(pass_fixed_eng73(raw)),
        "eng73_only_38": bool(pass_eng73_only_38(raw)),
        "any_gate_passed": bool(
            orig_gated["accepted"] or pass_fixed_eng73(raw) or pass_eng73_only_38(raw)
        ),
    }


def main() -> None:
    protocol_path = CAL_DIR / "protocol_frozen.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    archived = protocol["archived_hashes_sha256"]

    # 1. Verify all frozen upstream hashes (read-only)
    common_rs = REPO / "experiments/goal_lab/k4_rust_lab/src/common.rs"
    col_sa_rs = CAL_DIR / "src/col_only_sa.rs"
    assert sha256_file(common_rs) == archived["upstream_common_rs"], "common.rs hash mismatch"
    assert sha256_file(col_sa_rs) == archived["col_only_sa_rs"], "col_only_sa.rs hash mismatch"
    exe = locate_frozen_exe(archived["compiled_col_only_sa_exe"])

    # 2. Freeze K4 run specification BEFORE any execution on real K4
    spec_path = EXP_DIR / "k4_run_spec.json"
    ckpt_path = EXP_DIR / "k4_runs.jsonl"

    if not spec_path.exists():
        batch_specs = {}
        for bname in ("primary", "rep1", "rep2"):
            b = protocol["batches"][bname]
            batch_specs[bname] = {
                "threads": 1,
                "steps_per_restart": int(b["steps_per_restart"]),
                "restarts_per_schedule": int(b["restarts_per_schedule"]),
                "evals_per_case": int(b["evals_per_case"]),
                "base_seed": int(b["base_seed"]),
                "base_seed_hex": hex(int(b["base_seed"])),
            }

        spec = {
            "spec_version": "1.0",
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "chronology_note": (
                "Frozen prior to executing col_only_sa.exe on real K4 and prior to reading "
                "any reports/summaries in experiments/column_calibration/."
            ),
            "source_protocol": {
                "path": "experiments/column_calibration/protocol_frozen.json",
                "sha256": sha256_file(protocol_path),
                "protocol_frozen_at_utc": protocol["frozen_at_utc"],
            },
            "verified_hashes_sha256": {
                "upstream_common_rs": archived["upstream_common_rs"],
                "col_only_sa_rs": archived["col_only_sa_rs"],
                "compiled_col_only_sa_exe": archived["compiled_col_only_sa_exe"],
            },
            "frozen_exe_path": str(exe),
            "target": {
                "name": "K4_REAL",
                "ciphertext": K4_CIPHERTEXT,
                "ciphertext_sha256": hashlib.sha256(K4_CIPHERTEXT.encode("ascii")).hexdigest(),
                "crib_24": OFFICIAL_CRIB_24,
                "crib_positions": "21..33 (EASTNORTHEAST), 63..73 (BERLINCLOCK)",
            },
            "runs_exact_once_each": batch_specs,
            "pre_frozen_acceptance_rules": protocol["pre_frozen_acceptance_rules"],
            "dedicated_k4_composition_shuffle_spec": {
                "num_shuffles": 40,
                "method": "Fisher-Yates permutation of 97-char K4_CIPHERTEXT preserving exact letter multiplicities, retaining actual 24-letter crib EASTNORTHEASTBERLINCLOCK",
                "prng": "Python random.Random(0x4B34540F20260040) deterministic shuffle",
                "budgets": ["primary", "rep1", "rep2"],
                "seeds_per_case": "exact same base_seed per budget as real K4",
                "aggregation_rule": "Distinguish 3 runs on same input from independent observations; compute max-across-3-seeds (and any-gate-across-3-seeds) identically on real K4 and on each of the 40 control shuffles.",
                "max_threads_combined": 2,
                "checkpoint_policy": "atomic checkpoint after every case",
            },
        }
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"[freeze] Wrote {spec_path} (SHA256={sha256_file(spec_path)})", flush=True)
    else:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        print(f"[freeze] Loaded existing {spec_path} (SHA256={sha256_file(spec_path)})", flush=True)

    # 3. Execute primary, rep1, rep2 on real K4 EXACTLY ONCE EACH (threads=1)
    done_batches: set[str] = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_batches.add(json.loads(line)["batch"])

    for bname in ("primary", "rep1", "rep2"):
        if bname in done_batches:
            print(f"[k4] Skipping already-completed {bname} (exact-once guard).", flush=True)
            continue
        b = spec["runs_exact_once_each"][bname]
        t0 = time.time()
        started_utc = datetime.now(timezone.utc).isoformat()
        out = subprocess.check_output(
            [
                str(exe),
                K4_CIPHERTEXT,
                OFFICIAL_CRIB_24,
                str(b["threads"]),
                str(b["steps_per_restart"]),
                str(b["restarts_per_schedule"]),
                str(b["base_seed"]),
            ],
            text=True,
        ).strip()
        wall = time.time() - t0
        res = json.loads(out)
        assert res["evals"] == b["evals_per_case"], f"Eval mismatch: {res['evals']} != {b['evals_per_case']}"
        gates = evaluate_gates(res)
        rec = {
            "target": "K4_REAL",
            "batch": bname,
            "threads": b["threads"],
            "base_seed": b["base_seed"],
            "started_utc": started_utc,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "wall_secs": round(wall, 4),
            "gates": gates,
            "result": res,
        }
        with ckpt_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        raw = res["raw"]
        og = res["orig_gated"]
        print(
            f"[k4/{bname}] done in {wall:.2f}s | evals={res['evals']} | "
            f"raw: sc={raw['score']}/24 bg97={raw['bg97']:.3f} ioc97={raw['ioc97']:.4f} e97={raw['energy97']:.2f} "
            f"bg73={raw['bg73']:.3f} ioc73={raw['ioc73']:.4f} eng73={raw['eng73']:.2f} ({raw['desc']}) | "
            f"orig_gated={og['accepted']} (sc={og['score']}) | gates={gates}",
            flush=True,
        )

    print(f"[k4] Complete. Checkpoint SHA256={sha256_file(ckpt_path)}", flush=True)


if __name__ == "__main__":
    main()
