#!/usr/bin/env python3
"""
Pre-freeze protocol specification, seeds, acceptance rules, and SHA-256 hashes
of all engine sources, compiled binary, and dataset files BEFORE running any search.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    base = Path(__file__).resolve().parent
    repo = base.parent.parent
    exe = Path(os.environ["TEMP"]) / "col_cal_build" / "col_only_sa.exe"
    assert exe.exists(), f"Compiled engine not found at {exe}"

    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()

    # Verify 1-thread vs 3-thread determinism on a fixed synthetic probe and record hash
    dummy_ct = "QWERTYUIOPASDFGHJKLZXCVBNMQWERTYUIOPASDFGHJKLZXCVBNMQWERTYUIOPASDFGHJKLZXCVBNMQWERTYUIOPASDFGHJKL"
    dummy_crib = "EASTNORTHEASTBERLINCLOCK"
    r1 = json.loads(subprocess.check_output([str(exe), dummy_ct, dummy_crib, "1", "1000", "1", "42"], text=True))
    r3 = json.loads(subprocess.check_output([str(exe), dummy_ct, dummy_crib, "3", "1000", "1", "42"], text=True))
    assert r1["evals"] == r3["evals"]
    assert r1["raw"] == r3["raw"]
    assert r1["orig_gated"] == r3["orig_gated"]

    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_type": "pre_registered_simulation_not_examiner_blind",
        "blindness_note": (
            "Dataset generation, verification, and calibration execution occur within the same "
            "worker session using a deterministic generator; therefore this study is labeled as a "
            "pre-registered simulation, NOT an examiner-blind test. Rules, seeds, thresholds, and "
            "trial order are cryptographically frozen prior to running any search or scoring."
        ),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "rustc": rustc_ver,
            "max_logical_cores_policy": 3,
        },
        "thread_invariance_check": {
            "verified": True,
            "probe_steps": 1000,
            "probe_restarts_per_schedule": 1,
            "threads_compared": [1, 3],
            "evals": r1["evals"],
            "raw_identical": r1["raw"] == r3["raw"],
            "orig_gated_identical": r1["orig_gated"] == r3["orig_gated"],
        },
        "search_space": {
            "family": "double_columnar_plus_periodic_substitution_only",
            "world_clock_excluded": True,
            "single_columnar_excluded": True,
            "width_pairs": [[7, 8], [8, 9], [9, 10], [10, 11]],
            "alphabets": ["STD", "KRYPTOS"],
            "modes": ["vig", "beau", "var"],
            "periods": [5, 6, 7, 8, 9, 10, 11, 12],
            "sub_orders": ["Tr->Sub", "Sub->Tr"],
            "invert_flags": [False, True],
            "total_enumerated_schedules": 768,
            "energy_formula": "4.0 * crib_score + 12.0 * (bg97 + 8.5) + 160.0 * ioc97",
            "temp_schedule": "4.0 * (0.08 / 4.0)^(step / steps_per_restart)",
        },
        "batches": {
            "primary": {
                "description": "Primary extended calibration across all 80 paired trials",
                "num_pairs": 80,
                "threads": 3,
                "steps_per_restart": 100000,
                "restarts_per_schedule": 2,
                "evals_per_case": 768 * 2 * 100001,
                "base_seed": 0xC01C_A100_0000_0001,
                "checkpoint_file": "results/primary_checkpoint.jsonl",
            },
            "rep1": {
                "description": "Reduced-budget fixed-seed replication 1 (1/4 primary evals)",
                "num_pairs": 80,
                "threads": 3,
                "steps_per_restart": 50000,
                "restarts_per_schedule": 1,
                "evals_per_case": 768 * 1 * 50001,
                "base_seed": 0xC01C_A100_0000_0002,
                "checkpoint_file": "results/rep1_checkpoint.jsonl",
            },
            "rep2": {
                "description": "Reduced-budget fixed-seed replication 2 (1/4 primary evals)",
                "num_pairs": 80,
                "threads": 3,
                "steps_per_restart": 50000,
                "restarts_per_schedule": 1,
                "evals_per_case": 768 * 1 * 50001,
                "base_seed": 0xC01C_A100_0000_0003,
                "checkpoint_file": "results/rep2_checkpoint.jsonl",
            },
        },
        "pre_frozen_acceptance_rules": {
            "orig_col_gate": {
                "source": "experiments/goal_lab/k4_rust_lab/src/english_guided_sa.rs line 380",
                "definition": "sc >= 21 && (bg97 > -6.3 || ioc97 > 0.052) on accepted SA states, selecting max energy97",
            },
            "fixed_eng73": {
                "candidate": "raw (global max energy97 across all 768 schedules)",
                "unexposed_positions": "0..21, 34..63, 74..97 (73 letters; 70 within-segment bigrams)",
                "eng73_formula": "12.0 * (bg73 + 8.5) + 160.0 * ioc73",
                "definition": "sc == 24 && bg73 > -6.15 && ioc73 > 0.050 && eng73 >= 38.0",
            },
            "eng73_only_38": {
                "candidate": "raw (global max energy97 across all 768 schedules)",
                "definition": "eng73 >= 38.0 (unexposed 73 letters only, no crib gate)",
            },
        },
        "archived_hashes_sha256": {
            "upstream_common_rs": sha256_file(repo / "experiments/goal_lab/k4_rust_lab/src/common.rs"),
            "upstream_english_guided_sa_rs": sha256_file(
                repo / "experiments/goal_lab/k4_rust_lab/src/english_guided_sa.rs"
            ),
            "col_only_sa_rs": sha256_file(base / "src/col_only_sa.rs"),
            "compiled_col_only_sa_exe": sha256_file(exe),
            "generate_dataset_py": sha256_file(base / "generate_dataset.py"),
            "verify_dataset_py": sha256_file(base / "verify_dataset.py"),
            "dataset_public_tsv": sha256_file(base / "dataset/public.tsv"),
            "dataset_truth_json": sha256_file(base / "dataset/truth.json"),
            "dataset_trial_order_json": sha256_file(base / "dataset/trial_order.json"),
            "dataset_verification_report_json": sha256_file(base / "dataset/verification_report.json"),
        },
    }

    out = base / "protocol_frozen.json"
    out.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Protocol frozen at {out}")
    print(f"protocol_frozen.json SHA256: {sha256_file(out)}")


if __name__ == "__main__":
    main()
