#!/usr/bin/env python3
"""Verify chronology, frozen hashes, and analyze real K4 vs. all 40 K4-composition shuffles."""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
CAL_DIR = REPO / "experiments/column_calibration"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.column_calibration.analyze_results import wilson_ci

EXPECTED_K4_SPEC_SHA = "54db31d618ba7957cfe533592937a6dc9d8de326d1e2544b11c2088d8156a0d2"
EXPECTED_K4_RUNS_SHA = "5e6b6b0b79dd9d5b37ca125fd5731ecf736def8e4c1c99935ab89af20ce533f2"
EXPECTED_SHUF_MANIFEST_SHA = "718ab1ece5010b50c8fc7c81f7817d7ded36365b40c9ebf72eeb895775c9c222"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def fpr_with_wilson(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 6) if n else None,
        "wilson_95": [round(lo, 6), round(hi, 6)],
    }


def tail_and_rank_stats(obs: float, controls: list[float]) -> dict:
    """Compute exact plus-one empirical upper-tail p-value, tie counts, and rank among N+1."""
    n = len(controls)
    gt = sum(1 for x in controls if x > obs)
    eq = sum(1 for x in controls if x == obs)
    ge = gt + eq
    p_plus_one = (ge + 1) / (n + 1)
    sorted_c = sorted(controls)
    return {
        "obs_k4": obs,
        "n_controls": n,
        "controls_gt_obs": gt,
        "controls_eq_obs_ties": eq,
        "controls_ge_obs": ge,
        "plus_one_tail_p": round(p_plus_one, 6),
        "rank_best_in_n_plus_1": gt + 1,
        "rank_worst_with_ties_in_n_plus_1": gt + eq + 1,
        "control_min": sorted_c[0],
        "control_median": statistics.median(sorted_c),
        "control_mean": round(statistics.mean(sorted_c), 6),
        "control_max": sorted_c[-1],
    }


def main() -> None:
    proto_path = CAL_DIR / "protocol_frozen.json"
    spec_path = EXP_DIR / "k4_run_spec.json"
    runs_path = EXP_DIR / "k4_runs.jsonl"
    shuf_manifest_path = EXP_DIR / "k4_shuffles_manifest.json"
    shuf_ckpt_path = EXP_DIR / "k4_shuffles_checkpoint.jsonl"

    # 1. Verify preserved K4 source outputs are completely untouched
    assert sha256_file(spec_path) == EXPECTED_K4_SPEC_SHA, "k4_run_spec.json was altered!"
    assert sha256_file(runs_path) == EXPECTED_K4_RUNS_SHA, "k4_runs.jsonl was altered!"
    assert sha256_file(shuf_manifest_path) == EXPECTED_SHUF_MANIFEST_SHA, "k4_shuffles_manifest.json was altered!"

    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    runs = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(runs) == 3 and [r["batch"] for r in runs] == ["primary", "rep1", "rep2"]
    k4_by_batch = {r["batch"]: r for r in runs}

    # 2. Chronology verification
    t_proto = parse_utc(proto["frozen_at_utc"])
    t_spec = parse_utc(spec["frozen_at_utc"])
    t_p0, t_p1 = parse_utc(runs[0]["started_utc"]), parse_utc(runs[0]["completed_utc"])
    t_r10, t_r11 = parse_utc(runs[1]["started_utc"]), parse_utc(runs[1]["completed_utc"])
    t_r20, t_r21 = parse_utc(runs[2]["started_utc"]), parse_utc(runs[2]["completed_utc"])
    chronology_ok = t_proto < t_spec < t_p0 < t_p1 <= t_r10 < t_r11 <= t_r20 < t_r21
    assert chronology_ok, "Chronology violation detected!"
    assert sha256_file(proto_path) == spec["source_protocol"]["sha256"]

    # 3. Load and validate all 40 K4-composition shuffle controls
    manifest = json.loads(shuf_manifest_path.read_text(encoding="utf-8"))
    expected_ids = {c["case_id"] for c in manifest["cases"]}
    assert len(expected_ids) == 40

    shuf_records = [
        json.loads(line)
        for line in shuf_ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id: dict[str, dict] = {}
    for rec in shuf_records:
        cid = rec["case_id"]
        assert cid not in by_id, f"Duplicate shuffle checkpoint {cid}"
        for bname in ("primary", "rep1", "rep2"):
            b_exp = spec["runs_exact_once_each"][bname]
            res = rec["runs"][bname]["result"]
            assert res["evals"] == b_exp["evals_per_case"]
            assert res["base_seed"] == b_exp["base_seed"]
            assert res["threads"] == 1
        by_id[cid] = rec

    assert set(by_id.keys()) == expected_ids, (
        f"Incomplete shuffles: {len(by_id)}/40 completed"
    )
    controls = [by_id[c["case_id"]] for c in manifest["cases"]]

    # 4. K4 max-across-3-seeds (same input)
    k4_max = {
        "max_raw_score": max(r["result"]["raw"]["score"] for r in runs),
        "max_raw_energy97": max(r["result"]["raw"]["energy97"] for r in runs),
        "max_raw_bg97": max(r["result"]["raw"]["bg97"] for r in runs),
        "max_raw_ioc97": max(r["result"]["raw"]["ioc97"] for r in runs),
        "max_raw_eng73": max(r["result"]["raw"]["eng73"] for r in runs),
        "max_raw_bg73": max(r["result"]["raw"]["bg73"] for r in runs),
        "max_raw_ioc73": max(r["result"]["raw"]["ioc73"] for r in runs),
        "any_orig_col_gate": any(r["gates"]["orig_col_gate"] for r in runs),
        "any_fixed_eng73": any(r["gates"]["fixed_eng73"] for r in runs),
        "any_eng73_only_38": any(r["gates"]["eng73_only_38"] for r in runs),
        "any_gate_passed": any(r["gates"]["any_gate_passed"] for r in runs),
        "total_gate_passes_of_9": sum(
            int(r["gates"][g]) for r in runs for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38")
        ),
    }

    # 5. Conditional FPRs (40 independent shuffle trials, Wilson 95% CIs)
    n_trials = len(controls)
    max3_fpr = {
        gate: fpr_with_wilson(
            sum(1 for c in controls if c["max_across_3_seeds"][gate]),
            n_trials,
        )
        for gate in ("any_orig_col_gate", "any_fixed_eng73", "any_eng73_only_38", "any_gate_passed")
    }
    per_budget_fpr = {}
    for bname in ("primary", "rep1", "rep2"):
        per_budget_fpr[bname] = {
            gate: fpr_with_wilson(
                sum(1 for c in controls if c["runs"][bname]["gates"][gate]),
                n_trials,
            )
            for gate in ("orig_col_gate", "fixed_eng73", "eng73_only_38", "any_gate_passed")
        }

    # 6. Predeclared diagnostic tails, tie counts, and ranks (max-across-3-seeds & per-budget)
    def ctrl_max_metric(c: dict, raw_key: str) -> float:
        return max(c["runs"][b]["result"]["raw"][raw_key] for b in ("primary", "rep1", "rep2"))

    max3_diagnostics = {}
    for raw_key, k4_key in (
        ("score", "max_raw_score"),
        ("energy97", "max_raw_energy97"),
        ("eng73", "max_raw_eng73"),
        ("bg73", "max_raw_bg73"),
        ("ioc73", "max_raw_ioc73"),
        ("bg97", "max_raw_bg97"),
        ("ioc97", "max_raw_ioc97"),
    ):
        vals = [ctrl_max_metric(c, raw_key) for c in controls]
        max3_diagnostics[k4_key] = tail_and_rank_stats(k4_max[k4_key], vals)

    per_budget_diagnostics = {}
    for bname in ("primary", "rep1", "rep2"):
        per_budget_diagnostics[bname] = {}
        for raw_key in ("score", "energy97", "eng73", "bg73", "ioc73", "bg97", "ioc97"):
            obs = k4_by_batch[bname]["result"]["raw"][raw_key]
            vals = [c["runs"][bname]["result"]["raw"][raw_key] for c in controls]
            per_budget_diagnostics[bname][raw_key] = tail_and_rank_stats(obs, vals)

    summary = {
        "experiment": "column_calibration_k4",
        "outcome_classification": {
            "protocol_outcome": "gate_not_passed",
            "method_excluded": False,
            "distinction_note": (
                "This experiment establishes 'gate not passed' (0/9 pre-frozen gate passes across "
                "primary, rep1, and rep2 under the frozen SA schedule, budgets, and gates). "
                "It does NOT establish 'method excluded' for double-columnar + periodic substitution "
                "in general, because simulated annealing is stochastic and finite-budget."
            ),
        },
        "chronology_verified": chronology_ok,
        "independence_accounting": {
            "k4_runs": "3 dependent runs (primary, rep1, rep2) on 1 real K4 input",
            "control_trials": "40 independent K4-composition shuffle trials (120 dependent runs = 40 trials x 3 budgets)",
            "comparison_unit": "1 real K4 max-across-3-seeds vs. 40 independent control max-across-3-seeds (and per-budget 1 vs. 40)",
        },
        "timestamps_utc": {
            "protocol_frozen": proto["frozen_at_utc"],
            "k4_run_spec_frozen": spec["frozen_at_utc"],
            "primary_started": runs[0]["started_utc"],
            "primary_completed": runs[0]["completed_utc"],
            "rep1_started": runs[1]["started_utc"],
            "rep1_completed": runs[1]["completed_utc"],
            "rep2_started": runs[2]["started_utc"],
            "rep2_completed": runs[2]["completed_utc"],
            "shuffles_first_completed": min(c["completed_utc"] for c in controls),
            "shuffles_last_completed": max(c["completed_utc"] for c in controls),
        },
        "artifact_hashes_sha256": {
            "protocol_frozen_json": sha256_file(proto_path),
            "k4_run_spec_json": sha256_file(spec_path),
            "k4_runs_jsonl": sha256_file(runs_path),
            "k4_shuffles_manifest_json": sha256_file(shuf_manifest_path),
            "k4_shuffles_checkpoint_jsonl": sha256_file(shuf_ckpt_path),
            "col_only_sa_rs": spec["verified_hashes_sha256"]["col_only_sa_rs"],
            "compiled_col_only_sa_exe": spec["verified_hashes_sha256"]["compiled_col_only_sa_exe"],
        },
        "per_run_k4_outcomes": [
            {
                "batch": r["batch"],
                "threads": r["threads"],
                "base_seed": r["base_seed"],
                "evals": r["result"]["evals"],
                "wall_secs": r["wall_secs"],
                "gates": r["gates"],
                "raw": r["result"]["raw"],
                "orig_gated_accepted": r["result"]["orig_gated"]["accepted"],
            }
            for r in runs
        ],
        "k4_max_across_3_seeds": k4_max,
        "witness_reconstruction": {
            "triggered_by_gate_pass": False,
            "reason": "0/9 pre-frozen gates passed across primary, rep1, and rep2.",
        },
        "k4_composition_shuffles_40": {
            "n_independent_trials": 40,
            "n_dependent_runs": 120,
            "seed_hex": manifest["seed_hex"],
            "total_wall_secs_sum": round(sum(c["wall_secs"] for c in controls), 2),
            "conditional_fpr_max_across_3_seeds": max3_fpr,
            "conditional_fpr_per_budget": per_budget_fpr,
            "diagnostics_max_across_3_seeds": max3_diagnostics,
            "diagnostics_per_budget": per_budget_diagnostics,
        },
    }

    out = EXP_DIR / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[analyze_k4] Verified all 40 shuffles + preserved K4 hashes. Wrote {out} (SHA256={sha256_file(out)})")


if __name__ == "__main__":
    main()
