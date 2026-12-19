#!/usr/bin/env python3
"""Analyze results of experiments/actual_crib_power (pre-registered simulation, NOT examiner-blind)."""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.column_calibration.analyze_results import (
    UNEXPOSED_POS,
    mcnemar_exact_p,
    paired_bootstrap_auc_ci,
    pass_eng73_only_38,
    pass_fixed_eng73,
    wilson_ci,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rate_wilson(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 6) if n else None, "wilson_95": [round(lo, 6), round(hi, 6)]}


def paired_gate_summary(pos_flags: list[bool], null_flags: list[bool]) -> dict:
    n = len(pos_flags)
    assert len(null_flags) == n
    k_pos = sum(pos_flags)
    k_null = sum(null_flags)
    b = sum(1 for p, q in zip(pos_flags, null_flags) if p and not q)
    c = sum(1 for p, q in zip(pos_flags, null_flags) if not p and q)
    both = sum(1 for p, q in zip(pos_flags, null_flags) if p and q)
    neither = sum(1 for p, q in zip(pos_flags, null_flags) if not p and not q)
    return {
        "positive": rate_wilson(k_pos, n),
        "matched_null": rate_wilson(k_null, n),
        "discordant_pos_only_b": b,
        "discordant_null_only_c": c,
        "concordant_both": both,
        "concordant_neither": neither,
        "mcnemar_exact_p": round(mcnemar_exact_p(b, c), 6),
    }


def main() -> None:
    proto = json.loads((EXP_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    truth_path = EXP_DIR / "dataset/truth.json"
    public_path = EXP_DIR / "dataset/public.tsv"
    ckpt_path = EXP_DIR / "results/trials_checkpoint.jsonl"

    assert sha256_file(public_path) == proto["archived_hashes_sha256"]["public_tsv"]
    assert sha256_file(truth_path) == proto["archived_hashes_sha256"]["truth_json"]

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in ckpt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_tid = {r["trial_id"]: r for r in records}
    assert len(by_tid) == 64, f"Expected 64 completed trials, got {len(by_tid)}"

    pair_rows = []
    for pr in truth["pairs"]:
        pos_res = by_tid[pr["pos_trial_id"]]["result"]
        null_res = by_tid[pr["null_trial_id"]]["result"]
        pt = pr["plaintext"]

        raw_pt = pos_res["raw"]["pt"]
        null_raw_pt = null_res["raw"]["pt"]
        gated_pt = pos_res["orig_gated"]["pt"]

        raw_exact_97 = raw_pt == pt
        null_exact_97 = null_raw_pt == pt
        orig_pos = bool(pos_res["orig_gated"]["accepted"])
        orig_null = bool(null_res["orig_gated"]["accepted"])
        orig_exact_97 = orig_pos and (gated_pt == pt)

        f73_pos = pass_fixed_eng73(pos_res["raw"])
        f73_null = pass_fixed_eng73(null_res["raw"])
        f73_exact_97 = f73_pos and raw_exact_97

        e38_pos = pass_eng73_only_38(pos_res["raw"])
        e38_null = pass_eng73_only_38(null_res["raw"])

        hidden_hits = sum(raw_pt[i] == pt[i] for i in UNEXPOSED_POS)
        true_sched_hit = pos_res["raw"]["schedule_id"] == pr["schedule_id"]

        pair_rows.append(
            {
                "pair_id": pr["pair_id"],
                "widths": f"{pr['widths'][0]}x{pr['widths'][1]}",
                "period": pr["period"],
                "invert": pr["invert"],
                "sub_on_ct": pr["sub_on_ct"],
                "use_kry": pr["use_kry"],
                "mode": pr["mode"],
                "num_unreachable_key_slots": pr["num_unreachable_key_slots"],
                "raw_exact_97": raw_exact_97,
                "null_exact_97": null_exact_97,
                "orig_exact_97": orig_exact_97,
                "f73_exact_97": f73_exact_97,
                "true_schedule_detected": true_sched_hit,
                "hidden_correct_of_73": hidden_hits,
                "pos_raw_score": pos_res["raw"]["score"],
                "pos_raw_eng73": pos_res["raw"]["eng73"],
                "pos_raw_energy97": pos_res["raw"]["energy97"],
                "null_raw_score": null_res["raw"]["score"],
                "null_raw_eng73": null_res["raw"]["eng73"],
                "null_raw_energy97": null_res["raw"]["energy97"],
                "orig_pos": orig_pos,
                "orig_null": orig_null,
                "f73_pos": f73_pos,
                "f73_null": f73_null,
                "e38_pos": e38_pos,
                "e38_null": e38_null,
            }
        )

    n = len(pair_rows)
    assert n == 32

    # Primary predetermined metric & gates
    primary_exact_97 = paired_gate_summary([r["raw_exact_97"] for r in pair_rows], [r["null_exact_97"] for r in pair_rows])
    gate_orig = paired_gate_summary([r["orig_pos"] for r in pair_rows], [r["orig_null"] for r in pair_rows])
    gate_f73 = paired_gate_summary([r["f73_pos"] for r in pair_rows], [r["f73_null"] for r in pair_rows])
    gate_e38 = paired_gate_summary([r["e38_pos"] for r in pair_rows], [r["e38_null"] for r in pair_rows])

    # Paired continuous distinction
    eng73_pairs = [(r["pos_raw_eng73"], r["null_raw_eng73"]) for r in pair_rows]
    e97_pairs = [(r["pos_raw_energy97"], r["null_raw_energy97"]) for r in pair_rows]
    eng73_auc = paired_bootstrap_auc_ci(eng73_pairs)
    e97_auc = paired_bootstrap_auc_ci(e97_pairs)

    # Hidden-correct vs unreachable key slots
    by_unreach: dict[str, list[dict]] = defaultdict(list)
    for r in pair_rows:
        k = "0_unreachable" if r["num_unreachable_key_slots"] == 0 else "ge1_unreachable"
        by_unreach[k].append(r)

    def summarize_stratum(rows: list[dict]) -> dict:
        m = len(rows)
        return {
            "n": m,
            "raw_exact_97": sum(r["raw_exact_97"] for r in rows),
            "true_schedule_detected": sum(r["true_schedule_detected"] for r in rows),
            "fixed_eng73_pos": sum(r["f73_pos"] for r in rows),
            "fixed_eng73_null": sum(r["f73_null"] for r in rows),
            "orig_col_gate_pos": sum(r["orig_pos"] for r in rows),
            "orig_col_gate_null": sum(r["orig_null"] for r in rows),
            "hidden_correct_median": statistics.median(r["hidden_correct_of_73"] for r in rows),
            "hidden_correct_mean": round(statistics.mean(r["hidden_correct_of_73"] for r in rows), 2),
        }

    strata_descriptive = {}
    for col in ("widths", "period", "invert", "sub_on_ct", "use_kry"):
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in pair_rows:
            groups[str(r[col])].append(r)
        strata_descriptive[col] = {k: summarize_stratum(v) for k, v in sorted(groups.items())}
    strata_descriptive["unreachable_key_slots"] = {k: summarize_stratum(v) for k, v in sorted(by_unreach.items())}

    summary = {
        "experiment": "actual_crib_power",
        "study_type": "pre_registered_simulation_not_examiner_blind",
        "warning": proto["blindness_warning"],
        "n_pairs": n,
        "budget": proto["frozen_solver"]["budget_name"],
        "artifact_hashes_sha256": {
            "protocol_frozen_json": sha256_file(EXP_DIR / "protocol_frozen.json"),
            "public_tsv": sha256_file(public_path),
            "truth_json": sha256_file(truth_path),
            "trials_checkpoint_jsonl": sha256_file(ckpt_path),
        },
        "primary_metric_raw_exact_97": primary_exact_97,
        "true_schedule_detected": rate_wilson(sum(r["true_schedule_detected"] for r in pair_rows), n),
        "orig_exact_97_pos": rate_wilson(sum(r["orig_exact_97"] for r in pair_rows), n),
        "f73_exact_97_pos": rate_wilson(sum(r["f73_exact_97"] for r in pair_rows), n),
        "hidden_correct_of_73_all_pos": {
            "min": min(r["hidden_correct_of_73"] for r in pair_rows),
            "median": statistics.median(r["hidden_correct_of_73"] for r in pair_rows),
            "mean": round(statistics.mean(r["hidden_correct_of_73"] for r in pair_rows), 2),
            "max": max(r["hidden_correct_of_73"] for r in pair_rows),
        },
        "gates_paired": {
            "orig_col_gate": gate_orig,
            "fixed_eng73": gate_f73,
            "eng73_only_38": gate_e38,
        },
        "paired_continuous_distinction": {
            "raw_eng73_pos_gt_null": rate_wilson(sum(1 for p, q in eng73_pairs if p > q), n),
            "raw_eng73_roc_auc": {"point": round(eng73_auc[0], 4), "boot_95": [round(eng73_auc[1], 4), round(eng73_auc[2], 4)]},
            "raw_energy97_pos_gt_null": rate_wilson(sum(1 for p, q in e97_pairs if p > q), n),
            "raw_energy97_roc_auc": {"point": round(e97_auc[0], 4), "boot_95": [round(e97_auc[1], 4), round(e97_auc[2], 4)]},
        },
        "small_strata_descriptive_only": strata_descriptive,
        "pair_rows": pair_rows,
    }

    out_path = EXP_DIR / "results/summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[analyze] Wrote {out_path} (SHA256={sha256_file(out_path)})")
    print(f"  Primary raw 97/97 exact: pos={primary_exact_97['positive']} vs null={primary_exact_97['matched_null']} (McNemar p={primary_exact_97['mcnemar_exact_p']})")
    print(f"  True schedule detected:  {summary['true_schedule_detected']}")
    print(f"  orig_col_gate:           pos={gate_orig['positive']} vs null={gate_orig['matched_null']} (McNemar p={gate_orig['mcnemar_exact_p']})")
    print(f"  fixed_eng73:             pos={gate_f73['positive']} vs null={gate_f73['matched_null']} (McNemar p={gate_f73['mcnemar_exact_p']})")
    print(f"  eng73_only_38:           pos={gate_e38['positive']} vs null={gate_e38['matched_null']} (McNemar p={gate_e38['mcnemar_exact_p']})")
    print(f"  raw_eng73 AUC:           {summary['paired_continuous_distinction']['raw_eng73_roc_auc']}")
    print(f"  Hidden-correct by unreachable slots: {strata_descriptive['unreachable_key_slots']}")


if __name__ == "__main__":
    main()
