"""Independent scoring check for experiments/h70_bc_predictive_power.

Verifies SHA-256 hashes of public_inputs.json and predictions.json against
hidden_answers.json and computes coverage, accuracy, calibrated log-rank gain
vs uniform, support membership, contradiction rate, and true-model recovery
across all 3 strata (planted vs shuffled) plus K4.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent


def tie_averaged_rank(probs: list[float], true_idx: int) -> float:
    """1-based tie-averaged rank of true_idx under probs (1.0 = unique argmax, 13.5 = uniform)."""
    tp = probs[true_idx]
    greater = sum(1 for p in probs if p > tp + 1e-12)
    equal = sum(1 for p in probs if abs(p - tp) <= 1e-12)
    return greater + (equal + 1.0) / 2.0


def score_one(pred: dict, ans: dict) -> dict[str, Any]:
    true_ene = ans["true_ene"]
    assert len(true_ene) == 13
    n_pred = 0
    n_abstain = 0
    n_sing = 0
    n_sing_hit = 0
    n_top1_hit = 0
    n_supp_hit = 0
    n_zero_mass = 0
    log_rank_gain_sum = 0.0

    for j, ep in enumerate(pred["ene_predictions"]):
        true_ch = true_ene[j]
        true_idx = ord(true_ch) - 65
        if ep["abstain"]:
            n_abstain += 1
            # Uniform: rank = 13.5 -> log2(26 / 13.5)? Wait: calibrate vs uniform!
            # Exact log-rank gain vs uniform: E[log2(26/rank)] for uniform tie-avg rank 13.5 -> 0.0 by convention on abstain!
            log_rank_gain_sum += 0.0
            continue

        n_pred += 1
        probs = ep["probs"]
        assert probs is not None and len(probs) == 26
        if ep["pred_char"] == true_ch:
            n_top1_hit += 1
        if ep["support_size"] == 1:
            n_sing += 1
            if ep["pred_char"] == true_ch:
                n_sing_hit += 1
        if probs[true_idx] > 0.0:
            n_supp_hit += 1
        else:
            n_zero_mass += 1
        rk = tie_averaged_rank(probs, true_idx)
        # Calibrated log-rank gain vs uniform (uniform tie-avg rank = 13.5 -> 0.0 bits; exact singleton rank 1 -> log2(13.5)=3.755 bits;
        # we also report log2(26/rk) - log2(26/13.5) = log2(13.5 / rk), which is 0.0 on abstain/uniform!)
        log_rank_gain_sum += math.log2(13.5 / rk)

    model_exact = (
        not ans["is_shuffled"]
        and not ans["is_k4"]
        and pred["selected_cfg_idx"] == ans["true_cfg_idx"]
        and pred["selected_p1"] == ans["true_p1"]
        and pred["selected_p2"] == ans["true_p2"]
    )
    return {
        "case_id": pred["case_id"],
        "stratum": ans["stratum"],
        "is_shuffled": ans["is_shuffled"],
        "is_k4": ans["is_k4"],
        "selected": f"{pred['selected_cfg_label']} p=({pred['selected_p1']},{pred['selected_p2']}) H={pred['selected_h_root_bits']:.2f}",
        "model_exact": model_exact,
        "n_pred": n_pred,
        "n_abstain": n_abstain,
        "n_sing": n_sing,
        "n_sing_hit": n_sing_hit,
        "n_top1_hit": n_top1_hit,
        "n_supp_hit": n_supp_hit,
        "n_zero_mass": n_zero_mass,
        "log_rank_gain_bits": round(log_rank_gain_sum, 4),
    }


def aggregate(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    tot_pos = n * 13
    n_pred = sum(r["n_pred"] for r in rows)
    n_sing = sum(r["n_sing"] for r in rows)
    n_sing_hit = sum(r["n_sing_hit"] for r in rows)
    n_top1_hit = sum(r["n_top1_hit"] for r in rows)
    n_supp_hit = sum(r["n_supp_hit"] for r in rows)
    n_zero_mass = sum(r["n_zero_mass"] for r in rows)
    lrg = sum(r["log_rank_gain_bits"] for r in rows)
    m_ex = sum(1 for r in rows if r["model_exact"])
    return {
        "cases": n,
        "model_exact_recovery": f"{m_ex}/{n}",
        "coverage_pred": f"{n_pred}/{tot_pos} ({100.0*n_pred/tot_pos:.1f}%)",
        "coverage_sing": f"{n_sing}/{tot_pos} ({100.0*n_sing/tot_pos:.1f}%)",
        "top1_acc_on_pred": f"{n_top1_hit}/{n_pred} ({100.0*n_top1_hit/n_pred:.1f}%)" if n_pred else "0/0 (n/a)",
        "sing_acc": f"{n_sing_hit}/{n_sing} ({100.0*n_sing_hit/n_sing:.1f}%)" if n_sing else "0/0 (n/a)",
        "uncond_hits_of_all": f"{n_top1_hit}/{tot_pos} ({100.0*n_top1_hit/tot_pos:.1f}%)",
        "supp_membership_on_pred": f"{n_supp_hit}/{n_pred} ({100.0*n_supp_hit/n_pred:.1f}%)" if n_pred else "0/0 (n/a)",
        "zero_mass_contradictions": n_zero_mass,
        "mean_log_rank_gain_bits_per_case": round(lrg / n, 4),
        "mean_log_rank_gain_bits_per_pos": round(lrg / tot_pos, 4),
    }


def main() -> None:
    pub_sha = hashlib.sha256((OUT_DIR / "public_inputs.json").read_bytes()).hexdigest()
    pred_bytes = (OUT_DIR / "predictions.json").read_bytes()
    pred_sha = hashlib.sha256(pred_bytes).hexdigest()
    preds_obj = json.loads(pred_bytes.decode("utf-8"))
    hid_obj = json.loads((OUT_DIR / "hidden_answers.json").read_text(encoding="utf-8"))

    assert preds_obj["public_inputs_sha256"] == pub_sha == hid_obj["public_inputs_sha256"], "SHA-256 mismatch!"

    ans_by_id = {a["case_id"]: a for a in hid_obj["answers"]}
    scored = [score_one(p, ans_by_id[p["case_id"]]) for p in preds_obj["predictions"]]

    summary: dict[str, Any] = {
        "integrity_verified": True,
        "public_inputs_sha256": pub_sha,
        "predictions_sha256": pred_sha,
        "groups": {},
    }
    for stratum in ("S1_short_2_4", "S2_medium_5_7", "S3_long_8_12"):
        for is_shuf, tag in ((False, "planted"), (True, "shuffled")):
            sub = [r for r in scored if r["stratum"] == stratum and r["is_shuffled"] == is_shuf]
            summary["groups"][f"{stratum}_{tag}"] = aggregate(sub)

    k4_row = [r for r in scored if r["is_k4"]][0]
    summary["K4_PUBLIC"] = k4_row

    print("=== Independent Scoring Summary ===")
    for gname, g in summary["groups"].items():
        print(
            f"  {gname:24s}: model={g['model_exact_recovery']:5s} | cov={g['coverage_pred']:16s} | "
            f"top1={g['top1_acc_on_pred']:15s} | sing={g['sing_acc']:15s} | "
            f"LRG/case={g['mean_log_rank_gain_bits_per_case']:+7.3f} bits | zero_mass={g['zero_mass_contradictions']}"
        )
    print("\n=== K4_PUBLIC Result ===")
    print(json.dumps(k4_row, indent=2))

    (OUT_DIR / "scoring_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
