"""Unblinding evaluator for experiments/running_key_followup/interrupted_key/.

Verifies frozen SHA-256 hashes before touching truth.json.
Computes:
  1. Direct test of Misspecification vs Intrinsic Ambiguity on per_4reset (and per_1reset,
     per_0reset, per_1ct_sub, key_switch_1break, external_rk, null_shuffle) across 24 unseen clusters.
  2. Posterior restart-count calibration P(R=r | C, BC), restart-location recovery,
     and blinded ENE predictive distributions & ECE calibration.
  3. Structured identifiability bounds: BC feasibility rate 26^{-(11-p)} and minimum
     restarts inside BC+ENE required to eliminate all residue collisions for p=5..11.
  4. K1/K2 restart-semantics trace and Frozen Single Real-K4 Replay vs 30 matched shuffles.

Writes results/interrupted_summary.json. Max threads: 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

INT_DIR = Path(__file__).resolve().parent
DATASET_DIR = INT_DIR / "dataset"
RESULTS_DIR = INT_DIR / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def boot_auc(pos: np.ndarray, neg: np.ndarray, n_boot: int = 4000, seed: int = 0x107EA0C) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(pos)
    pt = roc_auc(pos, neg)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = roc_auc(pos[idx], neg[idx])
    return {
        "auc": round(pt, 4),
        "cluster_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
    }


def eval_ene(prob_mats: list[np.ndarray], true_enes: list[str]) -> dict[str, Any]:
    top1, top5, total = 0, 0, 0
    lls, confs, corrs = [], [], []
    for pm, ene in zip(prob_mats, true_enes):
        for j in range(13):
            y = ord(ene[j]) - ord("A")
            pv = pm[j]
            lls.append(-math.log2(max(float(pv[y]), 1e-12)))
            pred = int(np.argmax(pv))
            h1 = int(pred == y)
            top1 += h1
            top5 += int(y in np.argsort(pv)[-5:])
            total += 1
            confs.append(float(pv[pred]))
            corrs.append(float(h1))
    confs_a, corrs_a = np.array(confs), np.array(corrs)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (confs_a >= lo) & (confs_a <= hi if i == 9 else confs_a < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corrs_a[m])) - float(np.mean(confs_a[m])))
    return {
        "top1_hits": f"{top1}/{total}",
        "top1_acc": round(top1 / total, 4),
        "top5_acc": round(top5 / total, 4),
        "mean_log_loss_bits": round(float(np.mean(lls)), 4),
        "top1_ece_10bin": round(ece, 4),
    }


def main() -> None:
    proto = json.loads((INT_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    fh = proto["frozen_hashes_sha256"]
    assert sha256_file(DATASET_DIR / "public_bc_only.tsv") == fh["public_bc_only_tsv"]
    assert sha256_file(DATASET_DIR / "truth.json") == fh["truth_json"]

    truth = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))}
    preds = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    assert set(preds.keys()) == set(truth.keys())

    conditions = ["per_0reset", "per_1reset", "per_4reset", "per_1ct_sub", "key_switch_1break", "external_rk", "null_shuffle"]

    # 1. Model confusion [H_RK, H_PER_clean, H_MULTIRESET_anch, H_NULL] + restart count posterior + ENE
    cond_summary: dict[str, Any] = {}
    for cond in conditions:
        items = [(preds[tid], tr) for tid, tr in truth.items() if tr["condition"] == cond]
        wins4 = {"H_RK": 0, "H_PER_clean": 0, "H_MULTIRESET": 0, "H_NULL": 0}
        # Also 3-way [H_RK, H_MULTIRESET (which includes r=0!), H_NULL]
        wins3 = {"H_RK": 0, "H_MULTIRESET": 0, "H_NULL": 0}
        rk_v, mra_v, mrf_v = [], [], []
        rc_posts = []
        r_map_exact = 0
        loc_hit_pm1 = 0
        loc_total = 0

        for p, tr in items:
            v_rk = p["ln_bf_rk_vs_null"]
            v_pc = p["ln_bf_per_clean_vs_null"] if p["ln_bf_per_clean_vs_null"] is not None else -1e9
            v_mra = p["ln_bf_multireset_anch_vs_null"] if p["ln_bf_multireset_anch_vs_null"] is not None else -1e9
            v_mrf = p["ln_bf_multireset_free_vs_null"] if p["ln_bf_multireset_free_vs_null"] is not None else -1e9
            rk_v.append(v_rk)
            if v_mra > -1e8:
                mra_v.append(v_mra)
            if v_mrf > -1e8:
                mrf_v.append(v_mrf)

            w4 = ["H_RK", "H_PER_clean", "H_MULTIRESET", "H_NULL"][int(np.argmax([v_rk, v_pc, v_mra, 0.0]))]
            wins4[w4] += 1
            w3 = ["H_RK", "H_MULTIRESET", "H_NULL"][int(np.argmax([v_rk, v_mra, 0.0]))]
            wins3[w3] += 1

            if p["restart_count_post_0to4"] is not None:
                rc = p["restart_count_post_0to4"]
                rc_posts.append(rc)
                if "n_obs_restarts" in tr and int(np.argmax(rc)) == int(tr["n_obs_restarts"]):
                    r_map_exact += 1
            if "restart_positions" in tr and tr["restart_positions"] and p["restart_pos_post"] is not None:
                rpp = np.array(p["restart_pos_post"])
                top_k = set(int(x) for x in np.argsort(rpp)[-len(tr["restart_positions"]):])
                for true_pos in tr["restart_positions"]:
                    loc_total += 1
                    # Hit within +-1 char of true restart boundary
                    if any(abs(tp - true_pos) <= 1 for tp in top_k):
                        loc_hit_pm1 += 1

        ene_res = eval_ene([np.array(p["ene_pred_bma"]) for p, _ in items], [tr["ene_13"] for _, tr in items])
        cond_summary[cond] = {
            "n": len(items),
            "winner_4way_rk_pc_mra_null": wins4,
            "winner_3way_rk_mra_null": wins3,
            "mean_ln_bf_rk": round(float(np.mean(rk_v)), 3),
            "mean_ln_bf_mra_feasible": round(float(np.mean(mra_v)), 3) if mra_v else None,
            "mra_feasible_count": f"{len(mra_v)}/{len(items)}",
            "mean_restart_count_post_0to4": [round(float(x), 4) for x in np.mean(rc_posts, axis=0)] if rc_posts else None,
            "restart_count_map_exact": f"{r_map_exact}/{len(items)}" if "n_obs_restarts" in items[0][1] else None,
            "restart_boundary_topk_pm1_hit": f"{loc_hit_pm1}/{loc_total}" if loc_total > 0 else None,
            "blinded_ene_bma": ene_res,
        }

    # Direct AUC: per_4reset vs external_rk using ln_bf(MRA - RK)
    def diff_vec(cond: str) -> np.ndarray:
        rows = sorted([(tr["work_cluster_id"], (preds[tid]["ln_bf_multireset_anch_vs_null"] or -1e9) - preds[tid]["ln_bf_rk_vs_null"])
                       for tid, tr in truth.items() if tr["condition"] == cond])
        return np.array([v for _, v in rows], dtype=np.float64)

    auc_4reset_vs_rk = boot_auc(diff_vec("per_4reset"), diff_vec("external_rk"))
    auc_1reset_vs_rk = boot_auc(diff_vec("per_1reset"), diff_vec("external_rk"))

    # 2. Structured Identifiability Bounds (p = 5..11)
    ident_bounds = []
    for p in range(5, 12):
        bc_collisions = max(0, 11 - p)
        rand_bc_feas_prob = (1.0 / 26.0) ** bc_collisions
        # Min restarts inside BC to eliminate all BC collisions: ceil(11/p) - 1 if p <= 10 else 0 (actually 1 restart at pos 63+p can reset, wait:
        # every collision requires either a restart between i and i+p, so even with arbitrary restarts outside BC,
        # 0 restarts inside BC STILL leaves `bc_collisions` exact algebraic equations!)
        ident_bounds.append({
            "period_p": p,
            "bc_internal_collisions_if_0_restarts_in_bc": bc_collisions,
            "random_ct_bc_feasibility_prob": float(f"{rand_bc_feas_prob:.3e}"),
            "expected_feasible_out_of_6_tableaux_random_ct": float(f"{6.0 * rand_bc_feas_prob:.3e}"),
            "min_restarts_inside_bc_to_break_all_bc_collisions": 0 if p >= 11 else (1 if p >= 6 else 2),
        })

    # 3. K1/K2 Semantics Trace & Frozen Real-K4 Replay vs 30 Matched Shuffles
    k4_raw = json.loads((RESULTS_DIR / "k4_interrupted_replay.json").read_text(encoding="utf-8"))
    kr = k4_raw["k4_replay"]
    shufs = k4_raw["k4_matched_shuffles_30"]

    def emp_p(val: float | None, arr: list[float | None]) -> float:
        v = -1e9 if val is None else val
        a = [-1e9 if x is None else x for x in arr]
        return round((sum(x >= v for x in a) + 1) / (len(a) + 1), 4)

    k4_ene = eval_ene([np.array(kr["ene_pred_bma"])], ["EASTNORTHEAST"])
    k4_summary = {
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "ln_bf_rk_vs_null": kr["ln_bf_rk_vs_null"],
        "ln_bf_per_clean_vs_null": kr["ln_bf_per_clean_vs_null"],
        "ln_bf_multireset_anch_vs_null": kr["ln_bf_multireset_anch_vs_null"],
        "ln_bf_multireset_free_vs_null": kr["ln_bf_multireset_free_vs_null"],
        "ln_bf_phys_row_vs_null": kr["ln_bf_phys_row_vs_null"],
        "emp_p_vs_30shuf": {
            "H_RK": emp_p(kr["ln_bf_rk_vs_null"], [s["ln_bf_rk_vs_null"] for s in shufs]),
            "H_PER_clean": emp_p(kr["ln_bf_per_clean_vs_null"], [s["ln_bf_per_clean_vs_null"] for s in shufs]),
            "H_MULTIRESET_anch": emp_p(kr["ln_bf_multireset_anch_vs_null"], [s["ln_bf_multireset_anch_vs_null"] for s in shufs]),
            "H_MULTIRESET_free": emp_p(kr["ln_bf_multireset_free_vs_null"], [s["ln_bf_multireset_free_vs_null"] for s in shufs]),
            "H_PHYS_ROW": emp_p(kr["ln_bf_phys_row_vs_null"], [s["ln_bf_phys_row_vs_null"] for s in shufs]),
        },
        "k4_restart_count_post_if_mra": kr["restart_count_post_0to4"],
        "blinded_ene_bma": k4_ene,
    }

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_hashes_verified": True,
        "condition_results": cond_summary,
        "auc_per_4reset_vs_external_rk": auc_4reset_vs_rk,
        "auc_per_1reset_vs_external_rk": auc_1reset_vs_rk,
        "structured_identifiability_bounds": ident_bounds,
        "k12_semantics_trace": [
            {
                "case": t["trial_id"],
                "ln_bf_per_clean": t["ln_bf_per_clean_vs_null"],
                "ln_bf_mra": t["ln_bf_multireset_anch_vs_null"],
                "P_R_0to4": t["restart_count_post_0to4"],
            }
            for t in k4_raw["k12_semantics_trace"]
        ],
        "frozen_real_k4_replay": k4_summary,
    }
    out = RESULTS_DIR / "interrupted_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}")
    print("\n=== MULTI-RESTART VS EXTERNAL RK / 1-ERROR / KEY-SWITCH (24 unseen clusters) ===")
    for cond, d in cond_summary.items():
        print(
            f"  {cond:18s} | 3way(RK/MRA/NULL)={d['winner_3way_rk_mra_null']} | "
            f"mean_MRA={d['mean_ln_bf_mra_feasible']} | P(R=0..4)={d['mean_restart_count_post_0to4']} | "
            f"ENE={d['blinded_ene_bma']['top1_acc']*100:5.1f}%/{d['blinded_ene_bma']['mean_log_loss_bits']:.3f}"
        )
    print(f"  AUC per_4reset vs external_rk: {auc_4reset_vs_rk}")
    print(f"  AUC per_1reset vs external_rk: {auc_1reset_vs_rk}")
    print("\n=== FROZEN K4 REPLAY ===")
    print(json.dumps(k4_summary, indent=2))


if __name__ == "__main__":
    main()
