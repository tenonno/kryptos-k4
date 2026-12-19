"""Unblinding evaluator for experiments/running_key_followup/periodic_control/.

Verifies frozen SHA-256 hashes before touching truth_*.json.
Computes:
  1. 4-way confusion matrix (H_RK / H_PER / H_AK / H_NULL) under equal prior AND
     under prior sensitivities (10x RK prior, 10x PER prior, uniform vs english PER key prior).
  2. Direct resolution of the previous ~75% periodic false-positive rate (2-way RK vs NULL
     vs 4-way explicit RK vs PER vs AK vs NULL) across per_english_kw, per_oov_typo, per_random_key.
  3. Period ID accuracy (exact p vs fundamental divisor/multiple) and blinded ENE calibration.
  4. Repeat-count & period-length decay curve (p = 6..97) demonstrating smooth convergence to 0 at p=97.
  5. Interrupted / phase-reset periodic extension (breaks = 0, 1, 2, 4) showing degeneracy vs H_RK.
  6. Frozen single Real-K4 replay vs 30 matched whole-pipeline K4 shuffles (no absolute probability claim).

Writes results/periodic_control_summary.json. Max threads: 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PER_DIR = Path(__file__).resolve().parent
ID_DIR = PER_DIR.parent / "identification"
DATASET_DIR = PER_DIR / "dataset"
RESULTS_DIR = PER_DIR / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def classify_4way(rec: dict[str, Any], per_key: str, log_priors: list[float]) -> str:
    names = ["H_RK", "H_PER", "H_AK", "H_NULL"]
    vals = [
        rec["ln_bf_rk_vs_null"],
        rec[per_key] if rec[per_key] is not None else -1e9,
        rec["ln_bf_ak_vs_null"] if rec["ln_bf_ak_vs_null"] is not None else -1e9,
        0.0,
    ]
    scores = [v + lp for v, lp in zip(vals, log_priors)]
    return names[int(np.argmax(scores))]


def main() -> None:
    proto = json.loads((PER_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    fh = proto["frozen_hashes_sha256"]
    for fname, hkey in [
        ("public_main.tsv", "public_main_tsv"),
        ("truth_main.json", "truth_main_json"),
        ("public_decay.tsv", "public_decay_tsv"),
        ("truth_decay.json", "truth_decay_json"),
        ("public_reset.tsv", "public_reset_tsv"),
        ("truth_reset.json", "truth_reset_json"),
    ]:
        assert sha256_file(DATASET_DIR / fname) == fh[hkey]

    # 1. Main 4-way confusion & prior sensitivity
    tr_main = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth_main.json").read_text(encoding="utf-8"))}
    pr_main = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "main_predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }

    conditions = ["external_rk", "per_english_kw", "per_oov_typo", "per_random_key", "pt_autokey", "null_shuffle"]
    prior_configs = {
        "equal_per_eng": ("ln_bf_per_eng_vs_null", [0.0, 0.0, 0.0, 0.0]),
        "equal_per_uni": ("ln_bf_per_uni_vs_null", [0.0, 0.0, 0.0, 0.0]),
        "rk_10x_per_eng": ("ln_bf_per_eng_vs_null", [math.log(10.0), 0.0, 0.0, 0.0]),
        "per_10x_per_eng": ("ln_bf_per_eng_vs_null", [0.0, math.log(10.0), 0.0, 0.0]),
    }

    confusion_by_prior: dict[str, Any] = {}
    for pname, (pkey, lpr) in prior_configs.items():
        tbl = {}
        for cond in conditions:
            counts = {"H_RK": 0, "H_PER": 0, "H_AK": 0, "H_NULL": 0}
            two_way_rk_gt0 = 0
            n = 0
            for tid, tr in tr_main.items():
                if tr["condition"] == cond:
                    n += 1
                    w = classify_4way(pr_main[tid], pkey, lpr)
                    counts[w] += 1
                    two_way_rk_gt0 += int(pr_main[tid]["ln_bf_rk_vs_null"] > 0)
            tbl[cond] = {"n": n, "two_way_rk_gt0": f"{two_way_rk_gt0}/{n}", "four_way_counts": counts}
        confusion_by_prior[pname] = tbl

    # Exact period ID vs multiple/divisor on periodic conditions
    period_id = {}
    for cond in ("per_english_kw", "per_oov_typo", "per_random_key"):
        exact_e, mult_e, exact_u, mult_u, n = 0, 0, 0, 0, 0
        for tid, tr in tr_main.items():
            if tr["condition"] == cond:
                n += 1
                pt_true = int(tr["period_or_L"])
                pe_pred = int(pr_main[tid]["best_per_eng"][1])
                pu_pred = int(pr_main[tid]["best_per_uni"][1])
                exact_e += int(pe_pred == pt_true)
                mult_e += int(pe_pred > 0 and (pe_pred % pt_true == 0 or pt_true % pe_pred == 0))
                exact_u += int(pu_pred == pt_true)
                mult_u += int(pu_pred > 0 and (pu_pred % pt_true == 0 or pt_true % pu_pred == 0))
        period_id[cond] = {
            "per_eng_exact": f"{exact_e}/{n}",
            "per_eng_divisor_or_multiple": f"{mult_e}/{n}",
            "per_uni_exact": f"{exact_u}/{n}",
            "per_uni_divisor_or_multiple": f"{mult_u}/{n}",
        }

    # Blinded ENE evaluation across 6 main conditions
    ene_main = {}
    for cond in conditions:
        items = [(np.array(pr_main[tid]["ene_pred_bma4"]), tr["ene_13"]) for tid, tr in tr_main.items() if tr["condition"] == cond]
        ene_main[cond] = eval_ene([x[0] for x in items], [x[1] for x in items])

    # 2. Repeat-count & period-length decay curve (p = 6..97)
    tr_dec = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth_decay.json").read_text(encoding="utf-8"))}
    pr_dec = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "decay_predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    decay_summary = []
    for p in [6, 8, 10, 11, 13, 16, 20, 32, 49, 97]:
        ve = np.array([pr_dec[tid]["ln_bf_per_eng_vs_rk"] for tid, tr in tr_dec.items() if tr["period"] == p])
        vu = np.array([pr_dec[tid]["ln_bf_per_uni_vs_rk"] for tid, tr in tr_dec.items() if tr["period"] == p])
        decay_summary.append({
            "period_p": p,
            "repeats_97_over_p": round(97.0 / p, 2),
            "unpinned_slots": max(0, p - 11),
            "per_eng_vs_rk_mean_nats": round(float(np.mean(ve)), 3),
            "per_eng_beats_rk": f"{int(np.sum(ve > 0))}/{len(ve)}",
            "per_uni_vs_rk_mean_nats": round(float(np.mean(vu)), 3),
            "per_uni_beats_rk": f"{int(np.sum(vu > 0))}/{len(vu)}",
        })

    # 3. Interrupted / phase-reset periodic extension (breaks = 0, 1, 2, 4)
    tr_res = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth_reset.json").read_text(encoding="utf-8"))}
    pr_res = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "reset_predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    reset_summary = []
    for nb in [0, 1, 2, 4]:
        sub = [pr_res[tid] for tid, tr in tr_res.items() if tr["n_breaks"] == nb]
        # 5-way menu: [H_RK, H_PER_clean, H_PER_RESET_1break, H_AK, H_NULL]
        wins = {"H_RK": 0, "H_PER_clean": 0, "H_PER_RESET": 0, "H_AK": 0, "H_NULL": 0}
        rk_v, pc_v, pr_v = [], [], []
        for r in sub:
            vals = [
                r["ln_bf_rk_vs_null"],
                r["ln_bf_per_eng_vs_null"] if r["ln_bf_per_eng_vs_null"] is not None else -1e9,
                r["ln_bf_per_reset_vs_null"] if r["ln_bf_per_reset_vs_null"] is not None else -1e9,
                r["ln_bf_ak_vs_null"] if r["ln_bf_ak_vs_null"] is not None else -1e9,
                0.0,
            ]
            w = ["H_RK", "H_PER_clean", "H_PER_RESET", "H_AK", "H_NULL"][int(np.argmax(vals))]
            wins[w] += 1
            rk_v.append(vals[0])
            if vals[1] > -1e8:
                pc_v.append(vals[1])
            if vals[2] > -1e8:
                pr_v.append(vals[2])
        reset_summary.append({
            "n_breaks": nb,
            "n_trials": len(sub),
            "winner_counts_5way": wins,
            "mean_ln_bf_rk": round(float(np.mean(rk_v)), 3),
            "mean_ln_bf_per_reset_feasible": round(float(np.mean(pr_v)), 3) if pr_v else None,
            "per_reset_feasible": f"{len(pr_v)}/{len(sub)}",
        })

    # 4. Frozen single Real-K4 replay vs 30 matched K4 shuffles
    k4_raw = json.loads((RESULTS_DIR / "k4_4way_replay.json").read_text(encoding="utf-8"))
    kr = k4_raw["k4_replay"]
    shufs = k4_raw["k4_matched_shuffles_30"]

    def emp_p(val: float | None, arr: list[float | None]) -> float:
        v = -1e9 if val is None else val
        a = [-1e9 if x is None else x for x in arr]
        return round((sum(x >= v for x in a) + 1) / (len(a) + 1), 4)

    k4_ene = eval_ene([np.array(kr["ene_pred_bma4"])], ["EASTNORTHEAST"])
    k4_ene_str = "".join(chr(ord("A") + int(np.argmax(np.array(kr["ene_pred_bma4"])[j]))) for j in range(13))
    k4_summary = {
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "ln_bf_rk_vs_null_nats": kr["ln_bf_rk_vs_null"],
        "ln_bf_per_eng_vs_null_nats": kr["ln_bf_per_eng_vs_null"],
        "ln_bf_per_uni_vs_null_nats": kr["ln_bf_per_uni_vs_null"],
        "ln_bf_ak_vs_null_nats": kr["ln_bf_ak_vs_null"],
        "ln_bf_per_reset_1break_vs_null_nats": kr["ln_bf_per_reset_vs_null"],
        "emp_p_vs_30shuf": {
            "H_RK": emp_p(kr["ln_bf_rk_vs_null"], [s["ln_bf_rk_vs_null"] for s in shufs]),
            "H_PER_eng": emp_p(kr["ln_bf_per_eng_vs_null"], [s["ln_bf_per_eng_vs_null"] for s in shufs]),
            "H_PER_uni": emp_p(kr["ln_bf_per_uni_vs_null"], [s["ln_bf_per_uni_vs_null"] for s in shufs]),
            "H_AK": emp_p(kr["ln_bf_ak_vs_null"], [s["ln_bf_ak_vs_null"] for s in shufs]),
            "H_PER_RESET": emp_p(kr["ln_bf_per_reset_vs_null"], [s["ln_bf_per_reset_vs_null"] for s in shufs]),
        },
        "named_menu_posterior_4way_rk_per_ak_null": kr["posterior_4way_rk_per_ak_null"],
        "blinded_ene_bma4": {"predicted_str": k4_ene_str, **k4_ene},
    }

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_hashes_verified": True,
        "confusion_by_prior": confusion_by_prior,
        "period_identification": period_id,
        "blinded_ene_main": ene_main,
        "repeat_count_decay_curve": decay_summary,
        "interrupted_periodic_reset_extension": reset_summary,
        "frozen_real_k4_replay": k4_summary,
    }
    out = RESULTS_DIR / "periodic_control_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}")

    print("\n=== 4-WAY CONFUSION (equal prior, PER_eng) vs 2-WAY RK>0 ===")
    for cond, d in confusion_by_prior["equal_per_eng"].items():
        print(f"  {cond:16s}: 2way_RK>0={d['two_way_rk_gt0']:5s} | 4way={d['four_way_counts']}")
    print("\n=== PERIOD ID ===")
    print(json.dumps(period_id, indent=2))
    print("\n=== DECAY CURVE (p = 6..97) ===")
    for r in decay_summary:
        print(f"  p={r['period_p']:2d} (rep={r['repeats_97_over_p']:5.2f}, unpin={r['unpinned_slots']:2d}): PER_eng-RK={r['per_eng_vs_rk_mean_nats']:+7.3f} ({r['per_eng_beats_rk']}) | PER_uni-RK={r['per_uni_vs_rk_mean_nats']:+7.3f} ({r['per_uni_beats_rk']})")
    print("\n=== INTERRUPTED / PHASE-RESET PERIODIC (breaks = 0,1,2,4) ===")
    for r in reset_summary:
        print(f"  breaks={r['n_breaks']}: 5way={r['winner_counts_5way']} | mean_RK={r['mean_ln_bf_rk']} | mean_RESET={r['mean_ln_bf_per_reset_feasible']}")
    print("\n=== FROZEN REAL K4 REPLAY ===")
    print(json.dumps(k4_summary, indent=2))


if __name__ == "__main__":
    main()
