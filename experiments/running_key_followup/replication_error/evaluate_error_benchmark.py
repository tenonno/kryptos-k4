"""Unblinding evaluator for experiments/running_key_followup/replication_error/.

Verifies all frozen SHA-256 hashes before touching truth_sub.json / truth_del.json.
Computes work-cluster-bootstrapped (24 unseen work-clusters) metrics for:
  1. Primary E1_ct_sub family: error-recovery power, clean-vs-1sub confounding,
     exact error-location accuracy & ECE calibration, blinded ENE forecasts & calibration.
  2. Secondary E1_ct_del_98to97 family: 98->97 deletion power, RK vs AK discrimination,
     and exact deletion-location recovery & calibration.
  3. Frozen single Real-K4 error-tolerant replay calibrated against 20 matched
     whole-pipeline K4 shuffles.

Writes results/error_benchmark_summary.json. Max threads: 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPL_DIR = Path(__file__).resolve().parent
ID_DIR = REPL_DIR.parent / "identification"
DATASET_DIR = REPL_DIR / "dataset"
RESULTS_DIR = REPL_DIR / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def cluster_boot_auc_1per_cluster(pos: np.ndarray, neg: np.ndarray, n_boot: int = 4000, seed: int = 0xE22B007) -> dict[str, Any]:
    """Each entry is 1 independent unseen work-cluster (n = 24)."""
    rng = np.random.default_rng(seed)
    n = len(pos)
    point = roc_auc(pos, neg)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n, size=n)
        boots[b] = roc_auc(pos[idxs], neg[idxs])
    return {
        "auc": round(point, 4),
        "cluster_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "pos_mean": round(float(np.mean(pos[np.isfinite(pos)])) if np.any(np.isfinite(pos)) else -999.0, 3),
        "neg_mean": round(float(np.mean(neg[np.isfinite(neg)])) if np.any(np.isfinite(neg)) else -999.0, 3),
        "pos_finite": f"{int(np.sum(np.isfinite(pos)))}/{n}",
    }


def ece_10bin(confs: np.ndarray, corrects: np.ndarray) -> float:
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == 9 else confs < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(corrects[mask])) - float(np.mean(confs[mask])))
    return round(ece, 4)


def eval_loc_recovery(loc_posts: list[np.ndarray], true_idx: list[int]) -> dict[str, Any]:
    n = len(true_idx)
    top1, top5 = 0, 0
    true_ps, confs, corrs = [], [], []
    for lp, y in zip(loc_posts, true_idx):
        pred = int(np.argmax(lp))
        hit1 = int(pred == y)
        top1 += hit1
        top5 += int(y in np.argsort(lp)[-5:])
        true_ps.append(float(lp[y]))
        confs.append(float(lp[pred]))
        corrs.append(float(hit1))
    return {
        "top1_hits": f"{top1}/{n}",
        "top1_acc": round(top1 / n, 4),
        "top5_hits": f"{top5}/{n}",
        "top5_acc": round(top5 / n, 4),
        "mean_true_loc_prob": round(float(np.mean(true_ps)), 4),
        "top1_ece_10bin": ece_10bin(np.array(confs), np.array(corrs)),
    }


def eval_ene(prob_mats: list[np.ndarray], true_enes: list[str]) -> dict[str, Any]:
    top1, top5, total = 0, 0, 0
    lls, briers, confs, corrs = [], [], [], []
    for pm, ene in zip(prob_mats, true_enes):
        for j in range(13):
            y = ord(ene[j]) - ord("A")
            pv = pm[j]
            p_y = max(float(pv[y]), 1e-12)
            lls.append(-math.log2(p_y))
            oh = np.zeros(26)
            oh[y] = 1.0
            briers.append(float(np.sum((pv - oh) ** 2)))
            pred = int(np.argmax(pv))
            h1 = int(pred == y)
            top1 += h1
            top5 += int(y in np.argsort(pv)[-5:])
            total += 1
            confs.append(float(pv[pred]))
            corrs.append(float(h1))
    return {
        "top1_hits": f"{top1}/{total}",
        "top1_acc": round(top1 / total, 4),
        "top5_hits": f"{top5}/{total}",
        "top5_acc": round(top5 / total, 4),
        "mean_log_loss_bits": round(float(np.mean(lls)), 4),
        "mean_brier": round(float(np.mean(briers)), 4),
        "top1_ece_10bin": ece_10bin(np.array(confs), np.array(corrs)),
    }


def main() -> None:
    proto = json.loads((REPL_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    fh = proto["frozen_hashes_sha256"]
    assert sha256_file(DATASET_DIR / "public_sub_bc_only.tsv") == fh["public_sub_bc_only_tsv"]
    assert sha256_file(DATASET_DIR / "truth_sub.json") == fh["truth_sub_json"]
    assert sha256_file(DATASET_DIR / "public_del_bc_only.tsv") == fh["public_del_bc_only_tsv"]
    assert sha256_file(DATASET_DIR / "truth_del.json") == fh["truth_del_json"]
    assert sha256_file(ID_DIR / "lm_bigram.npz") == fh["lm_bigram_npz"]

    # --- 1. Primary E1_ct_sub evaluation ---
    sub_truth = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth_sub.json").read_text(encoding="utf-8"))}
    sub_preds = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "sub_predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    assert set(sub_preds.keys()) == set(sub_truth.keys())

    def get_sub_vec(cond: str, key: str) -> np.ndarray:
        rows = sorted([(tr["work_cluster_id"], sub_preds[tid][key]) for tid, tr in sub_truth.items() if tr["condition"] == cond])
        return np.array([-1e9 if v is None else float(v) for _, v in rows], dtype=np.float64)

    sub_disc = {
        "ak_1sub_in_bc_vs_null_using_CLEAN_model": cluster_boot_auc_1per_cluster(get_sub_vec("ak_1sub_in_bc", "ln_bf_ak_clean_vs_null"), get_sub_vec("null_shuffle", "ln_bf_ak_clean_vs_null")),
        "ak_1sub_in_bc_vs_null_using_1SUB_model": cluster_boot_auc_1per_cluster(get_sub_vec("ak_1sub_in_bc", "ln_bf_ak_1sub_vs_null"), get_sub_vec("null_shuffle", "ln_bf_ak_1sub_vs_null")),
        "ak_1sub_outside_bc_vs_null_using_CLEAN_model": cluster_boot_auc_1per_cluster(get_sub_vec("ak_1sub_outside_bc", "ln_bf_ak_clean_vs_null"), get_sub_vec("null_shuffle", "ln_bf_ak_clean_vs_null")),
        "ak_1sub_outside_bc_vs_null_using_1SUB_model": cluster_boot_auc_1per_cluster(get_sub_vec("ak_1sub_outside_bc", "ln_bf_ak_1sub_vs_null"), get_sub_vec("null_shuffle", "ln_bf_ak_1sub_vs_null")),
        "rk_1sub_vs_null_using_CLEAN_model": cluster_boot_auc_1per_cluster(get_sub_vec("rk_1sub", "ln_bf_rk_clean_vs_null"), get_sub_vec("null_shuffle", "ln_bf_rk_clean_vs_null")),
        "rk_1sub_vs_null_using_1SUB_model": cluster_boot_auc_1per_cluster(get_sub_vec("rk_1sub", "ln_bf_rk_1sub_vs_null"), get_sub_vec("null_shuffle", "ln_bf_rk_1sub_vs_null")),
        "ak_1sub_in_bc_vs_rk_1sub_using_1SUB_BF": cluster_boot_auc_1per_cluster(get_sub_vec("ak_1sub_in_bc", "ln_bf_ak_1sub_vs_rk_1sub"), get_sub_vec("rk_1sub", "ln_bf_ak_1sub_vs_rk_1sub")),
        "ak_1sub_outside_bc_vs_rk_1sub_using_1SUB_BF": cluster_boot_auc_1per_cluster(get_sub_vec("ak_1sub_outside_bc", "ln_bf_ak_1sub_vs_rk_1sub"), get_sub_vec("rk_1sub", "ln_bf_ak_1sub_vs_rk_1sub")),
    }

    # Clean-vs-1sub model confounding / error-detection rates
    confounding = {}
    for cond in ("rk_clean", "rk_1sub", "ak_clean", "ak_1sub_in_bc", "ak_1sub_outside_bc", "null_shuffle"):
        sub_items = [(sub_preds[tid], tr) for tid, tr in sub_truth.items() if tr["condition"] == cond]
        p5 = np.array([p["posterior_5model_rkC_rkS_akC_akS_null"] for p, _ in sub_items])
        winners = np.argmax(p5, axis=1)
        labels = ["RK_clean", "RK_1sub", "AK_clean", "AK_1sub", "NULL"]
        win_counts = {labels[i]: int(np.sum(winners == i)) for i in range(5)}
        confounding[cond] = {
            "n": len(sub_items),
            "winner_counts_5model": win_counts,
            "mean_posterior_5model": {labels[i]: round(float(np.mean(p5[:, i])), 4) for i in range(5)},
        }

    # Exact error-location recovery & calibration
    loc_eval = {}
    for cond, lkey in [("rk_1sub", "loc_post_rk_1sub"), ("ak_1sub_in_bc", "loc_post_ak_1sub"), ("ak_1sub_outside_bc", "loc_post_ak_1sub")]:
        items = [(np.array(sub_preds[tid][lkey]), int(tr["error_pos"])) for tid, tr in sub_truth.items() if tr["condition"] == cond]
        loc_eval[cond] = eval_loc_recovery([x[0] for x in items], [x[1] for x in items])

    # Blinded ENE evaluation across all 6 conditions
    ene_eval = {}
    for cond in ("rk_clean", "rk_1sub", "ak_clean", "ak_1sub_in_bc", "ak_1sub_outside_bc", "null_shuffle"):
        items = [(np.array(sub_preds[tid]["ene_pred_bma5"]), tr["ene_13"]) for tid, tr in sub_truth.items() if tr["condition"] == cond]
        ene_eval[cond] = eval_ene([x[0] for x in items], [x[1] for x in items])

    # --- 2. Secondary E1_ct_del_98to97 evaluation ---
    del_truth = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth_del.json").read_text(encoding="utf-8"))}
    del_preds = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "del_predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    assert set(del_preds.keys()) == set(del_truth.keys())
    d_valid = list(range(0, 64)) + list(range(74, 98))
    d_to_idx = {d: i for i, d in enumerate(d_valid)}

    def get_del_vec(cond: str, key: str) -> np.ndarray:
        rows = sorted([(tr["work_cluster_id"], del_preds[tid][key]) for tid, tr in del_truth.items() if tr["condition"] == cond])
        return np.array([-1e9 if v is None else float(v) for _, v in rows], dtype=np.float64)

    del_disc = {
        "rk_1del_vs_null_using_CLEAN_model": cluster_boot_auc_1per_cluster(get_del_vec("rk_1del_98to97", "ln_bf_rk_clean_vs_null"), get_del_vec("null_shuffle_del", "ln_bf_rk_clean_vs_null")),
        "rk_1del_vs_null_using_1DEL_model": cluster_boot_auc_1per_cluster(get_del_vec("rk_1del_98to97", "ln_bf_rk_1del_vs_null"), get_del_vec("null_shuffle_del", "ln_bf_rk_1del_vs_null")),
        "ak_1del_vs_null_using_1DEL_model": cluster_boot_auc_1per_cluster(get_del_vec("ak_1del_98to97", "ln_bf_ak_1del_vs_null"), get_del_vec("null_shuffle_del", "ln_bf_ak_1del_vs_null")),
        "ak_1del_vs_rk_1del_using_1DEL_BF": cluster_boot_auc_1per_cluster(get_del_vec("ak_1del_98to97", "ln_bf_ak_1del_vs_rk_1del"), get_del_vec("rk_1del_98to97", "ln_bf_ak_1del_vs_rk_1del")),
    }
    del_loc = {
        "rk_1del_98to97": eval_loc_recovery(
            [np.array(del_preds[tid]["del_loc_post_rk"]) for tid, tr in del_truth.items() if tr["condition"] == "rk_1del_98to97"],
            [d_to_idx[int(tr["del_pos"])] for tid, tr in del_truth.items() if tr["condition"] == "rk_1del_98to97"],
        ),
        "ak_1del_98to97": eval_loc_recovery(
            [np.array(del_preds[tid]["del_loc_post_ak"]) for tid, tr in del_truth.items() if tr["condition"] == "ak_1del_98to97"],
            [d_to_idx[int(tr["del_pos"])] for tid, tr in del_truth.items() if tr["condition"] == "ak_1del_98to97"],
        ),
    }

    # --- 3. Frozen Real-K4 Replay vs 20 Matched Whole-Pipeline K4 Shuffles ---
    k4_raw = json.loads((RESULTS_DIR / "k4_error_replay.json").read_text(encoding="utf-8"))
    ks = k4_raw["k4_sub_replay"]
    kd = k4_raw["k4_del_replay"]
    shufs = k4_raw["k4_matched_shuffles_20"]

    def emp_p(val: float, null_vals: list[float]) -> float:
        return round((sum(x >= val for x in null_vals) + 1) / (len(null_vals) + 1), 4)

    shuf_rk_s = [s["ln_bf_rk_1sub_vs_null"] for s in shufs]
    shuf_ak_s = [s["ln_bf_ak_1sub_vs_null"] for s in shufs]
    k4_ene_eval = eval_ene([np.array(ks["ene_pred_bma5"])], ["EASTNORTHEAST"])
    k4_ene_pred_str = "".join(chr(ord("A") + int(np.argmax(np.array(ks["ene_pred_bma5"])[j]))) for j in range(13))

    k4_summary = {
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "ln_bf_rk_clean_vs_null_nats": ks["ln_bf_rk_clean_vs_null"],
        "ln_bf_rk_1sub_vs_null_nats": ks["ln_bf_rk_1sub_vs_null"],
        "ln_bf_ak_clean_vs_null_nats": ks["ln_bf_ak_clean_vs_null"],
        "ln_bf_ak_1sub_vs_null_nats": ks["ln_bf_ak_1sub_vs_null"],
        "ln_bf_rk_1del_98to97_vs_null_nats": kd["ln_bf_rk_1del_vs_null"],
        "ln_bf_ak_1del_98to97_vs_null_nats": kd["ln_bf_ak_1del_vs_null"],
        "posterior_5model_rkC_rkS_akC_akS_null": ks["posterior_5model_rkC_rkS_akC_akS_null"],
        "vs_20_matched_k4_shuffles": {
            "rk_1sub_null_mean": round(float(np.mean(shuf_rk_s)), 3),
            "rk_1sub_emp_p": emp_p(ks["ln_bf_rk_1sub_vs_null"], shuf_rk_s),
            "ak_1sub_null_mean": round(float(np.mean(shuf_ak_s)), 3),
            "ak_1sub_emp_p": emp_p(ks["ln_bf_ak_1sub_vs_null"], shuf_ak_s),
        },
        "blinded_ene_bma5": {"predicted_str": k4_ene_pred_str, **k4_ene_eval},
    }

    payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_hashes_verified": True,
        "primary_E1_ct_sub": {
            "discrimination": sub_disc,
            "model_confounding_5model": confounding,
            "error_location_recovery": loc_eval,
            "blinded_ene_forecasts": ene_eval,
        },
        "secondary_E1_ct_del_98to97": {
            "discrimination": del_disc,
            "deletion_location_recovery": del_loc,
        },
        "frozen_real_k4_replay": k4_summary,
    }
    out_path = RESULTS_DIR / "error_benchmark_summary.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== PRIMARY E1_ct_sub DISCRIMINATION ===")
    for k, v in sub_disc.items():
        print(f"  {k:46s}: AUC={v['auc']:.4f} CI={v['cluster_95ci']} pos_mean={v['pos_mean']} neg_mean={v['neg_mean']}")
    print("\n=== 5-MODEL CONFOUNDING (Winner counts / 24) ===")
    for k, v in confounding.items():
        print(f"  {k:18s}: {v['winner_counts_5model']}")
    print("\n=== ERROR LOCATION RECOVERY ===")
    for k, v in loc_eval.items():
        print(f"  {k:18s}: Top1={v['top1_hits']} ({v['top1_acc']*100:.1f}%) Top5={v['top5_hits']} ECE={v['top1_ece_10bin']}")
    print("\n=== BLINDED ENE (BMA5) ===")
    for k, v in ene_eval.items():
        print(f"  {k:18s}: Top1={v['top1_acc']*100:5.1f}% ({v['top1_hits']}) LogLoss={v['mean_log_loss_bits']:.3f} b/c ECE={v['top1_ece_10bin']}")
    print("\n=== SECONDARY E1_ct_del_98to97 ===")
    for k, v in del_disc.items():
        print(f"  {k:46s}: AUC={v['auc']:.4f} CI={v['cluster_95ci']}")
    for k, v in del_loc.items():
        print(f"  DEL LOC {k:14s}: Top1={v['top1_hits']} Top5={v['top5_hits']} ECE={v['top1_ece_10bin']}")
    print("\n=== FROZEN K4 REPLAY ===")
    print(json.dumps(k4_summary, indent=2))


if __name__ == "__main__":
    main()
