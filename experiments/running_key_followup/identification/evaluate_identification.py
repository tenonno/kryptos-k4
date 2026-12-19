"""Unblinding evaluator for experiments/running_key_followup/identification/.

Verifies all frozen SHA-256 hashes before touching truth.json.
Computes:
  1. Work-cluster-bootstrapped (24 independent unseen-author work-pairs) model
     discrimination: External RK vs PT-Autokey (by primer length L in {8,11,13,16,19}),
     External RK vs Null Shuffle, and PT-Autokey vs Null Shuffle.
  2. Full-97-char vs BC-11-only ablation proving full ciphertext coupling drives
     discrimination even when direct crib-to-crib lag overlap is zero (L=13,16,19).
  3. Blinded ENE (21..33, 13 letters) prediction metrics (Top-1, Top-5, log-loss bits/char,
     Brier score, ECE calibration) — evaluated strictly in the evaluator!
  4. Frozen single real-K4 replay evaluation (labeled as replay against public positions).

Writes results/identification_summary.json. Max threads: 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ID_DIR = Path(__file__).resolve().parent
DATASET_DIR = ID_DIR / "dataset"
RESULTS_DIR = ID_DIR / "results"
PRIMER_LENGTHS_EVAL = [8, 11, 13, 16, 19]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def cluster_boot_auc(pos_cl: list[list[float]], neg_cl: list[list[float]], n_boot: int = 4000, seed: int = 0x1DE0B007) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_c = len(pos_cl)
    pos_all = np.array([x for cl in pos_cl for x in cl], dtype=np.float64)
    neg_all = np.array([x for cl in neg_cl for x in cl], dtype=np.float64)
    point = roc_auc(pos_all, neg_all)

    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n_c, size=n_c)
        pb = np.array([x for i in idxs for x in pos_cl[i]], dtype=np.float64)
        nb = np.array([x for i in idxs for x in neg_cl[i]], dtype=np.float64)
        boots[b] = roc_auc(pb, nb)

    cl_p = np.array([np.mean(cl) for cl in pos_cl])
    cl_n = np.array([np.mean(cl) for cl in neg_cl])
    wins = int(np.sum(cl_p > cl_n))
    try:
        _, pval = wilcoxon(cl_p, cl_n, alternative="greater")
    except ValueError:
        pval = 1.0

    # Bayes-optimal BF > 0 accuracy (when score is log BF)
    pos_gt0 = int(np.sum(pos_all > 0))
    neg_lt0 = int(np.sum(neg_all < 0))
    return {
        "auc": round(point, 4),
        "cluster_boot_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "cluster_paired_wins": f"{wins}/{n_c}",
        "cluster_wilcoxon_p": float(f"{pval:.3e}"),
        "pos_mean": round(float(np.mean(pos_all)), 3),
        "neg_mean": round(float(np.mean(neg_all)), 3),
        "pos_bf_gt0": f"{pos_gt0}/{len(pos_all)}",
        "neg_bf_lt0": f"{neg_lt0}/{len(neg_all)}",
    }


def eval_ene_predictions(probs_list: list[np.ndarray], true_ene_list: list[str], cluster_ids: list[int], n_clusters: int = 24) -> dict[str, Any]:
    """Evaluate blinded ENE (13-letter) predicted probability distributions."""
    top1_hits = 0
    top5_hits = 0
    total_chars = 0
    log_losses: list[float] = []
    briers: list[float] = []
    confs: list[float] = []
    corrects: list[float] = []
    cl_top1: list[list[float]] = [[] for _ in range(n_clusters)]

    eps = 1e-12
    for probs, ene, cid in zip(probs_list, true_ene_list, cluster_ids):
        assert probs.shape == (13, 26)
        trial_hits = 0
        for pos in range(13):
            y = ord(ene[pos]) - ord("A")
            p_vec = probs[pos]
            p_y = max(float(p_vec[y]), eps)
            log_losses.append(-math.log2(p_y))
            # Multi-class Brier: sum_a (p_a - 1{a==y})^2
            onehot = np.zeros(26, dtype=np.float64)
            onehot[y] = 1.0
            briers.append(float(np.sum((p_vec - onehot) ** 2)))

            pred_top1 = int(np.argmax(p_vec))
            top5 = np.argsort(p_vec)[-5:]
            hit1 = int(pred_top1 == y)
            top1_hits += hit1
            trial_hits += hit1
            top5_hits += int(y in top5)
            total_chars += 1
            confs.append(float(p_vec[pred_top1]))
            corrects.append(float(hit1))
        cl_top1[cid].append(trial_hits / 13.0)

    # Cluster bootstrap 95% CI on Top-1 accuracy
    rng = np.random.default_rng(0xCA11B247)
    cl_means = np.array([np.mean(c) for c in cl_top1 if c])
    boots = [float(np.mean(cl_means[rng.integers(0, len(cl_means), size=len(cl_means))])) for _ in range(4000)]

    # 10-bin ECE on top-1 confidence
    confs_arr = np.array(confs)
    corr_arr = np.array(corrects)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b_i in range(10):
        lo, hi = bins[b_i], bins[b_i + 1]
        mask = (confs_arr >= lo) & (confs_arr <= hi if b_i == 9 else confs_arr < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(corr_arr[mask])) - float(np.mean(confs_arr[mask])))

    return {
        "total_ene_letters": total_chars,
        "top1_hits": f"{top1_hits}/{total_chars}",
        "top1_acc": round(top1_hits / total_chars, 4),
        "top1_cluster_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "top5_hits": f"{top5_hits}/{total_chars}",
        "top5_acc": round(top5_hits / total_chars, 4),
        "mean_log_loss_bits_per_char": round(float(np.mean(log_losses)), 4),
        "mean_brier_score": round(float(np.mean(briers)), 4),
        "top1_ece_10bin": round(ece, 4),
    }


def main() -> None:
    proto = json.loads((ID_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    assert sha256_file(DATASET_DIR / "public_bc_only.tsv") == proto["frozen_hashes_sha256"]["public_bc_only_tsv"]
    assert sha256_file(DATASET_DIR / "truth.json") == proto["frozen_hashes_sha256"]["truth_json"]
    assert sha256_file(ID_DIR / "lm_bigram.npz") == proto["frozen_hashes_sha256"]["lm_bigram_npz"]

    truth_list = json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))
    truth_by_id = {t["trial_id"]: t for t in truth_list}
    preds_by_id = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    assert set(preds_by_id.keys()) == set(truth_by_id.keys())
    n_clusters = proto["design"]["independent_unseen_work_clusters"]

    def extract_cl(cond: str, fn) -> list[list[float]]:
        b: list[list[float]] = [[] for _ in range(n_clusters)]
        for tid, tr in truth_by_id.items():
            if tr["condition"] == cond:
                b[tr["work_cluster_id"]].append(fn(preds_by_id[tid], tr))
        return b

    # 1. Model Discrimination: PT-Autokey vs External RK (full 97-char vs BC-11-only ablation)
    rk_bf_eng = extract_cl("external_rk", lambda p, t: p["ak_english"]["bf_ak_vs_rk"])
    rk_bf_uni = extract_cl("external_rk", lambda p, t: p["ak_uniform"]["bf_ak_vs_rk"])
    rk_bc11 = extract_cl("external_rk", lambda p, t: p["bc11_only_bf_rk"])

    ak_vs_rk_by_L: dict[str, Any] = {}
    all_ak_bf_eng: list[list[float]] = [[] for _ in range(n_clusters)]
    for L in PRIMER_LENGTHS_EVAL:
        cond = f"pt_autokey_L{L}"
        ak_eng = extract_cl(cond, lambda p, t: p["ak_english"]["bf_ak_vs_rk"])
        ak_uni = extract_cl(cond, lambda p, t: p["ak_uniform"]["bf_ak_vs_rk"])
        ak_bc11 = extract_cl(cond, lambda p, t: p["bc11_only_bf_rk"])
        for c in range(n_clusters):
            all_ak_bf_eng[c].extend(ak_eng[c])

        # Exact primer length recovery rate
        l_hits = sum(
            int(preds_by_id[tid]["ak_english"]["best_ak_L"] == L)
            for tid, tr in truth_by_id.items() if tr["condition"] == cond
        )
        n_cond = sum(1 for tr in truth_list if tr["condition"] == cond)
        # Count how many ENE positions (21..33) are pinned by BC (63..73) mod L
        bc_mods = {pos % L for pos in range(63, 74)}
        ene_pinned = sum(1 for pos in range(21, 34) if (pos % L) in bc_mods)
        direct_overlaps = sum(1 for j in range(21, 34) if (j - L) in range(21, 34)) + sum(1 for j in range(63, 74) if (j - L) in range(63, 74))

        ak_vs_rk_by_L[f"L={L}"] = {
            "direct_crib_lag_overlaps": direct_overlaps,
            "ene_positions_pinned_by_bc_chainwise": f"{ene_pinned}/13",
            "full97_bf_ak_vs_rk_english_prior": cluster_boot_auc(ak_eng, rk_bf_eng),
            "full97_bf_ak_vs_rk_uniform_prior": cluster_boot_auc(ak_uni, rk_bf_uni),
            "ablation_bc11_only_rk_score_auc": cluster_boot_auc(ak_bc11, rk_bc11),
            "exact_primer_L_recovery": f"{l_hits}/{n_cond}",
        }

    pooled_ak_vs_rk = cluster_boot_auc(all_ak_bf_eng, rk_bf_eng)

    # Also RK vs Null Shuffle and AK vs Null Shuffle
    rk_vs_null = cluster_boot_auc(
        extract_cl("external_rk", lambda p, t: p["bf_rk_vs_null"]),
        extract_cl("null_shuffle", lambda p, t: p["bf_rk_vs_null"]),
    )
    ak_L13_vs_null = cluster_boot_auc(
        extract_cl("pt_autokey_L13", lambda p, t: p["ak_english"]["bf_ak_vs_null"]),
        extract_cl("null_shuffle", lambda p, t: p["ak_english"]["bf_ak_vs_null"]),
    )

    # 2. Blinded ENE Prediction & Calibration Metrics (Evaluator ONLY!)
    ene_eval_by_cond: dict[str, Any] = {}
    for cond in ["external_rk", "null_shuffle"] + [f"pt_autokey_L{L}" for L in PRIMER_LENGTHS_EVAL]:
        sub = [(preds_by_id[tid], tr) for tid, tr in truth_by_id.items() if tr["condition"] == cond]
        probs_bma = [np.array(p["ene_pred_bma"], dtype=np.float64) for p, _ in sub]
        probs_rk = [np.array(p["ene_pred_rk"], dtype=np.float64) for p, _ in sub]
        probs_ak = [np.array(p["ak_english"]["ene_pred_ak"], dtype=np.float64) for p, _ in sub]
        enes = [tr["ene_13"] for _, tr in sub]
        cids = [tr["work_cluster_id"] for _, tr in sub]
        ene_eval_by_cond[cond] = {
            "bma_model_averaged": eval_ene_predictions(probs_bma, enes, cids, n_clusters),
            "under_H_RK_only": eval_ene_predictions(probs_rk, enes, cids, n_clusters),
            "under_H_AK_only": eval_ene_predictions(probs_ak, enes, cids, n_clusters),
        }

    # 3. Frozen Single Real-K4 Replay Evaluation
    k4_raw = json.loads((RESULTS_DIR / "k4_replay_blind_pred.json").read_text(encoding="utf-8"))
    k4_rec = k4_raw["real_k4_replay"]
    true_k4_ene = "EASTNORTHEAST"

    def score_k4_ene(prob_mat: list[list[float]]) -> dict[str, Any]:
        arr = np.array(prob_mat, dtype=np.float64)
        pred_str = "".join(chr(ord("A") + int(np.argmax(arr[i]))) for i in range(13))
        top1 = sum(int(pred_str[i] == true_k4_ene[i]) for i in range(13))
        top5 = sum(int((ord(true_k4_ene[i]) - ord("A")) in np.argsort(arr[i])[-5:]) for i in range(13))
        ll = float(np.mean([-math.log2(max(float(arr[i, ord(true_k4_ene[i]) - ord("A")]), 1e-12)) for i in range(13)]))
        return {"predicted_top1_str": pred_str, "top1_hits": f"{top1}/13", "top5_hits": f"{top5}/13", "mean_log_loss_bits": round(ll, 4)}

    k4_eval = {
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "bf_rk_vs_null_nats": k4_rec["bf_rk_vs_null"],
        "bf_ak_english_vs_null_nats": k4_rec["ak_english"]["bf_ak_vs_null"],
        "bf_ak_english_vs_rk_nats": k4_rec["ak_english"]["bf_ak_vs_rk"],
        "bf_ak_uniform_vs_null_nats": k4_rec["ak_uniform"]["bf_ak_vs_null"],
        "best_rk_config": k4_rec["best_rk_config"],
        "best_ak_english_config_and_L": [k4_rec["ak_english"]["best_ak_config"], k4_rec["ak_english"]["best_ak_L"]],
        "model_posterior_rk_ak_null": k4_rec["model_posterior_rk_ak_null"],
        "blinded_ene_replay_bma": score_k4_ene(k4_rec["ene_pred_bma"]),
        "blinded_ene_replay_H_RK": score_k4_ene(k4_rec["ene_pred_rk"]),
        "blinded_ene_replay_H_AK": score_k4_ene(k4_rec["ak_english"]["ene_pred_ak"]),
    }

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_hashes_verified": True,
        "independent_unseen_work_clusters": n_clusters,
        "total_trials": len(truth_list),
        "model_discrimination_ak_vs_rk_by_primer_L": ak_vs_rk_by_L,
        "model_discrimination_ak_vs_rk_pooled": pooled_ak_vs_rk,
        "model_discrimination_rk_vs_null": rk_vs_null,
        "model_discrimination_ak_L13_vs_null": ak_L13_vs_null,
        "blinded_ene_predictions_by_condition": ene_eval_by_cond,
        "frozen_real_k4_replay": k4_eval,
    }

    out_path = RESULTS_DIR / "identification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")

    print("\n=== MODEL DISCRIMINATION: PT-AUTOKEY vs EXTERNAL RK (Full 97-char vs BC-11-only) ===")
    for L_key, d in ak_vs_rk_by_L.items():
        f97 = d["full97_bf_ak_vs_rk_english_prior"]
        ab = d["ablation_bc11_only_rk_score_auc"]
        print(
            f"  {L_key:4s} (direct_ov={d['direct_crib_lag_overlaps']:2d}, ENE_pin={d['ene_positions_pinned_by_bc_chainwise']:5s}): "
            f"Full97 AUC={f97['auc']:.4f} CI={f97['cluster_boot_95ci']} (AK>0:{f97['pos_bf_gt0']}, RK<0:{f97['neg_bf_lt0']}) | "
            f"BC11-only AUC={ab['auc']:.4f} | L-rec={d['exact_primer_L_recovery']}"
        )
    print(f"  RK vs NULL_SHUFFLE: AUC={rk_vs_null['auc']:.4f} CI={rk_vs_null['cluster_boot_95ci']} (RK>0:{rk_vs_null['pos_bf_gt0']}, Null<0:{rk_vs_null['neg_bf_lt0']})")

    print("\n=== BLINDED ENE (13-letter) PREDICTIONS (BMA) ===")
    for cond, d in ene_eval_by_cond.items():
        b = d["bma_model_averaged"]
        print(f"  {cond:16s}: Top1={b['top1_acc']*100:5.1f}% ({b['top1_hits']}) Top5={b['top5_acc']*100:5.1f}% LogLoss={b['mean_log_loss_bits_per_char']:.3f} b/c ECE={b['top1_ece_10bin']:.4f}")

    print("\n=== FROZEN SINGLE REAL-K4 REPLAY (BC-only input) ===")
    print(json.dumps(k4_eval, indent=2))


if __name__ == "__main__":
    main()
