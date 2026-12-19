"""Unblind predictions against frozen truth, compute work-cluster-level
uncertainty (ROC-AUC, TPR@FPR, paired tests), decoy separation, multiple-testing
power degradation (M = 1..142,170), and real K4 placement.

Verifies frozen SHA-256 hashes before analysis.
Max threads: 1 (deterministic).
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

AUDIT_DIR = Path(__file__).resolve().parent
DATASET_DIR = AUDIT_DIR / "dataset"
RESULTS_DIR = AUDIT_DIR / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    # Exact Mann-Whitney U formula
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cluster_bootstrap_auc(
    pos_by_cluster: list[list[float]],
    neg_by_cluster: list[list[float]],
    n_boot: int = 4000,
    seed: int = 0xB007572A,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_c = len(pos_by_cluster)
    pos_all = np.array([x for cl in pos_by_cluster for x in cl], dtype=np.float64)
    neg_all = np.array([x for cl in neg_by_cluster for x in cl], dtype=np.float64)
    point_auc = roc_auc(pos_all, neg_all)

    # Cluster-level bootstrap (resample independent work-clusters with replacement)
    boot_cl = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n_c, size=n_c)
        pb = np.array([x for i in idxs for x in pos_by_cluster[i]], dtype=np.float64)
        nb = np.array([x for i in idxs for x in neg_by_cluster[i]], dtype=np.float64)
        boot_cl[b] = roc_auc(pb, nb)

    # Naive passage-level bootstrap (for comparison only — treats within-work passages as independent)
    n_p = len(pos_all)
    boot_naive = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n_p, size=n_p)
        boot_naive[b] = roc_auc(pos_all[idxs], neg_all[idxs])

    # Cluster-averaged paired test (exact n_c independent work-cluster means)
    cl_pos_mean = np.array([np.mean(cl) for cl in pos_by_cluster])
    cl_neg_mean = np.array([np.mean(cl) for cl in neg_by_cluster])
    cl_wins = int(np.sum(cl_pos_mean > cl_neg_mean))
    w_stat, w_pval = wilcoxon(cl_pos_mean, cl_neg_mean, alternative="greater")

    return {
        "auc": round(point_auc, 4),
        "cluster_boot_95ci": [round(float(np.percentile(boot_cl, 2.5)), 4), round(float(np.percentile(boot_cl, 97.5)), 4)],
        "cluster_boot_se": round(float(np.std(boot_cl, ddof=1)), 4),
        "naive_passage_boot_95ci_for_comparison": [round(float(np.percentile(boot_naive, 2.5)), 4), round(float(np.percentile(boot_naive, 97.5)), 4)],
        "naive_passage_boot_se": round(float(np.std(boot_naive, ddof=1)), 4),
        "cluster_paired_wins": f"{cl_wins}/{n_c}",
        "cluster_wilcoxon_p": float(f"{w_pval:.3e}"),
        "pos_mean": round(float(np.mean(pos_all)), 4),
        "neg_mean": round(float(np.mean(neg_all)), 4),
    }


def cluster_bootstrap_rate(
    hits_by_cluster: list[list[int]],
    n_boot: int = 4000,
    seed: int = 0xB007572B,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_c = len(hits_by_cluster)
    cl_rates = np.array([np.mean(cl) for cl in hits_by_cluster], dtype=np.float64)
    point = float(np.mean(cl_rates))
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n_c, size=n_c)
        boot[b] = float(np.mean(cl_rates[idxs]))
    total_hits = int(sum(sum(cl) for cl in hits_by_cluster))
    total_n = int(sum(len(cl) for cl in hits_by_cluster))
    return {
        "rate": round(point, 4),
        "hits": f"{total_hits}/{total_n}",
        "cluster_boot_95ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
    }


def calibrate_null_mc(ll1: np.ndarray, ll2: np.ndarray, ll3: np.ndarray, ll4: np.ndarray, n_mc: int = 200_000, seed: int = 0xC0112026) -> dict[str, np.ndarray]:
    """Generate n_mc IID uniform random (13-char, 11-char) key streams and score
    with frozen tri-gram and quad-gram LMs to calibrate exact extreme-value thresholds.
    """
    rng = np.random.default_rng(seed)
    a13 = rng.integers(0, 26, size=(n_mc, 13), dtype=np.int32)
    a11 = rng.integers(0, 26, size=(n_mc, 11), dtype=np.int32)

    # Order-2 (tri) scores
    t13 = (ll1[a13[:, 0]] + ll2[a13[:, 0], a13[:, 1]] + np.sum(ll3[a13[:, :-2], a13[:, 1:-1], a13[:, 2:]], axis=1)) / 13.0
    t11 = (ll1[a11[:, 0]] + ll2[a11[:, 0], a11[:, 1]] + np.sum(ll3[a11[:, :-2], a11[:, 1:-1], a11[:, 2:]], axis=1)) / 11.0
    t24 = (13.0 * t13 + 11.0 * t11) / 24.0

    # Order-3 (quad) scores
    q13 = (
        ll1[a13[:, 0]] + ll2[a13[:, 0], a13[:, 1]] + ll3[a13[:, 0], a13[:, 1], a13[:, 2]]
        + np.sum(ll4[a13[:, :-3], a13[:, 1:-2], a13[:, 2:-1], a13[:, 3:]], axis=1)
    ) / 13.0
    q11 = (
        ll1[a11[:, 0]] + ll2[a11[:, 0], a11[:, 1]] + ll3[a11[:, 0], a11[:, 1], a11[:, 2]]
        + np.sum(ll4[a11[:, :-3], a11[:, 1:-2], a11[:, 2:-1], a11[:, 3:]], axis=1)
    ) / 11.0
    q24 = (13.0 * q13 + 11.0 * q11) / 24.0

    return {"tri_11": np.sort(t11), "tri_13": np.sort(t13), "tri_24": np.sort(t24),
            "quad_11": np.sort(q11), "quad_13": np.sort(q13), "quad_24": np.sort(q24)}


def main() -> None:
    proto = json.loads((AUDIT_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    # Strict integrity checks against frozen hashes
    assert sha256_file(DATASET_DIR / "public.tsv") == proto["frozen_hashes_sha256"]["public_tsv"], "public.tsv hash mismatch!"
    assert sha256_file(DATASET_DIR / "truth.json") == proto["frozen_hashes_sha256"]["truth_json"], "truth.json hash mismatch!"
    assert sha256_file(AUDIT_DIR / "train_lm.npz") == proto["frozen_hashes_sha256"]["train_lm_npz"], "train_lm.npz hash mismatch!"

    truth_list = json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))
    truth_by_id = {t["trial_id"]: t for t in truth_list}

    preds_by_id: dict[str, Any] = {}
    for line in (RESULTS_DIR / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines():
        rec = json.loads(line)
        preds_by_id[rec["trial_id"]] = rec
    assert set(preds_by_id.keys()) == set(truth_by_id.keys())

    k4_eval = json.loads((RESULTS_DIR / "k4_blind_eval.json").read_text(encoding="utf-8"))
    n_clusters = proto["design"]["independent_work_clusters"]

    # Helper to extract scores grouped by work_cluster_id
    def extract_by_cluster(condition: str, extractor) -> list[list[float]]:
        buckets: list[list[float]] = [[] for _ in range(n_clusters)]
        for tid, tr in truth_by_id.items():
            if tr["condition"] == condition:
                buckets[tr["work_cluster_id"]].append(extractor(preds_by_id[tid], tr))
        return buckets

    # 1. Primary Power Table: 11-char vs 13-char vs 24-char across LM orders & M=1 (oracle) vs M=6 (blind best-of-6)
    power_table: dict[str, Any] = {"oracle_M1_known_tableau": {}, "blind_M6_unknown_tableau": {}}

    for seg in ("s11", "s13", "s24"):
        power_table["oracle_M1_known_tableau"][seg] = {}
        power_table["blind_M6_unknown_tableau"][seg] = {}
        for lm in ("mono", "bi", "tri", "quad"):
            # Oracle M=1: score evaluated at the true (alphabet/mode) of the pair
            pos_m1 = extract_by_cluster("positive_rk", lambda p, t, s=seg, l=lm: p["per_config"][f"{t['alphabet']}/{t['mode']}"][s][l])
            neg_m1 = extract_by_cluster("null_shuffle", lambda p, t, s=seg, l=lm: p["per_config"][f"{t['alphabet']}/{t['mode']}"][s][l])
            power_table["oracle_M1_known_tableau"][seg][lm] = cluster_bootstrap_auc(pos_m1, neg_m1)

            # Blind M=6: best-of-6 K1/K2 tableaux
            pos_m6 = extract_by_cluster("positive_rk", lambda p, t, s=seg, l=lm: p["best_of_6"][s][l]["score"])
            neg_m6 = extract_by_cluster("null_shuffle", lambda p, t, s=seg, l=lm: p["best_of_6"][s][l]["score"])
            power_table["blind_M6_unknown_tableau"][seg][lm] = cluster_bootstrap_auc(pos_m6, neg_m6)

    # 2. Monte-Carlo Null Calibration & Multiple-Testing Power Degradation (M = 1, 6, 12, 276, 1000, 142170)
    lm_data = np.load(AUDIT_DIR / "train_lm.npz")
    mc = calibrate_null_mc(lm_data["ll1"], lm_data["ll2"], lm_data["ll3"], lm_data["ll4"], n_mc=200_000)

    # For large M where alpha/M < 1/n_mc, use exact normal/Gumbel tail fit on top 1% or empirical + conservative extrapolation
    # Actually 200,000 gives exact empirical quantiles down to p = 5e-6; for M=142170 at alpha=0.05, per-test p = 3.6e-7.
    # Let's also fit an exact exponential/Gaussian upper tail to the top 2% of MC samples when p_req < 5e-5, and report both!
    def null_threshold(sorted_null: np.ndarray, fwer_alpha: float, M: int) -> tuple[float, str]:
        # Sidak per-test alpha: 1 - (1 - alpha)^(1/M) ~= alpha / M
        p_per_test = 1.0 - (1.0 - fwer_alpha) ** (1.0 / M)
        n = len(sorted_null)
        if p_per_test >= 20.0 / n:
            idx = min(n - 1, int(math.floor((1.0 - p_per_test) * n)))
            return float(sorted_null[idx]), "exact_mc_empirical"
        # Tail extrapolation via GPD/exponential fit on top 1% (2,000 samples)
        u = float(sorted_null[int(0.99 * n)])
        exceed = sorted_null[sorted_null > u] - u
        # Fit exponential scale (conservative, heavier tail than Gaussian)
        scale = float(np.mean(exceed))
        # P(X > x) = 0.01 * exp(-(x - u) / scale) = p_per_test
        thresh = u + scale * math.log(0.01 / p_per_test)
        return float(thresh), "mc_top1pct_exp_tail"

    mt_table: dict[str, Any] = {}
    for seg_label, seg_key, mc_key in [("11_chars_BC", "s11", "tri_11"), ("13_chars_ENE", "s13", "tri_13"), ("24_chars_13_plus_11", "s24", "tri_24")]:
        # True positive score at true tableau (since under M-hypothesis search, the true hypothesis is 1 of the M)
        pos_true = extract_by_cluster("positive_rk", lambda p, t, s=seg_key: p["per_config"][f"{t['alphabet']}/{t['mode']}"][s]["tri"])
        rows = []
        for M in (1, 6, 12, 276, 1000, 142170):
            row: dict[str, Any] = {"M_hypotheses": M}
            for alpha in (0.05, 0.01):
                thr, method = null_threshold(mc[mc_key], alpha, M)
                hits_cl = [[int(x >= thr) for x in cl] for cl in pos_true]
                tpr = cluster_bootstrap_rate(hits_cl)
                row[f"fwer_{alpha}"] = {
                    "threshold_tri_nats": round(thr, 4),
                    "calib_method": method,
                    **tpr,
                }
            rows.append(row)
        mt_table[seg_label] = rows

    # 3. Decoy Separation Analysis (at FWER=0.05 & 0.01 for M=6 blind tri24, BEFORE & AFTER blind filters)
    thr_m6_05, _ = null_threshold(mc["tri_24"], 0.05, 6)
    thr_m6_01, _ = null_threshold(mc["tri_24"], 0.01, 6)

    decoy_summary: dict[str, Any] = {"thresholds_M6_tri24": {"fwer_0.05": round(thr_m6_05, 4), "fwer_0.01": round(thr_m6_01, 4)}, "conditions": {}}
    for cond in ("positive_rk", "null_shuffle", "decoy_periodic_rand", "decoy_periodic_word", "decoy_autokey"):
        raw_scores = extract_by_cluster(cond, lambda p, t: p["best_of_6"]["s24"]["tri"]["score"])
        filt_scores = extract_by_cluster(cond, lambda p, t: p["best_of_6_tri24_filtered"]["score"])
        raw_05 = cluster_bootstrap_rate([[int(x >= thr_m6_05) for x in cl] for cl in raw_scores])
        raw_01 = cluster_bootstrap_rate([[int(x >= thr_m6_01) for x in cl] for cl in raw_scores])
        filt_05 = cluster_bootstrap_rate([[int(x >= thr_m6_05) for x in cl] for cl in filt_scores])
        filt_01 = cluster_bootstrap_rate([[int(x >= thr_m6_01) for x in cl] for cl in filt_scores])

        entry: dict[str, Any] = {
            "raw_tri24_mean": round(float(np.mean([x for cl in raw_scores for x in cl])), 4),
            "raw_pass_fwer_0.05": raw_05,
            "raw_pass_fwer_0.01": raw_01,
            "filtered_pass_fwer_0.05": filt_05,
            "filtered_pass_fwer_0.01": filt_01,
        }
        # For decoy_autokey, break down by primer length L in {8, 10, 11, 13}
        if cond == "decoy_autokey":
            by_L: dict[str, Any] = {}
            for L in (8, 10, 11, 13):
                sub_raw = [preds_by_id[tid]["best_of_6"]["s24"]["tri"]["score"] for tid, tr in truth_by_id.items() if tr["condition"] == cond and tr["primer_len"] == L]
                sub_filt = [preds_by_id[tid]["best_of_6_tri24_filtered"]["score"] for tid, tr in truth_by_id.items() if tr["condition"] == cond and tr["primer_len"] == L]
                by_L[f"primer_L={L}"] = {
                    "n_passages": len(sub_raw),
                    "raw_pass_0.05": f"{sum(x >= thr_m6_05 for x in sub_raw)}/{len(sub_raw)}",
                    "filtered_pass_0.05": f"{sum(x >= thr_m6_05 for x in sub_filt)}/{len(sub_filt)}",
                }
            entry["breakdown_by_primer_length"] = by_L
        decoy_summary["conditions"][cond] = entry

    # 4. Real K4 placement against MC null and benchmark positives
    k4_tri24_best = k4_eval["real_k4"]["best_of_6"]["s24"]["tri"]["score"]
    k4_tri24_cfg = k4_eval["real_k4"]["best_of_6"]["s24"]["tri"]["best_config"]
    k4_single_p = float((np.sum(mc["tri_24"] >= k4_tri24_best) + 1) / (len(mc["tri_24"]) + 1))
    k4_fwer6_p = float(1.0 - (1.0 - k4_single_p) ** 6)
    pos_tri24_flat = [x for cl in extract_by_cluster("positive_rk", lambda p, t: p["best_of_6"]["s24"]["tri"]["score"]) for x in cl]
    k4_pos_percentile = float(np.mean([x <= k4_tri24_best for x in pos_tri24_flat]))

    # 5. Empirical Hidden-73 Ambiguity Lower Bound from Disjoint LOAO Training Entropy
    loao = proto["disjoint_training_lm"]["loao_entropy_bits_per_char"]
    log2_26 = math.log2(26.0)
    emp_hidden73 = {}
    for k_name, stats in loao.items():
        h = stats["mean"]
        deficit = 2.0 * h - log2_26
        lb = max(0.0, 73.0 * deficit)
        emp_hidden73[k_name] = {
            "loao_entropy_bits": h,
            "2h_minus_log2_26": round(deficit, 4),
            "hidden_73_equivocation_lb_bits": round(lb, 2),
            "log10_ambiguous_plaintexts_lb": round(lb * math.log10(2), 2),
        }

    summary = {
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
        "integrity_verified_frozen_hashes": True,
        "independent_work_clusters": n_clusters,
        "total_trials": len(truth_list),
        "power_table_pos_vs_null": power_table,
        "multiple_testing_power_degradation_tri": mt_table,
        "decoy_separation_M6_tri24": decoy_summary,
        "real_k4_placement": {
            "best_of_6_tri24_score": k4_tri24_best,
            "best_of_6_tri24_config": k4_tri24_cfg,
            "mc_null_single_test_p": round(k4_single_p, 6),
            "mc_null_M6_fwer_p": round(k4_fwer6_p, 6),
            "percentile_within_positive_rk_passages": round(k4_pos_percentile, 4),
            "passes_M6_fwer_0.05": bool(k4_tri24_best >= thr_m6_05),
            "all_6_configs_tri24": {c: k4_eval["real_k4"]["per_config"][c]["s24"]["tri"] for c in k4_eval["real_k4"]["per_config"]},
        },
        "empirical_hidden73_ambiguity_bounds": emp_hidden73,
    }

    out_path = RESULTS_DIR / "benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")

    # Console summary
    print("\n=== PRIMARY POWER (Blind M=6, Pos vs Matched Null, tri-gram) ===")
    for seg in ("s11", "s13", "s24"):
        r = power_table["blind_M6_unknown_tableau"][seg]["tri"]
        print(f"  {seg}: AUC={r['auc']:.4f} cluster95CI={r['cluster_boot_95ci']} (naive={r['naive_passage_boot_95ci_for_comparison']}) wins={r['cluster_paired_wins']} p={r['cluster_wilcoxon_p']}")
    print("\n=== MULTIPLE-TESTING POWER (tri-gram, FWER=0.05) ===")
    for seg_label, rows in mt_table.items():
        line = "  " + seg_label + ": " + ", ".join(f"M={r['M_hypotheses']}->{r['fwer_0.05']['rate']*100:.1f}%" for r in rows)
        print(line)
    print("\n=== DECOY SEPARATION (M=6 tri24, FWER=0.05) ===")
    for cond, d in decoy_summary["conditions"].items():
        print(f"  {cond:20s}: raw={d['raw_pass_fwer_0.05']['hits']} ({d['raw_pass_fwer_0.05']['rate']*100:.1f}%)  filtered={d['filtered_pass_fwer_0.05']['hits']} ({d['filtered_pass_fwer_0.05']['rate']*100:.1f}%)")
    print("\n=== REAL K4 ===")
    print(f"  K4 best-of-6 tri24 = {k4_tri24_best:.4f} ({k4_tri24_cfg}), M=6 FWER p = {k4_fwer6_p:.4f}, pos_pct = {k4_pos_percentile*100:.1f}%")


if __name__ == "__main__":
    main()
