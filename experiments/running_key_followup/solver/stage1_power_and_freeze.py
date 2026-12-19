#!/usr/bin/env python3
"""Stage 1: Freeze protocol and run book-free running-key power & control benchmarks.

Does NOT evaluate real K4_CIPHERTEXT (strictly pre-evaluation calibration).
Computes:
  1. Frozen protocol manifest (`protocol_frozen.json`) with corpus hashes & seeds.
  2. Multi-order LM comparison (orders 1..4) on POWER_EN vs 6 control families
     (including same-count K4 shuffles and 4 adjacency-structured controls).
  3. Exact identifiability & power bounds for:
       - BERLINCLOCK alone (len 11)
       - EASTNORTHEAST alone (len 13)
       - Joint 24 chars (11 + 13)
       - Two-stage protocol: rank 8 identity models on BC -> verify m* on ENE
  4. Causal intra-segment plaintext prediction & abstention benchmark on POWER_EN
     vs controls (cross-segment BC->ENE is 100% abstained by protocol).
  5. Cross-genre robustness check on CONFIRM_EN_UNLIKE (unlike nonfiction prose).
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from rk_core import (
    ALPHABETS,
    BC_END,
    BC_PT,
    BC_START,
    CharNGramLM,
    ENE_END,
    ENE_PT,
    ENE_START,
    K4_CIPHERTEXT,
    MODES,
    ROOT,
    encrypt_signed,
    load_split_texts,
    recover_key_signed,
    sample_disjoint_passages,
    text_to_std,
    verify_operators,
)

JST = timezone(timedelta(hours=9))
SOLVER_DIR = Path(__file__).resolve().parent

SEED_POWER_IDENT = 2026120701
SEED_CTRL_IDENT = 2026120702
SEED_UNLIKE_ROBUST = 2026120709

IDENTITY_MODELS: list[tuple[str, str]] = [
    (alpha, mode) for alpha in ("STD", "KRY") for mode in MODES
]


def load_dictionary_keywords(min_len: int = 7, max_len: int = 12) -> list[str]:
    dict_path = ROOT / "data" / "enable1_4_16.txt"
    words = [
        w.strip().upper()
        for w in dict_path.read_text(encoding="ascii").splitlines()
        if min_len <= len(w.strip()) <= max_len and w.strip().isalpha()
    ]
    return words


def summary_stats(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 5),
        "std": round(float(np.std(a, ddof=1)), 5),
        "p05": round(float(np.percentile(a, 5)), 5),
        "p50": round(float(np.percentile(a, 50)), 5),
        "p95": round(float(np.percentile(a, 95)), 5),
        "p99": round(float(np.percentile(a, 99)), 5),
        "max": round(float(np.max(a)), 5),
    }


def roc_auc_and_power(pos: np.ndarray, neg: np.ndarray) -> dict[str, float]:
    """Exact Mann-Whitney ROC-AUC and empirical TPR at alpha=0.05 and alpha=0.01."""
    p = np.asarray(pos, dtype=np.float64)
    n = np.asarray(neg, dtype=np.float64)
    # Fast exact AUC via rank-sum
    combined = np.concatenate([p, n])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties by average rank
    sorted_vals = combined[order]
    i = 0
    m = len(sorted_vals)
    while i < m:
        j = i + 1
        while j < m and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(p)
    n_neg = len(n)
    u_stat = ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0
    auc = u_stat / (n_pos * n_neg)

    thr_05 = float(np.quantile(n, 0.95))
    thr_01 = float(np.quantile(n, 0.99))
    tpr_05 = float(np.mean(p > thr_05))
    tpr_01 = float(np.mean(p > thr_01))
    return {
        "auc": round(float(auc), 5),
        "thr_alpha05": round(thr_05, 5),
        "tpr_alpha05": round(tpr_05, 5),
        "thr_alpha01": round(thr_01, 5),
        "tpr_alpha01": round(tpr_01, 5),
    }


def evaluate_identity_batch(
    ct_batch: np.ndarray,
    lm: CharNGramLM,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
    order: int = 4,
) -> dict[str, np.ndarray]:
    """Run exact 2-stage identity protocol (rank on BC -> verify m* on ENE) on a batch of 97-char CTs."""
    B = ct_batch.shape[0]
    M = len(IDENTITY_MODELS)
    bc_scores = np.empty((M, B), dtype=np.float64)
    ene_scores = np.empty((M, B), dtype=np.float64)
    joint_scores = np.empty((M, B), dtype=np.float64)

    ct_bc = ct_batch[:, BC_START:BC_END]    # (B, 11)
    ct_ene = ct_batch[:, ENE_START:ENE_END]  # (B, 13)

    for mi, (alpha, mode) in enumerate(IDENTITY_MODELS):
        k_bc = recover_key_signed(ct_bc, pt_bc[None, :], alpha, mode, 0)
        k_ene = recover_key_signed(ct_ene, pt_ene[None, :], alpha, mode, 0)
        s_bc = lm.score_batch_contiguous(k_bc, order=order)
        s_ene = lm.score_batch_contiguous(k_ene, order=order)
        bc_scores[mi] = s_bc
        ene_scores[mi] = s_ene
        joint_scores[mi] = (11.0 * s_bc + 13.0 * s_ene) / 24.0

    best_m = np.argmax(bc_scores, axis=0)  # (B,)
    idx_b = np.arange(B)
    t_rank = bc_scores[best_m, idx_b]
    t_holdout = ene_scores[best_m, idx_b]
    t_joint = np.max(joint_scores, axis=0)
    return {
        "best_m": best_m,
        "t_rank": t_rank,
        "t_holdout": t_holdout,
        "t_joint": t_joint,
    }


def make_synthetic_cts_from_keys(
    keys: np.ndarray,
    pt_template: np.ndarray,
    model_indices: np.ndarray,
) -> np.ndarray:
    """Encrypt `pt_template` with `keys[i]` under `IDENTITY_MODELS[model_indices[i]]`."""
    B, L = keys.shape
    cts = np.empty((B, L), dtype=np.uint8)
    for mi, (alpha, mode) in enumerate(IDENTITY_MODELS):
        mask = model_indices == mi
        if np.any(mask):
            cts[mask] = encrypt_signed(pt_template[None, :], keys[mask], alpha, mode, 0)
    return cts


def main() -> None:
    t0 = time.perf_counter()
    verify_operators()

    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    assert manifest_path.exists(), "Run corpus_setup.py first."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Fit primary LM strictly on TRAIN_EN
    t_lm0 = time.perf_counter()
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    lm = CharNGramLM(alpha1=0.5, lam2=1.0, lam3=2.0, lam4=4.0).fit_texts(train_texts)
    t_lm = time.perf_counter() - t_lm0
    print(f"Fitted CharNGramLM on TRAIN_EN ({lm.total_chars:,} chars) in {t_lm:.2f} s")

    # 2. Freeze protocol_frozen.json BEFORE any real K4 evaluation
    spec_text = (SOLVER_DIR / "SPEC.md").read_text(encoding="utf-8")
    protocol = {
        "frozen_at_jst": datetime.now(JST).isoformat(),
        "spec_sha256": hashlib.sha256(spec_text.encode("utf-8")).hexdigest(),
        "corpus_splits": {
            k: {
                "num_books": v["num_books"],
                "total_chars": v["total_chars"],
                "split_sha256": v["split_sha256"],
            }
            for k, v in manifest["splits"].items()
        },
        "lm_config": {
            "type": "HierarchicalDirichletCharNGramLM",
            "train_split": "TRAIN_EN",
            "order": 4,
            "alpha1": lm.alpha1,
            "lam2": lm.lam2,
            "lam3": lm.lam3,
            "lam4": lm.lam4,
            "primary_unit": "bits/char LLR vs uniform (log2(P) + log2(26))",
        },
        "identity_family": [f"{a}/{m}" for a, m in IDENTITY_MODELS],
        "ranking_crib": {"name": "BERLINCLOCK", "start": BC_START, "end": BC_END, "len": 11},
        "holdout_crib": {"name": "EASTNORTHEAST", "start": ENE_START, "end": ENE_END, "len": 13},
        "abstention_policy": {
            "cross_segment_bc_to_ene": "100% abstention (13/13) under unknown running text",
            "intra_segment_causal_taus": [0.20, 0.35, 0.50],
        },
        "survival_rule": {
            "p_rank_max": 0.01,
            "p_holdout_max": 0.01,
            "primary_null": "ctrl_k4_shuffle",
            "confirmation_if_survived": "independent LM implementation trained on CONFIRM_EN_UNLIKE",
        },
        "seeds": {
            "SEED_POWER_IDENT": SEED_POWER_IDENT,
            "SEED_CTRL_IDENT": SEED_CTRL_IDENT,
            "SEED_UNLIKE_ROBUST": SEED_UNLIKE_ROBUST,
            "SEED_POWER_EXT_A": 2026120703,
            "SEED_CTRL_EXT_A": 2026120704,
            "SEED_POWER_EXT_B": 2026120705,
            "SEED_CTRL_EXT_B": 2026120706,
        },
        "real_k4_evaluated": False,
    }
    (SOLVER_DIR / "protocol_frozen.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Wrote protocol_frozen.json (real_k4_evaluated=False)")

    # 3. Build disjoint planted English passages (POWER_EN) and 6 control families (N=2000 each)
    N_BENCH = 2000
    power_texts = load_split_texts(manifest_path, "POWER_EN")
    unlike_texts = load_split_texts(manifest_path, "CONFIRM_EN_UNLIKE")

    rng_p = np.random.default_rng(SEED_POWER_IDENT)
    rng_c = np.random.default_rng(SEED_CTRL_IDENT)

    # Planted English keys (disjoint 97-char passages from POWER_EN)
    pos_keys_all = sample_disjoint_passages(power_texts, N_BENCH * 3, 97, seed=SEED_POWER_IDENT, stride=120)
    pos_keys = pos_keys_all[:N_BENCH]
    rev_src_keys = pos_keys_all[N_BENCH : 2 * N_BENCH]
    shift_src_keys = pos_keys_all[2 * N_BENCH : 3 * N_BENCH]

    # Template 97-char plaintext with official K4 cribs at 21..33 and 63..73
    pt_template = rng_p.integers(0, 26, size=97, dtype=np.uint8)
    pt_bc = text_to_std(BC_PT)
    pt_ene = text_to_std(ENE_PT)
    pt_template[BC_START:BC_END] = pt_bc
    pt_template[ENE_START:ENE_END] = pt_ene

    pos_models = rng_p.integers(0, len(IDENTITY_MODELS), size=N_BENCH)
    ct_pos = make_synthetic_cts_from_keys(pos_keys, pt_template, pos_models)

    # Unlike-genre English positive benchmark (N=1000 from CONFIRM_EN_UNLIKE)
    N_UNLIKE = 1000
    unlike_keys = sample_disjoint_passages(unlike_texts, N_UNLIKE, 97, seed=SEED_UNLIKE_ROBUST, stride=120)
    rng_u = np.random.default_rng(SEED_UNLIKE_ROBUST + 1)
    unlike_models = rng_u.integers(0, len(IDENTITY_MODELS), size=N_UNLIKE)
    ct_unlike = make_synthetic_cts_from_keys(unlike_keys, pt_template, unlike_models)

    # Control 1: Same-count K4 ciphertext shuffles
    k4_arr = text_to_std(K4_CIPHERTEXT)
    ct_ctrl_shuffle = np.empty((N_BENCH, 97), dtype=np.uint8)
    for i in range(N_BENCH):
        ct_ctrl_shuffle[i] = rng_c.permutation(k4_arr)

    # Control 2: Uniform random key
    unif_keys = rng_c.integers(0, 26, size=(N_BENCH, 97), dtype=np.uint8)
    ctrl_models = rng_c.integers(0, len(IDENTITY_MODELS), size=N_BENCH)
    ct_ctrl_unif = make_synthetic_cts_from_keys(unif_keys, pt_template, ctrl_models)

    # Control 3 (Adjacency control): English unigram i.i.d. key (same marginals, zero adjacency)
    en_uni_keys = rng_c.choice(26, size=(N_BENCH, 97), p=lm.p1).astype(np.uint8)
    ct_ctrl_en_uni = make_synthetic_cts_from_keys(en_uni_keys, pt_template, ctrl_models)

    # Control 4 (Adjacency control): Reversed real English passages
    rev_keys = rev_src_keys[:, ::-1].copy()
    ct_ctrl_en_rev = make_synthetic_cts_from_keys(rev_keys, pt_template, ctrl_models)

    # Control 5 (Adjacency control): Random non-zero Caesar-shifted real English passages
    shifts = rng_c.integers(1, 26, size=(N_BENCH, 1), dtype=np.int16)
    shift_keys = ((shift_src_keys.astype(np.int16) + shifts) % 26).astype(np.uint8)
    ct_ctrl_en_shift = make_synthetic_cts_from_keys(shift_keys, pt_template, ctrl_models)

    # Control 6 (Adjacency control): Periodic English dictionary keyword (len 7..12)
    keywords = load_dictionary_keywords(7, 12)
    kw_choices = rng_c.integers(0, len(keywords), size=N_BENCH)
    kw_keys = np.empty((N_BENCH, 97), dtype=np.uint8)
    for i, kidx in enumerate(kw_choices):
        kw = text_to_std(keywords[int(kidx)])
        reps = (97 // len(kw)) + 1
        kw_keys[i] = np.tile(kw, reps)[:97]
    ct_ctrl_periodic = make_synthetic_cts_from_keys(kw_keys, pt_template, ctrl_models)

    controls = {
        "ctrl_k4_shuffle": ct_ctrl_shuffle,
        "ctrl_unif_key": ct_ctrl_unif,
        "ctrl_en_unigram_iid": ct_ctrl_en_uni,
        "ctrl_en_reversed": ct_ctrl_en_rev,
        "ctrl_en_caesar_shift": ct_ctrl_en_shift,
        "ctrl_periodic_kw": ct_ctrl_periodic,
    }

    # 4. Oracle single-segment power across LM orders 1..4 (known true model vs uniform/controls)
    order_comparison: dict[str, Any] = {}
    pos_k_bc = pos_keys[:, BC_START:BC_END]
    pos_k_ene = pos_keys[:, ENE_START:ENE_END]
    for order in (1, 2, 3, 4):
        p_bc = lm.score_batch_contiguous(pos_k_bc, order=order)
        p_ene = lm.score_batch_contiguous(pos_k_ene, order=order)
        p_24 = (11.0 * p_bc + 13.0 * p_ene) / 24.0

        u_bc = lm.score_batch_contiguous(unif_keys[:, BC_START:BC_END], order=order)
        u_ene = lm.score_batch_contiguous(unif_keys[:, ENE_START:ENE_END], order=order)
        u_24 = (11.0 * u_bc + 13.0 * u_ene) / 24.0

        r_bc = lm.score_batch_contiguous(rev_keys[:, BC_START:BC_END], order=order)
        r_ene = lm.score_batch_contiguous(rev_keys[:, ENE_START:ENE_END], order=order)
        r_24 = (11.0 * r_bc + 13.0 * r_ene) / 24.0

        order_comparison[f"order_{order}"] = {
            "pos_bc_11": summary_stats(p_bc),
            "pos_ene_13": summary_stats(p_ene),
            "pos_joint_24": summary_stats(p_24),
            "vs_uniform_bc_11": roc_auc_and_power(p_bc, u_bc),
            "vs_uniform_ene_13": roc_auc_and_power(p_ene, u_ene),
            "vs_uniform_joint_24": roc_auc_and_power(p_24, u_24),
            "vs_reversed_en_bc_11": roc_auc_and_power(p_bc, r_bc),
            "vs_reversed_en_ene_13": roc_auc_and_power(p_ene, r_ene),
            "vs_reversed_en_joint_24": roc_auc_and_power(p_24, r_24),
        }

    # 5. Full 2-stage identity protocol benchmark (order=4, ranking across all 8 models)
    pos_res = evaluate_identity_batch(ct_pos, lm, pt_bc, pt_ene, order=4)
    unlike_res = evaluate_identity_batch(ct_unlike, lm, pt_bc, pt_ene, order=4)
    model_recovery_acc = float(np.mean(pos_res["best_m"] == pos_models))
    unlike_recovery_acc = float(np.mean(unlike_res["best_m"] == unlike_models))

    ctrl_results: dict[str, Any] = {}
    for cname, c_ct in controls.items():
        cres = evaluate_identity_batch(c_ct, lm, pt_bc, pt_ene, order=4)
        # Joint two-stage pass rate: both t_rank > q99(ctrl) and t_holdout > q99(ctrl)
        q99_rank = float(np.quantile(cres["t_rank"], 0.99))
        q99_hold = float(np.quantile(cres["t_holdout"], 0.99))
        q95_rank = float(np.quantile(cres["t_rank"], 0.95))
        q95_hold = float(np.quantile(cres["t_holdout"], 0.95))
        pos_both_01 = float(np.mean((pos_res["t_rank"] > q99_rank) & (pos_res["t_holdout"] > q99_hold)))
        pos_both_05 = float(np.mean((pos_res["t_rank"] > q95_rank) & (pos_res["t_holdout"] > q95_hold)))
        ctrl_both_01 = float(np.mean((cres["t_rank"] > q99_rank) & (cres["t_holdout"] > q99_hold)))
        unlike_both_01 = float(np.mean((unlike_res["t_rank"] > q99_rank) & (unlike_res["t_holdout"] > q99_hold)))

        ctrl_results[cname] = {
            "t_rank_stats": summary_stats(cres["t_rank"]),
            "t_holdout_stats": summary_stats(cres["t_holdout"]),
            "t_joint_stats": summary_stats(cres["t_joint"]),
            "power_pos_t_rank": roc_auc_and_power(pos_res["t_rank"], cres["t_rank"]),
            "power_pos_t_holdout": roc_auc_and_power(pos_res["t_holdout"], cres["t_holdout"]),
            "power_pos_t_joint": roc_auc_and_power(pos_res["t_joint"], cres["t_joint"]),
            "two_stage_both_gt_q99": {
                "thr_rank_q99": round(q99_rank, 5),
                "thr_holdout_q99": round(q99_hold, 5),
                "pos_tpr_power_en": round(pos_both_01, 5),
                "pos_tpr_unlike_en": round(unlike_both_01, 5),
                "ctrl_fpr": round(ctrl_both_01, 5),
            },
            "two_stage_both_gt_q95": {
                "thr_rank_q95": round(q95_rank, 5),
                "thr_holdout_q95": round(q95_hold, 5),
                "pos_tpr_power_en": round(pos_both_05, 5),
            },
        }

    # 6. Causal intra-segment plaintext prediction & abstention benchmark (300 planted vs 300 shuffles)
    N_CAUSAL = 300
    causal_agg: dict[str, Any] = {}
    for label, ct_src, model_src in (
        ("planted_power_en", ct_pos[:N_CAUSAL], pos_res["best_m"][:N_CAUSAL]),
        ("ctrl_k4_shuffle", ct_ctrl_shuffle[:N_CAUSAL], evaluate_identity_batch(ct_ctrl_shuffle[:N_CAUSAL], lm, pt_bc, pt_ene, order=4)["best_m"]),
        ("ctrl_en_reversed", ct_ctrl_en_rev[:N_CAUSAL], evaluate_identity_batch(ct_ctrl_en_rev[:N_CAUSAL], lm, pt_bc, pt_ene, order=4)["best_m"]),
    ):
        top1_list, top5_list, ll_list = [], [], []
        sel_called = {0.20: 0, 0.35: 0, 0.50: 0}
        sel_corr = {0.20: 0, 0.35: 0, 0.50: 0}
        total_steps = 0
        for i in range(N_CAUSAL):
            alpha, mode = IDENTITY_MODELS[int(model_src[i])]
            out = lm.causal_predict_plaintext(
                ct_src[i, ENE_START:ENE_END], pt_ene, alpha, mode, 0, prefix_len=4, order=4
            )
            top1_list.append(out["top1_rate"])
            top5_list.append(out["top5_rate"])
            ll_list.append(out["mean_log_loss_bits"])
            total_steps += out["n_steps"]
            for tau in (0.20, 0.35, 0.50):
                s = out["selective"][f"tau_{tau:.2f}"]
                sel_called[tau] += s["called"]
                sel_corr[tau] += s["correct"]
        causal_agg[label] = {
            "n_instances": N_CAUSAL,
            "total_steps": total_steps,
            "mean_top1_rate": round(float(np.mean(top1_list)), 4),
            "mean_top5_rate": round(float(np.mean(top5_list)), 4),
            "mean_log_loss_bits": round(float(np.mean(ll_list)), 4),
            "selective": {
                f"tau_{tau:.2f}": {
                    "called": sel_called[tau],
                    "abstention_rate": round(1.0 - sel_called[tau] / total_steps, 4),
                    "selective_accuracy": round(sel_corr[tau] / sel_called[tau], 4) if sel_called[tau] else None,
                }
                for tau in (0.20, 0.35, 0.50)
            },
        }

    elapsed = round(time.perf_counter() - t0, 3)
    results = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "n_bench_per_group": N_BENCH,
        "n_unlike": N_UNLIKE,
        "lm_train_chars": lm.total_chars,
        "lm_fit_sec": round(t_lm, 3),
        "order_comparison_oracle": order_comparison,
        "identity_two_stage": {
            "pos_power_en": {
                "model_recovery_acc_from_bc11": round(model_recovery_acc, 5),
                "t_rank_stats": summary_stats(pos_res["t_rank"]),
                "t_holdout_stats": summary_stats(pos_res["t_holdout"]),
                "t_joint_stats": summary_stats(pos_res["t_joint"]),
            },
            "pos_confirm_en_unlike": {
                "model_recovery_acc_from_bc11": round(unlike_recovery_acc, 5),
                "t_rank_stats": summary_stats(unlike_res["t_rank"]),
                "t_holdout_stats": summary_stats(unlike_res["t_holdout"]),
                "t_joint_stats": summary_stats(unlike_res["t_joint"]),
            },
            "controls": ctrl_results,
        },
        "causal_intra_segment_ene": causal_agg,
    }
    out_path = SOLVER_DIR / "stage1_power_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 1 complete in {elapsed} s -> {out_path}")
    print(f"  Model recovery from BC(11) alone: POWER_EN={model_recovery_acc:.3f}, UNLIKE_EN={unlike_recovery_acc:.3f}")
    shuf = ctrl_results["ctrl_k4_shuffle"]
    print(f"  vs K4 shuffle: AUC(BC11)={shuf['power_pos_t_rank']['auc']:.4f} (TPR@1%={shuf['power_pos_t_rank']['tpr_alpha01']:.3f}), "
          f"AUC(ENE13|m*)={shuf['power_pos_t_holdout']['auc']:.4f} (TPR@1%={shuf['power_pos_t_holdout']['tpr_alpha01']:.3f}), "
          f"Both>q99 TPR={shuf['two_stage_both_gt_q99']['pos_tpr_power_en']:.3f} (FPR={shuf['two_stage_both_gt_q99']['ctrl_fpr']:.4f})")
    rev = ctrl_results["ctrl_en_reversed"]
    print(f"  vs Reversed EN: AUC(BC11)={rev['power_pos_t_rank']['auc']:.4f}, AUC(ENE13|m*)={rev['power_pos_t_holdout']['auc']:.4f}, "
          f"Both>q99 TPR={rev['two_stage_both_gt_q99']['pos_tpr_power_en']:.3f}")


if __name__ == "__main__":
    main()
