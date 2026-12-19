#!/usr/bin/env python3
"""Stage 1 (two_text): Multi-control, cross-register, splice-sensitivity, and key-only paired calibration.

Does NOT evaluate real K4. Freezes `protocol_frozen.json` strictly before Stage 2 (real K4).
Benchmarks BOTH exact Order-1 (26 states) and exact Order-2 (676 states, zero pruning)
Two-Text DP against the original key-only Order-2 detector on identical 97-char ciphertexts:
  - Positives:
      1. `clean_prose_power` (independent cross-author PT + Key from POWER_EN, N=200)
      2. `planted_crib_raw` (same pairs with ENE+BC spliced in, no splice reset, N=200)
      3. `planted_crib_splice_reset` (same spliced pairs with PT reset at {21,34,63,74}, N=200)
      4. `unlike_register_clean` (independent cross-author pairs from CONFIRM_EN_UNLIKE, N=200,
         with per-author-cluster breakdown for uncertainty intervals)
  - Controls (whole 8-model selection):
      1. `ctrl_k4_shuffle` (separate N_CAL=200 threshold set + N_EVAL=200 held-out set + LOO)
      2. `ctrl_periodic_kw` (English PT + repeating 7..12-char dictionary keyword, N=150)
      3. `ctrl_fixed_comp_en` (English PT + English unigram i.i.d. key, N=150)
      4. `ctrl_en_reversed_rk` (English PT + reversed independent English key, N=150)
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

from two_text_dp import (
    IDENTITY_MODELS,
    Order1TwoTextDP,
    Order2TwoTextDP,
    SOLVER_DIR,
    score_full_decomposition,
)
from markov_marginal import Order1MarkovModel, Order2MarkovModel
from rk_core import (
    BC_END,
    BC_PT,
    BC_START,
    ENE_END,
    ENE_PT,
    ENE_START,
    K4_CIPHERTEXT,
    encrypt_signed,
    load_split_texts,
    recover_key_signed,
    text_to_std,
)
from stage1_power_and_freeze import load_dictionary_keywords, roc_auc_and_power, summary_stats

JST = timezone(timedelta(hours=9))
TWO_DIR = Path(__file__).resolve().parent

SEED_STAGE1 = 2026120761
SPLICE_RESETS = {BC_START, BC_END, ENE_START, ENE_END}  # {21, 34, 63, 74}


def sample_cross_author_pairs(
    books: list[dict[str, Any]],
    n_pairs: int,
    seed: int,
    length: int = 97,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample independent (PT, Key) 97-char pairs strictly from DIFFERENT books/authors."""
    rng = np.random.default_rng(seed)
    arrs = [text_to_std(Path(b["alpha_file"]).read_text(encoding="ascii")) for b in books]
    n_books = len(arrs)
    assert n_books >= 2
    pts = np.empty((n_pairs, length), dtype=np.uint8)
    keys = np.empty((n_pairs, length), dtype=np.uint8)
    pt_book_ids = np.empty(n_pairs, dtype=np.int32)

    for i in range(n_pairs):
        b_p = i % n_books
        b_k = (b_p + 1 + int(rng.integers(0, n_books - 1))) % n_books
        s_p = int(rng.integers(0, len(arrs[b_p]) - length))
        s_k = int(rng.integers(0, len(arrs[b_k]) - length))
        pts[i] = arrs[b_p][s_p : s_p + length]
        keys[i] = arrs[b_k][s_k : s_k + length]
        pt_book_ids[i] = b_p
    return pts, keys, pt_book_ids


def eval_two_text_batch(
    cts: np.ndarray,
    pts_for_cribs: np.ndarray,
    dp: Order1TwoTextDP | Order2TwoTextDP,
    pt_resets: set[int] | None = None,
    compute_marginals_n: int = 0,
) -> dict[str, Any]:
    """Run exact whole 8-model selection (ranked strictly by log2 P(C, BC)) on a batch."""
    B = len(cts)
    M = len(IDENTITY_MODELS)
    best_m = np.zeros(B, dtype=np.int32)
    best_p_c = np.empty(B, dtype=np.float64)
    best_p_c_bc = np.empty(B, dtype=np.float64)
    best_bc_given_c = np.empty(B, dtype=np.float64)
    best_ene_given_c_bc = np.empty(B, dtype=np.float64)
    max_p_c_uncond = np.empty(B, dtype=np.float64)

    marg_top1_list: list[float] = []
    marg_ll_list: list[float] = []
    east1_ll_list: list[float] = []
    east2_ll_list: list[float] = []

    for i in range(B):
        ct = cts[i]
        pt = pts_for_cribs[i]
        bc_cl = {BC_START + j: int(pt[BC_START + j]) for j in range(11)}
        ene_cl = {ENE_START + j: int(pt[ENE_START + j]) for j in range(13)}
        both_cl = {**bc_cl, **ene_cl}

        sc_c = np.empty(M, dtype=np.float64)
        sc_c_bc = np.empty(M, dtype=np.float64)
        for mi, (alpha, mode) in enumerate(IDENTITY_MODELS):
            z_c, _ = dp.forward_backward(ct, alpha, mode, None, pt_resets, False, need_marginals=False)
            z_bc, _ = dp.forward_backward(ct, alpha, mode, bc_cl, pt_resets, False, need_marginals=False)
            sc_c[mi] = z_c
            sc_c_bc[mi] = z_bc

        m_star = int(np.argmax(sc_c_bc))
        alpha_s, mode_s = IDENTITY_MODELS[m_star]
        z_both, _ = dp.forward_backward(ct, alpha_s, mode_s, both_cl, pt_resets, False, need_marginals=False)

        best_m[i] = m_star
        max_p_c_uncond[i] = float(np.max(sc_c))
        best_p_c[i] = sc_c[m_star]
        best_p_c_bc[i] = sc_c_bc[m_star]
        best_bc_given_c[i] = sc_c_bc[m_star] - sc_c[m_star]
        best_ene_given_c_bc[i] = z_both - sc_c_bc[m_star]

        if i < compute_marginals_n:
            dec = score_full_decomposition(dp, ct, alpha_s, mode_s, bc_cl, ene_cl, pt_resets, False, False)
            hm = dec["heldout_marginals_ene13"]
            marg_top1_list.append(hm["top1_rate"])
            marg_ll_list.append(hm["mean_log_loss_bits"])
            east1_ll_list.append(hm["east1_mean_log_loss_bits"])
            east2_ll_list.append(hm["east2_mean_log_loss_bits"])

    out: dict[str, Any] = {
        "best_m": best_m,
        "max_log2_p_c": max_p_c_uncond,
        "log2_p_c_at_mstar": best_p_c,
        "log2_p_c_bc": best_p_c_bc,
        "log2_p_bc_given_c": best_bc_given_c,
        "log2_p_ene_given_c_bc": best_ene_given_c_bc,
    }
    if compute_marginals_n > 0:
        out["heldout_marginals_summary"] = {
            "n": compute_marginals_n,
            "mean_top1_rate": round(float(np.mean(marg_top1_list)), 5),
            "mean_log_loss_bits": round(float(np.mean(marg_ll_list)), 5),
            "east1_mean_log_loss_bits": round(float(np.mean(east1_ll_list)), 5),
            "east2_mean_log_loss_bits": round(float(np.mean(east2_ll_list)), 5),
        }
    return out


def eval_key_only_order2_batch(
    cts: np.ndarray,
    pts_for_cribs: np.ndarray,
    m2: Order2MarkovModel,
) -> dict[str, np.ndarray]:
    """Original key-only Order-2 detector on the identical 8 direct models (BC ranking -> ENE holdout)."""
    B = len(cts)
    M = len(IDENTITY_MODELS)
    kp_bc = np.arange(BC_START, BC_END, dtype=np.int32)
    kp_ene = np.arange(ENE_START, ENE_END, dtype=np.int32)

    bc_scores = np.empty((M, B), dtype=np.float64)
    ene_scores = np.empty((M, B), dtype=np.float64)
    c_bc = cts[:, BC_START:BC_END]
    c_ene = cts[:, ENE_START:ENE_END]
    p_bc = pts_for_cribs[:, BC_START:BC_END]
    p_ene = pts_for_cribs[:, ENE_START:ENE_END]

    for mi, (alpha, mode) in enumerate(IDENTITY_MODELS):
        k_bc = recover_key_signed(c_bc, p_bc, alpha, mode, 0)
        k_ene = recover_key_signed(c_ene, p_ene, alpha, mode, 0)
        bc_scores[mi] = m2.log_prob_marginal_batch(k_bc, kp_bc)
        ene_scores[mi] = m2.log_prob_marginal_batch(k_ene, kp_ene)

    best_m = np.argmax(bc_scores, axis=0)
    idx_b = np.arange(B)
    return {
        "best_m": best_m,
        "t_rank": bc_scores[best_m, idx_b],
        "t_holdout": ene_scores[best_m, idx_b],
    }


def heldout_gate_metrics(
    pos_r: np.ndarray,
    pos_h: np.ndarray,
    cal_r: np.ndarray,
    cal_h: np.ndarray,
    ev_r: np.ndarray,
    ev_h: np.ndarray,
    alpha_q: float = 0.99,
) -> dict[str, Any]:
    thr_r = float(np.quantile(cal_r, alpha_q))
    thr_h = float(np.quantile(cal_h, alpha_q))
    pr = pos_r > thr_r
    ph = pos_h > thr_h
    pc = pr & ph
    er = ev_r > thr_r
    eh = ev_h > thr_h
    ec = er & eh

    # LOO on cal
    n_cal = len(cal_r)
    loo_r = loo_h = loo_c = 0
    for i in range(n_cal):
        tr = float(np.quantile(np.delete(cal_r, i), alpha_q))
        th = float(np.quantile(np.delete(cal_h, i), alpha_q))
        a = cal_r[i] > tr
        b = cal_h[i] > th
        loo_r += int(a)
        loo_h += int(b)
        loo_c += int(a and b)

    return {
        "n_pos": int(len(pos_r)),
        "n_cal": n_cal,
        "n_eval": int(len(ev_r)),
        "thr_r": round(thr_r, 4),
        "thr_h": round(thr_h, 4),
        "single_rank_tpr": round(float(np.mean(pr)), 5),
        "single_rank_auc": roc_auc_and_power(pos_r, ev_r)["auc"],
        "single_hold_tpr": round(float(np.mean(ph)), 5),
        "single_hold_auc": roc_auc_and_power(pos_h, ev_h)["auc"],
        "conj_tpr": round(float(np.mean(pc)), 5),
        "conj_hits": int(np.sum(pc)),
        "eval_conj_fpr": round(float(np.mean(ec)), 5),
        "eval_conj_hits": int(np.sum(ec)),
        "loo_rank_fpr": round(loo_r / n_cal, 5),
        "loo_hold_fpr": round(loo_h / n_cal, 5),
        "loo_conj_fpr": round(loo_c / n_cal, 5),
    }


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")

    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)
    dp1 = Order1TwoTextDP(m1.pi, m1.T, m1.pi, m1.T)
    dp2 = Order2TwoTextDP(m2.mu, m2.P3, m2.mu, m2.P3)

    rng = np.random.default_rng(SEED_STAGE1)
    N_POS = 160
    N_CAL = 160
    N_EVAL = 160
    N_CTRL = 120

    power_books = manifest["splits"]["POWER_EN"]["books"]
    unlike_books = manifest["splits"]["CONFIRM_EN_UNLIKE"]["books"]

    # 1. Clean prose independent cross-author pairs (POWER_EN & CONFIRM_EN_UNLIKE)
    pt_clean, k_clean, pb_clean = sample_cross_author_pairs(power_books, N_POS, SEED_STAGE1 + 1)
    pt_unlike, k_unlike, pb_unlike = sample_cross_author_pairs(unlike_books, N_POS, SEED_STAGE1 + 2)

    # 2. Planted-crib pairs (splice official ENE & BC into pt_clean)
    pt_spliced = pt_clean.copy()
    pt_bc_std = text_to_std(BC_PT)
    pt_ene_std = text_to_std(ENE_PT)
    pt_spliced[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_spliced[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    m_pos = rng.integers(0, len(IDENTITY_MODELS), size=N_POS)
    m_unlike = rng.integers(0, len(IDENTITY_MODELS), size=N_POS)

    def enc_batch(pts: np.ndarray, keys: np.ndarray, mids: np.ndarray) -> np.ndarray:
        out = np.empty_like(pts)
        for mi, (a, mo) in enumerate(IDENTITY_MODELS):
            mask = mids == mi
            if np.any(mask):
                out[mask] = encrypt_signed(pts[mask], keys[mask], a, mo, 0)
        return out

    ct_clean = enc_batch(pt_clean, k_clean, m_pos)
    ct_spliced = enc_batch(pt_spliced, k_clean, m_pos)
    ct_unlike = enc_batch(pt_unlike, k_unlike, m_unlike)

    # 3. Controls
    k4_arr = text_to_std(K4_CIPHERTEXT)
    ct_shuf_cal = np.array([rng.permutation(k4_arr) for _ in range(N_CAL)], dtype=np.uint8)
    ct_shuf_eval = np.array([rng.permutation(k4_arr) for _ in range(N_EVAL)], dtype=np.uint8)
    pt_k4_crib_cal = np.zeros((N_CAL, 97), dtype=np.uint8)
    pt_k4_crib_cal[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_k4_crib_cal[:, ENE_START:ENE_END] = pt_ene_std[None, :]
    pt_k4_crib_eval = pt_k4_crib_cal[:N_EVAL].copy()

    # Periodic keyword, fixed-composition English key, reversed English key (with independent English PT!)
    pt_ctrl, k_ctrl_src, _ = sample_cross_author_pairs(power_books, N_CTRL, SEED_STAGE1 + 3)
    m_ctrl = rng.integers(0, len(IDENTITY_MODELS), size=N_CTRL)
    keywords = load_dictionary_keywords(7, 12)
    kw_keys = np.empty((N_CTRL, 97), dtype=np.uint8)
    for i in range(N_CTRL):
        kw = text_to_std(keywords[int(rng.integers(0, len(keywords)))])
        kw_keys[i] = np.tile(kw, (97 // len(kw)) + 1)[:97]
    ct_ctrl_per = enc_batch(pt_ctrl, kw_keys, m_ctrl)

    fc_keys = rng.choice(26, size=(N_CTRL, 97), p=m1.pi).astype(np.uint8)
    ct_ctrl_fc = enc_batch(pt_ctrl, fc_keys, m_ctrl)

    rev_keys = k_ctrl_src[:, ::-1].copy()
    ct_ctrl_rev = enc_batch(pt_ctrl, rev_keys, m_ctrl)

    # Evaluate Order-1 DP, Order-2 DP, and Key-Only Order-2 across all datasets
    results_by_engine: dict[str, Any] = {}
    for eng_name, dp in (("order1_two_text", dp1), ("order2_two_text", dp2)):
        t_e0 = time.perf_counter()
        r_clean = eval_two_text_batch(ct_clean, pt_clean, dp, None, compute_marginals_n=80)
        r_spl_raw = eval_two_text_batch(ct_spliced, pt_spliced, dp, None, compute_marginals_n=80)
        r_spl_rst = eval_two_text_batch(ct_spliced, pt_spliced, dp, SPLICE_RESETS, compute_marginals_n=80)
        r_unlike = eval_two_text_batch(ct_unlike, pt_unlike, dp, None, compute_marginals_n=80)
        r_scal = eval_two_text_batch(ct_shuf_cal, pt_k4_crib_cal, dp, None, compute_marginals_n=0)
        r_sev = eval_two_text_batch(ct_shuf_eval, pt_k4_crib_eval, dp, None, compute_marginals_n=80)
        r_per = eval_two_text_batch(ct_ctrl_per, pt_ctrl, dp, None, compute_marginals_n=0)
        r_fc = eval_two_text_batch(ct_ctrl_fc, pt_ctrl, dp, None, compute_marginals_n=0)
        r_rev = eval_two_text_batch(ct_ctrl_rev, pt_ctrl, dp, None, compute_marginals_n=0)

        # Author-cluster uncertainty intervals on POWER_EN (6 authors) & CONFIRM_EN_UNLIKE (4 authors)
        def cluster_summary(vals: np.ndarray, book_ids: np.ndarray, blist: list[dict[str, Any]]) -> list[dict[str, Any]]:
            rows = []
            for bi, b in enumerate(blist):
                sub = vals[book_ids == bi]
                rows.append({
                    "author": b["author"],
                    "title": b["title"],
                    "n": int(len(sub)),
                    "mean": round(float(np.mean(sub)), 4),
                    "std": round(float(np.std(sub, ddof=1)), 4),
                })
            return rows

        # Splice-boundary penalty (mean log2 P(C, BC) and log2 P(ENE | C, BC) shift)
        splice_penalty = {
            "clean_vs_spliced_raw_log2_p_c_bc_diff": round(float(np.mean(r_spl_raw["log2_p_c_bc"] - r_clean["log2_p_c_bc"])), 4),
            "clean_vs_spliced_raw_ene_diff": round(float(np.mean(r_spl_raw["log2_p_ene_given_c_bc"] - r_clean["log2_p_ene_given_c_bc"])), 4),
            "spliced_reset_vs_raw_log2_p_c_bc_diff": round(float(np.mean(r_spl_rst["log2_p_c_bc"] - r_spl_raw["log2_p_c_bc"])), 4),
            "spliced_reset_vs_raw_ene_diff": round(float(np.mean(r_spl_rst["log2_p_ene_given_c_bc"] - r_spl_raw["log2_p_ene_given_c_bc"])), 4),
        }

        # Pure ciphertext-only detection AUC (log2 P(C), ZERO cribs!)
        ct_only_auc = {
            "clean_vs_k4_shuffle": roc_auc_and_power(r_clean["max_log2_p_c"], r_sev["max_log2_p_c"]),
            "unlike_vs_k4_shuffle": roc_auc_and_power(r_unlike["max_log2_p_c"], r_sev["max_log2_p_c"]),
            "clean_vs_fixed_comp_en": roc_auc_and_power(r_clean["max_log2_p_c"], r_fc["max_log2_p_c"]),
            "clean_vs_en_reversed": roc_auc_and_power(r_clean["max_log2_p_c"], r_rev["max_log2_p_c"]),
            "clean_vs_periodic_kw": roc_auc_and_power(r_clean["max_log2_p_c"], r_per["max_log2_p_c"]),
        }

        # Two-stage gates (ranked by log2 P(C, BC) -> holdout log2 P(ENE | C, BC))
        gates_vs_shuf = {
            "clean_prose_power": heldout_gate_metrics(
                r_clean["log2_p_c_bc"], r_clean["log2_p_ene_given_c_bc"],
                r_scal["log2_p_c_bc"], r_scal["log2_p_ene_given_c_bc"],
                r_sev["log2_p_c_bc"], r_sev["log2_p_ene_given_c_bc"],
            ),
            "planted_crib_raw": heldout_gate_metrics(
                r_spl_raw["log2_p_c_bc"], r_spl_raw["log2_p_ene_given_c_bc"],
                r_scal["log2_p_c_bc"], r_scal["log2_p_ene_given_c_bc"],
                r_sev["log2_p_c_bc"], r_sev["log2_p_ene_given_c_bc"],
            ),
            "planted_crib_splice_reset": heldout_gate_metrics(
                r_spl_rst["log2_p_c_bc"], r_spl_rst["log2_p_ene_given_c_bc"],
                r_scal["log2_p_c_bc"], r_scal["log2_p_ene_given_c_bc"],
                r_sev["log2_p_c_bc"], r_sev["log2_p_ene_given_c_bc"],
            ),
            "unlike_register_clean": heldout_gate_metrics(
                r_unlike["log2_p_c_bc"], r_unlike["log2_p_ene_given_c_bc"],
                r_scal["log2_p_c_bc"], r_scal["log2_p_ene_given_c_bc"],
                r_sev["log2_p_c_bc"], r_sev["log2_p_ene_given_c_bc"],
            ),
        }

        vs_other_controls = {
            "clean_vs_fixed_comp_en_rank_auc": roc_auc_and_power(r_clean["log2_p_c_bc"], r_fc["log2_p_c_bc"])["auc"],
            "clean_vs_en_reversed_rank_auc": roc_auc_and_power(r_clean["log2_p_c_bc"], r_rev["log2_p_c_bc"])["auc"],
            "clean_vs_periodic_kw_rank_auc": roc_auc_and_power(r_clean["log2_p_c_bc"], r_per["log2_p_c_bc"])["auc"],
            "clean_vs_periodic_kw_hold_auc": roc_auc_and_power(r_clean["log2_p_ene_given_c_bc"], r_per["log2_p_ene_given_c_bc"])["auc"],
        }

        results_by_engine[eng_name] = {
            "elapsed_sec": round(time.perf_counter() - t_e0, 3),
            "model_recovery_acc": {
                "clean_prose": round(float(np.mean(r_clean["best_m"] == m_pos)), 5),
                "planted_crib_raw": round(float(np.mean(r_spl_raw["best_m"] == m_pos)), 5),
                "unlike_register": round(float(np.mean(r_unlike["best_m"] == m_unlike)), 5),
            },
            "ct_only_unconditioned_auc": ct_only_auc,
            "gates_vs_k4_shuffle": gates_vs_shuf,
            "vs_other_controls": vs_other_controls,
            "splice_penalty": splice_penalty,
            "heldout_marginals": {
                "clean_prose": r_clean["heldout_marginals_summary"],
                "planted_crib_raw": r_spl_raw["heldout_marginals_summary"],
                "planted_crib_splice_reset": r_spl_rst["heldout_marginals_summary"],
                "unlike_register": r_unlike["heldout_marginals_summary"],
                "k4_shuffle": r_sev["heldout_marginals_summary"],
            },
            "author_clusters_log2_p_c_bc": {
                "power_en": cluster_summary(r_clean["log2_p_c_bc"], pb_clean, power_books),
                "confirm_en_unlike": cluster_summary(r_unlike["log2_p_c_bc"], pb_unlike, unlike_books),
            },
        }
        print(f"=== {eng_name} ({results_by_engine[eng_name]['elapsed_sec']} s) ===")
        print(f"  CT-only (0 cribs) AUC vs shuffle={ct_only_auc['clean_vs_k4_shuffle']['auc']:.5f} (TPR@1%={ct_only_auc['clean_vs_k4_shuffle']['tpr_alpha01']:.3f}) | "
              f"vs revEN={ct_only_auc['clean_vs_en_reversed']['auc']:.5f} | vs periodic={ct_only_auc['clean_vs_periodic_kw']['auc']:.5f}")
        print(f"  Conj TPR vs shuf: clean={gates_vs_shuf['clean_prose_power']['conj_tpr']:.3f}, "
              f"spliced_raw={gates_vs_shuf['planted_crib_raw']['conj_tpr']:.3f}, "
              f"spliced_rst={gates_vs_shuf['planted_crib_splice_reset']['conj_tpr']:.3f}, "
              f"unlike={gates_vs_shuf['unlike_register_clean']['conj_tpr']:.3f}")
        print(f"  Heldout marginals (clean): top1={r_clean['heldout_marginals_summary']['mean_top1_rate']:.4f}, "
              f"logloss={r_clean['heldout_marginals_summary']['mean_log_loss_bits']:.3f} b/c "
              f"(shuf top1={r_sev['heldout_marginals_summary']['mean_top1_rate']:.4f}, logloss={r_sev['heldout_marginals_summary']['mean_log_loss_bits']:.3f})")

    # Paired key-only Order-2 detector on the EXACT same datasets
    ko_clean = eval_key_only_order2_batch(ct_clean, pt_clean, m2)
    ko_spl = eval_key_only_order2_batch(ct_spliced, pt_spliced, m2)
    ko_unlike = eval_key_only_order2_batch(ct_unlike, pt_unlike, m2)
    ko_scal = eval_key_only_order2_batch(ct_shuf_cal, pt_k4_crib_cal, m2)
    ko_sev = eval_key_only_order2_batch(ct_shuf_eval, pt_k4_crib_eval, m2)
    ko_per = eval_key_only_order2_batch(ct_ctrl_per, pt_ctrl, m2)
    ko_rev = eval_key_only_order2_batch(ct_ctrl_rev, pt_ctrl, m2)
    ko_fc = eval_key_only_order2_batch(ct_ctrl_fc, pt_ctrl, m2)

    key_only_summary = {
        "model_recovery_acc_clean": round(float(np.mean(ko_clean["best_m"] == m_pos)), 5),
        "gates_vs_k4_shuffle": {
            "clean_prose_power": heldout_gate_metrics(
                ko_clean["t_rank"], ko_clean["t_holdout"],
                ko_scal["t_rank"], ko_scal["t_holdout"],
                ko_sev["t_rank"], ko_sev["t_holdout"],
            ),
            "planted_crib_raw": heldout_gate_metrics(
                ko_spl["t_rank"], ko_spl["t_holdout"],
                ko_scal["t_rank"], ko_scal["t_holdout"],
                ko_sev["t_rank"], ko_sev["t_holdout"],
            ),
            "unlike_register_clean": heldout_gate_metrics(
                ko_unlike["t_rank"], ko_unlike["t_holdout"],
                ko_scal["t_rank"], ko_scal["t_holdout"],
                ko_sev["t_rank"], ko_sev["t_holdout"],
            ),
        },
        "vs_other_controls": {
            "clean_vs_fixed_comp_en_rank_auc": roc_auc_and_power(ko_clean["t_rank"], ko_fc["t_rank"])["auc"],
            "clean_vs_en_reversed_rank_auc": roc_auc_and_power(ko_clean["t_rank"], ko_rev["t_rank"])["auc"],
            "clean_vs_periodic_kw_rank_auc": roc_auc_and_power(ko_clean["t_rank"], ko_per["t_rank"])["auc"],
        },
    }
    print("=== KEY-ONLY ORDER-2 BASELINE (PAIRED ON IDENTICAL CIPHERTEXTS) ===")
    print(f"  Conj TPR vs shuf: clean={key_only_summary['gates_vs_k4_shuffle']['clean_prose_power']['conj_tpr']:.3f}, "
          f"spliced={key_only_summary['gates_vs_k4_shuffle']['planted_crib_raw']['conj_tpr']:.3f} | "
          f"vs revEN rank AUC={key_only_summary['vs_other_controls']['clean_vs_en_reversed_rank_auc']:.5f} | "
          f"vs periodic rank AUC={key_only_summary['vs_other_controls']['clean_vs_periodic_kw_rank_auc']:.5f}")

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "denominators": {"N_POS": N_POS, "N_CAL_SHUF": N_CAL, "N_EVAL_SHUF": N_EVAL, "N_CTRL": N_CTRL},
        "two_text_engines": results_by_engine,
        "paired_key_only_order2": key_only_summary,
    }
    (TWO_DIR / "stage1_calibration_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Freeze protocol_frozen.json strictly BEFORE real K4 evaluation
    spec_sha = hashlib.sha256((TWO_DIR / "SPEC.md").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    proto = {
        "frozen_at_jst": datetime.now(JST).isoformat(),
        "spec_sha256": spec_sha,
        "direct_models": [f"{a}/{m}" for a, m in IDENTITY_MODELS],
        "common_adjacency_route_family": "48 rk_then_trans maps x 8 variants = 384 models",
        "ranking_metric": "log2 P(C, BC)",
        "holdout_metric": "log2 P(ENE | C, BC) = log2 P(C, BC, ENE) - log2 P(C, BC)",
        "survival_rule": "p(log2 P(C, BC)) <= 0.01 AND p(log2 P(ENE | C, BC)) <= 0.01 vs ctrl_k4_shuffle",
        "seeds": {"SEED_STAGE1": SEED_STAGE1, "SEED_STAGE2_K4_SHUF": 2026120762},
        "real_k4_evaluated": False,
    }
    (TWO_DIR / "protocol_frozen.json").write_text(
        json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Stage 1 complete in {elapsed} s -> protocol_frozen.json written (real_k4_evaluated=False)")


if __name__ == "__main__":
    main()
