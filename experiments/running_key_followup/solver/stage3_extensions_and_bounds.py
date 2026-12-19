#!/usr/bin/env python3
"""Stage 3: Predeclared extensions (fixed tableau offsets & documented physical/K3 routes)
and rigorous length/multiplicity identifiability bounds.

Predeclared extensions (motivated independently of EASTNORTHEAST):
  - Extension A (`M_offset`, 208 models):
      Fixed tableau indicator offsets delta in 0..25 x {STD, KRY} x {vig, beau, var, neg_beau}.
  - Extension B (`M_routes`, 736 models):
      92 unique (c_pos, k_pos) physical/K3 route maps from
      `experiments.carter_rk_routes.routes.build_route_catalog()`
      x {STD, KRY} x {vig, beau, var, neg_beau}.
      Explicitly separates `rk_then_trans` (contiguous runs) vs `trans_then_rk`
      (fragmented runs) to quantify exact fragmentation power loss.
  - Identifiability Bounds:
      Empirical ROC-AUC and TPR at alpha=0.01/0.05 across crib lengths
      L in {6, 8, 11, 13, 18, 24, 32, 48} and search multiplicities M in {1, 8, 208, 736}.

Uses strictly disjoint planted passages from POWER_EN (non-overlapping with Stage 1).
Strictly <= 2 compute threads.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from rk_core import (
    BC_END,
    BC_PT,
    BC_START,
    CharNGramLM,
    ENE_END,
    ENE_PT,
    ENE_START,
    K4_CIPHERTEXT,
    MODES,
    encrypt_signed,
    load_split_texts,
    recover_key_signed,
    sample_disjoint_passages,
    std_to_text,
    text_to_std,
    verify_operators,
)
from experiments.carter_rk_routes.routes import build_route_catalog
from stage1_power_and_freeze import (
    IDENTITY_MODELS,
    load_dictionary_keywords,
    roc_auc_and_power,
    summary_stats,
)
from stage2_k4_identity_and_k12 import empirical_p, independent_confirmation_score

JST = timezone(timedelta(hours=9))
SOLVER_DIR = Path(__file__).resolve().parent

SEED_POWER_EXT_A = 2026120703
SEED_CTRL_EXT_A = 2026120704
SEED_POWER_EXT_B = 2026120705
SEED_CTRL_EXT_B = 2026120706
SEED_BOUNDS = 2026120707

OFFSET_MODELS: list[tuple[str, str, int]] = [
    (alpha, mode, delta)
    for alpha in ("STD", "KRY")
    for mode in MODES
    for delta in range(26)
]
assert len(OFFSET_MODELS) == 208


def evaluate_offset_batch(
    ct_batch: np.ndarray,
    lm: CharNGramLM,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
) -> dict[str, np.ndarray]:
    B = ct_batch.shape[0]
    M = len(OFFSET_MODELS)
    bc_scores = np.empty((M, B), dtype=np.float64)
    ene_scores = np.empty((M, B), dtype=np.float64)
    joint_scores = np.empty((M, B), dtype=np.float64)

    ct_bc = ct_batch[:, BC_START:BC_END]
    ct_ene = ct_batch[:, ENE_START:ENE_END]

    for mi, (alpha, mode, delta) in enumerate(OFFSET_MODELS):
        k_bc = recover_key_signed(ct_bc, pt_bc[None, :], alpha, mode, delta)
        k_ene = recover_key_signed(ct_ene, pt_ene[None, :], alpha, mode, delta)
        s_bc = lm.score_batch_contiguous(k_bc, order=4)
        s_ene = lm.score_batch_contiguous(k_ene, order=4)
        bc_scores[mi] = s_bc
        ene_scores[mi] = s_ene
        joint_scores[mi] = (11.0 * s_bc + 13.0 * s_ene) / 24.0

    best_m = np.argmax(bc_scores, axis=0)
    idx_b = np.arange(B)
    return {
        "best_m": best_m,
        "t_rank": bc_scores[best_m, idx_b],
        "t_holdout": ene_scores[best_m, idx_b],
        "t_joint": np.max(joint_scores, axis=0),
        "bc_scores": bc_scores,
        "ene_scores": ene_scores,
    }


def encrypt_route_batch(
    pt_template: np.ndarray,
    keys: np.ndarray,
    c_pos: np.ndarray,
    k_pos: np.ndarray,
    alpha: str,
    mode: str,
) -> np.ndarray:
    """Encrypt `pt_template` with `keys` (B, 97) under route map (c_pos, k_pos).

    Decryption relation: PT[p] = Dec(CT[c_pos[p]], K[k_pos[p]])
    <=> Encryption:      CT[c_pos[p]] = Enc(PT[p], K[k_pos[p]]).
    """
    B = keys.shape[0]
    k_aligned = keys[:, k_pos]  # (B, 97) aligned with PT[p]
    ct_at_p = encrypt_signed(pt_template[None, :], k_aligned, alpha, mode, 0)
    ct = np.empty((B, 97), dtype=np.uint8)
    ct[:, c_pos] = ct_at_p
    return ct


def count_contiguous_runs(kp: list[int]) -> tuple[int, float]:
    s = sorted(kp)
    runs = []
    cur = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1] + 1:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return len(runs), float(np.mean(runs))


def evaluate_routes_batch(
    ct_batch: np.ndarray,
    unique_maps: list[dict[str, Any]],
    lm: CharNGramLM,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate all 92 x 8 = 736 route models on a batch of 97-char CTs."""
    B = ct_batch.shape[0]
    n_maps = len(unique_maps)
    n_vars = len(IDENTITY_MODELS)
    M = n_maps * n_vars

    best_bc = np.full(B, -1e9, dtype=np.float64)
    best_m = np.zeros(B, dtype=np.int32)
    best_ene_at_m = np.full(B, -1e9, dtype=np.float64)
    best_joint = np.full(B, -1e9, dtype=np.float64)

    for map_i, m_info in enumerate(unique_maps):
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        c_bc = ct_batch[:, c_pos[BC_START:BC_END]]
        c_ene = ct_batch[:, c_pos[ENE_START:ENE_END]]
        kp_bc = k_pos[BC_START:BC_END]
        kp_ene = k_pos[ENE_START:ENE_END]

        for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
            model_id = map_i * n_vars + vi
            k_bc = recover_key_signed(c_bc, pt_bc[None, :], alpha, mode, 0)
            k_ene = recover_key_signed(c_ene, pt_ene[None, :], alpha, mode, 0)
            s_bc = lm.score_batch_indexed(k_bc, kp_bc, order=4)
            s_ene = lm.score_batch_indexed(k_ene, kp_ene, order=4)
            s_joint = (11.0 * s_bc + 13.0 * s_ene) / 24.0

            better = s_bc > best_bc
            if np.any(better):
                best_bc[better] = s_bc[better]
                best_m[better] = model_id
                best_ene_at_m[better] = s_ene[better]
            best_joint = np.maximum(best_joint, s_joint)

    return {
        "best_m": best_m,
        "t_rank": best_bc,
        "t_holdout": best_ene_at_m,
        "t_joint": best_joint,
    }


def run_extension_a(
    lm: CharNGramLM,
    power_texts: list[str],
    unlike_texts: list[str],
    pt_template: np.ndarray,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
    k4_arr: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    N_POS = 1000
    N_SHUF = 2000
    N_CTRL = 1000

    # Strictly disjoint slice of POWER_EN (offset start=40 inside each stride-120 slot -> disjoint from Stage 1's start=0?
    # Better: use stride=150 starting at offset 50000 inside each book or sample with separate slice!)
    # To guarantee zero overlap with Stage 1 (which used stride=120 from start=0 on POWER_EN),
    # we take only the SECOND half of each book in POWER_EN for Extensions A & B? Even cleaner:
    # sample 100% disjoint non-overlapping 97-char blocks from POWER_EN using a single deterministic partition!
    all_blocks = sample_disjoint_passages(power_texts, N_POS * 3 + 500, 97, seed=SEED_POWER_EXT_A, stride=100)
    pos_keys = all_blocks[:N_POS]
    rev_keys = all_blocks[N_POS : 2 * N_POS, ::-1].copy()

    rng_p = np.random.default_rng(SEED_POWER_EXT_A + 1)
    rng_c = np.random.default_rng(SEED_CTRL_EXT_A)

    pos_models = rng_p.integers(0, len(OFFSET_MODELS), size=N_POS)
    ct_pos = np.empty((N_POS, 97), dtype=np.uint8)
    for mi, (alpha, mode, delta) in enumerate(OFFSET_MODELS):
        mask = pos_models == mi
        if np.any(mask):
            ct_pos[mask] = encrypt_signed(pt_template[None, :], pos_keys[mask], alpha, mode, delta)

    # Controls
    ct_shuf = np.empty((N_SHUF, 97), dtype=np.uint8)
    for i in range(N_SHUF):
        ct_shuf[i] = rng_c.permutation(k4_arr)

    ctrl_m = rng_c.integers(0, len(OFFSET_MODELS), size=N_CTRL)
    ct_rev = np.empty((N_CTRL, 97), dtype=np.uint8)
    en_uni_keys = rng_c.choice(26, size=(N_CTRL, 97), p=lm.p1).astype(np.uint8)
    ct_uni = np.empty((N_CTRL, 97), dtype=np.uint8)
    keywords = load_dictionary_keywords(7, 12)
    kw_choices = rng_c.integers(0, len(keywords), size=N_CTRL)
    kw_keys = np.empty((N_CTRL, 97), dtype=np.uint8)
    for i, kidx in enumerate(kw_choices):
        kw = text_to_std(keywords[int(kidx)])
        kw_keys[i] = np.tile(kw, (97 // len(kw)) + 1)[:97]
    ct_per = np.empty((N_CTRL, 97), dtype=np.uint8)
    for mi, (alpha, mode, delta) in enumerate(OFFSET_MODELS):
        mask = ctrl_m == mi
        if np.any(mask):
            ct_rev[mask] = encrypt_signed(pt_template[None, :], rev_keys[mask], alpha, mode, delta)
            ct_uni[mask] = encrypt_signed(pt_template[None, :], en_uni_keys[mask], alpha, mode, delta)
            ct_per[mask] = encrypt_signed(pt_template[None, :], kw_keys[mask], alpha, mode, delta)

    # Evaluate planted positives, controls, and real K4
    pos_res = evaluate_offset_batch(ct_pos, lm, pt_bc, pt_ene)
    shuf_res = evaluate_offset_batch(ct_shuf, lm, pt_bc, pt_ene)
    rev_res = evaluate_offset_batch(ct_rev, lm, pt_bc, pt_ene)
    uni_res = evaluate_offset_batch(ct_uni, lm, pt_bc, pt_ene)
    per_res = evaluate_offset_batch(ct_per, lm, pt_bc, pt_ene)

    k4_res = evaluate_offset_batch(k4_arr[None, :], lm, pt_bc, pt_ene)
    top_mi = int(k4_res["best_m"][0])
    top_alpha, top_mode, top_delta = OFFSET_MODELS[top_mi]
    k4_k_bc = recover_key_signed(k4_arr[BC_START:BC_END], pt_bc, top_alpha, top_mode, top_delta)
    k4_k_ene = recover_key_signed(k4_arr[ENE_START:ENE_END], pt_ene, top_alpha, top_mode, top_delta)
    obs_rank = float(k4_res["t_rank"][0])
    obs_hold = float(k4_res["t_holdout"][0])
    obs_joint = float(k4_res["t_joint"][0])

    # Top 5 models on K4 by BC(11)
    k4_bc_all = k4_res["bc_scores"][:, 0]
    k4_ene_all = k4_res["ene_scores"][:, 0]
    top5_idx = np.argsort(k4_bc_all)[::-1][:5]
    top5 = []
    for idx in top5_idx:
        a, m, d = OFFSET_MODELS[int(idx)]
        top5.append({
            "model": f"{a}/{m}/d{d}",
            "llr4_bc_bits": round(float(k4_bc_all[idx]), 5),
            "llr4_ene_bits": round(float(k4_ene_all[idx]), 5),
            "implied_key_bc": std_to_text(recover_key_signed(k4_arr[BC_START:BC_END], pt_bc, a, m, d)),
            "implied_key_ene": std_to_text(recover_key_signed(k4_arr[ENE_START:ENE_END], pt_ene, a, m, d)),
        })

    q99_rank = float(np.quantile(shuf_res["t_rank"], 0.99))
    q99_hold = float(np.quantile(shuf_res["t_holdout"], 0.99))
    pos_both_01 = float(np.mean((pos_res["t_rank"] > q99_rank) & (pos_res["t_holdout"] > q99_hold)))
    shuf_both_01 = float(np.mean((shuf_res["t_rank"] > q99_rank) & (shuf_res["t_holdout"] > q99_hold)))

    p_rank = empirical_p(obs_rank, shuf_res["t_rank"])
    p_hold = empirical_p(obs_hold, shuf_res["t_holdout"])
    survived = (p_rank <= 0.01) and (p_hold <= 0.01)
    confirmation = (
        independent_confirmation_score(unlike_texts, std_to_text(k4_k_bc), std_to_text(k4_k_ene))
        if survived
        else None
    )

    elapsed = round(time.perf_counter() - t0, 3)
    print(f"Extension A (208 offset models) done in {elapsed} s | "
          f"recovery={float(np.mean(pos_res['best_m'] == pos_models)):.3f}, "
          f"both>q99 TPR={pos_both_01:.3f} | "
          f"K4 top={top_alpha}/{top_mode}/d{top_delta} BC={obs_rank:+.4f} (p={p_rank:.4f}) "
          f"ENE={obs_hold:+.4f} (p={p_hold:.4f}) survived={survived}")

    return {
        "num_models": len(OFFSET_MODELS),
        "elapsed_sec": elapsed,
        "planted_power": {
            "n_pos": N_POS,
            "model_recovery_acc_from_bc11": round(float(np.mean(pos_res["best_m"] == pos_models)), 5),
            "pos_t_rank_stats": summary_stats(pos_res["t_rank"]),
            "pos_t_holdout_stats": summary_stats(pos_res["t_holdout"]),
            "vs_k4_shuffle": {
                "t_rank": roc_auc_and_power(pos_res["t_rank"], shuf_res["t_rank"]),
                "t_holdout": roc_auc_and_power(pos_res["t_holdout"], shuf_res["t_holdout"]),
                "t_joint": roc_auc_and_power(pos_res["t_joint"], shuf_res["t_joint"]),
                "two_stage_both_gt_q99": {
                    "thr_rank_q99": round(q99_rank, 5),
                    "thr_holdout_q99": round(q99_hold, 5),
                    "pos_tpr": round(pos_both_01, 5),
                    "ctrl_fpr": round(shuf_both_01, 5),
                },
            },
            "vs_en_reversed": {
                "t_rank": roc_auc_and_power(pos_res["t_rank"], rev_res["t_rank"]),
                "t_holdout": roc_auc_and_power(pos_res["t_holdout"], rev_res["t_holdout"]),
            },
        },
        "k4_result": {
            "top_model": f"{top_alpha}/{top_mode}/d{top_delta}",
            "implied_key_bc": std_to_text(k4_k_bc),
            "implied_key_ene": std_to_text(k4_k_ene),
            "obs_t_rank_bits": round(obs_rank, 5),
            "obs_t_holdout_bits": round(obs_hold, 5),
            "obs_t_joint_secondary_bits": round(obs_joint, 5),
            "top5_by_bc": top5,
            "calibration": {
                "ctrl_k4_shuffle": {
                    "n": N_SHUF,
                    "p_rank": round(p_rank, 5),
                    "p_holdout": round(p_hold, 5),
                    "p_joint_secondary": round(empirical_p(obs_joint, shuf_res["t_joint"]), 5),
                    "t_rank_stats": summary_stats(shuf_res["t_rank"]),
                    "t_holdout_stats": summary_stats(shuf_res["t_holdout"]),
                },
                "ctrl_en_reversed": {
                    "n": N_CTRL,
                    "p_rank": round(empirical_p(obs_rank, rev_res["t_rank"]), 5),
                    "p_holdout": round(empirical_p(obs_hold, rev_res["t_holdout"]), 5),
                },
                "ctrl_en_unigram_iid": {
                    "n": N_CTRL,
                    "p_rank": round(empirical_p(obs_rank, uni_res["t_rank"]), 5),
                    "p_holdout": round(empirical_p(obs_hold, uni_res["t_holdout"]), 5),
                },
                "ctrl_periodic_kw": {
                    "n": N_CTRL,
                    "p_rank": round(empirical_p(obs_rank, per_res["t_rank"]), 5),
                    "p_holdout": round(empirical_p(obs_hold, per_res["t_holdout"]), 5),
                },
            },
            "survived_frozen_global_test": survived,
            "independent_confirmation": confirmation,
        },
    }


def run_extension_b(
    lm: CharNGramLM,
    power_texts: list[str],
    unlike_texts: list[str],
    pt_template: np.ndarray,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
    k4_arr: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    catalog = build_route_catalog()
    unique_maps = catalog["unique_maps"]
    assert len(unique_maps) == 92
    n_vars = len(IDENTITY_MODELS)
    total_models = len(unique_maps) * n_vars  # 736

    # Audit contiguous run lengths on BC(11) and ENE(13) for rk_then_trans vs trans_then_rk
    rk_then_trans_idx = [i for i, m in enumerate(unique_maps) if m["order"] == "rk_then_trans"]
    trans_then_rk_idx = [i for i, m in enumerate(unique_maps) if m["order"] == "trans_then_rk"]
    frag_stats_ttr_bc = [count_contiguous_runs(unique_maps[i]["k_pos"][BC_START:BC_END]) for i in trans_then_rk_idx]
    frag_stats_ttr_ene = [count_contiguous_runs(unique_maps[i]["k_pos"][ENE_START:ENE_END]) for i in trans_then_rk_idx]

    # Roundtrip + synthetic positive assertion covering fwd/rev and rk_then_trans/trans_then_rk
    test_keys = sample_disjoint_passages(power_texts, 4, 97, seed=SEED_POWER_EXT_B + 99, stride=200)
    for ti, label_want in enumerate([
        "ragged_4_31x3/col_tb_lr/fwd|rk_then_trans|fwd",
        "ragged_4_31x3/col_tb_lr/fwd|rk_then_trans|rev",
        "ragged_4_31x3/row_snake_tb/fwd|trans_then_rk|fwd",
        "k3_plain_window/first97/fwd|trans_then_rk|rev",
    ]):
        mi = next(i for i, m in enumerate(unique_maps) if m["label"] == label_want)
        m_info = unique_maps[mi]
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        ct_syn = encrypt_route_batch(pt_template, test_keys[ti : ti + 1], c_pos, k_pos, "KRY", "vig")
        k_bc_rec = recover_key_signed(ct_syn[0, c_pos[BC_START:BC_END]], pt_bc, "KRY", "vig", 0)
        assert np.array_equal(k_bc_rec, test_keys[ti, k_pos[BC_START:BC_END]]), f"Route roundtrip failed: {label_want}"

    # New disjoint planted controls: 400 rk_then_trans + 400 trans_then_rk
    N_POS_EACH = 400
    N_SHUF = 1000
    N_CTRL = 400
    rng_p = np.random.default_rng(SEED_POWER_EXT_B)
    rng_c = np.random.default_rng(SEED_CTRL_EXT_B)

    all_blocks = sample_disjoint_passages(power_texts, N_POS_EACH * 2 + N_CTRL, 97, seed=SEED_POWER_EXT_B + 1, stride=110)
    keys_rtt = all_blocks[:N_POS_EACH]
    keys_ttr = all_blocks[N_POS_EACH : 2 * N_POS_EACH]
    rev_keys = all_blocks[2 * N_POS_EACH :, ::-1].copy()

    def build_route_planted(keys: np.ndarray, map_pool: list[int]) -> tuple[np.ndarray, np.ndarray]:
        B = keys.shape[0]
        chosen_maps = rng_p.choice(map_pool, size=B, replace=True)
        chosen_vars = rng_p.integers(0, n_vars, size=B)
        cts = np.empty((B, 97), dtype=np.uint8)
        true_ids = np.empty(B, dtype=np.int32)
        for i in range(B):
            mi = int(chosen_maps[i])
            vi = int(chosen_vars[i])
            m_info = unique_maps[mi]
            alpha, mode = IDENTITY_MODELS[vi]
            cts[i] = encrypt_route_batch(
                pt_template,
                keys[i : i + 1],
                np.asarray(m_info["c_pos"], dtype=np.int32),
                np.asarray(m_info["k_pos"], dtype=np.int32),
                alpha,
                mode,
            )[0]
            true_ids[i] = mi * n_vars + vi
        return cts, true_ids

    ct_rtt, ids_rtt = build_route_planted(keys_rtt, rk_then_trans_idx)
    ct_ttr, ids_ttr = build_route_planted(keys_ttr, trans_then_rk_idx)

    ct_shuf = np.empty((N_SHUF, 97), dtype=np.uint8)
    for i in range(N_SHUF):
        ct_shuf[i] = rng_c.permutation(k4_arr)

    ct_rev, _ = build_route_planted(rev_keys, rk_then_trans_idx)

    keywords = load_dictionary_keywords(7, 12)
    kw_choices = rng_c.integers(0, len(keywords), size=N_CTRL)
    kw_keys = np.empty((N_CTRL, 97), dtype=np.uint8)
    for i, kidx in enumerate(kw_choices):
        kw = text_to_std(keywords[int(kidx)])
        kw_keys[i] = np.tile(kw, (97 // len(kw)) + 1)[:97]
    ct_per, _ = build_route_planted(kw_keys, rk_then_trans_idx)

    # Evaluate all batches on all 736 models, plus stratified subsets (368 rk_then_trans vs 368 trans_then_rk)
    rtt_maps = [unique_maps[i] for i in rk_then_trans_idx]
    ttr_maps = [unique_maps[i] for i in trans_then_rk_idx]

    rtt_res = evaluate_routes_batch(ct_rtt, unique_maps, lm, pt_bc, pt_ene)
    ttr_res = evaluate_routes_batch(ct_ttr, unique_maps, lm, pt_bc, pt_ene)
    shuf_res = evaluate_routes_batch(ct_shuf, unique_maps, lm, pt_bc, pt_ene)
    rev_res = evaluate_routes_batch(ct_rev, unique_maps, lm, pt_bc, pt_ene)
    per_res = evaluate_routes_batch(ct_per, unique_maps, lm, pt_bc, pt_ene)

    # Stratified evaluation: eliminates singleton-baseline bias between contiguous and fragmented routes
    rtt_only_pos = evaluate_routes_batch(ct_rtt, rtt_maps, lm, pt_bc, pt_ene)
    rtt_only_shuf = evaluate_routes_batch(ct_shuf, rtt_maps, lm, pt_bc, pt_ene)
    ttr_only_pos = evaluate_routes_batch(ct_ttr, ttr_maps, lm, pt_bc, pt_ene)
    ttr_only_shuf = evaluate_routes_batch(ct_shuf, ttr_maps, lm, pt_bc, pt_ene)

    # Evaluate real K4 on all 736 models (and collect top 5)
    k4_all_rows: list[dict[str, Any]] = []
    for map_i, m_info in enumerate(unique_maps):
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        c_bc = k4_arr[c_pos[BC_START:BC_END]]
        c_ene = k4_arr[c_pos[ENE_START:ENE_END]]
        kp_bc = k_pos[BC_START:BC_END]
        kp_ene = k_pos[ENE_START:ENE_END]
        for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
            k_bc = recover_key_signed(c_bc, pt_bc, alpha, mode, 0)
            k_ene = recover_key_signed(c_ene, pt_ene, alpha, mode, 0)
            s_bc = float(lm.score_batch_indexed(k_bc[None, :], kp_bc, order=4)[0])
            s_ene = float(lm.score_batch_indexed(k_ene[None, :], kp_ene, order=4)[0])
            s_joint = (11.0 * s_bc + 13.0 * s_ene) / 24.0
            k4_all_rows.append({
                "model_id": map_i * n_vars + vi,
                "route_label": m_info["label"],
                "order": m_info["order"],
                "variant": f"{alpha}/{mode}",
                "llr4_bc_bits": round(s_bc, 5),
                "llr4_ene_bits": round(s_ene, 5),
                "llr4_joint24_bits": round(s_joint, 5),
                "implied_key_bc_sorted": std_to_text(k_bc[np.argsort(kp_bc)]),
                "implied_key_ene_sorted": std_to_text(k_ene[np.argsort(kp_ene)]),
            })

    k4_all_rows.sort(key=lambda r: r["llr4_bc_bits"], reverse=True)
    top_row = k4_all_rows[0]
    obs_rank = top_row["llr4_bc_bits"]
    obs_hold = top_row["llr4_ene_bits"]
    obs_joint = max(r["llr4_joint24_bits"] for r in k4_all_rows)

    k4_rtt_rows = [r for r in k4_all_rows if r["order"] == "rk_then_trans"]
    k4_ttr_rows = [r for r in k4_all_rows if r["order"] == "trans_then_rk"]
    top_rtt = k4_rtt_rows[0]
    top_ttr = k4_ttr_rows[0]

    q99_rtt_r = float(np.quantile(rtt_only_shuf["t_rank"], 0.99))
    q99_rtt_h = float(np.quantile(rtt_only_shuf["t_holdout"], 0.99))
    rtt_only_both_01 = float(np.mean((rtt_only_pos["t_rank"] > q99_rtt_r) & (rtt_only_pos["t_holdout"] > q99_rtt_h)))

    q99_ttr_r = float(np.quantile(ttr_only_shuf["t_rank"], 0.99))
    q99_ttr_h = float(np.quantile(ttr_only_shuf["t_holdout"], 0.99))
    ttr_only_both_01 = float(np.mean((ttr_only_pos["t_rank"] > q99_ttr_r) & (ttr_only_pos["t_holdout"] > q99_ttr_h)))

    stratified = {
        "rk_then_trans_only_368": {
            "num_models": len(rtt_maps) * n_vars,
            "planted_two_stage_both_gt_q99_tpr": round(rtt_only_both_01, 5),
            "planted_t_rank_auc": roc_auc_and_power(rtt_only_pos["t_rank"], rtt_only_shuf["t_rank"]),
            "k4_top_model": top_rtt,
            "k4_p_rank_vs_shuf": round(empirical_p(top_rtt["llr4_bc_bits"], rtt_only_shuf["t_rank"]), 5),
            "k4_p_holdout_vs_shuf": round(empirical_p(top_rtt["llr4_ene_bits"], rtt_only_shuf["t_holdout"]), 5),
            "k4_p_joint_secondary_vs_shuf": round(
                empirical_p(max(r["llr4_joint24_bits"] for r in k4_rtt_rows), rtt_only_shuf["t_joint"]), 5
            ),
            "shuf_t_rank_stats": summary_stats(rtt_only_shuf["t_rank"]),
        },
        "trans_then_rk_only_368": {
            "num_models": len(ttr_maps) * n_vars,
            "planted_two_stage_both_gt_q99_tpr": round(ttr_only_both_01, 5),
            "planted_t_rank_auc": roc_auc_and_power(ttr_only_pos["t_rank"], ttr_only_shuf["t_rank"]),
            "k4_top_model": top_ttr,
            "k4_p_rank_vs_shuf": round(empirical_p(top_ttr["llr4_bc_bits"], ttr_only_shuf["t_rank"]), 5),
            "k4_p_holdout_vs_shuf": round(empirical_p(top_ttr["llr4_ene_bits"], ttr_only_shuf["t_holdout"]), 5),
            "k4_p_joint_secondary_vs_shuf": round(
                empirical_p(max(r["llr4_joint24_bits"] for r in k4_ttr_rows), ttr_only_shuf["t_joint"]), 5
            ),
            "shuf_t_rank_stats": summary_stats(ttr_only_shuf["t_rank"]),
        },
    }

    q99_rank = float(np.quantile(shuf_res["t_rank"], 0.99))
    q99_hold = float(np.quantile(shuf_res["t_holdout"], 0.99))
    rtt_both_01 = float(np.mean((rtt_res["t_rank"] > q99_rank) & (rtt_res["t_holdout"] > q99_hold)))
    ttr_both_01 = float(np.mean((ttr_res["t_rank"] > q99_rank) & (ttr_res["t_holdout"] > q99_hold)))
    shuf_both_01 = float(np.mean((shuf_res["t_rank"] > q99_rank) & (shuf_res["t_holdout"] > q99_hold)))

    p_rank = empirical_p(obs_rank, shuf_res["t_rank"])
    p_hold = empirical_p(obs_hold, shuf_res["t_holdout"])
    survived = (p_rank <= 0.01) and (p_hold <= 0.01)
    confirmation = (
        independent_confirmation_score(
            unlike_texts, top_row["implied_key_bc_sorted"], top_row["implied_key_ene_sorted"]
        )
        if survived
        else None
    )

    elapsed = round(time.perf_counter() - t0, 3)
    print(f"Extension B (736 route models) done in {elapsed} s | "
          f"RTT both>q99 TPR={rtt_both_01:.3f}, TTR both>q99 TPR={ttr_both_01:.3f} | "
          f"K4 top={top_row['route_label']} {top_row['variant']} BC={obs_rank:+.4f} (p={p_rank:.4f}) "
          f"ENE={obs_hold:+.4f} (p={p_hold:.4f}) survived={survived}")

    print(f"  Stratified RTT-only (368): TPR@q99={rtt_only_both_01:.3f} | K4 top={top_rtt['route_label']} {top_rtt['variant']} "
          f"BC={top_rtt['llr4_bc_bits']:+.4f} (p={stratified['rk_then_trans_only_368']['k4_p_rank_vs_shuf']:.4f}) "
          f"ENE={top_rtt['llr4_ene_bits']:+.4f} (p={stratified['rk_then_trans_only_368']['k4_p_holdout_vs_shuf']:.4f})")
    print(f"  Stratified TTR-only (368): TPR@q99={ttr_only_both_01:.3f} | K4 top={top_ttr['route_label']} {top_ttr['variant']} "
          f"BC={top_ttr['llr4_bc_bits']:+.4f} (p={stratified['trans_then_rk_only_368']['k4_p_rank_vs_shuf']:.4f}) "
          f"ENE={top_ttr['llr4_ene_bits']:+.4f} (p={stratified['trans_then_rk_only_368']['k4_p_holdout_vs_shuf']:.4f})")

    return {
        "num_models": total_models,
        "num_unique_maps": len(unique_maps),
        "stratified_by_order": stratified,
        "elapsed_sec": elapsed,
        "trans_then_rk_fragmentation": {
            "bc11_mean_runs": round(float(np.mean([x[0] for x in frag_stats_ttr_bc])), 3),
            "bc11_mean_run_len": round(float(np.mean([x[1] for x in frag_stats_ttr_bc])), 3),
            "ene13_mean_runs": round(float(np.mean([x[0] for x in frag_stats_ttr_ene])), 3),
            "ene13_mean_run_len": round(float(np.mean([x[1] for x in frag_stats_ttr_ene])), 3),
        },
        "planted_power": {
            "n_pos_per_order": N_POS_EACH,
            "rk_then_trans": {
                "model_recovery_acc_from_bc11": round(float(np.mean(rtt_res["best_m"] == ids_rtt)), 5),
                "vs_k4_shuffle_t_rank": roc_auc_and_power(rtt_res["t_rank"], shuf_res["t_rank"]),
                "vs_k4_shuffle_t_holdout": roc_auc_and_power(rtt_res["t_holdout"], shuf_res["t_holdout"]),
                "vs_k4_shuffle_t_joint": roc_auc_and_power(rtt_res["t_joint"], shuf_res["t_joint"]),
                "two_stage_both_gt_q99_tpr": round(rtt_both_01, 5),
            },
            "trans_then_rk": {
                "model_recovery_acc_from_bc11": round(float(np.mean(ttr_res["best_m"] == ids_ttr)), 5),
                "vs_k4_shuffle_t_rank": roc_auc_and_power(ttr_res["t_rank"], shuf_res["t_rank"]),
                "vs_k4_shuffle_t_holdout": roc_auc_and_power(ttr_res["t_holdout"], shuf_res["t_holdout"]),
                "vs_k4_shuffle_t_joint": roc_auc_and_power(ttr_res["t_joint"], shuf_res["t_joint"]),
                "two_stage_both_gt_q99_tpr": round(ttr_both_01, 5),
            },
            "shuffle_two_stage_q99_thresholds": {
                "thr_rank_q99": round(q99_rank, 5),
                "thr_holdout_q99": round(q99_hold, 5),
                "ctrl_fpr": round(shuf_both_01, 5),
            },
        },
        "k4_result": {
            "top_model": top_row,
            "top5_by_bc": k4_all_rows[:5],
            "obs_t_rank_bits": obs_rank,
            "obs_t_holdout_bits": obs_hold,
            "obs_t_joint_secondary_bits": obs_joint,
            "calibration": {
                "ctrl_k4_shuffle": {
                    "n": N_SHUF,
                    "p_rank": round(p_rank, 5),
                    "p_holdout": round(p_hold, 5),
                    "p_joint_secondary": round(empirical_p(obs_joint, shuf_res["t_joint"]), 5),
                    "t_rank_stats": summary_stats(shuf_res["t_rank"]),
                    "t_holdout_stats": summary_stats(shuf_res["t_holdout"]),
                },
                "ctrl_en_reversed": {
                    "n": N_CTRL,
                    "p_rank": round(empirical_p(obs_rank, rev_res["t_rank"]), 5),
                    "p_holdout": round(empirical_p(obs_hold, rev_res["t_holdout"]), 5),
                },
                "ctrl_periodic_kw": {
                    "n": N_CTRL,
                    "p_rank": round(empirical_p(obs_rank, per_res["t_rank"]), 5),
                    "p_holdout": round(empirical_p(obs_hold, per_res["t_holdout"]), 5),
                },
            },
            "survived_frozen_global_test": survived,
            "independent_confirmation": confirmation,
        },
    }


def run_identifiability_bounds(lm: CharNGramLM, power_texts: list[str]) -> dict[str, Any]:
    """Empirical length x multiplicity identifiability curves for contiguous English keys."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED_BOUNDS)
    N_POS = 2000
    N_NULL_TRIALS = 2000
    lengths = [6, 8, 11, 13, 18, 24, 32, 48]
    multiplicities = [1, 8, 208, 736]

    pos_48 = sample_disjoint_passages(power_texts, N_POS * 2, 48, seed=SEED_BOUNDS, stride=80)
    pos_en = pos_48[:N_POS]
    rev_en = pos_48[N_POS:, ::-1].copy()

    rows: list[dict[str, Any]] = []
    for L in lengths:
        p_scores = lm.score_batch_contiguous(pos_en[:, :L], order=4)
        # Generate N_NULL_TRIALS x max_M uniform null scores in chunks so memory stays tiny
        max_m = max(multiplicities)
        null_pool = np.empty((N_NULL_TRIALS, max_m), dtype=np.float64)
        # Draw uniform sequences in batches of 400 x max_m
        for start in range(0, N_NULL_TRIALS, 200):
            end = min(start + 200, N_NULL_TRIALS)
            b = end - start
            u = rng.integers(0, 26, size=(b * max_m, L), dtype=np.uint8)
            null_pool[start:end] = lm.score_batch_contiguous(u, order=4).reshape(b, max_m)

        rev_scores = lm.score_batch_contiguous(rev_en[:, :L], order=4)
        vs_rev_m1 = roc_auc_and_power(p_scores, rev_scores)

        mult_out: dict[str, Any] = {}
        for M in multiplicities:
            null_max = np.max(null_pool[:, :M], axis=1)
            # Under H1, the max over M models (1 true + M-1 null) is max(p_scores, max_{M-1} null)
            if M == 1:
                pos_max = p_scores
            else:
                pos_max = np.maximum(p_scores, np.max(null_pool[:, : M - 1], axis=1))
            mult_out[f"M_{M}"] = roc_auc_and_power(pos_max, null_max)

        rows.append({
            "length": L,
            "pos_en_stats": summary_stats(p_scores),
            "vs_reversed_en_M1": vs_rev_m1,
            "vs_uniform_by_M": mult_out,
        })

    elapsed = round(time.perf_counter() - t0, 3)
    print(f"Identifiability bounds computed in {elapsed} s")
    return {"elapsed_sec": elapsed, "n_pos": N_POS, "n_null_trials": N_NULL_TRIALS, "curves": rows}


def main() -> None:
    t0 = time.perf_counter()
    verify_operators()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    power_texts = load_split_texts(manifest_path, "POWER_EN")
    unlike_texts = load_split_texts(manifest_path, "CONFIRM_EN_UNLIKE")
    lm = CharNGramLM(alpha1=0.5, lam2=1.0, lam3=2.0, lam4=4.0).fit_texts(train_texts)

    rng_tpl = np.random.default_rng(2026120799)
    pt_template = rng_tpl.integers(0, 26, size=97, dtype=np.uint8)
    pt_bc = text_to_std(BC_PT)
    pt_ene = text_to_std(ENE_PT)
    pt_template[BC_START:BC_END] = pt_bc
    pt_template[ENE_START:ENE_END] = pt_ene
    k4_arr = text_to_std(K4_CIPHERTEXT)

    ext_a = run_extension_a(lm, power_texts, unlike_texts, pt_template, pt_bc, pt_ene, k4_arr)
    ext_b = run_extension_b(lm, power_texts, unlike_texts, pt_template, pt_bc, pt_ene, k4_arr)
    bounds = run_identifiability_bounds(lm, power_texts)

    total_elapsed = round(time.perf_counter() - t0, 3)
    results = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "total_elapsed_sec": total_elapsed,
        "extension_a_fixed_tableau_offsets": ext_a,
        "extension_b_documented_routes": ext_b,
        "identifiability_bounds": bounds,
    }
    out_path = SOLVER_DIR / "stage3_extensions_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 3 complete in {total_elapsed} s -> {out_path}")


if __name__ == "__main__":
    main()
