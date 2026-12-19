#!/usr/bin/env python3
"""Stage 2: Frozen evaluation of real K4 (identity family) + K1/K2 non-running-key baselines.

Strict protocol (frozen in protocol_frozen.json before running this script):
  1. Fit CharNGramLM strictly on TRAIN_EN.
  2. Evaluate all 8 identity models ({STD, KRY} x {vig, beau, var, neg_beau}) on K4.
  3. Rank models STRICTLY by LLR_4 on BERLINCLOCK (indices 63..73, len 11).
  4. Verify ONLY the top-ranked model m* on EASTNORTHEAST (indices 21..33, len 13),
     including EAST #1 (21..24), EAST #2 (30..33), lag-9 key difference, explicit
     cross-segment abstention (13/13 = 100%), and conditional intra-segment causal
     prediction with abstention thresholds tau in {0.20, 0.35, 0.50}.
  5. Calibrate against 5,000 same-count K4 shuffles + 2,000 each of 5 other controls
     (including 4 adjacency-structured controls).
  6. Evaluate real K1 and real K2 as non-running-key empirical observations.
  7. If survival rule (p_rank <= 0.01 and p_holdout <= 0.01) triggers, run an
     independent confirmation LM trained on CONFIRM_EN_UNLIKE.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import json
import math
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
    LN_2,
    LOG2_26,
    MODES,
    ROOT,
    encrypt_signed,
    load_split_texts,
    recover_key_signed,
    sample_disjoint_passages,
    std_to_text,
    text_to_std,
    verify_operators,
)
from k4.k123 import K1_CIPHERTEXT, K2_CIPHERTEXT_RAW, decrypt_k1, decrypt_k2
from stage1_power_and_freeze import (
    IDENTITY_MODELS,
    evaluate_identity_batch,
    load_dictionary_keywords,
    make_synthetic_cts_from_keys,
    summary_stats,
)

JST = timezone(timedelta(hours=9))
SOLVER_DIR = Path(__file__).resolve().parent

SEED_STAGE2_SHUFFLES = 2026120711
SEED_STAGE2_CONTROLS = 2026120712


def empirical_p(obs: float, null_arr: np.ndarray) -> float:
    return float((1 + int(np.sum(null_arr >= obs))) / (len(null_arr) + 1))


def lag9_key_stats(k_ene: np.ndarray) -> dict[str, Any]:
    """Inspect the two EAST slices inside K[21..33] (offsets 0..3 and 9..12)."""
    k1 = k_ene[0:4].astype(np.int32)
    k2 = k_ene[9:13].astype(np.int32)
    diff_mod26 = (k2 - k1) % 26
    circ_dist = np.minimum(diff_mod26, 26 - diff_mod26)
    return {
        "k_east1": std_to_text(k_ene[0:4]),
        "k_east2": std_to_text(k_ene[9:13]),
        "diff_mod26": [int(x) for x in diff_mod26],
        "circ_dist": [int(x) for x in circ_dist],
        "circ_dist_sum": int(np.sum(circ_dist)),
        "exact_repeats": int(np.sum(k1 == k2)),
    }


def independent_confirmation_score(
    unlike_texts: list[str], k_bc: str, k_ene: str
) -> dict[str, Any]:
    """Independent Witten-Bell 3-gram/4-gram Python dict implementation (no shared LM code)."""
    from collections import Counter

    c1: Counter[str] = Counter()
    c2: Counter[str] = Counter()
    c3: Counter[str] = Counter()
    t2: dict[str, set[str]] = {}
    t3: dict[str, set[str]] = {}
    total = 0
    for txt in unlike_texts:
        total += len(txt)
        c1.update(txt)
        for i in range(len(txt) - 1):
            bg = txt[i : i + 2]
            c2[bg] += 1
            t2.setdefault(txt[i], set()).add(txt[i + 1])
        for i in range(len(txt) - 2):
            tg = txt[i : i + 3]
            c3[tg] += 1
            t3.setdefault(txt[i : i + 2], set()).add(txt[i + 2])

    def p1(ch: str) -> float:
        return (c1[ch] + 0.5) / (total + 13.0)

    def p2(a: str, b: str) -> float:
        denom = c1[a]
        nt = len(t2.get(a, ()))
        if denom == 0:
            return p1(b)
        return (c2[a + b] + nt * p1(b)) / (denom + nt)

    def p3(a: str, b: str, c: str) -> float:
        ab = a + b
        denom = c2[ab]
        nt = len(t3.get(ab, ()))
        if denom == 0:
            return p2(b, c)
        return (c3[ab + c] + nt * p2(b, c)) / (denom + nt)

    def score_wb3(s: str) -> float:
        acc = 0.0
        for i, ch in enumerate(s):
            if i == 0:
                pr = p1(ch)
            elif i == 1:
                pr = p2(s[0], ch)
            else:
                pr = p3(s[i - 2], s[i - 1], ch)
            acc += math.log2(pr) + LOG2_26
        return acc / len(s)

    return {
        "implementation": "independent_witten_bell_order3_confirm_en_unlike",
        "bc_llr_bits": round(score_wb3(k_bc), 5),
        "ene_llr_bits": round(score_wb3(k_ene), 5),
    }


def evaluate_non_rk_text(
    name: str,
    ct_str: str,
    pt_str: str,
    windows: list[tuple[int, int, int, int]],
    lm: CharNGramLM,
) -> dict[str, Any]:
    """Evaluate a non-running-key cipher (K1 or K2) on specified (bc_s, bc_e, ene_s, ene_e) windows."""
    ct_arr = text_to_std(ct_str)
    pt_arr = text_to_std(pt_str)
    win_records: list[dict[str, Any]] = []
    t_ranks, t_holds, t_joints = [], [], []

    for bc_s, bc_e, ene_s, ene_e in windows:
        bc_scores = []
        ene_scores = []
        joint_scores = []
        keys_bc = []
        keys_ene = []
        for alpha, mode in IDENTITY_MODELS:
            kb = recover_key_signed(ct_arr[bc_s:bc_e], pt_arr[bc_s:bc_e], alpha, mode, 0)
            ke = recover_key_signed(ct_arr[ene_s:ene_e], pt_arr[ene_s:ene_e], alpha, mode, 0)
            sb = lm.score_contiguous(kb, order=4)
            se = lm.score_contiguous(ke, order=4)
            bc_scores.append(sb)
            ene_scores.append(se)
            joint_scores.append((11.0 * sb + 13.0 * se) / 24.0)
            keys_bc.append(std_to_text(kb))
            keys_ene.append(std_to_text(ke))
        best_m = int(np.argmax(bc_scores))
        t_ranks.append(bc_scores[best_m])
        t_holds.append(ene_scores[best_m])
        t_joints.append(max(joint_scores))
        win_records.append({
            "bc_span": [bc_s, bc_e],
            "ene_span": [ene_s, ene_e],
            "top_model_by_bc": f"{IDENTITY_MODELS[best_m][0]}/{IDENTITY_MODELS[best_m][1]}",
            "t_rank_bc_bits": round(bc_scores[best_m], 5),
            "t_holdout_ene_bits": round(ene_scores[best_m], 5),
            "t_joint_max_bits": round(max(joint_scores), 5),
            "top_key_bc": keys_bc[best_m],
            "top_key_ene": keys_ene[best_m],
        })

    return {
        "name": name,
        "length": len(ct_str),
        "num_windows": len(windows),
        "t_rank_summary": summary_stats(np.array(t_ranks)) if len(t_ranks) > 1 else {"value": round(t_ranks[0], 5)},
        "t_holdout_summary": summary_stats(np.array(t_holds)) if len(t_holds) > 1 else {"value": round(t_holds[0], 5)},
        "t_joint_summary": summary_stats(np.array(t_joints)) if len(t_joints) > 1 else {"value": round(t_joints[0], 5)},
        "example_windows": win_records[:5],
    }


def main() -> None:
    t0 = time.perf_counter()
    verify_operators()

    protocol_path = SOLVER_DIR / "protocol_frozen.json"
    assert protocol_path.exists(), "Run stage1_power_and_freeze.py first to freeze protocol."
    manifest_path = SOLVER_DIR / "corpus_manifest.json"

    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    power_texts = load_split_texts(manifest_path, "POWER_EN")
    lm = CharNGramLM(alpha1=0.5, lam2=1.0, lam3=2.0, lam4=4.0).fit_texts(train_texts)

    # 1. Evaluate REAL K4 on all 8 identity models (ranked STRICTLY by BERLINCLOCK)
    k4_arr = text_to_std(K4_CIPHERTEXT)
    pt_bc = text_to_std(BC_PT)
    pt_ene = text_to_std(ENE_PT)

    model_rows: list[dict[str, Any]] = []
    for mi, (alpha, mode) in enumerate(IDENTITY_MODELS):
        k_bc = recover_key_signed(k4_arr[BC_START:BC_END], pt_bc, alpha, mode, 0)
        k_ene = recover_key_signed(k4_arr[ENE_START:ENE_END], pt_ene, alpha, mode, 0)
        s_bc = lm.score_contiguous(k_bc, order=4)
        s_ene = lm.score_contiguous(k_ene, order=4)
        s_east1 = lm.score_contiguous(k_ene[0:4], order=4)
        s_east2 = lm.score_contiguous(k_ene[9:13], order=4)
        s_joint = (11.0 * s_bc + 13.0 * s_ene) / 24.0
        model_rows.append({
            "model_idx": mi,
            "model": f"{alpha}/{mode}",
            "alphabet": alpha,
            "mode": mode,
            "implied_key_bc": std_to_text(k_bc),
            "implied_key_ene": std_to_text(k_ene),
            "llr4_bc_bits": round(s_bc, 5),
            "ce4_bc_bits": round(LOG2_26 - s_bc, 5),
            "llr4_bc_nats": round(s_bc * LN_2, 5),
            "llr4_ene_bits": round(s_ene, 5),
            "ce4_ene_bits": round(LOG2_26 - s_ene, 5),
            "llr4_east1_bits": round(s_east1, 5),
            "llr4_east2_bits": round(s_east2, 5),
            "lag9_east": lag9_key_stats(k_ene),
            "llr4_joint24_bits": round(s_joint, 5),
        })

    # Rank strictly by BERLINCLOCK LLR_4 (descending)
    ranked_rows = sorted(model_rows, key=lambda r: r["llr4_bc_bits"], reverse=True)
    top_model = ranked_rows[0]
    obs_t_rank = top_model["llr4_bc_bits"]
    obs_t_holdout = top_model["llr4_ene_bits"]
    obs_t_joint = max(r["llr4_joint24_bits"] for r in model_rows)

    # Conditional intra-segment causal plaintext prediction on EASTNORTHEAST for top_model m*
    causal_ene = lm.causal_predict_plaintext(
        k4_arr[ENE_START:ENE_END],
        pt_ene,
        top_model["alphabet"],
        top_model["mode"],
        delta=0,
        prefix_len=4,
        order=4,
    )
    causal_east2 = lm.causal_predict_plaintext(
        k4_arr[ENE_START:ENE_END],
        pt_ene,
        top_model["alphabet"],
        top_model["mode"],
        delta=0,
        prefix_len=9,
        order=4,
    )

    # 2. Calibration against 5,000 K4 shuffles + 2,000 each of 5 other controls
    N_SHUF = 5000
    N_CTRL = 2000
    rng_s = np.random.default_rng(SEED_STAGE2_SHUFFLES)
    rng_c = np.random.default_rng(SEED_STAGE2_CONTROLS)

    ct_shuf = np.empty((N_SHUF, 97), dtype=np.uint8)
    for i in range(N_SHUF):
        ct_shuf[i] = rng_s.permutation(k4_arr)

    pt_template = rng_c.integers(0, 26, size=97, dtype=np.uint8)
    pt_template[BC_START:BC_END] = pt_bc
    pt_template[ENE_START:ENE_END] = pt_ene
    ctrl_models = rng_c.integers(0, len(IDENTITY_MODELS), size=N_CTRL)

    unif_keys = rng_c.integers(0, 26, size=(N_CTRL, 97), dtype=np.uint8)
    en_uni_keys = rng_c.choice(26, size=(N_CTRL, 97), p=lm.p1).astype(np.uint8)
    src_keys = sample_disjoint_passages(power_texts, N_CTRL * 2, 97, seed=SEED_STAGE2_CONTROLS + 1, stride=120)
    rev_keys = src_keys[:N_CTRL, ::-1].copy()
    shifts = rng_c.integers(1, 26, size=(N_CTRL, 1), dtype=np.int16)
    shift_keys = ((src_keys[N_CTRL:].astype(np.int16) + shifts) % 26).astype(np.uint8)
    keywords = load_dictionary_keywords(7, 12)
    kw_choices = rng_c.integers(0, len(keywords), size=N_CTRL)
    kw_keys = np.empty((N_CTRL, 97), dtype=np.uint8)
    for i, kidx in enumerate(kw_choices):
        kw = text_to_std(keywords[int(kidx)])
        kw_keys[i] = np.tile(kw, (97 // len(kw)) + 1)[:97]

    ctrl_sets = {
        "ctrl_k4_shuffle": ct_shuf,
        "ctrl_unif_key": make_synthetic_cts_from_keys(unif_keys, pt_template, ctrl_models),
        "ctrl_en_unigram_iid": make_synthetic_cts_from_keys(en_uni_keys, pt_template, ctrl_models),
        "ctrl_en_reversed": make_synthetic_cts_from_keys(rev_keys, pt_template, ctrl_models),
        "ctrl_en_caesar_shift": make_synthetic_cts_from_keys(shift_keys, pt_template, ctrl_models),
        "ctrl_periodic_kw": make_synthetic_cts_from_keys(kw_keys, pt_template, ctrl_models),
    }

    calibration: dict[str, Any] = {}
    for cname, c_ct in ctrl_sets.items():
        cres = evaluate_identity_batch(c_ct, lm, pt_bc, pt_ene, order=4)
        calibration[cname] = {
            "n_samples": int(c_ct.shape[0]),
            "p_rank": round(empirical_p(obs_t_rank, cres["t_rank"]), 5),
            "p_holdout": round(empirical_p(obs_t_holdout, cres["t_holdout"]), 5),
            "p_joint_secondary": round(empirical_p(obs_t_joint, cres["t_joint"]), 5),
            "t_rank_stats": summary_stats(cres["t_rank"]),
            "t_holdout_stats": summary_stats(cres["t_holdout"]),
            "t_joint_stats": summary_stats(cres["t_joint"]),
        }

    # Check survival rule
    p_rank_shuf = calibration["ctrl_k4_shuffle"]["p_rank"]
    p_hold_shuf = calibration["ctrl_k4_shuffle"]["p_holdout"]
    survived = (p_rank_shuf <= 0.01) and (p_hold_shuf <= 0.01)

    confirmation: dict[str, Any] | None = None
    if survived:
        unlike_texts = load_split_texts(manifest_path, "CONFIRM_EN_UNLIKE")
        confirmation = independent_confirmation_score(
            unlike_texts, top_model["implied_key_bc"], top_model["implied_key_ene"]
        )

    # 3. K1 and K2 non-running-key comparisons (periodic Quagmire III: PALIMPSEST, ABSCISSA)
    k1_ct = K1_CIPHERTEXT
    k1_pt = decrypt_k1()
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k2_pt = decrypt_k2()
    assert len(k1_ct) == 63 and len(k2_ct) == 369

    # K1 has length 63 (< 74), so use non-overlapping 11+13 windows spanning K1
    k1_windows = [(40, 51, 10, 23), (50, 61, 0, 13), (0, 11, 20, 33), (20, 31, 40, 53)]
    k1_eval = evaluate_non_rk_text("K1 (PALIMPSEST, p=10)", k1_ct, k1_pt, k1_windows, lm)

    # K2 has length 369: evaluate K4's exact offsets (63..74, 21..34) AND 50 sliding 11+13 windows with K4's exact 42-char spacing
    k2_exact_eval = evaluate_non_rk_text(
        "K2_exact_K4_offsets (ABSCISSA, p=8)", k2_ct, k2_pt, [(63, 74, 21, 34)], lm
    )
    k2_sliding_windows = [(s + 63, s + 74, s + 21, s + 34) for s in range(0, 250, 5)]
    k2_sliding_eval = evaluate_non_rk_text(
        "K2_sliding_50 (ABSCISSA, p=8)", k2_ct, k2_pt, k2_sliding_windows, lm
    )

    elapsed = round(time.perf_counter() - t0, 3)
    results = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "k4_identity": {
            "num_models": len(IDENTITY_MODELS),
            "ranked_by_bc": ranked_rows,
            "selected_top_model_m_star": top_model,
            "obs_t_rank_bc_bits": obs_t_rank,
            "obs_t_holdout_ene_bits": obs_t_holdout,
            "obs_t_joint_secondary_bits": obs_t_joint,
            "cross_segment_prediction_bc_to_ene": {
                "predicted": 0,
                "abstained": 13,
                "abstention_rate": 1.0,
                "reason": "30-char gap under unknown running text carries zero deterministic letter constraint",
            },
            "conditional_intra_segment_ene_from_east1": causal_ene,
            "conditional_intra_segment_east2_from_eastnorth": causal_east2,
            "calibration": calibration,
            "survived_frozen_global_test": survived,
            "independent_confirmation": confirmation,
        },
        "k1_k2_non_running_key_baselines": {
            "k1": k1_eval,
            "k2_exact_k4_offsets": k2_exact_eval,
            "k2_sliding_50": k2_sliding_eval,
            "limitations": [
                "K1 (len 63) is shorter than K4's BERLINCLOCK end index (74), requiring adapted non-overlapping 11+13 windows.",
                "K1 (PALIMPSEST, p=10) and K2 (ABSCISSA, p=8) use short repeating English keywords rather than continuous prose; a repeating English word partially mimics English n-grams when aligned with the true Quagmire III (KRY/vig) mode.",
            ],
        },
    }

    out_path = SOLVER_DIR / "stage2_k4_identity_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Mark protocol_frozen.json as evaluated (preserving original frozen timestamp)
    proto = json.loads(protocol_path.read_text(encoding="utf-8"))
    proto["real_k4_evaluated"] = True
    proto["real_k4_evaluated_at_jst"] = results["timestamp_jst"]
    protocol_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Stage 2 complete in {elapsed} s -> {out_path}")
    print(f"  K4 top model by BC(11): {top_model['model']} | K_BC={top_model['implied_key_bc']} (LLR4={obs_t_rank:+.4f} b/c) | "
          f"K_ENE={top_model['implied_key_ene']} (LLR4={obs_t_holdout:+.4f} b/c)")
    print(f"  vs K4 shuffle (N={N_SHUF}): p_rank={p_rank_shuf:.4f}, p_holdout={p_hold_shuf:.4f}, "
          f"p_joint={calibration['ctrl_k4_shuffle']['p_joint_secondary']:.4f}, survived={survived}")
    print(f"  K1 mean t_rank={k1_eval['t_rank_summary']['mean']:+.4f}, t_holdout={k1_eval['t_holdout_summary']['mean']:+.4f}")
    print(f"  K2 exact offsets: top={k2_exact_eval['example_windows'][0]['top_model_by_bc']} "
          f"t_rank={k2_exact_eval['t_rank_summary']['value']:+.4f}, t_holdout={k2_exact_eval['t_holdout_summary']['value']:+.4f}")


if __name__ == "__main__":
    main()
