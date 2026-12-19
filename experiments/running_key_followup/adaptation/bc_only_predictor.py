#!/usr/bin/env python3
"""Genuinely BC-Only Deterministic Predictor & Gap-Mixture Probabilistic Decoder.

Companion to experiments/running_key_followup/adaptation/run_benchmark.py.
Preserves alignment_results.json and benchmark_results.json untouched; writes
bc_only_results.json.

Strict blind-ranker hygiene:
  - Uses ONLY the 11-letter BERLINCLOCK snippet for retrieval, ranking, and prediction.
  - Zero access to EASTNORTHEAST, true source label, or true locus during prediction.
  - Records predicted positions, letters, and 13x26 probability vectors BEFORE revealing ENE.
  - Reports abstention, top-1 source/locus accuracy, per-letter accuracy, joint probability,
    and cross-entropy strictly separately from retrospective ENE-selected maxima.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import decrypt_k3_steps
from experiments.running_key_followup.sources.run_experiments import (
    ALPHABETS,
    ALPHA_MAP,
    ENE_START,
    ENE_WORD,
    MODES_12,
    N_K4,
    bc_1indel_scores_for_mode,
    mode_label,
    precompute_mode_reqs,
    text_to_az_u8,
)
from experiments.running_key_followup.adaptation.run_benchmark import (
    ensure_smith_1923,
    generate_independent_adapted_passage,
    make_synthetic_ct_from_key,
)

OUT_DIR = Path(__file__).resolve().parent
ALIGN_JSON = OUT_DIR / "alignment_results.json"
OUT_JSON = OUT_DIR / "bc_only_results.json"
CACHE_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "k4_sources_rk_cache"

MAX_THREADS = 2
MAX_EXCISION = 220

# Explicit BC-only prior over upstream excision d in 0..220 (independent of K3 exact cuts):
#   P(d = 0) = 0.50 (no excision between ENE and BC)
#   P(d)     = 0.50 / 220 for d in 1..220 (uniform over monotonic upstream excisions)
PRIOR_D = np.empty(MAX_EXCISION + 1, dtype=np.float64)
PRIOR_D[0] = 0.50
PRIOR_D[1:] = 0.50 / MAX_EXCISION
assert abs(float(PRIOR_D.sum()) - 1.0) < 1e-12


def decrypt_13_from_key_u8(
    ct_ene: str,
    key_13_u8: np.ndarray,
    alpha_name: str,
    mode: str,
    orient: str,
) -> np.ndarray:
    """Given 13 source-order key bytes (0..25 for A..Z), return predicted 13 plaintext letters (0..25 for A..Z)."""
    alpha = ALPHABETS[alpha_name]
    mp = ALPHA_MAP[alpha_name]
    # Map A..Z index -> active alphabet index
    k_seq = key_13_u8 if orient == "fwd" else key_13_u8[::-1]
    out = np.empty(13, dtype=np.uint8)
    for j in range(13):
        c_idx = mp[ct_ene[j]]
        k_ch = chr(int(k_seq[j]) + 65)
        k_idx = mp[k_ch]
        if mode == "vigenere":
            p_idx = (c_idx - k_idx) % 26
        elif mode == "beaufort":
            p_idx = (k_idx - c_idx) % 26
        elif mode == "variant":
            p_idx = (c_idx + k_idx) % 26
        else:
            raise ValueError(mode)
        out[j] = ord(alpha[p_idx]) - 65
    return out


def bc_only_predict_blind(
    corpora: list[tuple[str, np.ndarray]],
    ciphertext: str,
    min_bc_1indel: int = 10,
) -> dict[str, Any]:
    """Strictly blind BC-only retrieval & prediction across `corpora`.

    Never accesses ENE or true source/location. Returns pre-reveal predictions:
      - abstained (bool)
      - top1_corpus, top1_mode_idx, top1_offset, top1_bc_score
      - det_pred_d0 (13-char string predicted at frozen d=0)
      - mix_prob_13x26 (list[list[float]] predictive distribution over A-Z for each ENE pos)
      - mix_map_pred (13-char MAP prediction from mix_prob_13x26)
      - candidate_d_preds: internal pre-reveal 221x13 predictions for exact joint probability
    """
    reqs = precompute_mode_reqs(ciphertext)
    ct_ene = ciphertext[ENE_START : ENE_START + 13]

    # Step 1: Blind BC-only retrieval across all corpora x 12 modes
    # Deterministic tie-break: (-bc_score, corpus_idx, mode_idx, offset)
    best_tuple: tuple[int, int, int, int] | None = None  # (-score, c_idx, m_idx, off)
    total_admissible = 0

    for c_idx, (_cname, text_u8) in enumerate(corpora):
        n_win = len(text_u8) - N_K4 + 1
        for m_idx, (bc_req, bc_rel, _er, _erel) in enumerate(reqs):
            sc1 = bc_1indel_scores_for_mode(text_u8, bc_req, bc_rel, n_win)
            idxs = np.flatnonzero(sc1 >= min_bc_1indel)
            if len(idxs) > 0:
                total_admissible += len(idxs)
                # Best in this (corpus, mode)
                max_s = int(sc1[idxs].max())
                first_off = int(idxs[np.argmax(sc1[idxs])])
                cand = (-max_s, c_idx, m_idx, first_off)
                if best_tuple is None or cand < best_tuple:
                    best_tuple = cand

    if best_tuple is None:
        return {
            "abstained": True,
            "total_admissible_anchors": 0,
        }

    neg_sc, c_idx, m_idx, off = best_tuple
    cname, text_u8 = corpora[c_idx]
    alpha_name, mode, orient = MODES_12[m_idx]
    _, _, _, ene_rel = reqs[m_idx]
    L = len(text_u8)

    # Step 2: Construct pre-reveal predictions (deterministic d=0 + gap-mixture over d in 0..220)
    # Build (221, 13) predicted plaintext letters and accumulate mixture probability
    prob = np.zeros((13, 26), dtype=np.float64)
    valid_weight = 0.0
    d_preds: list[tuple[int, float, np.ndarray]] = []
    det_pred_u8: np.ndarray | None = None

    for d in range(MAX_EXCISION + 1):
        pos = (off + ene_rel - d) if orient == "fwd" else (off + ene_rel + d)
        if pos < 0 or pos + 13 > L:
            continue
        p_u8 = decrypt_13_from_key_u8(ct_ene, text_u8[pos : pos + 13], alpha_name, mode, orient)
        w = float(PRIOR_D[d])
        valid_weight += w
        for j in range(13):
            prob[j, int(p_u8[j])] += w
        d_preds.append((d, w, p_u8))
        if d == 0:
            det_pred_u8 = p_u8

    if valid_weight > 0:
        prob /= valid_weight
    else:
        prob[:] = 1.0 / 26.0

    # Small Laplace floor (1e-4) only for finite cross-entropy reporting; exact unsmoothed joint prob also reported
    prob_smooth = (1.0 - 1e-3) * prob + (1e-3 / 26.0)
    map_u8 = np.argmax(prob, axis=1)
    det_str = "".join(chr(int(x) + 65) for x in det_pred_u8) if det_pred_u8 is not None else "?????????????"
    map_str = "".join(chr(int(x) + 65) for x in map_u8)

    return {
        "abstained": False,
        "total_admissible_anchors": total_admissible,
        "top1_corpus": cname,
        "top1_mode_idx": m_idx,
        "top1_mode": mode_label(m_idx),
        "top1_offset": off,
        "top1_bc_1indel": -neg_sc,
        "det_pred_d0": det_str,
        "mix_map_pred": map_str,
        "_prob_smooth": prob_smooth,
        "_d_preds": d_preds,
        "_valid_weight": valid_weight,
    }


def evaluate_prediction_after_reveal(
    pred: dict[str, Any],
    true_corpus: str | None,
    true_span: tuple[int, int] | None,
) -> dict[str, Any]:
    """Reveal ENE and true source/locus AFTER prediction is frozen."""
    if pred["abstained"]:
        return {
            "abstained": True,
            "correct_source": False,
            "correct_locus": False,
            "det_d0_exact_letters": 0,
            "mix_map_exact_letters": 0,
            "mix_bits_per_letter": math.log2(26.0),
            "mix_exact_joint_prob": 0.0,
        }

    correct_source = (true_corpus is not None) and (pred["top1_corpus"] == true_corpus)
    correct_locus = False
    if correct_source and true_span is not None:
        lo, hi = true_span
        correct_locus = (lo - 80 <= pred["top1_offset"] <= hi)

    ene_u8 = np.array([ord(c) - 65 for c in ENE_WORD], dtype=np.uint8)
    det_hits = sum(1 for a, b in zip(pred["det_pred_d0"], ENE_WORD) if a == b)
    map_hits = sum(1 for a, b in zip(pred["mix_map_pred"], ENE_WORD) if a == b)

    prob_s = pred["_prob_smooth"]
    bits = -sum(math.log2(float(prob_s[j, int(ene_u8[j])])) for j in range(13)) / 13.0

    # Exact unsmoothed joint probability of the full 13-letter ENE under the gap-mixture prior
    joint_p = 0.0
    vw = pred["_valid_weight"]
    if vw > 0:
        for _d, w, p_u8 in pred["_d_preds"]:
            if np.array_equal(p_u8, ene_u8):
                joint_p += w / vw

    return {
        "abstained": False,
        "top1_corpus": pred["top1_corpus"],
        "top1_mode": pred["top1_mode"],
        "top1_offset": pred["top1_offset"],
        "top1_bc_1indel": pred["top1_bc_1indel"],
        "det_pred_d0": pred["det_pred_d0"],
        "mix_map_pred": pred["mix_map_pred"],
        "correct_source": correct_source,
        "correct_locus": correct_locus,
        "det_d0_exact_letters": det_hits,
        "mix_map_exact_letters": map_hits,
        "mix_bits_per_letter": round(bits, 4),
        "mix_exact_joint_prob": round(joint_p, 6),
    }


def check_explicit_reordering(carter_alpha: str, k3_alpha: str) -> dict[str, Any]:
    """Explicitly check whether any unique 8-gram in K3 appears out of order in Carter 1923.

    Unlike Gotoh/NW (which enforces monotonicity by construction), scanning all unique
    8-grams of K3 in Carter directly tests whether any inversion/reordering occurred.
    """
    hits: list[tuple[int, int, str]] = []
    for i in range(len(k3_alpha) - 7):
        g = k3_alpha[i : i + 8]
        p1 = carter_alpha.find(g)
        if p1 >= 0 and carter_alpha.find(g, p1 + 1) < 0:
            hits.append((i, p1, g))
    inversions = 0
    for a in range(len(hits) - 1):
        if hits[a][1] > hits[a + 1][1]:
            inversions += 1
    return {
        "unique_8grams_matched_in_carter": len(hits),
        "order_inversions_detected": inversions,
    }


def main() -> None:
    t0 = time.perf_counter()
    align_data = json.loads(ALIGN_JSON.read_text(encoding="utf-8"))
    k3_pt = decrypt_k3_steps()["plaintext"]

    toronto_str = (CACHE_DIR / "normalized" / "carter_toronto_1923_alpha.txt").read_text(encoding="ascii")
    toronto_u8 = text_to_az_u8(toronto_str)
    smith_prose, smith_alpha, _ = ensure_smith_1923()
    smith_u8 = text_to_az_u8(smith_alpha)

    tor_start = align_data["sources_verified"]["carter_toronto_1923_exact_offset"]
    tor_len = align_data["sources_verified"]["carter_1923_consensus_alpha_len"]
    tor_span = (tor_start, tor_start + tor_len)
    carter_breach_alpha = toronto_str[tor_start : tor_start + tor_len]

    # Explicit reordering verification (separate from Gotoh monotonicity)
    reorder_check = check_explicit_reordering(carter_breach_alpha, k3_pt)
    print("[reorder-check]", reorder_check)

    corpora_pool = [("carter_toronto_1923", toronto_u8), ("smith_1923", smith_u8)]
    rng = random.Random(0x42434F4E4C593031)

    # 1A: Disjoint K3 historical cases (t=0, 97, 194) under KRYPTOS/vig/fwd and STD/vig/fwd
    disjoint_evals = []
    for m_idx in (0, 6):
        for t in (0, 97, 194):
            ct = make_synthetic_ct_from_key(k3_pt[t : t + N_K4], m_idx, rng)
            pred = bc_only_predict_blind(corpora_pool, ct, min_bc_1indel=10)
            ev = evaluate_prediction_after_reveal(pred, "carter_toronto_1923", tor_span)
            disjoint_evals.append({"t": t, "true_mode": mode_label(m_idx), **ev})

    # 1B: 240 descriptive overlapping K3 windows (KRYPTOS/vig/fwd)
    cts_240 = [make_synthetic_ct_from_key(k3_pt[t : t + N_K4], 0, rng) for t in range(len(k3_pt) - N_K4 + 1)]

    def _run_k3_one(ct: str) -> dict[str, Any]:
        p = bc_only_predict_blind(corpora_pool, ct, min_bc_1indel=10)
        return evaluate_prediction_after_reveal(p, "carter_toronto_1923", tor_span)

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        k3_240 = list(ex.map(_run_k3_one, cts_240))

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        non_abs = [r for r in rows if not r["abstained"]]
        na = len(non_abs)
        return {
            "n_total": n,
            "abstention_count": n - na,
            "abstention_rate": round((n - na) / n, 4),
            "top1_correct_source_uncond": round(sum(1 for r in rows if r["correct_source"]) / n, 4),
            "top1_correct_locus_uncond": round(sum(1 for r in rows if r["correct_locus"]) / n, 4),
            "top1_correct_locus_given_pred": round(sum(1 for r in non_abs if r["correct_locus"]) / max(1, na), 4),
            "det_d0_mean_exact_letters_uncond": round(sum(r["det_d0_exact_letters"] for r in rows) / n, 4),
            "det_d0_per_letter_acc_given_pred": round(sum(r["det_d0_exact_letters"] for r in non_abs) / max(1, 13 * na), 4),
            "mix_map_per_letter_acc_given_pred": round(sum(r["mix_map_exact_letters"] for r in non_abs) / max(1, 13 * na), 4),
            "mix_mean_bits_per_letter_uncond": round(sum(r["mix_bits_per_letter"] for r in rows) / n, 4),
            "mix_mean_bits_per_letter_given_pred": round(sum(r["mix_bits_per_letter"] for r in non_abs) / max(1, na), 4),
            "mix_nonzero_joint_prob_rate": round(sum(1 for r in rows if r["mix_exact_joint_prob"] > 0) / n, 4),
            "mix_mean_exact_joint_prob": round(sum(r["mix_exact_joint_prob"] for r in rows) / n, 6),
        }

    k3_240_summary = _agg(k3_240)
    print("[K3 240 descriptive BC-only]", json.dumps(k3_240_summary, indent=2))

    # 2: Out-of-sample 50 planted Smith 1923 + 50 matched K4 shuffles (blind pool = [Smith, Carter])
    chunk_len = len(smith_prose) // 55
    planted: list[tuple[str, tuple[int, int]]] = []
    for k in range(55):
        if len(planted) >= 50:
            break
        block = smith_prose[k * chunk_len : (k + 1) * chunk_len]
        b_alpha = re.sub(r"[^A-Za-z]+", "", block).upper()
        if len(b_alpha) < 300:
            continue
        pos_b = smith_alpha.find(b_alpha[:60])
        if pos_b < 0:
            continue
        adapted = generate_independent_adapted_passage(block, rng, p_cut=0.45, p_char_edit=0.015)
        if adapted is None:
            continue
        planted.append((make_synthetic_ct_from_key(adapted, k % 12, rng), (pos_b, pos_b + len(b_alpha))))
    assert len(planted) == 50

    rng_null = random.Random(0x4E554C4C32303236)
    k4_buf = list(K4_CIPHERTEXT)
    null_50 = []
    for _ in range(50):
        b = k4_buf.copy()
        rng_null.shuffle(b)
        null_50.append("".join(b))

    smith_only_pool = [("smith_1923", smith_u8)]

    def _run_oos_pos(item: tuple[str, tuple[int, int]]) -> dict[str, Any]:
        ct, sp = item
        p = bc_only_predict_blind(smith_only_pool, ct, min_bc_1indel=10)
        return evaluate_prediction_after_reveal(p, "smith_1923", sp)

    def _run_oos_null(ct: str) -> dict[str, Any]:
        p = bc_only_predict_blind(smith_only_pool, ct, min_bc_1indel=10)
        return evaluate_prediction_after_reveal(p, None, None)

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        oos_pos = list(ex.map(_run_oos_pos, planted))
        oos_null = list(ex.map(_run_oos_null, null_50))

    oos_pos_summary = _agg(oos_pos)
    null_non_abs = sum(1 for r in oos_null if not r["abstained"])
    # Exact Clopper-Pearson 95% upper bound for k=0 out of n=50: 1 - (0.025)^(1/50) = 0.0711
    cp_upper_95 = round(1.0 - (0.025 ** (1.0 / 50.0)), 4) if null_non_abs == 0 else None

    print("[OOS Smith 50 BC-only]", json.dumps(oos_pos_summary, indent=2))
    print(f"[OOS Null 50 BC-only] non_abstained={null_non_abs}/50, CP_95_upper={cp_upper_95}")

    # Real K4 blind BC-only prediction on [Carter Toronto, Smith]
    k4_pred = bc_only_predict_blind(corpora_pool, K4_CIPHERTEXT, min_bc_1indel=10)
    k4_ev = evaluate_prediction_after_reveal(k4_pred, None, None)

    out = {
        "prior_spec": {
            "P_d0": 0.50,
            "P_d_1_to_220_each": round(0.50 / 220.0, 6),
            "uniform_baseline_bits_per_letter": round(math.log2(26.0), 4),
            "min_bc_1indel": 10,
        },
        "explicit_reordering_check_k3_vs_carter": reorder_check,
        "k3_disjoint_cases_bc_only": disjoint_evals,
        "k3_descriptive_240_bc_only": k3_240_summary,
        "oos_smith_50_bc_only": oos_pos_summary,
        "oos_null_50_bc_only": {
            "n_nulls": 50,
            "non_abstained_count": null_non_abs,
            "sample_false_alarm_rate": round(null_non_abs / 50.0, 4),
            "clopper_pearson_95_upper_bound": cp_upper_95,
            "plus_one_rate": round((null_non_abs + 1) / 51.0, 4),
        },
        "real_k4_blind_bc_only": k4_ev,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
