#!/usr/bin/env python3
"""Stage 2: Exact 26-State Full-97 Two-Text Order-1 Forward-Backward HMM Reranking.

For any fixed hypothesis h = (table, mode, delta), observing C_i uniquely determines
k_i = f(C_i, p_i; h) from p_i in {0..25}. Therefore the exact joint two-text order-1
HMM over ALL 97 positions (P_0..96 and K_0..96 both order-1 English Markov chains!)
has exact state space size 26 per position!

Conditioning strictly on C_0..96 and BERLINCLOCK (63..73) while leaving EASTNORTHEAST
(21..33) completely untouched yields:
  1. Exact full-97 marginal log-likelihood: log P(C_0..96, BC | h)
  2. Exact BC-only full-97 per-letter ENE posterior predictive distribution q_j(p_j | C, BC)
  3. Exact full-97 key-and-plaintext holdout evaluation on untouched ENE!

Strictly <= 2 compute threads. Writes stage2_hmm_results.json under table_neighborhood/.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
)
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    DELTAS_26,
    DICT_PATH,
    MODE_NAMES,
    SCULPTURE_KEYWORDS,
    build_dedup_catalog,
    canon_alphabet,
    ct_to_crib_u8,
    encrypt_keyed_tableau,
    score_seq_trigram_batch,
    train_disjoint_english_trigram,
)
from experiments.running_key_followup.table_neighborhood.stage1_neighborhood import (
    build_neighborhood_catalog,
    swap_adjacent_cyclic,
)
from experiments.running_key_followup.alphabet_generalization.route1_distance_bins import wilson_ci_95

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "stage2_hmm_results.json"
MAX_THREADS = 2


# ---------------------------------------------------------------------------
# 1. Exact A-State Full-Length Two-Text Order-1 Forward-Backward HMM
# ---------------------------------------------------------------------------

def exact_twotext_hmm_forward_backward(
    ct_u8: np.ndarray,           # (N,) uint8 in 0..A-1
    pos_map: np.ndarray,         # (A,) uint8
    inv_map: np.ndarray,         # (A,) uint8
    mode_idx: int,
    delta: int,
    p1: np.ndarray,              # (A,) unigram probs (sums to 1)
    p2: np.ndarray,              # (A, A) bigram transition probs (rows sum to 1)
    crib_dict: dict[int, int],   # {pos: pt_idx} (e.g. ONLY BERLINCLOCK!)
    eval_positions: list[int] | None = None,
) -> tuple[float, np.ndarray | None]:
    """Exact Forward-Backward for joint order-1 plaintext + order-1 key running-key cipher.

    Returns:
      - log_marg: exact log P(C_0..N-1, crib_dict | h)
      - post_eval: (len(eval_positions), A) exact marginal posterior P(P_j = p | C, crib_dict, h)
    """
    N = len(ct_u8)
    A = len(p1)
    all_p = np.arange(A, dtype=np.int16)
    p_ranks = pos_map[all_p].astype(np.int16)  # (A,)

    # Precompute k_az[t, p] in 0..A-1 for each position t and candidate plaintext p
    c_ranks = pos_map[ct_u8].astype(np.int16)  # (N,)
    if mode_idx == 0:  # vigenere: k = (c - p - d) % A
        k_ranks = (c_ranks[:, None] - p_ranks[None, :] - delta) % A
    elif mode_idx == 1:  # beaufort: k = (c + p - d) % A
        k_ranks = (c_ranks[:, None] + p_ranks[None, :] - delta) % A
    else:  # variant: k = (p - c + d) % A
        k_ranks = (p_ranks[None, :] - c_ranks[:, None] + delta) % A
    k_az = inv_map[k_ranks]  # (N, A)

    # Forward pass with per-step scaling (100% numerically stable, zero underflow!)
    alpha = np.zeros((N, A), dtype=np.float64)
    scales = np.zeros(N, dtype=np.float64)

    # t = 0
    a0 = p1 * p1[k_az[0]]  # P(P_0=p) * P(K_0=k(C_0,p))
    if 0 in crib_dict:
        mask = np.zeros(A, dtype=np.float64)
        mask[crib_dict[0]] = 1.0
        a0 *= mask
    s0 = float(a0.sum())
    if s0 <= 0.0:
        return -1e18, None
    scales[0] = s0
    alpha[0] = a0 / s0

    # t = 1..N-1
    for t in range(1, N):
        # Joint transition matrix T_t[p_prev, p_cur] = P(p_cur | p_prev) * P(k_cur | k_prev)
        # p2_k = p2[k_az[t-1][:, None], k_az[t][None, :]]  # (A, A)
        T_t = p2 * p2[k_az[t - 1][:, None], k_az[t][None, :]]
        at = alpha[t - 1] @ T_t
        if t in crib_dict:
            v = at[crib_dict[t]]
            at[:] = 0.0
            at[crib_dict[t]] = v
        st = float(at.sum())
        if st <= 0.0:
            return -1e18, None
        scales[t] = st
        alpha[t] = at / st

    log_marg = float(np.sum(np.log(scales)))
    if eval_positions is None:
        return log_marg, None

    # Backward pass (only needed if eval_positions requested)
    beta = np.zeros((N, A), dtype=np.float64)
    beta[N - 1] = 1.0
    for t in range(N - 2, -1, -1):
        T_next = p2 * p2[k_az[t][:, None], k_az[t + 1][None, :]]
        bt = T_next @ beta[t + 1]
        if t in crib_dict:
            v = bt[crib_dict[t]]
            bt[:] = 0.0
            bt[crib_dict[t]] = v
        beta[t] = bt / scales[t + 1]

    post_eval = np.empty((len(eval_positions), A), dtype=np.float64)
    for idx_e, pos_e in enumerate(eval_positions):
        g = alpha[pos_e] * beta[pos_e]
        gs = float(g.sum())
        post_eval[idx_e] = g / gs if gs > 0 else (1.0 / A)
    return log_marg, post_eval


def verify_4letter_hmm_oracle() -> dict[str, Any]:
    """Verify exact_twotext_hmm_forward_backward against brute-force 4^5 = 1,024 enumeration."""
    A = 4
    p1 = np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float64)
    p2 = np.array([
        [0.10, 0.40, 0.30, 0.20],
        [0.35, 0.15, 0.25, 0.25],
        [0.25, 0.35, 0.10, 0.30],
        [0.30, 0.20, 0.40, 0.10],
    ], dtype=np.float64)
    inv_map = np.array([0, 2, 3, 1], dtype=np.uint8)
    pos_map = np.empty(A, dtype=np.uint8)
    pos_map[inv_map] = np.arange(A, dtype=np.uint8)
    ct_u8 = np.array([1, 0, 3, 2, 1], dtype=np.uint8)
    crib_dict = {3: 2, 4: 0}  # positions 3,4 fixed; evaluate posterior at pos 1!

    lm_hmm, post_hmm = exact_twotext_hmm_forward_backward(
        ct_u8, pos_map, inv_map, mode_idx=0, delta=1, p1=p1, p2=p2, crib_dict=crib_dict, eval_positions=[1]
    )

    # Brute-force over all 4^5 = 1,024 plaintexts
    tot_prob = 0.0
    post_bf = np.zeros(A, dtype=np.float64)
    for pt in itertools.product(range(A), repeat=5):
        if pt[3] != 2 or pt[4] != 0:
            continue
        # Compute implied key
        ks = [int(inv_map[(int(pos_map[ct_u8[t]]) - int(pos_map[pt[t]]) - 1) % A]) for t in range(5)]
        prob_p = float(p1[pt[0]]) * math.prod(float(p2[pt[t - 1], pt[t]]) for t in range(1, 5))
        prob_k = float(p1[ks[0]]) * math.prod(float(p2[ks[t - 1], ks[t]]) for t in range(1, 5))
        joint = prob_p * prob_k
        tot_prob += joint
        post_bf[pt[1]] += joint
    post_bf /= tot_prob
    lm_bf = math.log(tot_prob)
    assert abs(lm_hmm - lm_bf) < 1e-11, f"HMM log_marg mismatch: {lm_hmm} vs {lm_bf}"
    assert np.allclose(post_hmm[0], post_bf, atol=1e-11), f"HMM posterior mismatch: {post_hmm[0]} vs {post_bf}"
    return {
        "alphabet_size": 4,
        "seq_len": 5,
        "hmm_log_marg": round(lm_hmm, 10),
        "bf_log_marg": round(lm_bf, 10),
        "max_post_diff": float(np.max(np.abs(post_hmm[0] - post_bf))),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# 2. Two-Stage Pipeline: BC-Only Top-K Screen -> Exact Full-97 HMM Rerank
# ---------------------------------------------------------------------------

BC_CRIB_DICT = {BC_START + j: ord(BC_WORD[j]) - 65 for j in range(11)}
ENE_POS_LIST = list(range(ENE_START, ENE_START + 13))
ENE_PT_U8 = np.array([ord(c) - 65 for c in ENE_WORD], dtype=np.uint8)


def run_two_stage_hmm_pipeline(
    cat: dict[str, Any],
    ct: str,
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    top_k: int = 100,
    true_tuple: tuple[int, int, int] | None = None,  # (table_idx, mode_idx, delta)
) -> dict[str, Any]:
    """Stage 1: Screen all U x 3 x 26 hypotheses strictly by BC prior + BC trigram log-lik,
       keeping top_k hypotheses (or all hypotheses if U*3*26 <= top_k).
       Stage 2: Compute EXACT 26-state Full-97 Two-Text Order-1 Forward-Backward HMM
       conditioned ONLY on C_0..96 and BERLINCLOCK (63..73), leaving ENE completely untouched!
       Model-average over the top_k hypotheses using exact full-97 posterior weights.
    """
    pos_arr = cat["pos_arr"]
    inv_arr = cat["inv_arr"]
    log_prior = cat["log_prior"]
    U = pos_arr.shape[0]
    row_idx = np.arange(U, dtype=np.int32)[:, None, None]

    cb, pb, _ce, _pe = ct_to_crib_u8(ct)
    c_bc = pos_arr[:, cb].astype(np.int16)
    p_bc = pos_arr[:, pb].astype(np.int16)

    # Stage 1: BC-only screening
    bc_scores = np.empty((3, U, 26), dtype=np.float64)
    for m_idx in range(3):
        if m_idx == 0:
            kb = (c_bc - p_bc)[:, None, :] - DELTAS_26
        elif m_idx == 1:
            kb = (c_bc + p_bc)[:, None, :] - DELTAS_26
        else:
            kb = (p_bc - c_bc)[:, None, :] + DELTAS_26
        k_bc_az = inv_arr[row_idx, kb % 26]
        bc_scores[m_idx] = log_prior[:, None] + score_seq_trigram_batch(k_bc_az, lp1, lp2, lp3)

    flat = bc_scores.ravel()
    total_h = len(flat)
    k_eff = min(top_k, total_h)
    if k_eff < total_h:
        top_flat = np.argpartition(-flat, k_eff - 1)[:k_eff]
        top_flat = top_flat[np.argsort(-flat[top_flat])]
    else:
        top_flat = np.argsort(-flat)

    # Decode (m_idx, t_idx, d_idx)
    cands: list[tuple[int, int, int]] = []
    screen_hit = False
    for idx_f in top_flat:
        rem = int(idx_f)
        m_i, rem = divmod(rem, U * 26)
        t_i, d_i = divmod(rem, 26)
        cands.append((t_i, m_i, d_i))
        if true_tuple is not None and (t_i, m_i, d_i) == true_tuple:
            screen_hit = True

    # Stage 2: Exact Full-97 Two-Text HMM on all k_eff screened candidates (BC-only conditioning!)
    ct_u8 = np.frombuffer(ct.encode("ascii"), dtype=np.uint8) - 65
    log_post_97 = np.empty(k_eff, dtype=np.float64)
    ene_posts = np.empty((k_eff, 13, 26), dtype=np.float64)

    for i, (t_i, m_i, d_i) in enumerate(cands):
        lm97, post_e = exact_twotext_hmm_forward_backward(
            ct_u8, pos_arr[t_i], inv_arr[t_i], m_i, d_i, p1, p2, BC_CRIB_DICT, eval_positions=ENE_POS_LIST
        )
        log_post_97[i] = float(log_prior[t_i]) + lm97
        ene_posts[i] = post_e if post_e is not None else (1.0 / 26.0)

    max_lp = float(log_post_97.max())
    w97 = np.exp(log_post_97 - max_lp)
    log_z97 = max_lp + math.log(float(w97.sum()))
    w97 /= float(w97.sum())

    # Full-97 BC-only model-averaged per-letter ENE predictive distribution
    q_ene_97 = np.tensordot(w97, ene_posts, axes=([0], [0]))  # (13, 26)
    q_ene_97 = q_ene_97 / np.maximum(q_ene_97.sum(axis=1, keepdims=True), 1e-15)

    ene_bits_97 = -sum(math.log2(max(float(q_ene_97[j, int(ENE_PT_U8[j])]), 1e-12)) for j in range(13)) / 13.0
    ene_map_hits = int(np.sum(np.argmax(q_ene_97, axis=1) == ENE_PT_U8))

    # Top-1 candidate after full-97 HMM reranking
    best_i = int(np.argmax(log_post_97))
    top1_tuple = cands[best_i]
    exact_rec_97 = (true_tuple is not None and top1_tuple == true_tuple)

    # Full-97 marginal evidence (normalized per char: log_z97 / 97)
    return {
        "k_screened": k_eff,
        "screen_hit_true": screen_hit,
        "exact_rec_after_hmm97": exact_rec_97,
        "log_z97_per_char": round(log_z97 / 97.0, 5),
        "max_lp97_per_char": round(max_lp / 97.0, 5),
        "hmm97_bc_only_ene_bits": round(ene_bits_97, 4),
        "hmm97_bc_only_ene_map_hits": ene_map_hits,
        "top1_cand": {"table_idx": top1_tuple[0], "mode": MODE_NAMES[top1_tuple[1]], "delta": top1_tuple[2]},
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Verify 4-letter brute-force HMM oracle
    oracle_hmm = verify_4letter_hmm_oracle()
    print("[oracle-HMM-4] PASS:", oracle_hmm)

    # 2. Disjoint English order-1 & order-2 LMs (6 train authors only)
    lp1, lp2, lp3, eval_contig = train_disjoint_english_trigram()
    p1 = np.exp(lp1)
    p2 = np.exp(lp2)

    # Build catalogs: kryptos_nb (27), sculpture_nb (1,647), dict_200_nb (5,400)
    kry_can = [canon_alphabet(KRYPTOS_ALPHABET)]
    _, sc_can, _, _ = build_dedup_catalog(SCULPTURE_KEYWORDS)
    sc_set = set(sc_can)
    all_dict_words = [w.strip().upper() for w in DICT_PATH.read_text().splitlines() if w.strip()]
    _, full_can, _, _ = build_dedup_catalog(all_dict_words)
    rng_cat = random.Random(0x4E45494748423230)
    disjoint_can = [ca for ca in full_can if ca not in sc_set]
    rng_cat.shuffle(disjoint_can)
    d200_centers = disjoint_can[:200]

    cat_kry_nb = build_neighborhood_catalog(kry_can)
    cat_sc_nb = build_neighborhood_catalog(sc_can)
    cat_d200_nb = build_neighborhood_catalog(d200_centers)

    # Frozen 50 matched K4 shuffles
    rng_null = random.Random(0x484D4D39374E554C)
    k4_buf = list(K4_CIPHERTEXT)
    shuffles_50 = []
    for _ in range(50):
        b = k4_buf.copy()
        rng_null.shuffle(b)
        shuffles_50.append("".join(b))

    # -------------------------------------------------------------------------
    # A. Benchmark Full-97 HMM Upgrade on 40 Unseen Paired Positives (20 clean + 20 one_swap_freq)
    #    on dict_200_nb (top_k = 100 BC-screened) vs 50 Matched Shuffles (full pipeline replay!)
    # -------------------------------------------------------------------------
    ts_a = time.perf_counter()
    print("[Stage 2A] Running 50-shuffle end-to-end null + 40 unseen positives on dict_200_nb (top_k=100)...")

    def _null_d200(ct: str) -> tuple[float, float]:
        r = run_two_stage_hmm_pipeline(cat_d200_nb, ct, lp1, lp2, lp3, p1, p2, top_k=100)
        return r["log_z97_per_char"], r["hmm97_bc_only_ene_bits"]

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        nd200 = list(ex.map(_null_d200, shuffles_50))
    nd_lz = np.array([x[0] for x in nd200])
    nd_bits = np.array([x[1] for x in nd200])
    thresh_lz_95 = float(np.quantile(nd_lz, 0.95))
    thresh_lz_max = float(nd_lz.max())

    eval_authors = ["smith_tut", "wells_worlds", "stevenson_treasure", "buchan_39steps"]
    FREQ_LETTERS = set("ETAOINSRHDLU")
    pos_bench: dict[str, Any] = {}
    for cond in ("clean", "one_swap_freq"):
        scr_hits = rec97_hits = det_q95 = det_max = 0
        bits_list = []
        map_hits_list = []
        for k in range(20):
            a_i = k % 4
            pt_src = eval_contig[eval_authors[(a_i + 1) % 4]]
            rk_src = eval_contig[eval_authors[a_i]]
            pt_base = list(pt_src[12000 + k * 250 : 12000 + k * 250 + N_K4])
            pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_base[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_base)
            rk = rk_src[12000 + k * 250 : 12000 + k * 250 + N_K4]
            parent_ca = d200_centers[k]
            if cond == "clean":
                true_ca = parent_ca
            else:
                fs = next((s for s in range(26) if parent_ca[s] in FREQ_LETTERS and parent_ca[(s + 1) % 26] in FREQ_LETTERS), 1)
                true_ca = swap_adjacent_cyclic(parent_ca, fs)
            m_idx = k % 3
            delta = (k * 7) % 26
            ct = encrypt_keyed_tableau(pt, rk, true_ca, MODE_NAMES[m_idx], delta)
            t_idx = cat_d200_nb["canon_to_idx"][true_ca]
            r = run_two_stage_hmm_pipeline(
                cat_d200_nb, ct, lp1, lp2, lp3, p1, p2, top_k=100, true_tuple=(t_idx, m_idx, delta)
            )
            scr_hits += int(r["screen_hit_true"])
            rec97_hits += int(r["exact_rec_after_hmm97"])
            if r["log_z97_per_char"] >= thresh_lz_95:
                det_q95 += 1
            if r["log_z97_per_char"] >= thresh_lz_max:
                det_max += 1
            bits_list.append(r["hmm97_bc_only_ene_bits"])
            map_hits_list.append(r["hmm97_bc_only_ene_map_hits"])
        pos_bench[cond] = {
            "n_trials": 20,
            "bc_top100_screen_recall": round(scr_hits / 20.0, 4),
            "hmm97_exact_table_mode_delta_rec": round(rec97_hits / 20.0, 4),
            "hmm97_tpr_at_null95": round(det_q95 / 20.0, 4),
            "hmm97_tpr_at_null_max": round(det_max / 20.0, 4),
            "hmm97_mean_bc_only_ene_bits": round(float(np.mean(bits_list)), 4),
            "hmm97_mean_bc_only_ene_map_hits": round(float(np.mean(map_hits_list)), 2),
        }
        print(
            f"   [HMM97 Pos] {cond:14s}: screen_rec={scr_hits}/20 ({scr_hits*5}%) | "
            f"exact_ID={rec97_hits}/20 ({rec97_hits*5}%) | TPR@null_max={det_max}/20 ({det_max*5}%) | "
            f"BC-only ENE_bits={pos_bench[cond]['hmm97_mean_bc_only_ene_bits']:.3f} "
            f"(MAP={pos_bench[cond]['hmm97_mean_bc_only_ene_map_hits']:.2f}/13)"
        )
    print(f"[Stage 2A] Done in {time.perf_counter() - ts_a:.2f}s")

    # -------------------------------------------------------------------------
    # B. Real K4 Full-97 HMM Application on kryptos_center_nb (EXHAUSTIVE 2,106 hyps!)
    #    and sculpture_centers_nb (top_k=200 BC-screened, end-to-end 50-shuffle replay!)
    # -------------------------------------------------------------------------
    ts_b = time.perf_counter()
    k4_hmm: dict[str, Any] = {}

    for fname, cat, tk in [
        ("kryptos_center_nb_exhaustive", cat_kry_nb, 2106),
        ("sculpture_centers_nb_top200", cat_sc_nb, 200),
        ("dict_200_centers_nb_top100", cat_d200_nb, 100),
    ]:
        obs = run_two_stage_hmm_pipeline(cat, K4_CIPHERTEXT, lp1, lp2, lp3, p1, p2, top_k=tk)
        if fname == "dict_200_centers_nb_top100":
            nlz, nbi = nd_lz, nd_bits
        else:
            def _n_fn(ct: str) -> tuple[float, float]:
                r = run_two_stage_hmm_pipeline(cat, ct, lp1, lp2, lp3, p1, p2, top_k=tk)
                return r["log_z97_per_char"], r["hmm97_bc_only_ene_bits"]
            with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
                no = list(ex.map(_n_fn, shuffles_50))
            nlz = np.array([x[0] for x in no])
            nbi = np.array([x[1] for x in no])

        p_lz = float((np.sum(nlz >= obs["log_z97_per_char"]) + 1) / 51.0)
        p_bi = float((np.sum(nbi <= obs["hmm97_bc_only_ene_bits"]) + 1) / 51.0)
        k4_hmm[fname] = {
            "observed": obs,
            "null_50": {
                "p_log_z97": round(p_lz, 4),
                "p_ene_bits_le": round(p_bi, 4),
                "null_log_z97_mean": round(float(nlz.mean()), 5),
                "null_ene_bits_mean": round(float(nbi.mean()), 4),
            },
        }
        print(
            f"[K4 HMM97] {fname:30s} | k={obs['k_screened']:4d} | "
            f"log_z97={obs['log_z97_per_char']:.5f} (null={float(nlz.mean()):.5f}, p={p_lz:.4f}) | "
            f"ENE_bits={obs['hmm97_bc_only_ene_bits']:.4f} (null={float(nbi.mean()):.4f}, p={p_bi:.4f}) | "
            f"MAP={obs['hmm97_bc_only_ene_map_hits']}/13"
        )
    print(f"[Stage 2B] Done in {time.perf_counter() - ts_b:.2f}s")

    out = {
        "protocol_ref": "experiments/running_key_followup/table_neighborhood/PROTOCOL.md",
        "max_threads": MAX_THREADS,
        "oracle_4letter_hmm": oracle_hmm,
        "stage2a_dict200_hmm97_benchmark": pos_bench,
        "stage2b_k4_hmm97_application": k4_hmm,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
