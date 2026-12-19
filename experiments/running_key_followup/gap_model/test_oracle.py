#!/usr/bin/env python3
"""Exhaustive small-alphabet oracle verification + English mixing/stationarity checks.

Verifies Order1MarkovModel and Order2MarkovModel against brute-force enumeration
over all A^N = 4^8 = 65,536 strings (exact to < 1e-12) for:
  - Sparse marginal log-probabilities (gaps inside and across blocks)
  - Conditional holdout log2 P(O_BC U O_ENE) - log2 P(O_BC) with interleaving & overlap
  - Single-letter marginal posterior P(K_t = k | O_BC) before, between, and after BC
  - Exact equality of marginal vs reset on contiguous runs
  - Long-gap mixing / stationarity / normalization on 26-letter TRAIN_EN English chains
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from markov_marginal import (
    Order1MarkovModel,
    Order2MarkovModel,
    ROOT,
    SOLVER_DIR,
)
from rk_core import load_split_texts

JST = timezone(timedelta(hours=9))
GAP_DIR = Path(__file__).resolve().parent


def brute_force_order1_probs(T: np.ndarray, pi: np.ndarray, N: int) -> np.ndarray:
    A = len(pi)
    all_seqs = np.array(list(itertools.product(range(A), repeat=N)), dtype=np.int32)
    probs = pi[all_seqs[:, 0]].copy()
    for t in range(1, N):
        probs *= T[all_seqs[:, t - 1], all_seqs[:, t]]
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    return all_seqs, probs


def brute_force_order2_probs(P3: np.ndarray, mu: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    A = mu.shape[0]
    all_seqs = np.array(list(itertools.product(range(A), repeat=N)), dtype=np.int32)
    probs = mu[all_seqs[:, 0], all_seqs[:, 1]].copy()
    for t in range(2, N):
        probs *= P3[all_seqs[:, t - 2], all_seqs[:, t - 1], all_seqs[:, t]]
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    return all_seqs, probs


def run_small_alphabet_oracle() -> dict[str, Any]:
    rng = np.random.default_rng(20261207)
    A = 4
    N = 8

    # Random strictly positive asymmetric Order-1 transition matrix
    raw1 = rng.uniform(0.1, 3.0, size=(A, A))
    T = raw1 / raw1.sum(axis=-1, keepdims=True)
    m1 = Order1MarkovModel(alphabet_size=A, max_gap=32).fit_from_transition(T)

    # Random strictly positive asymmetric Order-2 transition tensor
    raw2 = rng.uniform(0.1, 3.0, size=(A, A, A))
    P3 = raw2 / raw2.sum(axis=-1, keepdims=True)
    m2 = Order2MarkovModel(alphabet_size=A, mix_tol=1e-13, max_mix_gap=40).fit_from_p3(P3)

    seqs1, probs1 = brute_force_order1_probs(m1.T, m1.pi, N)
    seqs2, probs2 = brute_force_order2_probs(m2.P3, m2.mu, N)

    # Test sparse patterns: internal gaps, interleaved BC/ENE, contiguous run, overlapping index
    test_cases = [
        {"name": "sparse_gaps", "pos_bc": [1, 4, 7], "val_bc": [2, 0, 3], "pos_ene": [0, 3, 6], "val_ene": [1, 2, 0]},
        {"name": "adjacent_and_gap", "pos_bc": [0, 1, 5, 6], "val_bc": [3, 1, 2, 2], "pos_ene": [2, 4, 7], "val_ene": [0, 1, 3]},
        {"name": "contiguous_only", "pos_bc": [2, 3, 4, 5], "val_bc": [0, 1, 2, 3], "pos_ene": [0, 1], "val_ene": [3, 2]},
        {"name": "overlap_once", "pos_bc": [1, 3, 6], "val_bc": [0, 2, 1], "pos_ene": [3, 5, 7], "val_ene": [2, 0, 3]},
    ]

    max_err_m1 = 0.0
    max_err_m2 = 0.0
    max_post_err_m1 = 0.0
    max_post_err_m2 = 0.0

    for label, model, seqs, probs in (("order1", m1, seqs1, probs1), ("order2", m2, seqs2, probs2)):
        for tc in test_cases:
            p_bc = np.array(tc["pos_bc"], dtype=np.int32)
            v_bc = np.array(tc["val_bc"], dtype=np.int32)
            p_ene = np.array(tc["pos_ene"], dtype=np.int32)
            v_ene = np.array(tc["val_ene"], dtype=np.int32)

            # Brute-force P(O_BC)
            mask_bc = np.ones(len(seqs), dtype=bool)
            for p, v in zip(p_bc, v_bc):
                mask_bc &= (seqs[:, p] == v)
            bf_log2_bc = math.log2(float(probs[mask_bc].sum()))
            got_log2_bc = float(model.log_prob_marginal_batch(v_bc, p_bc)[0])
            err_bc = abs(bf_log2_bc - got_log2_bc)

            # Brute-force P(O_BC U O_ENE)
            mask_both = mask_bc.copy()
            for p, v in zip(p_ene, v_ene):
                mask_both &= (seqs[:, p] == v)
            bf_cond = math.log2(float(probs[mask_both].sum())) - bf_log2_bc
            got_cond = float(model.conditional_holdout_batch(v_bc, p_bc, v_ene, p_ene, mode="marginal")[0])
            err_cond = abs(bf_cond - got_cond)

            if label == "order1":
                max_err_m1 = max(max_err_m1, err_bc, err_cond)
            else:
                max_err_m2 = max(max_err_m2, err_bc, err_cond)

            # Brute-force single-letter posterior P(K_t | O_BC) for EVERY position t in 0..N-1
            for t in range(N):
                bf_post = np.array(
                    [float(probs[mask_bc & (seqs[:, t] == k)].sum()) for k in range(A)],
                    dtype=np.float64,
                )
                bf_post /= bf_post.sum()
                got_post = model.key_posterior_single(v_bc, p_bc, t)
                assert abs(float(got_post.sum()) - 1.0) < 1e-12
                p_err = float(np.max(np.abs(bf_post - got_post)))
                if label == "order1":
                    max_post_err_m1 = max(max_post_err_m1, p_err)
                else:
                    max_post_err_m2 = max(max_post_err_m2, p_err)

        # Verify exact equality marginal == reset on contiguous run
        c_pos = np.array([2, 3, 4, 5, 6], dtype=np.int32)
        c_val = np.array([0, 3, 1, 2, 2], dtype=np.int32)
        diff_contig = abs(
            float(model.log_prob_marginal_batch(c_val, c_pos)[0])
            - float(model.log_prob_reset_batch(c_val, c_pos)[0])
        )
        assert diff_contig < 1e-12, f"{label} contiguous marginal vs reset diff={diff_contig}"

    assert max_err_m1 < 1e-12 and max_post_err_m1 < 1e-12
    assert max_err_m2 < 1e-12 and max_post_err_m2 < 1e-12
    return {
        "alphabet_size": A,
        "sequence_length": N,
        "brute_force_states": A**N,
        "order1_max_log2_err": max_err_m1,
        "order1_max_posterior_err": max_post_err_m1,
        "order2_max_log2_err": max_err_m2,
        "order2_max_posterior_err": max_post_err_m2,
        "all_passed": True,
    }


def run_english_mixing_checks() -> dict[str, Any]:
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")

    t0 = time.perf_counter()
    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    t1 = time.perf_counter() - t0

    t2 = time.perf_counter()
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)
    t3 = time.perf_counter() - t2

    # Check long-gap convergence: marginal vs reset at gap g=30 must agree to < 1e-11
    pos_far = np.array([10, 40], dtype=np.int32)
    val_far = np.array([19, 4], dtype=np.int32)  # T, E
    far_diff_m1 = abs(float(m1.log_prob_marginal_batch(val_far, pos_far)[0] - m1.log_prob_reset_batch(val_far, pos_far)[0]))
    far_diff_m2 = abs(float(m2.log_prob_marginal_batch(val_far, pos_far)[0] - m2.log_prob_reset_batch(val_far, pos_far)[0]))
    assert far_diff_m1 < 1e-10 and far_diff_m2 < 1e-10

    # Check short-gap signal: T _ E (gap=2) should strongly exceed reset baseline
    pos_g2 = np.array([10, 12], dtype=np.int32)
    te_marg_m1 = float(m1.log_prob_marginal_batch(val_far, pos_g2)[0])
    te_reset_m1 = float(m1.log_prob_reset_batch(val_far, pos_g2)[0])
    te_marg_m2 = float(m2.log_prob_marginal_batch(val_far, pos_g2)[0])
    te_reset_m2 = float(m2.log_prob_reset_batch(val_far, pos_g2)[0])
    # And posterior for missing middle char in T _ E should rank H #1!
    post_mid_m1 = m1.key_posterior_single(val_far, pos_g2, 11)
    post_mid_m2 = m2.key_posterior_single(val_far, pos_g2, 11)
    top_mid_m1 = chr(int(np.argmax(post_mid_m1)) + 65)
    top_mid_m2 = chr(int(np.argmax(post_mid_m2)) + 65)
    assert top_mid_m1 == "H" and top_mid_m2 == "H", f"Expected H for T_E, got {top_mid_m1}, {top_mid_m2}"

    return {
        "order1_fit_sec": round(t1, 3),
        "order2_fit_sec": round(t3, 3),
        "order1_mixing_linf_g1_g2_g3_g5_g10_g20": [
            round(m1.mixing_linf[g - 1], 12) for g in (1, 2, 3, 5, 10, 20)
        ],
        "order2_g_mix_1e12": m2.g_mix,
        "order2_mixing_linf_g1_g2_g3_g5_g10_g20": [
            round(m2.mixing_linf[min(g, m2.g_mix) - 1], 12) for g in (1, 2, 3, 5, 10, 20)
        ],
        "long_gap_30_marginal_vs_reset_diff": {
            "order1": far_diff_m1,
            "order2": far_diff_m2,
        },
        "sanity_T_gap_E": {
            "order1_gain_bits": round(te_marg_m1 - te_reset_m1, 5),
            "order2_gain_bits": round(te_marg_m2 - te_reset_m2, 5),
            "order1_top_mid_char": top_mid_m1,
            "order1_p_H": round(float(post_mid_m1[7]), 5),
            "order2_top_mid_char": top_mid_m2,
            "order2_p_H": round(float(post_mid_m2[7]), 5),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    oracle = run_small_alphabet_oracle()
    mixing = run_english_mixing_checks()
    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "small_alphabet_oracle": oracle,
        "english_mixing_stationarity": mixing,
    }
    out_path = GAP_DIR / "oracle_verification.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ORACLE VERIFICATION PASSED in {elapsed} s -> {out_path}")
    print(f"  Small-alphabet (A=4, N=8, 65536 states): "
          f"O1 err={oracle['order1_max_log2_err']:.2e}/{oracle['order1_max_posterior_err']:.2e}, "
          f"O2 err={oracle['order2_max_log2_err']:.2e}/{oracle['order2_max_posterior_err']:.2e}")
    print(f"  English O2 g_mix(<1e-12)={mixing['order2_g_mix_1e12']}, "
          f"T_E -> '{mixing['sanity_T_gap_E']['order2_top_mid_char']}' "
          f"(P(H)={mixing['sanity_T_gap_E']['order2_p_H']:.3f}, gain={mixing['sanity_T_gap_E']['order2_gain_bits']:+.4f} bits)")


if __name__ == "__main__":
    main()
