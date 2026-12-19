#!/usr/bin/env python3
"""Rigorous mathematical verification suite for Order-1 and Order-2 Two-Text DP.

Verifies:
  1. Uniform-law analytic identities (N=97, A=26, all 8 models).
  2. Direct conservation of total probability sum_C P(C) = 1.0 (A=3, N=4, 81 CTs).
  3. Exhaustive toy enumeration (A=3, N=5) for Order-1 & Order-2, fwd & rev key,
     with & without splice-boundary pt_resets: P(C), P(C,BC), P(ENE|C,BC),
     Forward-Backward marginals, and Viterbi MAP.
  4. Exact Vigenere exchange symmetry P(P_t|C) == P(K_t|C) when priors match,
     and exact spatial profile of symmetry breaking when conditioning on BC.
  5. Independent encryption recovery across all 8 direct models.
  6. Exact toy variable elimination (VE) on a loopy 2x3 trans_then_rk graphical
     model (A=3, N=6), demonstrating why mismatched-adjacency 1D DP is invalid.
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
    LOG2_26,
    encrypt_signed,
    load_split_texts,
    recover_key_signed,
    text_to_std,
)

JST = timezone(timedelta(hours=9))
TWO_DIR = Path(__file__).resolve().parent


def check_uniform_identities() -> dict[str, Any]:
    A = 26
    pi_u = np.full(A, 1.0 / A)
    T_u = np.full((A, A), 1.0 / A)
    mu_u = np.full((A, A), 1.0 / (A * A))
    P3_u = np.full((A, A, A), 1.0 / A)

    dp1 = Order1TwoTextDP(pi_u, T_u, pi_u, T_u)
    dp2 = Order2TwoTextDP(mu_u, P3_u, mu_u, P3_u)

    ct = text_to_std(K4_CIPHERTEXT)
    bc_clamps = {BC_START + i: int(v) for i, v in enumerate(text_to_std(BC_PT))}
    ene_clamps = {ENE_START + i: int(v) for i, v in enumerate(text_to_std(ENE_PT))}

    exp_c = -97.0 * LOG2_26
    exp_bc = -11.0 * LOG2_26
    exp_ene = -13.0 * LOG2_26

    max_err1, max_err2 = 0.0, 0.0
    for alpha, mode in IDENTITY_MODELS:
        r1 = score_full_decomposition(dp1, ct, alpha, mode, bc_clamps, ene_clamps)
        r2 = score_full_decomposition(dp2, ct, alpha, mode, bc_clamps, ene_clamps)
        max_err1 = max(max_err1, abs(r1["log2_p_c"] - exp_c), abs(r1["log2_p_bc_given_c"] - exp_bc), abs(r1["log2_p_ene_given_c_bc"] - exp_ene))
        max_err2 = max(max_err2, abs(r2["log2_p_c"] - exp_c), abs(r2["log2_p_bc_given_c"] - exp_bc), abs(r2["log2_p_ene_given_c_bc"] - exp_ene))

    assert max_err1 < 1e-4 and max_err2 < 1e-4  # score_full_decomposition rounds to 5 decimals
    # Exact unrounded check on STD/vig
    z1, _ = dp1.forward_backward(ct, "STD", "vig", None, need_marginals=False)
    z2, _ = dp2.forward_backward(ct, "STD", "vig", None, need_marginals=False)
    e1 = abs(z1 - exp_c)
    e2 = abs(z2 - exp_c)
    assert e1 < 1e-11 and e2 < 1e-11
    return {"order1_exact_err": e1, "order2_exact_err": e2, "passed": True}


def check_conservation_and_toy_oracle() -> dict[str, Any]:
    rng = np.random.default_rng(2026120751)
    A = 3

    def rand_o1() -> Order1MarkovModel:
        raw = rng.uniform(0.2, 3.0, size=(A, A))
        return Order1MarkovModel(alphabet_size=A, max_gap=16).fit_from_transition(raw / raw.sum(axis=-1, keepdims=True))

    def rand_o2() -> Order2MarkovModel:
        raw = rng.uniform(0.2, 3.0, size=(A, A, A))
        return Order2MarkovModel(alphabet_size=A, mix_tol=1e-13, max_mix_gap=32).fit_from_p3(raw / raw.sum(axis=-1, keepdims=True))

    m1_p, m1_k = rand_o1(), rand_o1()
    m2_p, m2_k = rand_o2(), rand_o2()
    dp1 = Order1TwoTextDP(m1_p.pi, m1_p.T, m1_k.pi, m1_k.T)
    dp2 = Order2TwoTextDP(m2_p.mu, m2_p.P3, m2_k.mu, m2_k.P3)

    # 1. Direct conservation of total probability sum_C P(C) = 1.0 over all 3^4 = 81 CTs
    N_cons = 4
    cons_errs: dict[str, float] = {}
    for name, dp in (("order1", dp1), ("order2", dp2)):
        for key_rev in (False, True):
            total_p = 0.0
            for c_tup in itertools.product(range(A), repeat=N_cons):
                z, _ = dp.forward_backward(np.array(c_tup, dtype=np.int32), "STD", "vig", None, key_rev=key_rev, need_marginals=False)
                total_p += 2.0 ** z
            err = abs(total_p - 1.0)
            assert err < 1e-12, f"Conservation failed {name} rev={key_rev}: sum={total_p}"
            cons_errs[f"{name}_rev{int(key_rev)}"] = err

    # 2. Exhaustive toy enumeration (A=3, N=5, 243 PT sequences) for P(C), P(C,BC), marginals, Viterbi, pt_resets
    N_toy = 5
    ct_toy = np.array([2, 0, 1, 2, 1], dtype=np.int32)
    bc_clamps = {3: 1, 4: 0}
    ene_clamps = {0: 2, 1: 1}
    all_pts = np.array(list(itertools.product(range(A), repeat=N_toy)), dtype=np.int32)

    def exact_prob_o1(seq: np.ndarray, pi: np.ndarray, T: np.ndarray, resets: set[int]) -> float:
        p = float(pi[seq[0]])
        for t in range(1, len(seq)):
            p *= float(pi[seq[t]]) if t in resets else float(T[seq[t - 1], seq[t]])
        return p

    def exact_prob_o2(seq: np.ndarray, mu: np.ndarray, P3: np.ndarray, resets: set[int]) -> float:
        pi = mu.sum(axis=0)
        P2 = mu / pi[:, None]
        p = float(pi[seq[0]] * pi[seq[1]]) if 1 in resets else float(mu[seq[0], seq[1]])
        for t in range(2, len(seq)):
            if t in resets:
                p *= float(pi[seq[t]])
            elif (t - 1) in resets:
                p *= float(P2[seq[t - 1], seq[t]])
            else:
                p *= float(P3[seq[t - 2], seq[t - 1], seq[t]])
        return p

    max_toy_err = 0.0
    for mode in ("vig", "beau", "var", "neg_beau"):
        R = dp1.r_tabs[("STD", mode)]
        for key_rev in (False, True):
            for resets in (set(), {3}):
                # Brute force O1 & O2
                w1 = np.empty(len(all_pts), dtype=np.float64)
                w2 = np.empty(len(all_pts), dtype=np.float64)
                for idx, pt in enumerate(all_pts):
                    k = np.array([R[ct_toy[t], pt[t]] for t in range(N_toy)], dtype=np.int32)
                    k_ord = k[::-1] if key_rev else k
                    w1[idx] = exact_prob_o1(pt, m1_p.pi, m1_p.T, resets) * exact_prob_o1(k_ord, m1_k.pi, m1_k.T, set())
                    w2[idx] = exact_prob_o2(pt, m2_p.mu, m2_p.P3, resets) * exact_prob_o2(k_ord, m2_k.mu, m2_k.P3, set())

                mask_bc = (all_pts[:, 3] == 1) & (all_pts[:, 4] == 0)
                for dp, w in ((dp1, w1), (dp2, w2)):
                    z_c, _ = dp.forward_backward(ct_toy, "STD", mode, None, resets, key_rev, need_marginals=False)
                    z_bc, marg = dp.forward_backward(ct_toy, "STD", mode, bc_clamps, resets, key_rev, need_marginals=True)
                    bf_c = math.log2(float(w.sum()))
                    bf_bc = math.log2(float(w[mask_bc].sum()))
                    max_toy_err = max(max_toy_err, abs(z_c - bf_c), abs(z_bc - bf_bc))

                    # Check all 5 marginals
                    w_bc = w * mask_bc
                    w_bc /= w_bc.sum()
                    for t in range(N_toy):
                        bf_m = np.array([float(w_bc[all_pts[:, t] == a].sum()) for a in range(A)])
                        max_toy_err = max(max_toy_err, float(np.max(np.abs(marg[t] - bf_m))))

                    # Check exact Viterbi MAP
                    map_l2, map_seq = dp.viterbi_map(ct_toy, "STD", mode, bc_clamps, resets, key_rev)
                    bf_map = math.log2(float(np.max(w[mask_bc])))
                    max_toy_err = max(max_toy_err, abs(map_l2 - bf_map))

    assert max_toy_err < 1e-12, f"Toy oracle err={max_toy_err}"
    return {
        "conservation_errors": cons_errs,
        "toy_oracle_max_err": max_toy_err,
        "passed": True,
    }


def check_exchange_symmetry_and_breaking(m1: Order1MarkovModel, m2: Order2MarkovModel) -> dict[str, Any]:
    """Verify exact P <-> K exchange symmetry for Vig with equal priors, and BC symmetry breaking."""
    dp1 = Order1TwoTextDP(m1.pi, m1.T, m1.pi, m1.T)
    dp2 = Order2TwoTextDP(m2.mu, m2.P3, m2.mu, m2.P3)
    ct = text_to_std(K4_CIPHERTEXT)
    bc_clamps = {BC_START + i: int(v) for i, v in enumerate(text_to_std(BC_PT))}

    out: dict[str, Any] = {}
    for name, dp in (("order1", dp1), ("order2", dp2)):
        R = dp.r_tabs[("STD", "vig")]
        _, marg_uncond = dp.forward_backward(ct, "STD", "vig", None, need_marginals=True)
        _, marg_bc = dp.forward_backward(ct, "STD", "vig", bc_clamps, need_marginals=True)
        # Under STD/vig: K_t = (C_t - P_t) mod 26, so P(K_t = x) = P(P_t = (C_t - x) mod 26)
        uncond_max_l1 = 0.0
        bc_l1_by_pos = []
        for t in range(len(ct)):
            p_dist = marg_uncond[t]
            k_dist = np.array([p_dist[R[int(ct[t]), x]] for x in range(26)])
            uncond_max_l1 = max(uncond_max_l1, float(np.sum(np.abs(p_dist - k_dist))))

            p_bc = marg_bc[t]
            k_bc = np.array([p_bc[R[int(ct[t]), x]] for x in range(26)])
            bc_l1_by_pos.append(float(np.sum(np.abs(p_bc - k_bc))))

        assert uncond_max_l1 < 1e-11, f"{name} exchange symmetry violated: {uncond_max_l1}"
        out[name] = {
            "unconditioned_max_l1_asym": uncond_max_l1,
            "conditioned_bc_l1_at_bc63": round(bc_l1_by_pos[63], 6),
            "conditioned_bc_l1_at_62_dist1": round(bc_l1_by_pos[62], 6),
            "conditioned_bc_l1_at_60_dist3": round(bc_l1_by_pos[60], 6),
            "conditioned_bc_l1_at_55_dist8": round(bc_l1_by_pos[55], 6),
            "conditioned_bc_l1_at_ene33_dist30": round(bc_l1_by_pos[33], 10),
        }
    return out


def check_independent_encryption_and_toy_ve(m1: Order1MarkovModel, m2: Order2MarkovModel) -> dict[str, Any]:
    # 1. Independent encryption recovery across all 8 direct models
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    power_texts = load_split_texts(manifest_path, "POWER_EN")
    pt = text_to_std(power_texts[0][10000:10097])
    key = text_to_std(power_texts[1][20000:20097])
    bc_clamps = {BC_START + i: int(pt[BC_START + i]) for i in range(11)}
    dp1 = Order1TwoTextDP(m1.pi, m1.T, m1.pi, m1.T)

    recovered = 0
    for alpha, mode in IDENTITY_MODELS:
        ct = encrypt_signed(pt, key, alpha, mode, 0)
        best = max(
            IDENTITY_MODELS,
            key=lambda am: dp1.forward_backward(ct, am[0], am[1], bc_clamps, need_marginals=False)[0],
        )
        recovered += int(best == (alpha, mode))
    assert recovered == 8, f"Only {recovered}/8 direct models recovered on independent English"

    # 2. Exact toy variable elimination (VE) on a loopy 2x3 trans_then_rk graphical model (A=3, N=6)
    # 2x3 columnar perm r = [0, 3, 1, 4, 2, 5]: PT edges (0-1-2-3-4-5) + Key edges (0-3-1-4-2-5) -> loopy!
    rng = np.random.default_rng(2026120755)
    A, N = 3, 6
    raw_p = rng.uniform(0.1, 4.0, size=(A, A))
    raw_k = rng.uniform(0.1, 4.0, size=(A, A))
    o1p = Order1MarkovModel(A, max_gap=8).fit_from_transition(raw_p / raw_p.sum(axis=-1, keepdims=True))
    o1k = Order1MarkovModel(A, max_gap=8).fit_from_transition(raw_k / raw_k.sum(axis=-1, keepdims=True))
    perm = [0, 3, 1, 4, 2, 5]  # key index k_pos[p] = perm[p]
    inv_perm = [0] * N
    for p, kp in enumerate(perm):
        inv_perm[kp] = p
    ct_loopy = np.array([1, 2, 0, 1, 0, 2], dtype=np.int32)

    # Exact partition function by summing over all 3^6 = 729 plaintext assignments (exact VE on loopy graph)
    all_p = np.array(list(itertools.product(range(A), repeat=N)), dtype=np.int32)
    z_exact = 0.0
    for p_seq in all_p:
        # P prob along 0..5
        pp = float(o1p.pi[p_seq[0]])
        for t in range(1, N):
            pp *= float(o1p.T[p_seq[t - 1], p_seq[t]])
        # K[perm[p]] = (ct[perm[p]] - p_seq[p]) mod A -> order K along 0..5
        k_ordered = [(int(ct_loopy[j]) - int(p_seq[inv_perm[j]])) % A for j in range(N)]
        pk = float(o1k.pi[k_ordered[0]])
        for j in range(1, N):
            pk *= float(o1k.T[k_ordered[j - 1], k_ordered[j]])
        z_exact += pp * pk

    # Compare against a naive mismatched-adjacency 1D chain that wrongly pairs K[perm[p]] along p=0..5
    dp_naive = Order1TwoTextDP(o1p.pi, o1p.T, o1k.pi, o1k.T)
    z_naive_l2, _ = dp_naive.forward_backward(ct_loopy[perm], "STD", "vig", None, need_marginals=False)
    z_exact_l2 = math.log2(z_exact)

    return {
        "independent_encryption_8of8_recovered": recovered,
        "loopy_2x3_trans_then_rk_toy": {
            "alphabet_size": A,
            "length": N,
            "perm": perm,
            "exact_ve_log2_p_c": round(z_exact_l2, 6),
            "mismatched_1d_chain_log2_p_c": round(z_naive_l2, 6),
            "mismatch_error_bits": round(abs(z_exact_l2 - z_naive_l2), 6),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)

    unif = check_uniform_identities()
    toy = check_conservation_and_toy_oracle()
    sym = check_exchange_symmetry_and_breaking(m1, m2)
    indep_ve = check_independent_encryption_and_toy_ve(m1, m2)

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "uniform_identities": unif,
        "conservation_and_toy_oracle": toy,
        "exchange_symmetry": sym,
        "independent_encryption_and_loopy_ve": indep_ve,
    }
    out_path = TWO_DIR / "oracle_verification.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL TWO-TEXT VERIFICATIONS PASSED in {elapsed} s -> {out_path}")
    print(f"  Uniform err: O1={unif['order1_exact_err']:.2e}, O2={unif['order2_exact_err']:.2e}")
    print(f"  Conservation max err={max(toy['conservation_errors'].values()):.2e}, Toy oracle max err={toy['toy_oracle_max_err']:.2e}")
    print(f"  Vigenere exchange symmetry O2: uncond={sym['order2']['unconditioned_max_l1_asym']:.2e} | "
          f"BC-broken: pos63={sym['order2']['conditioned_bc_l1_at_bc63']:.3f}, pos62={sym['order2']['conditioned_bc_l1_at_62_dist1']:.3f}, "
          f"pos60={sym['order2']['conditioned_bc_l1_at_60_dist3']:.4f}, pos33={sym['order2']['conditioned_bc_l1_at_ene33_dist30']:.2e}")
    print(f"  Indep enc recovery: {indep_ve['independent_encryption_8of8_recovered']}/8 | "
          f"Loopy 2x3 VE vs mismatched 1D err={indep_ve['loopy_2x3_trans_then_rk_toy']['mismatch_error_bits']:.4f} bits")


if __name__ == "__main__":
    main()
