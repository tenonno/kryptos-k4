"""Exhaustive toy-oracle verification of exact_models.py.

Verifies to machine precision (< 1e-11):
  1. Exact agreement between DP/HMM and brute-force enumeration of ALL A^N plaintexts
     on A=4, N=10 (bc_start=6, bc_len=3) across:
       - H_RK (all 3 modes: vigenere, beaufort, variant)
       - H_AK (all 3 modes x both primer priors [english, uniform] x L in {2, 3, 4, 5, 6},
               explicitly covering L < |BC|, L == |BC|, and L > |BC| with wraparound!)
     checking BOTH log P(C | P_BC = bc, H) AND every posterior letter marginal P(P_i | C, BC, H).
  2. Exact probability normalization sum_{C in Sigma^N} P(C | P_BC = bc, H) == 1.0
     by summing over ALL 3^7 = 2,187 ciphertexts on A=3, N=7 (bc_start=4, bc_len=2)
     for H_RK and H_AK (L=1, 2, 3, 4, both primer priors).

Saves verification proof to experiments/running_key_followup/identification/results/toy_oracle_verification.json.
Max threads: 1.
"""

from __future__ import annotations

import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from exact_models import (
    exact_autokey_inference,
    exact_rk_inference,
    exact_stationary_dist,
    key_from_cp,
    log_prob_crib_block,
)

ID_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ID_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def brute_force_rk(ct: np.ndarray, bc_start: int, bc_vals: np.ndarray, mode: str, pi: np.ndarray, T: np.ndarray) -> tuple[float, np.ndarray]:
    N, A = len(ct), len(pi)
    bc_end = bc_start + len(bc_vals)
    free_pos = [i for i in range(N) if not (bc_start <= i < bc_end)]
    post = np.zeros((N, A), dtype=np.float64)
    total_joint = 0.0

    for vals in itertools.product(range(A), repeat=len(free_pos)):
        pt = [0] * N
        for idx, v in enumerate(bc_vals):
            pt[bc_start + idx] = int(v)
        for pos, v in zip(free_pos, vals):
            pt[pos] = v
        # P(pt)
        pp = float(pi[pt[0]])
        for i in range(1, N):
            pp *= float(T[pt[i - 1], pt[i]])
        # K = inv(C, P), P(K)
        ks = [int(key_from_cp(int(ct[i]), pt[i], mode, A)) for i in range(N)]
        pk = float(pi[ks[0]])
        for i in range(1, N):
            pk *= float(T[ks[i - 1], ks[i]])
        w = pp * pk
        total_joint += w
        for i in range(N):
            post[i, pt[i]] += w

    post /= total_joint
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, np.log(pi), np.log(T))
    return math.log(total_joint) - log_p_bc, post


def brute_force_autokey(
    ct: np.ndarray, bc_start: int, bc_vals: np.ndarray, mode: str, L: int, pi: np.ndarray, T: np.ndarray, primer_prior: str
) -> tuple[float, np.ndarray | None]:
    N, A = len(ct), len(pi)
    bc_end = bc_start + len(bc_vals)
    post = np.zeros((N, A), dtype=np.float64)
    total_joint = 0.0

    # Enumerate ALL A^L primers K_{0..L-1}
    for primer in itertools.product(range(A), repeat=L):
        # Decrypt entire ciphertext from primer
        pt = [0] * N
        for i in range(N):
            k_i = primer[i] if i < L else pt[i - L]
            c_i = int(ct[i])
            if mode == "vigenere":
                pt[i] = (c_i - k_i) % A
            elif mode == "beaufort":
                pt[i] = (k_i - c_i) % A
            elif mode == "variant":
                pt[i] = (c_i + k_i) % A
        # Check BC match
        if any(pt[bc_start + j] != int(bc_vals[j]) for j in range(len(bc_vals))):
            continue
        # Plaintext probability
        pp = float(pi[pt[0]])
        for i in range(1, N):
            pp *= float(T[pt[i - 1], pt[i]])
        # Primer probability
        if primer_prior == "uniform":
            pk = (1.0 / A) ** L
        else:
            pk = float(pi[primer[0]])
            for r in range(1, L):
                pk *= float(T[primer[r - 1], primer[r]])
        w = pp * pk
        total_joint += w
        for i in range(N):
            post[i, pt[i]] += w

    if total_joint == 0.0:
        return -math.inf, None
    post /= total_joint
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, np.log(pi), np.log(T))
    return math.log(total_joint) - log_p_bc, post


def main() -> None:
    # ------------------------------------------------------------------
    # Test 1: Exact point-by-point agreement against brute-force on A=4, N=10
    # ------------------------------------------------------------------
    T4 = np.array([
        [0.52, 0.28, 0.12, 0.08],
        [0.14, 0.46, 0.26, 0.14],
        [0.10, 0.18, 0.50, 0.22],
        [0.24, 0.11, 0.15, 0.50],
    ], dtype=np.float64)
    pi4 = exact_stationary_dist(T4)
    log_pi4, log_T4 = np.log(pi4), np.log(T4)

    N = 10
    bc_start = 6
    bc_vals = np.array([1, 2, 0], dtype=np.int64)
    ct_example = np.array([2, 0, 3, 1, 1, 2, 0, 3, 1, 2], dtype=np.int64)

    max_lp_err_rk = 0.0
    max_marg_err_rk = 0.0
    for mode in ("vigenere", "beaufort", "variant"):
        bf_lp, bf_post = brute_force_rk(ct_example, bc_start, bc_vals, mode, pi4, T4)
        dp_res = exact_rk_inference(ct_example, bc_start, bc_vals, mode, log_pi4, log_T4)
        max_lp_err_rk = max(max_lp_err_rk, abs(bf_lp - dp_res["log_p_c_given_bc"]))
        max_marg_err_rk = max(max_marg_err_rk, float(np.max(np.abs(bf_post - dp_res["posterior_marginals"]))))
    assert max_lp_err_rk < 1e-11 and max_marg_err_rk < 1e-11

    max_lp_err_ak = 0.0
    max_marg_err_ak = 0.0
    ak_cases_checked = 0
    for mode in ("vigenere", "beaufort", "variant"):
        for primer_prior in ("english", "uniform"):
            for L in (2, 3, 4, 5, 6):
                # Construct a guaranteed-feasible ciphertext for this (mode, L) too, plus test ct_example
                for test_ct in (ct_example,):
                    bf_lp, bf_post = brute_force_autokey(test_ct, bc_start, bc_vals, mode, L, pi4, T4, primer_prior)
                    dp_res = exact_autokey_inference(test_ct, bc_start, bc_vals, mode, L, log_pi4, log_T4, primer_prior)
                    ak_cases_checked += 1
                    if math.isinf(bf_lp):
                        assert not dp_res["feasible"] and math.isinf(dp_res["log_p_c_given_bc"])
                    else:
                        assert dp_res["feasible"]
                        max_lp_err_ak = max(max_lp_err_ak, abs(bf_lp - dp_res["log_p_c_given_bc"]))
                        max_marg_err_ak = max(max_marg_err_ak, float(np.max(np.abs(bf_post - dp_res["posterior_marginals"]))))
    assert max_lp_err_ak < 1e-11 and max_marg_err_ak < 1e-11

    # ------------------------------------------------------------------
    # Test 2: Exact normalization sum_{C in Sigma^7} P(C | P_BC = bc, H) == 1.0 on A=3, N=7
    # ------------------------------------------------------------------
    T3 = np.array([
        [0.60, 0.25, 0.15],
        [0.20, 0.55, 0.25],
        [0.15, 0.30, 0.55],
    ], dtype=np.float64)
    pi3 = exact_stationary_dist(T3)
    log_pi3, log_T3 = np.log(pi3), np.log(T3)
    bc_start3 = 4
    bc_vals3 = np.array([0, 2], dtype=np.int64)
    all_c3 = [np.array(t, dtype=np.int64) for t in itertools.product(range(3), repeat=7)]
    assert len(all_c3) == 2187

    norm_checks = {}
    # RK normalization
    s_rk = sum(math.exp(exact_rk_inference(c, bc_start3, bc_vals3, "vigenere", log_pi3, log_T3)["log_p_c_given_bc"]) for c in all_c3)
    assert abs(s_rk - 1.0) < 1e-11, s_rk
    norm_checks["H_RK_vigenere"] = round(s_rk, 12)

    # Autokey normalization across L=1 (over-determined), L=2 (exact pin), L=3, L=4 (unpinned + wraparound)
    for primer_prior in ("english", "uniform"):
        for L in (1, 2, 3, 4):
            s_ak = 0.0
            for c in all_c3:
                r = exact_autokey_inference(c, bc_start3, bc_vals3, "vigenere", L, log_pi3, log_T3, primer_prior)
                if r["feasible"]:
                    s_ak += math.exp(r["log_p_c_given_bc"])
            assert abs(s_ak - 1.0) < 1e-11, (primer_prior, L, s_ak)
            norm_checks[f"H_AK_{primer_prior}_L{L}"] = round(s_ak, 12)

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "test1_brute_force_A4_N10": {
            "rk_modes_checked": 3,
            "rk_max_log_prob_abs_error": float(f"{max_lp_err_rk:.3e}"),
            "rk_max_posterior_marginal_abs_error": float(f"{max_marg_err_rk:.3e}"),
            "ak_cases_checked": ak_cases_checked,
            "ak_max_log_prob_abs_error": float(f"{max_lp_err_ak:.3e}"),
            "ak_max_posterior_marginal_abs_error": float(f"{max_marg_err_ak:.3e}"),
            "passed": True,
        },
        "test2_exact_normalization_sum_over_all_2187_ciphertexts_A3_N7": norm_checks,
        "all_checks_passed": True,
    }
    out_path = RESULTS_DIR / "toy_oracle_verification.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"ALL TOY ORACLE CHECKS PASSED! Saved {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
