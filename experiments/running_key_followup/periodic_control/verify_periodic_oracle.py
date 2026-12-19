"""Small-alphabet exhaustive oracle verification for periodic_models.py.

Verifies to machine precision (< 1e-11):
  1. Point-by-point agreement of exact_periodic_inference vs brute-force enumeration
     of all A^p keys on A=4, N=10 (bc_start=6, bc_len=3) across 3 modes x 2 key priors
     x p in {2, 3, 4, 5, 6} (both log P(C | BC) and all (N, A) posterior marginals).
  2. Exact Near-N Degeneracy Theorem on A=4, N=7:
       - exact_periodic_inference(p=N, english) == exact_rk_inference()  (< 1e-12)
       - exact_periodic_inference(p=N, uniform) == -N * log(A)           (< 1e-12)
  3. Exact Normalization sum_{C in Sigma^7} P(C | BC, H) == 1.000000000000 over all
     3^7 = 2,187 ciphertexts on A=3, N=7 for H_PER (p=1..4, english & uniform) AND
     H_PER_RESET (p=1, 2).

Saves results/periodic_oracle_verification.json. Max threads: 1.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ID_DIR = Path(__file__).resolve().parent.parent / "identification"
if str(ID_DIR) not in sys.path:
    sys.path.insert(0, str(ID_DIR))

from exact_models import exact_rk_inference, exact_stationary_dist, log_prob_crib_block
from periodic_models import exact_periodic_1reset, exact_periodic_inference, pt_from_ck_scalar

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def brute_force_periodic(ct, bc_start, bc_vals, mode, p, pi, T, key_prior):
    N, A = len(ct), len(pi)
    post = np.zeros((N, A), dtype=np.float64)
    total = 0.0
    for key in itertools.product(range(A), repeat=p):
        pt = [pt_from_ck_scalar(int(ct[i]), key[i % p], mode, A) for i in range(N)]
        if any(pt[bc_start + j] != int(bc_vals[j]) for j in range(len(bc_vals))):
            continue
        pp = float(pi[pt[0]])
        for i in range(1, N):
            pp *= float(T[pt[i - 1], pt[i]])
        if key_prior == "uniform":
            pk = (1.0 / A) ** p
        else:
            pk = float(pi[key[0]])
            for r in range(1, p):
                pk *= float(T[key[r - 1], key[r]])
        w = pp * pk
        total += w
        for i in range(N):
            post[i, pt[i]] += w
    if total == 0.0:
        return -math.inf, None
    post /= total
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, np.log(pi), np.log(T))
    return math.log(total) - log_p_bc, post


def main() -> None:
    T4 = np.array([
        [0.52, 0.28, 0.12, 0.08],
        [0.14, 0.46, 0.26, 0.14],
        [0.10, 0.18, 0.50, 0.22],
        [0.24, 0.11, 0.15, 0.50],
    ], dtype=np.float64)
    pi4 = exact_stationary_dist(T4)
    lpi4, lT4 = np.log(pi4), np.log(T4)

    ct10 = np.array([2, 0, 3, 1, 1, 2, 0, 3, 1, 2], dtype=np.int64)
    bc_start, bc_vals = 6, np.array([1, 2, 0], dtype=np.int64)

    # 1. Brute-force vs DP (30 cases)
    max_lp_err, max_m_err = 0.0, 0.0
    checked = 0
    for mode in ("vigenere", "beaufort", "variant"):
        for kp in ("english", "uniform"):
            for p in (2, 3, 4, 5, 6):
                bf_lp, bf_post = brute_force_periodic(ct10, bc_start, bc_vals, mode, p, pi4, T4, kp)
                dp = exact_periodic_inference(ct10, bc_start, bc_vals, mode, p, lpi4, lT4, kp, True)
                checked += 1
                if math.isinf(bf_lp):
                    assert not dp["feasible"]
                else:
                    assert dp["feasible"]
                    max_lp_err = max(max_lp_err, abs(bf_lp - dp["log_p_c_given_bc"]))
                    max_m_err = max(max_m_err, float(np.max(np.abs(bf_post - dp["posterior_marginals"]))))
    assert max_lp_err < 1e-11 and max_m_err < 1e-11

    # 2. Exact Near-N Degeneracy Theorem (p == N on A=4, N=7)
    ct7 = np.array([2, 0, 3, 1, 1, 2, 0], dtype=np.int64)
    bc2 = np.array([1, 2], dtype=np.int64)
    degen_rk_err = 0.0
    degen_null_err = 0.0
    for mode in ("vigenere", "beaufort", "variant"):
        r_rk = exact_rk_inference(ct7, 4, bc2, mode, lpi4, lT4)
        r_per_eng = exact_periodic_inference(ct7, 4, bc2, mode, 7, lpi4, lT4, "english", True)
        r_per_uni = exact_periodic_inference(ct7, 4, bc2, mode, 7, lpi4, lT4, "uniform", True)
        degen_rk_err = max(degen_rk_err, abs(r_rk["log_p_c_given_bc"] - r_per_eng["log_p_c_given_bc"]))
        degen_rk_err = max(degen_rk_err, float(np.max(np.abs(r_rk["posterior_marginals"] - r_per_eng["posterior_marginals"]))))
        degen_null_err = max(degen_null_err, abs((-7.0 * math.log(4.0)) - r_per_uni["log_p_c_given_bc"]))
    assert degen_rk_err < 1e-12 and degen_null_err < 1e-12

    # 3. Exact Normalization over ALL 3^7 = 2,187 ciphertexts (A=3, N=7, bc_start=4, bc_len=2)
    T3 = np.array([[0.60, 0.25, 0.15], [0.20, 0.55, 0.25], [0.15, 0.30, 0.55]], dtype=np.float64)
    pi3 = exact_stationary_dist(T3)
    lpi3, lT3 = np.log(pi3), np.log(T3)
    bc3 = np.array([0, 2], dtype=np.int64)
    all_c = [np.array(t, dtype=np.int64) for t in itertools.product(range(3), repeat=7)]
    norm_checks = {}
    for kp in ("english", "uniform"):
        for p in (1, 2, 3, 4):
            s = sum(
                math.exp(r["log_p_c_given_bc"])
                for c in all_c
                if (r := exact_periodic_inference(c, 4, bc3, "vigenere", p, lpi3, lT3, kp, False))["feasible"]
            )
            assert abs(s - 1.0) < 1e-11, (kp, p, s)
            norm_checks[f"H_PER_{kp}_p{p}"] = round(s, 12)

    for p in (1, 2):
        s_r = sum(
            math.exp(r["log_p_c_given_bc"])
            for c in all_c
            if (r := exact_periodic_1reset(c, 4, bc3, "vigenere", p, lpi3, lT3, "english"))["feasible"]
        )
        assert abs(s_r - 1.0) < 1e-11, (p, s_r)
        norm_checks[f"H_PER_RESET_english_p{p}"] = round(s_r, 12)

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "test1_bruteforce_A4_N10": {
            "cases_checked": checked,
            "max_log_p_err": float(f"{max_lp_err:.3e}"),
            "max_marginal_err": float(f"{max_m_err:.3e}"),
        },
        "test2_near_N_degeneracy_theorem_A4_N7": {
            "H_PER_pN_english_vs_H_RK_max_err": float(f"{degen_rk_err:.3e}"),
            "H_PER_pN_uniform_vs_H_NULL_max_err": float(f"{degen_null_err:.3e}"),
        },
        "test3_exact_normalization_all_2187_ciphertexts_A3_N7": norm_checks,
        "all_checks_passed": True,
    }
    out = RESULTS_DIR / "periodic_oracle_verification.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"ALL PERIODIC ORACLE CHECKS PASSED! Saved {out}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
