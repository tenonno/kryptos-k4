"""Small-alphabet exhaustive oracle verification for error_models.py:
  - Primary channel: E1_ct_sub (exact_rk_1sub, exact_autokey_1sub)
  - Secondary channel: E1_ct_del (exact_rk_1del, exact_autokey_1del)

Verifies to machine precision (< 1e-11):
  1. Point-by-point agreement of fast local-surgery exact_rk_1sub and exact_autokey_1sub
     against brute-force evaluation of all N*(A-1) mutated ciphertexts on A=4, N=10
     across all 3 modes (vig, beau, var), both primer priors (english, uniform), and
     L in {2, 3, 4, 5, 6} (both log P(C_obs | BC) and full error-location posterior!).
  2. Point-by-point agreement of fast exact_rk_1del against explicit brute-force sum
     over all d in D_valid and c_del in 0..A-1 on A=4, N_obs=8 (9 -> 8 geometry).
  3. Exact probability normalization sum_{C_obs in Sigma^6} P(C_obs | BC, H) == 1.0
     over all 3^6 = 729 observed ciphertexts on A=3, N_obs=6 for BOTH 1-sub and 1-del.

Saves results/error_oracle_verification.json. Max threads: 1.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ID_DIR = Path(__file__).resolve().parent.parent / "identification"
if str(ID_DIR) not in sys.path:
    sys.path.insert(0, str(ID_DIR))

from exact_models import exact_autokey_inference, exact_rk_inference, exact_stationary_dist, logsumexp_1d
from error_models import exact_autokey_1del, exact_autokey_1sub, exact_rk_1del, exact_rk_1sub, valid_deletion_positions

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def brute_force_1sub(ct_obs, bc_start, bc_vals, mode, log_pi, log_T, kind: str, L: int = 0, primer_prior: str = "english"):
    N, A = len(ct_obs), len(log_pi)
    lps = np.full((N, A), -np.inf, dtype=np.float64)
    for e in range(N):
        c0 = int(ct_obs[e])
        for c_alt in range(A):
            if c_alt == c0:
                continue
            ct_m = ct_obs.copy()
            ct_m[e] = c_alt
            if kind == "rk":
                r = exact_rk_inference(ct_m, bc_start, bc_vals, mode, log_pi, log_T)
                lps[e, c_alt] = r["log_p_c_given_bc"]
            else:
                r = exact_autokey_inference(ct_m, bc_start, bc_vals, mode, L, log_pi, log_T, primer_prior)
                if r["feasible"]:
                    lps[e, c_alt] = r["log_p_c_given_bc"]
    lse = logsumexp_1d(lps.ravel())
    if not math.isfinite(lse):
        return -math.inf, None
    loc_lse = np.array([logsumexp_1d(lps[e]) for e in range(N)])
    loc_post = np.exp(loc_lse - lse)
    loc_post /= loc_post.sum()
    return lse - math.log(N * (A - 1)), loc_post


def brute_force_rk_1del(ct_obs, bc_start, bc_vals, mode, log_pi, log_T):
    N_obs, A = len(ct_obs), len(log_pi)
    d_list = valid_deletion_positions(N_obs, bc_start, len(bc_vals))
    lps_d = np.empty(len(d_list), dtype=np.float64)
    for di, d in enumerate(d_list):
        bc_s_gen = bc_start + 1 if d <= bc_start else bc_start
        ct_gen = np.empty(N_obs + 1, dtype=np.int64)
        ct_gen[:d] = ct_obs[:d]
        ct_gen[d + 1 :] = ct_obs[d:]
        lps_c = np.empty(A, dtype=np.float64)
        for c_del in range(A):
            ct_gen[d] = c_del
            r = exact_rk_inference(ct_gen, bc_s_gen, bc_vals, mode, log_pi, log_T)
            lps_c[c_del] = r["log_p_c_given_bc"]
        lps_d[di] = logsumexp_1d(lps_c)
    lse = logsumexp_1d(lps_d)
    loc_post = np.exp(lps_d - lse)
    loc_post /= loc_post.sum()
    return lse - math.log(len(d_list)), loc_post


def main() -> None:
    T4 = np.array([
        [0.52, 0.28, 0.12, 0.08],
        [0.14, 0.46, 0.26, 0.14],
        [0.10, 0.18, 0.50, 0.22],
        [0.24, 0.11, 0.15, 0.50],
    ], dtype=np.float64)
    pi4 = exact_stationary_dist(T4)
    log_pi4, log_T4 = np.log(pi4), np.log(T4)

    ct10 = np.array([2, 0, 3, 1, 1, 2, 0, 3, 1, 2], dtype=np.int64)
    bc_start, bc_vals = 6, np.array([1, 2, 0], dtype=np.int64)

    # 1a. H_RK 1-sub vs brute force
    max_err_rk_lp, max_err_rk_loc = 0.0, 0.0
    for mode in ("vigenere", "beaufort", "variant"):
        bf_lp, bf_loc = brute_force_1sub(ct10, bc_start, bc_vals, mode, log_pi4, log_T4, "rk")
        fast = exact_rk_1sub(ct10, bc_start, bc_vals, mode, log_pi4, log_T4)
        max_err_rk_lp = max(max_err_rk_lp, abs(bf_lp - fast["log_p_c_given_bc"]))
        max_err_rk_loc = max(max_err_rk_loc, float(np.max(np.abs(bf_loc - fast["error_loc_posterior"]))))
    assert max_err_rk_lp < 1e-11 and max_err_rk_loc < 1e-11

    # 1b. H_AK 1-sub vs brute force (all 3 modes x 2 primer priors x 5 lags = 30 cases)
    max_err_ak_lp, max_err_ak_loc = 0.0, 0.0
    ak_checked = 0
    for mode in ("vigenere", "beaufort", "variant"):
        for pp in ("english", "uniform"):
            for L in (2, 3, 4, 5, 6):
                bf_lp, bf_loc = brute_force_1sub(ct10, bc_start, bc_vals, mode, log_pi4, log_T4, "ak", L, pp)
                fast = exact_autokey_1sub(ct10, bc_start, bc_vals, mode, L, log_pi4, log_T4, pp)
                ak_checked += 1
                if math.isinf(bf_lp):
                    assert not fast["feasible"]
                else:
                    assert fast["feasible"]
                    max_err_ak_lp = max(max_err_ak_lp, abs(bf_lp - fast["log_p_c_given_bc"]))
                    max_err_ak_loc = max(max_err_ak_loc, float(np.max(np.abs(bf_loc - fast["error_loc_posterior"]))))
    assert max_err_ak_lp < 1e-11 and max_err_ak_loc < 1e-11

    # 2. H_RK 1-del (9 -> 8) vs brute force
    ct8 = np.array([2, 0, 3, 1, 1, 2, 0, 3], dtype=np.int64)
    max_err_del_lp, max_err_del_loc = 0.0, 0.0
    for mode in ("vigenere", "beaufort", "variant"):
        bf_lp, bf_loc = brute_force_rk_1del(ct8, 4, np.array([1, 2], dtype=np.int64), mode, log_pi4, log_T4)
        fast = exact_rk_1del(ct8, 4, np.array([1, 2], dtype=np.int64), mode, log_pi4, log_T4)
        max_err_del_lp = max(max_err_del_lp, abs(bf_lp - fast["log_p_c_given_bc"]))
        max_err_del_loc = max(max_err_del_loc, float(np.max(np.abs(bf_loc - fast["del_loc_posterior"]))))
    assert max_err_del_lp < 1e-11 and max_err_del_loc < 1e-11

    # 3. Exact probability normalization over ALL 3^6 = 729 observed ciphertexts (A=3, N_obs=6, bc_start=3, bc_len=2)
    T3 = np.array([[0.60, 0.25, 0.15], [0.20, 0.55, 0.25], [0.15, 0.30, 0.55]], dtype=np.float64)
    pi3 = exact_stationary_dist(T3)
    log_pi3, log_T3 = np.log(pi3), np.log(T3)
    bc3 = np.array([0, 2], dtype=np.int64)
    all_c = [np.array(t, dtype=np.int64) for t in itertools.product(range(3), repeat=6)]
    assert len(all_c) == 729

    norm_checks: dict[str, float] = {}
    s_rk_sub = sum(math.exp(exact_rk_1sub(c, 3, bc3, "vigenere", log_pi3, log_T3)["log_p_c_given_bc"]) for c in all_c)
    assert abs(s_rk_sub - 1.0) < 1e-11
    norm_checks["H_RK_1sub"] = round(s_rk_sub, 12)

    for L in (1, 2, 3, 4):
        s_ak = 0.0
        for c in all_c:
            r = exact_autokey_1sub(c, 3, bc3, "vigenere", L, log_pi3, log_T3, "english")
            if r["feasible"]:
                s_ak += math.exp(r["log_p_c_given_bc"])
        assert abs(s_ak - 1.0) < 1e-11, (L, s_ak)
        norm_checks[f"H_AK_1sub_L{L}"] = round(s_ak, 12)

    s_rk_del = sum(math.exp(exact_rk_1del(c, 3, bc3, "vigenere", log_pi3, log_T3)["log_p_c_given_bc"]) for c in all_c)
    assert abs(s_rk_del - 1.0) < 1e-11
    norm_checks["H_RK_1del_7to6"] = round(s_rk_del, 12)

    for L in (2, 3):
        s_ak_d = 0.0
        for c in all_c:
            r = exact_autokey_1del(c, 3, bc3, "vigenere", L, log_pi3, log_T3, "english")
            if r["feasible"]:
                s_ak_d += math.exp(r["log_p_c_given_bc"])
        assert abs(s_ak_d - 1.0) < 1e-11, (L, s_ak_d)
        norm_checks[f"H_AK_1del_7to6_L{L}"] = round(s_ak_d, 12)

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "test1_1sub_vs_bruteforce_A4_N10": {
            "rk_max_lp_err": float(f"{max_err_rk_lp:.3e}"),
            "rk_max_loc_post_err": float(f"{max_err_rk_loc:.3e}"),
            "ak_cases_checked": ak_checked,
            "ak_max_lp_err": float(f"{max_err_ak_lp:.3e}"),
            "ak_max_loc_post_err": float(f"{max_err_ak_loc:.3e}"),
        },
        "test2_1del_vs_bruteforce_A4_9to8": {
            "rk_max_lp_err": float(f"{max_err_del_lp:.3e}"),
            "rk_max_loc_post_err": float(f"{max_err_del_loc:.3e}"),
        },
        "test3_exact_normalization_all_729_ciphertexts_A3_N6": norm_checks,
        "all_checks_passed": True,
    }
    out_path = RESULTS_DIR / "error_oracle_verification.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"ALL MUTATION-CHANNEL ORACLE CHECKS PASSED! Saved {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
