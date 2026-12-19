"""Small-alphabet exhaustive oracle verification for inside_crib_models.py
(fully unconditioned multi-restart HMM allowing restarts ANYWHERE including inside BC!).

Verifies to machine precision (< 1e-11):
  1. Point-by-point agreement vs brute-force enumeration over ALL keys A^p and ALL
     unconditioned schedules on A=4, N=8 (bc_start=4, bc_len=3, p=3, r_max=2,
     r_in_max=2, u_max_exact=3) across 3 modes x anchored(True/False) x key_prior(eng/uni)
     = 12 cases, verifying log P(C | BC), P(R=0..2), P(restart at i) INCLUDING inside BC,
     and all (N, A) posterior marginals!
  2. Exact probability normalization sum_{C in Sigma^6} P(C | BC, H_UNCOND) == 1.000000000000
     over ALL 3^6 = 729 ciphertexts on A=3, N=6 (bc_start=2, bc_len=3, p=3, r_max=2)
     for BOTH anchored_start=True and anchored_start=False!

Saves results/inside_crib_oracle_verification.json. Max threads: 1.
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
PER_DIR = Path(__file__).resolve().parent.parent / "periodic_control"
for _d in (str(ID_DIR), str(PER_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from exact_models import exact_stationary_dist, log_prob_crib_block
from periodic_models import pt_from_ck_scalar
from inside_crib_models import exact_uncond_multireset

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def brute_force_uncond(ct, bc_start, bc_vals, mode, p, pi, T, lam, r_max, anchored, key_prior):
    N, A = len(ct), len(pi)
    schedules = []

    def dfs(i, phi, r, prob, rpos):
        if i == N:
            schedules.append((phi, r, prob, rpos))
            return
        can_res = (phi[-1] != p - 1) and (r < r_max)
        dfs(i + 1, phi + [(phi[-1] + 1) % p], r, prob * ((1.0 - lam) if can_res else 1.0), rpos)
        if can_res:
            dfs(i + 1, phi + [0], r + 1, prob * lam, rpos + [i])

    if anchored:
        dfs(1, [0], 0, 1.0, [])
    else:
        for phi0 in range(p):
            dfs(1, [phi0], 0, 1.0 / p, [])

    total = 0.0
    rc_acc = np.zeros(r_max + 1)
    rp_acc = np.zeros(N)
    m_acc = np.zeros((N, A))

    for key in itertools.product(range(A), repeat=p):
        if key_prior == "uniform":
            pk = (1.0 / A) ** p
        else:
            pk = float(pi[key[0]])
            for j in range(1, p):
                pk *= float(T[key[j - 1], key[j]])
        for phis, r_tot, p_sched, rpos in schedules:
            pt = [pt_from_ck_scalar(int(ct[i]), key[phis[i]], mode, A) for i in range(N)]
            if any(pt[bc_start + j] != int(bc_vals[j]) for j in range(len(bc_vals))):
                continue
            pp = float(pi[pt[0]])
            for i in range(1, N):
                pp *= float(T[pt[i - 1], pt[i]])
            w = pk * p_sched * pp
            total += w
            rc_acc[r_tot] += w
            for idx_r in rpos:
                rp_acc[idx_r] += w
            for i in range(N):
                m_acc[i, pt[i]] += w

    log_p_bc = log_prob_crib_block(bc_start, bc_vals, np.log(pi), np.log(T))
    return math.log(total) - log_p_bc, rc_acc / total, rp_acc / total, m_acc / total


def main() -> None:
    T4 = np.array([
        [0.52, 0.28, 0.12, 0.08],
        [0.14, 0.46, 0.26, 0.14],
        [0.10, 0.18, 0.50, 0.22],
        [0.24, 0.11, 0.15, 0.50],
    ], dtype=np.float64)
    pi4 = exact_stationary_dist(T4)
    lpi4, lT4 = np.log(pi4), np.log(T4)

    # p=3, bc_len=3: inside-BC restarts leave u=1 or u=2 unobserved key slots!
    ct8 = np.array([2, 0, 3, 1, 1, 2, 0, 3], dtype=np.int64)
    bc_start, bc_vals = 4, np.array([1, 2, 0], dtype=np.int64)

    max_lp = max_rc = max_rp = max_m = 0.0
    cases = 0
    for mode in ("vigenere", "beaufort", "variant"):
        for anchored in (True, False):
            for kp in ("english", "uniform"):
                bf_lp, bf_rc, bf_rp, bf_m = brute_force_uncond(ct8, bc_start, bc_vals, mode, 3, pi4, T4, 0.15, 2, anchored, kp)
                dp = exact_uncond_multireset(ct8, bc_start, bc_vals, mode, 3, lpi4, lT4, 0.15, 2, 2, 3, anchored, kp, True)
                cases += 1
                assert dp["feasible"] and dp["is_strictly_exact"]
                max_lp = max(max_lp, abs(bf_lp - dp["log_p_c_given_bc"]))
                max_rc = max(max_rc, float(np.max(np.abs(bf_rc - dp["restart_count_post"]))))
                max_rp = max(max_rp, float(np.max(np.abs(bf_rp - dp["restart_pos_post"]))))
                max_m = max(max_m, float(np.max(np.abs(bf_m - dp["posterior_marginals"]))))
    assert max_lp < 1e-11 and max_rc < 1e-11 and max_rp < 1e-11 and max_m < 1e-11

    # Exact normalization over ALL 3^6 = 729 ciphertexts (A=3, N=6, bc_start=2, bc_len=3, p=3, r_max=2)
    T3 = np.array([[0.60, 0.25, 0.15], [0.20, 0.55, 0.25], [0.15, 0.30, 0.55]], dtype=np.float64)
    pi3 = exact_stationary_dist(T3)
    lpi3, lT3 = np.log(pi3), np.log(T3)
    bc3 = np.array([0, 2, 1], dtype=np.int64)
    all_c = [np.array(t, dtype=np.int64) for t in itertools.product(range(3), repeat=6)]

    norm = {}
    for anchored in (True, False):
        s = sum(
            math.exp(r["log_p_c_given_bc"])
            for c in all_c
            if (r := exact_uncond_multireset(c, 2, bc3, "vigenere", 3, lpi3, lT3, 0.15, 2, 2, 3, anchored, "english", False))["feasible"]
        )
        assert abs(s - 1.0) < 1e-11, (anchored, s)
        norm[f"H_UNCOND_p3_r2_anchored_{anchored}"] = round(s, 12)

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "test1_bruteforce_A4_N8_p3_r2_12cases": {
            "cases_checked": cases,
            "max_log_p_err": float(f"{max_lp:.3e}"),
            "max_restart_count_post_err": float(f"{max_rc:.3e}"),
            "max_restart_pos_post_err_including_inside_BC": float(f"{max_rp:.3e}"),
            "max_marginal_err": float(f"{max_m:.3e}"),
        },
        "test2_exact_normalization_all_729_ciphertexts_A3_N6": norm,
        "all_checks_passed": True,
    }
    out = RESULTS_DIR / "inside_crib_oracle_verification.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"ALL INSIDE-CRIB UNCONDITIONED ORACLE CHECKS PASSED! Saved {out}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
