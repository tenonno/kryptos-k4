"""Exact marginal inference engines for multi-restart shared-key periodic models,
fixed physical K4 row-boundary models (3 boundaries: {4, 35, 66}), and
unrelated key-switch models under experiments/running_key_followup/interrupted_key/.

Models:
  1. `exact_multireset_hmm`: Exact (p * (R_max + 1))-state HMM marginalizing over
     ALL restart schedules with up to R_max observable restarts (default R_max=4,
     hazard lam) of a shared periodic key of period p <= |BC|, supporting both
     anchored_start (phi_0 = 0) and free_start (phi_0 ~ Uniform{0..p-1}).
     Strictly forbids degenerate restarts at natural period boundaries (phi = p-1 -> 0).
     Computes exact log P(C | BC), posterior restart-count distribution P(R=r | C, BC),
     per-position restart posterior P(restart at i | C, BC), and blinded ENE marginals.
  2. `exact_physical_row_model`: Evaluates all 2^3 = 8 subsets of K4's physical 4x31
     row boundaries {4, 35, 66} (including pos 66 inside BC 63..73!) for a shared
     repeating key of period p <= 8 (so the 8 chars 66..73 always pin k_0..k_{p-1}!).
  3. `exact_key_switch_1break`: Switching to a NEW unrelated periodic key (independent
     k^(1) before b, k^(2) after b) vs restarting the SAME shared key.

All models are 100% exact (zero beam pruning, zero SMC) and verified against
small-alphabet exhaustive enumeration in verify_interrupted_oracle.py.
Max threads: 1.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ID_DIR = Path(__file__).resolve().parent.parent / "identification"
PER_DIR = Path(__file__).resolve().parent.parent / "periodic_control"
for _d in (str(ID_DIR), str(PER_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from exact_models import key_from_cp, log_prob_crib_block, logsumexp_1d
from periodic_models import pt_from_ck_scalar


def exact_multireset_hmm(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    p: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    hazard_lam: float = 0.04,
    r_max: int = 4,
    anchored_start: bool = True,
    key_prior: str = "english",
    need_posteriors: bool = True,
) -> dict[str, Any]:
    """Exact marginalization over shared key k_0..k_{p-1} and ALL unobserved
    restart schedules with up to r_max observable restarts (0 restarts inside BC).
    """
    N = len(ct)
    A = len(log_pi)
    bc_len = len(bc_vals)
    assert 2 <= p <= bc_len
    assert 0.0 < hazard_lam < 1.0

    # 1. Check mod-p consistency inside BC (independent of starting phase s = phi_{bc_start}!)
    # Recover key letter at relative offset j % p for j = 0..bc_len-1
    rel_k: dict[int, int] = {}
    for j, pv in enumerate(bc_vals):
        pos = bc_start + j
        kv = int(key_from_cp(int(ct[pos]), int(pv), mode, A))
        rj = j % p
        if rj in rel_k:
            if rel_k[rj] != kv:
                return {
                    "feasible": False,
                    "log_p_c_given_bc": -math.inf,
                    "restart_count_post": None,
                    "restart_pos_post": None,
                    "posterior_marginals": None,
                }
        else:
            rel_k[rj] = kv

    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)
    log_lam = math.log(hazard_lam)
    log_1mlam = math.log(1.0 - hazard_lam)
    n_states = p * (r_max + 1)  # state index = r * p + phi
    bc_interior = set(range(bc_start + 1, bc_start + bc_len))

    # Sum over all p possible starting phases s = phi_{bc_start} in 0..p-1
    phase_ljs = np.full(p, -np.inf, dtype=np.float64)
    phase_rcounts = []
    phase_rpos = []
    phase_margs = []

    for s in range(p):
        # For starting phase s at bc_start, key[(s + j) % p] == rel_k[j]
        k_arr = np.empty(p, dtype=np.int64)
        for j in range(p):
            k_arr[(s + j) % p] = rel_k[j]

        # Key prior log P(k_0..k_{p-1})
        if key_prior == "uniform":
            lp_k = -p * math.log(A)
        else:
            lp_k = float(log_pi[k_arr[0]]) + float(np.sum(log_T[k_arr[:-1], k_arr[1:]]))

        # Precompute plaintext letter pt_tab[i, phi] for all i=0..N-1, phi=0..p-1
        pt_tab = np.empty((N, p), dtype=np.int64)
        for i in range(N):
            ci = int(ct[i])
            for phi in range(p):
                pt_tab[i, phi] = pt_from_ck_scalar(ci, int(k_arr[phi]), mode, A)

        # Forward pass on state (r, phi) -> idx = r * p + phi
        alpha = np.full((N, n_states), -np.inf, dtype=np.float64)
        if anchored_start:
            # phi_0 = 0, r_0 = 0
            if bc_start == 0 and s != 0:
                continue
            alpha[0, 0] = float(log_pi[pt_tab[0, 0]])
        else:
            log_u_p = -math.log(p)
            for phi0 in range(p):
                if bc_start == 0 and phi0 != s:
                    continue
                alpha[0, phi0] = log_u_p + float(log_pi[pt_tab[0, phi0]])

        # Precompute sparse transitions per step i=1..N-1
        # From (r, phi):
        #   - continue -> (r, (phi+1)%p) with weight w_cont
        #   - restart (if i not in bc_interior and phi != p-1 and r < r_max) -> (r+1, 0) with weight log_lam
        for i in range(1, N):
            in_bc_int = i in bc_interior
            is_bc_start = (i == bc_start)
            prev_a = alpha[i - 1]
            cur_a = np.full(n_states, -np.inf, dtype=np.float64)

            for r in range(r_max + 1):
                base_r = r * p
                for phi in range(p):
                    va = prev_a[base_r + phi]
                    if not math.isfinite(va):
                        continue
                    p_prev = pt_tab[i - 1, phi]
                    can_restart = (not in_bc_int) and (phi != p - 1) and (r < r_max)

                    # 1. Continue -> (r, (phi+1)%p)
                    phi_next = (phi + 1) % p
                    if (not is_bc_start) or (phi_next == s):
                        w_c = log_1mlam if can_restart else 0.0
                        val = va + w_c + float(log_T[p_prev, pt_tab[i, phi_next]])
                        dst = base_r + phi_next
                        cur_a[dst] = val if not math.isfinite(cur_a[dst]) else (max(cur_a[dst], val) + math.log1p(math.exp(-abs(cur_a[dst] - val))))

                    # 2. Observable Restart -> (r+1, 0)
                    if can_restart and ((not is_bc_start) or (s == 0)):
                        val = va + log_lam + float(log_T[p_prev, pt_tab[i, 0]])
                        dst = (r + 1) * p + 0
                        cur_a[dst] = val if not math.isfinite(cur_a[dst]) else (max(cur_a[dst], val) + math.log1p(math.exp(-abs(cur_a[dst] - val))))

            alpha[i] = cur_a

        lse_s = logsumexp_1d(alpha[N - 1])
        if not math.isfinite(lse_s):
            continue
        phase_ljs[s] = lp_k + lse_s

        if need_posteriors:
            # Backward pass
            beta = np.full((N, n_states), -np.inf, dtype=np.float64)
            beta[N - 1, :] = 0.0
            rpos_s = np.zeros(N, dtype=np.float64)

            for i in range(N - 1, 0, -1):
                in_bc_int = i in bc_interior
                is_bc_start = (i == bc_start)
                cur_b = beta[i]
                prev_b = np.full(n_states, -np.inf, dtype=np.float64)
                prev_a = alpha[i - 1]

                for r in range(r_max + 1):
                    base_r = r * p
                    for phi in range(p):
                        p_prev = pt_tab[i - 1, phi]
                        can_restart = (not in_bc_int) and (phi != p - 1) and (r < r_max)
                        acc = -math.inf

                        # Continue
                        phi_next = (phi + 1) % p
                        if (not is_bc_start) or (phi_next == s):
                            vb = cur_b[base_r + phi_next]
                            if math.isfinite(vb):
                                w_c = log_1mlam if can_restart else 0.0
                                acc = w_c + float(log_T[p_prev, pt_tab[i, phi_next]]) + vb

                        # Restart
                        if can_restart and ((not is_bc_start) or (s == 0)):
                            vb = cur_b[(r + 1) * p + 0]
                            if math.isfinite(vb):
                                term = log_lam + float(log_T[p_prev, pt_tab[i, 0]]) + vb
                                acc = term if not math.isfinite(acc) else (max(acc, term) + math.log1p(math.exp(-abs(acc - term))))
                                # Accumulate restart posterior mass at position i
                                va = prev_a[base_r + phi]
                                if math.isfinite(va):
                                    rpos_s[i] += math.exp(va + term - lse_s)

                        prev_b[base_r + phi] = acc
                beta[i - 1] = prev_b

            # Restart count distribution from alpha[N-1]
            rc_s = np.zeros(r_max + 1, dtype=np.float64)
            for r in range(r_max + 1):
                rc_s[r] = math.exp(logsumexp_1d(alpha[N - 1, r * p : (r + 1) * p]) - lse_s)
            phase_rcounts.append((s, rc_s))
            phase_rpos.append((s, rpos_s))

            # Plaintext letter marginals (N, A)
            marg_s = np.zeros((N, A), dtype=np.float64)
            for i in range(N):
                lp_st = alpha[i] + beta[i] - lse_s
                probs_st = np.where(np.isfinite(lp_st), np.exp(lp_st), 0.0)
                for phi in range(p):
                    mass = float(np.sum(probs_st[phi::p]))
                    marg_s[i, pt_tab[i, phi]] += mass
            marg_s /= marg_s.sum(axis=1, keepdims=True)
            phase_margs.append((s, marg_s))

    lse_all = logsumexp_1d(phase_ljs)
    if not math.isfinite(lse_all):
        return {
            "feasible": False,
            "log_p_c_given_bc": -math.inf,
            "restart_count_post": None,
            "restart_pos_post": None,
            "posterior_marginals": None,
        }

    rc_post, rpos_post, marg_post = None, None, None
    if need_posteriors:
        rc_post = np.zeros(r_max + 1, dtype=np.float64)
        rpos_post = np.zeros(N, dtype=np.float64)
        marg_post = np.zeros((N, A), dtype=np.float64)
        for s, rc_s in phase_rcounts:
            w = math.exp(phase_ljs[s] - lse_all)
            rc_post += w * rc_s
        for s, rp_s in phase_rpos:
            w = math.exp(phase_ljs[s] - lse_all)
            rpos_post += w * rp_s
        for s, m_s in phase_margs:
            w = math.exp(phase_ljs[s] - lse_all)
            marg_post += w * m_s
        rc_post /= rc_post.sum()
        marg_post /= marg_post.sum(axis=1, keepdims=True)

    return {
        "feasible": True,
        "log_p_c_given_bc": float(lse_all - log_p_bc),
        "log_joint_c_bc": float(lse_all),
        "restart_count_post": rc_post,
        "restart_pos_post": rpos_post,
        "posterior_marginals": marg_post,
    }


# ---------------------------------------------------------------------------
# Fixed Physical K4 Row Boundaries {4, 35, 66} (2^3 = 8 subsets, p <= 8)
# ---------------------------------------------------------------------------

PHYS_K4_ROW_BOUNDARIES = (4, 35, 66)


def exact_physical_row_model(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    p: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    boundaries: tuple[int, ...] = PHYS_K4_ROW_BOUNDARIES,
    key_prior: str = "english",
) -> dict[str, Any]:
    """Exact marginal likelihood over all 2^len(boundaries) physical row-reset subsets
    for a shared periodic key of period p <= 8 (guaranteed pinned by the 8 chars 66..73
    even when pos 66 resets!).
    """
    N = len(ct)
    A = len(log_pi)
    bc_len = len(bc_vals)
    assert 2 <= p <= 8
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)

    n_subsets = 1 << len(boundaries)
    sub_ljs = np.full(n_subsets, -np.inf, dtype=np.float64)
    subset_details = []

    for mask in range(n_subsets):
        bset = {boundaries[b_i] for b_i in range(len(boundaries)) if (mask >> b_i) & 1}
        # Compute deterministic phase phi[i] for i=0..N-1 starting from phi[0]=0
        phases = np.empty(N, dtype=np.int64)
        kpos = 0
        for i in range(N):
            if i in bset:
                kpos = 0
            phases[i] = kpos % p
            kpos += 1

        # Pin key from BC (63..73)
        pinned: dict[int, int] = {}
        ok = True
        for j, pv in enumerate(bc_vals):
            pos = bc_start + j
            r = int(phases[pos])
            kv = int(key_from_cp(int(ct[pos]), int(pv), mode, A))
            if r in pinned:
                if pinned[r] != kv:
                    ok = False
                    break
            else:
                pinned[r] = kv
        if not ok or len(pinned) != p:
            continue
        pt = np.array([pt_from_ck_scalar(int(ct[i]), pinned[int(phases[i])], mode, A) for i in range(N)], dtype=np.int64)
        lp_pt = float(log_pi[pt[0]]) + float(np.sum(log_T[pt[:-1], pt[1:]]))
        if key_prior == "uniform":
            lp_k = -p * math.log(A)
        else:
            k_arr = np.array([pinned[r] for r in range(p)], dtype=np.int64)
            lp_k = float(log_pi[k_arr[0]]) + float(np.sum(log_T[k_arr[:-1], k_arr[1:]]))
        sub_ljs[mask] = lp_pt + lp_k
        subset_details.append((sorted(bset), float(lp_pt + lp_k - log_p_bc)))

    lse = logsumexp_1d(sub_ljs)
    if not math.isfinite(lse):
        return {"feasible": False, "log_p_c_given_bc": -math.inf, "feasible_subsets": 0}
    return {
        "feasible": True,
        "log_p_c_given_bc": float(lse - math.log(n_subsets) - log_p_bc),
        "feasible_subsets": len(subset_details),
    }
