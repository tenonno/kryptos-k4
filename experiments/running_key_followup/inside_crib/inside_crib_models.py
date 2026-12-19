"""Exact unconditioned multi-restart shared-key HMM allowing unobserved restarts
ANYWHERE in 1..N-1 — INCLUDING inside the training crib BERLINCLOCK (63..73)!

Key design:
  - Enumerates all valid inside-BC phase trajectories (s, B) with |B| <= r_in_max,
    strictly respecting no degenerate restarts at phi == p - 1.
  - Losslessly prunes all trajectories with exact key-slot collisions inside BC.
  - For each surviving trajectory (s, B), let u = p - |S_cov| be the number of
    unobserved key slots. Sums over all A^u completions of the unobserved slots
    (for u <= u_max_exact) and runs the exact (p*(r_max+1))-state HMM along 0..N-1
    with exact unconditioned schedule weights (including the r == r_max boundary!).
  - Tracks exact count of any skipped trajectories with u > u_max_exact (so we
    always know whether the returned evidence is 100% exact or a strict lower bound).
  - Returns exact log P(C | BC), posterior over total observable restart count
    P(R = r | C, BC), posterior over inside-BC restart count P(R_in = r | C, BC),
    per-position restart posterior P(restart at i | C, BC) (including inside BC!),
    and exact blinded ENE marginals.

Verified against brute-force enumeration and exact normalization (sum == 1.0)
in verify_inside_crib_oracle.py. Max threads: 1.
"""

from __future__ import annotations

import itertools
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


def enumerate_bc_trajectories(bc_len: int, p: int, r_in_max: int) -> list[tuple[int, tuple[int, ...], tuple[int, ...]]]:
    """Enumerate all valid inside-BC phase trajectories:
    returns list of (s_start, restart_offsets_in_1..bc_len-1, phases_0..bc_len-1).
    Strictly enforces no degenerate restart when phi_prev == p - 1.
    """
    out: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []

    def dfs(j: int, phis: list[int], restarts: list[int]) -> None:
        if j == bc_len:
            out.append((phis[0], tuple(restarts), tuple(phis)))
            return
        phi_prev = phis[-1]
        # Continue
        dfs(j + 1, phis + [(phi_prev + 1) % p], restarts)
        # Observable restart (only if phi_prev != p - 1 and len(restarts) < r_in_max)
        if phi_prev != p - 1 and len(restarts) < r_in_max:
            dfs(j + 1, phis + [0], restarts + [j])

    for s in range(p):
        dfs(1, [s], [])
    return out


def _logsumexp_last(x: np.ndarray) -> np.ndarray:
    """Numerically stable logsumexp along the last axis, handling all -inf slices."""
    m = np.max(x, axis=-1, keepdims=True)
    finite = np.isfinite(m)
    m_safe = np.where(finite, m, 0.0)
    with np.errstate(under="ignore", invalid="ignore"):
        s = np.sum(np.exp(x - m_safe), axis=-1)
    out = np.where(finite[..., 0] & (s > 0.0), m_safe[..., 0] + np.log(np.where(s > 0.0, s, 1.0)), -np.inf)
    return out


def _run_hmm_batch_keys_and_bc_traj(
    ct: np.ndarray,
    bc_start: int,
    bc_len: int,
    mode: str,
    p: int,
    k_batch: np.ndarray,
    s_start: int,
    bc_restart_offsets: tuple[int, ...],
    bc_phases: tuple[int, ...],
    log_pi: np.ndarray,
    log_T: np.ndarray,
    hazard_lam: float,
    r_max: int,
    anchored_start: bool,
    need_posteriors: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Vectorized exact (p*(r_max+1))-state HMM over a batch of B keys (shape (B, p))
    for a fixed inside-BC phase trajectory (s_start, bc_restart_offsets, bc_phases),
    using exact unconditioned hazard weights at EVERY step 1..N-1.
    """
    B = k_batch.shape[0]
    N = len(ct)
    A = len(log_pi)
    R = r_max + 1
    log_lam = math.log(hazard_lam)
    log_1mlam = math.log(1.0 - hazard_lam)

    bc_end = bc_start + bc_len
    r_in = len(bc_restart_offsets)
    bc_restart_abs = {bc_start + off for off in bc_restart_offsets}

    # pt_tab: (B, N, p)
    ct_v = ct[None, :, None]
    kb_v = k_batch[:, None, :]
    if mode == "vigenere":
        pt_tab = (ct_v - kb_v) % A
    elif mode in ("variant", "variant_beaufort"):
        pt_tab = (ct_v + kb_v) % A
    elif mode == "beaufort":
        pt_tab = (kb_v - ct_v) % A
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Continue hazard weight matrix (R, p): log(1-lam) where can_restart else 0.0
    w_c_mat = np.zeros((R, p), dtype=np.float64)
    if r_max > 0 and p > 1:
        w_c_mat[:r_max, : p - 1] = log_1mlam

    alpha = np.full((N, B, R, p), -np.inf, dtype=np.float64)
    if anchored_start:
        if bc_start == 0 and s_start != 0:
            return np.full(B, -np.inf, dtype=np.float64), None, None, None
        alpha[0, :, 0, 0] = log_pi[pt_tab[:, 0, 0]]
    else:
        log_up = -math.log(p)
        if bc_start == 0:
            alpha[0, :, 0, s_start] = log_up + log_pi[pt_tab[:, 0, s_start]]
        else:
            alpha[0, :, 0, :] = log_up + log_pi[pt_tab[:, 0, :]]

    for i in range(1, N):
        prev_a = alpha[i - 1]  # (B, R, p)
        if bc_start < i < bc_end:
            cur_a = np.full((B, R, p), -np.inf, dtype=np.float64)
            j = i - bc_start
            phi_prev = bc_phases[j - 1]
            p_prev = pt_tab[:, i - 1, phi_prev]
            if i in bc_restart_abs:
                if r_max > 0:
                    ll = log_T[p_prev, pt_tab[:, i, 0]]
                    cur_a[:, 1:, 0] = prev_a[:, :r_max, phi_prev] + log_lam + ll[:, None]
            else:
                phi_next = (phi_prev + 1) % p
                ll = log_T[p_prev, pt_tab[:, i, phi_next]]
                cur_a[:, :, phi_next] = prev_a[:, :, phi_prev] + w_c_mat[None, :, phi_prev] + ll[:, None]
            alpha[i] = cur_a
        else:
            pt_prev = pt_tab[:, i - 1, :]  # (B, p)
            pt_cont = np.roll(pt_tab[:, i, :], -1, axis=1)  # (B, p)
            ll_cont = log_T[pt_prev, pt_cont]  # (B, p)
            cont_src = prev_a + w_c_mat[None, :, :] + ll_cont[:, None, :]
            cur_a = np.roll(cont_src, 1, axis=2)

            if r_max > 0 and p > 1:
                ll_rest = log_T[pt_prev[:, : p - 1], pt_tab[:, i, 0:1]]  # (B, p-1)
                rest_terms = prev_a[:, :r_max, : p - 1] + log_lam + ll_rest[:, None, :]  # (B, r_max, p-1)
                rest_lse = _logsumexp_last(rest_terms)  # (B, r_max)
                cur_a[:, 1:, 0] = np.logaddexp(cur_a[:, 1:, 0], rest_lse)

            if i == bc_start:
                masked = np.full((B, R, p), -np.inf, dtype=np.float64)
                r_lim = r_max - r_in + 1
                if r_lim > 0:
                    masked[:, :r_lim, s_start] = cur_a[:, :r_lim, s_start]
                cur_a = masked
            alpha[i] = cur_a

    lse = _logsumexp_last(alpha[N - 1].reshape(B, R * p))  # (B,)
    if not need_posteriors or not np.any(np.isfinite(lse)):
        return lse, None, None, None

    beta = np.full((N, B, R, p), -np.inf, dtype=np.float64)
    beta[N - 1, :, :, :] = 0.0
    rpos = np.zeros((B, N), dtype=np.float64)
    lse_safe = np.where(np.isfinite(lse), lse, 0.0)

    for i in range(N - 1, 0, -1):
        cur_b = beta[i]  # (B, R, p)
        if bc_start < i < bc_end:
            prev_b = np.full((B, R, p), -np.inf, dtype=np.float64)
            j = i - bc_start
            phi_prev = bc_phases[j - 1]
            p_prev = pt_tab[:, i - 1, phi_prev]
            if i in bc_restart_abs:
                if r_max > 0:
                    ll = log_T[p_prev, pt_tab[:, i, 0]]
                    term = log_lam + ll[:, None] + cur_b[:, 1:, 0]  # (B, r_max)
                    prev_b[:, :r_max, phi_prev] = term
                    joint_r = alpha[i - 1, :, :r_max, phi_prev] + term - lse_safe[:, None]
                    with np.errstate(under="ignore", invalid="ignore"):
                        rpos[:, i] = np.sum(np.where(np.isfinite(joint_r), np.exp(joint_r), 0.0), axis=1)
            else:
                phi_next = (phi_prev + 1) % p
                ll = log_T[p_prev, pt_tab[:, i, phi_next]]
                prev_b[:, :, phi_prev] = w_c_mat[None, :, phi_prev] + ll[:, None] + cur_b[:, :, phi_next]
            beta[i - 1] = prev_b
        else:
            if i == bc_start:
                eff_b = np.full((B, R, p), -np.inf, dtype=np.float64)
                r_lim = r_max - r_in + 1
                if r_lim > 0:
                    eff_b[:, :r_lim, s_start] = cur_b[:, :r_lim, s_start]
            else:
                eff_b = cur_b

            pt_prev = pt_tab[:, i - 1, :]  # (B, p)
            pt_cont = np.roll(pt_tab[:, i, :], -1, axis=1)
            ll_cont = log_T[pt_prev, pt_cont]
            prev_b = w_c_mat[None, :, :] + ll_cont[:, None, :] + np.roll(eff_b, -1, axis=2)

            if r_max > 0 and p > 1:
                ll_rest = log_T[pt_prev[:, : p - 1], pt_tab[:, i, 0:1]]  # (B, p-1)
                term_r = log_lam + ll_rest[:, None, :] + eff_b[:, 1:, 0:1]  # (B, r_max, p-1)
                prev_b[:, :r_max, : p - 1] = np.logaddexp(prev_b[:, :r_max, : p - 1], term_r)
                joint_r = alpha[i - 1, :, :r_max, : p - 1] + term_r - lse_safe[:, None, None]
                with np.errstate(under="ignore", invalid="ignore"):
                    rpos[:, i] = np.sum(np.where(np.isfinite(joint_r), np.exp(joint_r), 0.0), axis=(1, 2))
            beta[i - 1] = prev_b

    # Restart count posterior: (B, R)
    rc_lse = _logsumexp_last(alpha[N - 1])  # (B, R)
    with np.errstate(under="ignore", invalid="ignore"):
        rc = np.where(np.isfinite(rc_lse), np.exp(rc_lse - lse_safe[:, None]), 0.0)

    # Marginal posterior: (B, N, A)
    lp_st = alpha + beta - lse_safe[None, :, None, None]  # (N, B, R, p)
    with np.errstate(under="ignore", invalid="ignore"):
        probs_phi = np.sum(np.where(np.isfinite(lp_st), np.exp(lp_st), 0.0), axis=2)  # (N, B, p)
    probs_phi = np.transpose(probs_phi, (1, 0, 2))  # (B, N, p)
    marg = np.zeros((B, N, A), dtype=np.float64)
    b_idx = np.arange(B)[:, None]
    n_idx = np.arange(N)[None, :]
    for phi in range(p):
        np.add.at(marg, (b_idx, n_idx, pt_tab[:, :, phi]), probs_phi[:, :, phi])
    msum = marg.sum(axis=2, keepdims=True)
    marg = np.where(msum > 0.0, marg / np.where(msum > 0.0, msum, 1.0), 0.0)
    return lse, rc, rpos, marg


def exact_uncond_multireset(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    p: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    hazard_lam: float = 0.04,
    r_max: int = 4,
    r_in_max: int = 2,
    u_max_exact: int = 2,
    anchored_start: bool = True,
    key_prior: str = "english",
    need_posteriors: bool = True,
) -> dict[str, Any]:
    """Exact unconditioned multi-restart shared-key inference allowing up to
    `r_in_max` observable restarts INSIDE BC (total <= r_max across 1..N-1).
    """
    N = len(ct)
    A = len(log_pi)
    bc_len = len(bc_vals)
    r_in_cap = min(r_in_max, r_max)
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)

    # Precompute implied key letter at each BC position
    imp_k = [int(key_from_cp(int(ct[bc_start + j]), int(bc_vals[j]), mode, A)) for j in range(bc_len)]
    trajs = enumerate_bc_trajectories(bc_len, p, r_in_cap)

    comp_ljs: list[float] = []
    comp_r_in: list[int] = []
    comp_cov: list[int] = []
    comp_rcs: list[np.ndarray] = []
    comp_rps: list[np.ndarray] = []
    comp_margs: list[np.ndarray] = []
    skipped_high_u = 0
    feasible_trajs = 0

    for s_start, r_offs, phis in trajs:
        # Lossless BC key-slot collision check
        pinned: dict[int, int] = {}
        ok = True
        for j, phi in enumerate(phis):
            kv = imp_k[j]
            if phi in pinned:
                if pinned[phi] != kv:
                    ok = False
                    break
            else:
                pinned[phi] = kv
        if not ok:
            continue
        feasible_trajs += 1
        unobs = [r for r in range(p) if r not in pinned]
        u = len(unobs)
        if u > u_max_exact:
            skipped_high_u += 1
            continue

        # Build batch of all A^u completions of unobserved key slots
        n_fill = A ** u
        k_batch = np.empty((n_fill, p), dtype=np.int64)
        for r_slot, kv in pinned.items():
            k_batch[:, r_slot] = kv
        if u > 0:
            fills = np.array(list(itertools.product(range(A), repeat=u)), dtype=np.int64)
            for idx_u, r_slot in enumerate(unobs):
                k_batch[:, r_slot] = fills[:, idx_u]

        if key_prior == "uniform":
            lp_k_batch = np.full(n_fill, -p * math.log(A), dtype=np.float64)
        else:
            lp_k_batch = log_pi[k_batch[:, 0]] + np.sum(log_T[k_batch[:, :-1], k_batch[:, 1:]], axis=1)

        lse_b, rc_b, rpos_b, marg_b = _run_hmm_batch_keys_and_bc_traj(
            ct, bc_start, bc_len, mode, p, k_batch, s_start, r_offs, phis,
            log_pi, log_T, hazard_lam, r_max, anchored_start, need_posteriors,
        )
        valid_mask = np.isfinite(lse_b)
        if not np.any(valid_mask):
            continue
        lj_b = lp_k_batch[valid_mask] + lse_b[valid_mask]
        lse_traj = logsumexp_1d(lj_b)
        comp_ljs.append(lse_traj)
        comp_r_in.append(len(r_offs))
        comp_cov.append(len(pinned))
        if need_posteriors and rc_b is not None and rpos_b is not None and marg_b is not None:
            wb = np.exp(lj_b - lse_traj)
            comp_rcs.append(np.sum(wb[:, None] * rc_b[valid_mask], axis=0))
            comp_rps.append(np.sum(wb[:, None] * rpos_b[valid_mask], axis=0))
            comp_margs.append(np.sum(wb[:, None, None] * marg_b[valid_mask], axis=0))

    if not comp_ljs:
        return {
            "feasible": False,
            "log_p_c_given_bc": -math.inf,
            "feasible_trajectories": feasible_trajs,
            "skipped_high_u_trajectories": skipped_high_u,
            "is_strictly_exact": (skipped_high_u == 0 and r_in_cap == r_max),
            "restart_count_post": None,
            "inside_bc_restart_post": None,
            "restart_pos_post": None,
            "posterior_marginals": None,
        }

    arr = np.array(comp_ljs, dtype=np.float64)
    lse_all = logsumexp_1d(arr)
    w = np.exp(arr - lse_all)

    rc_post = rpos_post = marg_post = rin_post = None
    if need_posteriors:
        rc_post = np.sum(w[:, None] * np.stack(comp_rcs, axis=0), axis=0)
        rc_post /= rc_post.sum()
        rpos_post = np.sum(w[:, None] * np.stack(comp_rps, axis=0), axis=0)
        marg_post = np.sum(w[:, None, None] * np.stack(comp_margs, axis=0), axis=0)
        marg_post /= marg_post.sum(axis=1, keepdims=True)
        rin_post = np.zeros(r_in_cap + 1, dtype=np.float64)
        for wi, ri in zip(w, comp_r_in):
            rin_post[ri] += float(wi)
        rin_post /= rin_post.sum()

    return {
        "feasible": True,
        "log_p_c_given_bc": float(lse_all - log_p_bc),
        "log_joint_c_bc": float(lse_all),
        "feasible_trajectories": feasible_trajs,
        "skipped_high_u_trajectories": skipped_high_u,
        "is_strictly_exact": (skipped_high_u == 0 and r_in_cap == r_max),
        "restart_count_post": rc_post,
        "inside_bc_restart_post": rin_post,
        "restart_pos_post": rpos_post,
        "posterior_marginals": marg_post,
    }
