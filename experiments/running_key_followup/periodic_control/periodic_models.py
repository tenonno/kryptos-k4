"""Exact marginal inference engine for finite periodic keys (H_PER_p) and
interrupted / phase-reset periodic keys (H_PER_RESET) on full-N ciphertexts
conditioned ONLY on a single contiguous crib block BC (e.g. BERLINCLOCK at 63..73).

Key mathematical structure:
  - Partition positions 0..N-1 modulo period p into p residue classes r = i % p.
  - Because BC is a contiguous block of length bc_len:
      * If p <= bc_len: BC pins ALL p key letters k_0..k_{p-1} (with bc_len - p
        exact algebraic consistency checks inside BC) => 0 free parameters!
      * If p > bc_len: BC pins bc_len consecutive residue classes modulo p,
        breaking the cyclic ring! The remaining K = p - bc_len unpinned key slots
        form a SINGLE acyclic 1D chain (treewidth = 1), so Forward-Backward DP
        marginalizes all A^K latent key combinations EXACTLY in O(K * A^2) time!
  - Supports both key_prior="english" (Markov-1 bigram key prior, no wraparound
    k_{p-1} -> k_0) and key_prior="uniform" (A^-p phase-invariant key prior).
  - Degeneracy theorem: at p == N, H_PER(p=N, english) == H_RK identically, and
    H_PER(p=N, uniform) == H_NULL (-N * log A) identically!

Max threads: 1.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ID_DIR = Path(__file__).resolve().parent.parent / "identification"
if str(ID_DIR) not in sys.path:
    sys.path.insert(0, str(ID_DIR))

from exact_models import (
    key_from_cp,
    log_prob_crib_block,
    logsumexp_1d,
    logsumexp_axis,
)


def pt_from_ck_vec(c: int, k_vec: np.ndarray, mode: str, A: int) -> np.ndarray:
    if mode == "vigenere":
        return (c - k_vec) % A
    elif mode == "beaufort":
        return (k_vec - c) % A
    elif mode == "variant":
        return (c + k_vec) % A
    raise ValueError(mode)


def pt_from_ck_scalar(c: int, k: int, mode: str, A: int) -> int:
    if mode == "vigenere":
        return (c - k) % A
    elif mode == "beaufort":
        return (k - c) % A
    elif mode == "variant":
        return (c + k) % A
    raise ValueError(mode)


def exact_periodic_inference(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    p: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    key_prior: str = "english",
    need_marginals: bool = True,
) -> dict[str, Any]:
    """Exact marginal likelihood log P(C | P_BC = bc, H_PER_p) and exact posterior
    marginals P(P_i | C, P_BC = bc, H_PER_p) via acyclic 1D chain DP.
    """
    N = len(ct)
    A = len(log_pi)
    bc_len = len(bc_vals)
    assert 1 <= p <= N
    assert key_prior in ("english", "uniform")

    # 1. Pin key slots hit by BC
    pinned_k: dict[int, int] = {}
    for idx, p_val in enumerate(bc_vals):
        pos = bc_start + idx
        r = pos % p
        k_val = int(key_from_cp(int(ct[pos]), int(p_val), mode, A))
        if r in pinned_k:
            if pinned_k[r] != k_val:
                return {
                    "feasible": False,
                    "log_p_c_given_bc": -math.inf,
                    "log_joint_c_bc": -math.inf,
                    "posterior_marginals": None,
                    "n_unpinned_slots": max(0, p - bc_len),
                }
        else:
            pinned_k[r] = k_val

    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)
    k_grid = np.arange(A, dtype=np.int64)

    # Case A: All p key slots pinned (p <= bc_len) => 0 free parameters!
    if len(pinned_k) == p:
        pt = np.array([pt_from_ck_scalar(int(ct[i]), pinned_k[i % p], mode, A) for i in range(N)], dtype=np.int64)
        lp_pt = float(log_pi[pt[0]]) + float(np.sum(log_T[pt[:-1], pt[1:]]))
        if key_prior == "uniform":
            lp_k = -p * math.log(A)
        else:
            k_arr = np.array([pinned_k[r] for r in range(p)], dtype=np.int64)
            lp_k = float(log_pi[k_arr[0]]) + (float(np.sum(log_T[k_arr[:-1], k_arr[1:]])) if p > 1 else 0.0)
        log_joint = lp_pt + lp_k
        post = None
        if need_marginals:
            post = np.zeros((N, A), dtype=np.float64)
            post[np.arange(N), pt] = 1.0
        return {
            "feasible": True,
            "log_p_c_given_bc": float(log_joint - log_p_bc),
            "log_joint_c_bc": float(log_joint),
            "posterior_marginals": post,
            "n_unpinned_slots": 0,
        }

    # Case B: p > bc_len => K = p - bc_len unpinned slots forming a single contiguous cyclic block
    K = p - len(pinned_k)
    assert K == p - bc_len
    u_order = [(bc_start + bc_len + j) % p for j in range(K)]
    u_idx = {r: j for j, r in enumerate(u_order)}

    const_lp = 0.0
    phi = np.zeros((K, A), dtype=np.float64)
    psi = np.zeros((K - 1, A, A), dtype=np.float64) if K > 1 else np.zeros((0, A, A), dtype=np.float64)

    # Plaintext initial position i = 0 (key slot 0)
    if 0 in pinned_k:
        const_lp += float(log_pi[pt_from_ck_scalar(int(ct[0]), pinned_k[0], mode, A)])
    else:
        phi[u_idx[0]] += log_pi[pt_from_ck_vec(int(ct[0]), k_grid, mode, A)]

    # Plaintext transitions (i-1 -> i) for i = 1..N-1
    for i in range(1, N):
        rp, rc = (i - 1) % p, i % p
        pp, pc = rp in pinned_k, rc in pinned_k
        if pp and pc:
            p0 = pt_from_ck_scalar(int(ct[i - 1]), pinned_k[rp], mode, A)
            p1 = pt_from_ck_scalar(int(ct[i]), pinned_k[rc], mode, A)
            const_lp += float(log_T[p0, p1])
        elif pp and not pc:
            p0 = pt_from_ck_scalar(int(ct[i - 1]), pinned_k[rp], mode, A)
            p1v = pt_from_ck_vec(int(ct[i]), k_grid, mode, A)
            phi[u_idx[rc]] += log_T[p0, p1v]
        elif not pp and pc:
            p0v = pt_from_ck_vec(int(ct[i - 1]), k_grid, mode, A)
            p1 = pt_from_ck_scalar(int(ct[i]), pinned_k[rc], mode, A)
            phi[u_idx[rp]] += log_T[p0v, p1]
        else:
            jp, jc = u_idx[rp], u_idx[rc]
            assert jc == jp + 1, f"Non-adjacent unpinned pair: {rp}({jp}) -> {rc}({jc})"
            p0v = pt_from_ck_vec(int(ct[i - 1]), k_grid, mode, A)[:, None]
            p1v = pt_from_ck_vec(int(ct[i]), k_grid, mode, A)[None, :]
            psi[jp] += log_T[p0v, p1v]

    # Key prior on k_0..k_{p-1}
    if key_prior == "uniform":
        const_lp += -p * math.log(A)
    else:
        if 0 in pinned_k:
            const_lp += float(log_pi[pinned_k[0]])
        else:
            phi[u_idx[0]] += log_pi[k_grid]
        for r in range(1, p):
            rp, rc = r - 1, r
            pp, pc = rp in pinned_k, rc in pinned_k
            if pp and pc:
                const_lp += float(log_T[pinned_k[rp], pinned_k[rc]])
            elif pp and not pc:
                phi[u_idx[rc]] += log_T[pinned_k[rp], k_grid]
            elif not pp and pc:
                phi[u_idx[rp]] += log_T[k_grid, pinned_k[rc]]
            else:
                jp, jc = u_idx[rp], u_idx[rc]
                assert jc == jp + 1
                psi[jp] += log_T  # direct transition log_T[k_{r-1}, k_r]

    # Exact Forward-Backward on 1D chain of length K
    fwd = np.empty((K, A), dtype=np.float64)
    fwd[0] = phi[0]
    for j in range(1, K):
        fwd[j] = phi[j] + logsumexp_axis(fwd[j - 1][:, None] + psi[j - 1], axis=0)
    log_Z = logsumexp_1d(fwd[K - 1])
    log_joint = const_lp + log_Z

    post = None
    if need_marginals:
        bwd = np.zeros((K, A), dtype=np.float64)
        for j in range(K - 2, -1, -1):
            bwd[j] = logsumexp_axis(psi[j] + (phi[j + 1] + bwd[j + 1])[None, :], axis=1)
        k_post = np.exp(fwd + bwd - log_Z)
        k_post /= k_post.sum(axis=1, keepdims=True)

        post = np.zeros((N, A), dtype=np.float64)
        for i in range(N):
            r = i % p
            if r in pinned_k:
                post[i, pt_from_ck_scalar(int(ct[i]), pinned_k[r], mode, A)] = 1.0
            else:
                j = u_idx[r]
                p_vals = pt_from_ck_vec(int(ct[i]), k_grid, mode, A)
                post[i, p_vals] = k_post[j]

    return {
        "feasible": True,
        "log_p_c_given_bc": float(log_joint - log_p_bc),
        "log_joint_c_bc": float(log_joint),
        "posterior_marginals": post,
        "n_unpinned_slots": K,
    }


# ---------------------------------------------------------------------------
# Interrupted / Phase-Reset Periodic Key (1 Breakpoint b outside BC interior)
# ---------------------------------------------------------------------------

def valid_breakpoints(N: int, bc_start: int, bc_len: int) -> list[int]:
    """Breakpoints b in 1..N-1 where the phase reset does NOT split BC interior:
    b <= bc_start OR b >= bc_start + bc_len.
    """
    return list(range(1, bc_start + 1)) + list(range(bc_start + bc_len, N))


def exact_periodic_1reset(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    p: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    key_prior: str = "english",
) -> dict[str, Any]:
    """Exact marginal likelihood log P(C | BC, H_PER_RESET_p) for a periodic key of
    period p <= bc_len with 1 unknown phase-reset breakpoint b in valid_breakpoints
    (key resets to k_0 at position b, reusing the same key k_0..k_{p-1}).
    """
    N = len(ct)
    A = len(log_pi)
    bc_len = len(bc_vals)
    assert 1 <= p <= bc_len, "exact_periodic_1reset requires p <= bc_len (all p slots pinned)"
    b_list = valid_breakpoints(N, bc_start, bc_len)
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)

    ljs = np.full(len(b_list), -np.inf, dtype=np.float64)
    for bi, b in enumerate(b_list):
        # Key index at position i: i % p if i < b else (i - b) % p
        pinned_k: dict[int, int] = {}
        ok = True
        for idx, p_val in enumerate(bc_vals):
            pos = bc_start + idx
            r = (pos % p) if pos < b else ((pos - b) % p)
            k_val = int(key_from_cp(int(ct[pos]), int(p_val), mode, A))
            if r in pinned_k:
                if pinned_k[r] != k_val:
                    ok = False
                    break
            else:
                pinned_k[r] = k_val
        if not ok or len(pinned_k) != p:
            continue
        pt = np.array([
            pt_from_ck_scalar(int(ct[i]), pinned_k[(i % p) if i < b else ((i - b) % p)], mode, A)
            for i in range(N)
        ], dtype=np.int64)
        lp_pt = float(log_pi[pt[0]]) + float(np.sum(log_T[pt[:-1], pt[1:]]))
        if key_prior == "uniform":
            lp_k = -p * math.log(A)
        else:
            k_arr = np.array([pinned_k[r] for r in range(p)], dtype=np.int64)
            lp_k = float(log_pi[k_arr[0]]) + (float(np.sum(log_T[k_arr[:-1], k_arr[1:]])) if p > 1 else 0.0)
        ljs[bi] = lp_pt + lp_k

    lse = logsumexp_1d(ljs)
    if not math.isfinite(lse):
        return {"feasible": False, "log_p_c_given_bc": -math.inf}
    return {
        "feasible": True,
        "log_p_c_given_bc": float(lse - math.log(len(b_list)) - log_p_bc),
        "best_breakpoint": b_list[int(np.argmax(ljs))],
    }
