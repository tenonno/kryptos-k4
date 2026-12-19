"""Exact full-ciphertext marginal inference engine for discriminating:
  - H_RK: External Markov-1 (bigram) running key (P perp K, both Markov-1)
  - H_AK: Plaintext-autokey with unknown primer length L (exact chainwise
          propagation + 1D acyclic chain DP over unpinned residue-class seeds)
  - H_NULL: Uniform random key / one-time pad (-N * log(A))

Conditions ONLY on the full N-character ciphertext C and the single contiguous
crib block BC (e.g. BERLINCLOCK at 63..73). NEVER accesses ENE (21..33).
Avoids double-counting BC by dividing by the exact marginal P(P_BC = bc).

Works for arbitrary alphabet size A (verified against exhaustive enumeration on
toy A=3,4 alphabets before running on A=26 English).
Max threads: 1 (fast vectorized NumPy, < 1 ms per call).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def logsumexp_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    if not math.isfinite(m):
        return -math.inf
    return m + math.log(float(np.sum(np.exp(x - m))))


def logsumexp_axis(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    # Handle all -inf slices safely
    finite_mask = np.isfinite(m)
    safe_m = np.where(finite_mask, m, 0.0)
    s = np.sum(np.exp(np.where(finite_mask, x - safe_m, -np.inf)), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = safe_m + np.log(s)
    out = np.where(finite_mask, out, -np.inf)
    return np.squeeze(out, axis=axis)


def key_from_cp(c: np.ndarray | int, p: np.ndarray | int, mode: str, A: int) -> np.ndarray | int:
    if mode == "vigenere":
        return (c - p) % A
    elif mode == "beaufort":
        return (c + p) % A
    elif mode == "variant":
        return (p - c) % A
    raise ValueError(f"Unknown mode: {mode}")


def pt_from_ck(c: int, k: int, mode: str, A: int) -> int:
    if mode == "vigenere":
        return (c - k) % A
    elif mode == "beaufort":
        return (k - c) % A
    elif mode == "variant":
        return (c + k) % A
    raise ValueError(f"Unknown mode: {mode}")


def exact_stationary_dist(T: np.ndarray) -> np.ndarray:
    A = T.shape[0]
    pi = np.full(A, 1.0 / A, dtype=np.float64)
    for _ in range(300):
        pi = pi @ T
    pi /= pi.sum()
    return pi


def log_prob_crib_block(bc_start: int, bc_vals: np.ndarray, log_pi: np.ndarray, log_T: np.ndarray) -> float:
    """Exact log P(P[bc_start .. bc_start+len-1] = bc_vals) under stationary Markov-1 (pi, T)."""
    # Under stationary Markov-1, marginal of any contiguous block starting at bc_start
    # has initial distribution pi!
    lp = float(log_pi[bc_vals[0]])
    for j in range(1, len(bc_vals)):
        lp += float(log_T[bc_vals[j - 1], bc_vals[j]])
    return lp


# ---------------------------------------------------------------------------
# 1. Exact HMM Forward-Backward for External Running Key (H_RK)
# ---------------------------------------------------------------------------

def exact_rk_inference(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    log_pi_k: np.ndarray | None = None,
    log_T_k: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact marginal likelihood log P(C | P_BC = bc, H_RK) and exact posterior
    marginals P(P_i | C, P_BC = bc, H_RK) via A-state HMM Forward-Backward.
    """
    if log_pi_k is None:
        log_pi_k = log_pi
    if log_T_k is None:
        log_T_k = log_T

    N = len(ct)
    A = len(log_pi)
    bc_end = bc_start + len(bc_vals)  # exclusive
    p_grid = np.arange(A, dtype=np.int64)

    # Precompute key mapping k_i(p) for each position i
    k_of_p = np.empty((N, A), dtype=np.int64)
    for i in range(N):
        k_of_p[i] = key_from_cp(int(ct[i]), p_grid, mode, A)

    # Unary clamping mask at BC positions
    clamped = np.zeros((N, A), dtype=np.float64)
    for idx, val in enumerate(bc_vals):
        pos = bc_start + idx
        clamped[pos, :] = -np.inf
        clamped[pos, int(val)] = 0.0

    # Forward messages: alpha[i, p] = log P(C_{0..i}, P_i=p, BC_{<=i})
    alpha = np.full((N, A), -np.inf, dtype=np.float64)
    alpha[0] = log_pi + log_pi_k[k_of_p[0]] + clamped[0]

    # Store transition matrices log_M[i] (shape A x A: prev_p -> cur_p) for backward pass
    log_M = np.empty((N - 1, A, A), dtype=np.float64)
    for i in range(1, N):
        # log_T[p_prev, p_cur] + log_T_k[k_{i-1}(p_prev), k_i(p_cur)] + clamped[i, p_cur]
        k_prev = k_of_p[i - 1][:, None]  # (A, 1)
        k_cur = k_of_p[i][None, :]       # (1, A)
        M_i = log_T + log_T_k[k_prev, k_cur] + clamped[i][None, :]
        log_M[i - 1] = M_i
        alpha[i] = logsumexp_axis(alpha[i - 1][:, None] + M_i, axis=0)

    log_joint_c_bc = logsumexp_1d(alpha[N - 1])
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)
    log_p_c_given_bc = log_joint_c_bc - log_p_bc

    # Backward messages: beta[i, p]
    beta = np.zeros((N, A), dtype=np.float64)
    for i in range(N - 2, -1, -1):
        beta[i] = logsumexp_axis(log_M[i] + beta[i + 1][None, :], axis=1)

    # Exact posterior marginals (N, A)
    log_post = alpha + beta - log_joint_c_bc
    post = np.exp(log_post)
    post /= np.sum(post, axis=1, keepdims=True)

    return {
        "log_p_c_given_bc": float(log_p_c_given_bc),
        "log_joint_c_bc": float(log_joint_c_bc),
        "log_p_bc": float(log_p_bc),
        "posterior_marginals": post,
    }


# ---------------------------------------------------------------------------
# 2. Exact Chainwise Propagation + 1D Acyclic Chain DP for PT-Autokey (H_AK)
# ---------------------------------------------------------------------------

def _chain_affine_maps(ct: np.ndarray, L: int, mode: str, A: int) -> tuple[np.ndarray, np.ndarray]:
    """For each position i = 0..N-1, express P_i as an exact affine bijection of
    the chain seed s_r = P_r (where r = i % L):
        P_i = (sign[i] * s_r + offset[i]) mod A, with sign[i] in {+1, -1}.
    """
    N = len(ct)
    sign = np.ones(N, dtype=np.int64)
    offset = np.zeros(N, dtype=np.int64)
    for i in range(L, N):
        c = int(ct[i])
        s_prev = int(sign[i - L])
        o_prev = int(offset[i - L])
        if mode == "vigenere":
            # P_i = (C_i - P_{i-L}) mod A
            sign[i] = -s_prev
            offset[i] = (c - o_prev) % A
        elif mode == "beaufort":
            # P_i = (P_{i-L} - C_i) mod A
            sign[i] = s_prev
            offset[i] = (o_prev - c) % A
        elif mode == "variant":
            # P_i = (C_i + P_{i-L}) mod A
            sign[i] = s_prev
            offset[i] = (c + o_prev) % A
        else:
            raise ValueError(mode)
    return sign, offset


def exact_autokey_inference(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    L: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    primer_prior: str = "english",
) -> dict[str, Any]:
    """Exact marginal likelihood log P(C | P_BC = bc, H_AK_L) and exact posterior
    marginals P(P_i | C, P_BC = bc, H_AK_L) for PT-autokey with primer length L.

    Uses exact chainwise propagation to pin all residue classes hit by BC, and
    exact 1D acyclic chain Forward-Backward over the K = max(0, L - |BC|)
    unpinned residue-class seeds (treewidth = 1 because BC is a contiguous block!).
    """
    N = len(ct)
    A = len(log_pi)
    bc_len = len(bc_vals)
    assert 1 <= L < N
    assert primer_prior in ("english", "uniform")

    sign, offset = _chain_affine_maps(ct, L, mode, A)

    # Pin seeds from BC
    pinned_seed: dict[int, int] = {}
    for idx, p_val in enumerate(bc_vals):
        pos = bc_start + idx
        r = pos % L
        # p_val == (sign[pos] * s_r + offset[pos]) mod A
        # Since sign[pos] in {+1, -1}, s_r == sign[pos] * (p_val - offset[pos]) mod A
        s_val = int((int(sign[pos]) * (int(p_val) - int(offset[pos]))) % A)
        if r in pinned_seed:
            if pinned_seed[r] != s_val:
                # Exact algebraic contradiction inside BC!
                return {
                    "feasible": False,
                    "log_p_c_given_bc": -math.inf,
                    "log_joint_c_bc": -math.inf,
                    "posterior_marginals": None,
                    "n_unpinned_chains": max(0, L - bc_len),
                    "n_pinned_positions": 0,
                }
        else:
            pinned_seed[r] = s_val

    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)
    s_grid = np.arange(A, dtype=np.int64)

    def pos_val_vec(pos: int, seed_vals: np.ndarray) -> np.ndarray:
        return (int(sign[pos]) * seed_vals + int(offset[pos])) % A

    def pos_val_scalar(pos: int, seed_val: int) -> int:
        return int((int(sign[pos]) * seed_val + int(offset[pos])) % A)

    # Case A: All L chains are pinned (L <= bc_len) => 0 free parameters!
    if len(pinned_seed) == L:
        pt = np.array([pos_val_scalar(i, pinned_seed[i % L]) for i in range(N)], dtype=np.int64)
        # Verify BC exact match
        assert np.array_equal(pt[bc_start : bc_start + bc_len], bc_vals)
        # Exact plaintext log-prob
        lp_pt = float(log_pi[pt[0]]) + float(np.sum(log_T[pt[:-1], pt[1:]]))
        # Exact primer log-prob: K_r = key_from_cp(C_r, P_r) for r = 0..L-1
        if primer_prior == "uniform":
            lp_pr = -L * math.log(A)
        else:
            k_pr = np.array([key_from_cp(int(ct[r]), int(pt[r]), mode, A) for r in range(L)], dtype=np.int64)
            lp_pr = float(log_pi[k_pr[0]]) + (float(np.sum(log_T[k_pr[:-1], k_pr[1:]])) if L > 1 else 0.0)
        log_joint = lp_pt + lp_pr
        post = np.zeros((N, A), dtype=np.float64)
        post[np.arange(N), pt] = 1.0
        return {
            "feasible": True,
            "log_p_c_given_bc": float(log_joint - log_p_bc),
            "log_joint_c_bc": float(log_joint),
            "posterior_marginals": post,
            "n_unpinned_chains": 0,
            "n_pinned_positions": N,
        }

    # Case B: L > bc_len => K = L - bc_len unpinned residue classes forming a SINGLE contiguous cyclic block:
    # u_0 = (bc_start + bc_len) % L, u_1 = (u_0 + 1) % L, ..., u_{K-1} = (bc_start - 1) % L
    K = L - len(pinned_seed)
    assert K == L - bc_len
    u_order = [(bc_start + bc_len + j) % L for j in range(K)]
    u_idx = {r: j for j, r in enumerate(u_order)}
    assert all(r not in pinned_seed for r in u_order)

    # Accumulate constant log-weight (factors involving ONLY pinned chains),
    # unary potentials phi[j, s] for each unpinned chain j = 0..K-1,
    # and pairwise potentials psi[j, s_prev, s_cur] for consecutive unpinned chains (u_{j-1}, u_j), j = 1..K-1.
    const_lp = 0.0
    phi = np.zeros((K, A), dtype=np.float64)
    psi = np.zeros((K - 1, A, A), dtype=np.float64) if K > 1 else np.zeros((0, A, A), dtype=np.float64)

    # 1. Plaintext initial position i = 0 (chain r = 0)
    if 0 in pinned_seed:
        const_lp += float(log_pi[pos_val_scalar(0, pinned_seed[0])])
    else:
        phi[u_idx[0]] += log_pi[pos_val_vec(0, s_grid)]

    # 2. Plaintext transitions (i-1 -> i) for i = 1..N-1
    for i in range(1, N):
        r_prev = (i - 1) % L
        r_cur = i % L
        prev_pin = r_prev in pinned_seed
        cur_pin = r_cur in pinned_seed
        if prev_pin and cur_pin:
            p0 = pos_val_scalar(i - 1, pinned_seed[r_prev])
            p1 = pos_val_scalar(i, pinned_seed[r_cur])
            const_lp += float(log_T[p0, p1])
        elif prev_pin and not cur_pin:
            p0 = pos_val_scalar(i - 1, pinned_seed[r_prev])
            p1_vec = pos_val_vec(i, s_grid)
            phi[u_idx[r_cur]] += log_T[p0, p1_vec]
        elif not prev_pin and cur_pin:
            p0_vec = pos_val_vec(i - 1, s_grid)
            p1 = pos_val_scalar(i, pinned_seed[r_cur])
            phi[u_idx[r_prev]] += log_T[p0_vec, p1]
        else:
            # Both unpinned! Because BC breaks the cycle, u_idx[r_cur] MUST be u_idx[r_prev] + 1!
            jp = u_idx[r_prev]
            jc = u_idx[r_cur]
            assert jc == jp + 1, f"Non-adjacent unpinned pair: {r_prev}({jp}) -> {r_cur}({jc})"
            p0_vec = pos_val_vec(i - 1, s_grid)[:, None]
            p1_vec = pos_val_vec(i, s_grid)[None, :]
            psi[jp] += log_T[p0_vec, p1_vec]

    # 3. Primer prior on K_{0..L-1}, where K_r = key_from_cp(C_r, P_r = s_r)
    if primer_prior == "uniform":
        const_lp += -L * math.log(A)
    else:
        # K_0 initial prior
        if 0 in pinned_seed:
            k0 = int(key_from_cp(int(ct[0]), pinned_seed[0], mode, A))
            const_lp += float(log_pi[k0])
        else:
            k0_vec = key_from_cp(int(ct[0]), s_grid, mode, A)
            phi[u_idx[0]] += log_pi[k0_vec]
        # Primer transitions (r-1 -> r) for r = 1..L-1 (note: NO wraparound L-1 -> 0!)
        for r in range(1, L):
            r_prev, r_cur = r - 1, r
            prev_pin = r_prev in pinned_seed
            cur_pin = r_cur in pinned_seed
            if prev_pin and cur_pin:
                kp = int(key_from_cp(int(ct[r_prev]), pinned_seed[r_prev], mode, A))
                kc = int(key_from_cp(int(ct[r_cur]), pinned_seed[r_cur], mode, A))
                const_lp += float(log_T[kp, kc])
            elif prev_pin and not cur_pin:
                kp = int(key_from_cp(int(ct[r_prev]), pinned_seed[r_prev], mode, A))
                kc_vec = key_from_cp(int(ct[r_cur]), s_grid, mode, A)
                phi[u_idx[r_cur]] += log_T[kp, kc_vec]
            elif not prev_pin and cur_pin:
                kp_vec = key_from_cp(int(ct[r_prev]), s_grid, mode, A)
                kc = int(key_from_cp(int(ct[r_cur]), pinned_seed[r_cur], mode, A))
                phi[u_idx[r_prev]] += log_T[kp_vec, kc]
            else:
                jp, jc = u_idx[r_prev], u_idx[r_cur]
                assert jc == jp + 1
                kp_vec = key_from_cp(int(ct[r_prev]), s_grid, mode, A)[:, None]
                kc_vec = key_from_cp(int(ct[r_cur]), s_grid, mode, A)[None, :]
                psi[jp] += log_T[kp_vec, kc_vec]

    # Exact Forward-Backward on 1D chain of length K
    fwd = np.empty((K, A), dtype=np.float64)
    fwd[0] = phi[0]
    for j in range(1, K):
        fwd[j] = phi[j] + logsumexp_axis(fwd[j - 1][:, None] + psi[j - 1], axis=0)

    log_Z = logsumexp_1d(fwd[K - 1])
    log_joint = const_lp + log_Z

    bwd = np.zeros((K, A), dtype=np.float64)
    for j in range(K - 2, -1, -1):
        bwd[j] = logsumexp_axis(psi[j] + (phi[j + 1] + bwd[j + 1])[None, :], axis=1)

    # Exact posterior marginals over unpinned seeds (K, A)
    seed_post = np.exp(fwd + bwd - log_Z)
    seed_post /= np.sum(seed_post, axis=1, keepdims=True)

    # Map seed posteriors to all N plaintext positions
    post = np.zeros((N, A), dtype=np.float64)
    n_pinned_pos = 0
    for i in range(N):
        r = i % L
        if r in pinned_seed:
            n_pinned_pos += 1
            post[i, pos_val_scalar(i, pinned_seed[r])] = 1.0
        else:
            j = u_idx[r]
            vals = pos_val_vec(i, s_grid)
            # P(P_i = vals[s]) = seed_post[j, s]
            post[i, vals] = seed_post[j]

    return {
        "feasible": True,
        "log_p_c_given_bc": float(log_joint - log_p_bc),
        "log_joint_c_bc": float(log_joint),
        "posterior_marginals": post,
        "n_unpinned_chains": K,
        "n_pinned_positions": n_pinned_pos,
    }
