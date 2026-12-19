#!/usr/bin/env python3
"""Exact full-sequence two-English-text DP (Order-1: 26 states, Order-2: 676 states).

Models ciphertext C[0..N-1] as the bijective combination of TWO independent
stationary English Markov streams (plaintext P and running key K).
Because C[t] is fixed and known, P[t] uniquely determines K[t] = R(C[t], P[t]),
making the joint distribution P(P, K, C) an EXACT 1D chain graphical model for:
  - All 8 direct additive/signed STD/KRY conventions
  - All 48 common-adjacency physical/K3 routes (`rk_then_trans`, fwd & rev key)

Computes WITHOUT any beam pruning or approximation:
  - Exact log2 P(C), log2 P(C, BC), log2 P(BC | C), log2 P(ENE | C, BC)
  - Exact Forward-Backward posterior marginals P(P[t] | C, BC) for all t
  - Exact Viterbi MAP sequence argmax_P P(P, K(C, P) | C, BC)
  - Optional plaintext splice-boundary resets (sensitivity check for planted cribs)

Strictly caps BLAS/OpenMP threads to <= 2.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SOLVER_DIR = ROOT / "experiments" / "running_key_followup" / "solver"
GAP_DIR = ROOT / "experiments" / "running_key_followup" / "gap_model"
for _d in (SOLVER_DIR, GAP_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from rk_core import (
    ALPHABETS,
    ALPHA_TO_STD,
    BC_END,
    BC_PT,
    BC_START,
    ENE_END,
    ENE_PT,
    ENE_START,
    MODES,
    STD_TO_ALPHA,
    recover_key_signed,
    std_to_text,
    text_to_std,
)
from markov_marginal import Order1MarkovModel, Order2MarkovModel

IDENTITY_MODELS: list[tuple[str, str]] = [
    (alpha, mode) for alpha in ("STD", "KRY") for mode in MODES
]


def build_recover_tables(alphabet_size: int = 26) -> dict[tuple[str, str], np.ndarray]:
    """Precompute R_tab[c, p] -> k in 0..A-1 for all (alpha, mode) conventions."""
    tables: dict[tuple[str, str], np.ndarray] = {}
    if alphabet_size == 26:
        c_grid, p_grid = np.meshgrid(
            np.arange(26, dtype=np.uint8), np.arange(26, dtype=np.uint8), indexing="ij"
        )
        for alpha in ("STD", "KRY"):
            for mode in MODES:
                tables[(alpha, mode)] = recover_key_signed(c_grid, p_grid, alpha, mode, 0).astype(np.int32)
    else:
        # Generic Z_A arithmetic for small-alphabet toy oracle
        c_grid, p_grid = np.meshgrid(
            np.arange(alphabet_size, dtype=np.int32),
            np.arange(alphabet_size, dtype=np.int32),
            indexing="ij",
        )
        tables[("STD", "vig")] = (c_grid - p_grid) % alphabet_size
        tables[("STD", "beau")] = (c_grid + p_grid) % alphabet_size
        tables[("STD", "var")] = (p_grid - c_grid) % alphabet_size
        tables[("STD", "neg_beau")] = (-c_grid - p_grid) % alphabet_size
    return tables


def reverse_order1(pi: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact time-reversed stationary Order-1 Markov chain: T_rev[a, b] = pi[b] * T[b, a] / pi[a]."""
    T_rev = (pi[None, :] * T.T) / pi[:, None]
    assert np.allclose(T_rev.sum(axis=-1), 1.0, atol=1e-12)
    assert np.allclose(pi @ T_rev, pi, atol=1e-12)
    return pi.copy(), T_rev


def reverse_order2(mu: np.ndarray, P3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact time-reversed stationary Order-2 Markov chain.

    If forward process has joint P(X_0=a, X_1=b, X_2=c) = mu[a, b] * P3[a, b, c],
    then reversed process Y_t = X_{N-1-t} has:
      mu_rev[c, b] = mu[b, c]  (i.e. mu.T)
      P3_rev[c, b, a] = P(X_0=a | X_1=b, X_2=c) = mu[a, b] * P3[a, b, c] / mu[b, c].
    """
    # joint[a, b, c] = mu[a, b] * P3[a, b, c]
    joint = mu[:, :, None] * P3
    mu_rev = mu.T.copy()  # mu_rev[c, b] = mu[b, c]
    # joint_rev[c, b, a] = joint[a, b, c]
    P3_rev = joint.transpose(2, 1, 0) / mu_rev[:, :, None]
    assert np.allclose(P3_rev.sum(axis=-1), 1.0, atol=1e-12)
    assert np.allclose(np.einsum("ab,abc->bc", mu_rev, P3_rev), mu_rev, atol=1e-12)
    return mu_rev, P3_rev


class Order1TwoTextDP:
    """Exact A-state 1D chain DP for two independent Order-1 Markov texts."""

    def __init__(
        self,
        pi_p: np.ndarray,
        T_p: np.ndarray,
        pi_k: np.ndarray,
        T_k: np.ndarray,
    ) -> None:
        self.A = len(pi_p)
        self.pi_p = np.asarray(pi_p, dtype=np.float64)
        self.T_p = np.asarray(T_p, dtype=np.float64)
        self.pi_k = np.asarray(pi_k, dtype=np.float64)
        self.T_k = np.asarray(T_k, dtype=np.float64)
        self.pi_k_rev, self.T_k_rev = reverse_order1(self.pi_k, self.T_k)
        self.r_tabs = build_recover_tables(self.A)

    def _get_k_chain(self, key_rev: bool) -> tuple[np.ndarray, np.ndarray]:
        return (self.pi_k_rev, self.T_k_rev) if key_rev else (self.pi_k, self.T_k)

    def forward_backward(
        self,
        ct: np.ndarray,
        alpha_name: str,
        mode: str,
        clamps: dict[int, int] | None = None,
        pt_resets: set[int] | None = None,
        key_rev: bool = False,
        need_marginals: bool = True,
    ) -> tuple[float, np.ndarray | None]:
        """Exact Forward (and optional Backward) pass returning (log2_Z, marginals[N, A])."""
        N = len(ct)
        A = self.A
        R = self.r_tabs[(alpha_name, mode)]
        pi_k, T_k = self._get_k_chain(key_rev)
        cl = clamps or {}
        rs = pt_resets or set()

        alphas = np.empty((N, A), dtype=np.float64)
        scales = np.empty(N, dtype=np.float64)

        k0 = R[int(ct[0])]
        a0 = self.pi_p * pi_k[k0]
        if 0 in cl:
            mask = np.zeros(A, dtype=np.float64)
            mask[cl[0]] = 1.0
            a0 *= mask
        s0 = float(a0.sum())
        if s0 <= 0.0:
            return float("-inf"), None
        scales[0] = s0
        alphas[0] = a0 / s0

        for t in range(1, N):
            k_prev = R[int(ct[t - 1])]
            k_cur = R[int(ct[t])]
            Tk_step = T_k[np.ix_(k_prev, k_cur)]
            Tp_step = np.broadcast_to(self.pi_p[None, :], (A, A)) if t in rs else self.T_p
            W = Tp_step * Tk_step
            at = alphas[t - 1] @ W
            if t in cl:
                val = at[cl[t]]
                at.fill(0.0)
                at[cl[t]] = val
            st = float(at.sum())
            if st <= 0.0:
                return float("-inf"), None
            scales[t] = st
            alphas[t] = at / st

        log2_z = float(np.sum(np.log2(scales)))
        if not need_marginals:
            return log2_z, None

        # Exact Backward pass
        betas = np.empty((N, A), dtype=np.float64)
        b_last = np.ones(A, dtype=np.float64)
        if (N - 1) in cl:
            b_last.fill(0.0)
            b_last[cl[N - 1]] = 1.0
        betas[N - 1] = b_last

        for t in range(N - 2, -1, -1):
            k_cur = R[int(ct[t])]
            k_next = R[int(ct[t + 1])]
            Tk_step = T_k[np.ix_(k_cur, k_next)]
            Tp_step = np.broadcast_to(self.pi_p[None, :], (A, A)) if (t + 1) in rs else self.T_p
            W = Tp_step * Tk_step
            bt = W @ betas[t + 1]
            if t in cl:
                val = bt[cl[t]]
                bt.fill(0.0)
                bt[cl[t]] = val
            bs = float(bt.sum())
            if bs > 0.0:
                bt /= bs
            betas[t] = bt

        marg = alphas * betas
        marg /= marg.sum(axis=-1, keepdims=True)
        return log2_z, marg

    def viterbi_map(
        self,
        ct: np.ndarray,
        alpha_name: str,
        mode: str,
        clamps: dict[int, int] | None = None,
        pt_resets: set[int] | None = None,
        key_rev: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Exact Viterbi MAP plaintext sequence argmax_P log2 P(P, K(C,P), C)."""
        N = len(ct)
        A = self.A
        R = self.r_tabs[(alpha_name, mode)]
        pi_k, T_k = self._get_k_chain(key_rev)
        cl = clamps or {}
        rs = pt_resets or set()

        log2_pi_p = np.log2(self.pi_p)
        log2_T_p = np.log2(self.T_p)
        log2_pi_k = np.log2(pi_k)
        log2_T_k = np.log2(T_k)

        dp = log2_pi_p + log2_pi_k[R[int(ct[0])]]
        if 0 in cl:
            keep = dp[cl[0]]
            dp.fill(-1e300)
            dp[cl[0]] = keep

        back = np.zeros((N, A), dtype=np.int32)
        for t in range(1, N):
            k_prev = R[int(ct[t - 1])]
            k_cur = R[int(ct[t])]
            lTk = log2_T_k[np.ix_(k_prev, k_cur)]
            lTp = np.broadcast_to(log2_pi_p[None, :], (A, A)) if t in rs else log2_T_p
            scores = dp[:, None] + lTp + lTk  # (A_prev, A_cur)
            best_prev = np.argmax(scores, axis=0)
            dp = scores[best_prev, np.arange(A)]
            back[t] = best_prev
            if t in cl:
                keep = dp[cl[t]]
                dp.fill(-1e300)
                dp[cl[t]] = keep

        seq = np.empty(N, dtype=np.int32)
        last = int(np.argmax(dp))
        max_log2 = float(dp[last])
        seq[N - 1] = last
        for t in range(N - 1, 0, -1):
            seq[t - 1] = back[t, seq[t]]
        return max_log2, seq


class Order2TwoTextDP:
    """Exact A^2-state (676 for English) 1D chain DP for two independent Order-2 Markov texts.

    Zero beam pruning: every time slice tracks all A^2 plaintext bigrams (p_{t-1}, p_t)
    and all A outgoing transitions p_{t+1}.
    """

    def __init__(
        self,
        mu_p: np.ndarray,
        P3_p: np.ndarray,
        mu_k: np.ndarray,
        P3_k: np.ndarray,
    ) -> None:
        self.A = mu_p.shape[0]
        self.mu_p = np.asarray(mu_p, dtype=np.float64)
        self.P3_p = np.asarray(P3_p, dtype=np.float64)
        self.pi_p = self.mu_p.sum(axis=0)
        self.mu_k = np.asarray(mu_k, dtype=np.float64)
        self.P3_k = np.asarray(P3_k, dtype=np.float64)
        self.mu_k_rev, self.P3_k_rev = reverse_order2(self.mu_k, self.P3_k)
        self.r_tabs = build_recover_tables(self.A)
        # Precompute P2_p[b, c] = mu_p[b, c] / pi_p[b] for splice-boundary reset (step after reset)
        self.P2_p = self.mu_p / self.pi_p[:, None]

    def _get_k_chain(self, key_rev: bool) -> tuple[np.ndarray, np.ndarray]:
        return (self.mu_k_rev, self.P3_k_rev) if key_rev else (self.mu_k, self.P3_k)

    def _pt_kernel_at(self, t: int, rs: set[int]) -> np.ndarray:
        """Plaintext transition tensor P(p_t = c | p_{t-2}=a, p_{t-1}=b), shape (A, A, A)."""
        A = self.A
        if t in rs:
            return np.broadcast_to(self.pi_p[None, None, :], (A, A, A))
        if (t - 1) in rs:
            return np.broadcast_to(self.P2_p[None, :, :], (A, A, A))
        return self.P3_p

    def forward_backward(
        self,
        ct: np.ndarray,
        alpha_name: str,
        mode: str,
        clamps: dict[int, int] | None = None,
        pt_resets: set[int] | None = None,
        key_rev: bool = False,
        need_marginals: bool = True,
    ) -> tuple[float, np.ndarray | None]:
        """Exact Forward (and optional Backward) pass over all A^2 states."""
        N = len(ct)
        assert N >= 2
        A = self.A
        R = self.r_tabs[(alpha_name, mode)]
        mu_k, P3_k = self._get_k_chain(key_rev)
        cl = clamps or {}
        rs = pt_resets or set()

        alphas = np.empty((N, A, A), dtype=np.float64)  # alphas[t] valid for t=1..N-1: (p_{t-1}, p_t)
        scales = np.empty(N, dtype=np.float64)
        scales[0] = 1.0

        k0 = R[int(ct[0])]
        k1 = R[int(ct[1])]
        mu_p_init = (self.pi_p[:, None] * self.pi_p[None, :]) if 1 in rs else self.mu_p
        a1 = mu_p_init * mu_k[np.ix_(k0, k1)]
        if 0 in cl:
            row = a1[cl[0]].copy()
            a1.fill(0.0)
            a1[cl[0]] = row
        if 1 in cl:
            col = a1[:, cl[1]].copy()
            a1.fill(0.0)
            a1[:, cl[1]] = col
        s1 = float(a1.sum())
        if s1 <= 0.0:
            return float("-inf"), None
        scales[1] = s1
        alphas[1] = a1 / s1

        for t in range(2, N):
            k_m2 = R[int(ct[t - 2])]
            k_m1 = R[int(ct[t - 1])]
            k_c = R[int(ct[t])]
            P3_p_step = self._pt_kernel_at(t, rs)
            # Vectorized (A, A, A) key transition gather
            P3_k_step = P3_k[k_m2[:, None, None], k_m1[None, :, None], k_c[None, None, :]]
            W = P3_p_step * P3_k_step
            at = np.einsum("ab,abc->bc", alphas[t - 1], W)
            if t in cl:
                col = at[:, cl[t]].copy()
                at.fill(0.0)
                at[:, cl[t]] = col
            st = float(at.sum())
            if st <= 0.0:
                return float("-inf"), None
            scales[t] = st
            alphas[t] = at / st

        log2_z = float(np.sum(np.log2(scales[1:])))
        if not need_marginals:
            return log2_z, None

        # Exact Backward pass over A^2 states
        betas = np.empty((N, A, A), dtype=np.float64)
        b_last = np.ones((A, A), dtype=np.float64)
        if (N - 2) in cl:
            row = b_last[cl[N - 2]].copy()
            b_last.fill(0.0)
            b_last[cl[N - 2]] = row
        if (N - 1) in cl:
            col = b_last[:, cl[N - 1]].copy()
            b_last.fill(0.0)
            b_last[:, cl[N - 1]] = col
        betas[N - 1] = b_last

        for t in range(N - 2, 0, -1):
            # Step from (p_{t-1}, p_t) to (p_t, p_{t+1})
            k_m1 = R[int(ct[t - 1])]
            k_c = R[int(ct[t])]
            k_p1 = R[int(ct[t + 1])]
            P3_p_step = self._pt_kernel_at(t + 1, rs)
            P3_k_step = P3_k[k_m1[:, None, None], k_c[None, :, None], k_p1[None, None, :]]
            W = P3_p_step * P3_k_step
            bt = np.einsum("abc,bc->ab", W, betas[t + 1])
            if (t - 1) in cl:
                row = bt[cl[t - 1]].copy()
                bt.fill(0.0)
                bt[cl[t - 1]] = row
            if t in cl:
                col = bt[:, cl[t]].copy()
                bt.fill(0.0)
                bt[:, cl[t]] = col
            bs = float(bt.sum())
            if bs > 0.0:
                bt /= bs
            betas[t] = bt

        # Extract exact single-letter marginals P(P[t] | C, clamps)
        marg = np.empty((N, A), dtype=np.float64)
        j1 = alphas[1] * betas[1]
        m0 = j1.sum(axis=1)
        marg[0] = m0 / m0.sum()
        for t in range(1, N):
            jt = alphas[t] * betas[t]
            mt = jt.sum(axis=0)
            marg[t] = mt / mt.sum()
        return log2_z, marg

    def viterbi_map(
        self,
        ct: np.ndarray,
        alpha_name: str,
        mode: str,
        clamps: dict[int, int] | None = None,
        pt_resets: set[int] | None = None,
        key_rev: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Exact Viterbi MAP over all A^2 states (zero pruning)."""
        N = len(ct)
        A = self.A
        R = self.r_tabs[(alpha_name, mode)]
        mu_k, P3_k = self._get_k_chain(key_rev)
        cl = clamps or {}
        rs = pt_resets or set()

        k0 = R[int(ct[0])]
        k1 = R[int(ct[1])]
        mu_p_init = (self.pi_p[:, None] * self.pi_p[None, :]) if 1 in rs else self.mu_p
        dp = np.log2(mu_p_init) + np.log2(mu_k[np.ix_(k0, k1)])
        if 0 in cl:
            row = dp[cl[0]].copy()
            dp.fill(-1e300)
            dp[cl[0]] = row
        if 1 in cl:
            col = dp[:, cl[1]].copy()
            dp.fill(-1e300)
            dp[:, cl[1]] = col

        log2_P3_k = np.log2(P3_k)
        back = np.zeros((N, A, A), dtype=np.int32)
        for t in range(2, N):
            k_m2 = R[int(ct[t - 2])]
            k_m1 = R[int(ct[t - 1])]
            k_c = R[int(ct[t])]
            lP3_p = np.log2(self._pt_kernel_at(t, rs))
            lP3_k = log2_P3_k[k_m2[:, None, None], k_m1[None, :, None], k_c[None, None, :]]
            scores = dp[:, :, None] + lP3_p + lP3_k  # (a, b, c)
            best_a = np.argmax(scores, axis=0)  # (b, c)
            b_idx, c_idx = np.meshgrid(np.arange(A), np.arange(A), indexing="ij")
            dp = scores[best_a, b_idx, c_idx]
            back[t] = best_a
            if t in cl:
                col = dp[:, cl[t]].copy()
                dp.fill(-1e300)
                dp[:, cl[t]] = col

        flat_best = int(np.argmax(dp))
        b_last, c_last = divmod(flat_best, A)
        max_log2 = float(dp[b_last, c_last])
        seq = np.empty(N, dtype=np.int32)
        seq[N - 2] = b_last
        seq[N - 1] = c_last
        for t in range(N - 1, 1, -1):
            seq[t - 2] = back[t, seq[t - 1], seq[t]]
        return max_log2, seq


def score_full_decomposition(
    dp: Order1TwoTextDP | Order2TwoTextDP,
    ct: np.ndarray,
    alpha_name: str,
    mode: str,
    bc_clamps: dict[int, int],
    ene_clamps: dict[int, int],
    pt_resets: set[int] | None = None,
    key_rev: bool = False,
    compute_viterbi: bool = False,
) -> dict[str, Any]:
    """Separate model evidence P(C), P(C,BC), P(BC|C), masked predictive P(ENE|C,BC),
    held-out marginals P(P_t | C, BC), and optional exact MAP sequence.
    """
    log2_p_c, _ = dp.forward_backward(ct, alpha_name, mode, None, pt_resets, key_rev, need_marginals=False)
    log2_p_c_bc, marg_bc = dp.forward_backward(ct, alpha_name, mode, bc_clamps, pt_resets, key_rev, need_marginals=True)
    both_clamps = {**bc_clamps, **ene_clamps}
    log2_p_c_bc_ene, _ = dp.forward_backward(ct, alpha_name, mode, both_clamps, pt_resets, key_rev, need_marginals=False)

    log2_p_bc_given_c = log2_p_c_bc - log2_p_c
    log2_p_ene_given_c_bc = log2_p_c_bc_ene - log2_p_c_bc

    # Evaluate held-out marginals on ENE (all 13) and each EAST (21..24, 30..33)
    assert marg_bc is not None
    ene_positions = sorted(ene_clamps.keys())
    per_pos: list[dict[str, Any]] = []
    log2_marg_sum = 0.0
    top1_hits = 0
    east1_hits = 0
    east2_hits = 0
    east1_ll = 0.0
    east2_ll = 0.0
    for idx_i, pos in enumerate(ene_positions):
        probs = marg_bc[pos]
        true_p = ene_clamps[pos]
        pred_p = int(np.argmax(probs))
        p_true = float(probs[true_p])
        p_max = float(probs[pred_p])
        ll = -math.log2(max(p_true, 1e-300))
        log2_marg_sum += ll
        hit = int(pred_p == true_p)
        top1_hits += hit
        if idx_i < 4:
            east1_hits += hit
            east1_ll += ll
        elif idx_i >= 9:
            east2_hits += hit
            east2_ll += ll
        per_pos.append({
            "pos": pos,
            "true_pt": chr(true_p + 65),
            "top1_pt": chr(pred_p + 65),
            "p_true": round(p_true, 6),
            "p_top1": round(p_max, 6),
            "log_loss_bits": round(ll, 5),
            "hit": bool(hit),
        })

    out: dict[str, Any] = {
        "log2_p_c": round(log2_p_c, 5),
        "log2_p_c_bc": round(log2_p_c_bc, 5),
        "log2_p_bc_given_c": round(log2_p_bc_given_c, 5),
        "log2_p_c_bc_ene": round(log2_p_c_bc_ene, 5),
        "log2_p_ene_given_c_bc": round(log2_p_ene_given_c_bc, 5),
        "heldout_marginals_ene13": {
            "top1_hits": top1_hits,
            "top1_rate": round(top1_hits / len(ene_positions), 5),
            "mean_log_loss_bits": round(log2_marg_sum / len(ene_positions), 5),
            "east1_top1_hits": east1_hits,
            "east1_mean_log_loss_bits": round(east1_ll / 4.0, 5),
            "east2_top1_hits": east2_hits,
            "east2_mean_log_loss_bits": round(east2_ll / 4.0, 5),
            "per_position": per_pos,
        },
    }

    if compute_viterbi:
        map_log2, map_seq = dp.viterbi_map(ct, alpha_name, mode, bc_clamps, pt_resets, key_rev)
        map_ene_hits = sum(1 for pos in ene_positions if int(map_seq[pos]) == ene_clamps[pos])
        out["viterbi_map_given_c_bc"] = {
            "max_log2_joint": round(map_log2, 5),
            "map_pt": std_to_text(map_seq),
            "map_ene_slice": "".join(chr(int(map_seq[p]) + 65) for p in ene_positions),
            "map_ene_hits": map_ene_hits,
        }
    return out
