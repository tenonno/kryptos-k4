#!/usr/bin/env python3
"""Exact finite-state Markov marginalization over missing running-key letters.

Implements smooth, strictly normalized stationary Order-1 (A states) and
Order-2 (A^2 states) Markov chains with:
  1. Exact marginal log2 probability of sparse key observations summing over
     ALL missing key characters (inside blocks and across blocks).
  2. Identical-order, identical-smoothing, identical-stationary-distribution
     fragment-reset baseline (resets to stationary marginal whenever gap > 1).
  3. Conditional holdout scoring: log2 P(O_BC U O_ENE) - log2 P(O_BC) in true
     ascending key-index order, counting any overlapping key index at most once.
  4. Exact single-letter marginal posterior P(K_t = k | O_BC) and bijective
     plaintext posterior P(P_p = a | O_BC, C_p) using ZERO holdout plaintext.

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
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from rk_core import decrypt_signed, text_to_std


def _merge_observations(
    pos_a: np.ndarray,
    vals_a: np.ndarray,
    pos_b: np.ndarray,
    vals_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge (pos_a, vals_a) and (pos_b, vals_b) in ascending key-index order.

    Counts any overlapping key index at most once (asserting identical value if
    both blocks specify the same key index).
    vals_a: (B, Ka), vals_b: (B, Kb) -> merged_pos: (K,), merged_vals: (B, K).
    """
    pa = np.asarray(pos_a, dtype=np.int32)
    pb = np.asarray(pos_b, dtype=np.int32)
    va = np.asarray(vals_a, dtype=np.int32)
    vb = np.asarray(vals_b, dtype=np.int32)
    if va.ndim == 1:
        va = va[None, :]
    if vb.ndim == 1:
        vb = vb[None, :]
    B = va.shape[0]
    assert vb.shape[0] == B

    pos_to_col: dict[int, np.ndarray] = {}
    for j, p in enumerate(pa):
        p_int = int(p)
        if p_int in pos_to_col:
            assert np.array_equal(pos_to_col[p_int], va[:, j]), f"Inconsistent duplicate pos {p_int}"
        else:
            pos_to_col[p_int] = va[:, j]
    for j, p in enumerate(pb):
        p_int = int(p)
        if p_int in pos_to_col:
            assert np.array_equal(pos_to_col[p_int], vb[:, j]), f"Inconsistent overlap pos {p_int}"
        else:
            pos_to_col[p_int] = vb[:, j]

    sorted_pos = sorted(pos_to_col.keys())
    merged_pos = np.array(sorted_pos, dtype=np.int32)
    merged_vals = np.stack([pos_to_col[p] for p in sorted_pos], axis=1)
    return merged_pos, merged_vals


def _dedup_sort_single(pos: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pa = np.asarray(pos, dtype=np.int32)
    va = np.asarray(vals, dtype=np.int32)
    if va.ndim == 1:
        va = va[None, :]
    pos_to_col: dict[int, np.ndarray] = {}
    for j, p in enumerate(pa):
        p_int = int(p)
        if p_int in pos_to_col:
            assert np.array_equal(pos_to_col[p_int], va[:, j]), f"Inconsistent duplicate pos {p_int}"
        else:
            pos_to_col[p_int] = va[:, j]
    sorted_pos = sorted(pos_to_col.keys())
    return np.array(sorted_pos, dtype=np.int32), np.stack([pos_to_col[p] for p in sorted_pos], axis=1)


class Order1MarkovModel:
    """Smooth, strictly stationary Order-1 Markov chain over alphabet size A."""

    def __init__(self, alphabet_size: int = 26, alpha1: float = 0.5, lam2: float = 1.0, max_gap: int = 96) -> None:
        self.A = alphabet_size
        self.alpha1 = alpha1
        self.lam2 = lam2
        self.max_gap = max_gap
        self.T: np.ndarray | None = None
        self.pi: np.ndarray | None = None
        self.log2_pi: np.ndarray | None = None
        self.T_pow: np.ndarray | None = None
        self.log2_T_pow: np.ndarray | None = None
        self.mixing_linf: list[float] = []

    def fit_arrays(self, seqs: list[np.ndarray]) -> "Order1MarkovModel":
        A = self.A
        c1 = np.zeros(A, dtype=np.float64)
        c2 = np.zeros((A, A), dtype=np.float64)
        for arr in seqs:
            a = np.asarray(arr, dtype=np.int32)
            if len(a) >= 1:
                c1 += np.bincount(a, minlength=A)
            if len(a) >= 2:
                c2 += np.bincount(a[:-1] * A + a[1:], minlength=A * A).reshape(A, A)
        p1 = (c1 + self.alpha1) / (c1.sum() + A * self.alpha1)
        T = (c2 + self.lam2 * p1[None, :]) / (c2.sum(axis=-1, keepdims=True) + self.lam2)
        return self.fit_from_transition(T)

    def fit_texts(self, texts: list[str]) -> "Order1MarkovModel":
        return self.fit_arrays([text_to_std(t) for t in texts])

    def fit_from_transition(self, T: np.ndarray) -> "Order1MarkovModel":
        A = self.A
        T = np.asarray(T, dtype=np.float64)
        assert T.shape == (A, A)
        assert np.all(T > 0.0), "Transition matrix must be strictly positive"
        assert np.allclose(T.sum(axis=-1), 1.0, atol=1e-12)
        self.T = T.copy()

        # Exact stationary distribution via power iteration
        pi = np.full(A, 1.0 / A, dtype=np.float64)
        for _ in range(10000):
            pi_next = pi @ T
            if np.max(np.abs(pi_next - pi)) < 1e-15:
                pi = pi_next
                break
            pi = pi_next
        pi /= pi.sum()
        assert np.max(np.abs(pi @ T - pi)) < 1e-13, "Order-1 stationary distribution did not converge"
        self.pi = pi
        self.log2_pi = np.log2(pi)

        # Precompute T^g for g = 1..max_gap
        T_pow = np.empty((self.max_gap + 1, A, A), dtype=np.float64)
        T_pow[0] = np.eye(A, dtype=np.float64)
        cur = np.eye(A, dtype=np.float64)
        self.mixing_linf = []
        for g in range(1, self.max_gap + 1):
            cur = cur @ T
            T_pow[g] = cur
            self.mixing_linf.append(float(np.max(np.abs(cur - pi[None, :]))))
        self.T_pow = T_pow
        self.log2_T_pow = np.log2(np.maximum(T_pow, 1e-300))
        return self

    def log_prob_marginal_batch(self, vals: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Exact log2 P(X_{pos} = vals) summing over all missing letters."""
        p_sorted, v_sorted = _dedup_sort_single(pos, vals)
        B, K = v_sorted.shape
        out = self.log2_pi[v_sorted[:, 0]].copy()
        for i in range(1, K):
            g = int(p_sorted[i] - p_sorted[i - 1])
            assert g >= 1
            if g <= self.max_gap:
                out += self.log2_T_pow[g, v_sorted[:, i - 1], v_sorted[:, i]]
            else:
                out += self.log2_pi[v_sorted[:, i]]
        return out

    def log_prob_reset_batch(self, vals: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Fragment-reset baseline with IDENTICAL T and stationary pi."""
        p_sorted, v_sorted = _dedup_sort_single(pos, vals)
        B, K = v_sorted.shape
        out = self.log2_pi[v_sorted[:, 0]].copy()
        for i in range(1, K):
            g = int(p_sorted[i] - p_sorted[i - 1])
            if g == 1:
                out += self.log2_T_pow[1, v_sorted[:, i - 1], v_sorted[:, i]]
            else:
                out += self.log2_pi[v_sorted[:, i]]
        return out

    def conditional_holdout_batch(
        self,
        vals_bc: np.ndarray,
        pos_bc: np.ndarray,
        vals_ene: np.ndarray,
        pos_ene: np.ndarray,
        mode: str = "marginal",
    ) -> np.ndarray:
        """Exact log2 P(O_BC U O_ENE) - log2 P(O_BC) in true key-index order."""
        m_pos, m_vals = _merge_observations(pos_bc, vals_bc, pos_ene, vals_ene)
        fn = self.log_prob_marginal_batch if mode == "marginal" else self.log_prob_reset_batch
        return fn(m_vals, m_pos) - fn(vals_bc, pos_bc)

    def key_posterior_single(
        self,
        obs_vals: np.ndarray,
        obs_pos: np.ndarray,
        query_pos: int,
    ) -> np.ndarray:
        """Exact posterior P(K_{query_pos} = k | O_obs) for k in 0..A-1."""
        p_sorted, v_sorted = _dedup_sort_single(obs_pos, obs_vals)
        v = v_sorted[0]
        # If query_pos is already observed, point mass
        hit = np.where(p_sorted == query_pos)[0]
        if len(hit) > 0:
            probs = np.zeros(self.A, dtype=np.float64)
            probs[int(v[hit[0]])] = 1.0
            return probs
        # Exact via O(A) neighbor product
        idx = int(np.searchsorted(p_sorted, query_pos))
        if idx == 0:
            g_r = int(p_sorted[0] - query_pos)
            tr = self.T_pow[min(g_r, self.max_gap), :, v[0]]
            unnorm = self.pi * tr
        elif idx == len(p_sorted):
            g_l = int(query_pos - p_sorted[-1])
            unnorm = self.T_pow[min(g_l, self.max_gap), v[-1], :]
        else:
            g_l = int(query_pos - p_sorted[idx - 1])
            g_r = int(p_sorted[idx] - query_pos)
            tl = self.T_pow[min(g_l, self.max_gap), v[idx - 1], :]
            tr = self.T_pow[min(g_r, self.max_gap), :, v[idx]]
            unnorm = tl * tr
        probs = unnorm / unnorm.sum()
        return probs


class Order2MarkovModel:
    """Smooth, strictly stationary Order-2 Markov chain over alphabet size A (A^2 states)."""

    def __init__(
        self,
        alphabet_size: int = 26,
        alpha1: float = 0.5,
        lam2: float = 1.0,
        lam3: float = 2.0,
        mix_tol: float = 1e-12,
        max_mix_gap: int = 32,
    ) -> None:
        self.A = alphabet_size
        self.alpha1 = alpha1
        self.lam2 = lam2
        self.lam3 = lam3
        self.mix_tol = mix_tol
        self.max_mix_gap = max_mix_gap
        self.P3: np.ndarray | None = None       # (A, A, A)
        self.log2_P3: np.ndarray | None = None
        self.mu: np.ndarray | None = None       # (A, A) stationary bigram distribution
        self.log2_mu: np.ndarray | None = None
        self.pi: np.ndarray | None = None       # (A,) stationary unigram marginal
        self.log2_pi: np.ndarray | None = None
        self.T_blk: np.ndarray | None = None    # (G_mix+1, A, A, A, A): [g, x_i, x_j, u, v]
        self.g_mix: int = 1
        self.mixing_linf: list[float] = []

    def fit_arrays(self, seqs: list[np.ndarray]) -> "Order2MarkovModel":
        A = self.A
        c1 = np.zeros(A, dtype=np.float64)
        c2 = np.zeros((A, A), dtype=np.float64)
        c3 = np.zeros((A, A, A), dtype=np.float64)
        for arr in seqs:
            a = np.asarray(arr, dtype=np.int32)
            if len(a) >= 1:
                c1 += np.bincount(a, minlength=A)
            if len(a) >= 2:
                c2 += np.bincount(a[:-1] * A + a[1:], minlength=A * A).reshape(A, A)
            if len(a) >= 3:
                c3 += np.bincount((a[:-2] * A + a[1:-1]) * A + a[2:], minlength=A**3).reshape(A, A, A)
        p1 = (c1 + self.alpha1) / (c1.sum() + A * self.alpha1)
        p2 = (c2 + self.lam2 * p1[None, :]) / (c2.sum(axis=-1, keepdims=True) + self.lam2)
        p3 = (c3 + self.lam3 * p2[None, :, :]) / (c3.sum(axis=-1, keepdims=True) + self.lam3)
        return self.fit_from_p3(p3)

    def fit_texts(self, texts: list[str]) -> "Order2MarkovModel":
        return self.fit_arrays([text_to_std(t) for t in texts])

    def fit_from_p3(self, P3: np.ndarray) -> "Order2MarkovModel":
        A = self.A
        P3 = np.asarray(P3, dtype=np.float64)
        assert P3.shape == (A, A, A)
        assert np.all(P3 > 0.0), "P3 must be strictly positive"
        assert np.allclose(P3.sum(axis=-1), 1.0, atol=1e-12)
        self.P3 = P3.copy()
        self.log2_P3 = np.log2(P3)

        # Build A^2 x A^2 transition matrix M[(a,b), (b,c)] = P3[a,b,c]
        S = A * A
        M = np.zeros((S, S), dtype=np.float64)
        for a in range(A):
            for b in range(A):
                M[a * A + b, b * A : (b + 1) * A] = P3[a, b, :]
        assert np.allclose(M.sum(axis=-1), 1.0, atol=1e-12)

        # Exact stationary distribution mu(a, b) via fast structured power iteration
        mu = np.full((A, A), 1.0 / S, dtype=np.float64)
        for _ in range(10000):
            # mu_next[b, c] = sum_a mu[a, b] * P3[a, b, c]
            mu_next = np.einsum("ab,abc->bc", mu, P3)
            if np.max(np.abs(mu_next - mu)) < 1e-15:
                mu = mu_next
                break
            mu = mu_next
        mu /= mu.sum()
        assert np.max(np.abs(np.einsum("ab,abc->bc", mu, P3) - mu)) < 1e-13
        pi_left = mu.sum(axis=1)
        pi_right = mu.sum(axis=0)
        assert np.max(np.abs(pi_left - pi_right)) < 1e-13
        self.mu = mu
        self.log2_mu = np.log2(mu)
        self.pi = pi_right
        self.log2_pi = np.log2(pi_right)

        # Precompute M^g until mixing_linf < mix_tol (or max_mix_gap)
        mu_flat = mu.reshape(S)
        cur = np.eye(S, dtype=np.float64)
        blks: list[np.ndarray] = [np.zeros((A, A, A, A), dtype=np.float64)]  # unused slot 0
        self.mixing_linf = []
        g_mix = 1
        for g in range(1, self.max_mix_gap + 1):
            # Fast structured multiply: cur_next[s, (b, c)] = sum_a cur[s, (a, b)] * P3[a, b, c]
            cur_3d = cur.reshape(S, A, A)
            cur = np.einsum("sab,abc->sbc", cur_3d, P3).reshape(S, S)
            err = float(np.max(np.abs(cur - mu_flat[None, :])))
            self.mixing_linf.append(err)
            # Reshape (u, x_i, v, x_j) -> transpose to (x_i, x_j, u, v)
            blk = cur.reshape(A, A, A, A).transpose(1, 3, 0, 2).copy()
            blks.append(blk)
            g_mix = g
            if err < self.mix_tol:
                break
        self.g_mix = g_mix
        self.T_blk = np.stack(blks, axis=0)  # (g_mix + 1, A, A, A, A)
        return self

    def log_prob_marginal_batch(self, vals: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Exact log2 P(X_{pos} = vals) summing over all missing letters."""
        p_sorted, v_sorted = _dedup_sort_single(pos, vals)
        B, K = v_sorted.shape
        A = self.A

        # Initial forward belief alpha[b, u] = mu[u, x_0[b]]
        alpha = self.mu[:, v_sorted[:, 0]].T.copy()  # (B, A)
        c = alpha.sum(axis=1)
        logp = np.log2(c)
        alpha /= c[:, None]

        idx_b = np.arange(B)
        for i in range(1, K):
            g = int(p_sorted[i] - p_sorted[i - 1])
            assert g >= 1
            x_prev = v_sorted[:, i - 1]
            x_cur = v_sorted[:, i]
            if g == 1:
                # Only v == x_prev is nonzero: prob = sum_u alpha[b, u] * P3[u, x_prev, x_cur]
                p_step = np.einsum("bu,ub->b", alpha, self.P3[:, x_prev, x_cur])
                logp += np.log2(p_step)
                alpha.fill(0.0)
                alpha[idx_b, x_prev] = 1.0
            elif g <= self.g_mix:
                blk = self.T_blk[g, x_prev, x_cur]  # (B, A, A)
                alpha = np.einsum("bu,buv->bv", alpha, blk)
                c = alpha.sum(axis=1)
                logp += np.log2(c)
                alpha /= c[:, None]
            else:
                # Fully mixed beyond g_mix (error < mix_tol = 1e-12): stationary limit mu[:, x_cur]
                alpha = self.mu[:, x_cur].T.copy()
                c = alpha.sum(axis=1)
                logp += np.log2(c)
                alpha /= c[:, None]
        return logp

    def log_prob_reset_batch(self, vals: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Fragment-reset baseline with IDENTICAL P3, mu, and pi."""
        p_sorted, v_sorted = _dedup_sort_single(pos, vals)
        B, K = v_sorted.shape
        out = np.zeros(B, dtype=np.float64)
        run_start = 0
        for i in range(1, K + 1):
            if i == K or p_sorted[i] != p_sorted[i - 1] + 1:
                r = i - run_start
                if r == 1:
                    out += self.log2_pi[v_sorted[:, run_start]]
                else:
                    out += self.log2_mu[v_sorted[:, run_start], v_sorted[:, run_start + 1]]
                    for j in range(run_start + 2, i):
                        out += self.log2_P3[v_sorted[:, j - 2], v_sorted[:, j - 1], v_sorted[:, j]]
                run_start = i
        return out

    def conditional_holdout_batch(
        self,
        vals_bc: np.ndarray,
        pos_bc: np.ndarray,
        vals_ene: np.ndarray,
        pos_ene: np.ndarray,
        mode: str = "marginal",
    ) -> np.ndarray:
        """Exact log2 P(O_BC U O_ENE) - log2 P(O_BC) in true key-index order."""
        m_pos, m_vals = _merge_observations(pos_bc, vals_bc, pos_ene, vals_ene)
        fn = self.log_prob_marginal_batch if mode == "marginal" else self.log_prob_reset_batch
        return fn(m_vals, m_pos) - fn(vals_bc, pos_bc)

    def key_posterior_single(
        self,
        obs_vals: np.ndarray,
        obs_pos: np.ndarray,
        query_pos: int,
    ) -> np.ndarray:
        """Exact posterior P(K_{query_pos} = k | O_obs) for k in 0..A-1."""
        p_sorted, v_sorted = _dedup_sort_single(obs_pos, obs_vals)
        v = v_sorted[0]
        hit = np.where(p_sorted == query_pos)[0]
        if len(hit) > 0:
            probs = np.zeros(self.A, dtype=np.float64)
            probs[int(v[hit[0]])] = 1.0
            return probs
        # Vectorized batch of size A for all candidate k in 0..A-1
        cand_pos = np.append(p_sorted, query_pos)
        cand_vals = np.empty((self.A, len(p_sorted) + 1), dtype=np.int32)
        cand_vals[:, :-1] = v[None, :]
        cand_vals[:, -1] = np.arange(self.A, dtype=np.int32)
        log2_joint = self.log_prob_marginal_batch(cand_vals, cand_pos)
        log2_shift = log2_joint - np.max(log2_joint)
        unnorm = np.exp2(log2_shift)
        return unnorm / unnorm.sum()


def predict_holdout_marginals(
    model: Order1MarkovModel | Order2MarkovModel,
    obs_k_bc: np.ndarray,
    pos_bc: np.ndarray,
    ct_ene: np.ndarray,
    pos_ene: np.ndarray,
    pt_ene_true: np.ndarray,
    alpha_name: str,
    cipher_mode: str,
    taus: tuple[float, ...] = (0.15, 0.25, 0.40, 0.50),
) -> dict[str, Any]:
    """Predict held-out ENE plaintext letters using ONLY BC key observations and held-out CT.

    ZERO holdout plaintext letters enter any prediction; pt_ene_true is used
    strictly AFTER predictions are formed to score log-loss, top-1, and coverage.
    """
    all_keys = np.arange(model.A, dtype=np.uint8)
    L = len(pos_ene)
    log2_probs = np.empty(L, dtype=np.float64)
    max_probs = np.empty(L, dtype=np.float64)
    top1_correct = np.empty(L, dtype=bool)
    min_dist_to_bc = np.empty(L, dtype=np.int32)

    for i in range(L):
        t = int(pos_ene[i])
        min_dist_to_bc[i] = int(np.min(np.abs(pos_bc - t)))
        # Exact key posterior conditioned ONLY on O_BC
        k_post = model.key_posterior_single(obs_k_bc, pos_bc, t)
        # Bijectively map key posterior through held-out ciphertext C_i -> plaintext posterior
        c_rep = np.full(model.A, int(ct_ene[i]), dtype=np.uint8)
        p_for_k = decrypt_signed(c_rep, all_keys, alpha_name, cipher_mode, 0)
        p_post = np.zeros(model.A, dtype=np.float64)
        p_post[p_for_k] = k_post

        pred_p = int(np.argmax(p_post))
        true_p = int(pt_ene_true[i])
        max_probs[i] = float(p_post[pred_p])
        log2_probs[i] = math.log2(max(float(p_post[true_p]), 1e-300))
        top1_correct[i] = (pred_p == true_p)

    selective: dict[str, Any] = {}
    for tau in taus:
        mask = max_probs >= tau
        n_cov = int(np.sum(mask))
        n_hit = int(np.sum(top1_correct[mask])) if n_cov > 0 else 0
        selective[f"tau_{tau:.2f}"] = {
            "tau": tau,
            "covered": n_cov,
            "total": L,
            "coverage": round(n_cov / L, 5),
            "correct": n_hit,
            "selective_accuracy": round(n_hit / n_cov, 5) if n_cov > 0 else None,
        }

    return {
        "n_letters": L,
        "mean_log2_prob": round(float(np.mean(log2_probs)), 5),
        "mean_log_loss_bits": round(float(-np.mean(log2_probs)), 5),
        "marginal_top1_hits": int(np.sum(top1_correct)),
        "marginal_top1_rate": round(float(np.mean(top1_correct)), 5),
        "min_dist_to_bc": [int(x) for x in min_dist_to_bc],
        "n_adjacent_to_bc": int(np.sum(min_dist_to_bc == 1)),
        "selective": selective,
    }
