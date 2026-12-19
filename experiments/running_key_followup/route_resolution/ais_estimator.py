#!/usr/bin/env python3
"""Independently structured Annealed Importance Sampling (AIS) with exact FFBS
plaintext-chain initialization and systematic Gibbs transitions.

Completely independent algorithmic structure from sequential variable-by-variable SMC:
  - Initializes all N variables simultaneously by exact Forward-Filtering Backward-Sampling
    (FFBS) from the tractable plaintext Markov chain P_0(X | X_clamps) with exact Z_0.
  - Smoothly anneals in the source-key Markov chain [F_K(X)]^beta over beta_0=0 < ... < beta_K=1
    using exact single-site Gibbs sweeps leaving p_beta strictly invariant.
  - Tracks unbiased Z-space estimate vs log-space mean (log-bias), empirical MCSE in bits,
    linear probability-space relative SE, ESS, and max-weight dominance (catastrophic weight guard).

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
for _sub in ("solver", "gap_model", "two_text", "sparse_routes"):
    _p = ROOT / "experiments" / "running_key_followup" / _sub
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.carter_rk_routes.routes import invert_perm

LN2 = math.log(2.0)


def exact_chain_ffbs(
    N: int,
    pi_p: np.ndarray,
    T_p: np.ndarray,
    clamps: dict[int, int],
    n_particles: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray]:
    """Exact Forward-Filtering Backward-Sampling from P_0(X | X_clamps).

    Returns:
      log2_z0: exact log2 P_0(X_clamps)
      samples: (n_particles, N) uint8 exact i.i.d. draws from P_0(X | X_clamps).
    """
    A = len(pi_p)
    alphas = np.empty((N, A), dtype=np.float64)
    scales = np.empty(N, dtype=np.float64)

    a0 = pi_p.copy()
    if 0 in clamps:
        v = a0[clamps[0]]
        a0.fill(0.0)
        a0[clamps[0]] = v
    s0 = float(a0.sum())
    scales[0] = s0
    alphas[0] = a0 / s0

    for t in range(1, N):
        at = alphas[t - 1] @ T_p
        if t in clamps:
            v = at[clamps[t]]
            at.fill(0.0)
            at[clamps[t]] = v
        st = float(at.sum())
        scales[t] = st
        alphas[t] = at / st

    log2_z0 = float(np.sum(np.log2(scales)))

    # Exact backward sampling
    samples = np.empty((n_particles, N), dtype=np.uint8)
    if (N - 1) in clamps:
        samples[:, N - 1] = clamps[N - 1]
    else:
        cdf = np.cumsum(alphas[N - 1])
        cdf[-1] = 1.0
        samples[:, N - 1] = np.searchsorted(cdf, rng.random(n_particles)).astype(np.uint8)

    T_p_T = T_p.T  # T_p_T[x_next, x_cur] = T_p[x_cur, x_next]
    for t in range(N - 2, -1, -1):
        if t in clamps:
            samples[:, t] = clamps[t]
        else:
            # P(X_t = a | X_{t+1} = b, clamps_{<=t}) proportional to alphas[t, a] * T_p[a, b]
            pot = alphas[t][None, :] * T_p_T[samples[:, t + 1]]  # (Np, A)
            z = pot.sum(axis=1)
            cdf = np.cumsum(pot, axis=1)
            u = rng.random(n_particles) * z
            chosen = (cdf < u[:, None]).sum(axis=1)
            np.clip(chosen, 0, A - 1, out=chosen)
            samples[:, t] = chosen.astype(np.uint8)

    return log2_z0, samples


def _log_key_chain_ln(
    samples: np.ndarray,
    c_at_p: np.ndarray,
    q: np.ndarray,
    log_pi_k: np.ndarray,
    log_T_k: np.ndarray,
    R_tab: np.ndarray,
) -> np.ndarray:
    """Compute ln F_K(X) for each particle in `samples` (Np, N)."""
    N = samples.shape[1]
    # Map plaintext samples to key symbols in source-key order k = 0..N-1
    p_in_k = samples[:, q]  # (Np, N)
    c_in_k = c_at_p[q]      # (N,)
    k_seq = R_tab[c_in_k[None, :], p_in_k]  # (Np, N)
    out = log_pi_k[k_seq[:, 0]].copy()
    for k in range(N - 1):
        out += log_T_k[k_seq[:, k], k_seq[:, k + 1]]
    return out


def _ais_single_run(
    ct: np.ndarray,
    c_pos: list[int],
    k_pos: list[int],
    pi_p: np.ndarray,
    T_p: np.ndarray,
    pi_k: np.ndarray,
    T_k: np.ndarray,
    R_tab: np.ndarray,
    clamps: dict[int, int],
    n_particles: int,
    n_betas: int,
    n_sweeps: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Run one AIS sweep returning (log2_Z_hat, ess, max_weight_share)."""
    N = len(ct)
    A = len(pi_p)
    q = np.array(invert_perm(k_pos), dtype=np.int32)
    c_at_p = np.array([int(ct[c_pos[p]]) for p in range(N)], dtype=np.int32)

    log_pi_p = np.log(pi_p)
    log_T_p = np.log(T_p)
    log_pi_k = np.log(pi_k)
    log_T_k = np.log(T_k)

    # Precompute per-node neighbor metadata for fast Gibbs sweeps
    free_vars = [p for p in range(N) if p not in clamps]
    # Key neighbors of plaintext node u: k_idx = k_pos[u]
    # prev key node: q[k_idx - 1] if k_idx > 0 else -1
    # next key node: q[k_idx + 1] if k_idx < N-1 else -1
    k_prev_node = [int(q[k_pos[u] - 1]) if k_pos[u] > 0 else -1 for u in range(N)]
    k_next_node = [int(q[k_pos[u] + 1]) if k_pos[u] < N - 1 else -1 for u in range(N)]
    # Precompute R_u = R_tab[c_at_p[u]] (length A) for each node u
    R_at_u = [R_tab[c_at_p[u]] for u in range(N)]

    log2_z0, samples = exact_chain_ffbs(N, pi_p, T_p, clamps, n_particles, rng)
    if not free_vars:
        fk = _log_key_chain_ln(samples[:1], c_at_p, q, log_pi_k, log_T_k, R_tab)[0]
        return log2_z0 + float(fk) / LN2, float(n_particles), 1.0 / n_particles

    # Power-law annealing schedule beta_k = (k / n_betas)^1.5
    betas = np.linspace(0.0, 1.0, n_betas + 1) ** 1.5
    betas[0] = 0.0
    betas[-1] = 1.0

    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z_inc = 0.0
    min_ess = float(n_particles)
    worst_share = 1.0 / n_particles
    ess_thresh = 0.5 * n_particles
    log_np = math.log(n_particles)
    log_fk = _log_key_chain_ln(samples, c_at_p, q, log_pi_k, log_T_k, R_tab)

    for step in range(1, n_betas + 1):
        d_beta = float(betas[step] - betas[step - 1])
        log_w += d_beta * log_fk

        # Track ESS & weight share; systematic resample whenever ESS < 0.5 * Np (Tempered SMC)
        lw_max = float(np.max(log_w))
        w_unnorm = np.exp(log_w - lw_max)
        w_sum = float(w_unnorm.sum())
        w_norm = w_unnorm / w_sum
        ess = 1.0 / float(np.sum(w_norm * w_norm))
        share = float(np.max(w_norm))
        if ess < min_ess:
            min_ess = ess
        if share > worst_share:
            worst_share = share

        if step == n_betas:
            log_z_inc += lw_max + math.log(w_sum) - log_np
            break

        if ess < ess_thresh:
            log_z_inc += lw_max + math.log(w_sum) - log_np
            cdf_p = np.cumsum(w_norm)
            cdf_p[-1] = 1.0
            u0 = rng.random() / n_particles
            positions = u0 + np.arange(n_particles, dtype=np.float64) / n_particles
            ancestors = np.searchsorted(cdf_p, positions)
            samples = samples[ancestors].copy()
            log_w.fill(0.0)

        beta = float(betas[step])
        # Systematic Gibbs sweeps leaving p_beta strictly invariant
        for _ in range(n_sweeps):
            for u in free_vars:
                # Plaintext log-potential (Np, A)
                lp = np.zeros((n_particles, A), dtype=np.float64)
                if u == 0:
                    lp += log_pi_p[None, :]
                else:
                    lp += log_T_p[samples[:, u - 1]]
                if u < N - 1:
                    lp += log_T_p[:, samples[:, u + 1]].T

                # Key log-potential scaled by beta
                lk = np.zeros((n_particles, A), dtype=np.float64)
                ku_all = R_at_u[u]  # (A,)
                kp_u = k_pos[u]
                if kp_u == 0:
                    lk += log_pi_k[ku_all][None, :]
                else:
                    vn = k_prev_node[u]
                    k_prev_val = R_at_u[vn][samples[:, vn]]  # (Np,)
                    lk += log_T_k[k_prev_val[:, None], ku_all[None, :]]
                if kp_u < N - 1:
                    wn = k_next_node[u]
                    k_next_val = R_at_u[wn][samples[:, wn]]  # (Np,)
                    lk += log_T_k[ku_all[None, :], k_next_val[:, None]]

                log_pot = lp + beta * lk
                log_pot -= np.max(log_pot, axis=1, keepdims=True)
                pot = np.exp(log_pot)
                z = pot.sum(axis=1)
                cdf = np.cumsum(pot, axis=1)
                u_draw = rng.random(n_particles) * z
                chosen = (cdf < u_draw[:, None]).sum(axis=1)
                np.clip(chosen, 0, A - 1, out=chosen)
                samples[:, u] = chosen.astype(np.uint8)

        log_fk = _log_key_chain_ln(samples, c_at_p, q, log_pi_k, log_T_k, R_tab)

    log2_z_hat = log2_z0 + log_z_inc / LN2
    return log2_z_hat, min_ess, worst_share


def ais_estimate_log2_z(
    ct: np.ndarray,
    c_pos: list[int],
    k_pos: list[int],
    pi_p: np.ndarray,
    T_p: np.ndarray,
    pi_k: np.ndarray,
    T_k: np.ndarray,
    R_tab: np.ndarray,
    clamps: dict[int, int],
    n_particles: int = 256,
    n_betas: int = 24,
    n_sweeps: int = 1,
    n_repeats: int = 4,
    seed: int = 20261207,
    mcse_max_bits: float = 1.0,
    ess_min_req: float = 25.0,
    max_share_lim: float = 0.50,
) -> dict[str, Any]:
    """Run R independent AIS repeats with full variance, log-bias, ESS, and max-weight diagnostics."""
    rng = np.random.default_rng(seed)
    ests = np.empty(n_repeats, dtype=np.float64)
    esses = np.empty(n_repeats, dtype=np.float64)
    shares = np.empty(n_repeats, dtype=np.float64)

    for r in range(n_repeats):
        z_r, e_r, s_r = _ais_single_run(
            ct, c_pos, k_pos, pi_p, T_p, pi_k, T_k, R_tab, clamps,
            n_particles, n_betas, n_sweeps, rng,
        )
        ests[r] = z_r
        esses[r] = e_r
        shares[r] = s_r

    e_max = float(np.max(ests))
    z_rel = np.exp2(ests - e_max)
    z_mean = float(np.mean(z_rel))
    log2_unbiased = e_max + math.log2(z_mean)
    mean_log2 = float(np.mean(ests))
    log_bias_gap = log2_unbiased - mean_log2
    mcse_log2 = float(np.std(ests, ddof=1) / math.sqrt(n_repeats)) if n_repeats > 1 else 0.0
    rel_se_z = float((np.std(z_rel, ddof=1) / math.sqrt(n_repeats)) / z_mean) if n_repeats > 1 else 0.0
    min_ess = float(np.min(esses))
    med_ess = float(np.median(esses))
    worst_share = float(np.max(shares))

    resolved = (mcse_log2 <= mcse_max_bits) and (min_ess >= ess_min_req) and (worst_share <= max_share_lim)
    return {
        "log2_z_unbiased": round(log2_unbiased, 5),
        "log2_z_mean": round(mean_log2, 5),
        "log_bias_gap_bits": round(log_bias_gap, 5),
        "mcse_log2_bits": round(mcse_log2, 5),
        "rel_se_z": round(rel_se_z, 5),
        "min_ess": round(min_ess, 2),
        "median_ess": round(med_ess, 2),
        "worst_max_weight_share": round(worst_share, 5),
        "resolved": bool(resolved),
        "repeats": [round(float(x), 4) for x in ests],
    }
