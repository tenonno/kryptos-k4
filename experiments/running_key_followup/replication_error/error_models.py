"""Exact lossless marginalization engines for transcription errors in full-N
External Running Key (H_RK) and Plaintext-Autokey (H_AK_L) models:

  1. Primary channel (`E1_ct_sub`): 1 unknown ciphertext substitution anywhere
     e in {0..N-1}, c_gen[e] != c_obs[e], uniform prior 1 / (N * (A - 1)).
     Known crib plaintext BC remains fixed.
  2. Secondary separately-scoped channel (`E1_ct_del`): 1 unknown ciphertext
     deletion from a generated (N+1)-char ciphertext (98 -> 97 geometry) at
     d in {0..bc_start} U {bc_start+bc_len..N} (outside BC interior, uniform
     prior 1 / |D_valid|), marginalizing the omitted ciphertext symbol c_del
     over all A letters.

Both channels are 100% lossless and verified against small-alphabet exhaustive
enumeration (and exact sum_{C_obs} P(C_obs | BC) == 1.0) in verify_error_oracle.py.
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
    _chain_affine_maps,
    exact_autokey_inference,
    exact_rk_inference,
    key_from_cp,
    log_prob_crib_block,
    logsumexp_1d,
    logsumexp_axis,
)


# ---------------------------------------------------------------------------
# 1. Primary Channel: Exact Lossless 1-CT-Substitution for H_RK
# ---------------------------------------------------------------------------

def exact_rk_1sub(
    ct_obs: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    ene_slice: slice | None = None,
    top_mass_cutoff: float = 1.0 - 1e-7,
    max_ene_components: int = 128,
) -> dict[str, Any]:
    """Exact lossless marginalization over all N*(A-1) single-CT substitutions for H_RK.

    Computes ONE uncorrupted Forward-Backward pass on ct_obs, then performs exact
    local surgery at every position e in 0..N-1 and all A-1 alternatives c' != ct_obs[e].
    """
    N = len(ct_obs)
    A = len(log_pi)
    bc_len = len(bc_vals)
    p_grid = np.arange(A, dtype=np.int64)

    k_of_p = np.empty((N, A), dtype=np.int64)
    for i in range(N):
        k_of_p[i] = key_from_cp(int(ct_obs[i]), p_grid, mode, A)

    clamped = np.zeros((N, A), dtype=np.float64)
    for idx, val in enumerate(bc_vals):
        pos = bc_start + idx
        clamped[pos, :] = -np.inf
        clamped[pos, int(val)] = 0.0

    # Uncorrupted Forward-Backward pass on ct_obs
    alpha = np.full((N, A), -np.inf, dtype=np.float64)
    alpha[0] = log_pi + log_pi[k_of_p[0]] + clamped[0]
    log_M = np.empty((N - 1, A, A), dtype=np.float64)
    for i in range(1, N):
        M_i = log_T + log_T[k_of_p[i - 1][:, None], k_of_p[i][None, :]] + clamped[i][None, :]
        log_M[i - 1] = M_i
        alpha[i] = logsumexp_axis(alpha[i - 1][:, None] + M_i, axis=0)

    beta = np.zeros((N, A), dtype=np.float64)
    for i in range(N - 2, -1, -1):
        beta[i] = logsumexp_axis(log_M[i] + beta[i + 1][None, :], axis=1)

    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)

    # Exact local surgery for every (e, c') with c' != ct_obs[e]
    log_joint_ec = np.full((N, A), -np.inf, dtype=np.float64)
    all_c = np.arange(A, dtype=np.int64)

    for e in range(N):
        c_orig = int(ct_obs[e])
        # For each c' in 0..A-1, k_e'(c', p) shape (A, A)
        k_e_all = key_from_cp(all_c[:, None], p_grid[None, :], mode, A)  # (A, A)

        # Incoming message into position e: shape (A_c, A_pe)
        if e == 0:
            inc = log_pi[None, :] + log_pi[k_e_all] + clamped[0][None, :]
        else:
            # alpha[e-1, p_{e-1}] + log_T[p_{e-1}, p_e] + log_T[k_{e-1}(p_{e-1}), k_e'(c', p_e)]
            # Combine (A_prev, A_pe) with (A_c, A_prev, A_pe)
            base_in = alpha[e - 1][:, None] + log_T  # (A_prev, A_pe)
            tk_in = log_T[k_of_p[e - 1][None, :, None], k_e_all[:, None, :]]  # (A_c, A_prev, A_pe)
            inc = logsumexp_axis(base_in[None, :, :] + tk_in, axis=1) + clamped[e][None, :]  # (A_c, A_pe)

        # Outgoing message from position e: shape (A_c, A_pe)
        if e == N - 1:
            out = np.zeros((A, A), dtype=np.float64)
        else:
            base_out = log_T + clamped[e + 1][None, :] + beta[e + 1][None, :]  # (A_pe, A_next)
            tk_out = log_T[k_e_all[:, :, None], k_of_p[e + 1][None, None, :]]  # (A_c, A_pe, A_next)
            out = logsumexp_axis(base_out[None, :, :] + tk_out, axis=2)  # (A_c, A_pe)

        # Sum over p_e -> (A_c,)
        lj = logsumexp_axis(inc + out, axis=1)
        lj[c_orig] = -np.inf  # strictly c' != ct_obs[e]
        log_joint_ec[e] = lj

    # Exact marginal likelihood over all N*(A-1) single-CT substitutions
    flat_lj = log_joint_ec.ravel()
    lse_all = logsumexp_1d(flat_lj)
    log_p_c_given_bc = lse_all - math.log(N * (A - 1)) - log_p_bc

    # Exact posterior over error location e in 0..N-1
    loc_lse = logsumexp_axis(log_joint_ec, axis=1)
    loc_post = np.exp(loc_lse - lse_all)
    loc_post /= loc_post.sum()

    # Optional blinded ENE marginals via top-mass exact components
    ene_post = None
    if ene_slice is not None:
        order = np.argsort(flat_lj)[::-1]
        weights_all = np.exp(flat_lj - lse_all)
        cum = 0.0
        ene_len = len(range(*ene_slice.indices(N)))
        ene_acc = np.zeros((ene_len, A), dtype=np.float64)
        w_sum = 0.0
        for idx_flat in order[:max_ene_components]:
            w = float(weights_all[idx_flat])
            if w <= 0.0:
                break
            e_pos = int(idx_flat // A)
            c_alt = int(idx_flat % A)
            ct_mod = ct_obs.copy()
            ct_mod[e_pos] = c_alt
            r_mod = exact_rk_inference(ct_mod, bc_start, bc_vals, mode, log_pi, log_T)
            ene_acc += w * r_mod["posterior_marginals"][ene_slice]
            w_sum += w
            cum += w
            if cum >= top_mass_cutoff:
                break
        ene_post = ene_acc / w_sum

    return {
        "log_p_c_given_bc": float(log_p_c_given_bc),
        "log_joint_sum": float(lse_all),
        "error_loc_posterior": loc_post,
        "ene_posterior": ene_post,
    }


# ---------------------------------------------------------------------------
# 2. Primary Channel: Exact Lossless 1-CT-Substitution for H_AK_L
# ---------------------------------------------------------------------------

def _autokey_eval_single_ct_fast(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    L: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    primer_prior: str,
) -> float:
    """Fast exact log_joint_c_bc for a single ct under H_AK_L (no marginals)."""
    r = exact_autokey_inference(ct, bc_start, bc_vals, mode, L, log_pi, log_T, primer_prior)
    return r["log_joint_c_bc"]


def exact_autokey_1sub(
    ct_obs: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    L: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    primer_prior: str = "english",
    ene_slice: slice | None = None,
    top_mass_cutoff: float = 1.0 - 1e-7,
    max_ene_components: int = 128,
) -> dict[str, Any]:
    """Exact lossless marginalization over all N*(A-1) single-CT substitutions for H_AK_L.

    Uses exact chain-level pruning for L <= |BC| (a single CT edit can repair at most
    1 contradicted residue chain) and exact 1D chain surgery for L > |BC|.
    """
    N = len(ct_obs)
    A = len(log_pi)
    bc_len = len(bc_vals)
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)

    # Check how many residue chains have uncorrupted BC contradictions
    sign0, offset0 = _chain_affine_maps(ct_obs, L, mode, A)
    chain_bc_seeds: dict[int, set[int]] = {}
    for idx, p_val in enumerate(bc_vals):
        pos = bc_start + idx
        r = pos % L
        s_val = int((int(sign0[pos]) * (int(p_val) - int(offset0[pos]))) % A)
        chain_bc_seeds.setdefault(r, set()).add(s_val)

    contradicted_chains = [r for r, ss in chain_bc_seeds.items() if len(ss) > 1]
    if len(contradicted_chains) > 1:
        # Impossible for ANY single CT substitution to fix >=2 independent chains!
        return {
            "feasible": False,
            "log_p_c_given_bc": -math.inf,
            "error_loc_posterior": None,
            "ene_posterior": None,
        }

    # Candidate error positions e:
    # - If 1 chain r* is contradicted, ONLY e with e % L == r* can possibly be feasible!
    # - Otherwise, all e in 0..N-1 are candidates.
    if len(contradicted_chains) == 1:
        r_star = contradicted_chains[0]
        cand_positions = [e for e in range(N) if e % L == r_star]
    else:
        cand_positions = list(range(N))

    log_joint_ec = np.full((N, A), -np.inf, dtype=np.float64)

    if L <= bc_len:
        # 0 unpinned chains! Vectorized exact evaluation over all A-1 alternatives at each candidate e.
        # Note: for a fixed e, we check which (e, c') satisfy all BC constraints (exact algebraic check).
        bc_pos_arr = np.arange(bc_start, bc_start + bc_len, dtype=np.int64)
        for e in cand_positions:
            r_e = e % L
            c_orig = int(ct_obs[e])
            # Precompute uncorrupted plaintext on all OTHER chains (if uncontradicted)
            # For chain r_e, compute exact sign/offset for each c' in 0..A-1
            ct_mod = ct_obs.copy()
            for c_alt in range(A):
                if c_alt == c_orig:
                    continue
                ct_mod[e] = c_alt
                # Quick chain-r_e BC feasibility check before full score
                # Recompute sign/offset ONLY along chain r_e!
                s_c = 1
                o_c = 0
                seed_found: int | None = None
                ok = True
                for pos in range(r_e, N, L):
                    if pos >= L:
                        cv = int(ct_mod[pos])
                        if mode == "vigenere":
                            s_c = -s_c
                            o_c = (cv - o_c) % A
                        elif mode == "beaufort":
                            o_c = (o_c - cv) % A
                        elif mode == "variant":
                            o_c = (cv + o_c) % A
                    if bc_start <= pos < bc_start + bc_len:
                        pv = int(bc_vals[pos - bc_start])
                        sv = int((s_c * (pv - o_c)) % A)
                        if seed_found is None:
                            seed_found = sv
                        elif seed_found != sv:
                            ok = False
                            break
                if ok:
                    log_joint_ec[e, c_alt] = _autokey_eval_single_ct_fast(
                        ct_mod, bc_start, bc_vals, mode, L, log_pi, log_T, primer_prior
                    )
    else:
        # L > bc_len: 0 BC contradictions possible (every chain hits BC at most once!).
        # Use exact 1D chain Forward-Backward on uncorrupted ct_obs, then exact local surgery!
        pinned_seed: dict[int, int] = {r: next(iter(ss)) for r, ss in chain_bc_seeds.items()}
        K = L - len(pinned_seed)
        u_order = [(bc_start + bc_len + j) % L for j in range(K)]
        u_idx = {r: j for j, r in enumerate(u_order)}
        s_grid = np.arange(A, dtype=np.int64)

        def build_chain_factors(ct_arr: np.ndarray, sgn: np.ndarray, off: np.ndarray, pin: dict[int, int]):
            const_lp = 0.0
            phi = np.zeros((K, A), dtype=np.float64)
            psi = np.zeros((K - 1, A, A), dtype=np.float64) if K > 1 else np.zeros((0, A, A), dtype=np.float64)

            if 0 in pin:
                const_lp += float(log_pi[(int(sgn[0]) * pin[0] + int(off[0])) % A])
            else:
                phi[u_idx[0]] += log_pi[(int(sgn[0]) * s_grid + int(off[0])) % A]

            for i in range(1, N):
                rp, rc = (i - 1) % L, i % L
                pp, pc = rp in pin, rc in pin
                if pp and pc:
                    p0 = (int(sgn[i - 1]) * pin[rp] + int(off[i - 1])) % A
                    p1 = (int(sgn[i]) * pin[rc] + int(off[i])) % A
                    const_lp += float(log_T[p0, p1])
                elif pp and not pc:
                    p0 = (int(sgn[i - 1]) * pin[rp] + int(off[i - 1])) % A
                    p1v = (int(sgn[i]) * s_grid + int(off[i])) % A
                    phi[u_idx[rc]] += log_T[p0, p1v]
                elif not pp and pc:
                    p0v = (int(sgn[i - 1]) * s_grid + int(off[i - 1])) % A
                    p1 = (int(sgn[i]) * pin[rc] + int(off[i])) % A
                    phi[u_idx[rp]] += log_T[p0v, p1]
                else:
                    jp = u_idx[rp]
                    p0v = ((int(sgn[i - 1]) * s_grid + int(off[i - 1])) % A)[:, None]
                    p1v = ((int(sgn[i]) * s_grid + int(off[i])) % A)[None, :]
                    psi[jp] += log_T[p0v, p1v]

            if primer_prior == "uniform":
                const_lp += -L * math.log(A)
            else:
                if 0 in pin:
                    const_lp += float(log_pi[int(key_from_cp(int(ct_arr[0]), pin[0], mode, A))])
                else:
                    phi[u_idx[0]] += log_pi[key_from_cp(int(ct_arr[0]), s_grid, mode, A)]
                for r in range(1, L):
                    rp, rc = r - 1, r
                    pp, pc = rp in pin, rc in pin
                    if pp and pc:
                        kp = int(key_from_cp(int(ct_arr[rp]), pin[rp], mode, A))
                        kc = int(key_from_cp(int(ct_arr[rc]), pin[rc], mode, A))
                        const_lp += float(log_T[kp, kc])
                    elif pp and not pc:
                        kp = int(key_from_cp(int(ct_arr[rp]), pin[rp], mode, A))
                        kcv = key_from_cp(int(ct_arr[rc]), s_grid, mode, A)
                        phi[u_idx[rc]] += log_T[kp, kcv]
                    elif not pp and pc:
                        kpv = key_from_cp(int(ct_arr[rp]), s_grid, mode, A)
                        kc = int(key_from_cp(int(ct_arr[rc]), pin[rc], mode, A))
                        phi[u_idx[rp]] += log_T[kpv, kc]
                    else:
                        jp = u_idx[rp]
                        kpv = key_from_cp(int(ct_arr[rp]), s_grid, mode, A)[:, None]
                        kcv = key_from_cp(int(ct_arr[rc]), s_grid, mode, A)[None, :]
                        psi[jp] += log_T[kpv, kcv]
            return const_lp, phi, psi

        const0, phi0, psi0 = build_chain_factors(ct_obs, sign0, offset0, pinned_seed)

        # Precompute uncorrupted fwd and bwd messages on 1D chain of length K
        fwd0 = np.empty((K, A), dtype=np.float64)
        fwd0[0] = phi0[0]
        for j in range(1, K):
            fwd0[j] = phi0[j] + logsumexp_axis(fwd0[j - 1][:, None] + psi0[j - 1], axis=0)
        bwd0 = np.zeros((K, A), dtype=np.float64)
        for j in range(K - 2, -1, -1):
            bwd0[j] = logsumexp_axis(psi0[j] + (phi0[j + 1] + bwd0[j + 1])[None, :], axis=1)
        log_Z0 = logsumexp_1d(fwd0[K - 1])

        # Precompute uncorrupted plaintext values on pinned chains
        pt0_pinned = {r: np.array([(int(sign0[i]) * pinned_seed[r] + int(offset0[i])) % A for i in range(r, N, L)], dtype=np.int64) for r in pinned_seed}

        # For each position e and each c' != ct_obs[e], update ONLY the factors touching chain r_e = e % L!
        for e in range(N):
            r_e = e % L
            c_orig = int(ct_obs[e])
            # Positions on chain r_e
            chain_pos = list(range(r_e, N, L))
            # Check all affected plaintext transitions (i-1, i) where i in chain_pos or i-1 in chain_pos
            # Compute delta to const_lp / phi / psi for each c_alt
            is_pin = r_e in pinned_seed
            # Determine which BC position (if any) is on chain r_e
            bc_pos_re = None
            if is_pin:
                for idx_bc in range(bc_len):
                    if (bc_start + idx_bc) % L == r_e:
                        bc_pos_re = bc_start + idx_bc
                        break

            # Precompute uncorrupted offset/sign on chain r_e
            ct_mod = ct_obs.copy()
            for c_alt in range(A):
                if c_alt == c_orig:
                    continue
                ct_mod[e] = c_alt
                # Recompute sign/offset ONLY along chain r_e
                off_new = offset0.copy()
                # sign never changes when ct changes!
                for pos in chain_pos:
                    if pos >= L:
                        cv = int(ct_mod[pos])
                        op = int(off_new[pos - L])
                        if mode == "vigenere":
                            off_new[pos] = (cv - op) % A
                        elif mode == "beaufort":
                            off_new[pos] = (op - cv) % A
                        elif mode == "variant":
                            off_new[pos] = (cv + op) % A

                if is_pin:
                    # Only pinned chain r_e changes!
                    assert bc_pos_re is not None
                    pv_bc = int(bc_vals[bc_pos_re - bc_start])
                    s_new = int((int(sign0[bc_pos_re]) * (pv_bc - int(off_new[bc_pos_re]))) % A)
                    s_old = pinned_seed[r_e]

                    d_const = 0.0
                    d_phi0 = np.zeros(A, dtype=np.float64)
                    d_phiK = np.zeros(A, dtype=np.float64)

                    # Position 0 prior if r_e == 0
                    if r_e == 0:
                        d_const += float(log_pi[s_new] - log_pi[s_old])
                    # Plaintext transitions touching chain r_e
                    for pos in chain_pos:
                        p_new = (int(sign0[pos]) * s_new + int(off_new[pos])) % A
                        p_old = (int(sign0[pos]) * s_old + int(offset0[pos])) % A
                        if p_new == p_old:
                            continue
                        # Incoming (pos-1 -> pos)
                        if pos >= 1:
                            rp = (pos - 1) % L
                            if rp in pinned_seed:
                                p_prev = (int(sign0[pos - 1]) * pinned_seed[rp] + int(offset0[pos - 1])) % A
                                d_const += float(log_T[p_prev, p_new] - log_T[p_prev, p_old])
                            else:
                                # rp must be u_{K-1}!
                                p_prev_v = (int(sign0[pos - 1]) * s_grid + int(offset0[pos - 1])) % A
                                d_phiK += log_T[p_prev_v, p_new] - log_T[p_prev_v, p_old]
                        # Outgoing (pos -> pos+1)
                        if pos + 1 < N:
                            rn = (pos + 1) % L
                            if rn in pinned_seed:
                                p_next = (int(sign0[pos + 1]) * pinned_seed[rn] + int(offset0[pos + 1])) % A
                                d_const += float(log_T[p_new, p_next] - log_T[p_old, p_next])
                            else:
                                # rn must be u_0!
                                p_next_v = (int(sign0[pos + 1]) * s_grid + int(offset0[pos + 1])) % A
                                d_phi0 += log_T[p_new, p_next_v] - log_T[p_old, p_next_v]
                    # Primer factors touching r_e (only if primer_prior == "english")
                    if primer_prior == "english":
                        k_new = int(key_from_cp(int(ct_mod[r_e]), s_new, mode, A))
                        k_old = int(key_from_cp(int(ct_obs[r_e]), s_old, mode, A))
                        if k_new != k_old:
                            if r_e == 0:
                                d_const += float(log_pi[k_new] - log_pi[k_old])
                            if r_e >= 1:
                                rp = r_e - 1
                                if rp in pinned_seed:
                                    kp = int(key_from_cp(int(ct_obs[rp]), pinned_seed[rp], mode, A))
                                    d_const += float(log_T[kp, k_new] - log_T[kp, k_old])
                                else:
                                    kp_v = key_from_cp(int(ct_obs[rp]), s_grid, mode, A)
                                    d_phiK += log_T[kp_v, k_new] - log_T[kp_v, k_old]
                            if r_e + 1 < L:
                                rn = r_e + 1
                                if rn in pinned_seed:
                                    kn = int(key_from_cp(int(ct_obs[rn]), pinned_seed[rn], mode, A))
                                    d_const += float(log_T[k_new, kn] - log_T[k_old, kn])
                                else:
                                    kn_v = key_from_cp(int(ct_obs[rn]), s_grid, mode, A)
                                    d_phi0 += log_T[k_new, kn_v] - log_T[k_old, kn_v]

                    # Combine with precomputed fwd0 / bwd0!
                    has0 = bool(np.any(d_phi0 != 0.0))
                    hasK = bool(np.any(d_phiK != 0.0))
                    if not has0 and not hasK:
                        log_Z_new = log_Z0
                    elif has0 and not hasK:
                        log_Z_new = logsumexp_1d(phi0[0] + d_phi0 + bwd0[0])
                    elif hasK and not has0:
                        log_Z_new = logsumexp_1d(fwd0[K - 1] + d_phiK)
                    else:
                        # Only possible if K == 1 (u_0 == u_{K-1})!
                        assert K == 1
                        log_Z_new = logsumexp_1d(phi0[0] + d_phi0 + d_phiK)
                    log_joint_ec[e, c_alt] = const0 + d_const + log_Z_new
                else:
                    # Unpinned chain j = u_idx[r_e]! Only phi[j], psi[j-1], psi[j] change!
                    j = u_idx[r_e]
                    d_phi = np.zeros(A, dtype=np.float64)
                    d_psi_l = np.zeros((A, A), dtype=np.float64) if j > 0 else None
                    d_psi_r = np.zeros((A, A), dtype=np.float64) if j < K - 1 else None

                    if r_e == 0:
                        p_new_0 = (int(sign0[0]) * s_grid + int(off_new[0])) % A
                        p_old_0 = (int(sign0[0]) * s_grid + int(offset0[0])) % A
                        if not np.array_equal(p_new_0, p_old_0):
                            d_phi += log_pi[p_new_0] - log_pi[p_old_0]

                    for pos in chain_pos:
                        p_new_v = (int(sign0[pos]) * s_grid + int(off_new[pos])) % A
                        p_old_v = (int(sign0[pos]) * s_grid + int(offset0[pos])) % A
                        if np.array_equal(p_new_v, p_old_v):
                            continue
                        if pos >= 1:
                            rp = (pos - 1) % L
                            if rp in pinned_seed:
                                p_prev = (int(sign0[pos - 1]) * pinned_seed[rp] + int(offset0[pos - 1])) % A
                                d_phi += log_T[p_prev, p_new_v] - log_T[p_prev, p_old_v]
                            else:
                                assert d_psi_l is not None
                                p_prev_v = ((int(sign0[pos - 1]) * s_grid + int(offset0[pos - 1])) % A)[:, None]
                                d_psi_l += log_T[p_prev_v, p_new_v[None, :]] - log_T[p_prev_v, p_old_v[None, :]]
                        if pos + 1 < N:
                            rn = (pos + 1) % L
                            if rn in pinned_seed:
                                p_next = (int(sign0[pos + 1]) * pinned_seed[rn] + int(offset0[pos + 1])) % A
                                d_phi += log_T[p_new_v, p_next] - log_T[p_old_v, p_next]
                            else:
                                assert d_psi_r is not None
                                p_next_v = ((int(sign0[pos + 1]) * s_grid + int(offset0[pos + 1])) % A)[None, :]
                                d_psi_r += log_T[p_new_v[:, None], p_next_v] - log_T[p_old_v[:, None], p_next_v]

                    if primer_prior == "english":
                        k_new_v = key_from_cp(int(ct_mod[r_e]), s_grid, mode, A)
                        k_old_v = key_from_cp(int(ct_obs[r_e]), s_grid, mode, A)
                        if not np.array_equal(k_new_v, k_old_v):
                            if r_e == 0:
                                d_phi += log_pi[k_new_v] - log_pi[k_old_v]
                            if r_e >= 1:
                                rp = r_e - 1
                                if rp in pinned_seed:
                                    kp = int(key_from_cp(int(ct_obs[rp]), pinned_seed[rp], mode, A))
                                    d_phi += log_T[kp, k_new_v] - log_T[kp, k_old_v]
                                else:
                                    assert d_psi_l is not None
                                    kp_v = key_from_cp(int(ct_obs[rp]), s_grid, mode, A)[:, None]
                                    d_psi_l += log_T[kp_v, k_new_v[None, :]] - log_T[kp_v, k_old_v[None, :]]
                            if r_e + 1 < L:
                                rn = r_e + 1
                                if rn in pinned_seed:
                                    kn = int(key_from_cp(int(ct_obs[rn]), pinned_seed[rn], mode, A))
                                    d_phi += log_T[k_new_v, kn] - log_T[k_old_v, kn]
                                else:
                                    assert d_psi_r is not None
                                    kn_v = key_from_cp(int(ct_obs[rn]), s_grid, mode, A)[None, :]
                                    d_psi_r += log_T[k_new_v[:, None], kn_v] - log_T[k_old_v[:, None], kn_v]

                    # Compute exact log_Z_new from fwd0[j-1] and bwd0[j+1]
                    left_msg = (
                        logsumexp_axis(fwd0[j - 1][:, None] + (psi0[j - 1] + d_psi_l), axis=0)
                        if j > 0 else np.zeros(A, dtype=np.float64)
                    )
                    right_msg = (
                        logsumexp_axis((psi0[j] + d_psi_r) + (phi0[j + 1] + bwd0[j + 1])[None, :], axis=1)
                        if j < K - 1 else np.zeros(A, dtype=np.float64)
                    )
                    log_Z_new = logsumexp_1d(left_msg + phi0[j] + d_phi + right_msg)
                    log_joint_ec[e, c_alt] = const0 + log_Z_new

    flat_lj = log_joint_ec.ravel()
    lse_all = logsumexp_1d(flat_lj)
    if not math.isfinite(lse_all):
        return {"feasible": False, "log_p_c_given_bc": -math.inf, "error_loc_posterior": None, "ene_posterior": None}

    log_p_c_given_bc = lse_all - math.log(N * (A - 1)) - log_p_bc
    loc_lse = logsumexp_axis(log_joint_ec, axis=1)
    loc_post = np.exp(loc_lse - lse_all)
    loc_post /= loc_post.sum()

    ene_post = None
    if ene_slice is not None:
        order = np.argsort(flat_lj)[::-1]
        weights_all = np.exp(flat_lj - lse_all)
        cum = 0.0
        ene_len = len(range(*ene_slice.indices(N)))
        ene_acc = np.zeros((ene_len, A), dtype=np.float64)
        w_sum = 0.0
        for idx_flat in order[:max_ene_components]:
            w = float(weights_all[idx_flat])
            if w <= 0.0:
                break
            e_pos = int(idx_flat // A)
            c_alt = int(idx_flat % A)
            ct_mod = ct_obs.copy()
            ct_mod[e_pos] = c_alt
            r_mod = exact_autokey_inference(ct_mod, bc_start, bc_vals, mode, L, log_pi, log_T, primer_prior)
            ene_acc += w * r_mod["posterior_marginals"][ene_slice]
            w_sum += w
            cum += w
            if cum >= top_mass_cutoff:
                break
        ene_post = ene_acc / w_sum

    return {
        "feasible": True,
        "log_p_c_given_bc": float(log_p_c_given_bc),
        "log_joint_sum": float(lse_all),
        "error_loc_posterior": loc_post,
        "ene_posterior": ene_post,
    }


# ---------------------------------------------------------------------------
# 3. Secondary Separately-Scoped Channel: 1-CT-Deletion (N+1 -> N, e.g. 98 -> 97)
# ---------------------------------------------------------------------------

def valid_deletion_positions(N_obs: int, bc_start: int, bc_len: int) -> list[int]:
    """Deletion indices d in 0..N_obs where BC remains an intact contiguous block
    in the generated (N_obs+1)-char text: d <= bc_start OR d >= bc_start + bc_len.
    """
    return list(range(0, bc_start + 1)) + list(range(bc_start + bc_len, N_obs + 1))


def exact_rk_1del(
    ct_obs: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    log_pi: np.ndarray,
    log_T: np.ndarray,
) -> dict[str, Any]:
    """Exact marginalization over 1 ciphertext deletion d in D_valid and omitted
    ciphertext letter c_del in 0..A-1 for H_RK (98 -> 97 geometry).

    Note: Summing P(C_gen = insert(ct_obs, d, c_del) | BC(d)) over all c_del in 0..A-1
    is equivalent to running a single exact HMM of length N+1 where K_d is unobserved
    (marginalized over all A key letters at position d)!
    """
    N_obs = len(ct_obs)
    N_gen = N_obs + 1
    A = len(log_pi)
    bc_len = len(bc_vals)
    d_list = valid_deletion_positions(N_obs, bc_start, bc_len)
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)
    p_grid = np.arange(A, dtype=np.int64)

    # Precompute 2-step key transition log_T2 = log(T @ T) for skipping unobserved K_d!
    T = np.exp(log_T)
    log_T2 = np.log(T @ T)

    log_joint_d = np.empty(len(d_list), dtype=np.float64)
    for di, d in enumerate(d_list):
        bc_s_gen = bc_start + 1 if d <= bc_start else bc_start
        clamped = np.zeros((N_gen, A), dtype=np.float64)
        for idx, val in enumerate(bc_vals):
            pos = bc_s_gen + idx
            clamped[pos, :] = -np.inf
            clamped[pos, int(val)] = 0.0

        # Build observed-key map for i != d
        k_of_p = [None] * N_gen
        for i in range(N_gen):
            if i < d:
                k_of_p[i] = key_from_cp(int(ct_obs[i]), p_grid, mode, A)
            elif i > d:
                k_of_p[i] = key_from_cp(int(ct_obs[i - 1]), p_grid, mode, A)

        # Exact forward pass marginalizing K_d over all A letters:
        # - If d == 0: K_0 is marginalized out => K_1 has stationary marginal pi(K_1)!
        # - If d == N_gen - 1: K_{N-1} is marginalized out => sum_{k} T[k_{N-2}, k] = 1 (factor 0)!
        # - If 0 < d < N_gen - 1: factor from (d-1 -> d+1) on K is T^2[k_{d-1}, k_{d+1}]!
        # Wait: when 0 < d < N_gen - 1, K_{d-1} depends on P_{d-1} and K_{d+1} depends on P_{d+1},
        # which skips P_d! So summing over P_d first gives T_P^2? NO, P_d might be clamped!
        # Simplest 100% exact way: at step d -> d+1, keep state (p_{d-1}, p_d) or just sum
        # over c_del in 0..A-1? Wait: summing over c_del for a fixed d in vectorized (A_c, A_p)
        # is just 1 step at d! Even simpler: keep alpha_skip[p_{d-1}, p_d] ONLY across step d!
        alpha = np.full((N_gen, A), -np.inf, dtype=np.float64)
        if d == 0:
            alpha[0] = log_pi + clamped[0]  # sum_{k_0} pi[k_0] = 1
        else:
            alpha[0] = log_pi + log_pi[k_of_p[0]] + clamped[0]

        for i in range(1, N_gen):
            if i == d:
                # Transition (d-1 -> d): only plaintext transition log_T[p_{d-1}, p_d] + clamped[d];
                # key transition deferred to i == d+1 (or sums to 1 if d == N_gen-1)
                if d == N_gen - 1:
                    M_i = log_T + clamped[d][None, :]
                    alpha[d] = logsumexp_axis(alpha[d - 1][:, None] + M_i, axis=0)
                else:
                    # Keep joint (p_{d-1}, p_d) across the single skipped key position d!
                    joint_dm1_d = alpha[d - 1][:, None] + log_T + clamped[d][None, :]  # (A_{d-1}, A_d)
            elif i == d + 1:
                if d == 0:
                    # K_1 has stationary marginal log_pi[k_1]
                    M_i = log_T + log_pi[k_of_p[1]][None, :] + clamped[1][None, :]
                    alpha[1] = logsumexp_axis(alpha[0][:, None] + M_i, axis=0)
                else:
                    # Sum over (p_{d-1}, p_d): joint_dm1_d[p_{d-1}, p_d] + log_T[p_d, p_{d+1}] + log_T2[k_{d-1}, k_{d+1}]
                    # First contract p_d: tmp[p_{d-1}, p_{d+1}] = logsumexp_{p_d} (joint_dm1_d[p_{d-1}, p_d] + log_T[p_d, p_{d+1}])
                    tmp = logsumexp_axis(joint_dm1_d[:, :, None] + log_T[None, :, :], axis=1)  # (A_{d-1}, A_{d+1})
                    tk2 = log_T2[k_of_p[d - 1][:, None], k_of_p[d + 1][None, :]]
                    alpha[d + 1] = logsumexp_axis(tmp + tk2, axis=0) + clamped[d + 1]
            else:
                M_i = log_T + log_T[k_of_p[i - 1][:, None], k_of_p[i][None, :]] + clamped[i][None, :]
                alpha[i] = logsumexp_axis(alpha[i - 1][:, None] + M_i, axis=0)

        log_joint_d[di] = logsumexp_1d(alpha[N_gen - 1])

    lse_all = logsumexp_1d(log_joint_d)
    log_p_c_given_bc = lse_all - math.log(len(d_list)) - log_p_bc
    loc_post = np.exp(log_joint_d - lse_all)
    loc_post /= loc_post.sum()
    return {
        "log_p_c_given_bc": float(log_p_c_given_bc),
        "valid_d_positions": d_list,
        "del_loc_posterior": loc_post,
    }


def exact_autokey_1del(
    ct_obs: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    L: int,
    log_pi: np.ndarray,
    log_T: np.ndarray,
    primer_prior: str = "english",
) -> dict[str, Any]:
    """Exact marginalization over 1 ciphertext deletion d in D_valid and omitted
    ciphertext letter c_del in 0..A-1 for H_AK_L (98 -> 97 geometry).
    """
    N_obs = len(ct_obs)
    A = len(log_pi)
    bc_len = len(bc_vals)
    d_list = valid_deletion_positions(N_obs, bc_start, bc_len)
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi, log_T)

    log_joint_d = np.full(len(d_list), -np.inf, dtype=np.float64)
    for di, d in enumerate(d_list):
        bc_s_gen = bc_start + 1 if d <= bc_start else bc_start
        ct_gen = np.empty(N_obs + 1, dtype=np.int64)
        ct_gen[:d] = ct_obs[:d]
        ct_gen[d + 1 :] = ct_obs[d:]
        ljs = np.full(A, -np.inf, dtype=np.float64)
        for c_del in range(A):
            ct_gen[d] = c_del
            r = exact_autokey_inference(ct_gen, bc_s_gen, bc_vals, mode, L, log_pi, log_T, primer_prior)
            if r["feasible"]:
                ljs[c_del] = r["log_joint_c_bc"]
        log_joint_d[di] = logsumexp_1d(ljs)

    lse_all = logsumexp_1d(log_joint_d)
    if not math.isfinite(lse_all):
        return {"feasible": False, "log_p_c_given_bc": -math.inf, "valid_d_positions": d_list, "del_loc_posterior": None}
    log_p_c_given_bc = lse_all - math.log(len(d_list)) - log_p_bc
    loc_post = np.exp(log_joint_d - lse_all)
    loc_post /= loc_post.sum()
    return {
        "feasible": True,
        "log_p_c_given_bc": float(log_p_c_given_bc),
        "valid_d_positions": d_list,
        "del_loc_posterior": loc_post,
    }
