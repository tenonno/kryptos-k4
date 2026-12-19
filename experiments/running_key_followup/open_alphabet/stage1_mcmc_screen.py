#!/usr/bin/env python3
"""Stage 1: Exact 5-Letter Reversible MCMC Oracle, Proposal Ablation, & Blinded Power Screen.

Uses the exact 26-state Full-97 Two-Text Order-1 HMM (batched across B=16 parallel-tempered
chains) to test whether an unlisted keyword-generated alphabet can be recovered from C + BC
alone (before ENE scoring). Strictly simulation-only (zero K4 peeking!) before the decision gate.

Strictly <= 2 compute threads. Writes stage1_mcmc_results.json under open_alphabet/.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import make_keyed_alphabet, vigenere_encrypt
from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
)
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    DICT_PATH,
    MODE_NAMES,
    SCULPTURE_KEYWORDS,
    build_dedup_catalog,
    canon_alphabet,
    encrypt_keyed_tableau,
    train_disjoint_english_trigram,
)
from experiments.running_key_followup.alphabet_generalization.route1_distance_bins import wilson_ci_95
from experiments.running_key_followup.alphabet_generalization.route2_prefix_prior import (
    train_english_prefix_prior,
)
from experiments.running_key_followup.table_neighborhood.stage2_full97_hmm_rerank import (
    BC_CRIB_DICT,
    ENE_POS_LIST,
    ENE_PT_U8,
    exact_twotext_hmm_forward_backward,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "stage1_mcmc_results.json"


# ---------------------------------------------------------------------------
# 1. Exact Prefix-Space Prior & Reversible Proposal Kernel
# ---------------------------------------------------------------------------

def prefix_to_canon_arrays(pref: list[int], A: int = 26) -> tuple[np.ndarray, np.ndarray]:
    """Convert distinct-letter prefix `pref` -> canonical (pos_map, inv_map) with 0 ('A') at index 0."""
    used = np.zeros(A, dtype=bool)
    for x in pref:
        used[x] = True
    rest = [i for i in range(A) if not used[i]]
    seq = np.array(pref + rest, dtype=np.uint8)
    ia = int(np.flatnonzero(seq == 0)[0])
    inv_map = np.roll(seq, -ia)
    pos_map = np.empty(A, dtype=np.uint8)
    pos_map[inv_map] = np.arange(A, dtype=np.uint8)
    return pos_map, inv_map


def log_prefix_prior(pref: list[int], q_letter: np.ndarray, p_len: dict[int, float]) -> float:
    L = len(pref)
    lp = math.log(p_len[L])
    rem = 1.0
    for sym in pref:
        qs = float(q_letter[sym])
        lp += math.log(qs / rem)
        rem -= qs
    return lp


def propose_prefix_move(
    pref: list[int],
    mode_idx: int,
    delta: int,
    A: int,
    max_len: int,
    q_letter: np.ndarray,
    freq_informed: bool,
    rng: random.Random,
) -> tuple[list[int], int, int, float]:
    """Propose a reversible move on (pref, mode_idx, delta) and return (new_pref, new_m, new_d, log_hastings)."""
    L = len(pref)
    u = rng.random()

    # Move 1: Prefix adjacent swap (prob 0.20)
    if u < 0.20:
        if L < 2:
            return pref[:], mode_idx, delta, 0.0
        i = rng.randrange(L - 1)
        npref = pref[:]
        npref[i], npref[i + 1] = npref[i + 1], npref[i]
        return npref, mode_idx, delta, 0.0

    # Move 2: Prefix arbitrary swap (prob 0.20)
    if u < 0.40:
        if L < 2:
            return pref[:], mode_idx, delta, 0.0
        i, j = rng.sample(range(L), 2)
        npref = pref[:]
        npref[i], npref[j] = npref[j], npref[i]
        return npref, mode_idx, delta, 0.0

    # Move 3: Prefix letter replace (prob 0.20)
    if u < 0.60:
        if L == 0:
            return pref[:], mode_idx, delta, 0.0
        used = set(pref)
        unused = [c for c in range(A) if c not in used]
        i = rng.randrange(L)
        old_c = pref[i]
        if not freq_informed:
            new_c = rng.choice(unused)
            return pref[:i] + [new_c] + pref[i + 1 :], mode_idx, delta, 0.0
        else:
            w_fwd = np.array([q_letter[c] for c in unused], dtype=np.float64)
            s_fwd = float(w_fwd.sum())
            p_fwd = w_fwd / s_fwd
            idx_c = int(rng.choices(range(len(unused)), weights=p_fwd, k=1)[0])
            new_c = unused[idx_c]
            q_fwd = float(p_fwd[idx_c])
            # Reverse replaces new_c with old_c from (unused \ {new_c}) U {old_c}
            s_rev = s_fwd - float(q_letter[new_c]) + float(q_letter[old_c])
            q_rev = float(q_letter[old_c]) / s_rev
            return pref[:i] + [new_c] + pref[i + 1 :], mode_idx, delta, math.log(q_rev / q_fwd)

    # Move 4: Reversible birth/death insert/delete (prob 0.20)
    if u < 0.80:
        # Decide insert vs delete with exact boundary factors
        if L == 0:
            do_ins = True
            p_dir_fwd = 1.0
            p_dir_rev = 0.5 if max_len > 1 else 1.0
        elif L == max_len:
            do_ins = False
            p_dir_fwd = 1.0
            p_dir_rev = 0.5 if max_len > 1 else 1.0
        else:
            do_ins = (rng.random() < 0.5)
            p_dir_fwd = 0.5
            if do_ins:
                p_dir_rev = 1.0 if (L + 1 == max_len) else 0.5
            else:
                p_dir_rev = 1.0 if (L - 1 == 0) else 0.5

        if do_ins:
            used = set(pref)
            unused = [c for c in range(A) if c not in used]
            pos = rng.randrange(L + 1)
            if not freq_informed:
                new_c = rng.choice(unused)
                q_c = 1.0 / len(unused)
            else:
                w_u = np.array([q_letter[c] for c in unused], dtype=np.float64)
                p_u = w_u / float(w_u.sum())
                idx_c = int(rng.choices(range(len(unused)), weights=p_u, k=1)[0])
                new_c = unused[idx_c]
                q_c = float(p_u[idx_c])
            npref = pref[:pos] + [new_c] + pref[pos:]
            # q_fwd = p_dir_fwd * (1/(L+1)) * q_c ; q_rev = p_dir_rev * (1/(L+1))
            log_hr = math.log(p_dir_rev / (p_dir_fwd * q_c))
            return npref, mode_idx, delta, log_hr
        else:
            pos = rng.randrange(L)
            old_c = pref[pos]
            npref = pref[:pos] + pref[pos + 1 :]
            used_after = set(npref)
            unused_after = [c for c in range(A) if c not in used_after]
            if not freq_informed:
                q_c_rev = 1.0 / len(unused_after)
            else:
                w_u = np.array([q_letter[c] for c in unused_after], dtype=np.float64)
                q_c_rev = float(q_letter[old_c]) / float(w_u.sum())
            # q_fwd = p_dir_fwd * (1/L) ; q_rev = p_dir_rev * (1/L) * q_c_rev
            log_hr = math.log((p_dir_rev * q_c_rev) / p_dir_fwd)
            return npref, mode_idx, delta, log_hr

    # Move 5: Indicator delta or mode move (prob 0.20)
    if rng.random() < 0.75:
        nd = rng.randrange(A)
        return pref[:], mode_idx, nd, 0.0
    else:
        nm = rng.randrange(3)
        return pref[:], nm, delta, 0.0


# ---------------------------------------------------------------------------
# 2. Exact 5-Letter Reversible MCMC Oracle Verification
# ---------------------------------------------------------------------------

def verify_5letter_mcmc_oracle() -> dict[str, Any]:
    """Verify exact detailed balance of our reversible prefix-space MCMC kernel
    against brute-force enumeration on A=5, max_len=3 (all 1 + 5 + 20 + 60 = 86 prefixes).
    """
    A = 5
    max_len = 3
    q5 = np.array([0.30, 0.25, 0.20, 0.15, 0.10], dtype=np.float64)
    p_len5 = {0: 0.10, 1: 0.20, 2: 0.30, 3: 0.40}

    # Assign a deterministic likelihood L(canon_table) depending only on canonical table
    exact_table_unnorm: dict[tuple[int, ...], float] = {}
    for L in range(max_len + 1):
        for pref in itertools.permutations(range(A), L):
            _, inv = prefix_to_canon_arrays(list(pref), A)
            key = tuple(int(x) for x in inv)
            pr = math.exp(log_prefix_prior(list(pref), q5, p_len5))
            # Synthetic positive likelihood function of canonical table
            lik = math.exp(-0.5 * sum((idx + 1) * (val == 1) for idx, val in enumerate(key)))
            exact_table_unnorm[key] = exact_table_unnorm.get(key, 0.0) + pr * lik
    z = sum(exact_table_unnorm.values())
    exact_post = {k: v / z for k, v in exact_table_unnorm.items()}

    # Run 40,000 steps of our reversible MH kernel (with freq_informed=True to test non-trivial HR!)
    rng = random.Random(20261207)
    pref: list[int] = [1, 2]
    m_idx, delta = 0, 0
    _, inv = prefix_to_canon_arrays(pref, A)
    cur_key = tuple(int(x) for x in inv)
    cur_lp = log_prefix_prior(pref, q5, p_len5) - 0.5 * sum((idx + 1) * (val == 1) for idx, val in enumerate(cur_key))

    counts: dict[tuple[int, ...], int] = {}
    n_steps = 40000
    burn = 4000
    for step in range(n_steps):
        npref, nm, nd, log_hr = propose_prefix_move(pref, m_idx, delta, A, max_len, q5, True, rng)
        _, ninv = prefix_to_canon_arrays(npref, A)
        nkey = tuple(int(x) for x in ninv)
        nlp = log_prefix_prior(npref, q5, p_len5) - 0.5 * sum((idx + 1) * (val == 1) for idx, val in enumerate(nkey))
        log_acc = (nlp - cur_lp) + log_hr
        if log_acc >= 0.0 or rng.random() < math.exp(log_acc):
            pref, m_idx, delta, cur_key, cur_lp = npref, nm, nd, nkey, nlp
        if step >= burn:
            counts[cur_key] = counts.get(cur_key, 0) + 1

    tot_s = n_steps - burn
    tvd = 0.5 * sum(abs(counts.get(k, 0) / tot_s - exact_post[k]) for k in exact_post)
    assert tvd < 0.025, f"5-letter MCMC TVD too high: {tvd}"
    return {
        "alphabet_size": A,
        "unique_canon_tables": len(exact_post),
        "mcmc_steps": n_steps,
        "tvd_vs_exact_bruteforce": round(tvd, 5),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# 3. Batched 26-State Full-97 Forward HMM (B Parallel Chains)
# ---------------------------------------------------------------------------

def batched_full97_forward_hmm(
    ct_u8: np.ndarray,       # (97,) uint8
    pos_batch: np.ndarray,   # (B, 26) uint8
    inv_batch: np.ndarray,   # (B, 26) uint8
    modes_b: np.ndarray,     # (B,) int32
    deltas_b: np.ndarray,    # (B,) int32
    p1: np.ndarray,          # (26,) float64
    p2: np.ndarray,          # (26, 26) float64
    crib_dict: dict[int, int],
) -> np.ndarray:
    """Compute exact log P(C_0..96, crib_dict | h_b) for B hypotheses simultaneously."""
    B = pos_batch.shape[0]
    N = len(ct_u8)
    all_p = np.arange(26, dtype=np.int16)
    row_b = np.arange(B, dtype=np.int32)[:, None, None]

    c_ranks = pos_batch[:, ct_u8].astype(np.int16)       # (B, 97)
    p_ranks = pos_batch[:, all_p].astype(np.int16)       # (B, 26)
    d_b = deltas_b[:, None, None].astype(np.int16)       # (B, 1, 1)

    k_ranks = np.empty((B, N, 26), dtype=np.int16)
    m0 = (modes_b == 0)
    m1 = (modes_b == 1)
    m2 = (modes_b == 2)
    if np.any(m0):
        k_ranks[m0] = (c_ranks[m0, :, None] - p_ranks[m0, None, :] - d_b[m0]) % 26
    if np.any(m1):
        k_ranks[m1] = (c_ranks[m1, :, None] + p_ranks[m1, None, :] - d_b[m1]) % 26
    if np.any(m2):
        k_ranks[m2] = (p_ranks[m2, None, :] - c_ranks[m2, :, None] + d_b[m2]) % 26

    k_az = inv_batch[row_b, k_ranks]  # (B, 97, 26)

    alpha = p1[None, :] * p1[k_az[:, 0, :]]  # (B, 26)
    if 0 in crib_dict:
        v = alpha[:, crib_dict[0]].copy()
        alpha[:] = 0.0
        alpha[:, crib_dict[0]] = v
    s = np.maximum(alpha.sum(axis=1), 1e-300)
    alpha /= s[:, None]
    log_marg = np.log(s)

    for t in range(1, N):
        T_t = p2[None, :, :] * p2[k_az[:, t - 1, :, None], k_az[:, t, None, :]]  # (B, 26, 26)
        alpha = np.einsum("bi,bij->bj", alpha, T_t)
        if t in crib_dict:
            v = alpha[:, crib_dict[t]].copy()
            alpha[:] = 0.0
            alpha[:, crib_dict[t]] = v
        s = np.maximum(alpha.sum(axis=1), 1e-300)
        alpha /= s[:, None]
        log_marg += np.log(s)

    return log_marg


def run_pt_mcmc_full97(
    ct: str,
    p1: np.ndarray,
    p2: np.ndarray,
    q_letter: np.ndarray,
    p_len: dict[int, float],
    *,
    n_chains: int = 16,
    n_steps: int = 300,
    freq_informed: bool = True,
    delayed_acceptance: bool = False,
    seed: int = 42,
    true_inv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run B=16 parallel-tempered reversible MCMC chains targeting exact Full-97 Two-Text HMM
    conditioned on C_0..96 and BERLINCLOCK (63..73). Leaves ENE completely untouched!
    """
    rng = random.Random(seed)
    ct_u8 = np.frombuffer(ct.encode("ascii"), dtype=np.uint8) - 65

    # Geometric inverse-temperature ladder: 4 cold chains at beta=1.0, 12 tempered chains down to 0.15
    betas = np.array(
        [1.0, 1.0, 1.0, 1.0] + list(np.geomspace(0.85, 0.15, n_chains - 4)),
        dtype=np.float64,
    )
    max_len = max(p_len.keys())

    # Initialize chains independently from prior
    lens_list = sorted(p_len.keys())
    len_w = [p_len[x] for x in lens_list]
    prefs: list[list[int]] = []
    modes = np.zeros(n_chains, dtype=np.int32)
    deltas = np.zeros(n_chains, dtype=np.int32)
    pos_b = np.empty((n_chains, 26), dtype=np.uint8)
    inv_b = np.empty((n_chains, 26), dtype=np.uint8)
    cur_lprior = np.empty(n_chains, dtype=np.float64)

    for b in range(n_chains):
        L = int(rng.choices(lens_list, weights=len_w, k=1)[0])
        # Draw L distinct letters weighted by q_letter
        rem = list(range(26))
        pr = []
        for _ in range(L):
            w = [float(q_letter[c]) for c in rem]
            ch = rng.choices(rem, weights=w, k=1)[0]
            pr.append(ch)
            rem.remove(ch)
        prefs.append(pr)
        modes[b] = rng.randrange(3)
        deltas[b] = rng.randrange(26)
        pos_b[b], inv_b[b] = prefix_to_canon_arrays(pr, 26)
        cur_lprior[b] = log_prefix_prior(pr, q_letter, p_len)

    cur_ll = batched_full97_forward_hmm(ct_u8, pos_b, inv_b, modes, deltas, p1, p2, BC_CRIB_DICT)
    # Also track fast BC-only unigram/bigram surrogate if delayed_acceptance
    lp1 = np.log(p1)
    lp2 = np.log(p2)
    bc_ct_u8 = ct_u8[BC_START : BC_START + 11]
    bc_pt_u8 = np.array([ord(c) - 65 for c in BC_WORD], dtype=np.uint8)

    def _fast_bc_ll(pb: np.ndarray, ib: np.ndarray, mb: np.ndarray, db: np.ndarray) -> np.ndarray:
        B_ = pb.shape[0]
        rb = np.arange(B_, dtype=np.int32)[:, None]
        cr = pb[:, bc_ct_u8].astype(np.int16)
        pr_ = pb[:, bc_pt_u8].astype(np.int16)
        d_ = db[:, None].astype(np.int16)
        kr = np.where(mb[:, None] == 0, (cr - pr_ - d_) % 26, np.where(mb[:, None] == 1, (cr + pr_ - d_) % 26, (pr_ - cr + d_) % 26))
        kaz = ib[rb, kr]
        tot = lp1[kaz[:, 0]]
        for j in range(1, 11):
            tot = tot + lp2[kaz[:, j - 1], kaz[:, j]]
        return tot

    cur_fast = _fast_bc_ll(pos_b, inv_b, modes, deltas) if delayed_acceptance else None

    best_ll = float(cur_ll.max())
    best_idx = int(np.argmax(cur_ll))
    best_state = (pos_b[best_idx].copy(), inv_b[best_idx].copy(), int(modes[best_idx]), int(deltas[best_idx]))

    accepted = 0
    total_props = 0
    hmm_evals = n_chains
    cold_samples: list[tuple[np.ndarray, np.ndarray, int, int, float]] = []
    unique_cold_tables: set[bytes] = set()
    burn = n_steps // 3

    for step in range(n_steps):
        prop_prefs: list[list[int]] = []
        prop_modes = np.empty(n_chains, dtype=np.int32)
        prop_deltas = np.empty(n_chains, dtype=np.int32)
        prop_pos = np.empty((n_chains, 26), dtype=np.uint8)
        prop_inv = np.empty((n_chains, 26), dtype=np.uint8)
        prop_lprior = np.empty(n_chains, dtype=np.float64)
        prop_lhr = np.empty(n_chains, dtype=np.float64)

        for b in range(n_chains):
            npref, nm, nd, lhr = propose_prefix_move(
                prefs[b], int(modes[b]), int(deltas[b]), 26, max_len, q_letter, freq_informed, rng
            )
            prop_prefs.append(npref)
            prop_modes[b] = nm
            prop_deltas[b] = nd
            prop_pos[b], prop_inv[b] = prefix_to_canon_arrays(npref, 26)
            prop_lprior[b] = log_prefix_prior(npref, q_letter, p_len)
            prop_lhr[b] = lhr

        if not delayed_acceptance:
            prop_ll = batched_full97_forward_hmm(ct_u8, prop_pos, prop_inv, prop_modes, prop_deltas, p1, p2, BC_CRIB_DICT)
            hmm_evals += n_chains
            for b in range(n_chains):
                total_props += 1
                log_acc = betas[b] * (prop_ll[b] - cur_ll[b]) + (prop_lprior[b] - cur_lprior[b]) + prop_lhr[b]
                if log_acc >= 0.0 or rng.random() < math.exp(log_acc):
                    prefs[b] = prop_prefs[b]
                    modes[b] = prop_modes[b]
                    deltas[b] = prop_deltas[b]
                    pos_b[b] = prop_pos[b]
                    inv_b[b] = prop_inv[b]
                    cur_lprior[b] = prop_lprior[b]
                    cur_ll[b] = prop_ll[b]
                    accepted += 1
                    if cur_ll[b] > best_ll:
                        best_ll = float(cur_ll[b])
                        best_state = (pos_b[b].copy(), inv_b[b].copy(), int(modes[b]), int(deltas[b]))
        else:
            # Christen-Fox two-stage delayed acceptance (exact reversible!)
            prop_fast = _fast_bc_ll(prop_pos, prop_inv, prop_modes, prop_deltas)
            assert cur_fast is not None
            pass_s1 = []
            for b in range(n_chains):
                total_props += 1
                la1 = betas[b] * (prop_fast[b] - cur_fast[b]) + (prop_lprior[b] - cur_lprior[b]) + prop_lhr[b]
                if la1 >= 0.0 or rng.random() < math.exp(la1):
                    pass_s1.append(b)
            if pass_s1:
                idx_s1 = np.array(pass_s1, dtype=np.int32)
                prop_ll_s1 = batched_full97_forward_hmm(
                    ct_u8, prop_pos[idx_s1], prop_inv[idx_s1], prop_modes[idx_s1], prop_deltas[idx_s1], p1, p2, BC_CRIB_DICT
                )
                hmm_evals += len(pass_s1)
                for local_i, b in enumerate(pass_s1):
                    # Stage 2 correction: ratio of exact to surrogate
                    la2 = betas[b] * ((prop_ll_s1[local_i] - cur_ll[b]) - (prop_fast[b] - cur_fast[b]))
                    if la2 >= 0.0 or rng.random() < math.exp(la2):
                        prefs[b] = prop_prefs[b]
                        modes[b] = prop_modes[b]
                        deltas[b] = prop_deltas[b]
                        pos_b[b] = prop_pos[b]
                        inv_b[b] = prop_inv[b]
                        cur_lprior[b] = prop_lprior[b]
                        cur_ll[b] = prop_ll_s1[local_i]
                        cur_fast[b] = prop_fast[b]
                        accepted += 1
                        if cur_ll[b] > best_ll:
                            best_ll = float(cur_ll[b])
                            best_state = (pos_b[b].copy(), inv_b[b].copy(), int(modes[b]), int(deltas[b]))

        # Replica-exchange swap between adjacent temperature levels every 5 steps
        if (step + 1) % 5 == 0:
            parity = ((step + 1) // 5) % 2
            for b in range(parity, n_chains - 1, 2):
                log_sw = (betas[b] - betas[b + 1]) * (cur_ll[b + 1] - cur_ll[b])
                if log_sw >= 0.0 or rng.random() < math.exp(log_sw):
                    prefs[b], prefs[b + 1] = prefs[b + 1], prefs[b]
                    modes[b], modes[b + 1] = modes[b + 1], modes[b]
                    deltas[b], deltas[b + 1] = deltas[b + 1], deltas[b]
                    pos_b[[b, b + 1]] = pos_b[[b + 1, b]]
                    inv_b[[b, b + 1]] = inv_b[[b + 1, b]]
                    cur_lprior[b], cur_lprior[b + 1] = cur_lprior[b + 1], cur_lprior[b]
                    cur_ll[b], cur_ll[b + 1] = cur_ll[b + 1], cur_ll[b]
                    if cur_fast is not None:
                        cur_fast[b], cur_fast[b + 1] = cur_fast[b + 1], cur_fast[b]

        # Record cold-chain samples (beta == 1.0, indices 0..3) thinned every 10 steps after burn-in
        if step >= burn and (step - burn) % 10 == 0:
            for b in range(4):
                unique_cold_tables.add(inv_b[b].tobytes())
                cold_samples.append((pos_b[b].copy(), inv_b[b].copy(), int(modes[b]), int(deltas[b]), float(cur_ll[b])))

    # Compute BC+C_0..96 posterior predictive ENE distribution from cold samples
    q_ene = np.zeros((13, 26), dtype=np.float64)
    near_true_mass = 0
    exact_true_mass = 0
    for pm, im, mi, di, _ll in cold_samples:
        _, post_e = exact_twotext_hmm_forward_backward(ct_u8, pm, im, mi, di, p1, p2, BC_CRIB_DICT, eval_positions=ENE_POS_LIST)
        if post_e is not None:
            q_ene += post_e
        if true_inv is not None:
            d_min = min(int(np.sum(np.roll(im, r) != true_inv)) for r in range(26))
            if d_min == 0:
                exact_true_mass += 1
            if d_min <= 2:
                near_true_mass += 1

    if len(cold_samples) > 0:
        q_ene /= len(cold_samples)
    else:
        q_ene[:] = 1.0 / 26.0
    q_ene /= np.maximum(q_ene.sum(axis=1, keepdims=True), 1e-15)
    ene_bits = -sum(math.log2(max(float(q_ene[j, int(ENE_PT_U8[j])]), 1e-12)) for j in range(13)) / 13.0
    ene_map_hits = int(np.sum(np.argmax(q_ene, axis=1) == ENE_PT_U8))

    # Best found distance to true_inv
    best_dist = None
    if true_inv is not None:
        best_dist = min(int(np.sum(np.roll(best_state[1], r) != true_inv)) for r in range(26))

    return {
        "best_ll97_per_char": round(best_ll / 97.0, 5),
        "best_ll97_total": round(best_ll, 4),
        "accept_rate": round(accepted / max(1, total_props), 4),
        "hmm_evals": hmm_evals,
        "unique_cold_tables": len(unique_cold_tables),
        "n_cold_samples": len(cold_samples),
        "ene_bits": round(ene_bits, 4),
        "ene_map_hits": ene_map_hits,
        "best_dist_to_true": best_dist,
        "cold_exact_true_frac": round(exact_true_mass / max(1, len(cold_samples)), 4),
        "cold_near_d2_true_frac": round(near_true_mass / max(1, len(cold_samples)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Exact 5-letter MCMC oracle
    oracle5 = verify_5letter_mcmc_oracle()
    print("[oracle-MCMC-5] PASS:", oracle5)

    # 2. Load disjoint English LM & prefix prior (6 train authors only)
    lp1, lp2, _lp3, eval_contig = train_disjoint_english_trigram()
    p1, p2 = np.exp(lp1), np.exp(lp2)
    q_letter, p_len_4_12 = train_english_prefix_prior()
    # Full prefix length prior L in 0..12
    p_len = {0: 0.02, 1: 0.02, 2: 0.03, 3: 0.05}
    rem_mass = 1.0 - sum(p_len.values())
    for L, v in p_len_4_12.items():
        p_len[L] = rem_mass * v

    # Prepare unseen natural prose test cases (Wells/Stevenson PT + Smith/Buchan RK)
    pt_pool = eval_contig["wells_worlds"] + eval_contig["stevenson_treasure"]
    rk_pool = eval_contig["smith_tut"] + eval_contig["buchan_39steps"]
    all_dict = [w.strip().upper() for w in DICT_PATH.read_text().splitlines() if w.strip()]
    rng = random.Random(0x4F50454E32303236)

    def _make_case(idx: int, kind: str) -> tuple[str, np.ndarray, float]:
        pt_base = list(pt_pool[15000 + idx * 210 : 15000 + idx * 210 + N_K4])
        pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
        pt_base[BC_START : BC_START + 11] = list(BC_WORD)
        pt = "".join(pt_base)
        rk = rk_pool[15000 + idx * 210 : 15000 + idx * 210 + N_K4]
        if kind == "bin_moved_edit":
            ca0 = canon_alphabet(make_keyed_alphabet(rng.choice(all_dict)))
            lst = list(ca0)
            ch = lst.pop(4)
            lst.insert(7, ch)
            ca = canon_alphabet("".join(lst))
        elif kind == "bin_unseen_keyword":
            w = rng.choice([x for x in all_dict if 6 <= len(set(x)) <= 9])
            ca = canon_alphabet(make_keyed_alphabet(w))
        elif kind == "bin_two_word_phrase":
            w = rng.choice(all_dict)[:6] + rng.choice(all_dict)[:6]
            ca = canon_alphabet(make_keyed_alphabet(w))
        elif kind == "bin_random_perm":
            lst = list(STD_ALPHABET)
            rng.shuffle(lst)
            ca = canon_alphabet("".join(lst))
        else:
            raise ValueError(kind)

        m_idx = idx % 3
        delta = (idx * 7) % 26
        ct = encrypt_keyed_tableau(pt, rk, ca, MODE_NAMES[m_idx], delta)
        inv = np.array([ord(c) - 65 for c in ca], dtype=np.uint8)
        pos = np.empty(26, dtype=np.uint8)
        pos[inv] = np.arange(26, dtype=np.uint8)
        ct_u8 = np.frombuffer(ct.encode("ascii"), dtype=np.uint8) - 65
        true_ll, _ = exact_twotext_hmm_forward_backward(ct_u8, pos, inv, m_idx, delta, p1, p2, BC_CRIB_DICT)
        return ct, inv, true_ll

    # -------------------------------------------------------------------------
    # A. Proposal Ablation (6 unseen keyword cases x 3 proposal strategies)
    # -------------------------------------------------------------------------
    print("[Stage 1A] Running proposal ablation (A_semirandom vs B_freq_informed vs C_delayed_acceptance)...")
    ablation_cases = [_make_case(i, "bin_unseen_keyword") for i in range(6)]
    ablation_res: dict[str, Any] = {}
    for pname, fi, da in [
        ("A_semirandom", False, False),
        ("B_freq_informed", True, False),
        ("C_delayed_acceptance", True, True),
    ]:
        ts_p = time.perf_counter()
        gaps = []
        bits = []
        evals = []
        accs = []
        for i, (ct, inv, true_ll) in enumerate(ablation_cases):
            r = run_pt_mcmc_full97(
                ct, p1, p2, q_letter, p_len,
                n_chains=16, n_steps=300, freq_informed=fi, delayed_acceptance=da, seed=100 + i, true_inv=inv
            )
            gaps.append(true_ll - r["best_ll97_total"])
            bits.append(r["ene_bits"])
            evals.append(r["hmm_evals"])
            accs.append(r["accept_rate"])
        dt_p = round(time.perf_counter() - ts_p, 2)
        ablation_res[pname] = {
            "mean_missed_mode_gap_nats": round(float(np.mean(gaps)), 3),
            "mean_ene_bits": round(float(np.mean(bits)), 4),
            "mean_hmm_evals": round(float(np.mean(evals)), 1),
            "mean_accept_rate": round(float(np.mean(accs)), 4),
            "wall_sec": dt_p,
        }
        print(f"   {pname:22s}: gap(true-best)={ablation_res[pname]['mean_missed_mode_gap_nats']:+6.2f} nats | ENE_bits={ablation_res[pname]['mean_ene_bits']:.4f} | evals={ablation_res[pname]['mean_hmm_evals']:.0f} | acc={ablation_res[pname]['mean_accept_rate']:.3f} | {dt_p}s")

    # -------------------------------------------------------------------------
    # B. Blinded Power Screen (B_freq_informed, 16 chains x 300 steps)
    #    Across 4 positive regimes (8 each) + 12 matched shuffles + 8 periodic + 8 autokey
    # -------------------------------------------------------------------------
    print("[Stage 1B] Running blinded power screen (4 hard regimes + nulls + periodic/autokey)...")
    ts_s = time.perf_counter()

    # Matched shuffled nulls (12)
    k4_buf = list(K4_CIPHERTEXT)
    null_ll97 = []
    null_bits = []
    for k in range(12):
        b = k4_buf.copy()
        rng.shuffle(b)
        r = run_pt_mcmc_full97("".join(b), p1, p2, q_letter, p_len, n_chains=16, n_steps=300, freq_informed=True, seed=500 + k)
        null_ll97.append(r["best_ll97_per_char"])
        null_bits.append(r["ene_bits"])
    thresh_ll_max = float(max(null_ll97))
    thresh_ll_mean = float(np.mean(null_ll97))
    print(f"   [Null 12] best_ll97/char mean={thresh_ll_mean:.5f}, max={thresh_ll_max:.5f} | ENE_bits mean={np.mean(null_bits):.4f}")

    screen_res: dict[str, Any] = {
        "null_12_shuffles": {
            "mean_best_ll97_per_char": round(thresh_ll_mean, 5),
            "max_best_ll97_per_char": round(thresh_ll_max, 5),
            "mean_ene_bits": round(float(np.mean(null_bits)), 4),
        }
    }

    for kind in ("bin_moved_edit", "bin_unseen_keyword", "bin_two_word_phrase", "bin_random_perm"):
        n_c = 8
        det_max = exact_id = near_id = 0
        gaps = []
        bits = []
        best_lls = []
        for k in range(n_c):
            ct, inv, true_ll = _make_case(20 + k, kind)
            r = run_pt_mcmc_full97(ct, p1, p2, q_letter, p_len, n_chains=16, n_steps=300, freq_informed=True, seed=700 + k, true_inv=inv)
            gaps.append(true_ll - r["best_ll97_total"])
            bits.append(r["ene_bits"])
            best_lls.append(r["best_ll97_per_char"])
            if r["best_ll97_per_char"] > thresh_ll_max:
                det_max += 1
            if r["best_dist_to_true"] == 0:
                exact_id += 1
            if r["best_dist_to_true"] is not None and r["best_dist_to_true"] <= 2:
                near_id += 1
        screen_res[kind] = {
            "n_trials": n_c,
            "det_above_null_max": det_max,
            "det_rate": round(det_max / n_c, 4),
            "det_ci95": wilson_ci_95(det_max, n_c),
            "exact_id_count": exact_id,
            "near_d2_id_count": near_id,
            "mean_missed_mode_gap_nats": round(float(np.mean(gaps)), 3),
            "mean_best_ll97_per_char": round(float(np.mean(best_lls)), 5),
            "mean_ene_bits": round(float(np.mean(bits)), 4),
        }
        s = screen_res[kind]
        print(
            f"   [{kind:20s}] det>null_max={det_max}/{n_c} ({s['det_rate']*100:4.0f}%) | "
            f"exact/nearID={exact_id}/{near_id} | gap(true-best)={s['mean_missed_mode_gap_nats']:+6.2f} nats | "
            f"ENE_bits={s['mean_ene_bits']:.4f}"
        )

    # Periodic & Autokey negative controls (8 each)
    for ckind in ("ctrl_periodic", "ctrl_autokey"):
        fp = 0
        for k in range(8):
            pt_base = list(pt_pool[30000 + k * 210 : 30000 + k * 210 + N_K4])
            pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_base[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_base)
            alpha = KRYPTOS_ALPHABET if (k % 2 == 0) else STD_ALPHABET
            if ckind == "ctrl_periodic":
                ct = vigenere_encrypt(pt, "".join(rng.choice(STD_ALPHABET) for _ in range(5 + (k % 8))), alphabet=alpha)
            else:
                pr = "".join(rng.choice(STD_ALPHABET) for _ in range(5 + (k % 6)))
                ct = vigenere_encrypt(pt, (pr + pt)[:N_K4], alphabet=alpha)
            r = run_pt_mcmc_full97(ct, p1, p2, q_letter, p_len, n_chains=16, n_steps=300, freq_informed=True, seed=900 + k)
            if r["best_ll97_per_char"] > thresh_ll_max:
                fp += 1
        screen_res[ckind] = {"n_trials": 8, "fp_above_null_max": fp, "fpr": round(fp / 8.0, 4)}
        print(f"   [{ckind:20s}] FP>null_max={fp}/8")

    # Simulation Decision Gate: did bin_unseen_keyword clear >= 40% detection or >= 25% near-ID?
    uk = screen_res["bin_unseen_keyword"]
    gate_passed = (uk["det_rate"] >= 0.40) or (uk["near_d2_id_count"] / uk["n_trials"] >= 0.25)
    print(f"[Decision Gate] bin_unseen_keyword det_rate={uk['det_rate']}, near_id={uk['near_d2_id_count']}/{uk['n_trials']} -> gate_passed={gate_passed}")

    out = {
        "protocol_ref": "experiments/running_key_followup/open_alphabet/PROTOCOL.md",
        "oracle_5letter_mcmc": oracle5,
        "proposal_ablation": ablation_res,
        "blinded_power_screen": screen_res,
        "decision_gate_passed": gate_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
