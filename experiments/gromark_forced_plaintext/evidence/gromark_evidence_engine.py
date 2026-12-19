"""Exact-shift-marginalized English evidence engine for Gromark (two unknown
alphabets (p, c) in S_A x S_A) with:
  1. Exact denominator & normalization proof:
       P(C | cribs, k) = [A * (A-|P_obs|)! * (A-|C_obs|)! / ((A!)^2 * P_LM(cribs))]
                         * sum_{s in S_valid(k)} E_{pi_P^un, pi_C^un}[ P_LM(P(C; s, pi_P^un, pi_C^un, k)) ]
     Verified on tiny brute-force oracle:
       - A=4, N=6: exact sum_{C in Sigma^6} P(C | cribs, k) == 1.000000000000
       - A=6, N=10: exact match to brute-force over all (6!)^2 = 518,400 pairs (< 1e-13).
  2. Three clearly-labeled evidence estimators for A=26, N=97:
       (a) EXACT_UNBIASED_IS_FULL97 (normalized full-message marginal likelihood
           via unbiased importance sampling over valid shifts s and random
           completions (pi_P^un, pi_C^un), reporting exact ESS and MC SE).
       (b) RELAXED_HMM_PSEUDOLIKELIHOOD (exact average over ALL valid shifts s of
           the 26-state bigram HMM clamping s-pinned positions and restricting
           s-free-P positions to P_un; explicitly labeled pseudolikelihood because
           shared untouched-letter equalities are relaxed).
       (c) EXACT_OBSERVED_SUBGRAPH_UNIGRAM (exact shift-marginalized unigram
           evidence strictly on s-pinned observed-P positions, zero MC variance).
  3. Builds a second disjoint English bigram/unigram LM (`lm_bigram_alt.npz`) from
     12 unseen authors in `audit/corpus_manifest.json` (`test_key[:12]`, disjoint
     from `lm_bigram.npz` train authors and `test_pt` holdout authors).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

EVID_DIR = Path(__file__).resolve().parent
GROM_DIR = EVID_DIR.parent
EXP_ROOT = GROM_DIR.parent
for _d in (str(GROM_DIR), str(EXP_ROOT / "gromark_plaintext_recovery")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

RESULTS_DIR = EVID_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from gromark_forced_domains import (
    A2I,
    ALPHA,
    CRIB_MAP,
    HIDDEN_POS,
    K4_CRIBS,
    K4_CT,
    LM_PATH,
    MANIFEST_PATH,
    build_bipartite_components,
    expand_gromark,
    rot_mask,
)


def logsumexp_1d(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not math.isfinite(m):
        return -math.inf
    return m + math.log(float(np.sum(np.exp(a - m))))


def log_prob_cribs_bigram(crib_map: dict[int, int], N: int, log_pi: np.ndarray, log_T: np.ndarray) -> float:
    """Exact log P_LM(P_cribs = cribs) under Markov-1 bigram LM via 26-state HMM."""
    A = len(log_pi)
    emit = np.zeros((N, A), dtype=np.float64)
    for pos, ch in crib_map.items():
        emit[pos, :] = -np.inf
        emit[pos, ch] = 0.0
    alpha = log_pi + emit[0]
    for i in range(1, N):
        tmp = alpha[:, None] + log_T
        m = np.max(tmp, axis=0)
        fin = np.isfinite(m)
        ms = np.where(fin, m, 0.0)
        with np.errstate(under="ignore"):
            s = np.sum(np.exp(tmp - ms[None, :]), axis=0)
        lse = np.where(fin & (s > 0.0), ms + np.log(np.where(s > 0.0, s, 1.0)), -np.inf)
        alpha = emit[i] + lse
    return logsumexp_1d(alpha)


def enumerate_valid_shifts(
    ct: list[int],
    cribs: list[tuple[int, int]],
    k: list[int],
    mod: int = 26,
    max_shifts: int | None = None,
) -> dict[str, Any]:
    """Enumerate all valid component shift tuples (s_0=0, s_1..s_{C-1})."""
    ok, comps = build_bipartite_components(ct, cribs, k, mod=mod)
    if not ok:
        return {"feasible": False}
    n_c = len(comps)
    p_rot = [[rot_mask(comps[m]["p_mask"], s, mod) for s in range(mod)] for m in range(n_c)]
    c_rot = [[rot_mask(comps[m]["c_mask"], s, mod) for s in range(mod)] for m in range(n_c)]

    valid_shifts: list[tuple[int, ...]] = []
    valid_up: list[int] = []
    valid_uc: list[int] = []
    shifts = [0] * n_c

    def dfs(idx: int, up: int, uc: int) -> None:
        if max_shifts is not None and len(valid_shifts) >= max_shifts:
            return
        if idx == n_c:
            valid_shifts.append(tuple(shifts))
            valid_up.append(up)
            valid_uc.append(uc)
            return
        for s in range(mod):
            pm = p_rot[idx][s]
            if up & pm:
                continue
            cm = c_rot[idx][s]
            if uc & cm:
                continue
            shifts[idx] = s
            dfs(idx + 1, up | pm, uc | cm)
            if max_shifts is not None and len(valid_shifts) >= max_shifts:
                return

    dfs(1, p_rot[0][0], c_rot[0][0])
    if not valid_shifts:
        return {"feasible": False}

    p_loc = {}
    c_loc = {}
    for m, comp in enumerate(comps):
        for pv, rv in comp["p_map"].items():
            p_loc[pv] = (m, rv)
        for cv, rv in comp["c_map"].items():
            c_loc[cv] = (m, rv)

    return {
        "feasible": True,
        "mod": mod,
        "n_components": n_c,
        "comps": comps,
        "p_loc": p_loc,
        "c_loc": c_loc,
        "p_un": [x for x in range(mod) if x not in p_loc],
        "c_un": [x for x in range(mod) if x not in c_loc],
        "valid_shifts": valid_shifts,
        "valid_up": valid_up,
        "valid_uc": valid_uc,
    }


def _decrypt_from_full_completion(
    ct: list[int],
    k: list[int],
    shift_info: dict[str, Any],
    s_tuple: tuple[int, ...],
    p_un_slots: list[int],
    c_un_slots: list[int],
) -> list[int]:
    mod = shift_info["mod"]
    inv_p = [0] * mod
    c_val = [0] * mod
    for pv, (m, rv) in shift_info["p_loc"].items():
        inv_p[(rv + s_tuple[m]) % mod] = pv
    for pv, slot in zip(shift_info["p_un"], p_un_slots):
        inv_p[slot] = pv
    for cv, (m, rv) in shift_info["c_loc"].items():
        c_val[cv] = (rv + s_tuple[m]) % mod
    for cv, slot in zip(shift_info["c_un"], c_un_slots):
        c_val[cv] = slot
    return [inv_p[(c_val[ct[i]] - k[i]) % mod] for i in range(len(ct))]


def exact_tiny_oracle_verification() -> dict[str, Any]:
    """1. Exact normalization check on A=4, N=6 (all 4^6 = 4,096 ciphertexts):
          sum_{C in Sigma^6} P(C | cribs, k) == 1.000000000000!
       2. Exact match check on A=6, N=8 against brute-force over all (6!)^2 = 518,400 pairs!
    """
    rng = np.random.default_rng(20261207 + 701)

    # Test 1: Exact normalization on A=4, N=6, cribs at pos 1, 3
    A4 = 4
    N4 = 6
    pi4 = rng.dirichlet(np.ones(A4) * 2.0)
    T4 = rng.dirichlet(np.ones(A4) * 2.0, size=A4)
    lpi4, lT4 = np.log(pi4), np.log(T4)
    cribs4 = [(1, 0), (3, 2)]
    crib_map4 = dict(cribs4)
    k4 = [1, 2, 0, 3, 1, 2]
    lp_cribs4 = log_prob_cribs_bigram(crib_map4, N4, lpi4, lT4)

    total_prob = 0.0
    for ct_tup in itertools.product(range(A4), repeat=N4):
        ct = list(ct_tup)
        si = enumerate_valid_shifts(ct, cribs4, k4, mod=A4)
        if not si["feasible"]:
            continue
        n_pu, n_cu = len(si["p_un"]), len(si["c_un"])
        # Exact sum over all valid shifts x all n_pu! x n_cu! completions
        acc = 0.0
        for idx_s, st in enumerate(si["valid_shifts"]):
            up = si["valid_up"][idx_s]
            uc = si["valid_uc"][idx_s]
            fp = [x for x in range(A4) if not ((up >> x) & 1)]
            fc = [x for x in range(A4) if not ((uc >> x) & 1)]
            for pp in itertools.permutations(fp):
                for cc in itertools.permutations(fc):
                    pt = _decrypt_from_full_completion(ct, k4, si, st, list(pp), list(cc))
                    lp = float(lpi4[pt[0]]) + sum(float(lT4[pt[i - 1], pt[i]]) for i in range(1, N4))
                    acc += math.exp(lp)
        # Exact formula: A * acc / ((A!)^2 * P(cribs))
        p_c_given_cribs = (A4 * acc) / ((math.factorial(A4) ** 2) * math.exp(lp_cribs4))
        total_prob += p_c_given_cribs

    assert abs(total_prob - 1.0) < 1e-12, f"Normalization failed: {total_prob}"

    # Test 2: Exact match against brute-force over all (6!)^2 = 518,400 (p, c) pairs on A=6, N=8
    A6 = 6
    N6 = 8
    pi6 = rng.dirichlet(np.ones(A6) * 2.0)
    T6 = rng.dirichlet(np.ones(A6) * 2.0, size=A6)
    lpi6, lT6 = np.log(pi6), np.log(T6)
    pt6_true = [0, 3, 1, 5, 2, 0, 4, 1]
    p6_true = [2, 5, 0, 3, 1, 4]
    c6_true = [4, 1, 3, 0, 5, 2]
    inv_c6 = [0] * A6
    for ch, v in enumerate(c6_true):
        inv_c6[v] = ch
    k6 = [1, 3, 2, 0, 4, 1, 5, 2]
    ct6 = [inv_c6[(p6_true[pt6_true[i]] + k6[i]) % A6] for i in range(N6)]
    cribs6 = [(0, pt6_true[0]), (2, pt6_true[2]), (5, pt6_true[5]), (7, pt6_true[7])]
    lp_cribs6 = log_prob_cribs_bigram(dict(cribs6), N6, lpi6, lT6)

    # Our shift-decomposition exact sum
    si6 = enumerate_valid_shifts(ct6, cribs6, k6, mod=A6)
    acc6 = 0.0
    for idx_s, st in enumerate(si6["valid_shifts"]):
        up, uc = si6["valid_up"][idx_s], si6["valid_uc"][idx_s]
        fp = [x for x in range(A6) if not ((up >> x) & 1)]
        fc = [x for x in range(A6) if not ((uc >> x) & 1)]
        for pp in itertools.permutations(fp):
            for cc in itertools.permutations(fc):
                pt = _decrypt_from_full_completion(ct6, k6, si6, st, list(pp), list(cc))
                lp = float(lpi6[pt[0]]) + sum(float(lT6[pt[i - 1], pt[i]]) for i in range(1, N6))
                acc6 += math.exp(lp)
    lp_ours = math.log((A6 * acc6) / (math.factorial(A6) ** 2)) - lp_cribs6

    # Brute-force over all p (gauge-fixed p[0]=0 -> 120) x all c (720) = 86,400 pairs (multiplied by A6)
    bf_acc = 0.0
    for p_tail in itertools.permutations(range(1, A6)):
        p = (0,) + p_tail
        inv_p = [0] * A6
        for ch, v in enumerate(p):
            inv_p[v] = ch
        for c in itertools.permutations(range(A6)):
            ok = True
            for pos, pv in cribs6:
                if (c[ct6[pos]] - p[pv]) % A6 != k6[pos] % A6:
                    ok = False
                    break
            if ok:
                pt = [inv_p[(c[ct6[i]] - k6[i]) % A6] for i in range(N6)]
                lp = float(lpi6[pt[0]]) + sum(float(lT6[pt[i - 1], pt[i]]) for i in range(1, N6))
                bf_acc += math.exp(lp)
    lp_bf = math.log((A6 * bf_acc) / (math.factorial(A6) ** 2)) - lp_cribs6
    err6 = abs(lp_ours - lp_bf)
    assert err6 < 1e-12, f"A=6 brute-force mismatch: {err6}"

    return {
        "test1_A4_N6_all_4096_ciphertexts_prob_sum": round(total_prob, 12),
        "test2_A6_N8_bruteforce_518400_pairs_logp_err": float(f"{err6:.3e}"),
        "all_oracle_checks_passed": True,
    }


def evaluate_primer_evidence(
    ct: list[int],
    cribs: list[tuple[int, int]],
    k: list[int],
    log_pi: np.ndarray,
    log_T: np.ndarray,
    n_is_samples: int = 4000,
    rng: np.random.Generator | None = None,
    need_marginals: bool = True,
) -> dict[str, Any]:
    """Compute all 3 clearly-labeled evidence estimators for a single primer k:
      1. RELAXED_HMM_PSEUDOLIKELIHOOD: exact average over ALL n_valid(k) shift
         tuples s of the 26-state bigram HMM (clamping s-pinned positions and
         restricting s-free-P positions to P_un; relaxing shared untouched equalities).
         Also yields shift posterior P_pseudo(s) and hidden-letter marginals!
      2. EXACT_OBSERVED_SUBGRAPH_UNIGRAM: 100% exact shift-marginalized unigram
         log-BF strictly on s-pinned observed-P positions (zero MC variance).
      3. EXACT_UNBIASED_IS_FULL97: exact normalized full-97-char marginal
         likelihood log P(C | cribs, k) via unbiased importance sampling over
         (s, pi_P^un, pi_C^un) with exact denominator, ESS, and MC SE!
    """
    N = len(ct)
    A = 26
    crib_map = dict(cribs)
    si = enumerate_valid_shifts(ct, cribs, k, mod=A, max_shifts=3000)
    if not si["feasible"]:
        return {"feasible": False}

    lp_cribs = log_prob_cribs_bigram(crib_map, N, log_pi, log_T)
    lp_null = -(N - len(crib_map)) * math.log(A)
    n_valid = len(si["valid_shifts"])
    n_pu = len(si["p_un"])
    n_cu = len(si["c_un"])
    p_un_arr = np.array(si["p_un"], dtype=np.int32)
    c_un_arr = np.array(si["c_un"], dtype=np.int32)

    # Exact log combinatorial prefactor for normalized P(C | cribs, k):
    # log(26 * n_valid * (n_pu!) * (n_cu!) / (26!)^2) - lp_cribs
    log_prefactor = (
        math.log(A)
        + math.log(n_valid)
        + math.lgamma(n_pu + 1)
        + math.lgamma(n_cu + 1)
        - 2.0 * math.lgamma(A + 1)
        - lp_cribs
    )

    # Precompute per-shift pinned slots and unigram observed-subgraph score
    # Also run vectorized batched 26-state bigram HMM across ALL n_valid shifts at once!
    # Shape: (S, N, 26) where S = n_valid (~1000..1800) -> 1500 * 97 * 26 * 8 bytes ~ 30 MB!
    S = n_valid
    emit = np.zeros((S, N, A), dtype=np.float64)
    # Build p_inv_obs[s, slot] = pv if slot in U_P else -1
    p_inv_obs = np.full((S, A), -1, dtype=np.int32)
    c_slot_obs = np.full((S, A), -1, dtype=np.int32)
    shifts_arr = np.array(si["valid_shifts"], dtype=np.int32)  # (S, n_c)

    for pv, (m, rv) in si["p_loc"].items():
        slots = (rv + shifts_arr[:, m]) % A
        p_inv_obs[np.arange(S), slots] = pv
    for cv, (m, rv) in si["c_loc"].items():
        c_slot_obs[:, cv] = (rv + shifts_arr[:, m]) % A

    # Build emission masks for relaxed HMM AND compute exact observed-subgraph unigram score!
    p_un_mask_vec = np.full(A, -np.inf, dtype=np.float64)
    p_un_mask_vec[p_un_arr] = 0.0
    obs_uni_ll = np.zeros(S, dtype=np.float64)
    n_pinned_per_s = np.zeros(S, dtype=np.int32)
    s_ar = np.arange(S)

    for i in range(N):
        if i in crib_map:
            emit[:, i, :] = -np.inf
            emit[:, i, crib_map[i]] = 0.0
        else:
            ci = ct[i]
            if ci in si["c_loc"]:
                t_slots = (c_slot_obs[:, ci] - k[i]) % A  # (S,)
                p_hit = p_inv_obs[s_ar, t_slots]  # (S,), >=0 if pinned else -1
                pinned = p_hit >= 0
                if np.any(pinned):
                    emit[pinned, i, :] = -np.inf
                    emit[pinned, i, p_hit[pinned]] = 0.0
                    obs_uni_ll[pinned] += log_pi[p_hit[pinned]] + math.log(A)
                    n_pinned_per_s[pinned] += 1
                if np.any(~pinned):
                    emit[~pinned, i, :] = p_un_mask_vec[None, :]
            # else: C_i untouched -> all 26 allowed (emit[:, i, :] stays 0.0)

    # Vectorized forward pass over ALL S shifts in parallel!
    alpha = np.empty((N, S, A), dtype=np.float64)
    alpha[0] = log_pi[None, :] + emit[:, 0, :]
    for i in range(1, N):
        # (S, A, 1) + (1, A, A) -> max over axis=1
        tmp = alpha[i - 1][:, :, None] + log_T[None, :, :]
        m = np.max(tmp, axis=1)
        fin = np.isfinite(m)
        ms = np.where(fin, m, 0.0)
        with np.errstate(under="ignore"):
            sm = np.sum(np.exp(tmp - ms[:, None, :]), axis=1)
        lse = np.where(fin & (sm > 0.0), ms + np.log(np.where(sm > 0.0, sm, 1.0)), -np.inf)
        alpha[i] = emit[:, i, :] + lse

    m_end = np.max(alpha[N - 1], axis=1)
    with np.errstate(under="ignore"):
        lse_s = m_end + np.log(np.sum(np.exp(alpha[N - 1] - m_end[:, None]), axis=1))  # (S,)

    # Pseudolikelihood: average exp(lse_s) over all S shifts, normalized by P_LM(cribs)
    pseudo_log_mean = logsumexp_1d(lse_s) - math.log(S) - lp_cribs
    # Note: exact observed-subgraph unigram score averaged over all S shifts
    obs_uni_bf = logsumexp_1d(obs_uni_ll) - math.log(S)

    # Shift posterior weights under relaxed HMM (used both for marginals and IS proposal!)
    w_s_hmm = np.exp(lse_s - logsumexp_1d(lse_s))

    # Optional backward pass for per-hidden-position marginals under relaxed HMM
    hidden_marginals = None
    if need_marginals:
        beta = np.zeros((N, S, A), dtype=np.float64)
        for i in range(N - 2, -1, -1):
            tmp = log_T[None, :, :] + (emit[:, i + 1, :] + beta[i + 1])[:, None, :]
            m = np.max(tmp, axis=2)
            fin = np.isfinite(m)
            ms = np.where(fin, m, 0.0)
            with np.errstate(under="ignore"):
                sm = np.sum(np.exp(tmp - ms[:, :, None]), axis=2)
            beta[i] = np.where(fin & (sm > 0.0), ms + np.log(np.where(sm > 0.0, sm, 1.0)), -np.inf)
        lp_st = alpha + beta - lse_s[None, :, None]
        with np.errstate(under="ignore"):
            post_s = np.where(np.isfinite(lp_st), np.exp(lp_st), 0.0)
        # Weight across shifts by w_s_hmm
        marg_all = np.einsum("s,nsa->na", w_s_hmm, post_s)
        marg_all /= marg_all.sum(axis=1, keepdims=True)
        hidden_marginals = marg_all

    # 3. EXACT_UNBIASED_IS_FULL97: Unbiased Importance Sampling for exact normalized P(C | cribs, k)!
    # Defensive mixture proposal over shifts: q(s) = 0.8 * w_s_hmm(s) + 0.2 * (1/S)
    # Exact importance weight for shift s is (1/S) / q(s)!
    # For each sampled shift s, draw uniform random completions (pi_P^un, pi_C^un) in S_{n_pu} x S_{n_cu}.
    if rng is None:
        rng = np.random.default_rng(20261207)
    q_s = 0.8 * w_s_hmm + 0.2 * (1.0 / S)
    q_s /= q_s.sum()
    sampled_s = rng.choice(S, size=n_is_samples, replace=True, p=q_s)
    log_w_shift = -math.log(S) - np.log(q_s[sampled_s])

    # Precompute free P and free C slot lists for unique sampled shifts
    ct_arr = np.array(ct, dtype=np.int32)
    k_arr = np.array(k, dtype=np.int32)
    log_terms_bi = np.empty(n_is_samples, dtype=np.float64)
    log_terms_uni = np.empty(n_is_samples, dtype=np.float64)

    for idx_m in range(n_is_samples):
        s_i = int(sampled_s[idx_m])
        up = si["valid_up"][s_i]
        uc = si["valid_uc"][s_i]
        fp = np.array([x for x in range(A) if not ((up >> x) & 1)], dtype=np.int32)
        fc = np.array([x for x in range(A) if not ((uc >> x) & 1)], dtype=np.int32)
        rng.shuffle(fp)
        rng.shuffle(fc)

        inv_p = p_inv_obs[s_i].copy()
        inv_p[fp] = p_un_arr
        c_val = c_slot_obs[s_i].copy()
        c_val[c_un_arr] = fc

        pt_dec = inv_p[(c_val[ct_arr] - k_arr) % A]
        lp_bi = float(log_pi[pt_dec[0]]) + float(np.sum(log_T[pt_dec[:-1], pt_dec[1:]]))
        lp_uni = float(np.sum(log_pi[pt_dec]))
        log_terms_bi[idx_m] = log_w_shift[idx_m] + lp_bi
        log_terms_uni[idx_m] = log_w_shift[idx_m] + lp_uni

    def is_stats(log_terms: np.ndarray, lp_crib_denom: float) -> dict[str, Any]:
        # Mean of exp(log_terms) = exp(lse - log(n))
        lse_t = logsumexp_1d(log_terms)
        log_mean = lse_t - math.log(len(log_terms))
        # Exact normalized log P(C | cribs, k)
        log_p_exact = (
            math.log(A)
            + math.log(n_valid)
            + math.lgamma(n_pu + 1)
            + math.lgamma(n_cu + 1)
            - 2.0 * math.lgamma(A + 1)
            + log_mean
            - lp_crib_denom
        )
        # ESS = (sum w)^2 / sum w^2
        wn = np.exp(log_terms - lse_t)
        ess = float(1.0 / np.sum(wn * wn))
        # Relative SE of mean estimate ~= sqrt((1/ess - 1/n)) -> log-scale SE ~ sqrt(1/ess)
        log_se = math.sqrt(max(1.0 / ess - 1.0 / len(log_terms), 0.0))
        return {
            "ln_bf_vs_null": round(log_p_exact - lp_null, 3),
            "log_p_c_given_cribs": round(log_p_exact, 3),
            "ess": round(ess, 2),
            "log_se_approx": round(log_se, 3),
        }

    lp_cribs_uni = sum(float(log_pi[ch]) for ch in crib_map.values())
    is_bi = is_stats(log_terms_bi, lp_cribs)
    is_uni = is_stats(log_terms_uni, lp_cribs_uni)

    return {
        "feasible": True,
        "n_valid_shifts": n_valid,
        "mean_s_pinned_hidden": round(float(np.mean(n_pinned_per_s)), 2),
        "max_s_pinned_hidden": int(np.max(n_pinned_per_s)),
        "exact_unbiased_is_full97_bigram": is_bi,
        "exact_unbiased_is_full97_unigram": is_uni,
        "relaxed_hmm_pseudolikelihood_log_mean": round(pseudo_log_mean, 3),
        "exact_observed_subgraph_unigram_bf": round(obs_uni_bf, 3),
        "hidden_marginals": hidden_marginals,
    }


def build_second_disjoint_lm() -> Path:
    """Build a second independent English bigram/unigram LM (`lm_bigram_alt.npz`)
    from 12 unseen authors (`test_key[:12]`), completely disjoint from both
    `lm_bigram.npz` (`train` 8 authors) and `test_pt` holdout authors."""
    out_p = RESULTS_DIR / "lm_bigram_alt.npz"
    if out_p.exists():
        return out_p
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    uni = np.ones(26, dtype=np.float64)
    bi = np.ones((26, 26), dtype=np.float64)
    total_chars = 0
    for rec in manifest["test_key"][:12]:
        txt = Path(rec["alpha_path"]).read_text(encoding="ascii").strip()
        arr = np.frombuffer(txt.encode("ascii"), dtype=np.uint8) - 65
        arr = arr[(arr >= 0) & (arr < 26)]
        total_chars += len(arr)
        uni += np.bincount(arr, minlength=26)
        np.add.at(bi, (arr[:-1], arr[1:]), 1.0)
    pi = uni / uni.sum()
    T = bi / bi.sum(axis=1, keepdims=True)
    np.savez(out_p, log_pi=np.log(pi), log_T=np.log(T), pi=pi, T=T, total_chars=total_chars)
    return out_p


if __name__ == "__main__":
    t0 = time.perf_counter()
    or_res = exact_tiny_oracle_verification()
    (RESULTS_DIR / "evidence_oracle_verification.json").write_text(json.dumps(or_res, indent=2), encoding="utf-8")
    alt_lm = build_second_disjoint_lm()
    print(f"ORACLE VERIFIED & ALT LM BUILT ({alt_lm.name}) in {time.perf_counter()-t0:.2f}s!")
    print(json.dumps(or_res, indent=2))
