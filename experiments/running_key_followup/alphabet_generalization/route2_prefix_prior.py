#!/usr/bin/env python3
"""Route 2: Source-Agnostic Prefix-Prior Over Unlisted Keyword-Mixed Alphabets.

Follows experiments/running_key_followup/alphabet_generalization/PROTOCOL.md:
  1. 6-letter small-alphabet complete-enumeration oracle (6! = 720) verifying exact
     prefix-multiplicity normalization, BC-only per-letter predictive distributions,
     and Importance Sampling convergence.
  2. Tier A (Exact Lossless Short-Prefix Enumeration, L_pref in 0..3): compares
     table-uniform vs prefix-multiplicity-weighted priors on K4 + 100 matched shuffles,
     reporting ESS, BC-only per-letter ENE cross-entropy, and key-language BayesMix.
  3. Tier B (Source-Agnostic Long-Prefix Prior, L_pref in 4..12): Independent-Prior
     Importance Sampling (N = 100,000 draws x 2 independent frozen seeds = 7.8M hyps/rep)
     on K4 + 30 matched shuffles + 20 unlisted single-word & 20 two-word keyphrase positives,
     quantifying ESS, replicate MC uncertainty, and combinatorial volume limits honestly.
  4. Strictly <= 2 compute threads. Writes route2_results.json under alphabet_generalization/.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from concurrent.futures import ThreadPoolExecutor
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

from k4.ciphers import make_keyed_alphabet
from k4.data import K4_CIPHERTEXT, STD_ALPHABET
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
)
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    DELTAS_26,
    DICT_PATH,
    MODE_NAMES,
    SCULPTURE_KEYWORDS,
    build_dedup_catalog,
    canon_alphabet,
    ct_to_crib_u8,
    encrypt_keyed_tableau,
    score_seq_trigram_batch,
    train_disjoint_english_trigram,
)
from experiments.running_key_followup.token_prior.fetch_corpus import (
    CACHE_DIR as TP_CACHE_DIR,
    MANIFEST_PATH as TP_MANIFEST_PATH,
    strip_pg_boilerplate,
)
from experiments.running_key_followup.token_prior.run_token_prior import tokenize_book

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "route2_results.json"
MAX_THREADS = 2


# ---------------------------------------------------------------------------
# 1. Small-Alphabet (6-Letter) Complete-Enumeration Oracle
# ---------------------------------------------------------------------------

def verify_6letter_prefix_oracle() -> dict[str, Any]:
    """Verify exact prefix-multiplicity prior normalization, BC-only per-letter predictive
    distribution, and IS convergence on a 6-letter alphabet (A..F).
    """
    alpha6 = "ABCDEF"
    # Non-uniform prefix letter prior on 6 symbols
    q = np.array([0.25, 0.20, 0.18, 0.15, 0.12, 0.10], dtype=np.float64)
    p_len = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}  # sums to 1.0

    def mk6(pref: tuple[int, ...]) -> str:
        used = set(pref)
        rest = [i for i in range(6) if i not in used]
        s = "".join(alpha6[i] for i in list(pref) + rest)
        idx_a = s.index("A")
        return s[idx_a:] + s[:idx_a]

    # Exact enumeration of all prefixes of length 0..3 -> alias-accumulated canonical table prior
    table_prior: dict[str, float] = {}
    for L, pl in p_len.items():
        if L == 0:
            ca = mk6(())
            table_prior[ca] = table_prior.get(ca, 0.0) + pl
        else:
            for pref in itertools.permutations(range(6), L):
                # Sequential without-replacement probability
                prob = pl
                rem = 1.0
                for sym in pref:
                    prob *= q[sym] / rem
                    rem -= q[sym]
                ca = mk6(pref)
                table_prior[ca] = table_prior.get(ca, 0.0) + prob

    total_prior = sum(table_prior.values())
    assert abs(total_prior - 1.0) < 1e-12, f"6-letter prior sum={total_prior}"

    # Verify IS convergence to exact marginal likelihood on a synthetic 6-letter observation
    # Assign deterministic positive likelihoods L(ca) in (0, 1)
    tables = sorted(table_prior.keys())
    lik = {ca: 0.1 + 0.9 * ((i * 7 + 3) % 13) / 13.0 for i, ca in enumerate(tables)}
    exact_marg = sum(table_prior[ca] * lik[ca] for ca in tables)

    rng = np.random.default_rng(12345)
    N_is = 20000
    is_vals = []
    lens = list(p_len.keys())
    l_probs = [p_len[x] for x in lens]
    for _ in range(N_is):
        L = int(rng.choice(lens, p=l_probs))
        pref = tuple(int(x) for x in rng.choice(6, size=L, replace=False, p=q)) if L > 0 else ()
        is_vals.append(lik[mk6(pref)])
    is_est = float(np.mean(is_vals))
    is_se = float(np.std(is_vals) / math.sqrt(N_is))
    assert abs(is_est - exact_marg) < 4.0 * is_se, f"IS mismatch: {is_est} vs {exact_marg} (se={is_se})"

    return {
        "alphabet_size": 6,
        "unique_canon_tables_L0_to_3": len(tables),
        "std_table_alias_prior_mass": round(table_prior["ABCDEF"], 6),
        "exact_prior_sum": round(total_prior, 12),
        "exact_marginal_lik": round(exact_marg, 6),
        "is_20k_est": round(is_est, 6),
        "is_20k_se": round(is_se, 6),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# 2. Train Source-Agnostic English Prefix Prior (6 Training Authors Only)
# ---------------------------------------------------------------------------

def train_english_prefix_prior() -> tuple[np.ndarray, dict[int, float]]:
    """Estimate letter frequencies in deduplicated word prefixes (len 4..12) from the
    6 training authors ONLY (zero K4 leakage).
    """
    manifest = json.loads(TP_MANIFEST_PATH.read_text(encoding="utf-8"))
    letter_cnt = np.ones(26, dtype=np.float64) * 1.0
    len_cnt = {L: 1.0 for L in range(4, 13)}
    seen_words: set[str] = set()

    for b in manifest["books"]:
        if b["split"] != "train":
            continue
        raw = (TP_CACHE_DIR / f"pg{b['pg_id']}.txt").read_text(encoding="utf-8", errors="replace")
        for w in tokenize_book(strip_pg_boilerplate(raw), "norm_default"):
            if 4 <= len(w) <= 16 and w not in seen_words:
                seen_words.add(w)
                uniq = list(dict.fromkeys(w))
                u_len = len(uniq)
                if 4 <= u_len <= 12:
                    len_cnt[u_len] += 1.0
                for ch in uniq:
                    letter_cnt[ord(ch) - 65] += 1.0

    q_letter = letter_cnt / letter_cnt.sum()
    tot_l = sum(len_cnt.values())
    p_len_4_12 = {L: v / tot_l for L, v in len_cnt.items()}
    assert abs(float(q_letter.sum()) - 1.0) < 1e-12
    assert abs(sum(p_len_4_12.values()) - 1.0) < 1e-12
    return q_letter, p_len_4_12


# ---------------------------------------------------------------------------
# 3. Exact Short-Prefix Enumeration (L_pref in 0..3) with Alias Multiplicity
# ---------------------------------------------------------------------------

def build_exact_short_prefix_catalog(q_letter: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Enumerate ALL distinct-letter prefixes of length 0..3 (1 + 26 + 650 + 15,600 = 16,277 prefixes),
    canonicalize by rotating 'A' to index 0, and accumulate exact generative prior probability
    for each unique canonical table (handling alias multiplicity explicitly!).
    """
    p_len = {0: 0.05, 1: 0.15, 2: 0.30, 3: 0.50}
    table_prob: dict[str, float] = {}
    table_alias_cnt: dict[str, int] = {}

    def _mk26(pref: tuple[int, ...]) -> str:
        used = set(pref)
        rest = [i for i in range(26) if i not in used]
        s = "".join(chr(65 + i) for i in list(pref) + rest)
        ia = s.index("A")
        return s[ia:] + s[:ia]

    for L, pl in p_len.items():
        if L == 0:
            ca = _mk26(())
            table_prob[ca] = table_prob.get(ca, 0.0) + pl
            table_alias_cnt[ca] = table_alias_cnt.get(ca, 0) + 1
        else:
            for pref in itertools.permutations(range(26), L):
                prob = pl
                rem = 1.0
                for sym in pref:
                    prob *= float(q_letter[sym]) / rem
                    rem -= float(q_letter[sym])
                ca = _mk26(pref)
                table_prob[ca] = table_prob.get(ca, 0.0) + prob
                table_alias_cnt[ca] = table_alias_cnt.get(ca, 0) + 1

    canons = sorted(table_prob.keys())
    M = len(canons)
    pos_arr = np.empty((M, 26), dtype=np.uint8)
    inv_arr = np.empty((M, 26), dtype=np.uint8)
    log_prior = np.empty(M, dtype=np.float64)
    for i, ca in enumerate(canons):
        log_prior[i] = math.log(table_prob[ca])
        for r, ch in enumerate(ca):
            az = ord(ch) - 65
            pos_arr[i, az] = r
            inv_arr[i, r] = az

    assert abs(sum(table_prob.values()) - 1.0) < 1e-11
    meta = {
        "total_prefixes_enumerated": 1 + 26 + 26 * 25 + 26 * 25 * 24,
        "unique_canon_tables": M,
        "std_table_alias_count": table_alias_cnt[STD_ALPHABET],
        "std_table_prior_mass": round(table_prob[STD_ALPHABET], 6),
        "max_alias_count": max(table_alias_cnt.values()),
    }
    return pos_arr, inv_arr, log_prior, meta


# ---------------------------------------------------------------------------
# 4. Posterior Predictive Evaluator with ESS & Actual Per-Letter ENE Marginals
# ---------------------------------------------------------------------------

def evaluate_weighted_posterior_with_per_letter_ene(
    pos_arr: np.ndarray,           # (M, 26)
    inv_arr: np.ndarray,           # (M, 26)
    log_prior_alpha: np.ndarray,   # (M,) log pi(alpha) (0.0 for uniform/IS draws)
    ct_bc_u8: np.ndarray,
    pt_bc_u8: np.ndarray,
    ct_ene_u8: np.ndarray,
    pt_ene_u8: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Compute exact weighted posterior w(h | BC) over all M x 3 x 26 hypotheses:
      - Effective Sample Size: ESS = (sum w)^2 / sum(w^2)
      - Key-language holdout BayesMix: (1/13) * log sum_h w(h|BC) P_eng(K_ENE | h)
      - Actual BC-only per-letter ENE plaintext predictive distribution q_j(p) (13x26)
        computed strictly from BC posterior weights & English key marginal BEFORE revealing ENE!
        Specifically, for each hypothesis h and ENE position j, knowing ct_ene[j] and P_eng_unigram(K)
        induces a per-letter plaintext distribution p_h(P_j = p | ct_ene[j]) = P_eng(K(ct_ene[j], p; h));
        averaging over w(h | BC) gives the exact BC-only per-letter ENE predictive distribution q_j(p)!
    """
    M = pos_arr.shape[0]
    p1_eng = np.exp(lp1)  # (26,) unigram English key distribution

    # Pass 1: compute max log_w_bc, log_Z, log_sum_w2 (for ESS), and log_num (for BayesMix)
    max_lw = -1e18
    lw_chunks_lse: list[float] = []
    lw2_chunks_lse: list[float] = []
    lnum_chunks_lse: list[float] = []

    best_j24 = -1e18

    # Store chunk summaries so Pass 2 for per-letter ENE marginals is exact & numerically stable
    for start in range(0, M, chunk_size):
        end = min(M, start + chunk_size)
        C = end - start
        pos_c = pos_arr[start:end]
        inv_c = inv_arr[start:end]
        lp_a = log_prior_alpha[start:end][:, None]  # (C, 1)
        row_idx = np.arange(C, dtype=np.int32)[:, None, None]

        c_bc = pos_c[:, ct_bc_u8].astype(np.int16)
        p_bc = pos_c[:, pt_bc_u8].astype(np.int16)
        c_ene = pos_c[:, ct_ene_u8].astype(np.int16)
        p_ene = pos_c[:, pt_ene_u8].astype(np.int16)

        for m_idx in range(3):
            if m_idx == 0:
                kb = (c_bc - p_bc)[:, None, :] - DELTAS_26
                ke = (c_ene - p_ene)[:, None, :] - DELTAS_26
            elif m_idx == 1:
                kb = (c_bc + p_bc)[:, None, :] - DELTAS_26
                ke = (c_ene + p_ene)[:, None, :] - DELTAS_26
            else:
                kb = (p_bc - c_bc)[:, None, :] + DELTAS_26
                ke = (p_ene - c_ene)[:, None, :] + DELTAS_26

            k_bc_az = inv_c[row_idx, kb % 26]
            k_ene_az = inv_c[row_idx, ke % 26]
            lpb = score_seq_trigram_batch(k_bc_az, lp1, lp2, lp3)    # (C, 26)
            lpe = score_seq_trigram_batch(k_ene_az, lp1, lp2, lp3)   # (C, 26)

            lw = lp_a + lpb
            m_w = float(lw.max())
            if m_w > max_lw:
                max_lw = m_w
            lw_chunks_lse.append(m_w + math.log(float(np.exp(lw - m_w).sum())))
            lw2_chunks_lse.append(2.0 * m_w + math.log(float(np.exp(2.0 * (lw - m_w)).sum())))

            lnum = lw + lpe
            m_n = float(lnum.max())
            lnum_chunks_lse.append(m_n + math.log(float(np.exp(lnum - m_n).sum())))

            j24_m = float((lpb + lpe).max()) / 24.0
            if j24_m > best_j24:
                best_j24 = j24_m

    mz = max(lw_chunks_lse)
    log_z = mz + math.log(sum(math.exp(x - mz) for x in lw_chunks_lse))
    m2 = max(lw2_chunks_lse)
    log_sum_w2 = m2 + math.log(sum(math.exp(x - m2) for x in lw2_chunks_lse))
    mn = max(lnum_chunks_lse)
    log_num = mn + math.log(sum(math.exp(x - mn) for x in lnum_chunks_lse))

    ess = math.exp(2.0 * log_z - log_sum_w2)
    bayes_mix_ene = (log_num - log_z) / 13.0

    # Pass 2: Compute exact BC-only per-letter ENE plaintext predictive distribution q_j(p) (13x26)
    # Using ONLY hypotheses with w(h|BC) > 1e-8 (capturing >99.9999% of posterior mass, fast & exact!)
    q_ene = np.zeros((13, 26), dtype=np.float64)
    mass_captured = 0.0
    all_p_26 = np.arange(26, dtype=np.int16)

    for start in range(0, M, chunk_size):
        end = min(M, start + chunk_size)
        C = end - start
        pos_c = pos_arr[start:end]
        inv_c = inv_arr[start:end]
        lp_a = log_prior_alpha[start:end][:, None]
        row_idx = np.arange(C, dtype=np.int32)[:, None, None]

        c_bc = pos_c[:, ct_bc_u8].astype(np.int16)
        p_bc = pos_c[:, pt_bc_u8].astype(np.int16)

        for m_idx in range(3):
            if m_idx == 0:
                kb = (c_bc - p_bc)[:, None, :] - DELTAS_26
            elif m_idx == 1:
                kb = (c_bc + p_bc)[:, None, :] - DELTAS_26
            else:
                kb = (p_bc - c_bc)[:, None, :] + DELTAS_26
            k_bc_az = inv_c[row_idx, kb % 26]
            lpb = score_seq_trigram_batch(k_bc_az, lp1, lp2, lp3)
            w = np.exp(lp_a + lpb - log_z)  # normalized posterior weights (C, 26)
            mask = w > 1e-7
            if not np.any(mask):
                continue
            ci_arr, di_arr = np.nonzero(mask)
            w_sel = w[ci_arr, di_arr]
            mass_captured += float(w_sel.sum())

            # Vectorized per-letter plaintext prediction for selected hypotheses
            for idx_k in range(len(ci_arr)):
                ci = int(ci_arr[idx_k])
                di = int(di_arr[idx_k])
                wk = float(w_sel[idx_k])
                p_map = pos_c[ci]
                inv_map = inv_c[ci]
                c_e = p_map[ct_ene_u8].astype(np.int16)  # (13,)
                p_ranks = p_map[all_p_26].astype(np.int16)  # (26,)
                if m_idx == 0:
                    k_mat = (c_e[:, None] - p_ranks[None, :] - di) % 26
                elif m_idx == 1:
                    k_mat = (c_e[:, None] + p_ranks[None, :] - di) % 26
                else:
                    k_mat = (p_ranks[None, :] - c_e[:, None] + di) % 26
                k_az_mat = inv_map[k_mat]  # (13, 26)
                q_ene += wk * p1_eng[k_az_mat]

    # Renormalize q_ene rows (for any tiny tail < 1e-7)
    row_sums = q_ene.sum(axis=1, keepdims=True)
    q_ene = np.where(row_sums > 0, q_ene / np.maximum(row_sums, 1e-15), 1.0 / 26.0)
    # Evaluate untouched ENE plaintext under q_ene
    bits_per_letter = -sum(math.log2(max(float(q_ene[j, int(pt_ene_u8[j])]), 1e-12)) for j in range(13)) / 13.0
    map_pred = np.argmax(q_ene, axis=1)
    map_hits = int(np.sum(map_pred == pt_ene_u8))

    return {
        "n_hypotheses": M * 3 * 26,
        "ess": round(ess, 3),
        "posterior_mass_captured_pass2": round(mass_captured, 6),
        "bayes_mix_key_ll_ene": round(bayes_mix_ene, 5),
        "bc_only_per_letter_ene_bits": round(bits_per_letter, 4),
        "bc_only_per_letter_ene_map_hits": map_hits,
        "unranked_joint24_max_ll": round(best_j24, 5),
    }


def sample_prefix_prior_alphabets(
    n_draws: int,
    q_letter: np.ndarray,
    p_len_4_12: dict[int, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw `n_draws` independent keyword-mixed canonical alphabets from the source-agnostic
    prefix prior (L_pref in 4..12, sequential without-replacement prefix letters from q_letter).
    """
    rng = np.random.default_rng(seed)
    lens = np.array(sorted(p_len_4_12.keys()), dtype=np.int32)
    l_probs = np.array([p_len_4_12[int(x)] for x in lens], dtype=np.float64)
    l_probs /= l_probs.sum()

    drawn_lens = rng.choice(lens, size=n_draws, p=l_probs)
    pos_arr = np.empty((n_draws, 26), dtype=np.uint8)
    inv_arr = np.empty((n_draws, 26), dtype=np.uint8)

    # Fast vectorized Gumbel-top-k trick for weighted sampling without replacement!
    # Sorting -(log(q) + Gumbel(0,1)) gives exact sequential sampling without replacement!
    log_q = np.log(q_letter)[None, :]  # (1, 26)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=(n_draws, 26))
    gumbel = -np.log(-np.log(u))
    keys = -(log_q + gumbel)
    order = np.argsort(keys, axis=1)  # (n_draws, 26) exact without-replacement order!

    all_26 = np.arange(26, dtype=np.uint8)
    for i in range(n_draws):
        L = int(drawn_lens[i])
        pref = order[i, :L]
        # Build 26-letter alphabet: pref followed by remaining letters in ascending order
        mask = np.ones(26, dtype=bool)
        mask[pref] = False
        seq = np.concatenate([pref.astype(np.uint8), all_26[mask]])
        # Canonicalize: rotate 0 ('A') to index 0
        ia = int(np.flatnonzero(seq == 0)[0])
        canon = np.roll(seq, -ia)
        inv_arr[i] = canon
        pos_arr[i, canon] = all_26
    return pos_arr, inv_arr


def main() -> None:
    t0 = time.perf_counter()

    # 1. 6-letter complete-enumeration oracle
    oracle6 = verify_6letter_prefix_oracle()
    print("[oracle-6] PASS:", oracle6)

    # 2. Train disjoint 2nd-order English LM & source-agnostic prefix prior (6 train authors only)
    lp1, lp2, lp3, eval_contig = train_disjoint_english_trigram()
    q_letter, p_len_4_12 = train_english_prefix_prior()
    print("[prior] Trained source-agnostic prefix prior on 6 training authors.")

    cb_k4, pb_k4, ce_k4, pe_k4 = ct_to_crib_u8(K4_CIPHERTEXT)
    rng_null = random.Random(0x524F555445324E31)
    k4_buf = list(K4_CIPHERTEXT)
    shuffles_100 = []
    for _ in range(100):
        b = k4_buf.copy()
        rng_null.shuffle(b)
        shuffles_100.append("".join(b))
    shuffles_30 = shuffles_100[:30]

    # -------------------------------------------------------------------------
    # Tier A: Exact Lossless Enumeration for Short Canonical Prefixes (L_pref <= 3)
    # -------------------------------------------------------------------------
    ts_a = time.perf_counter()
    sp_pos, sp_inv, sp_log_prior, sp_meta = build_exact_short_prefix_catalog(q_letter)
    sp_unif_prior = np.zeros(len(sp_log_prior), dtype=np.float64)  # table-uniform

    obs_a_pref = evaluate_weighted_posterior_with_per_letter_ene(
        sp_pos, sp_inv, sp_log_prior, cb_k4, pb_k4, ce_k4, pe_k4, lp1, lp2, lp3
    )
    obs_a_unif = evaluate_weighted_posterior_with_per_letter_ene(
        sp_pos, sp_inv, sp_unif_prior, cb_k4, pb_k4, ce_k4, pe_k4, lp1, lp2, lp3
    )

    def _null_a(ct: str) -> tuple[float, float, float]:
        cb, pb, ce, pe = ct_to_crib_u8(ct)
        r = evaluate_weighted_posterior_with_per_letter_ene(
            sp_pos, sp_inv, sp_log_prior, cb, pb, ce, pe, lp1, lp2, lp3
        )
        return r["bayes_mix_key_ll_ene"], r["bc_only_per_letter_ene_bits"], r["unranked_joint24_max_ll"]

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        na_outs = list(ex.map(_null_a, shuffles_100))

    na_mix = np.array([x[0] for x in na_outs])
    na_bits = np.array([x[1] for x in na_outs])
    na_j24 = np.array([x[2] for x in na_outs])
    tier_a_res = {
        "catalog_meta": sp_meta,
        "k4_prefix_weighted": obs_a_pref,
        "k4_table_uniform": obs_a_unif,
        "matched_null_100_prefix_weighted": {
            "p_bayes_mix": round(float((np.sum(na_mix >= obs_a_pref["bayes_mix_key_ll_ene"]) + 1) / 101.0), 4),
            "p_per_letter_bits_le": round(float((np.sum(na_bits <= obs_a_pref["bc_only_per_letter_ene_bits"]) + 1) / 101.0), 4),
            "p_j24": round(float((np.sum(na_j24 >= obs_a_pref["unranked_joint24_max_ll"]) + 1) / 101.0), 4),
            "null_bits_mean": round(float(na_bits.mean()), 4),
            "null_mix_q99": round(float(np.quantile(na_mix, 0.99)), 4),
        },
        "elapsed_sec": round(time.perf_counter() - ts_a, 2),
    }
    print(
        f"[Tier A Exact L<=3] tables={sp_meta['unique_canon_tables']:,} | "
        f"ESS={obs_a_pref['ess']:.1f} | Mix={obs_a_pref['bayes_mix_key_ll_ene']:.4f} "
        f"(p={tier_a_res['matched_null_100_prefix_weighted']['p_bayes_mix']:.4f}) | "
        f"ENE_bits={obs_a_pref['bc_only_per_letter_ene_bits']:.4f} "
        f"(null={tier_a_res['matched_null_100_prefix_weighted']['null_bits_mean']:.4f}) | {tier_a_res['elapsed_sec']}s"
    )

    # -------------------------------------------------------------------------
    # Tier B: Independent-Prior IS for Long Prefixes (L_pref in 4..12, N=100,000 x 2 seeds)
    # -------------------------------------------------------------------------
    ts_b = time.perf_counter()
    N_DRAWS = 100000
    lp_zero = np.zeros(N_DRAWS, dtype=np.float64)  # already drawn from prior!

    pos_A, inv_A = sample_prefix_prior_alphabets(N_DRAWS, q_letter, p_len_4_12, seed=0x524F555445324131)
    pos_B, inv_B = sample_prefix_prior_alphabets(N_DRAWS, q_letter, p_len_4_12, seed=0x524F555445324232)

    obs_b_A = evaluate_weighted_posterior_with_per_letter_ene(
        pos_A, inv_A, lp_zero, cb_k4, pb_k4, ce_k4, pe_k4, lp1, lp2, lp3
    )
    obs_b_B = evaluate_weighted_posterior_with_per_letter_ene(
        pos_B, inv_B, lp_zero, cb_k4, pb_k4, ce_k4, pe_k4, lp1, lp2, lp3
    )

    def _null_b(ct: str) -> tuple[float, float, float]:
        cb, pb, ce, pe = ct_to_crib_u8(ct)
        r = evaluate_weighted_posterior_with_per_letter_ene(
            pos_A, inv_A, lp_zero, cb, pb, ce, pe, lp1, lp2, lp3
        )
        return r["bayes_mix_key_ll_ene"], r["bc_only_per_letter_ene_bits"], r["unranked_joint24_max_ll"]

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        nb_outs = list(ex.map(_null_b, shuffles_30))

    nb_mix = np.array([x[0] for x in nb_outs])
    nb_bits = np.array([x[1] for x in nb_outs])
    nb_j24 = np.array([x[2] for x in nb_outs])
    thresh_b_mix = float(np.quantile(nb_mix, 0.95))  # 30 nulls -> report 95% / max threshold cleanly
    thresh_b_max_mix = float(nb_mix.max())

    # Out-of-sample power check on 20 unlisted single words & 20 unlisted two-word phrases (natural prose!)
    pt_pool = eval_contig["wells_worlds"] + eval_contig["stevenson_treasure"]
    rk_pool = eval_contig["smith_tut"] + eval_contig["buchan_39steps"]
    all_dict_words = [w.strip().upper() for w in DICT_PATH.read_text().splitlines() if w.strip()]
    rng_pos = random.Random(0x524F555445325031)

    unlisted_power: dict[str, Any] = {}
    for pkind in ("unlisted_single_words", "unlisted_two_word_phrases"):
        hits_q95 = 0
        hits_max = 0
        bits_list = []
        ess_list = []
        for k in range(20):
            pt_base = list(pt_pool[2000 + k * 210 : 2000 + k * 210 + N_K4])
            pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_base[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_base)
            rk = rk_pool[2000 + k * 210 : 2000 + k * 210 + N_K4]
            if pkind == "unlisted_single_words":
                kw = rng_pos.choice(all_dict_words)
            else:
                kw = rng_pos.choice(all_dict_words)[:6] + rng_pos.choice(all_dict_words)[:6]
            ca = canon_alphabet(make_keyed_alphabet(kw))
            m_idx = k % 3
            delta = (k * 7) % 26
            ct = encrypt_keyed_tableau(pt, rk, ca, MODE_NAMES[m_idx], delta, key_role="same_alpha")
            cb, pb, ce, pe = ct_to_crib_u8(ct)
            r = evaluate_weighted_posterior_with_per_letter_ene(
                pos_A, inv_A, lp_zero, cb, pb, ce, pe, lp1, lp2, lp3
            )
            if r["bayes_mix_key_ll_ene"] >= thresh_b_mix:
                hits_q95 += 1
            if r["bayes_mix_key_ll_ene"] >= thresh_b_max_mix:
                hits_max += 1
            bits_list.append(r["bc_only_per_letter_ene_bits"])
            ess_list.append(r["ess"])
        unlisted_power[pkind] = {
            "n_trials": 20,
            "tpr_at_null95": round(hits_q95 / 20.0, 4),
            "tpr_at_null_max": round(hits_max / 20.0, 4),
            "mean_ene_bits": round(float(np.mean(bits_list)), 4),
            "mean_ess": round(float(np.mean(ess_list)), 2),
        }

    tier_b_res = {
        "n_prior_draws_per_rep": N_DRAWS,
        "hypotheses_per_rep": N_DRAWS * 3 * 26,
        "k4_repA": obs_b_A,
        "k4_repB": obs_b_B,
        "replicate_abs_diff_bayes_mix": round(abs(obs_b_A["bayes_mix_key_ll_ene"] - obs_b_B["bayes_mix_key_ll_ene"]), 5),
        "replicate_abs_diff_ene_bits": round(abs(obs_b_A["bc_only_per_letter_ene_bits"] - obs_b_B["bc_only_per_letter_ene_bits"]), 5),
        "matched_null_30": {
            "p_bayes_mix_repA": round(float((np.sum(nb_mix >= obs_b_A["bayes_mix_key_ll_ene"]) + 1) / 31.0), 4),
            "p_per_letter_bits_le_repA": round(float((np.sum(nb_bits <= obs_b_A["bc_only_per_letter_ene_bits"]) + 1) / 31.0), 4),
            "p_j24_repA": round(float((np.sum(nb_j24 >= obs_b_A["unranked_joint24_max_ll"]) + 1) / 31.0), 4),
            "null_bits_mean": round(float(nb_bits.mean()), 4),
            "null_mix_q95": round(thresh_b_mix, 4),
            "null_mix_max": round(thresh_b_max_mix, 4),
        },
        "unlisted_positive_power": unlisted_power,
        "elapsed_sec": round(time.perf_counter() - ts_b, 2),
    }
    print(
        f"[Tier B IS L=4..12] N={N_DRAWS:,} x 2 reps | "
        f"ESS(A/B)={obs_b_A['ess']:.1f}/{obs_b_B['ess']:.1f} | "
        f"Mix(A/B)={obs_b_A['bayes_mix_key_ll_ene']:.4f}/{obs_b_B['bayes_mix_key_ll_ene']:.4f} "
        f"(p={tier_b_res['matched_null_30']['p_bayes_mix_repA']:.4f}) | "
        f"ENE_bits(A/B)={obs_b_A['bc_only_per_letter_ene_bits']:.4f}/{obs_b_B['bc_only_per_letter_ene_bits']:.4f} | "
        f"unlisted_power={unlisted_power} | {tier_b_res['elapsed_sec']}s"
    )

    out = {
        "protocol_ref": "experiments/running_key_followup/alphabet_generalization/PROTOCOL.md",
        "max_threads": MAX_THREADS,
        "oracle_6letter": oracle6,
        "tier_a_exact_short_prefix_L0_to_3": tier_a_res,
        "tier_b_long_prefix_IS_L4_to_12": tier_b_res,
        "cost_accounting": {
            "computational_wall_sec": round(time.perf_counter() - t0, 2),
            "computational_threads": MAX_THREADS,
            "hand_operation_cost_per_97char_msg": {
                "alphabet_construction_writes": 26,
                "alphabet_dedup_checks": "10-20 for 1-2 word keyword",
                "tableau_lookups": 97,
                "ciphertext_writes": 97,
            },
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['cost_accounting']['computational_wall_sec']}s")


if __name__ == "__main__":
    main()
