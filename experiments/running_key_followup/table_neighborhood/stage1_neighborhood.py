#!/usr/bin/env python3
"""Stage 1: Exact-Likelihood Adjacent-Swap Table Neighborhood Mixture & Paired Benchmark.

Follows experiments/running_key_followup/table_neighborhood/PROTOCOL.md.
Strictly <= 2 compute threads. Writes stage1_results.json under table_neighborhood/.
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
from experiments.running_key_followup.alphabet_generalization.route1_distance_bins import wilson_ci_95

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "stage1_results.json"
MAX_THREADS = 2


# ---------------------------------------------------------------------------
# 1. Toy 5-Letter All-Permutation Oracle & Unused-BC Swap Verification
# ---------------------------------------------------------------------------

def verify_5letter_oracle_and_unused_swap() -> dict[str, Any]:
    """Verify on 5-letter alphabet A..E (5! = 120):
      1. Exact roundtrip encryption/decryption for clean and 1-adjacent-swap tables.
      2. Exact neighborhood prior normalization and marginal likelihood vs brute-force enumeration.
      3. Swapping an adjacent pair containing a letter UNUSED in BC still alters the implied BC keystream!
    """
    alpha5 = "ABCDE"
    center = "BACDE"  # canonicalized: "ACDEB"
    i_a = center.index("A")
    c_can = center[i_a:] + center[:i_a]  # "ACDEB"

    # Build 1 clean + 5 cyclic adjacent swaps
    def swap_adj(a: str, s: int) -> str:
        lst = list(a)
        n = len(lst)
        lst[s], lst[(s + 1) % n] = lst[(s + 1) % n], lst[s]
        out = "".join(lst)
        ia = out.index("A")
        return out[ia:] + out[:ia]

    prior: dict[str, float] = {c_can: 0.50}
    for s in range(5):
        sw = swap_adj(c_can, s)
        prior[sw] = prior.get(sw, 0.0) + 0.50 / 5.0
    assert abs(sum(prior.values()) - 1.0) < 1e-12

    # Roundtrip + unused-in-BC letter swap demonstration:
    # Suppose BC uses only A, B, C, D (letter 'E' is NEVER in BC PT or BC CT!)
    bc_pt = "ABCD"
    bc_ct = "BADC"
    # Clean table c_can = "ACDEB": 'D' is at index 2, 'E' is at index 3.
    # Swap s=2 exchanges 'D' and 'E' -> sw = "ACEDB"!
    sw_unused = swap_adj(c_can, 2)  # "ACEDB"
    assert "E" not in bc_pt and "E" not in bc_ct

    def rec_key5(ct: str, pt: str, tbl: str) -> str:
        mp = {ch: i for i, ch in enumerate(tbl)}
        return "".join(tbl[(mp[c] - mp[p]) % 5] for c, p in zip(ct, pt))

    k_clean = rec_key5(bc_ct, bc_pt, c_can)
    k_swapped = rec_key5(bc_ct, bc_pt, sw_unused)
    assert k_clean != k_swapped, "Swapping unused letter E with used letter D MUST alter implied BC keystream!"

    # Check exact marginal likelihood against brute-force enumeration over all 5!=120 perms (subset = prior)
    p5 = np.array([0.30, 0.25, 0.20, 0.15, 0.10], dtype=np.float64)
    marg_exact = 0.0
    for tbl, pr in prior.items():
        k = rec_key5(bc_ct, bc_pt, tbl)
        lik = 1.0
        for ch in k:
            lik *= float(p5[ord(ch) - 65])
        marg_exact += pr * lik

    # Independent check iterating all 5!=120 perms with indicator for membership in prior
    marg_all120 = 0.0
    for perm in itertools.permutations(alpha5):
        s_p = "".join(perm)
        if s_p[0] != "A":
            continue
        if s_p in prior:
            k = rec_key5(bc_ct, bc_pt, s_p)
            lik = math.prod(float(p5[ord(ch) - 65]) for ch in k)
            marg_all120 += prior[s_p] * lik
    assert abs(marg_exact - marg_all120) < 1e-12

    return {
        "toy_alphabet_size": 5,
        "unique_neighborhood_tables": len(prior),
        "prior_sum": round(sum(prior.values()), 12),
        "unused_letter_in_bc": "E",
        "implied_key_clean": k_clean,
        "implied_key_after_swapping_D_E": k_swapped,
        "unused_letter_altered_keystream": (k_clean != k_swapped),
        "marginal_lik_match_all120": round(marg_exact, 10),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# 2. Exact Neighborhood Catalog Construction (with Cyclic Quotient & Alias Prior)
# ---------------------------------------------------------------------------

def swap_adjacent_cyclic(canon_alpha: str, s: int) -> str:
    lst = list(canon_alpha)
    lst[s], lst[(s + 1) % 26] = lst[(s + 1) % 26], lst[s]
    return canon_alphabet("".join(lst))


def build_neighborhood_catalog(
    center_canons: list[str],
    p_clean: float = 0.50,
) -> dict[str, Any]:
    """Build deduplicated neighborhood catalog over M canonical centers:
      Each center contributes:
        - clean table (prior p_clean / M)
        - 26 cyclic adjacent swaps (prior (1 - p_clean) / (26 * M) each)
      Accumulates exact generative prior mass on any duplicate canonical table.
    """
    M = len(center_canons)
    table_prior: dict[str, float] = {}
    table_parents: dict[str, set[int]] = {}

    for c_idx, ca in enumerate(center_canons):
        table_prior[ca] = table_prior.get(ca, 0.0) + p_clean / M
        table_parents.setdefault(ca, set()).add(c_idx)
        for s in range(26):
            sw = swap_adjacent_cyclic(ca, s)
            table_prior[sw] = table_prior.get(sw, 0.0) + (1.0 - p_clean) / (26.0 * M)
            table_parents.setdefault(sw, set()).add(c_idx)

    total_p = sum(table_prior.values())
    assert abs(total_p - 1.0) < 1e-11

    canons = sorted(table_prior.keys())
    U = len(canons)
    pos_arr = np.empty((U, 26), dtype=np.uint8)
    inv_arr = np.empty((U, 26), dtype=np.uint8)
    log_prior = np.empty(U, dtype=np.float64)
    canon_to_idx: dict[str, int] = {}
    parents_list: list[set[int]] = []

    for i, ca in enumerate(canons):
        canon_to_idx[ca] = i
        log_prior[i] = math.log(table_prior[ca])
        parents_list.append(table_parents[ca])
        for r, ch in enumerate(ca):
            az = ord(ch) - 65
            pos_arr[i, az] = r
            inv_arr[i, r] = az

    return {
        "n_centers": M,
        "raw_tables": 27 * M,
        "unique_canon_tables": U,
        "duplicates_collapsed": 27 * M - U,
        "prior_sum": round(total_p, 12),
        "canons": canons,
        "canon_to_idx": canon_to_idx,
        "parents_list": parents_list,
        "pos_arr": pos_arr,
        "inv_arr": inv_arr,
        "log_prior": log_prior,
    }


def build_flat_catalog(canons: list[str]) -> dict[str, Any]:
    U = len(canons)
    pos_arr = np.empty((U, 26), dtype=np.uint8)
    inv_arr = np.empty((U, 26), dtype=np.uint8)
    log_prior = np.full(U, -math.log(U), dtype=np.float64)
    canon_to_idx = {ca: i for i, ca in enumerate(canons)}
    for i, ca in enumerate(canons):
        for r, ch in enumerate(ca):
            az = ord(ch) - 65
            pos_arr[i, az] = r
            inv_arr[i, r] = az
    return {
        "n_centers": U,
        "unique_canon_tables": U,
        "canons": canons,
        "canon_to_idx": canon_to_idx,
        "parents_list": [{i} for i in range(U)],
        "pos_arr": pos_arr,
        "inv_arr": inv_arr,
        "log_prior": log_prior,
    }


# ---------------------------------------------------------------------------
# 3. Exact Selection-Free Posterior Evaluator (Entropy, Coverage, Parent/Edit ID, ENE Bits)
# ---------------------------------------------------------------------------

def evaluate_catalog_full(
    cat: dict[str, Any],
    ct_bc_u8: np.ndarray,
    pt_bc_u8: np.ndarray,
    ct_ene_u8: np.ndarray,
    pt_ene_u8: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    true_parent_idx: int | None = None,
    true_table_canon: str | None = None,
    compute_ene_bits: bool = True,
) -> dict[str, Any]:
    """Exact selection-free posterior over cat['unique_canon_tables'] x 3 x 26 hypotheses.
    Computes:
      - bayes_mix_key_ll_ene (selection-free key-language holdout)
      - bc_only_per_letter_ene_bits (actual BC-only held-out ENE plaintext cross-entropy)
      - posterior_entropy_nats (over table marginals)
      - parent_recovery (top-1 parent center by BC posterior mass)
      - exact_edit_recovery (top-1 exact table by BC posterior mass)
      - credible_95_covers_true_table (whether true table lies in 95% BC credible set)
      - unranked_joint24_max_ll (separate retrospective diagnostic)
    """
    pos_arr = cat["pos_arr"]
    inv_arr = cat["inv_arr"]
    log_prior = cat["log_prior"]
    U = pos_arr.shape[0]
    row_idx = np.arange(U, dtype=np.int32)[:, None, None]
    p1_eng = np.exp(lp1)

    c_bc = pos_arr[:, ct_bc_u8].astype(np.int16)
    p_bc = pos_arr[:, pt_bc_u8].astype(np.int16)
    c_ene = pos_arr[:, ct_ene_u8].astype(np.int16)
    p_ene = pos_arr[:, pt_ene_u8].astype(np.int16)

    # Store per-(mode, table, delta) log_w = log_prior(table) + logp_bc
    all_lw = np.empty((3, U, 26), dtype=np.float64)
    all_lpe = np.empty((3, U, 26), dtype=np.float64)
    best_j24 = -1e18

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
        k_bc_az = inv_arr[row_idx, kb % 26]
        k_ene_az = inv_arr[row_idx, ke % 26]
        lpb = score_seq_trigram_batch(k_bc_az, lp1, lp2, lp3)
        lpe = score_seq_trigram_batch(k_ene_az, lp1, lp2, lp3)
        all_lw[m_idx] = log_prior[:, None] + lpb
        all_lpe[m_idx] = lpe
        j24_m = float((lpb + lpe).max()) / 24.0
        if j24_m > best_j24:
            best_j24 = j24_m

    max_lw = float(all_lw.max())
    w_unnorm = np.exp(all_lw - max_lw)
    z_sum = float(w_unnorm.sum())
    log_z = max_lw + math.log(z_sum)
    w = w_unnorm / z_sum  # (3, U, 26), sums to 1.0

    # Key-language holdout BayesMix
    all_lnum = all_lw + all_lpe
    max_ln = float(all_lnum.max())
    log_num = max_ln + math.log(float(np.exp(all_lnum - max_ln).sum()))
    bayes_mix_ene = (log_num - log_z) / 13.0

    # Table-level marginal posterior (U,)
    w_table = w.sum(axis=(0, 2))
    pos_w = w_table[w_table > 0]
    post_entropy = float(-np.sum(pos_w * np.log(pos_w)))

    # Parent & exact edit recovery + 95% credible set coverage (BC-only!)
    top1_table_idx = int(np.argmax(w_table))
    parent_rec = False
    edit_rec = False
    cov_95 = False
    if true_parent_idx is not None:
        # Aggregate posterior mass per parent center
        p_mass: dict[int, float] = {}
        for ti in np.flatnonzero(w_table > 1e-6):
            wt = float(w_table[ti])
            for pid in cat["parents_list"][int(ti)]:
                p_mass[pid] = p_mass.get(pid, 0.0) + wt
        if p_mass:
            best_parent = max(p_mass.items(), key=lambda kv: kv[1])[0]
            parent_rec = (best_parent == true_parent_idx)
    if true_table_canon is not None and true_table_canon in cat["canon_to_idx"]:
        true_ti = cat["canon_to_idx"][true_table_canon]
        edit_rec = (top1_table_idx == true_ti)
        # 95% credible set: smallest set of tables whose cumulative posterior mass >= 0.95
        order_t = np.argsort(-w_table)
        cum = np.cumsum(w_table[order_t])
        cutoff = int(np.searchsorted(cum, 0.95)) + 1
        cov_95 = bool(true_ti in order_t[:cutoff])

    # Actual BC-only per-letter ENE plaintext predictive distribution q_j(p) (13x26)
    ene_bits = math.log2(26.0)
    if compute_ene_bits:
        q_ene = np.zeros((13, 26), dtype=np.float64)
        all_p_26 = np.arange(26, dtype=np.int16)
        mi_arr, ti_arr, di_arr = np.nonzero(w > 1e-6)
        w_sel = w[mi_arr, ti_arr, di_arr]
        for idx_k in range(len(mi_arr)):
            mi = int(mi_arr[idx_k])
            ti = int(ti_arr[idx_k])
            di = int(di_arr[idx_k])
            wk = float(w_sel[idx_k])
            pm = pos_arr[ti]
            im = inv_arr[ti]
            c_e = pm[ct_ene_u8].astype(np.int16)
            p_r = pm[all_p_26].astype(np.int16)
            if mi == 0:
                km = (c_e[:, None] - p_r[None, :] - di) % 26
            elif mi == 1:
                km = (c_e[:, None] + p_r[None, :] - di) % 26
            else:
                km = (p_r[None, :] - c_e[:, None] + di) % 26
            q_ene += wk * p1_eng[im[km]]
        rs = q_ene.sum(axis=1, keepdims=True)
        q_ene = np.where(rs > 0, q_ene / np.maximum(rs, 1e-15), 1.0 / 26.0)
        ene_bits = -sum(math.log2(max(float(q_ene[j, int(pt_ene_u8[j])]), 1e-12)) for j in range(13)) / 13.0

    return {
        "bayes_mix_key_ll_ene": round(bayes_mix_ene, 5),
        "bc_only_per_letter_ene_bits": round(ene_bits, 4),
        "posterior_entropy_nats": round(post_entropy, 4),
        "parent_recovery_bc": parent_rec,
        "exact_edit_recovery_bc": edit_rec,
        "credible_95_covers_true": cov_95,
        "unranked_joint24_max_ll": round(best_j24, 5),
    }


def run_null_suite(
    cat: dict[str, Any],
    shuffles: list[str],
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def _one(ct: str) -> tuple[float, float, float]:
        cb, pb, ce, pe = ct_to_crib_u8(ct)
        r = evaluate_catalog_full(cat, cb, pb, ce, pe, lp1, lp2, lp3, compute_ene_bits=False)
        return r["bayes_mix_key_ll_ene"], r["unranked_joint24_max_ll"], r["posterior_entropy_nats"]

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        outs = list(ex.map(_one, shuffles))
    return (
        np.array([x[0] for x in outs], dtype=np.float64),
        np.array([x[1] for x in outs], dtype=np.float64),
        np.array([x[2] for x in outs], dtype=np.float64),
    )


def main() -> None:
    t0 = time.perf_counter()

    # 1. Toy 5-letter oracle + unused-BC swap verification
    oracle5 = verify_5letter_oracle_and_unused_swap()
    print("[oracle-5] PASS:", oracle5)

    # 2. Disjoint 2nd-order English LM + 4 eval authors
    lp1, lp2, lp3, eval_contig = train_disjoint_english_trigram()
    eval_authors = ["smith_tut", "wells_worlds", "stevenson_treasure", "buchan_39steps"]

    # 3. Build frozen center catalogs
    kry_can = [canon_alphabet(KRYPTOS_ALPHABET)]
    sc_rep, sc_can, _, _ = build_dedup_catalog(SCULPTURE_KEYWORDS)
    sc_set = set(sc_can)

    all_dict_words = [w.strip().upper() for w in DICT_PATH.read_text().splitlines() if w.strip()]
    full_rep, full_can, _, _ = build_dedup_catalog(all_dict_words)
    rng_cat = random.Random(0x4E45494748423230)
    disjoint_can = [ca for ca in full_can if ca not in sc_set]
    rng_cat.shuffle(disjoint_can)

    d200_centers = disjoint_can[:200]
    cat_kry_nb = build_neighborhood_catalog(kry_can)
    cat_sc_nb = build_neighborhood_catalog(sc_can)
    cat_d200_parent = build_flat_catalog(d200_centers)
    cat_d200_nb = build_neighborhood_catalog(d200_centers)
    # Same-size unrelated negative dictionary (strictly disjoint from d200_nb!)
    nb_set = set(cat_d200_nb["canons"])
    unrelated_pool = [ca for ca in disjoint_can[200:] if ca not in nb_set]
    cat_unrelated_same_size = build_flat_catalog(unrelated_pool[: cat_d200_nb["unique_canon_tables"]])
    unseen_centers = unrelated_pool[cat_d200_nb["unique_canon_tables"] : cat_d200_nb["unique_canon_tables"] + 100]

    print(
        f"[catalogs] kryptos_nb={cat_kry_nb['unique_canon_tables']} | "
        f"sculpture_nb={cat_sc_nb['unique_canon_tables']} (raw {cat_sc_nb['raw_tables']}, dup {cat_sc_nb['duplicates_collapsed']}) | "
        f"d200_nb={cat_d200_nb['unique_canon_tables']} (raw {cat_d200_nb['raw_tables']}, dup {cat_d200_nb['duplicates_collapsed']}) | "
        f"unrelated_same_size={cat_unrelated_same_size['unique_canon_tables']}"
    )

    # 4. Historical KRYPTOS positive plaintext control (10 disjoint passages, clean and 1-swap)
    kry_sw = swap_adjacent_cyclic(kry_can[0], 5)
    kry_c_cov = kry_s_cov = 0
    kry_c_mix = []
    kry_s_mix = []
    for k_i in range(10):
        pt_ctrl = list(eval_contig["wells_worlds"][1000 + k_i * 300 : 1000 + k_i * 300 + N_K4])
        pt_ctrl[ENE_START : ENE_START + 13] = list(ENE_WORD)
        pt_ctrl[BC_START : BC_START + 11] = list(BC_WORD)
        rk_ctrl = eval_contig["smith_tut"][1000 + k_i * 300 : 1000 + k_i * 300 + N_K4]
        ct_kc = encrypt_keyed_tableau("".join(pt_ctrl), rk_ctrl, kry_can[0], "vigenere", 0)
        ct_ks = encrypt_keyed_tableau("".join(pt_ctrl), rk_ctrl, kry_sw, "vigenere", 0)
        ev_c = evaluate_catalog_full(cat_kry_nb, *ct_to_crib_u8(ct_kc), lp1, lp2, lp3, true_parent_idx=0, true_table_canon=kry_can[0])
        ev_s = evaluate_catalog_full(cat_kry_nb, *ct_to_crib_u8(ct_ks), lp1, lp2, lp3, true_parent_idx=0, true_table_canon=kry_sw)
        kry_c_cov += int(ev_c["credible_95_covers_true"])
        kry_s_cov += int(ev_s["credible_95_covers_true"])
        kry_c_mix.append(ev_c["bayes_mix_key_ll_ene"])
        kry_s_mix.append(ev_s["bayes_mix_key_ll_ene"])
    assert kry_c_cov >= 8 and kry_s_cov >= 8, f"KRYPTOS control coverage too low: {kry_c_cov}/10, {kry_s_cov}/10"
    ev_kry_c = {"cov95_10": kry_c_cov, "mean_bayes_mix": round(float(np.mean(kry_c_mix)), 4)}
    ev_kry_s = {"cov95_10": kry_s_cov, "mean_bayes_mix": round(float(np.mean(kry_s_mix)), 4)}
    print("[kryptos-ctrl] clean:", ev_kry_c, "| swap:", ev_kry_s)

    # 5. Matched Nulls (200 full-C shuffles) for all catalogs
    rng_null = random.Random(0x4E424E554C4C3230)
    k4_buf = list(K4_CIPHERTEXT)
    shuffles_200 = []
    for _ in range(200):
        b = k4_buf.copy()
        rng_null.shuffle(b)
        shuffles_200.append("".join(b))

    ts_n = time.perf_counter()
    n_p_mix, n_p_j24, _ = run_null_suite(cat_d200_parent, shuffles_200, lp1, lp2, lp3)
    n_nb_mix, n_nb_j24, _ = run_null_suite(cat_d200_nb, shuffles_200, lp1, lp2, lp3)
    n_un_mix, n_un_j24, _ = run_null_suite(cat_unrelated_same_size, shuffles_200, lp1, lp2, lp3)
    print(f"[nulls-200] Done in {time.perf_counter() - ts_n:.2f}s | q99(parent/nb/unrel)={np.quantile(n_p_mix,0.99):.3f}/{np.quantile(n_nb_mix,0.99):.3f}/{np.quantile(n_un_mix,0.99):.3f}")

    thresholds = {
        "parent_only": {"mix": float(np.quantile(n_p_mix, 0.99)), "j24": float(np.quantile(n_p_j24, 0.99))},
        "edit_marginalized_neighborhood": {"mix": float(np.quantile(n_nb_mix, 0.99)), "j24": float(np.quantile(n_nb_j24, 0.99))},
        "same_size_unrelated_dict": {"mix": float(np.quantile(n_un_mix, 0.99)), "j24": float(np.quantile(n_un_j24, 0.99))},
    }

    # 6. Matched Paired Benchmark (60 pairs = 4 eval authors x 15 pairs x 5 conditions)
    #    Using the EXACT SAME PT/key passages and EXACT SAME parent center across all 5 conditions!
    ts_b = time.perf_counter()
    rng_b = random.Random(0x5041495245443630)
    FREQ_LETTERS = set("ETAOINSRHDLU")
    RARE_LETTERS = set("JQXZKVWYBF")
    conditions = ["clean", "one_swap_freq", "one_swap_rare", "misspecified_moved", "unrelated_unseen_center"]
    models_3 = [
        ("parent_only", cat_d200_parent),
        ("edit_marginalized_neighborhood", cat_d200_nb),
        ("same_size_unrelated_dict", cat_unrelated_same_size),
    ]

    paired_res: dict[str, dict[str, Any]] = {cond: {} for cond in conditions}
    for cond in conditions:
        for mname, _ in models_3:
            paired_res[cond][mname] = {
                "mix_hits": 0, "j24_hits": 0, "parent_rec": 0, "edit_rec": 0, "cov95": 0,
                "bits": [], "ent": [], "per_author_mix": {a: 0 for a in eval_authors},
            }

    for a_idx, author in enumerate(eval_authors):
        pt_src = eval_contig[eval_authors[(a_idx + 1) % 4]]
        rk_src = eval_contig[author]
        for k in range(15):
            pt_off = 3000 + k * 250
            rk_off = 3000 + k * 250
            pt_base = list(pt_src[pt_off : pt_off + N_K4])
            pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_base[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_base)
            rk = rk_src[rk_off : rk_off + N_K4]

            c_idx = (a_idx * 15 + k) % len(d200_centers)
            parent_ca = d200_centers[c_idx]
            m_idx = (a_idx + k) % 3
            delta = (k * 5 + a_idx * 3) % 26

            # Pick a freq-letter swap and a rare-letter swap on parent_ca
            freq_s = next((s for s in range(26) if parent_ca[s] in FREQ_LETTERS and parent_ca[(s + 1) % 26] in FREQ_LETTERS), 1)
            rare_s = next((s for s in range(26) if parent_ca[s] in RARE_LETTERS or parent_ca[(s + 1) % 26] in RARE_LETTERS), 20)
            # Mis-specified moved entry (distance 3)
            lst_m = list(parent_ca)
            ch_m = lst_m.pop(4)
            lst_m.insert(7, ch_m)
            moved_ca = canon_alphabet("".join(lst_m))

            cond_tables = {
                "clean": (parent_ca, c_idx),
                "one_swap_freq": (swap_adjacent_cyclic(parent_ca, freq_s), c_idx),
                "one_swap_rare": (swap_adjacent_cyclic(parent_ca, rare_s), c_idx),
                "misspecified_moved": (moved_ca, c_idx),
                "unrelated_unseen_center": (unseen_centers[(a_idx * 15 + k) % len(unseen_centers)], None),
            }

            for cond, (true_ca, t_parent) in cond_tables.items():
                ct = encrypt_keyed_tableau(pt, rk, true_ca, MODE_NAMES[m_idx], delta, key_role="same_alpha")
                cb, pb, ce, pe = ct_to_crib_u8(ct)
                for mname, cat in models_3:
                    ev = evaluate_catalog_full(
                        cat, cb, pb, ce, pe, lp1, lp2, lp3,
                        true_parent_idx=t_parent, true_table_canon=true_ca, compute_ene_bits=True
                    )
                    rec = paired_res[cond][mname]
                    if ev["bayes_mix_key_ll_ene"] >= thresholds[mname]["mix"]:
                        rec["mix_hits"] += 1
                        rec["per_author_mix"][author] += 1
                    if ev["unranked_joint24_max_ll"] >= thresholds[mname]["j24"]:
                        rec["j24_hits"] += 1
                    if ev["parent_recovery_bc"]:
                        rec["parent_rec"] += 1
                    if ev["exact_edit_recovery_bc"]:
                        rec["edit_rec"] += 1
                    if ev["credible_95_covers_true"]:
                        rec["cov95"] += 1
                    rec["bits"].append(ev["bc_only_per_letter_ene_bits"])
                    rec["ent"].append(ev["posterior_entropy_nats"])

    # Summarize paired benchmark
    paired_summary: dict[str, Any] = {}
    for cond in conditions:
        paired_summary[cond] = {}
        for mname, _ in models_3:
            rec = paired_res[cond][mname]
            n = 60
            paired_summary[cond][mname] = {
                "n_pairs": n,
                "bayes_mix_tpr": round(rec["mix_hits"] / n, 4),
                "bayes_mix_ci95": wilson_ci_95(rec["mix_hits"], n),
                "per_author_mix_tpr": {a: round(rec["per_author_mix"][a] / 15.0, 4) for a in eval_authors},
                "j24_tpr": round(rec["j24_hits"] / n, 4),
                "parent_recovery_bc": round(rec["parent_rec"] / n, 4),
                "exact_edit_recovery_bc": round(rec["edit_rec"] / n, 4),
                "credible_95_coverage": round(rec["cov95"] / n, 4),
                "mean_bc_only_ene_bits": round(float(np.mean(rec["bits"])), 4),
                "mean_posterior_entropy_nats": round(float(np.mean(rec["ent"])), 3),
            }
        nb = paired_summary[cond]["edit_marginalized_neighborhood"]
        pa = paired_summary[cond]["parent_only"]
        un = paired_summary[cond]["same_size_unrelated_dict"]
        print(
            f"[Paired] {cond:24s} | Mix TPR: parent={pa['bayes_mix_tpr']*100:5.1f}% "
            f"nb={nb['bayes_mix_tpr']*100:5.1f}% unrel={un['bayes_mix_tpr']*100:5.1f}% | "
            f"nb parent_rec={nb['parent_recovery_bc']*100:4.0f}% edit_rec={nb['exact_edit_recovery_bc']*100:4.0f}% "
            f"cov95={nb['credible_95_coverage']*100:4.0f}% ENE_bits={nb['mean_bc_only_ene_bits']:.3f}"
        )
    print(f"[Paired] Done in {time.perf_counter() - ts_b:.2f}s")

    # 7. Structured Negative Controls (50 periodic + 50 autokey) on edit_marginalized_neighborhood
    neg_ctrl: dict[str, Any] = {}
    for dkind in ("periodic_p5_12", "autokey_primer5_10"):
        fp_mix = fp_j24 = 0
        for k in range(50):
            pt_base = list(eval_contig["wells_worlds"][9000 + k * 150 : 9000 + k * 150 + N_K4])
            pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_base[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_base)
            alpha = KRYPTOS_ALPHABET if (k % 2 == 0) else STD_ALPHABET
            if dkind == "periodic_p5_12":
                key = "".join(rng_b.choice(STD_ALPHABET) for _ in range(5 + (k % 8)))
                ct = vigenere_encrypt(pt, key, alphabet=alpha)
            else:
                primer = "".join(rng_b.choice(STD_ALPHABET) for _ in range(5 + (k % 6)))
                ct = vigenere_encrypt(pt, (primer + pt)[:N_K4], alphabet=alpha)
            ev = evaluate_catalog_full(cat_d200_nb, *ct_to_crib_u8(ct), lp1, lp2, lp3, compute_ene_bits=False)
            if ev["bayes_mix_key_ll_ene"] >= thresholds["edit_marginalized_neighborhood"]["mix"]:
                fp_mix += 1
            if ev["unranked_joint24_max_ll"] >= thresholds["edit_marginalized_neighborhood"]["j24"]:
                fp_j24 += 1
        neg_ctrl[dkind] = {
            "n_trials": 50,
            "fpr_mix": round(fp_mix / 50.0, 4),
            "fpr_mix_ci95": wilson_ci_95(fp_mix, 50),
            "fpr_j24": round(fp_j24 / 50.0, 4),
        }
        print(f"[NegCtrl] {dkind}: FPR_Mix={fp_mix}/50 ({fp_mix*2}%)")

    # 8. Single K4 Application across all 3 frozen center families (200 matched shuffles each!)
    cb_k4, pb_k4, ce_k4, pe_k4 = ct_to_crib_u8(K4_CIPHERTEXT)
    k4_apps: dict[str, Any] = {}
    for fname, cat, precomp_nulls in [
        ("kryptos_center_nb", cat_kry_nb, None),
        ("sculpture_centers_nb", cat_sc_nb, None),
        ("dict_200_centers_nb", cat_d200_nb, (n_nb_mix, n_nb_j24)),
    ]:
        obs = evaluate_catalog_full(cat, cb_k4, pb_k4, ce_k4, pe_k4, lp1, lp2, lp3, compute_ene_bits=True)
        if precomp_nulls is None:
            nm, nj, _ = run_null_suite(cat, shuffles_200, lp1, lp2, lp3)
        else:
            nm, nj = precomp_nulls
        p_m = float((np.sum(nm >= obs["bayes_mix_key_ll_ene"]) + 1) / 201.0)
        p_j = float((np.sum(nj >= obs["unranked_joint24_max_ll"]) + 1) / 201.0)
        k4_apps[fname] = {
            "unique_tables": cat["unique_canon_tables"],
            "hypotheses": cat["unique_canon_tables"] * 3 * 26,
            "observed": obs,
            "p_bayes_mix_200": round(p_m, 4),
            "p_j24_200": round(p_j, 4),
        }
        print(
            f"[K4] {fname:24s} | tables={cat['unique_canon_tables']:5,d} | "
            f"BayesMix={obs['bayes_mix_key_ll_ene']:.4f} (p={p_m:.4f}) | "
            f"ENE_bits={obs['bc_only_per_letter_ene_bits']:.4f} | "
            f"J24={obs['unranked_joint24_max_ll']:.4f} (p={p_j:.4f}) | H_post={obs['posterior_entropy_nats']:.2f}"
        )

    out = {
        "protocol_ref": "experiments/running_key_followup/table_neighborhood/PROTOCOL.md",
        "max_threads": MAX_THREADS,
        "oracle_5letter_and_unused_swap": oracle5,
        "kryptos_positive_control": {"clean": ev_kry_c, "one_swap": ev_kry_s},
        "catalog_stats": {
            "kryptos_nb": {k: cat_kry_nb[k] for k in ("n_centers", "raw_tables", "unique_canon_tables", "duplicates_collapsed", "prior_sum")},
            "sculpture_nb": {k: cat_sc_nb[k] for k in ("n_centers", "raw_tables", "unique_canon_tables", "duplicates_collapsed", "prior_sum")},
            "dict_200_nb": {k: cat_d200_nb[k] for k in ("n_centers", "raw_tables", "unique_canon_tables", "duplicates_collapsed", "prior_sum")},
        },
        "thresholds_1pct_200shuffles": thresholds,
        "paired_benchmark_60pairs": paired_summary,
        "negative_controls_nb": neg_ctrl,
        "k4_single_application": k4_apps,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
