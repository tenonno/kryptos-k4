#!/usr/bin/env python3
"""Route 1: Alphabet Distance Geometry & 7-Bin Generalization Benchmark.

Follows experiments/running_key_followup/alphabet_generalization/PROTOCOL.md.
Uses truly disjoint naturally-written English prose for BOTH plaintext and running key
outside the official cribs. Strictly <= 2 compute threads.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import math
import random
import re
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
    evaluate_catalog_lossless,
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
OUT_JSON = OUT_DIR / "route1_results.json"


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    z = 1.95996398454
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def min_cyclic_hamming_to_catalog(target_inv: np.ndarray, cat_inv: np.ndarray) -> tuple[int, int]:
    """Return (min_full_cyclic_hamming, nearest_alpha_idx) across all M catalog alphabets and 26 rotations."""
    best_d = 27
    best_i = 0
    for r in range(26):
        rot = np.roll(target_inv, r)
        dists = np.sum(cat_inv != rot[None, :], axis=1)
        idx = int(np.argmin(dists))
        d = int(dists[idx])
        if d < best_d:
            best_d = d
            best_i = idx
            if best_d == 0:
                break
    return best_d, best_i


def crib_functional_distance(
    true_pos: np.ndarray,
    true_inv: np.ndarray,
    true_mode: int,
    true_delta: int,
    cand_pos: np.ndarray,
    cand_inv: np.ndarray,
    c24: np.ndarray,
    p24: np.ndarray,
) -> int:
    """Minimum Hamming disagreement on the 24 recovered key letters over delta in 0..25."""
    # True 24 key letters
    tc = true_pos[c24].astype(np.int16)
    tp = true_pos[p24].astype(np.int16)
    if true_mode == 0:
        tk = true_inv[(tc - tp - true_delta) % 26]
    elif true_mode == 1:
        tk = true_inv[(tc + tp - true_delta) % 26]
    else:
        tk = true_inv[(tp - tc + true_delta) % 26]

    cc = cand_pos[c24].astype(np.int16)
    cp = cand_pos[p24].astype(np.int16)
    if true_mode == 0:
        base = (cc - cp) % 26
        ks = cand_inv[(base[None, :] - np.arange(26, dtype=np.int16)[:, None]) % 26]
    elif true_mode == 1:
        base = (cc + cp) % 26
        ks = cand_inv[(base[None, :] - np.arange(26, dtype=np.int16)[:, None]) % 26]
    else:
        base = (cp - cc) % 26
        ks = cand_inv[(base[None, :] + np.arange(26, dtype=np.int16)[:, None]) % 26]
    return int(np.min(np.sum(ks != tk[None, :], axis=1)))


def eval_trial_bc_rank_and_mass(
    cat_pos: np.ndarray,
    cat_inv: np.ndarray,
    target_idx: int,
    cb: np.ndarray,
    pb: np.ndarray,
    ce: np.ndarray,
    pe: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
) -> dict[str, Any]:
    """Compute BC-only rank of `target_idx` (marginalized/max over 3x26), BC posterior mass
    on `target_idx`, held-out ENE `BayesMix`, and retrospective joint-24 max.
    """
    M = cat_pos.shape[0]
    row_idx = np.arange(M, dtype=np.int32)[:, None, None]
    c_bc = cat_pos[:, cb].astype(np.int16)
    p_bc = cat_pos[:, pb].astype(np.int16)
    c_ene = cat_pos[:, ce].astype(np.int16)
    p_ene = cat_pos[:, pe].astype(np.int16)

    alpha_max_bc = np.full(M, -1e18, dtype=np.float64)
    alpha_lse_bc = np.full(M, -1e18, dtype=np.float64)
    best_j24 = -1e18
    best_j24_alpha = 0
    log_z_parts = []
    log_num_parts = []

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
        k_bc_az = cat_inv[row_idx, kb % 26]
        k_ene_az = cat_inv[row_idx, ke % 26]
        lpb = score_seq_trigram_batch(k_bc_az, lp1, lp2, lp3)  # (M, 26)
        lpe = score_seq_trigram_batch(k_ene_az, lp1, lp2, lp3)
        lpj = lpb + lpe

        # Per-alphabet max and logsumexp over 26 shifts
        mb = lpb.max(axis=1)
        np.maximum(alpha_max_bc, mb, out=alpha_max_bc)
        lse_m = mb + np.log(np.exp(lpb - mb[:, None]).sum(axis=1))
        alpha_lse_bc = np.logaddexp(alpha_lse_bc, lse_m)

        flat_j = int(np.argmax(lpj))
        ai, _di = divmod(flat_j, 26)
        vj = float(lpj[ai, _di])
        if vj > best_j24:
            best_j24 = vj
            best_j24_alpha = ai

        gm_b = float(lpb.max())
        log_z_parts.append(gm_b + math.log(float(np.exp(lpb - gm_b).sum())))
        gm_j = float(lpj.max())
        log_num_parts.append(gm_j + math.log(float(np.exp(lpj - gm_j).sum())))

    # Rank of target_idx by BC-only marginal posterior (1 = best)
    target_lse = float(alpha_lse_bc[target_idx])
    rank_bc = int(np.sum(alpha_lse_bc > target_lse)) + 1

    mz = max(log_z_parts)
    log_z = mz + math.log(sum(math.exp(x - mz) for x in log_z_parts))
    mn = max(log_num_parts)
    log_num = mn + math.log(sum(math.exp(x - mn) for x in log_num_parts))

    post_mass_target = math.exp(target_lse - log_z)
    bayes_mix_ene = (log_num - log_z) / 13.0

    return {
        "bc_rank_nearest": rank_bc,
        "bc_post_mass_nearest": post_mass_target,
        "bayes_mix_ene": bayes_mix_ene,
        "j24_max": best_j24 / 24.0,
        "j24_exact_nearest_id": (best_j24_alpha == target_idx),
    }


def main() -> None:
    t0 = time.perf_counter()
    lp1, lp2, lp3, eval_contig = train_disjoint_english_trigram()

    # Load existing dict_4000 null thresholds from keyed_tableau/results.json (same exact catalog & seed!)
    kt_res = json.loads(
        (ROOT / "experiments" / "running_key_followup" / "keyed_tableau" / "results.json").read_text(encoding="utf-8")
    )
    thresh_mix = kt_res["k4_catalog_scans"]["dict_4000_same_alpha"]["matched_null"]["null_mix_q99"]
    thresh_j24 = kt_res["k4_catalog_scans"]["dict_4000_same_alpha"]["matched_null"]["null_j24_q99"]

    # Reconstruct exact same dict_4000 catalog & find alias words!
    sc_rep, sc_canons, _sp, _si = build_dedup_catalog(SCULPTURE_KEYWORDS)
    sc_set = set(sc_canons)
    all_dict_words = [w.strip().upper() for w in DICT_PATH.read_text().splitlines() if w.strip()]
    full_rep, full_canons, full_pos, full_inv = build_dedup_catalog(all_dict_words)

    rng_cat = random.Random(0x4B45594544343030)
    disjoint_indices = [i for i, ca in enumerate(full_canons) if ca not in sc_set]
    rng_cat.shuffle(disjoint_indices)
    d4k_idx = disjoint_indices[:4000]
    withheld_idx = disjoint_indices[4000:5000]

    d4k_rep = [full_rep[i] for i in d4k_idx]
    d4k_canons = [full_canons[i] for i in d4k_idx]
    d4k_pos = full_pos[d4k_idx]
    d4k_inv = full_inv[d4k_idx]
    d4k_map = {ca: i for i, ca in enumerate(d4k_canons)}

    # Collect alias keywords (words in enable1 != rep word that map to a canon inside dict_4000)
    alias_pairs: list[tuple[str, int]] = []
    for w in all_dict_words:
        ca = canon_alphabet(make_keyed_alphabet(w))
        if ca in d4k_map and w != d4k_rep[d4k_map[ca]]:
            alias_pairs.append((w, d4k_map[ca]))
    print(f"[setup] Found {len(alias_pairs):,} alias words mapping onto dict_4000 canons.")

    # Build two-word key phrases from held-out English prose bigrams (Buchan + Wells, NOT K4)
    manifest = json.loads(TP_MANIFEST_PATH.read_text(encoding="utf-8"))
    eval_words = []
    for b in manifest["books"]:
        if b["book_id"] in ("wells_worlds", "buchan_39steps"):
            raw = (TP_CACHE_DIR / f"pg{b['pg_id']}.txt").read_text(encoding="utf-8", errors="replace")
            eval_words.extend(tokenize_book(strip_pg_boilerplate(raw), "norm_default"))
    two_word_phrases = []
    for i in range(0, len(eval_words) - 1, 17):
        w1, w2 = eval_words[i], eval_words[i + 1]
        if 4 <= len(w1) <= 8 and 4 <= len(w2) <= 8:
            ph = w1 + w2
            ca = canon_alphabet(make_keyed_alphabet(ph))
            if ca not in d4k_map:
                two_word_phrases.append(ph)
        if len(two_word_phrases) >= 200:
            break

    # Natural prose pools: PT from Wells+Stevenson, Running Key from Smith+Buchan (disjoint!)
    pt_pool = eval_contig["wells_worlds"] + eval_contig["stevenson_treasure"]
    rk_pool = eval_contig["smith_tut"] + eval_contig["buchan_39steps"]

    rng = random.Random(0x524F555445313031)
    N_PER_BIN = 40
    bins = [
        "bin1_same_table_alias",
        "bin2_adjacent_swap",
        "bin3_prefix_edit_1",
        "bin4_withheld_english_word",
        "bin4b_withheld_sculpture_family",
        "bin5_two_word_keyphrase",
        "bin6_random_permutation",
    ]

    bin_results: dict[str, Any] = {}
    for b_idx, bname in enumerate(bins):
        d_full_list = []
        d_crib_list = []
        r1 = r10 = r50 = 0
        mass_list = []
        det_mix = det_j24 = id_j24 = 0

        for t in range(N_PER_BIN):
            # Disjoint natural prose PT (with official cribs) and disjoint natural prose RK
            pt_off = 500 + (b_idx * N_PER_BIN + t) * 180
            rk_off = 500 + (b_idx * N_PER_BIN + t) * 180
            pt_base = list(pt_pool[pt_off : pt_off + N_K4])
            pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_base[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_base)
            rk = rk_pool[rk_off : rk_off + N_K4]

            # Construct true canonical alphabet for this bin
            if bname == "bin1_same_table_alias":
                aw, _idx = rng.choice(alias_pairs)
                ca = canon_alphabet(make_keyed_alphabet(aw))
            elif bname == "bin2_adjacent_swap":
                base_ca = list(rng.choice(d4k_canons))
                pos_s = rng.randrange(1, 25)  # keep A at 0
                base_ca[pos_s], base_ca[pos_s + 1] = base_ca[pos_s + 1], base_ca[pos_s]
                ca = canon_alphabet("".join(base_ca))
            elif bname == "bin3_prefix_edit_1":
                kw = list(rng.choice(d4k_rep))
                pos_e = rng.randrange(len(kw))
                kw[pos_e] = rng.choice(STD_ALPHABET)
                ca = canon_alphabet(make_keyed_alphabet("".join(kw)))
            elif bname == "bin4_withheld_english_word":
                ca = full_canons[rng.choice(withheld_idx)]
            elif bname == "bin4b_withheld_sculpture_family":
                ca = rng.choice(sc_canons[1:])  # exclude STD, all withheld from dict_4000!
            elif bname == "bin5_two_word_keyphrase":
                ph = two_word_phrases[(t * 3) % len(two_word_phrases)]
                ca = canon_alphabet(make_keyed_alphabet(ph))
            elif bname == "bin6_random_permutation":
                perm = list(STD_ALPHABET)
                rng.shuffle(perm)
                ca = canon_alphabet("".join(perm))
            else:
                raise ValueError(bname)

            true_pos = np.empty(26, dtype=np.uint8)
            true_inv = np.empty(26, dtype=np.uint8)
            for idx_c, ch in enumerate(ca):
                az = ord(ch) - 65
                true_pos[az] = idx_c
                true_inv[idx_c] = az

            m_idx = rng.randrange(3)
            delta = rng.randrange(26)
            ct = encrypt_keyed_tableau(pt, rk, ca, MODE_NAMES[m_idx], delta, key_role="same_alpha")
            cb, pb, ce, pe = ct_to_crib_u8(ct)
            c24 = np.concatenate([ce, cb])
            p24 = np.concatenate([pe, pb])

            d_full, nearest_i = min_cyclic_hamming_to_catalog(true_inv, d4k_inv)
            d_crib = crib_functional_distance(
                true_pos, true_inv, m_idx, delta, d4k_pos[nearest_i], d4k_inv[nearest_i], c24, p24
            )
            ev = eval_trial_bc_rank_and_mass(d4k_pos, d4k_inv, nearest_i, cb, pb, ce, pe, lp1, lp2, lp3)

            d_full_list.append(d_full)
            d_crib_list.append(d_crib)
            if ev["bc_rank_nearest"] == 1:
                r1 += 1
            if ev["bc_rank_nearest"] <= 10:
                r10 += 1
            if ev["bc_rank_nearest"] <= 50:
                r50 += 1
            mass_list.append(ev["bc_post_mass_nearest"])
            if ev["bayes_mix_ene"] >= thresh_mix:
                det_mix += 1
            if ev["j24_max"] >= thresh_j24:
                det_j24 += 1
            if ev["j24_exact_nearest_id"]:
                id_j24 += 1

        bin_results[bname] = {
            "n_trials": N_PER_BIN,
            "mean_full_cyclic_hamming": round(float(np.mean(d_full_list)), 2),
            "median_full_cyclic_hamming": float(np.median(d_full_list)),
            "mean_crib_func_dist_24": round(float(np.mean(d_crib_list)), 2),
            "bc_top1_recall": round(r1 / N_PER_BIN, 4),
            "bc_top10_recall": round(r10 / N_PER_BIN, 4),
            "bc_top50_recall": round(r50 / N_PER_BIN, 4),
            "bc_mean_post_mass_nearest": round(float(np.mean(mass_list)), 5),
            "heldout_ene_bayes_mix_tpr": round(det_mix / N_PER_BIN, 4),
            "heldout_ene_bayes_mix_ci95": wilson_ci_95(det_mix, N_PER_BIN),
            "retro_j24_tpr": round(det_j24 / N_PER_BIN, 4),
            "retro_j24_ci95": wilson_ci_95(det_j24, N_PER_BIN),
            "retro_j24_nearest_id_rate": round(id_j24 / N_PER_BIN, 4),
        }
        r = bin_results[bname]
        print(
            f"[Route1] {bname:32s} | d_full={r['mean_full_cyclic_hamming']:5.2f} d_crib={r['mean_crib_func_dist_24']:5.2f} | "
            f"BC_top1/10/50={r['bc_top1_recall']*100:4.0f}/{r['bc_top10_recall']*100:4.0f}/{r['bc_top50_recall']*100:4.0f}% "
            f"mass={r['bc_mean_post_mass_nearest']:.4f} | Mix_TPR={r['heldout_ene_bayes_mix_tpr']*100:5.1f}% | J24_TPR={r['retro_j24_tpr']*100:5.1f}%"
        )

    out = {
        "protocol_ref": "experiments/running_key_followup/alphabet_generalization/PROTOCOL.md",
        "searched_catalog": "dict_4000_same_alpha",
        "thresholds_1pct_fpr": {"bayes_mix": thresh_mix, "j24": thresh_j24},
        "bins": bin_results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
