#!/usr/bin/env python3
"""Hand-Constructible Keyword-Mixed Alphabets in a Running-Key Tableau.

Follows experiments/running_key_followup/keyed_tableau/PROTOCOL.md.
Strictly <= 2 compute threads. Writes results.json under keyed_tableau/.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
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

from k4.ciphers import make_keyed_alphabet, quagmire3_decrypt, vigenere_encrypt
from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import K1_CIPHERTEXT, K1_KEY, K2_CIPHERTEXT_RAW, K2_KEY, decrypt_k1, decrypt_k2
from experiments.carter_rk_routes.routes import build_route_catalog
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
)
from experiments.running_key_followup.token_prior.fetch_corpus import (
    CACHE_DIR as TP_CACHE_DIR,
    MANIFEST_PATH as TP_MANIFEST_PATH,
    strip_pg_boilerplate,
)
from experiments.running_key_followup.token_prior.run_token_prior import (
    tokenize_book,
    words_to_streams,
)

OUT_DIR = Path(__file__).resolve().parent
RESULTS_JSON = OUT_DIR / "results.json"
DICT_PATH = ROOT / "data" / "enable1_4_16.txt"
MAX_THREADS = 2

# Predeclared sculpture-justified primary keyword list (strictly independent of EAST/NORTHEAST)
SCULPTURE_KEYWORDS: list[str] = [
    "",  # STD
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "VIRGINIA",
    "CIA",
    "WEBSTER",
    "SHADOW",
    "LIGHT",
    "SHADING",
    "SUBTLE",
    "NUANCE",
    "ILLUSION",
    "IQLUSION",
    "INVISIBLE",
    "MAGNETIC",
    "LODESTONE",
    "COMPASS",
    "UNDERGROUND",
    "UNDERGRUUND",
    "LOCATION",
    "UNKNOWN",
    "MESSAGE",
    "LAYER",
    "LAYERTWO",
    "CARTER",
    "TUTANKHAMEN",
    "CARNARVON",
    "EGYPT",
    "TOMB",
    "CHAMBER",
    "CANDLE",
    "DOORWAY",
    "DEBRIS",
    "SLOWLY",
    "DESPARATLY",
    "TREMBLING",
    "MIST",
    "MIRAGE",
    "LUCID",
    "MEMORY",
    "VIRTUALLY",
    "DIGETAL",
    "INTERPRETATU",
    "FORCES",
    "BERLIN",
    "CLOCK",
    "BERLINCLOCK",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "MENGENLEHREUHR",
    "ANTIPODES",
    "COPPER",
    "GRANITE",
    "SCULPTURE",
    "ENIGMA",
    "CIPHER",
    "SECRET",
]

MODE_NAMES = ("vigenere", "beaufort", "variant")


def canon_alphabet(alpha: str) -> str:
    """Quotient all 26 cyclic shifts by rotating 'A' to index 0."""
    i = alpha.index("A")
    return alpha[i:] + alpha[:i]


def build_dedup_catalog(keywords: list[str]) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Build deduplicated canonical 26-symbol permutations and return:
      - rep_keywords: first keyword realizing each unique canonical permutation
      - canon_alphas: list of unique 26-char canonical alphabets
      - pos_arr: (M, 26) uint8 mapping A..Z (0..25) -> index in canon_alpha (0..25)
      - inv_arr: (M, 26) uint8 mapping index in canon_alpha (0..25) -> A..Z (0..25)
    """
    seen: dict[str, str] = {}
    rep_kw: list[str] = []
    canons: list[str] = []
    for kw in keywords:
        ca = canon_alphabet(make_keyed_alphabet(kw))
        if ca not in seen:
            seen[ca] = kw if kw else "STD"
            rep_kw.append(seen[ca])
            canons.append(ca)

    m = len(canons)
    pos_arr = np.empty((m, 26), dtype=np.uint8)
    inv_arr = np.empty((m, 26), dtype=np.uint8)
    for idx, ca in enumerate(canons):
        for r, ch in enumerate(ca):
            az = ord(ch) - 65
            pos_arr[idx, az] = r
            inv_arr[idx, r] = az
    return rep_kw, canons, pos_arr, inv_arr


# ---------------------------------------------------------------------------
# 1. Verification: K1/K2 Known Roundtrips & 4-Symbol Posterior Mixture Oracle
# ---------------------------------------------------------------------------

def verify_k1_k2_and_small_oracle() -> dict[str, Any]:
    # K1 & K2 roundtrips
    assert make_keyed_alphabet("KRYPTOS") == KRYPTOS_ALPHABET
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    assert k1_pt.startswith("BETWEENSUBTLESHADING") and k1_pt.endswith("IQLUSION")
    assert k2_pt.startswith("ITWASTOTALLYINVISIBLE")
    assert quagmire3_decrypt(K1_CIPHERTEXT, K1_KEY, make_keyed_alphabet("KRYPTOS")) == k1_pt
    assert quagmire3_decrypt(K2_CIPHERTEXT_RAW.replace("?", ""), K2_KEY, make_keyed_alphabet("KRYPTOS")) == k2_pt

    # 4-symbol brute-force oracle for Bayesian posterior predictive mixture normalization
    # Train order-1 model on 4 symbols {0..3}
    seq = np.array([0, 1, 2, 0, 1, 3, 2, 1, 0, 2, 3, 1, 0, 1, 2, 3], dtype=np.int32)
    c0 = np.bincount(seq, minlength=4).astype(np.float64) + 1.0
    p0 = c0 / c0.sum()
    c1 = np.ones((4, 4), dtype=np.float64) * 0.5
    np.add.at(c1, (seq[:-1], seq[1:]), 1.0)
    p1 = c1 / c1.sum(axis=1, keepdims=True)
    lp0, lp1 = np.log(p0), np.log(p1)

    # 3 arbitrary hypotheses h with fixed BC evidence log_p_bc(h)
    log_p_bc = np.array([-3.2, -2.5, -4.1], dtype=np.float64)
    # Posterior weights w(h | BC) under uniform prior
    lse_z = float(np.logaddexp.reduce(log_p_bc))
    w = np.exp(log_p_bc - lse_z)
    assert abs(float(w.sum()) - 1.0) < 1e-12

    # For each hypothesis h, define a distinct permutation of {0..3} on ENE (len 3)
    perms = [
        [0, 1, 2, 3],
        [1, 2, 3, 0],
        [2, 0, 3, 1],
    ]
    total_mix_prob = 0.0
    for y in itertools.product(range(4), repeat=3):
        p_mix_y = 0.0
        for h_idx, perm in enumerate(perms):
            # Map observed y through perm to key symbols
            k0, k1, k2 = perm[y[0]], perm[y[1]], perm[y[2]]
            lp_y = float(lp0[k0] + lp1[k0, k1] + lp1[k1, k2])
            p_mix_y += float(w[h_idx]) * math.exp(lp_y)
        total_mix_prob += p_mix_y

    assert abs(total_mix_prob - 1.0) < 1e-11, f"Posterior mixture sum={total_mix_prob}"
    return {
        "k1_k2_roundtrip_verified": True,
        "small_oracle_alphabet": 4,
        "small_oracle_ene_len": 3,
        "small_oracle_mixture_total_prob": round(total_mix_prob, 12),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# 2. Disjoint 2nd-Order English Markov Model (Trained ONLY on 6 Train Authors)
# ---------------------------------------------------------------------------

def train_disjoint_english_trigram() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    manifest = json.loads(TP_MANIFEST_PATH.read_text(encoding="utf-8"))
    c1 = np.ones(26, dtype=np.float64) * 1.0
    c2 = np.ones((26, 26), dtype=np.float64) * 0.5
    c3 = np.ones((26, 26, 26), dtype=np.float64) * 0.1
    eval_contig: dict[str, str] = {}

    for b in manifest["books"]:
        raw = (TP_CACHE_DIR / f"pg{b['pg_id']}.txt").read_text(encoding="utf-8", errors="replace")
        body = strip_pg_boilerplate(raw)
        words = tokenize_book(body, "norm_default")
        contig_str = "".join(words)
        if b["split"] == "train":
            arr = np.frombuffer(contig_str.encode("ascii"), dtype=np.uint8) - 65
            c1 += np.bincount(arr, minlength=26)
            np.add.at(c2, (arr[:-1], arr[1:]), 1.0)
            np.add.at(c3, (arr[:-2], arr[1:-1], arr[2:]), 1.0)
        else:
            eval_contig[b["book_id"]] = contig_str

    p1 = c1 / c1.sum()
    p2 = c2 / c2.sum(axis=1, keepdims=True)
    p3 = c3 / c3.sum(axis=2, keepdims=True)
    assert abs(float(p1.sum()) - 1.0) < 1e-12
    assert np.allclose(p2.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(p3.sum(axis=2), 1.0, atol=1e-12)
    return np.log(p1), np.log(p2), np.log(p3), eval_contig


# ---------------------------------------------------------------------------
# 3. Vectorized Lossless Evaluator (BC-Only Selection + Bayesian Posterior Mixture)
# ---------------------------------------------------------------------------

DELTAS_26 = np.arange(26, dtype=np.int16)[None, :, None]  # (1, 26, 1)


def score_seq_trigram_batch(
    k_az: np.ndarray,  # (C, 26, L) uint8 in 0..25
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
) -> np.ndarray:
    """Return total log-probability (NOT divided by L) of shape (C, 26) float64."""
    L = k_az.shape[2]
    tot = lp1[k_az[:, :, 0]] + lp2[k_az[:, :, 0], k_az[:, :, 1]]
    for j in range(2, L):
        tot = tot + lp3[k_az[:, :, j - 2], k_az[:, :, j - 1], k_az[:, :, j]]
    return tot


def evaluate_catalog_lossless(
    pos_arr: np.ndarray,      # (M, 26) uint8
    inv_arr: np.ndarray,      # (M, 26) uint8
    ct_bc_u8: np.ndarray,     # (11,) uint8
    pt_bc_u8: np.ndarray,     # (11,) uint8
    ct_ene_u8: np.ndarray,    # (13,) uint8
    pt_ene_u8: np.ndarray,    # (13,) uint8
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    key_role: str = "same_alpha",  # "same_alpha" (A_K = A_w) or "std_key_col" (A_K = STD)
    chunk_size: int = 2048,
    compute_marginals: bool = False,
) -> dict[str, Any]:
    """100% lossless evaluation over all M canonical alphabets x 3 modes x 26 indicators.

    Returns:
      - bc_selected_top1: (alpha_idx, mode_idx, delta, ll_bc_per_char, heldout_ll_ene_per_char)
      - bayes_mix_pred_ene_per_char: selection-free (1/13) * log sum_h w(h|BC) P(ENE|h)
      - unranked_joint24_max_per_char: separate joint diagnostic
    """
    M = pos_arr.shape[0]
    best_bc_logp = -1e18
    best_bc_meta = (0, 0, 0)  # (alpha_idx, mode_idx, delta)
    best_bc_ene_logp = -1e18

    best_j24_logp = -1e18
    best_j24_meta = (0, 0, 0)

    # Numerically stable online log-sum-exp for log_Z = log sum_h exp(logp_bc)
    # and log_num = log sum_h exp(logp_bc + logp_ene)
    log_z_chunks: list[float] = []
    log_num_chunks: list[float] = []

    for start in range(0, M, chunk_size):
        end = min(M, start + chunk_size)
        C = end - start
        pos_c = pos_arr[start:end]  # (C, 26)
        inv_c = inv_arr[start:end]  # (C, 26)
        row_idx = np.arange(C, dtype=np.int32)[:, None, None]

        c_bc = pos_c[:, ct_bc_u8].astype(np.int16)    # (C, 11)
        p_bc = pos_c[:, pt_bc_u8].astype(np.int16)    # (C, 11)
        c_ene = pos_c[:, ct_ene_u8].astype(np.int16)  # (C, 13)
        p_ene = pos_c[:, pt_ene_u8].astype(np.int16)  # (C, 13)

        for m_idx in range(3):
            if m_idx == 0:  # vigenere: k = (c - p - delta) % 26
                base_bc = (c_bc - p_bc) % 26
                base_ene = (c_ene - p_ene) % 26
                k_bc_idx = (base_bc[:, None, :] - DELTAS_26) % 26
                k_ene_idx = (base_ene[:, None, :] - DELTAS_26) % 26
            elif m_idx == 1:  # beaufort: k = (c + p - delta) % 26
                base_bc = (c_bc + p_bc) % 26
                base_ene = (c_ene + p_ene) % 26
                k_bc_idx = (base_bc[:, None, :] - DELTAS_26) % 26
                k_ene_idx = (base_ene[:, None, :] - DELTAS_26) % 26
            else:  # variant: k = (p - c + delta) % 26
                base_bc = (p_bc - c_bc) % 26
                base_ene = (p_ene - c_ene) % 26
                k_bc_idx = (base_bc[:, None, :] + DELTAS_26) % 26
                k_ene_idx = (base_ene[:, None, :] + DELTAS_26) % 26

            if key_role == "same_alpha":
                k_bc_az = inv_c[row_idx, k_bc_idx]
                k_ene_az = inv_c[row_idx, k_ene_idx]
            else:
                k_bc_az = k_bc_idx.astype(np.uint8)
                k_ene_az = k_ene_idx.astype(np.uint8)

            logp_bc = score_seq_trigram_batch(k_bc_az, lp1, lp2, lp3)    # (C, 26)
            logp_ene = score_seq_trigram_batch(k_ene_az, lp1, lp2, lp3)  # (C, 26)
            logp_j24 = logp_bc + logp_ene

            # Update BC-only top-1
            flat_idx = int(np.argmax(logp_bc))
            ci, di = divmod(flat_idx, 26)
            val_bc = float(logp_bc[ci, di])
            if val_bc > best_bc_logp:
                best_bc_logp = val_bc
                best_bc_meta = (start + ci, m_idx, di)
                best_bc_ene_logp = float(logp_ene[ci, di])

            # Update separate joint24 diagnostic
            flat_j = int(np.argmax(logp_j24))
            cj, dj = divmod(flat_j, 26)
            val_j = float(logp_j24[cj, dj])
            if val_j > best_j24_logp:
                best_j24_logp = val_j
                best_j24_meta = (start + cj, m_idx, dj)

            # Stable chunk log-sum-exp
            m_b = float(logp_bc.max())
            log_z_chunks.append(m_b + math.log(float(np.exp(logp_bc - m_b).sum())))
            m_j = float(logp_j24.max())
            log_num_chunks.append(m_j + math.log(float(np.exp(logp_j24 - m_j).sum())))

    # Combine chunk log-sum-exps
    mz = max(log_z_chunks)
    log_z = mz + math.log(sum(math.exp(x - mz) for x in log_z_chunks))
    mn = max(log_num_chunks)
    log_num = mn + math.log(sum(math.exp(x - mn) for x in log_num_chunks))

    # Selection-free Bayesian posterior predictive log-likelihood per ENE char:
    #   (1/13) * log [ sum_h w(h|BC) P(ENE|h) ] = (log_num - log_z) / 13
    bayes_pred_ene_per_char = (log_num - log_z) / 13.0

    return {
        "n_hypotheses": M * 3 * 26,
        "bc_selected_alpha_idx": best_bc_meta[0],
        "bc_selected_mode_idx": best_bc_meta[1],
        "bc_selected_delta": best_bc_meta[2],
        "bc_selected_ll_bc": round(best_bc_logp / 11.0, 5),
        "bc_selected_heldout_ll_ene": round(best_bc_ene_logp / 13.0, 5),
        "bayes_mix_pred_ll_ene": round(bayes_pred_ene_per_char, 5),
        "unranked_joint24_max_ll": round(best_j24_logp / 24.0, 5),
        "unranked_joint24_meta": best_j24_meta,
    }


def encrypt_keyed_tableau(
    plaintext: str,
    key_97: str,
    canon_alpha: str,
    mode: str,
    delta: int,
    key_role: str = "same_alpha",
) -> str:
    """Reference forward encryption for positives & exact re-encryption verification."""
    mp = {ch: i for i, ch in enumerate(canon_alpha)}
    out = []
    for p, k in zip(plaintext, key_97):
        pi = mp[p]
        ki = mp[k] if key_role == "same_alpha" else (ord(k) - 65)
        if mode == "vigenere":
            ci = (pi + ki + delta) % 26
        elif mode == "beaufort":
            ci = (ki - pi + delta) % 26
        elif mode == "variant":
            ci = (pi - ki + delta) % 26
        else:
            raise ValueError(mode)
        out.append(canon_alpha[ci])
    return "".join(out)


def ct_to_crib_u8(ct: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ct_bc = np.frombuffer(ct[BC_START : BC_START + 11].encode("ascii"), dtype=np.uint8) - 65
    pt_bc = np.frombuffer(BC_WORD.encode("ascii"), dtype=np.uint8) - 65
    ct_ene = np.frombuffer(ct[ENE_START : ENE_START + 13].encode("ascii"), dtype=np.uint8) - 65
    pt_ene = np.frombuffer(ENE_WORD.encode("ascii"), dtype=np.uint8) - 65
    return ct_bc, pt_bc, ct_ene, pt_ene


def run_matched_nulls(
    pos_arr: np.ndarray,
    inv_arr: np.ndarray,
    shuffles: list[str],
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    obs: dict[str, Any],
    key_role: str = "same_alpha",
) -> dict[str, Any]:
    def _one(ct: str) -> tuple[float, float, float, float]:
        cb, pb, ce, pe = ct_to_crib_u8(ct)
        r = evaluate_catalog_lossless(pos_arr, inv_arr, cb, pb, ce, pe, lp1, lp2, lp3, key_role=key_role)
        return (
            r["bc_selected_ll_bc"],
            r["bc_selected_heldout_ll_ene"],
            r["bayes_mix_pred_ll_ene"],
            r["unranked_joint24_max_ll"],
        )

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        outs = list(ex.map(_one, shuffles))

    b = len(shuffles)
    n_bc = np.array([x[0] for x in outs], dtype=np.float64)
    n_ene = np.array([x[1] for x in outs], dtype=np.float64)
    n_mix = np.array([x[2] for x in outs], dtype=np.float64)
    n_j24 = np.array([x[3] for x in outs], dtype=np.float64)

    return {
        "n_shuffles": b,
        "p_bc": round(float((np.sum(n_bc >= obs["bc_selected_ll_bc"]) + 1) / (b + 1)), 5),
        "p_heldout_ene": round(float((np.sum(n_ene >= obs["bc_selected_heldout_ll_ene"]) + 1) / (b + 1)), 5),
        "p_bayes_mix_ene": round(float((np.sum(n_mix >= obs["bayes_mix_pred_ll_ene"]) + 1) / (b + 1)), 5),
        "p_joint24": round(float((np.sum(n_j24 >= obs["unranked_joint24_max_ll"]) + 1) / (b + 1)), 5),
        "null_bc_q99": round(float(np.quantile(n_bc, 0.99)), 4),
        "null_mix_q99": round(float(np.quantile(n_mix, 0.99)), 4),
        "null_j24_q99": round(float(np.quantile(n_j24, 0.99)), 4),
        "null_mix_mean": round(float(n_mix.mean()), 4),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Verification
    verif = verify_k1_k2_and_small_oracle()
    print("[verify] PASS:", verif)

    # 2. Disjoint 2nd-order English LM
    lp1, lp2, lp3, eval_contig = train_disjoint_english_trigram()
    print(f"[lm] Trained disjoint 2nd-order English LM; eval books={list(eval_contig.keys())}")

    # 3. Build catalogs: STD (1), KRYPTOS (1), sculpture_primary (~56), dict_4000 (disjoint), dict_full_132895
    sc_rep, sc_canons, sc_pos, sc_inv = build_dedup_catalog(SCULPTURE_KEYWORDS)
    sc_set = set(sc_canons)

    all_dict_words = [w.strip().upper() for w in DICT_PATH.read_text().splitlines() if w.strip()]
    dict_sha = hashlib.sha256(DICT_PATH.read_bytes()).hexdigest()
    full_rep, full_canons, full_pos, full_inv = build_dedup_catalog(all_dict_words)
    print(f"[catalogs] sculpture_primary={len(sc_canons)} unique canons; full_dict={len(full_canons):,} unique canons")

    # Sample 4,000 unique canonical alphabets strictly disjoint from sculpture_primary
    rng_cat = random.Random(0x4B45594544343030)
    disjoint_indices = [i for i, ca in enumerate(full_canons) if ca not in sc_set]
    rng_cat.shuffle(disjoint_indices)
    d4k_idx = disjoint_indices[:4000]
    withheld_idx = disjoint_indices[4000:4500]  # 500 withheld out-of-dictionary real keywords!

    d4k_rep = [full_rep[i] for i in d4k_idx]
    d4k_canons = [full_canons[i] for i in d4k_idx]
    d4k_pos = full_pos[d4k_idx]
    d4k_inv = full_inv[d4k_idx]

    # Single-alphabet baselines (STD & KRYPTOS)
    _, _, std_pos, std_inv = build_dedup_catalog([""])
    _, _, kry_pos, kry_inv = build_dedup_catalog(["KRYPTOS"])

    # Frozen shuffles
    rng_null = random.Random(0x4B45595441424C31)
    k4_buf = list(K4_CIPHERTEXT)
    shuffles_500 = []
    for _ in range(500):
        b = k4_buf.copy()
        rng_null.shuffle(b)
        shuffles_500.append("".join(b))
    shuffles_200 = shuffles_500[:200]
    shuffles_30 = shuffles_500[:30]

    cb_k4, pb_k4, ce_k4, pe_k4 = ct_to_crib_u8(K4_CIPHERTEXT)

    # -------------------------------------------------------------------------
    # Stage 1 & 2: STD, KRYPTOS, sculpture_primary (500 shuffles), dict_4000 (200 shuffles)
    # -------------------------------------------------------------------------
    stage_results: dict[str, Any] = {}
    configs = [
        ("baseline_STD_same_alpha", std_pos, std_inv, ["STD"], "same_alpha", shuffles_500),
        ("baseline_KRYPTOS_same_alpha", kry_pos, kry_inv, ["KRYPTOS"], "same_alpha", shuffles_500),
        ("sculpture_primary_same_alpha", sc_pos, sc_inv, sc_rep, "same_alpha", shuffles_500),
        ("sculpture_primary_std_key_col", sc_pos, sc_inv, sc_rep, "std_key_col", shuffles_500),
        ("dict_4000_same_alpha", d4k_pos, d4k_inv, d4k_rep, "same_alpha", shuffles_200),
        ("dict_4000_std_key_col", d4k_pos, d4k_inv, d4k_rep, "std_key_col", shuffles_200),
    ]
    for cname, p_arr, i_arr, rep_names, krole, shufs in configs:
        ts = time.perf_counter()
        obs = evaluate_catalog_lossless(p_arr, i_arr, cb_k4, pb_k4, ce_k4, pe_k4, lp1, lp2, lp3, key_role=krole)
        obs["bc_selected_keyword"] = rep_names[obs["bc_selected_alpha_idx"]]
        obs["bc_selected_mode"] = MODE_NAMES[obs["bc_selected_mode_idx"]]
        obs["unranked_joint24_keyword"] = rep_names[obs["unranked_joint24_meta"][0]]
        obs["unranked_joint24_mode"] = MODE_NAMES[obs["unranked_joint24_meta"][1]]
        obs["unranked_joint24_delta"] = obs["unranked_joint24_meta"][2]
        null = run_matched_nulls(p_arr, i_arr, shufs, lp1, lp2, lp3, obs, key_role=krole)
        el = round(time.perf_counter() - ts, 2)
        stage_results[cname] = {"observed": obs, "matched_null": null, "elapsed_sec": el}
        print(
            f"[K4] {cname:30s} | H={obs['n_hypotheses']:9,d} | "
            f"BC={obs['bc_selected_ll_bc']:7.4f} (p={null['p_bc']:.4f}) | "
            f"heldENE={obs['bc_selected_heldout_ll_ene']:7.4f} (p={null['p_heldout_ene']:.4f}) | "
            f"BayesMix={obs['bayes_mix_pred_ll_ene']:7.4f} (p={null['p_bayes_mix_ene']:.4f}) | "
            f"J24={obs['unranked_joint24_max_ll']:7.4f} (p={null['p_joint24']:.4f}) | "
            f"top1={obs['bc_selected_keyword']}/{obs['bc_selected_mode']}/d{obs['bc_selected_delta']} | {el:.2f}s"
        )

    # -------------------------------------------------------------------------
    # Stage 3: Full enable1_4_16.txt (132,895 unique canonical alphabets, 10.37M hypotheses)
    # -------------------------------------------------------------------------
    ts_f = time.perf_counter()
    obs_full = evaluate_catalog_lossless(full_pos, full_inv, cb_k4, pb_k4, ce_k4, pe_k4, lp1, lp2, lp3, key_role="same_alpha")
    obs_full["bc_selected_keyword"] = full_rep[obs_full["bc_selected_alpha_idx"]]
    obs_full["bc_selected_mode"] = MODE_NAMES[obs_full["bc_selected_mode_idx"]]
    obs_full["unranked_joint24_keyword"] = full_rep[obs_full["unranked_joint24_meta"][0]]
    null_full = run_matched_nulls(full_pos, full_inv, shuffles_30, lp1, lp2, lp3, obs_full, key_role="same_alpha")
    el_f = round(time.perf_counter() - ts_f, 2)
    stage_results["dict_full_132895_same_alpha"] = {"observed": obs_full, "matched_null": null_full, "elapsed_sec": el_f}
    print(
        f"[K4] {'dict_full_132895_same_alpha':30s} | H={obs_full['n_hypotheses']:9,d} | "
        f"BC={obs_full['bc_selected_ll_bc']:7.4f} (p={null_full['p_bc']:.4f}) | "
        f"heldENE={obs_full['bc_selected_heldout_ll_ene']:7.4f} (p={null_full['p_heldout_ene']:.4f}) | "
        f"BayesMix={obs_full['bayes_mix_pred_ll_ene']:7.4f} (p={null_full['p_bayes_mix_ene']:.4f}) | "
        f"J24={obs_full['unranked_joint24_max_ll']:7.4f} (p={null_full['p_joint24']:.4f}) | {el_f:.2f}s"
    )

    # -------------------------------------------------------------------------
    # Stage 4: Representative Benchmark on dict_4000_same_alpha
    #   - 100 in-dictionary positives (4 eval authors x 25)
    #   - 100 out-of-dictionary withheld-keyword positives (4 eval authors x 25)
    #   - 100 periodic + 100 autokey structured negative decoys
    # -------------------------------------------------------------------------
    ts_b = time.perf_counter()
    thresh_mix = stage_results["dict_4000_same_alpha"]["matched_null"]["null_mix_q99"]
    thresh_j24 = stage_results["dict_4000_same_alpha"]["matched_null"]["null_j24_q99"]
    thresh_bc = stage_results["dict_4000_same_alpha"]["matched_null"]["null_bc_q99"]

    rng_b = random.Random(0x42454E4348323032)
    bench_out: dict[str, Any] = {}

    for kind in ("in_dictionary_positives", "out_of_dictionary_positives"):
        per_author_mix: dict[str, float] = {}
        per_author_j24: dict[str, float] = {}
        tot_mix = tot_j24 = tot_bc = tot_exact_kw = 0
        tot_n = 0
        for bid, text_str in eval_contig.items():
            a_mix = a_j24 = 0
            stride = (len(text_str) - 200) // 25
            for k in range(25):
                off = 50 + k * stride
                key_97 = text_str[off : off + N_K4]
                pt_chars = [rng_b.choice(STD_ALPHABET) for _ in range(N_K4)]
                pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
                pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
                pt = "".join(pt_chars)
                if kind == "in_dictionary_positives":
                    true_a_idx = rng_b.randrange(len(d4k_canons))
                    ca = d4k_canons[true_a_idx]
                else:
                    true_a_idx = -1
                    ca = full_canons[rng_b.choice(withheld_idx)]
                m_idx = rng_b.randrange(3)
                delta = rng_b.randrange(26)
                ct = encrypt_keyed_tableau(pt, key_97, ca, MODE_NAMES[m_idx], delta, key_role="same_alpha")
                cb, pb, ce, pe = ct_to_crib_u8(ct)
                r = evaluate_catalog_lossless(d4k_pos, d4k_inv, cb, pb, ce, pe, lp1, lp2, lp3, key_role="same_alpha")
                if r["bayes_mix_pred_ll_ene"] >= thresh_mix:
                    a_mix += 1
                    tot_mix += 1
                if r["unranked_joint24_max_ll"] >= thresh_j24:
                    a_j24 += 1
                    tot_j24 += 1
                if r["bc_selected_ll_bc"] >= thresh_bc:
                    tot_bc += 1
                if kind == "in_dictionary_positives" and r["unranked_joint24_meta"][0] == true_a_idx:
                    tot_exact_kw += 1
                tot_n += 1
            per_author_mix[bid] = round(a_mix / 25.0, 4)
            per_author_j24[bid] = round(a_j24 / 25.0, 4)
        bench_out[kind] = {
            "n_trials": tot_n,
            "pooled_tpr_bc_at_1pct": round(tot_bc / tot_n, 4),
            "pooled_tpr_bayes_mix_at_1pct": round(tot_mix / tot_n, 4),
            "pooled_tpr_j24_at_1pct": round(tot_j24 / tot_n, 4),
            "exact_canon_alphabet_recovery_rate": round(tot_exact_kw / tot_n, 4) if kind == "in_dictionary_positives" else 0.0,
            "per_author_tpr_bayes_mix": per_author_mix,
            "per_author_tpr_j24": per_author_j24,
        }
        print(f"[Bench] {kind:28s}: TPR_Mix={bench_out[kind]['pooled_tpr_bayes_mix_at_1pct']*100:5.1f}% | TPR_J24={bench_out[kind]['pooled_tpr_j24_at_1pct']*100:5.1f}% | exact_alpha={bench_out[kind]['exact_canon_alphabet_recovery_rate']*100:5.1f}%")

    # Structured negative decoys (50 periodic + 50 autokey)
    for dkind in ("periodic_p5_12", "autokey_primer5_10"):
        fp_mix = fp_j24 = fp_bc = 0
        for k in range(50):
            pt_chars = [rng_b.choice(STD_ALPHABET) for _ in range(N_K4)]
            pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_chars)
            alpha = KRYPTOS_ALPHABET if (k % 2 == 0) else STD_ALPHABET
            if dkind == "periodic_p5_12":
                key = "".join(rng_b.choice(STD_ALPHABET) for _ in range(5 + (k % 8)))
                ct = vigenere_encrypt(pt, key, alphabet=alpha)
            else:
                primer = "".join(rng_b.choice(STD_ALPHABET) for _ in range(5 + (k % 6)))
                ct = vigenere_encrypt(pt, (primer + pt)[:N_K4], alphabet=alpha)
            cb, pb, ce, pe = ct_to_crib_u8(ct)
            r = evaluate_catalog_lossless(d4k_pos, d4k_inv, cb, pb, ce, pe, lp1, lp2, lp3, key_role="same_alpha")
            if r["bayes_mix_pred_ll_ene"] >= thresh_mix:
                fp_mix += 1
            if r["unranked_joint24_max_ll"] >= thresh_j24:
                fp_j24 += 1
            if r["bc_selected_ll_bc"] >= thresh_bc:
                fp_bc += 1
        bench_out[dkind] = {
            "n_trials": 50,
            "fpr_bc_at_1pct": round(fp_bc / 50.0, 4),
            "fpr_bayes_mix_at_1pct": round(fp_mix / 50.0, 4),
            "fpr_j24_at_1pct": round(fp_j24 / 50.0, 4),
        }
        print(f"[Decoy] {dkind:28s}: FPR_Mix={fp_mix/50*100:5.1f}% | FPR_J24={fp_j24/50*100:5.1f}%")
    print(f"[Bench] Done in {time.perf_counter() - ts_b:.2f}s")

    # -------------------------------------------------------------------------
    # Stage 5 (Optional Prespecified Extension): Fixed Historical Routes on sculpture_primary
    # -------------------------------------------------------------------------
    routes_cat = build_route_catalog()["unique_routes"]
    target_route_names = [
        "ragged_4_31x3/col_tb_lr/fwd",
        "k3_cipher_window/first97/fwd",
    ]
    route_results: dict[str, Any] = {}
    for rname in target_route_names:
        r_perm = next(r["perm"] for r in routes_cat if r["name"] == rname)
        # Under rk_then_trans: decryption applies route perm to CT first -> CT_mid[p] = CT[r_perm[p]]
        ct_routed = "".join(K4_CIPHERTEXT[r_perm[i]] for i in range(N_K4))
        cb_r, pb_r, ce_r, pe_r = ct_to_crib_u8(ct_routed)
        obs_r = evaluate_catalog_lossless(sc_pos, sc_inv, cb_r, pb_r, ce_r, pe_r, lp1, lp2, lp3, key_role="same_alpha")
        obs_r["bc_selected_keyword"] = sc_rep[obs_r["bc_selected_alpha_idx"]]
        shufs_routed = ["".join(s[r_perm[i]] for i in range(N_K4)) for s in shuffles_200]
        null_r = run_matched_nulls(sc_pos, sc_inv, shufs_routed, lp1, lp2, lp3, obs_r, key_role="same_alpha")
        route_results[rname] = {"observed": obs_r, "matched_null": null_r}
        print(
            f"[Route] {rname:30s} | BC={obs_r['bc_selected_ll_bc']:7.4f} (p={null_r['p_bc']:.4f}) | "
            f"BayesMix={obs_r['bayes_mix_pred_ll_ene']:7.4f} (p={null_r['p_bayes_mix_ene']:.4f}) | "
            f"J24={obs_r['unranked_joint24_max_ll']:7.4f} (p={null_r['p_joint24']:.4f})"
        )

    out = {
        "protocol_ref": "experiments/running_key_followup/keyed_tableau/PROTOCOL.md",
        "max_threads": MAX_THREADS,
        "dict_sha256": dict_sha,
        "catalog_sizes": {
            "sculpture_primary_unique_canons": len(sc_canons),
            "dict_4000_unique_canons": len(d4k_canons),
            "dict_full_unique_canons": len(full_canons),
        },
        "verification": verif,
        "k4_catalog_scans": stage_results,
        "representative_benchmark_dict4000": bench_out,
        "optional_fixed_routes_sculpture_primary": route_results,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    RESULTS_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {RESULTS_JSON} in {out['total_wall_sec']}s")


if __name__ == "__main__":
    main()
