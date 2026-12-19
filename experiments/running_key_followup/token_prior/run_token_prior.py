#!/usr/bin/env python3
"""Source-Independent Statistical & Structural Tests for Extracted Running Keys.

Follows experiments/running_key_followup/token_prior/PROTOCOL.md.
Strictly <= 2 compute threads. Writes results.json under token_prior/.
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
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import autokey_vigenere_decrypt, vigenere_encrypt
from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.running_key_followup.sources.fetch_and_normalize import (
    expand_ligatures_ascii,
    int_to_words,
)
from experiments.running_key_followup.sources.run_experiments import (
    ALPHABETS,
    ALPHA_MAP,
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
    encrypt_rk_97,
)
from experiments.running_key_followup.token_prior.fetch_corpus import (
    CACHE_DIR,
    MANIFEST_PATH,
    strip_pg_boilerplate,
)

OUT_DIR = Path(__file__).resolve().parent
RESULTS_JSON = OUT_DIR / "results.json"
MAX_THREADS = 2

# ---------------------------------------------------------------------------
# 1. Small-Alphabet Exact Oracle (4 symbols: A, B, C, D)
# ---------------------------------------------------------------------------

def run_small_alphabet_oracle() -> dict[str, Any]:
    """Verify exact normalization and order-0 / order-1 likelihood sums over all 4^5 = 1,024 sequences."""
    seq = np.array([0, 1, 2, 0, 1, 3, 2, 1, 0, 2, 3, 1, 1, 0, 3, 2], dtype=np.int32)
    # Order-0
    c0 = np.bincount(seq, minlength=4).astype(np.float64) + 1.0
    p0 = c0 / c0.sum()
    assert abs(float(p0.sum()) - 1.0) < 1e-12
    log_p0 = np.log(p0)

    # Order-1
    c1 = np.ones((4, 4), dtype=np.float64) * 0.5
    np.add.at(c1, (seq[:-1], seq[1:]), 1.0)
    p1 = c1 / c1.sum(axis=1, keepdims=True)
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-12)
    log_p1 = np.log(p1)

    sum_o0 = 0.0
    sum_o1 = 0.0
    for tup in itertools.product(range(4), repeat=5):
        ll0 = sum(float(log_p0[x]) for x in tup)
        ll1 = float(log_p0[tup[0]]) + sum(float(log_p1[tup[i - 1], tup[i]]) for i in range(1, 5))
        sum_o0 += math.exp(ll0)
        sum_o1 += math.exp(ll1)

    assert abs(sum_o0 - 1.0) < 1e-11, f"Order-0 oracle sum={sum_o0}"
    assert abs(sum_o1 - 1.0) < 1e-11, f"Order-1 oracle sum={sum_o1}"
    return {
        "alphabet_size": 4,
        "seq_len": 5,
        "enumerated_sequences": 1024,
        "order0_total_prob": round(sum_o0, 12),
        "order1_total_prob": round(sum_o1, 12),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# 2. Historical Token Normalizations & Feature Extraction
# ---------------------------------------------------------------------------

def tokenize_book(raw_body: str, norm_mode: str = "norm_default") -> list[str]:
    s = expand_ligatures_ascii(raw_body)
    s = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", s)

    if norm_mode == "norm_default":
        s = s.replace("'", "").replace("\u2019", "")
        return [w.upper() for w in re.findall(r"[A-Za-z]+", s)]
    elif norm_mode == "norm_split_apos_hyphen":
        # Split on both apostrophes and hyphens (every [A-Za-z]+ run is a token)
        return [w.upper() for w in re.findall(r"[A-Za-z]+", s)]
    elif norm_mode == "norm_spell_digits":
        def _repl(m: re.Match[str]) -> str:
            raw = m.group(0).replace(",", "")
            if raw.isdigit() and int(raw) <= 9999:
                return " " + int_to_words(int(raw)) + " "
            return " "
        s = re.sub(r"\b\d{1,4}(?:,\d{3})*\b", _repl, s)
        s = s.replace("'", "").replace("\u2019", "")
        return [w.upper() for w in re.findall(r"[A-Za-z]+", s)]
    else:
        raise ValueError(norm_mode)


def words_to_streams(words: list[str]) -> dict[str, np.ndarray]:
    """Return uint8 arrays in 0..25 for word_initial, word_final, word_len (0=len1..25=len26),
    and contiguous_english. Also count words with len > 26.
    """
    wi = np.array([ord(w[0]) - 65 for w in words], dtype=np.uint8)
    wf = np.array([ord(w[-1]) - 65 for w in words], dtype=np.uint8)
    wl = np.array([min(len(w), 26) - 1 for w in words], dtype=np.uint8)  # 0..25 -> len 1..26
    contig_str = "".join(words)
    ce = np.frombuffer(contig_str.encode("ascii"), dtype=np.uint8) - 65
    return {
        "word_initial": wi,
        "word_final": wf,
        "word_len": wl,
        "contiguous_english": ce,
    }


# ---------------------------------------------------------------------------
# 3. Order-0 & Order-1 Models (Explicitly Normalized)
# ---------------------------------------------------------------------------

def fit_markov_01(arrays: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Fit explicitly normalized order-0 (unigram) and order-1 (bigram) log-prob tables."""
    c0 = np.ones(26, dtype=np.float64) * 1.0  # Laplace alpha=1
    c1 = np.ones((26, 26), dtype=np.float64) * 0.5
    for arr in arrays:
        c0 += np.bincount(arr, minlength=26)
        if len(arr) > 1:
            np.add.at(c1, (arr[:-1], arr[1:]), 1.0)
    p0 = c0 / c0.sum()
    p1 = c1 / c1.sum(axis=1, keepdims=True)
    assert abs(float(p0.sum()) - 1.0) < 1e-12
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-12)
    return {"p0": p0, "log_p0": np.log(p0), "p1": p1, "log_p1": np.log(p1)}


def ll_order0(seq: np.ndarray, model: dict[str, np.ndarray]) -> float:
    return float(model["log_p0"][seq].mean())


def ll_order1(seq: np.ndarray, model: dict[str, np.ndarray]) -> float:
    if len(seq) == 0:
        return 0.0
    tot = float(model["log_p0"][seq[0]])
    if len(seq) > 1:
        tot += float(model["log_p1"][seq[:-1], seq[1:]].sum())
    return tot / len(seq)


# ---------------------------------------------------------------------------
# 4. Deduplicated Hand-Use Variant Catalog
# ---------------------------------------------------------------------------

LETTER_VARIANTS_6: list[tuple[str, str]] = [
    ("KRYPTOS", "vigenere"),
    ("KRYPTOS", "beaufort"),
    ("KRYPTOS", "variant"),
    ("STD", "vigenere"),
    ("STD", "beaufort"),
    ("STD", "variant"),
]

# 15 deduplicated length-encoding variants:
#   (alpha_name, len_conv, mode)
#   len_conv in {"L-ADD-0based", "L-ADD-1based", "L-RANK-KRY"}
#   Note: (STD, L-RANK) == (STD, L-ADD-0based), so excluded to avoid duplication!
LEN_VARIANTS_15: list[tuple[str, str, str]] = [
    ("KRYPTOS", "L-ADD-0based", "vigenere"),
    ("KRYPTOS", "L-ADD-0based", "beaufort"),
    ("KRYPTOS", "L-ADD-0based", "variant"),
    ("KRYPTOS", "L-ADD-1based", "vigenere"),
    ("KRYPTOS", "L-ADD-1based", "beaufort"),
    ("KRYPTOS", "L-ADD-1based", "variant"),
    ("KRYPTOS", "L-RANK-KRY", "vigenere"),
    ("KRYPTOS", "L-RANK-KRY", "beaufort"),
    ("KRYPTOS", "L-RANK-KRY", "variant"),
    ("STD", "L-ADD-0based", "vigenere"),
    ("STD", "L-ADD-0based", "beaufort"),
    ("STD", "L-ADD-0based", "variant"),
    ("STD", "L-ADD-1based", "vigenere"),
    ("STD", "L-ADD-1based", "beaufort"),
    ("STD", "L-ADD-1based", "variant"),
]


def recover_letter_key(ct_slice: str, pt_slice: str, alpha_name: str, mode: str) -> np.ndarray:
    """Return required key letters as A=0..Z=25 uint8 array."""
    alpha = ALPHABETS[alpha_name]
    mp = ALPHA_MAP[alpha_name]
    out = np.empty(len(ct_slice), dtype=np.uint8)
    for i, (c, p) in enumerate(zip(ct_slice, pt_slice)):
        ci, pi = mp[c], mp[p]
        if mode == "vigenere":
            ki = (ci - pi) % 26
        elif mode == "beaufort":
            ki = (ci + pi) % 26
        elif mode == "variant":
            ki = (pi - ci) % 26
        else:
            raise ValueError(mode)
        out[i] = ord(alpha[ki]) - 65
    return out


def recover_word_len_idx(ct_slice: str, pt_slice: str, alpha_name: str, len_conv: str, mode: str) -> np.ndarray:
    """Return required word-length indices in 0..25 (representing L = 1..26) for each crib char."""
    alpha = ALPHABETS[alpha_name]
    mp = ALPHA_MAP[alpha_name]
    out = np.empty(len(ct_slice), dtype=np.uint8)
    for i, (c, p) in enumerate(zip(ct_slice, pt_slice)):
        ci, pi = mp[c], mp[p]
        if mode == "vigenere":
            shift = (ci - pi) % 26
        elif mode == "beaufort":
            shift = (ci + pi) % 26
        elif mode == "variant":
            shift = (pi - ci) % 26
        else:
            raise ValueError(mode)

        if len_conv == "L-ADD-0based":
            # shift = (L - 1) mod 26 => L_idx = shift (0->len1 .. 25->len26)
            l_idx = shift
        elif len_conv == "L-ADD-1based":
            # shift = L mod 26 => L = 26 if shift==0 else shift => L_idx = (shift - 1) % 26
            l_idx = (shift - 1) % 26
        elif len_conv == "L-RANK-KRY":
            # letter = alpha[shift], and letter = chr(65 + L_idx) (A=len1..Z=len26)
            l_idx = ord(alpha[shift]) - 65
        else:
            raise ValueError(len_conv)
        out[i] = l_idx
    return out


def encrypt_with_word_len(
    plaintext: str,
    len_idx_97: np.ndarray,
    alpha_name: str,
    len_conv: str,
    mode: str,
) -> str:
    """Forward encryption using a 97-word length-index key (0..25 for L=1..26)."""
    alpha = ALPHABETS[alpha_name]
    mp = ALPHA_MAP[alpha_name]
    out = []
    for p, l_idx in zip(plaintext, len_idx_97):
        pi = mp[p]
        li = int(l_idx)
        if len_conv == "L-ADD-0based":
            shift = li
        elif len_conv == "L-ADD-1based":
            shift = (li + 1) % 26
        elif len_conv == "L-RANK-KRY":
            letter = chr(65 + li)
            shift = mp[letter]
        else:
            raise ValueError(len_conv)
        if mode == "vigenere":
            ci = (pi + shift) % 26
        elif mode == "beaufort":
            ci = (shift - pi) % 26
        elif mode == "variant":
            ci = (pi - shift) % 26
        else:
            raise ValueError(mode)
        out.append(alpha[ci])
    return "".join(out)


# ---------------------------------------------------------------------------
# 5. Scoring a Ciphertext under All Variants (BC-Only Selection + Held-Out ENE)
# ---------------------------------------------------------------------------

def score_ciphertext_family(
    ct: str,
    family: str,
    model: dict[str, np.ndarray],
    order: int,
) -> dict[str, Any]:
    """Score all frozen variants of `family` on `ct`.

    Selection is strictly on BERLINCLOCK (`LL_BC`).
    Evaluates held-out `LL_ENE` and post-freeze `EAST` diagnostics on the BC-selected top-1.
    Also returns separate unranked joint `max_LL_24`.
    """
    ct_bc = ct[BC_START : BC_START + 11]
    ct_ene = ct[ENE_START : ENE_START + 13]
    ll_fn = ll_order0 if order == 0 else ll_order1
    orients = ("fwd",) if order == 0 else ("fwd", "rev")

    best_bc_tuple: tuple[float, int] | None = None
    best_bc_rec: dict[str, Any] | None = None
    best_joint_24 = -1e9
    best_joint_label = ""
    v_idx = 0

    if family in ("word_initial", "word_final", "contiguous_english"):
        for a, m in LETTER_VARIANTS_6:
            k_bc = recover_letter_key(ct_bc, BC_WORD, a, m)
            k_ene = recover_letter_key(ct_ene, ENE_WORD, a, m)
            for ori in orients:
                kb = k_bc if ori == "fwd" else k_bc[::-1]
                ke = k_ene if ori == "fwd" else k_ene[::-1]
                ll_bc = ll_fn(kb, model)
                ll_ene = ll_fn(ke, model)
                ll_24 = (11.0 * ll_bc + 13.0 * ll_ene) / 24.0
                lbl = f"{a}/{m}/{ori}"
                if ll_24 > best_joint_24:
                    best_joint_24 = ll_24
                    best_joint_label = lbl
                cand = (ll_bc, -v_idx)
                if best_bc_tuple is None or cand > best_bc_tuple:
                    best_bc_tuple = cand
                    # Post-freeze EAST diagnostics (within ke; if rev, ke is reversed so map back)
                    k_ene_fwd = k_ene
                    e1_ll = ll_fn(k_ene_fwd[0:4] if ori == "fwd" else k_ene_fwd[0:4][::-1], model)
                    e2_ll = ll_fn(k_ene_fwd[9:13] if ori == "fwd" else k_ene_fwd[9:13][::-1], model)
                    best_bc_rec = {
                        "variant": lbl,
                        "ll_bc": round(ll_bc, 5),
                        "heldout_ll_ene": round(ll_ene, 5),
                        "postfreeze_east1_ll": round(e1_ll, 5),
                        "postfreeze_east2_ll": round(e2_ll, 5),
                    }
                v_idx += 1
    elif family == "word_len":
        for a, conv, m in LEN_VARIANTS_15:
            k_bc = recover_word_len_idx(ct_bc, BC_WORD, a, conv, m)
            k_ene = recover_word_len_idx(ct_ene, ENE_WORD, a, conv, m)
            for ori in orients:
                kb = k_bc if ori == "fwd" else k_bc[::-1]
                ke = k_ene if ori == "fwd" else k_ene[::-1]
                ll_bc = ll_fn(kb, model)
                ll_ene = ll_fn(ke, model)
                ll_24 = (11.0 * ll_bc + 13.0 * ll_ene) / 24.0
                lbl = f"{a}/{conv}/{m}/{ori}"
                if ll_24 > best_joint_24:
                    best_joint_24 = ll_24
                    best_joint_label = lbl
                cand = (ll_bc, -v_idx)
                if best_bc_tuple is None or cand > best_bc_tuple:
                    best_bc_tuple = cand
                    e1_ll = ll_fn(k_ene[0:4] if ori == "fwd" else k_ene[0:4][::-1], model)
                    e2_ll = ll_fn(k_ene[9:13] if ori == "fwd" else k_ene[9:13][::-1], model)
                    best_bc_rec = {
                        "variant": lbl,
                        "ll_bc": round(ll_bc, 5),
                        "heldout_ll_ene": round(ll_ene, 5),
                        "postfreeze_east1_ll": round(e1_ll, 5),
                        "postfreeze_east2_ll": round(e2_ll, 5),
                    }
                v_idx += 1
    else:
        raise ValueError(family)

    assert best_bc_rec is not None
    return {
        "bc_selected": best_bc_rec,
        "joint24_max_ll": round(best_joint_24, 5),
        "joint24_best_variant": best_joint_label,
    }


# ---------------------------------------------------------------------------
# 6. Exact Structural Word-Length Analysis vs Per-Work Empirical Distributions
# ---------------------------------------------------------------------------

def analyze_word_len_structural(eval_books_wl: dict[str, np.ndarray]) -> dict[str, Any]:
    ct_bc = K4_CIPHERTEXT[BC_START : BC_START + 11]
    ct_ene = K4_CIPHERTEXT[ENE_START : ENE_START + 13]

    seen_vecs: set[bytes] = set()
    variant_rows: list[dict[str, Any]] = []
    for a, conv, m in LEN_VARIANTS_15:
        l_bc = recover_word_len_idx(ct_bc, BC_WORD, a, conv, m) + 1  # 1..26
        l_ene = recover_word_len_idx(ct_ene, ENE_WORD, a, conv, m) + 1
        l_24 = np.concatenate([l_ene, l_bc])
        assert l_24.tobytes() not in seen_vecs, f"Duplicate word_len variant detected: {a}/{conv}/{m}"
        seen_vecs.add(l_24.tobytes())
        variant_rows.append({
            "variant": f"{a}/{conv}/{m}",
            "max_len_bc": int(l_bc.max()),
            "max_len_ene": int(l_ene.max()),
            "max_len_24": int(l_24.max()),
            "count_ge_15_in_24": int(np.sum(l_24 >= 15)),
            "count_ge_20_in_24": int(np.sum(l_24 >= 20)),
            "lengths_bc": [int(x) for x in l_bc],
            "lengths_ene": [int(x) for x in l_ene],
        })

    min_max_bc = min(r["max_len_bc"] for r in variant_rows)
    min_max_ene = min(r["max_len_ene"] for r in variant_rows)
    min_max_24 = min(r["max_len_24"] for r in variant_rows)
    min_ge15 = min(r["count_ge_15_in_24"] for r in variant_rows)
    min_ge20 = min(r["count_ge_20_in_24"] for r in variant_rows)

    # Compare directly against per-work empirical word-length distributions on the 4 held-out books
    per_work_emp: dict[str, Any] = {}
    for bid, wl_idx in eval_books_wl.items():
        lens = wl_idx.astype(np.int32) + 1  # 1..26
        n_win = len(lens) - N_K4 + 1
        # Sliding max over 11-word BC, 13-word ENE, and 24-word combined (positions 21..33 & 63..73)
        max_bc_arr = np.maximum.reduce([lens[BC_START + j : BC_START + j + n_win] for j in range(11)])
        max_ene_arr = np.maximum.reduce([lens[ENE_START + j : ENE_START + j + n_win] for j in range(13)])
        max_24_arr = np.maximum(max_bc_arr, max_ene_arr)
        cnt_ge15 = np.zeros(n_win, dtype=np.int32)
        cnt_ge20 = np.zeros(n_win, dtype=np.int32)
        for j in range(11):
            cnt_ge15 += (lens[BC_START + j : BC_START + j + n_win] >= 15)
            cnt_ge20 += (lens[BC_START + j : BC_START + j + n_win] >= 20)
        for j in range(13):
            cnt_ge15 += (lens[ENE_START + j : ENE_START + j + n_win] >= 15)
            cnt_ge20 += (lens[ENE_START + j : ENE_START + j + n_win] >= 20)

        per_work_emp[bid] = {
            "total_words": len(lens),
            "book_max_word_len_clamped26": int(lens.max()),
            "frac_words_ge_15": round(float(np.mean(lens >= 15)), 6),
            "frac_words_ge_20": round(float(np.mean(lens >= 20)), 6),
            "frac_24win_max_ge_k4_minmax24": round(float(np.mean(max_24_arr >= min_max_24)), 6),
            "frac_24win_cnt_ge15_ge_k4_min": round(float(np.mean(cnt_ge15 >= min_ge15)), 6),
            "frac_24win_cnt_ge20_ge_k4_min": round(float(np.mean(cnt_ge20 >= min_ge20)), 6),
            "median_24win_max_len": int(np.median(max_24_arr)),
            "p99_24win_max_len": int(np.quantile(max_24_arr, 0.99)),
        }

    return {
        "n_unique_variants_asserted": len(seen_vecs),
        "k4_min_max_word_len_bc": min_max_bc,
        "k4_min_max_word_len_ene": min_max_ene,
        "k4_min_max_word_len_24": min_max_24,
        "k4_min_count_ge_15_in_24": min_ge15,
        "k4_min_count_ge_20_in_24": min_ge20,
        "per_work_empirical_comparison": per_work_emp,
        "all_15_variants": variant_rows,
    }


# ---------------------------------------------------------------------------
# 7. Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()

    # Step 1: Small-alphabet exact oracle
    oracle = run_small_alphabet_oracle()
    print("[oracle] PASS:", oracle)

    # Step 2: Load author-disjoint train (6) and eval (4) books
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_raw: dict[str, str] = {}
    eval_raw: dict[str, str] = {}
    for b in manifest["books"]:
        p = CACHE_DIR / f"pg{b['pg_id']}.txt"
        body = strip_pg_boilerplate(p.read_text(encoding="utf-8", errors="replace"))
        if b["split"] == "train":
            train_raw[b["book_id"]] = body
        else:
            eval_raw[b["book_id"]] = body

    # Extract default streams for training and evaluation
    train_streams: dict[str, list[np.ndarray]] = {
        "word_initial": [], "word_final": [], "word_len": [], "contiguous_english": []
    }
    for bid, body in train_raw.items():
        st = words_to_streams(tokenize_book(body, "norm_default"))
        for k in train_streams:
            train_streams[k].append(st[k])

    models: dict[str, dict[str, np.ndarray]] = {
        k: fit_markov_01(arrs) for k, arrs in train_streams.items()
    }
    print("[train] Fitted normalized order-0 and order-1 models on 6 disjoint training authors.")

    eval_streams: dict[str, dict[str, np.ndarray]] = {}
    for bid, body in eval_raw.items():
        eval_streams[bid] = words_to_streams(tokenize_book(body, "norm_default"))

    # Step 3: Exact structural word-length analysis on K4 vs 4 held-out books
    struct_wl = analyze_word_len_structural({bid: st["word_len"] for bid, st in eval_streams.items()})
    print(
        f"[struct-word-len] min_max_bc={struct_wl['k4_min_max_word_len_bc']}, "
        f"min_max_ene={struct_wl['k4_min_max_word_len_ene']}, "
        f"min_max_24={struct_wl['k4_min_max_word_len_24']}, "
        f"min_cnt_ge15={struct_wl['k4_min_count_ge_15_in_24']}, "
        f"min_cnt_ge20={struct_wl['k4_min_count_ge_20_in_24']}"
    )
    for bid, pw in struct_wl["per_work_empirical_comparison"].items():
        print(
            f"   eval {bid:20s}: max_len={pw['book_max_word_len_clamped26']}, "
            f"p99_24win_max={pw['p99_24win_max_len']}, "
            f"frac_24win>=k4_minmax({struct_wl['k4_min_max_word_len_24']})={pw['frac_24win_max_ge_k4_minmax24']:.6f}, "
            f"frac_cnt>=15({struct_wl['k4_min_count_ge_15_in_24']})={pw['frac_24win_cnt_ge15_ge_k4_min']:.6f}"
        )

    # Step 4: Score Real K4 + 500 same-count K4 shuffles (Order-0 and Order-1)
    rng = random.Random(0x544F4B454E505231)
    k4_buf = list(K4_CIPHERTEXT)
    shuffles_500: list[str] = []
    for _ in range(500):
        b = k4_buf.copy()
        rng.shuffle(b)
        shuffles_500.append("".join(b))

    target_families = ["word_initial", "word_final", "word_len"]
    k4_results: dict[str, Any] = {}
    null_thresholds_1pct: dict[str, dict[str, float]] = {}

    for fam in target_families:
        k4_results[fam] = {}
        null_thresholds_1pct[fam] = {}
        for order in (0, 1):
            key_o = f"order{order}"
            obs = score_ciphertext_family(K4_CIPHERTEXT, fam, models[fam], order)

            def _one_shuf(ct: str) -> tuple[float, float, float]:
                r = score_ciphertext_family(ct, fam, models[fam], order)
                return (r["bc_selected"]["ll_bc"], r["bc_selected"]["heldout_ll_ene"], r["joint24_max_ll"])

            with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
                n_outs = list(ex.map(_one_shuf, shuffles_500))

            n_bc = np.array([x[0] for x in n_outs], dtype=np.float64)
            n_ene = np.array([x[1] for x in n_outs], dtype=np.float64)
            n_j24 = np.array([x[2] for x in n_outs], dtype=np.float64)

            obs_bc = obs["bc_selected"]["ll_bc"]
            obs_ene = obs["bc_selected"]["heldout_ll_ene"]
            obs_j24 = obs["joint24_max_ll"]

            p_bc = float((np.sum(n_bc >= obs_bc) + 1) / 501.0)
            p_ene = float((np.sum(n_ene >= obs_ene) + 1) / 501.0)
            p_j24 = float((np.sum(n_j24 >= obs_j24) + 1) / 501.0)

            null_thresholds_1pct[fam][f"{key_o}_bc"] = float(np.quantile(n_bc, 0.99))
            null_thresholds_1pct[fam][f"{key_o}_j24"] = float(np.quantile(n_j24, 0.99))

            k4_results[fam][key_o] = {
                "observed": obs,
                "null_500": {
                    "p_bc": round(p_bc, 5),
                    "p_heldout_ene": round(p_ene, 5),
                    "p_joint24": round(p_j24, 5),
                    "null_bc_mean": round(float(n_bc.mean()), 4),
                    "null_bc_q99": round(float(np.quantile(n_bc, 0.99)), 4),
                    "null_j24_mean": round(float(n_j24.mean()), 4),
                    "null_j24_q99": round(float(np.quantile(n_j24, 0.99)), 4),
                },
            }
            print(
                f"[K4] {fam:13s} {key_o} | BC={obs_bc:7.4f} (p={p_bc:.4f}) | "
                f"heldout_ENE={obs_ene:7.4f} (p={p_ene:.4f}) | "
                f"joint24={obs_j24:7.4f} (p={p_j24:.4f}) | top1={obs['bc_selected']['variant']}"
            )

    # Step 5: Positive Power (4 held-out authors x 100 disjoint windows = 400 per family),
    #         4-Way Cross-Rule Decoy Family-ID Confusion Matrix, & Per-Author Cluster Uncertainty
    print("[power] Evaluating 400 disjoint held-out positives per family (4 authors x 100) + cross-rule decoys...")
    power_results: dict[str, Any] = {}
    all_4_fams = ["word_initial", "word_final", "word_len", "contiguous_english"]

    # Also compute contiguous_english order-1 null mean/sd for fair cross-rule comparison
    for true_fam in all_4_fams:
        per_author_tpr_bc: dict[str, float] = {}
        per_author_tpr_j24: dict[str, float] = {}
        confusion_j24 = {f: 0 for f in all_4_fams}
        tot_n = 0
        tot_det_bc = 0
        tot_det_j24 = 0

        for bid, st in eval_streams.items():
            arr = st[true_fam]
            stride = max(N_K4 + 5, (len(arr) - N_K4 - 10) // 100)
            a_det_bc = 0
            a_det_j24 = 0
            for k in range(100):
                off = 10 + k * stride
                if off + N_K4 > len(arr):
                    break
                pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
                pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
                pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
                pt = "".join(pt_chars)
                key_u8 = arr[off : off + N_K4]

                if true_fam == "word_len":
                    a, conv, m = LEN_VARIANTS_15[k % len(LEN_VARIANTS_15)]
                    ct = encrypt_with_word_len(pt, key_u8, a, conv, m)
                else:
                    a, m = LETTER_VARIANTS_6[k % len(LETTER_VARIANTS_6)]
                    key_str = "".join(chr(int(x) + 65) for x in key_u8)
                    ct = encrypt_rk_97(pt, key_str, a, m, "fwd")

                # Score under all 4 families (order-1) for Family-ID & detection
                scores_j24 = {}
                for cand_f in all_4_fams:
                    sc = score_ciphertext_family(ct, cand_f, models[cand_f], order=1)
                    scores_j24[cand_f] = sc["joint24_max_ll"]
                    if cand_f == true_fam and true_fam in null_thresholds_1pct:
                        if sc["bc_selected"]["ll_bc"] >= null_thresholds_1pct[true_fam]["order1_bc"]:
                            a_det_bc += 1
                        if sc["joint24_max_ll"] >= null_thresholds_1pct[true_fam]["order1_j24"]:
                            a_det_j24 += 1

                # Family-ID winner (highest standardized/raw order-1 joint24 LL)
                winner = max(all_4_fams, key=lambda f: scores_j24[f])
                confusion_j24[winner] += 1
                tot_n += 1

            per_author_tpr_bc[bid] = round(a_det_bc / 100.0, 4)
            per_author_tpr_j24[bid] = round(a_det_j24 / 100.0, 4)
            tot_det_bc += a_det_bc
            tot_det_j24 += a_det_j24

        power_results[true_fam] = {
            "n_trials": tot_n,
            "pooled_tpr_bc_at_1pct_fpr": round(tot_det_bc / tot_n, 4) if true_fam in target_families else None,
            "pooled_tpr_j24_at_1pct_fpr": round(tot_det_j24 / tot_n, 4) if true_fam in target_families else None,
            "per_author_tpr_bc": per_author_tpr_bc if true_fam in target_families else None,
            "per_author_tpr_j24": per_author_tpr_j24 if true_fam in target_families else None,
            "family_id_accuracy": round(confusion_j24[true_fam] / tot_n, 4),
            "family_id_confusion": confusion_j24,
        }
        print(
            f"   [Power] {true_fam:18s}: TPR_BC={power_results[true_fam]['pooled_tpr_bc_at_1pct_fpr']} | "
            f"TPR_J24={power_results[true_fam]['pooled_tpr_j24_at_1pct_fpr']} | "
            f"FamID={power_results[true_fam]['family_id_accuracy']*100:5.1f}% | conf={confusion_j24}"
        )

    # Step 6: Negative Controls — 100 True Periodic (p=5..12) & 100 True Autokey (primer 5..10)
    print("[neg-ctrl] Evaluating 100 periodic and 100 autokey negative controls...")
    neg_controls: dict[str, Any] = {}
    for ctrl_kind in ("periodic_p5_12", "autokey_primer5_10"):
        fp_bc = {f: 0 for f in target_families}
        fp_j24 = {f: 0 for f in target_families}
        for k in range(100):
            pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
            pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_chars)
            alpha = KRYPTOS_ALPHABET if (k % 2 == 0) else STD_ALPHABET
            if ctrl_kind == "periodic_p5_12":
                p_len = 5 + (k % 8)
                key = "".join(rng.choice(STD_ALPHABET) for _ in range(p_len))
                ct = vigenere_encrypt(pt, key, alphabet=alpha)
            else:
                pr_len = 5 + (k % 6)
                primer = "".join(rng.choice(STD_ALPHABET) for _ in range(pr_len))
                # Plaintext autokey encryption: keystream = primer + pt[:-pr_len]
                ks = (primer + pt)[:N_K4]
                ct = vigenere_encrypt(pt, ks, alphabet=alpha)
                # Quick sanity check
                assert autokey_vigenere_decrypt(ct, primer, alphabet=alpha, ciphertext_autokey=False) == pt

            for fam in target_families:
                sc = score_ciphertext_family(ct, fam, models[fam], order=1)
                if sc["bc_selected"]["ll_bc"] >= null_thresholds_1pct[fam]["order1_bc"]:
                    fp_bc[fam] += 1
                if sc["joint24_max_ll"] >= null_thresholds_1pct[fam]["order1_j24"]:
                    fp_j24[fam] += 1

        neg_controls[ctrl_kind] = {
            "n_trials": 100,
            "fpr_bc_at_1pct_shuf_thresh": {f: round(fp_bc[f] / 100.0, 4) for f in target_families},
            "fpr_j24_at_1pct_shuf_thresh": {f: round(fp_j24[f] / 100.0, 4) for f in target_families},
        }
        print(f"   [NegCtrl] {ctrl_kind}: FPR_J24={neg_controls[ctrl_kind]['fpr_j24_at_1pct_shuf_thresh']}")

    # Step 7: Historical Token-Normalization Sensitivity on Unseen Held-Out Works (Wells + Stevenson)
    print("[norm-sens] Evaluating historical token-normalization sensitivity on unseen eval books...")
    norm_sens: dict[str, Any] = {}
    for nmode in ("norm_default", "norm_split_apos_hyphen", "norm_spell_digits"):
        sens_books = ["wells_worlds", "stevenson_treasure"]
        per_fam_tpr: dict[str, list[float]] = {f: [] for f in target_families}
        max_len_obs = 0
        for bid in sens_books:
            st = words_to_streams(tokenize_book(eval_raw[bid], nmode))
            max_len_obs = max(max_len_obs, int(st["word_len"].max()) + 1)
            for fam in target_families:
                arr = st[fam]
                stride = max(N_K4 + 5, (len(arr) - N_K4 - 10) // 50)
                det = 0
                for k in range(50):
                    off = 10 + k * stride
                    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
                    pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
                    pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
                    pt = "".join(pt_chars)
                    key_u8 = arr[off : off + N_K4]
                    if fam == "word_len":
                        a, conv, m = LEN_VARIANTS_15[k % len(LEN_VARIANTS_15)]
                        ct = encrypt_with_word_len(pt, key_u8, a, conv, m)
                    else:
                        a, m = LETTER_VARIANTS_6[k % len(LETTER_VARIANTS_6)]
                        ct = encrypt_rk_97(pt, "".join(chr(int(x) + 65) for x in key_u8), a, m, "fwd")
                    sc = score_ciphertext_family(ct, fam, models[fam], order=1)
                    if sc["joint24_max_ll"] >= null_thresholds_1pct[fam]["order1_j24"]:
                        det += 1
                per_fam_tpr[fam].append(det / 50.0)
        norm_sens[nmode] = {
            "max_word_len_clamped26": max_len_obs,
            "mean_tpr_j24_at_1pct_fpr": {f: round(float(np.mean(v)), 4) for f, v in per_fam_tpr.items()},
        }
        print(f"   [NormSens] {nmode:24s}: TPR_J24={norm_sens[nmode]['mean_tpr_j24_at_1pct_fpr']}")

    out = {
        "protocol_ref": "experiments/running_key_followup/token_prior/PROTOCOL.md",
        "max_threads": MAX_THREADS,
        "small_alphabet_oracle": oracle,
        "word_len_structural_analysis": struct_wl,
        "k4_conditional_likelihoods": k4_results,
        "positive_power_and_cross_rule_decoys": power_results,
        "negative_controls_periodic_autokey": neg_controls,
        "historical_normalization_sensitivity": norm_sens,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    RESULTS_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {RESULTS_JSON} in {out['total_wall_sec']}s")


if __name__ == "__main__":
    main()
