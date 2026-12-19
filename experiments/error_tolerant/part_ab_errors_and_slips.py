"""Error-tolerant & phase-slip exact re-verification for Kryptos K4 (Part A & Part B).

Part A (1-2 character table-lookup errors tolerated):
  A1: Single-layer periodic polyalphabetic (STD/KRY x Vig/Beau/Var, p=1..20).
      Exact max crib matches (out of 24), enumerate all >= 22/24, non-crib 73-char IoC & bigram.
  A2: Single-layer Autokey (PT / CT, L=1..12, 6 modes) and Progressive Key (p=1..12, d=1..25, 6 modes).
      Exact max crib matches, enumerate all >= 22/24, non-crib 73-char IoC & bigram.
  A3: 2-stage Columnar Transposition (w=2..7 all 5,912 perms x fwd/inv x Sub->Trans / Trans->Sub)
      x Periodic Substitution (p=2..12 x 6 modes).
      Exact vectorized scan recording all >= 23/24 and >= 22/24 candidates, full decryption &
      IoC / English bigram scoring on all-97 and non-crib-73.

Part B (Single key phase slip anywhere in 1..96, including inside cribs):
  B1: Single-layer Periodic Substitution (p=2..18 x 6 modes x slip_pos=1..96 x delta=1..p-1).
      Exact exhaustive search for 24/24 and 23/24 (1 slip + 1 table error).
  B2: Small-width Columnar Transposition (w=2..6 all 872 perms x fwd/inv x 2 cipher orders)
      x Single Phase Slip (p=2..10 x slip_pos=1..96 x delta=1..p-1 x 6 modes).
      Exact search for 24/24 matches (via exact 23-split equivalence reduction + full expansion).

Validation:
  - Planted synthetic positive tests (assert 100% recovery) for A1, A2, A3, B1, B2.
  - Shuffled negative controls (200 trials for A1/A2/B1; 20-30 trials for A3/B2).
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import ENGLISH_FREQ, index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)
assert N == 97

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
MODES: list[tuple[str, str]] = [
    ("STD", "vigenere"),
    ("STD", "beaufort"),
    ("STD", "variant"),
    ("KRY", "vigenere"),
    ("KRY", "beaufort"),
    ("KRY", "variant"),
]

CRIB_POS_LIST: list[int] = sorted(CRIB_CHARS.keys())
CRIB_POS_ARR: np.ndarray = np.array(CRIB_POS_LIST, dtype=np.int32)
CRIB_POS_SET: frozenset[int] = frozenset(CRIB_POS_LIST)
NONCRIB_POS_LIST: list[int] = [i for i in range(N) if i not in CRIB_POS_SET]
NONCRIB_BIGRAM_IDX: list[int] = [
    i for i in range(N - 1) if (i not in CRIB_POS_SET and (i + 1) not in CRIB_POS_SET)
]
assert len(CRIB_POS_LIST) == 24
assert len(NONCRIB_POS_LIST) == 73
assert len(NONCRIB_BIGRAM_IDX) == 70

# Precompute P_crib arrays in STD and KRY indexings
P_CRIB_ARRS: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][CRIB_CHARS[i]] for i in CRIB_POS_LIST], dtype=np.int32)
    for name in ALPHABETS
}

# Precompute monogram log-prob arrays in STD and KRY indexings
MONO_LOGP: dict[str, np.ndarray] = {
    name: np.array([math.log(ENGLISH_FREQ[ch] / 100.0) for ch in alpha], dtype=np.float64)
    for name, alpha in ALPHABETS.items()
}

# ---------------------------------------------------------------------------
# Standard English Bigram Log-Probability Matrix (26x26, STD A=0..Z=25)
# Top ~160 English bigrams from Norvig/Brown corpus percentages, with smoothed
# monogram-product fallback for rarer bigrams, normalized to sum to 1.0.
# ---------------------------------------------------------------------------
_TOP_BIGRAMS_PCT: dict[str, float] = {
    "TH": 3.56, "HE": 3.07, "IN": 2.43, "ER": 2.05, "AN": 1.99, "RE": 1.85,
    "ON": 1.76, "AT": 1.49, "EN": 1.45, "ND": 1.35, "TI": 1.34, "ES": 1.34,
    "OR": 1.28, "TE": 1.20, "OF": 1.17, "ED": 1.17, "IS": 1.13, "IT": 1.12,
    "AL": 1.09, "AR": 1.07, "ST": 1.05, "TO": 1.04, "NT": 1.04, "NG": 0.95,
    "SE": 0.93, "HA": 0.93, "AS": 0.87, "OU": 0.87, "IO": 0.83, "LE": 0.83,
    "VE": 0.83, "CO": 0.79, "ME": 0.79, "DE": 0.76, "HI": 0.76, "RI": 0.73,
    "RO": 0.73, "IC": 0.70, "NE": 0.69, "EA": 0.69, "RA": 0.69, "CE": 0.65,
    "LI": 0.62, "CH": 0.60, "LL": 0.58, "BE": 0.58, "MA": 0.57, "SI": 0.55,
    "OM": 0.55, "UR": 0.54, "CA": 0.54, "EL": 0.53, "TA": 0.53, "LA": 0.53,
    "NS": 0.51, "DI": 0.50, "FO": 0.49, "HO": 0.48, "PE": 0.48, "EC": 0.48,
    "PR": 0.47, "NO": 0.46, "CT": 0.46, "US": 0.45, "AC": 0.45, "OT": 0.44,
    "IL": 0.43, "TR": 0.43, "LY": 0.42, "NC": 0.42, "ET": 0.41, "UT": 0.40,
    "SS": 0.40, "SO": 0.40, "RS": 0.40, "UN": 0.40, "LO": 0.39, "WA": 0.38,
    "GE": 0.38, "IE": 0.38, "WH": 0.38, "EE": 0.38, "WI": 0.37, "EM": 0.37,
    "AD": 0.37, "OL": 0.36, "RT": 0.36, "PO": 0.36, "WE": 0.36, "NA": 0.35,
    "UL": 0.35, "NI": 0.34, "TS": 0.34, "MO": 0.34, "OW": 0.33, "PA": 0.32,
    "IM": 0.32, "MI": 0.32, "AI": 0.32, "SH": 0.32, "IR": 0.32, "SU": 0.31,
    "ID": 0.30, "OS": 0.29, "IV": 0.29, "IA": 0.29, "AM": 0.28, "FI": 0.28,
    "CI": 0.28, "VI": 0.27, "PL": 0.27, "IG": 0.26, "TU": 0.26, "EV": 0.25,
    "LD": 0.25, "RY": 0.25, "MP": 0.24, "FE": 0.24, "BL": 0.23, "AB": 0.23,
    "GH": 0.23, "TY": 0.23, "OP": 0.22, "WO": 0.22, "SA": 0.22, "AY": 0.22,
    "EX": 0.21, "KE": 0.21, "FR": 0.21, "OO": 0.21, "AV": 0.20, "AG": 0.20,
    "IF": 0.20, "AP": 0.20, "GR": 0.20, "OD": 0.20, "BO": 0.20, "SP": 0.19,
    "RD": 0.19, "DO": 0.19, "UC": 0.19, "BU": 0.19, "EI": 0.18, "OV": 0.18,
    "BY": 0.18, "RM": 0.18, "EP": 0.18, "TT": 0.18, "OC": 0.17, "FA": 0.17,
    "EF": 0.17, "CU": 0.17, "RN": 0.17, "SC": 0.16, "GI": 0.15, "DA": 0.15,
    "YO": 0.15, "CR": 0.15, "CL": 0.15, "DU": 0.15, "GA": 0.15, "QU": 0.15,
    "CK": 0.15, "NO": 0.46, "EW": 0.12, "WR": 0.10, "KN": 0.08, "PH": 0.09,
    "EY": 0.14, "AW": 0.08, "AU": 0.12, "RK": 0.11, "NK": 0.09, "LK": 0.05,
}


def _build_bigram_logp() -> np.ndarray:
    mat = np.zeros((26, 26), dtype=np.float64)
    for i, c1 in enumerate(STD_ALPHABET):
        for j, c2 in enumerate(STD_ALPHABET):
            bg = c1 + c2
            if bg in _TOP_BIGRAMS_PCT:
                mat[i, j] = _TOP_BIGRAMS_PCT[bg] / 100.0
            else:
                # Smoothed independent monogram fallback scaled down
                mat[i, j] = 0.25 * (ENGLISH_FREQ[c1] / 100.0) * (ENGLISH_FREQ[c2] / 100.0) + 1e-6
    mat /= mat.sum()
    return np.log(mat)


BIGRAM_LOGP_STD: np.ndarray = _build_bigram_logp()


def score_plaintext(pt: str) -> dict[str, float]:
    """Compute IoC and English bigram/monogram scores on all-97 and non-crib-73."""
    noncrib_str = "".join(pt[i] for i in NONCRIB_POS_LIST)
    arr = [ord(ch) - 65 for ch in pt]
    bg_all = sum(BIGRAM_LOGP_STD[arr[i], arr[i + 1]] for i in range(N - 1)) / (N - 1)
    bg_nc = sum(BIGRAM_LOGP_STD[arr[i], arr[i + 1]] for i in NONCRIB_BIGRAM_IDX) / len(NONCRIB_BIGRAM_IDX)
    return {
        "ioc_all97": round(index_of_coincidence(pt), 5),
        "ioc_noncrib73": round(index_of_coincidence(noncrib_str), 5),
        "bigram_all97": round(float(bg_all), 4),
        "bigram_noncrib": round(float(bg_nc), 4),
        "monogram_noncrib73": round(monogram_log_likelihood(noncrib_str), 4),
    }


def encode_arr(text: str, alpha_name: str) -> np.ndarray:
    idx = ALPHA_IDX[alpha_name]
    return np.array([idx[ch] for ch in text], dtype=np.int32)


def decode_arr(arr: np.ndarray, alpha_name: str) -> str:
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v)] for v in arr)


def key_from_cp_vec(c_arr: np.ndarray, p_arr: np.ndarray, variant: str) -> np.ndarray:
    if variant == "vigenere":
        return (c_arr - p_arr) % 26
    if variant == "beaufort":
        return (c_arr + p_arr) % 26
    if variant == "variant":
        return (p_arr - c_arr) % 26
    raise ValueError(variant)


def pt_from_ck_vec(c_arr: np.ndarray, k_arr: np.ndarray, variant: str) -> np.ndarray:
    if variant == "vigenere":
        return (c_arr - k_arr) % 26
    if variant == "beaufort":
        return (k_arr - c_arr) % 26
    if variant == "variant":
        return (c_arr + k_arr) % 26
    raise ValueError(variant)


def ct_from_pk_vec(p_arr: np.ndarray, k_arr: np.ndarray, variant: str) -> np.ndarray:
    if variant == "vigenere":
        return (p_arr + k_arr) % 26
    if variant == "beaufort":
        return (k_arr - p_arr) % 26
    if variant == "variant":
        return (p_arr - k_arr) % 26
    raise ValueError(variant)


def choose_optimal_key_from_classes(
    c_arr: np.ndarray,
    class_of_all: np.ndarray,
    crib_classes: np.ndarray,
    crib_k_req: np.ndarray,
    p: int,
    alpha_name: str,
    variant: str,
    noncrib_mask_in_sub: np.ndarray,
    offset_all: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Pick optimal key K[0..p-1] maximizing crib matches; break ties / fill empty classes
    by maximizing English monogram log-likelihood on non-crib characters in that class.

    Returns (key_arr, total_crib_matches, unconstrained_cosets).
    """
    mono = MONO_LOGP[alpha_name]
    key = np.zeros(p, dtype=np.int32)
    total_matches = 0
    unconstrained = 0
    for r in range(p):
        mask_c = crib_classes == r
        vals = crib_k_req[mask_c]
        if len(vals) == 0:
            unconstrained += 1
            candidates = list(range(26))
        else:
            cnt = Counter(int(v) for v in vals)
            mx = max(cnt.values())
            total_matches += mx
            candidates = [k for k, c in cnt.items() if c == mx]

        if len(candidates) == 1:
            key[r] = candidates[0]
        else:
            pos_mask = (class_of_all == r) & noncrib_mask_in_sub
            c_sub = c_arr[pos_mask]
            if len(c_sub) == 0:
                key[r] = candidates[0]
            else:
                off_sub = offset_all[pos_mask] if offset_all is not None else None
                best_k = candidates[0]
                best_ll = -1e18
                for k_cand in candidates:
                    k_eff = (k_cand + off_sub) % 26 if off_sub is not None else k_cand
                    p_sub = pt_from_ck_vec(c_sub, k_eff, variant)
                    ll = float(mono[p_sub].sum())
                    if ll > best_ll:
                        best_ll = ll
                        best_k = k_cand
                key[r] = best_k
    return key, total_matches, unconstrained


# ---------------------------------------------------------------------------
# Columnar Transposition Utilities
# ---------------------------------------------------------------------------
def columnar_fwd_map(n: int, perm: tuple[int, ...]) -> np.ndarray:
    """Return fwd_map where Y[out_pos] = X[fwd_map[out_pos]].
    Write X row-by-row into width-w grid; read out column-by-column in order `perm`.
    """
    w = len(perm)
    q, rem = divmod(n, w)
    out = np.empty(n, dtype=np.int32)
    idx = 0
    for col in perm:
        col_len = q + (1 if col < rem else 0)
        for r in range(col_len):
            out[idx] = r * w + col
            idx += 1
    assert idx == n
    return out


def invert_map(m: np.ndarray) -> np.ndarray:
    inv = np.empty_like(m)
    inv[m] = np.arange(len(m), dtype=m.dtype)
    return inv


def build_columnar_bank(w_min: int, w_max: int) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Build all columnar transposition maps for w in w_min..w_max, both fwd and inv.

    Returns:
      meta: list of dicts {w, perm, dir}
      src_all: (M, 97) int32 where Y[j] = X[src_all[m, j]]
      dst_all: (M, 97) int32 where dst_all = invert(src_all), so X[i] goes to Y[dst_all[m, i]]
    """
    meta: list[dict[str, Any]] = []
    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    for w in range(w_min, w_max + 1):
        for perm in permutations(range(w)):
            fwd = columnar_fwd_map(N, perm)
            inv = invert_map(fwd)
            # dir = "fwd": Y[j] = X[fwd[j]], inverse is inv
            meta.append({"w": w, "perm": perm, "dir": "fwd"})
            src_list.append(fwd)
            dst_list.append(inv)
            # dir = "inv": Y[j] = X[inv[j]], inverse is fwd
            meta.append({"w": w, "perm": perm, "dir": "inv"})
            src_list.append(inv)
            dst_list.append(fwd)
    return meta, np.stack(src_list, axis=0), np.stack(dst_list, axis=0)


# ---------------------------------------------------------------------------
# PART A1: Single-layer Periodic Polyalphabetic (p=1..20 x 6 modes)
# ---------------------------------------------------------------------------
def run_part_a1(ct: str, collect_candidates: bool = True) -> dict[str, Any]:
    noncrib_mask = np.ones(N, dtype=bool)
    noncrib_mask[CRIB_POS_ARR] = False
    pos_all = np.arange(N, dtype=np.int32)

    max_by_p: dict[int, int] = {p: 0 for p in range(1, 21)}
    global_max = 0
    count_ge22 = 0
    count_ge23 = 0
    count_24 = 0
    candidates: list[dict[str, Any]] = []

    c_encoded = {a: encode_arr(ct, a) for a in ALPHABETS}

    for alpha_name, variant in MODES:
        c_arr = c_encoded[alpha_name]
        c_crib = c_arr[CRIB_POS_ARR]
        k_req = key_from_cp_vec(c_crib, P_CRIB_ARRS[alpha_name], variant)

        for p in range(1, 21):
            crib_cls = CRIB_POS_ARR % p
            # Exact max matches
            matches = 0
            for r in range(p):
                vals = k_req[crib_cls == r]
                if len(vals) > 0:
                    matches += Counter(int(v) for v in vals).most_common(1)[0][1]
            if matches > max_by_p[p]:
                max_by_p[p] = matches
            if matches > global_max:
                global_max = matches
            if matches >= 22:
                count_ge22 += 1
                if matches >= 23:
                    count_ge23 += 1
                if matches == 24:
                    count_24 += 1
                if collect_candidates:
                    cls_all = pos_all % p
                    key, m_chk, uncons = choose_optimal_key_from_classes(
                        c_arr, cls_all, crib_cls, k_req, p, alpha_name, variant, noncrib_mask
                    )
                    assert m_chk == matches
                    pt_arr = pt_from_ck_vec(c_arr, key[cls_all], variant)
                    pt_str = decode_arr(pt_arr, alpha_name)
                    scores = score_plaintext(pt_str)
                    mismatches = [
                        i for i in CRIB_POS_LIST if pt_str[i] != CRIB_CHARS[i]
                    ]
                    candidates.append({
                        "alpha": alpha_name,
                        "variant": variant,
                        "p": p,
                        "matches": matches,
                        "key": decode_arr(key, alpha_name),
                        "unconstrained_cosets": uncons,
                        "mismatch_positions": mismatches,
                        **scores,
                        "plaintext": pt_str,
                    })

    candidates.sort(key=lambda x: (x["matches"], x["bigram_noncrib"], x["ioc_noncrib73"]), reverse=True)
    return {
        "global_max": global_max,
        "max_by_p": max_by_p,
        "count_ge22": count_ge22,
        "count_ge23": count_ge23,
        "count_24": count_24,
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# PART A2: Single-layer Autokey (PT / CT, L=1..12) & Progressive Key (p=1..12, d=1..25)
# ---------------------------------------------------------------------------
def run_part_a2(ct: str, collect_candidates: bool = True) -> dict[str, Any]:
    c_encoded = {a: encode_arr(ct, a) for a in ALPHABETS}
    noncrib_mask = np.ones(N, dtype=bool)
    noncrib_mask[CRIB_POS_ARR] = False
    pos_all = np.arange(N, dtype=np.int32)

    # --- 1. CT-Autokey (L=1..12 x 6 modes) ---
    ct_ak_max = 0
    ct_ak_ge22 = 0
    ct_ak_cands: list[dict[str, Any]] = []
    for alpha_name, variant in MODES:
        c_arr = c_encoded[alpha_name]
        p_crib = P_CRIB_ARRS[alpha_name]
        mono = MONO_LOGP[alpha_name]
        for L in range(1, 13):
            # For i >= L, K[i] = C[i - L]. All cribs have i >= 21 >= 12 >= L.
            p_dec_crib = pt_from_ck_vec(c_arr[CRIB_POS_ARR], c_arr[CRIB_POS_ARR - L], variant)
            matches = int(np.sum(p_dec_crib == p_crib))
            if matches > ct_ak_max:
                ct_ak_max = matches
            if matches >= 22:
                ct_ak_ge22 += 1
                if collect_candidates:
                    pt_arr = np.empty(N, dtype=np.int32)
                    # Optimize primer[0..L-1] by monogram log-likelihood
                    primer = np.empty(L, dtype=np.int32)
                    for r in range(L):
                        best_k = int(np.argmax(mono[pt_from_ck_vec(c_arr[r], np.arange(26), variant)]))
                        primer[r] = best_k
                        pt_arr[r] = pt_from_ck_vec(c_arr[r], best_k, variant)
                    pt_arr[L:] = pt_from_ck_vec(c_arr[L:], c_arr[:-L], variant)
                    pt_str = decode_arr(pt_arr, alpha_name)
                    scores = score_plaintext(pt_str)
                    mismatches = [i for i in CRIB_POS_LIST if pt_str[i] != CRIB_CHARS[i]]
                    ct_ak_cands.append({
                        "family": "ct_autokey",
                        "alpha": alpha_name,
                        "variant": variant,
                        "L": L,
                        "matches": matches,
                        "primer": decode_arr(primer, alpha_name),
                        "mismatch_positions": mismatches,
                        **scores,
                        "plaintext": pt_str,
                    })

    # --- 2. PT-Autokey (L=1..12 x 6 modes, exact global optimum over all 26^L primers) ---
    pt_ak_max = 0
    pt_ak_ge22 = 0
    pt_ak_cands: list[dict[str, Any]] = []
    # Precompute crib lookup array (-1 if non-crib)
    crib_lookup: dict[str, np.ndarray] = {}
    for a in ALPHABETS:
        arr = np.full(N, -1, dtype=np.int32)
        for pos, ch in CRIB_CHARS.items():
            arr[pos] = ALPHA_IDX[a][ch]
        crib_lookup[a] = arr

    for alpha_name, variant in MODES:
        c_arr = c_encoded[alpha_name]
        clook = crib_lookup[alpha_name]
        mono = MONO_LOGP[alpha_name]
        for L in range(1, 13):
            total_matches = 0
            best_primer = np.zeros(L, dtype=np.int32)
            full_pt = np.empty(N, dtype=np.int32)
            for r in range(L):
                chain_pos = np.arange(r, N, L, dtype=np.int32)
                c_chain = c_arr[chain_pos]
                cr_chain = clook[chain_pos]
                is_crib = cr_chain >= 0
                is_noncrib = ~is_crib
                # Evaluate all 26 starting primer[r] values simultaneously!
                p_vals = np.empty((26, len(chain_pos)), dtype=np.int32)
                k_curr = np.arange(26, dtype=np.int32)
                for step in range(len(chain_pos)):
                    p_step = pt_from_ck_vec(c_chain[step], k_curr, variant)
                    p_vals[:, step] = p_step
                    k_curr = p_step
                # Count crib matches for each of 26 primer values
                if np.any(is_crib):
                    m_counts = np.sum(p_vals[:, is_crib] == cr_chain[None, is_crib], axis=1)
                else:
                    m_counts = np.zeros(26, dtype=np.int32)
                mx = int(m_counts.max())
                total_matches += mx
                tied = np.where(m_counts == mx)[0]
                if len(tied) == 1:
                    chosen = int(tied[0])
                else:
                    # Break ties by monogram log-likelihood on non-crib positions in chain
                    if np.any(is_noncrib):
                        lls = mono[p_vals[tied][:, is_noncrib]].sum(axis=1)
                        chosen = int(tied[int(np.argmax(lls))])
                    else:
                        chosen = int(tied[0])
                best_primer[r] = chosen
                full_pt[chain_pos] = p_vals[chosen]

            if total_matches > pt_ak_max:
                pt_ak_max = total_matches
            if total_matches >= 22:
                pt_ak_ge22 += 1
                if collect_candidates:
                    pt_str = decode_arr(full_pt, alpha_name)
                    scores = score_plaintext(pt_str)
                    mismatches = [i for i in CRIB_POS_LIST if pt_str[i] != CRIB_CHARS[i]]
                    pt_ak_cands.append({
                        "family": "pt_autokey",
                        "alpha": alpha_name,
                        "variant": variant,
                        "L": L,
                        "matches": total_matches,
                        "primer": decode_arr(best_primer, alpha_name),
                        "mismatch_positions": mismatches,
                        **scores,
                        "plaintext": pt_str,
                    })

    # --- 3. Progressive Key (p=1..12, d=1..25 x 6 modes) ---
    # K_eff[i] = (K[i % p] + d * (i // p)) % 26
    prog_max = 0
    prog_ge22 = 0
    prog_ge23 = 0
    prog_24 = 0
    prog_cands: list[dict[str, Any]] = []
    d_vals = np.arange(1, 26, dtype=np.int32)  # (25,)
    row_25 = np.arange(25, dtype=np.int32)

    for alpha_name, variant in MODES:
        c_arr = c_encoded[alpha_name]
        k_req = key_from_cp_vec(c_arr[CRIB_POS_ARR], P_CRIB_ARRS[alpha_name], variant)  # (24,)
        for p in range(1, 13):
            crib_cls = CRIB_POS_ARR % p
            crib_blk = CRIB_POS_ARR // p
            # base_k[d_idx, crib_idx] = (k_req - d * blk) % 26 -> shape (25, 24)
            base_k = (k_req[None, :] - d_vals[:, None] * crib_blk[None, :]) % 26
            codes = crib_cls[None, :] * 26 + base_k  # (25, 24)
            counts = np.zeros((25, p * 26), dtype=np.uint8)
            for k in range(24):
                counts[row_25, codes[:, k]] += 1
            matches_arr = counts.reshape(25, p, 26).max(axis=2).sum(axis=1)
            mx = int(matches_arr.max())
            if mx > prog_max:
                prog_max = mx
            hit_idxs = np.where(matches_arr >= 22)[0]
            if len(hit_idxs) > 0:
                prog_ge22 += len(hit_idxs)
                prog_ge23 += int(np.sum(matches_arr >= 23))
                prog_24 += int(np.sum(matches_arr == 24))
                if collect_candidates:
                    cls_all = pos_all % p
                    blk_all = pos_all // p
                    for di in hit_idxs:
                        d = int(d_vals[di])
                        off_all = (d * blk_all) % 26
                        key, m_chk, uncons = choose_optimal_key_from_classes(
                            c_arr, cls_all, crib_cls, base_k[di], p, alpha_name, variant,
                            noncrib_mask, offset_all=off_all
                        )
                        assert m_chk == int(matches_arr[di])
                        k_eff = (key[cls_all] + off_all) % 26
                        pt_arr = pt_from_ck_vec(c_arr, k_eff, variant)
                        pt_str = decode_arr(pt_arr, alpha_name)
                        scores = score_plaintext(pt_str)
                        mismatches = [i for i in CRIB_POS_LIST if pt_str[i] != CRIB_CHARS[i]]
                        prog_cands.append({
                            "family": "progressive",
                            "alpha": alpha_name,
                            "variant": variant,
                            "p": p,
                            "d": d,
                            "matches": int(matches_arr[di]),
                            "key": decode_arr(key, alpha_name),
                            "unconstrained_cosets": uncons,
                            "mismatch_positions": mismatches,
                            **scores,
                            "plaintext": pt_str,
                        })

    ct_ak_cands.sort(key=lambda x: (x["matches"], x["bigram_noncrib"]), reverse=True)
    pt_ak_cands.sort(key=lambda x: (x["matches"], x["bigram_noncrib"]), reverse=True)
    prog_cands.sort(key=lambda x: (x["matches"], x["bigram_noncrib"]), reverse=True)

    return {
        "ct_autokey": {"max": ct_ak_max, "count_ge22": ct_ak_ge22, "candidates": ct_ak_cands},
        "pt_autokey": {"max": pt_ak_max, "count_ge22": pt_ak_ge22, "candidates": pt_ak_cands},
        "progressive": {
            "max": prog_max,
            "count_ge22": prog_ge22,
            "count_ge23": prog_ge23,
            "count_24": prog_24,
            "candidates": prog_cands,
        },
    }


# ---------------------------------------------------------------------------
# PART A3: Columnar Transposition (w=2..7, 5,912 perms x fwd/inv x 2 orders)
#          x Periodic Sub (p=2..12 x 6 modes), tolerating 1-2 errors (>=22/24)
# ---------------------------------------------------------------------------
def decrypt_col_periodic(
    c_arr: np.ndarray,
    src_map: np.ndarray,
    dst_map: np.ndarray,
    order: str,
    p: int,
    alpha_name: str,
    variant: str,
) -> tuple[str, str, int, int]:
    """Reconstruct optimal key and decrypt 97-char plaintext for a columnar+periodic hit.
    Returns (pt_str, key_str, matches, unconstrained_cosets).
    """
    pos_all = np.arange(N, dtype=np.int32)
    c_crib = c_arr[dst_map[CRIB_POS_ARR]]
    k_req = key_from_cp_vec(c_crib, P_CRIB_ARRS[alpha_name], variant)

    if order == "Sub->Trans":
        # X = Sub(P), C = T(X) => X[i] = C[dst[i]]
        x_arr = c_arr[dst_map]
        cls_all = pos_all % p
        crib_cls = CRIB_POS_ARR % p
        noncrib_mask = np.ones(N, dtype=bool)
        noncrib_mask[CRIB_POS_ARR] = False
        key, matches, uncons = choose_optimal_key_from_classes(
            x_arr, cls_all, crib_cls, k_req, p, alpha_name, variant, noncrib_mask
        )
        pt_arr = pt_from_ck_vec(x_arr, key[cls_all], variant)
    elif order == "Trans->Sub":
        # X = T(P), C = Sub(X) => X[j] = P[src[j]]; crib i is at j = dst[i]
        cls_all = pos_all % p
        crib_pos_in_x = dst_map[CRIB_POS_ARR]
        crib_cls = crib_pos_in_x % p
        noncrib_mask_x = np.ones(N, dtype=bool)
        noncrib_mask_x[crib_pos_in_x] = False
        key, matches, uncons = choose_optimal_key_from_classes(
            c_arr, cls_all, crib_cls, k_req, p, alpha_name, variant, noncrib_mask_x
        )
        x_arr = pt_from_ck_vec(c_arr, key[cls_all], variant)
        # P[i] = X[dst[i]]
        pt_arr = x_arr[dst_map]
    else:
        raise ValueError(order)

    return decode_arr(pt_arr, alpha_name), decode_arr(key, alpha_name), matches, uncons


def run_part_a3(
    ct: str,
    meta: list[dict[str, Any]],
    src_all: np.ndarray,
    dst_all: np.ndarray,
    collect_candidates: bool = True,
    max_decrypt_22: int = 2000,
) -> dict[str, Any]:
    M = len(meta)
    dst_crib = dst_all[:, CRIB_POS_ARR]  # (M, 24)
    row_idx = np.arange(M, dtype=np.int32)
    c_encoded = {a: encode_arr(ct, a) for a in ALPHABETS}

    global_max = 0
    count_24 = 0
    count_23 = 0
    count_22 = 0
    counts_by_p: dict[int, dict[str, int]] = {
        p: {"ge22": 0, "ge23": 0, "eq24": 0, "max": 0} for p in range(2, 13)
    }

    hits_ge23: list[dict[str, Any]] = []
    hits_22_meta: list[tuple[int, str, str, str, int]] = []  # (m, alpha, variant, order, p)

    # Precompute Sub->Trans crib classes for each p
    st_crib_cls = {p: (CRIB_POS_ARR % p) * 26 for p in range(2, 13)}
    # Precompute Trans->Sub crib classes for each p: (M, 24)
    ts_crib_cls = {p: (dst_crib % p) * 26 for p in range(2, 13)}

    for alpha_name in ALPHABETS:
        c_arr = c_encoded[alpha_name]
        c_crib_mat = c_arr[dst_crib]  # (M, 24)
        p_crib = P_CRIB_ARRS[alpha_name]  # (24,)

        for variant in ("vigenere", "beaufort", "variant"):
            k_req = key_from_cp_vec(c_crib_mat, p_crib[None, :], variant)  # (M, 24)

            for p in range(2, 13):
                # 1. Sub->Trans
                codes_st = st_crib_cls[p][None, :] + k_req
                counts = np.zeros((M, p * 26), dtype=np.uint8)
                for k in range(24):
                    counts[row_idx, codes_st[:, k]] += 1
                m_st = counts.reshape(M, p, 26).max(axis=2).sum(axis=1)

                # 2. Trans->Sub
                codes_ts = ts_crib_cls[p] + k_req
                counts.fill(0)
                for k in range(24):
                    counts[row_idx, codes_ts[:, k]] += 1
                m_ts = counts.reshape(M, p, 26).max(axis=2).sum(axis=1)

                for order, m_arr in (("Sub->Trans", m_st), ("Trans->Sub", m_ts)):
                    mx = int(m_arr.max())
                    if mx > global_max:
                        global_max = mx
                    if mx > counts_by_p[p]["max"]:
                        counts_by_p[p]["max"] = mx
                    if mx >= 22:
                        idx_24 = np.where(m_arr == 24)[0]
                        idx_23 = np.where(m_arr == 23)[0]
                        idx_22 = np.where(m_arr == 22)[0]
                        n24, n23, n22 = len(idx_24), len(idx_23), len(idx_22)
                        count_24 += n24
                        count_23 += n23
                        count_22 += n22
                        counts_by_p[p]["eq24"] += n24
                        counts_by_p[p]["ge23"] += n24 + n23
                        counts_by_p[p]["ge22"] += n24 + n23 + n22

                        if collect_candidates:
                            for m_i in np.concatenate([idx_24, idx_23]):
                                m_int = int(m_i)
                                pt_str, key_str, m_chk, uncons = decrypt_col_periodic(
                                    c_arr, src_all[m_int], dst_all[m_int], order, p, alpha_name, variant
                                )
                                assert m_chk == int(m_arr[m_int])
                                scores = score_plaintext(pt_str)
                                mm = meta[m_int]
                                hits_ge23.append({
                                    "w": mm["w"],
                                    "perm": list(mm["perm"]),
                                    "dir": mm["dir"],
                                    "order": order,
                                    "alpha": alpha_name,
                                    "variant": variant,
                                    "p": p,
                                    "matches": m_chk,
                                    "key": key_str,
                                    "unconstrained_cosets": uncons,
                                    **scores,
                                    "plaintext": pt_str,
                                })
                            for m_i in idx_22:
                                hits_22_meta.append((int(m_i), alpha_name, variant, order, p))

    # Decrypt 22/24 hits (all if <= max_decrypt_22, else prioritize lower p first)
    hits_22: list[dict[str, Any]] = []
    if collect_candidates and hits_22_meta:
        # Sort by p ascending (lower p = much stronger signal!)
        hits_22_meta.sort(key=lambda t: (t[4], meta[t[0]]["w"]))
        to_dec = hits_22_meta[:max_decrypt_22]
        for m_int, alpha_name, variant, order, p in to_dec:
            c_arr = c_encoded[alpha_name]
            pt_str, key_str, m_chk, uncons = decrypt_col_periodic(
                c_arr, src_all[m_int], dst_all[m_int], order, p, alpha_name, variant
            )
            assert m_chk == 22
            scores = score_plaintext(pt_str)
            mm = meta[m_int]
            hits_22.append({
                "w": mm["w"],
                "perm": list(mm["perm"]),
                "dir": mm["dir"],
                "order": order,
                "alpha": alpha_name,
                "variant": variant,
                "p": p,
                "matches": 22,
                "key": key_str,
                "unconstrained_cosets": uncons,
                **scores,
                "plaintext": pt_str,
            })

    hits_ge23.sort(key=lambda x: (x["matches"], x["bigram_noncrib"], x["ioc_noncrib73"]), reverse=True)
    hits_22.sort(key=lambda x: (x["bigram_noncrib"], x["ioc_noncrib73"]), reverse=True)

    return {
        "global_max": global_max,
        "count_24": count_24,
        "count_23": count_23,
        "count_22": count_22,
        "counts_by_p": counts_by_p,
        "hits_ge23": hits_ge23,
        "hits_22_decrypted": len(hits_22),
        "hits_22_top": hits_22[:50],
        "best_ge23_bigram_noncrib": hits_ge23[0]["bigram_noncrib"] if hits_ge23 else None,
        "best_ge23_ioc_noncrib73": max((h["ioc_noncrib73"] for h in hits_ge23), default=None),
        "best_22_bigram_noncrib": hits_22[0]["bigram_noncrib"] if hits_22 else None,
        "best_22_ioc_noncrib73": max((h["ioc_noncrib73"] for h in hits_22), default=None),
    }


# ---------------------------------------------------------------------------
# PART B1: Single-layer Periodic Sub with 1 Key Phase Slip (p=2..18 x 6 modes
#          x slip_pos=1..96 x delta=1..p-1), searching for 24/24 and 23/24
# ---------------------------------------------------------------------------
def classify_slip_pos(slip_pos: int) -> str:
    if slip_pos <= 21:
        return "before_crib1"
    if 22 <= slip_pos <= 33:
        return "inside_crib1"
    if 34 <= slip_pos <= 63:
        return "between_cribs"
    if 64 <= slip_pos <= 73:
        return "inside_crib2"
    return "after_crib2"


def run_part_b1(ct: str, collect_candidates: bool = True) -> dict[str, Any]:
    c_encoded = {a: encode_arr(ct, a) for a in ALPHABETS}
    pos_all = np.arange(N, dtype=np.int32)
    noncrib_mask = np.ones(N, dtype=bool)
    noncrib_mask[CRIB_POS_ARR] = False
    slip_positions = np.arange(1, N, dtype=np.int32)  # 1..96 (96 values)

    global_max = 0
    count_24 = 0
    count_23 = 0
    counts_by_p: dict[int, dict[str, int]] = {
        p: {"eq24": 0, "eq23": 0, "max": 0} for p in range(2, 19)
    }
    hits_24: list[dict[str, Any]] = []
    hits_23: list[dict[str, Any]] = []

    for alpha_name, variant in MODES:
        c_arr = c_encoded[alpha_name]
        k_req = key_from_cp_vec(c_arr[CRIB_POS_ARR], P_CRIB_ARRS[alpha_name], variant)  # (24,)

        for p in range(2, 19):
            # Build all (slip_pos, delta) pairs: 96 * (p - 1)
            deltas = np.arange(1, p, dtype=np.int32)
            # Grid of (96, p-1) -> flatten to M = 96*(p-1)
            sp_grid = np.repeat(slip_positions, p - 1)  # (M,)
            dl_grid = np.tile(deltas, len(slip_positions))  # (M,)
            M = len(sp_grid)
            row_idx = np.arange(M, dtype=np.int32)

            # Effective crib residue class: (pos + (pos >= slip_pos) * delta) % p
            shifted = CRIB_POS_ARR[None, :] >= sp_grid[:, None]  # (M, 24)
            crib_cls = (CRIB_POS_ARR[None, :] + shifted * dl_grid[:, None]) % p  # (M, 24)
            codes = crib_cls * 26 + k_req[None, :]

            counts = np.zeros((M, p * 26), dtype=np.uint8)
            for k in range(24):
                counts[row_idx, codes[:, k]] += 1
            m_arr = counts.reshape(M, p, 26).max(axis=2).sum(axis=1)

            mx = int(m_arr.max())
            if mx > global_max:
                global_max = mx
            if mx > counts_by_p[p]["max"]:
                counts_by_p[p]["max"] = mx

            idx_24 = np.where(m_arr == 24)[0]
            idx_23 = np.where(m_arr == 23)[0]
            count_24 += len(idx_24)
            count_23 += len(idx_23)
            counts_by_p[p]["eq24"] += len(idx_24)
            counts_by_p[p]["eq23"] += len(idx_23)

            if collect_candidates:
                for idx_set, target_list in ((idx_24, hits_24), (idx_23, hits_23)):
                    for m_i in idx_set:
                        sp = int(sp_grid[m_i])
                        dl = int(dl_grid[m_i])
                        cls_all = (pos_all + (pos_all >= sp) * dl) % p
                        c_cls = cls_all[CRIB_POS_ARR]
                        key, m_chk, uncons = choose_optimal_key_from_classes(
                            c_arr, cls_all, c_cls, k_req, p, alpha_name, variant, noncrib_mask
                        )
                        assert m_chk == int(m_arr[m_i])
                        pt_arr = pt_from_ck_vec(c_arr, key[cls_all], variant)
                        pt_str = decode_arr(pt_arr, alpha_name)
                        scores = score_plaintext(pt_str)
                        mismatches = [i for i in CRIB_POS_LIST if pt_str[i] != CRIB_CHARS[i]]
                        target_list.append({
                            "alpha": alpha_name,
                            "variant": variant,
                            "p": p,
                            "slip_pos": sp,
                            "slip_region": classify_slip_pos(sp),
                            "delta": dl,
                            "matches": m_chk,
                            "key": decode_arr(key, alpha_name),
                            "unconstrained_cosets": uncons,
                            "mismatch_positions": mismatches,
                            **scores,
                            "plaintext": pt_str,
                        })

    hits_24.sort(key=lambda x: (x["bigram_noncrib"], x["ioc_noncrib73"]), reverse=True)
    hits_23.sort(key=lambda x: (x["bigram_noncrib"], x["ioc_noncrib73"]), reverse=True)
    return {
        "global_max": global_max,
        "count_24": count_24,
        "count_23": count_23,
        "counts_by_p": counts_by_p,
        "hits_24_count": len(hits_24),
        "hits_23_count": len(hits_23),
        "hits_24_top": hits_24[:50],
        "hits_23_top": hits_23[:50],
        "best_24_bigram_noncrib": hits_24[0]["bigram_noncrib"] if hits_24 else None,
        "best_24_ioc_noncrib73": max((h["ioc_noncrib73"] for h in hits_24), default=None),
        "best_23_bigram_noncrib": hits_23[0]["bigram_noncrib"] if hits_23 else None,
        "best_23_ioc_noncrib73": max((h["ioc_noncrib73"] for h in hits_23), default=None),
    }


# ---------------------------------------------------------------------------
# PART B2: Small-width Columnar Transposition (w=2..6, 872 perms x fwd/inv x 2 orders)
#          x 1 Key Phase Slip (p=2..10, slip_pos=1..96, delta=1..p-1, 6 modes), exact 24/24
# ---------------------------------------------------------------------------
def decrypt_col_slip(
    c_arr: np.ndarray,
    src_map: np.ndarray,
    dst_map: np.ndarray,
    order: str,
    p: int,
    slip_pos: int,
    delta: int,
    alpha_name: str,
    variant: str,
) -> tuple[str, str, int, int]:
    pos_all = np.arange(N, dtype=np.int32)
    cls_all = (pos_all + (pos_all >= slip_pos) * delta) % p
    c_crib = c_arr[dst_map[CRIB_POS_ARR]]
    k_req = key_from_cp_vec(c_crib, P_CRIB_ARRS[alpha_name], variant)

    if order == "Sub->Trans":
        x_arr = c_arr[dst_map]
        crib_cls = cls_all[CRIB_POS_ARR]
        noncrib_mask = np.ones(N, dtype=bool)
        noncrib_mask[CRIB_POS_ARR] = False
        key, matches, uncons = choose_optimal_key_from_classes(
            x_arr, cls_all, crib_cls, k_req, p, alpha_name, variant, noncrib_mask
        )
        pt_arr = pt_from_ck_vec(x_arr, key[cls_all], variant)
    elif order == "Trans->Sub":
        crib_pos_in_x = dst_map[CRIB_POS_ARR]
        crib_cls = cls_all[crib_pos_in_x]
        noncrib_mask_x = np.ones(N, dtype=bool)
        noncrib_mask_x[crib_pos_in_x] = False
        key, matches, uncons = choose_optimal_key_from_classes(
            c_arr, cls_all, crib_cls, k_req, p, alpha_name, variant, noncrib_mask_x
        )
        x_arr = pt_from_ck_vec(c_arr, key[cls_all], variant)
        pt_arr = x_arr[dst_map]
    else:
        raise ValueError(order)

    return decode_arr(pt_arr, alpha_name), decode_arr(key, alpha_name), matches, uncons


def prepare_part_b2_precomp(
    dst_all: np.ndarray,
) -> dict[str, Any]:
    """Precompute sorted crib positions for exact 23-split reduction in Part B2.

    For 24 sorted crib positions s[0] < s[1] < ... < s[23], any slip_pos in
    (s[k-1], s[k]] shifts exactly the cribs at indices k..23!
    (k=0 or k=24 corresponds to no relative phase shift among cribs, i.e. 0-slip.)
    We test k=0 (no relative slip) AND k=1..23 (all 23 nontrivial splits) = 24 splits.
    """
    M = dst_all.shape[0]
    dst_crib = dst_all[:, CRIB_POS_ARR]  # (M, 24)

    # For Trans->Sub, sort each row of dst_crib so splits are contiguous prefixes/suffixes
    ts_sort_order = np.argsort(dst_crib, axis=1)  # (M, 24)
    row_idx = np.arange(M)[:, None]
    ts_sorted_pos = dst_crib[row_idx, ts_sort_order]  # (M, 24)

    # Split masks: S=24 splits (s=0 means no crib shifted; s=1..23 means cribs[s:] shifted)
    # Shape (24, 24): split_mask[s, j] = 1 iff s > 0 and j >= s
    split_mask = np.zeros((24, 24), dtype=np.int32)
    for s in range(1, 24):
        split_mask[s, s:] = 1

    return {
        "M": M,
        "dst_crib": dst_crib,
        "ts_sort_order": ts_sort_order,
        "ts_sorted_pos": ts_sorted_pos,
        "split_mask": split_mask,
    }


def _check_24_prefix_suffix_exact(
    base_mod: np.ndarray,
    k_req: np.ndarray,
    p: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(M * 24) computation of prefix/suffix internal consistency for 24/24.

    For each row m in 0..M-1 and split s in 1..23:
      pref_ok[m, s] is True iff cribs 0..s-1 have no internal key conflict mod p.
      suff_ok[m, s] is True iff cribs s..23 have no internal key conflict mod p.
    Also returns pref_keys (M, 24, p) and suff_keys (M, 24, p) only if needed,
    Wait: we just return pref_ok (M, 24) and suff_ok (M, 24); for the tiny set of
    surviving (m, s) pairs we check all delta in 1..p-1 directly!
    """
    M = base_mod.shape[0]
    row_M = np.arange(M, dtype=np.int32)

    pref_ok = np.zeros((M, 24), dtype=bool)
    kt = np.full((M, p), -1, dtype=np.int8)
    ok = np.ones(M, dtype=bool)
    pref_ok[:, 0] = True
    for j in range(23):
        r = base_mod[:, j]
        kv = k_req[:, j].astype(np.int8)
        prev = kt[row_M, r]
        ok &= (prev == -1) | (prev == kv)
        kt[row_M, r] = kv
        pref_ok[:, j + 1] = ok

    suff_ok = np.zeros((M, 24), dtype=bool)
    kt.fill(-1)
    ok = np.ones(M, dtype=bool)
    for j in range(23, 0, -1):
        r = base_mod[:, j]
        kv = k_req[:, j].astype(np.int8)
        prev = kt[row_M, r]
        ok &= (prev == -1) | (prev == kv)
        kt[row_M, r] = kv
        suff_ok[:, j] = ok

    return pref_ok, suff_ok


def run_part_b2(
    ct: str,
    meta: list[dict[str, Any]],
    src_all: np.ndarray,
    dst_all: np.ndarray,
    precomp: dict[str, Any],
    collect_candidates: bool = True,
    p_max: int = 10,
) -> dict[str, Any]:
    M = precomp["M"]
    dst_crib = precomp["dst_crib"]
    ts_sort_order = precomp["ts_sort_order"]
    ts_sorted_pos = precomp["ts_sorted_pos"]

    c_encoded = {a: encode_arr(ct, a) for a in ALPHABETS}
    row_M = np.arange(M, dtype=np.int32)
    row_M_2d = row_M[:, None]

    total_24_split_hits = 0
    total_24_expanded_hits = 0
    counts_by_p: dict[int, int] = {p: 0 for p in range(2, p_max + 1)}
    hits_24: list[dict[str, Any]] = []

    for alpha_name in ALPHABETS:
        c_arr = c_encoded[alpha_name]
        c_crib_mat = c_arr[dst_crib]  # (M, 24)
        p_crib = P_CRIB_ARRS[alpha_name]

        for variant in ("vigenere", "beaufort", "variant"):
            k_req = key_from_cp_vec(c_crib_mat, p_crib[None, :], variant)  # (M, 24)
            k_req_ts_sorted = k_req[row_M_2d, ts_sort_order]  # (M, 24)

            for p in range(2, p_max + 1):
                st_base_mod = np.broadcast_to((CRIB_POS_ARR % p)[None, :], (M, 24))
                ts_base_mod = ts_sorted_pos % p  # (M, 24)

                # --- 1. Sub->Trans (exact prefix/suffix filter + cross-boundary delta check) ---
                st_pref, st_suff = _check_24_prefix_suffix_exact(st_base_mod, k_req, p)
                st_both = st_pref & st_suff  # (M, 24), cols 1..23 are nontrivial splits
                st_m_idxs, st_s_idxs = np.where(st_both[:, 1:24])
                st_s_idxs = st_s_idxs + 1
                for m_i, s in zip(st_m_idxs, st_s_idxs):
                    m_int = int(m_i)
                    s_int = int(s)
                    # Build prefix and suffix key maps for this single surviving row
                    p_map: dict[int, int] = {}
                    for j in range(s_int):
                        p_map[int(CRIB_POS_ARR[j] % p)] = int(k_req[m_int, j])
                    s_map: dict[int, int] = {}
                    for j in range(s_int, 24):
                        s_map[int(CRIB_POS_ARR[j] % p)] = int(k_req[m_int, j])
                    for delta in range(1, p):
                        consistent = True
                        for r_s, kv_s in s_map.items():
                            r_shifted = (r_s + delta) % p
                            if r_shifted in p_map and p_map[r_shifted] != kv_s:
                                consistent = False
                                break
                        if consistent:
                            total_24_split_hits += 1
                            counts_by_p[p] += 1
                            if collect_candidates:
                                mm = meta[m_int]
                                sp_lo = int(CRIB_POS_ARR[s_int - 1]) + 1
                                sp_hi = int(CRIB_POS_ARR[s_int])
                                for sp in range(sp_lo, sp_hi + 1):
                                    total_24_expanded_hits += 1
                                    pt_str, key_str, m_chk, uncons = decrypt_col_slip(
                                        c_arr, src_all[m_int], dst_all[m_int],
                                        "Sub->Trans", p, sp, delta, alpha_name, variant
                                    )
                                    assert m_chk == 24
                                    scores = score_plaintext(pt_str)
                                    hits_24.append({
                                        "w": mm["w"],
                                        "perm": list(mm["perm"]),
                                        "dir": mm["dir"],
                                        "order": "Sub->Trans",
                                        "alpha": alpha_name,
                                        "variant": variant,
                                        "p": p,
                                        "slip_pos": sp,
                                        "delta": delta,
                                        "matches": 24,
                                        "key": key_str,
                                        "unconstrained_cosets": uncons,
                                        **scores,
                                        "plaintext": pt_str,
                                    })

                # --- 2. Trans->Sub (exact prefix/suffix filter + cross-boundary delta check) ---
                ts_pref, ts_suff = _check_24_prefix_suffix_exact(ts_base_mod, k_req_ts_sorted, p)
                ts_both = ts_pref & ts_suff
                ts_m_idxs, ts_s_idxs = np.where(ts_both[:, 1:24])
                ts_s_idxs = ts_s_idxs + 1
                for m_i, s in zip(ts_m_idxs, ts_s_idxs):
                    m_int = int(m_i)
                    s_int = int(s)
                    p_map = {}
                    for j in range(s_int):
                        p_map[int(ts_base_mod[m_int, j])] = int(k_req_ts_sorted[m_int, j])
                    s_map = {}
                    for j in range(s_int, 24):
                        s_map[int(ts_base_mod[m_int, j])] = int(k_req_ts_sorted[m_int, j])
                    for delta in range(1, p):
                        consistent = True
                        for r_s, kv_s in s_map.items():
                            r_shifted = (r_s + delta) % p
                            if r_shifted in p_map and p_map[r_shifted] != kv_s:
                                consistent = False
                                break
                        if consistent:
                            total_24_split_hits += 1
                            counts_by_p[p] += 1
                            if collect_candidates:
                                mm = meta[m_int]
                                sp_lo = int(ts_sorted_pos[m_int, s_int - 1]) + 1
                                sp_hi = int(ts_sorted_pos[m_int, s_int])
                                for sp in range(sp_lo, sp_hi + 1):
                                    total_24_expanded_hits += 1
                                    pt_str, key_str, m_chk, uncons = decrypt_col_slip(
                                        c_arr, src_all[m_int], dst_all[m_int],
                                        "Trans->Sub", p, sp, delta, alpha_name, variant
                                    )
                                    assert m_chk == 24
                                    scores = score_plaintext(pt_str)
                                    hits_24.append({
                                        "w": mm["w"],
                                        "perm": list(mm["perm"]),
                                        "dir": mm["dir"],
                                        "order": "Trans->Sub",
                                        "alpha": alpha_name,
                                        "variant": variant,
                                        "p": p,
                                        "slip_pos": sp,
                                        "delta": delta,
                                        "matches": 24,
                                        "key": key_str,
                                        "unconstrained_cosets": uncons,
                                        **scores,
                                        "plaintext": pt_str,
                                    })

    hits_24.sort(key=lambda x: (x["bigram_noncrib"], x["ioc_noncrib73"]), reverse=True)
    return {
        "total_24_split_hits": total_24_split_hits,
        "total_24_expanded_hits": total_24_expanded_hits,
        "counts_by_p": counts_by_p,
        "hits_24_top": hits_24[:50],
        "best_24_bigram_noncrib": hits_24[0]["bigram_noncrib"] if hits_24 else None,
        "best_24_ioc_noncrib73": max((h["ioc_noncrib73"] for h in hits_24), default=None),
    }


# ---------------------------------------------------------------------------
# Planted Synthetic Positive Tests (MUST ALL PASS!)
# ---------------------------------------------------------------------------
def build_synthetic_english_plaintext() -> str:
    """Build a 97-char realistic English plaintext with exact K4 cribs at 21..33 and 63..73."""
    part1 = "BETWEEN SUBTLE SHADING".replace(" ", "")[:21]  # 21 chars: BETWEENSUBTLESHADING...
    part1 = "BETWEENSUBTLESHADINGI"  # 21 chars
    crib1 = "EASTNORTHEAST"  # 21..33 (13 chars)
    part2 = "ANDTHEABSENCEOFLIGHTLIESTHENU"  # 29 chars (34..62)
    crib2 = "BERLINCLOCK"  # 63..73 (11 chars)
    part3 = "ITWASTOTALLYINVISIBLEXX"  # 23 chars (74..96)
    pt = part1 + crib1 + part2 + crib2 + part3
    assert len(pt) == 97
    assert pt[21:34] == "EASTNORTHEAST"
    assert pt[63:74] == "BERLINCLOCK"
    return pt


def encrypt_periodic(pt: str, key: str, alpha_name: str, variant: str) -> str:
    p_arr = encode_arr(pt, alpha_name)
    k_arr = encode_arr(key, alpha_name)
    k_stream = k_arr[np.arange(len(pt)) % len(key)]
    c_arr = ct_from_pk_vec(p_arr, k_stream, variant)
    return decode_arr(c_arr, alpha_name)


def corrupt_positions(ct: str, positions: list[int], shift: int = 5) -> str:
    chars = list(ct)
    for pos in positions:
        chars[pos] = STD_ALPHABET[(ord(chars[pos]) - 65 + shift) % 26]
    return "".join(chars)


def run_synthetic_tests(
    meta_a3: list[dict[str, Any]],
    src_a3: np.ndarray,
    dst_a3: np.ndarray,
    meta_b2: list[dict[str, Any]],
    src_b2: np.ndarray,
    dst_b2: np.ndarray,
    precomp_b2: dict[str, Any],
) -> dict[str, Any]:
    pt_true = build_synthetic_english_plaintext()
    pt_true_scores = score_plaintext(pt_true)
    report: dict[str, Any] = {"true_plaintext_scores": pt_true_scores, "tests": {}}

    # 1. Part A1: Periodic KRY Vigenere p=7, 1 error at pos 25 (inside crib1), and 2 errors at 25, 68
    ct_a1 = encrypt_periodic(pt_true, "KRYPTOS", "KRY", "vigenere")
    ct_a1_1err = corrupt_positions(ct_a1, [25], shift=7)
    res_a1_1 = run_part_a1(ct_a1_1err, collect_candidates=True)
    found_a1_1 = [
        c for c in res_a1_1["candidates"]
        if c["alpha"] == "KRY" and c["variant"] == "vigenere" and c["p"] == 7 and c["key"] == "KRYPTOS"
    ]
    assert len(found_a1_1) == 1 and found_a1_1[0]["matches"] == 23
    assert found_a1_1[0]["ioc_noncrib73"] > 0.055 and found_a1_1[0]["bigram_noncrib"] > -6.0

    ct_a1_2err = corrupt_positions(ct_a1, [25, 68], shift=7)
    res_a1_2 = run_part_a1(ct_a1_2err, collect_candidates=True)
    found_a1_2 = [
        c for c in res_a1_2["candidates"]
        if c["alpha"] == "KRY" and c["variant"] == "vigenere" and c["p"] == 7 and c["key"] == "KRYPTOS"
    ]
    assert len(found_a1_2) == 1 and found_a1_2[0]["matches"] == 22
    assert found_a1_2[0]["ioc_noncrib73"] > 0.055 and found_a1_2[0]["bigram_noncrib"] > -6.0
    report["tests"]["A1_periodic_1err_and_2err"] = {
        "passed": True,
        "1err_matches": found_a1_1[0]["matches"],
        "1err_ioc_nc": found_a1_1[0]["ioc_noncrib73"],
        "1err_bigram_nc": found_a1_1[0]["bigram_noncrib"],
        "2err_matches": found_a1_2[0]["matches"],
    }

    # 2. Part A2: PT-Autokey (L=5, STD, beaufort) + 1 err at pos 70;
    #             CT-Autokey (L=6, KRY, vigenere) + 1 err at pos 70;
    #             Progressive (p=5, d=3, STD, variant) + 2 errs at 24, 67
    # PT-Autokey encrypt
    p_arr = encode_arr(pt_true, "STD")
    primer_pt = encode_arr("CLOCK", "STD")
    k_stream_pt = np.concatenate([primer_pt, p_arr[:-5]])
    ct_pt_ak = decode_arr(ct_from_pk_vec(p_arr, k_stream_pt, "beaufort"), "STD")
    ct_pt_ak_1err = corrupt_positions(ct_pt_ak, [70], shift=4)
    res_a2_pt = run_part_a2(ct_pt_ak_1err, collect_candidates=True)
    found_pt_ak = [
        c for c in res_a2_pt["pt_autokey"]["candidates"]
        if c["alpha"] == "STD" and c["variant"] == "beaufort" and c["L"] == 5 and c["primer"] == "CLOCK"
    ]
    assert len(found_pt_ak) == 1 and found_pt_ak[0]["matches"] == 23
    assert found_pt_ak[0]["ioc_noncrib73"] > 0.055

    # CT-Autokey encrypt
    p_arr_k = encode_arr(pt_true, "KRY")
    primer_ct = encode_arr("BERLIN", "KRY")
    c_arr_ct = np.empty(N, dtype=np.int32)
    for i in range(N):
        kv = primer_ct[i] if i < 6 else c_arr_ct[i - 6]
        c_arr_ct[i] = (p_arr_k[i] + kv) % 26
    ct_ct_ak = decode_arr(c_arr_ct, "KRY")
    ct_ct_ak_1err = corrupt_positions(ct_ct_ak, [70], shift=3)
    res_a2_ct = run_part_a2(ct_ct_ak_1err, collect_candidates=True)
    found_ct_ak = [
        c for c in res_a2_ct["ct_autokey"]["candidates"]
        if c["alpha"] == "KRY" and c["variant"] == "vigenere" and c["L"] == 6
    ]
    assert len(found_ct_ak) == 1 and found_ct_ak[0]["matches"] == 23
    assert found_ct_ak[0]["ioc_noncrib73"] > 0.055

    # Progressive encrypt (p=5, d=3, STD, variant)
    pos_all = np.arange(N, dtype=np.int32)
    k_base = encode_arr("LIGHT", "STD")
    k_prog = (k_base[pos_all % 5] + 3 * (pos_all // 5)) % 26
    ct_prog = decode_arr(ct_from_pk_vec(p_arr, k_prog, "variant"), "STD")
    ct_prog_2err = corrupt_positions(ct_prog, [24, 67], shift=9)
    res_a2_prog = run_part_a2(ct_prog_2err, collect_candidates=True)
    found_prog = [
        c for c in res_a2_prog["progressive"]["candidates"]
        if c["alpha"] == "STD" and c["variant"] == "variant" and c["p"] == 5 and c["d"] == 3 and c["key"] == "LIGHT"
    ]
    assert len(found_prog) == 1 and found_prog[0]["matches"] == 22
    assert found_prog[0]["ioc_noncrib73"] > 0.055
    report["tests"]["A2_autokey_and_progressive"] = {
        "passed": True,
        "pt_autokey_1err_matches": found_pt_ak[0]["matches"],
        "ct_autokey_1err_matches": found_ct_ak[0]["matches"],
        "progressive_2err_matches": found_prog[0]["matches"],
    }

    # 3. Part A3: Columnar w=5 perm=(2,0,4,1,3) fwd Sub->Trans x KRY Vig p=6 + 1 error
    #             AND w=4 perm=(3,1,0,2) inv Trans->Sub x STD Beau p=5 + 1 error
    x_st = encrypt_periodic(pt_true, "SHADOW", "KRY", "vigenere")
    fwd5 = columnar_fwd_map(N, (2, 0, 4, 1, 3))
    inv5 = invert_map(fwd5)
    ct_a3_st = "".join(x_st[i] for i in fwd5)
    # Corrupt ciphertext position corresponding to crib pos 26 (which is at inv5[26])
    ct_a3_st_1err = corrupt_positions(ct_a3_st, [int(inv5[26])], shift=5)
    res_a3_st = run_part_a3(ct_a3_st_1err, meta_a3, src_a3, dst_a3, collect_candidates=True)
    found_a3_st = [
        h for h in res_a3_st["hits_ge23"]
        if h["w"] == 5 and h["perm"] == [2, 0, 4, 1, 3] and h["dir"] == "fwd"
        and h["order"] == "Sub->Trans" and h["alpha"] == "KRY" and h["variant"] == "vigenere"
        and h["p"] == 6 and h["key"] == "SHADOW"
    ]
    assert len(found_a3_st) == 1 and found_a3_st[0]["matches"] == 23
    assert found_a3_st[0]["ioc_noncrib73"] > 0.055 and found_a3_st[0]["bigram_noncrib"] > -6.0

    fwd4 = columnar_fwd_map(N, (3, 1, 0, 2))
    inv4 = invert_map(fwd4)
    # dir="inv" means Y[j] = X[inv4[j]]
    x_ts = "".join(pt_true[i] for i in inv4)
    ct_a3_ts = encrypt_periodic(x_ts, "NORTH", "STD", "beaufort")
    # Crib pos 66 lands at fwd4[66] in X and C
    ct_a3_ts_1err = corrupt_positions(ct_a3_ts, [int(fwd4[66])], shift=6)
    res_a3_ts = run_part_a3(ct_a3_ts_1err, meta_a3, src_a3, dst_a3, collect_candidates=True)
    found_a3_ts = [
        h for h in res_a3_ts["hits_ge23"]
        if h["w"] == 4 and h["perm"] == [3, 1, 0, 2] and h["dir"] == "inv"
        and h["order"] == "Trans->Sub" and h["alpha"] == "STD" and h["variant"] == "beaufort"
        and h["p"] == 5 and h["key"] == "NORTH"
    ]
    assert len(found_a3_ts) == 1 and found_a3_ts[0]["matches"] == 23
    assert found_a3_ts[0]["ioc_noncrib73"] > 0.055 and found_a3_ts[0]["bigram_noncrib"] > -6.0
    report["tests"]["A3_columnar_periodic_1err"] = {
        "passed": True,
        "sub_trans_matches": found_a3_st[0]["matches"],
        "sub_trans_bigram_nc": found_a3_st[0]["bigram_noncrib"],
        "trans_sub_matches": found_a3_ts[0]["matches"],
        "trans_sub_bigram_nc": found_a3_ts[0]["bigram_noncrib"],
    }

    # 4. Part B1: Single-layer STD Vig p=8 with 1 phase slip delta=3 at slip_pos=27 (inside crib1!)
    k_b1 = encode_arr("ABSCISSA", "STD")
    cls_b1 = (pos_all + (pos_all >= 27) * 3) % 8
    ct_b1 = decode_arr(ct_from_pk_vec(p_arr, k_b1[cls_b1], "vigenere"), "STD")
    res_b1 = run_part_b1(ct_b1, collect_candidates=True)
    found_b1 = [
        h for h in res_b1["hits_24_top"]
        if h["alpha"] == "STD" and h["variant"] == "vigenere" and h["p"] == 8
        and h["slip_pos"] == 27 and h["delta"] == 3 and h["plaintext"] == pt_true
    ]
    assert len(found_b1) == 1 and found_b1[0]["matches"] == 24

    # Also 1 phase slip (slip_pos=68 inside crib2, delta=2) + 1 table error at pos 24
    cls_b1e = (pos_all + (pos_all >= 68) * 2) % 8
    ct_b1e = decode_arr(ct_from_pk_vec(p_arr, k_b1[cls_b1e], "vigenere"), "STD")
    ct_b1e = corrupt_positions(ct_b1e, [24], shift=5)
    res_b1e = run_part_b1(ct_b1e, collect_candidates=True)
    found_b1e = [
        h for h in res_b1e["hits_23_top"]
        if h["alpha"] == "STD" and h["variant"] == "vigenere" and h["p"] == 8
        and h["slip_pos"] == 68 and h["delta"] == 2 and h["key"] == "ABSCISSA"
    ]
    assert len(found_b1e) == 1 and found_b1e[0]["matches"] == 23
    assert found_b1e[0]["ioc_noncrib73"] > 0.055
    report["tests"]["B1_single_phase_slip"] = {
        "passed": True,
        "exact_24_recovered": True,
        "slip_plus_1err_23_recovered": True,
    }

    # 5. Part B2: Columnar w=4 perm=(1,3,0,2) fwd Trans->Sub x KRY Beaufort p=5
    #             with 1 phase slip delta=2 at slip_pos=45
    fwd4b = columnar_fwd_map(N, (1, 3, 0, 2))
    x_b2 = "".join(pt_true[i] for i in fwd4b)
    x_b2_arr = encode_arr(x_b2, "KRY")
    k_b2 = encode_arr("TOMBS", "KRY")
    cls_b2 = (pos_all + (pos_all >= 45) * 2) % 5
    ct_b2 = decode_arr(ct_from_pk_vec(x_b2_arr, k_b2[cls_b2], "beaufort"), "KRY")
    res_b2 = run_part_b2(ct_b2, meta_b2, src_b2, dst_b2, precomp_b2, collect_candidates=True, p_max=10)
    found_b2 = [
        h for h in res_b2["hits_24_top"]
        if h["w"] == 4 and h["perm"] == [1, 3, 0, 2] and h["dir"] == "fwd"
        and h["order"] == "Trans->Sub" and h["alpha"] == "KRY" and h["variant"] == "beaufort"
        and h["p"] == 5 and h["slip_pos"] == 45 and h["delta"] == 2 and h["plaintext"] == pt_true
    ]
    assert len(found_b2) == 1 and found_b2[0]["matches"] == 24
    report["tests"]["B2_columnar_phase_slip"] = {
        "passed": True,
        "exact_24_recovered": True,
        "recovered_ioc_nc": found_b2[0]["ioc_noncrib73"],
        "recovered_bigram_nc": found_b2[0]["bigram_noncrib"],
    }

    return report


# ---------------------------------------------------------------------------
# Shuffled Negative Control Helpers
# ---------------------------------------------------------------------------
def make_shuffled_ciphertexts(n_trials: int, seed: int = 20261206) -> list[str]:
    rng = random.Random(seed)
    base = list(K4_CIPHERTEXT)
    out: list[str] = []
    for _ in range(n_trials):
        arr = base[:]
        rng.shuffle(arr)
        out.append("".join(arr))
    return out


def summarize_dist(vals: list[float | int]) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Kryptos K4 Error-Tolerant & Phase-Slip Exact Re-Verification ===")

    # Precompute columnar banks
    print("[0/6] Precomputing columnar transposition banks (w=2..7 and w=2..6)...")
    meta_a3, src_a3, dst_a3 = build_columnar_bank(2, 7)
    meta_b2, src_b2, dst_b2 = build_columnar_bank(2, 6)
    precomp_b2 = prepare_part_b2_precomp(dst_b2)
    print(f"      w=2..7: {len(meta_a3)} maps ({len(meta_a3)//2} perms x fwd/inv); "
          f"w=2..6: {len(meta_b2)} maps ({len(meta_b2)//2} perms x fwd/inv).")

    # Step 1: Synthetic positive tests
    print("[1/6] Running planted synthetic positive tests (A1, A2, A3, B1, B2)...")
    t_syn = time.perf_counter()
    syn_report = run_synthetic_tests(meta_a3, src_a3, dst_a3, meta_b2, src_b2, dst_b2, precomp_b2)
    print(f"      ALL 5 synthetic positive test suites PASSED in {time.perf_counter() - t_syn:.2f}s!")
    print(f"      True English baseline: IoC_nc73={syn_report['true_plaintext_scores']['ioc_noncrib73']}, "
          f"Bigram_nc={syn_report['true_plaintext_scores']['bigram_noncrib']}")

    # Prepare shuffled ciphertexts
    shuf_200 = make_shuffled_ciphertexts(200, seed=20261206)

    # Step 2: Part A1 (K4 + 200 shuffled controls)
    print("[2/6] Running Part A1: Single-layer periodic (p=1..20 x 6 modes) + 200 shuffled controls...")
    t_a1 = time.perf_counter()
    k4_a1 = run_part_a1(K4_CIPHERTEXT, collect_candidates=True)
    shuf_a1_max: list[int] = []
    shuf_a1_ge22: list[int] = []
    shuf_a1_ge23: list[int] = []
    shuf_a1_24: list[int] = []
    shuf_a1_bg: list[float] = []
    shuf_a1_ioc: list[float] = []
    for sct in shuf_200:
        sr = run_part_a1(sct, collect_candidates=True)
        shuf_a1_max.append(sr["global_max"])
        shuf_a1_ge22.append(sr["count_ge22"])
        shuf_a1_ge23.append(sr["count_ge23"])
        shuf_a1_24.append(sr["count_24"])
        for c in sr["candidates"]:
            shuf_a1_bg.append(c["bigram_noncrib"])
            shuf_a1_ioc.append(c["ioc_noncrib73"])
    a1_ctrl = {
        "n_trials": 200,
        "global_max": summarize_dist(shuf_a1_max),
        "count_ge22": summarize_dist(shuf_a1_ge22),
        "frac_trials_with_ge22": round(sum(1 for x in shuf_a1_ge22 if x > 0) / 200.0, 4),
        "frac_trials_with_ge23": round(sum(1 for x in shuf_a1_ge23 if x > 0) / 200.0, 4),
        "frac_trials_with_24": round(sum(1 for x in shuf_a1_24 if x > 0) / 200.0, 4),
        "ge22_bigram_noncrib": summarize_dist(shuf_a1_bg),
        "ge22_ioc_noncrib73": summarize_dist(shuf_a1_ioc),
    }
    print(f"      Part A1 done in {time.perf_counter() - t_a1:.2f}s: "
          f"K4 max={k4_a1['global_max']}/24, >=22: {k4_a1['count_ge22']} (shuf mean={a1_ctrl['count_ge22']['mean']})")

    # Step 3: Part A2 (K4 + 200 shuffled controls)
    print("[3/6] Running Part A2: Autokey (PT/CT L=1..12) & Progressive (p=1..12, d=1..25) + 200 shuffled controls...")
    t_a2 = time.perf_counter()
    k4_a2 = run_part_a2(K4_CIPHERTEXT, collect_candidates=True)
    s_ct_max, s_pt_max, s_pr_max = [], [], []
    s_ct_ge22, s_pt_ge22, s_pr_ge22 = [], [], []
    s_pr_bg, s_pr_ioc = [], []
    for sct in shuf_200:
        sr = run_part_a2(sct, collect_candidates=True)
        s_ct_max.append(sr["ct_autokey"]["max"])
        s_pt_max.append(sr["pt_autokey"]["max"])
        s_pr_max.append(sr["progressive"]["max"])
        s_ct_ge22.append(sr["ct_autokey"]["count_ge22"])
        s_pt_ge22.append(sr["pt_autokey"]["count_ge22"])
        s_pr_ge22.append(sr["progressive"]["count_ge22"])
        for c in sr["progressive"]["candidates"]:
            s_pr_bg.append(c["bigram_noncrib"])
            s_pr_ioc.append(c["ioc_noncrib73"])
    a2_ctrl = {
        "n_trials": 200,
        "ct_autokey_max": summarize_dist(s_ct_max),
        "ct_autokey_ge22_trials": sum(1 for x in s_ct_ge22 if x > 0),
        "pt_autokey_max": summarize_dist(s_pt_max),
        "pt_autokey_ge22_trials": sum(1 for x in s_pt_ge22 if x > 0),
        "progressive_max": summarize_dist(s_pr_max),
        "progressive_ge22_count": summarize_dist(s_pr_ge22),
        "progressive_ge22_trials": sum(1 for x in s_pr_ge22 if x > 0),
        "progressive_ge22_bigram_noncrib": summarize_dist(s_pr_bg),
        "progressive_ge22_ioc_noncrib73": summarize_dist(s_pr_ioc),
    }
    print(f"      Part A2 done in {time.perf_counter() - t_a2:.2f}s: "
          f"CT-AK max={k4_a2['ct_autokey']['max']}, PT-AK max={k4_a2['pt_autokey']['max']}, "
          f"Prog max={k4_a2['progressive']['max']} (>=22: {k4_a2['progressive']['count_ge22']})")

    # Step 4: Part A3 (K4 + 30 shuffled controls)
    print("[4/6] Running Part A3: Columnar (w=2..7, 5,912 perms x fwd/inv x 2 orders) x Periodic (p=2..12)...")
    t_a3 = time.perf_counter()
    k4_a3 = run_part_a3(K4_CIPHERTEXT, meta_a3, src_a3, dst_a3, collect_candidates=True, max_decrypt_22=3000)
    t_a3_k4 = time.perf_counter() - t_a3
    print(f"      K4 Part A3 done in {t_a3_k4:.2f}s: max={k4_a3['global_max']}/24, "
          f"24/24={k4_a3['count_24']}, 23/24={k4_a3['count_23']}, 22/24={k4_a3['count_22']}")
    n_shuf_a3 = 30
    print(f"      Running {n_shuf_a3} shuffled controls for Part A3...")
    s_a3_max, s_a3_24, s_a3_23, s_a3_22 = [], [], [], []
    s_a3_best_bg_23, s_a3_best_ioc_23 = [], []
    s_a3_best_bg_22, s_a3_best_ioc_22 = [], []
    for sct in shuf_200[:n_shuf_a3]:
        sr = run_part_a3(sct, meta_a3, src_a3, dst_a3, collect_candidates=True, max_decrypt_22=500)
        s_a3_max.append(sr["global_max"])
        s_a3_24.append(sr["count_24"])
        s_a3_23.append(sr["count_23"])
        s_a3_22.append(sr["count_22"])
        if sr["best_ge23_bigram_noncrib"] is not None:
            s_a3_best_bg_23.append(sr["best_ge23_bigram_noncrib"])
            s_a3_best_ioc_23.append(sr["best_ge23_ioc_noncrib73"])
        if sr["best_22_bigram_noncrib"] is not None:
            s_a3_best_bg_22.append(sr["best_22_bigram_noncrib"])
            s_a3_best_ioc_22.append(sr["best_22_ioc_noncrib73"])
    a3_ctrl = {
        "n_trials": n_shuf_a3,
        "global_max": summarize_dist(s_a3_max),
        "count_24": summarize_dist(s_a3_24),
        "count_23": summarize_dist(s_a3_23),
        "count_22": summarize_dist(s_a3_22),
        "best_ge23_bigram_noncrib": summarize_dist(s_a3_best_bg_23),
        "best_ge23_ioc_noncrib73": summarize_dist(s_a3_best_ioc_23),
        "best_22_bigram_noncrib": summarize_dist(s_a3_best_bg_22),
        "best_22_ioc_noncrib73": summarize_dist(s_a3_best_ioc_22),
    }
    print(f"      Part A3 + {n_shuf_a3} controls done in {time.perf_counter() - t_a3:.2f}s! "
          f"Shuf mean 23/24={a3_ctrl['count_23']['mean']}, 22/24={a3_ctrl['count_22']['mean']}")

    # Step 5: Part B1 (K4 + 200 shuffled controls)
    print("[5/6] Running Part B1: Single-layer periodic (p=2..18) x 1 phase slip (1..96) + 200 shuffled controls...")
    t_b1 = time.perf_counter()
    k4_b1 = run_part_b1(K4_CIPHERTEXT, collect_candidates=True)
    s_b1_max, s_b1_24, s_b1_23 = [], [], []
    s_b1_bg24, s_b1_ioc24, s_b1_bg23, s_b1_ioc23 = [], [], [], []
    for sct in shuf_200:
        sr = run_part_b1(sct, collect_candidates=True)
        s_b1_max.append(sr["global_max"])
        s_b1_24.append(sr["count_24"])
        s_b1_23.append(sr["count_23"])
        if sr["best_24_bigram_noncrib"] is not None:
            s_b1_bg24.append(sr["best_24_bigram_noncrib"])
            s_b1_ioc24.append(sr["best_24_ioc_noncrib73"])
        if sr["best_23_bigram_noncrib"] is not None:
            s_b1_bg23.append(sr["best_23_bigram_noncrib"])
            s_b1_ioc23.append(sr["best_23_ioc_noncrib73"])
    b1_ctrl = {
        "n_trials": 200,
        "global_max": summarize_dist(s_b1_max),
        "count_24": summarize_dist(s_b1_24),
        "frac_trials_with_24": round(sum(1 for x in s_b1_24 if x > 0) / 200.0, 4),
        "count_23": summarize_dist(s_b1_23),
        "frac_trials_with_23": round(sum(1 for x in s_b1_23 if x > 0) / 200.0, 4),
        "best_24_bigram_noncrib": summarize_dist(s_b1_bg24),
        "best_24_ioc_noncrib73": summarize_dist(s_b1_ioc24),
        "best_23_bigram_noncrib": summarize_dist(s_b1_bg23),
        "best_23_ioc_noncrib73": summarize_dist(s_b1_ioc23),
    }
    print(f"      Part B1 done in {time.perf_counter() - t_b1:.2f}s: "
          f"K4 24/24={k4_b1['count_24']} (shuf mean={b1_ctrl['count_24']['mean']}), "
          f"23/24={k4_b1['count_23']} (shuf mean={b1_ctrl['count_23']['mean']})")

    # Step 6: Part B2 (K4 + 20 shuffled controls)
    print("[6/6] Running Part B2: Columnar (w=2..6, 872 perms x fwd/inv x 2 orders) x 1 phase slip (p=2..10)...")
    t_b2 = time.perf_counter()
    k4_b2 = run_part_b2(K4_CIPHERTEXT, meta_b2, src_b2, dst_b2, precomp_b2, collect_candidates=True, p_max=10)
    t_b2_k4 = time.perf_counter() - t_b2
    print(f"      K4 Part B2 done in {t_b2_k4:.2f}s: 24/24 split hits={k4_b2['total_24_split_hits']}, "
          f"expanded hits={k4_b2['total_24_expanded_hits']}")
    # Choose number of shuffled controls so total stays under ~2.5 min
    n_shuf_b2 = 20 if t_b2_k4 < 4.0 else 10
    print(f"      Running {n_shuf_b2} shuffled controls for Part B2...")
    s_b2_splits, s_b2_bg, s_b2_ioc = [], [], []
    for sct in shuf_200[:n_shuf_b2]:
        sr = run_part_b2(sct, meta_b2, src_b2, dst_b2, precomp_b2, collect_candidates=True, p_max=10)
        s_b2_splits.append(sr["total_24_split_hits"])
        if sr["best_24_bigram_noncrib"] is not None:
            s_b2_bg.append(sr["best_24_bigram_noncrib"])
            s_b2_ioc.append(sr["best_24_ioc_noncrib73"])
    b2_ctrl = {
        "n_trials": n_shuf_b2,
        "total_24_split_hits": summarize_dist(s_b2_splits),
        "frac_trials_with_24": round(sum(1 for x in s_b2_splits if x > 0) / n_shuf_b2, 4),
        "best_24_bigram_noncrib": summarize_dist(s_b2_bg),
        "best_24_ioc_noncrib73": summarize_dist(s_b2_ioc),
    }
    print(f"      Part B2 + {n_shuf_b2} controls done in {time.perf_counter() - t_b2:.2f}s! "
          f"Shuf mean split hits={b2_ctrl['total_24_split_hits']['mean']}")

    elapsed = time.perf_counter() - t0
    results = {
        "elapsed_seconds": round(elapsed, 2),
        "synthetic_positive_tests": syn_report,
        "part_a1_single_periodic": {"k4": k4_a1, "shuffled_control": a1_ctrl},
        "part_a2_autokey_progressive": {"k4": k4_a2, "shuffled_control": a2_ctrl},
        "part_a3_columnar_periodic": {"k4": k4_a3, "shuffled_control": a3_ctrl},
        "part_b1_single_phase_slip": {"k4": k4_b1, "shuffled_control": b1_ctrl},
        "part_b2_columnar_phase_slip": {"k4": k4_b2, "shuffled_control": b2_ctrl},
    }

    out_path = Path(__file__).resolve().parent / "part_ab_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n=== Completed in {elapsed:.2f}s. Saved results to {out_path} ===")


if __name__ == "__main__":
    main()
