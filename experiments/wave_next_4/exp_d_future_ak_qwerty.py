"""
Experiment D: Backward/Future-Reference Autokey & QWERTY/QWERTZ Keyboard Layout Ciphers on Kryptos K4.

Parts:
  D1.1: Single-layer Future PT-Autokey & Future CT-Autokey (k=1..15, STD/KRY, Vig/Beau/Var = 180 configs).
        Exact evaluation over all 26^k trailing seeds simultaneously via affine residue-class seed voting.
  D1.2: 2-stage Small Columnar Transposition (w=2..6, all 872 perms x fwd/inv x 2 cipher orders)
        x Future PT/CT-Autokey (k=1..8 x 6 modes).
  D1.3: Adjacent-pair accumulation (P_i + P_{i+1} + k_const, and P_i + P_{i+1} + k[i % p], p=2..12,
        plus Beaufort/Variant & difference variants, over STD/KRY).
  D2.1: 1D QWERTY/QWERTZ keyboard alphabets (row, rev-row, col, rev-col, German QWERTZ):
        - D2.1a: Periodic substitution p=1..20 (homogeneous + heterogeneous Quagmire IV with STD/KRY).
        - D2.1b: Past & Future PT/CT-Autokey L=1..12.
        - D2.1c: Small columnar transposition (w=2..6, 872 perms x fwd/inv x 2 orders)
                 x QWERTY/QWERTZ periodic substitution p=2..12.
  D2.2: 2D QWERTY/QWERTZ keyboard board operations (3 rows: 10+9+7=26 keys):
        independent row cyclic shifts, LR mirror, row swaps, top-bottom flips (1D-concat & 2D-aligned),
        both standalone and combined with periodic substitution p=1..16 (STD/KRY/QWERTY).

Includes:
  - Planted synthetic positive tests (assert 100% 24/24 detection & recovery) for every sub-part.
  - 200-shuffle negative control (preserving K4 letter frequencies) for every sub-part.
  - Non-crib 73-character IoC and English bigram analysis for best K4 candidates.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence

# =============================================================================
# Constants & Alphabets
# =============================================================================

N = 97
assert len(K4_CIPHERTEXT) == N

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_STR = "".join(CRIB_CHARS[int(i)] for i in CRIB_POS)
NON_CRIB_POS = np.array([i for i in range(N) if i not in CRIB_CHARS], dtype=np.int32)
assert len(CRIB_POS) == 24 and len(NON_CRIB_POS) == 73

# Non-crib adjacent bigram start indices (both i and i+1 are non-crib): 0..19, 34..61, 74..95 -> 70 bigrams
NON_CRIB_BIGRAM_STARTS = [
    i for i in range(N - 1) if (i not in CRIB_CHARS and (i + 1) not in CRIB_CHARS)
]
assert len(NON_CRIB_BIGRAM_STARTS) == 70

ALPHABETS_CORE: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}

ALPHABETS_1D_KB: dict[str, str] = {
    "QWERTY_ROW": "QWERTYUIOPASDFGHJKLZXCVBNM",
    "QWERTY_ROW_REV": "QWERTYUIOPASDFGHJKLZXCVBNM"[::-1],
    "QWERTY_COL": "QAZWSXEDCRFVTGBYHNUJMIKOLP",
    "QWERTY_COL_REV": "QAZWSXEDCRFVTGBYHNUJMIKOLP"[::-1],
    "QWERTZ_ROW": "QWERTZUIOPASDFGHJKLYXCVBNM",
    "QWERTZ_ROW_REV": "QWERTZUIOPASDFGHJKLYXCVBNM"[::-1],
    "QWERTZ_COL": "QAYWSXEDCRFVTGBZHNUJMIKOLP",
}

ALL_ALPHABETS: dict[str, str] = {**ALPHABETS_CORE, **ALPHABETS_1D_KB}
for _name, _alpha in ALL_ALPHABETS.items():
    assert len(_alpha) == 26 and set(_alpha) == set(STD_ALPHABET), f"Invalid alphabet {_name}: {_alpha}"

MODES = ("vig", "beau", "var")

# Top 50 English bigrams (standard corpus ranking) for non-crib bigram check
TOP50_EN_BIGRAMS = frozenset({
    "TH", "HE", "IN", "ER", "AN", "RE", "ON", "AT", "EN", "ND",
    "TI", "ES", "OR", "TE", "OF", "ED", "IS", "IT", "AL", "AR",
    "ST", "TO", "NT", "NG", "SE", "HA", "AS", "OU", "IO", "LE",
    "VE", "CO", "ME", "DE", "HI", "RI", "RO", "IC", "NE", "EA",
    "RA", "CE", "LI", "CH", "LL", "BE", "MA", "SI", "OM", "UR",
})

# Standard English bigram weights (top ~100 bigrams approximate log-odds bonus)
# Used alongside exact top-50 hit rate and non-crib IoC.
_TOP_BIGRAM_FREQ = {
    "TH": 3.56, "HE": 3.07, "IN": 2.43, "ER": 2.05, "AN": 1.99, "RE": 1.85,
    "ON": 1.76, "AT": 1.49, "EN": 1.45, "ND": 1.35, "TI": 1.34, "ES": 1.34,
    "OR": 1.28, "TE": 1.20, "OF": 1.17, "ED": 1.17, "IS": 1.13, "IT": 1.12,
    "AL": 1.09, "AR": 1.07, "ST": 1.05, "TO": 1.04, "NT": 1.04, "NG": 0.95,
    "SE": 0.93, "HA": 0.93, "AS": 0.87, "OU": 0.87, "IO": 0.83, "LE": 0.83,
    "VE": 0.83, "CO": 0.79, "ME": 0.79, "DE": 0.76, "HI": 0.76, "RI": 0.73,
    "RO": 0.73, "IC": 0.70, "NE": 0.69, "EA": 0.69, "RA": 0.69, "CE": 0.65,
    "LI": 0.62, "CH": 0.60, "LL": 0.58, "BE": 0.58, "MA": 0.57, "SI": 0.55,
    "OM": 0.55, "UR": 0.54, "CA": 0.54, "EL": 0.53, "TA": 0.53, "LA": 0.53,
    "NS": 0.51, "DI": 0.50, "FO": 0.49, "HO": 0.49, "PE": 0.48, "EC": 0.48,
    "PR": 0.47, "NO": 0.47, "CT": 0.46, "US": 0.45, "AC": 0.45, "OT": 0.44,
    "IL": 0.43, "TR": 0.43, "LY": 0.43, "NC": 0.42, "ET": 0.41, "UT": 0.41,
    "SS": 0.41, "SO": 0.40, "RS": 0.40, "UN": 0.40, "LO": 0.39, "WA": 0.39,
    "GE": 0.39, "IE": 0.39, "WH": 0.38, "EE": 0.38, "WI": 0.37, "EM": 0.37,
    "AD": 0.37, "OL": 0.37, "RT": 0.36, "PO": 0.36, "WE": 0.36, "NA": 0.35,
    "UL": 0.35, "NI": 0.34, "TS": 0.34, "MO": 0.34, "OW": 0.33, "PA": 0.32,
    "IM": 0.32, "MI": 0.32, "AI": 0.32, "SH": 0.32,
}


def encode_text(text: str, alphabet: str) -> np.ndarray:
    lut = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([lut[ch] for ch in text], dtype=np.int16)


def decode_text(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


def non_crib_metrics(pt: str) -> dict[str, float]:
    """Compute IoC on the 73 non-crib chars and English bigram stats on the 70 non-crib bigrams."""
    nc_text = "".join(pt[i] for i in NON_CRIB_POS)
    nc_ioc = index_of_coincidence(nc_text)
    hits = 0
    log_sum = 0.0
    for i in NON_CRIB_BIGRAM_STARTS:
        bg = pt[i : i + 2]
        if bg in TOP50_EN_BIGRAMS:
            hits += 1
        prob = _TOP_BIGRAM_FREQ.get(bg, 0.05) / 100.0
        log_sum += math.log(prob)
    return {
        "non_crib_ioc": round(nc_ioc, 5),
        "non_crib_top50_bigram_rate": round(hits / len(NON_CRIB_BIGRAM_STARTS), 4),
        "non_crib_top50_bigram_hits": hits,
        "non_crib_bigram_ll": round(log_sum / len(NON_CRIB_BIGRAM_STARTS), 4),
    }


def required_key(c_val: np.ndarray, p_val: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c_val - p_val) % 26
    if mode == "beau":
        return (c_val + p_val) % 26
    if mode == "var":
        return (p_val - c_val) % 26
    raise ValueError(mode)


def encrypt_val(p_val: np.ndarray, k_val: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (p_val + k_val) % 26
    if mode == "beau":
        return (k_val - p_val) % 26
    if mode == "var":
        return (p_val - k_val) % 26
    raise ValueError(mode)


def decrypt_val(c_val: np.ndarray, k_val: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c_val - k_val) % 26
    if mode == "beau":
        return (k_val - c_val) % 26
    if mode == "var":
        return (c_val + k_val) % 26
    raise ValueError(mode)


# =============================================================================
# Fast Vectorized Exact Residue-Class Mode Scorers
# =============================================================================

# Precompute fixed crib residue-class column indices for p = 1..20
FIXED_RES_COLS: dict[int, list[np.ndarray]] = {
    p: [np.where((CRIB_POS % p) == r)[0] for r in range(p)]
    for p in range(1, 21)
}


def score_periodic_fixed_res(k_req: np.ndarray, res: np.ndarray, p: int) -> np.ndarray:
    """
    Exact max crib score over all 26^p keys for batch k_req of shape (M, 24).
    Uses precomputed FIXED_RES_COLS[p] when res matches CRIB_POS % p.
    """
    m = k_req.shape[0]
    total = np.zeros(m, dtype=np.int16)
    row_idx = np.arange(m)
    cols_list = FIXED_RES_COLS[p] if p in FIXED_RES_COLS else [np.where(res == r)[0] for r in range(p)]
    for cols in cols_list:
        cnt = len(cols)
        if cnt == 0:
            continue
        if cnt == 1:
            total += 1
        elif cnt == 2:
            total += 1 + (k_req[:, cols[0]] == k_req[:, cols[1]])
        elif cnt == 3:
            a = k_req[:, cols[0]]
            b = k_req[:, cols[1]]
            c = k_req[:, cols[2]]
            ab = a == b
            ac = a == c
            bc = b == c
            total += 1 + (ab | ac | bc).astype(np.int16) + (ab & ac).astype(np.int16)
        else:
            counts = np.zeros((m, 26), dtype=np.int16)
            for col in cols:
                counts[row_idx, k_req[:, col]] += 1
            total += counts.max(axis=1)
    return total


def score_periodic_var_res(k_req: np.ndarray, res: np.ndarray, p: int) -> np.ndarray:
    """
    Exact max crib score over all 26^p keys when residue classes vary per row.
    k_req: (M, 24) in 0..25, res: (M, 24) in 0..p-1.
    """
    m = k_req.shape[0]
    counts = np.zeros((m, p * 26), dtype=np.int8)
    row_idx = np.arange(m)
    code = res * 26 + k_req
    for j in range(24):
        counts[row_idx, code[:, j]] += 1
    return counts.reshape(m, p, 26).max(axis=2).sum(axis=1, dtype=np.int16)


def best_periodic_key_and_pt(
    c_arr: np.ndarray, p_crib: np.ndarray, crib_pos: np.ndarray, p: int, mode: str
) -> tuple[int, np.ndarray, np.ndarray]:
    """Recover exact optimal periodic key of length p and full 97-char plaintext array."""
    k_req = required_key(c_arr[crib_pos], p_crib, mode)
    key = np.zeros(p, dtype=np.int16)
    score = 0
    for r in range(p):
        mask = (crib_pos % p) == r
        vals = k_req[mask]
        if len(vals) == 0:
            key[r] = 0
        else:
            bc = np.bincount(vals, minlength=26)
            best_k = int(np.argmax(bc))
            key[r] = best_k
            score += int(bc[best_k])
    idx = np.arange(len(c_arr)) % p
    pt = decrypt_val(c_arr, key[idx], mode)
    return score, key, pt


# =============================================================================
# Columnar Transposition Generator (w=2..6, all 872 perms x fwd/inv = 1,744)
# =============================================================================

def build_columnar_transpositions(max_w: int = 6) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Generate all columnar transposition index maps for widths 2..max_w, both fwd and inv.
    Convention: for map `m`, applying it to array `X` gives `Y = X[m]` (i.e. Y[i] = X[m[i]]).
    For `fwd`: write row-by-row, read column-by-column in order `perm`.
    For `inv`: inverse permutation of `fwd`.
    """
    maps: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for w in range(2, max_w + 1):
        full_rows, rem = divmod(N, w)
        col_positions = []
        for col in range(w):
            col_len = full_rows + (1 if col < rem else 0)
            col_positions.append([row * w + col for row in range(col_len)])
        for perm in itertools.permutations(range(w)):
            fwd = []
            for col in perm:
                fwd.extend(col_positions[col])
            fwd_arr = np.array(fwd, dtype=np.int32)
            inv_arr = np.empty(N, dtype=np.int32)
            inv_arr[fwd_arr] = np.arange(N, dtype=np.int32)
            maps.append(fwd_arr)
            meta.append({"w": w, "perm": list(perm), "dir": "fwd"})
            maps.append(inv_arr)
            meta.append({"w": w, "perm": list(perm), "dir": "inv"})
    assert len(maps) == 872 * 2
    return np.stack(maps, axis=0), meta


# =============================================================================
# Future & Past Autokey Primitives (Exact Encrypt, Decrypt, and Affine Seed Voting)
# =============================================================================

def future_pt_autokey_encrypt(p_arr: np.ndarray, seed: np.ndarray, mode: str) -> np.ndarray:
    """Encrypt with Future PT-Autokey: k_i = P_{i+k} for i < N-k, seed[i % k] for i >= N-k."""
    n = len(p_arr)
    k = len(seed)
    c_arr = np.empty(n, dtype=np.int16)
    for i in range(n - 1, -1, -1):
        k_i = seed[i % k] if i >= n - k else p_arr[i + k]
        c_arr[i] = encrypt_val(p_arr[i], k_i, mode)
    return c_arr


def future_pt_autokey_decrypt(c_arr: np.ndarray, seed: np.ndarray, mode: str) -> np.ndarray:
    """Decrypt Future PT-Autokey right-to-left using seed[i % k] at i >= N-k."""
    n = len(c_arr)
    k = len(seed)
    p_arr = np.empty(n, dtype=np.int16)
    for i in range(n - 1, -1, -1):
        k_i = seed[i % k] if i >= n - k else p_arr[i + k]
        p_arr[i] = decrypt_val(c_arr[i], k_i, mode)
    return p_arr


def future_ct_autokey_encrypt(p_arr: np.ndarray, seed: np.ndarray, mode: str) -> np.ndarray:
    """Encrypt with Future CT-Autokey: k_i = C_{i+k} for i < N-k, seed[i % k] for i >= N-k."""
    n = len(p_arr)
    k = len(seed)
    c_arr = np.empty(n, dtype=np.int16)
    for i in range(n - 1, -1, -1):
        k_i = seed[i % k] if i >= n - k else c_arr[i + k]
        c_arr[i] = encrypt_val(p_arr[i], k_i, mode)
    return c_arr


def future_ct_autokey_decrypt(c_arr: np.ndarray, seed: np.ndarray, mode: str) -> np.ndarray:
    """Decrypt Future CT-Autokey."""
    n = len(c_arr)
    k = len(seed)
    p_arr = np.empty(n, dtype=np.int16)
    for i in range(n - 1, -1, -1):
        k_i = seed[i % k] if i >= n - k else c_arr[i + k]
        p_arr[i] = decrypt_val(c_arr[i], k_i, mode)
    return p_arr


def past_pt_autokey_encrypt(p_arr: np.ndarray, primer: np.ndarray, mode: str) -> np.ndarray:
    """Encrypt with Past PT-Autokey: k_i = primer[i] for i < L, P_{i-L} for i >= L."""
    n = len(p_arr)
    L = len(primer)
    c_arr = np.empty(n, dtype=np.int16)
    for i in range(n):
        k_i = primer[i] if i < L else p_arr[i - L]
        c_arr[i] = encrypt_val(p_arr[i], k_i, mode)
    return c_arr


def past_pt_autokey_decrypt(c_arr: np.ndarray, primer: np.ndarray, mode: str) -> np.ndarray:
    n = len(c_arr)
    L = len(primer)
    p_arr = np.empty(n, dtype=np.int16)
    for i in range(n):
        k_i = primer[i] if i < L else p_arr[i - L]
        p_arr[i] = decrypt_val(c_arr[i], k_i, mode)
    return p_arr


def past_ct_autokey_encrypt(p_arr: np.ndarray, primer: np.ndarray, mode: str) -> np.ndarray:
    n = len(p_arr)
    L = len(primer)
    c_arr = np.empty(n, dtype=np.int16)
    for i in range(n):
        k_i = primer[i] if i < L else c_arr[i - L]
        c_arr[i] = encrypt_val(p_arr[i], k_i, mode)
    return c_arr


def past_ct_autokey_decrypt(c_arr: np.ndarray, primer: np.ndarray, mode: str) -> np.ndarray:
    n = len(c_arr)
    L = len(primer)
    p_arr = np.empty(n, dtype=np.int16)
    for i in range(n):
        k_i = primer[i] if i < L else c_arr[i - L]
        p_arr[i] = decrypt_val(c_arr[i], k_i, mode)
    return p_arr


def future_pt_zero_pass_batch(c_batch: np.ndarray, k: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Run zero-seed backward decryption on c_batch (M, N) for Future PT-Autokey lag k.
    Returns (P0 of shape (M, N), sigma of shape (N,) in {-1, +1}) such that
    for any seed s[0..k-1]: P_i = (P0_i + sigma_i * s[i % k]) mod 26.
    """
    m, n = c_batch.shape
    p0 = np.empty((m, n), dtype=np.int16)
    # Tail positions i in [n-k, n-1] have k_i = 0
    if mode == "vig":
        p0[:, n - k :] = c_batch[:, n - k :]
        for i in range(n - k - 1, -1, -1):
            p0[:, i] = (c_batch[:, i] - p0[:, i + k]) % 26
        steps = (n - 1 - np.arange(n)) // k
        sigma = np.where((steps % 2) == 0, -1, 1).astype(np.int16)
    elif mode == "beau":
        p0[:, n - k :] = (-c_batch[:, n - k :]) % 26
        for i in range(n - k - 1, -1, -1):
            p0[:, i] = (p0[:, i + k] - c_batch[:, i]) % 26
        sigma = np.ones(n, dtype=np.int16)
    elif mode == "var":
        p0[:, n - k :] = c_batch[:, n - k :]
        for i in range(n - k - 1, -1, -1):
            p0[:, i] = (c_batch[:, i] + p0[:, i + k]) % 26
        sigma = np.ones(n, dtype=np.int16)
    else:
        raise ValueError(mode)
    return p0, sigma


def past_pt_zero_pass_batch(c_batch: np.ndarray, L: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Run zero-primer forward decryption on c_batch (M, N) for Past PT-Autokey lag L.
    Returns (P0 of shape (M, N), sigma of shape (N,) in {-1, +1}) such that
    for any primer s[0..L-1]: P_i = (P0_i + sigma_i * s[i % L]) mod 26.
    """
    m, n = c_batch.shape
    p0 = np.empty((m, n), dtype=np.int16)
    if mode == "vig":
        p0[:, :L] = c_batch[:, :L]
        for i in range(L, n):
            p0[:, i] = (c_batch[:, i] - p0[:, i - L]) % 26
        steps = np.arange(n) // L
        sigma = np.where((steps % 2) == 0, -1, 1).astype(np.int16)
    elif mode == "beau":
        p0[:, :L] = (-c_batch[:, :L]) % 26
        for i in range(L, n):
            p0[:, i] = (p0[:, i - L] - c_batch[:, i]) % 26
        sigma = np.ones(n, dtype=np.int16)
    elif mode == "var":
        p0[:, :L] = c_batch[:, :L]
        for i in range(L, n):
            p0[:, i] = (c_batch[:, i] + p0[:, i - L]) % 26
        sigma = np.ones(n, dtype=np.int16)
    else:
        raise ValueError(mode)
    return p0, sigma


def exact_future_pt_autokey_single(
    c_arr: np.ndarray, p_crib: np.ndarray, k: int, mode: str, reconstruct_pt: bool = True
) -> tuple[int, np.ndarray, np.ndarray | None]:
    """Exact max crib score over all 26^k trailing seeds for single-layer Future PT-Autokey."""
    p0, sigma = future_pt_zero_pass_batch(c_arr[None, :], k, mode)
    p0_1d = p0[0]
    votes = (sigma[CRIB_POS] * (p_crib - p0_1d[CRIB_POS])) % 26
    seed = np.zeros(k, dtype=np.int16)
    score = 0
    for r in range(k):
        vals = votes[FIXED_RES_COLS[k][r]]
        if len(vals) > 0:
            bc = np.bincount(vals, minlength=26)
            best_s = int(np.argmax(bc))
            seed[r] = best_s
            score += int(bc[best_s])
    pt = future_pt_autokey_decrypt(c_arr, seed, mode) if reconstruct_pt else None
    return score, seed, pt


def exact_past_pt_autokey_single(
    c_arr: np.ndarray, p_crib: np.ndarray, L: int, mode: str, reconstruct_pt: bool = True
) -> tuple[int, np.ndarray, np.ndarray | None]:
    """Exact max crib score over all 26^L primers for single-layer Past PT-Autokey."""
    p0, sigma = past_pt_zero_pass_batch(c_arr[None, :], L, mode)
    p0_1d = p0[0]
    votes = (sigma[CRIB_POS] * (p_crib - p0_1d[CRIB_POS])) % 26
    primer = np.zeros(L, dtype=np.int16)
    score = 0
    for r in range(L):
        vals = votes[FIXED_RES_COLS[L][r]]
        if len(vals) > 0:
            bc = np.bincount(vals, minlength=26)
            best_s = int(np.argmax(bc))
            primer[r] = best_s
            score += int(bc[best_s])
    pt = past_pt_autokey_decrypt(c_arr, primer, mode) if reconstruct_pt else None
    return score, primer, pt


# =============================================================================
# Part D1.1: Single-layer Future PT/CT Autokey (k=1..15, STD/KRY, Vig/Beau/Var)
# =============================================================================

def run_d1_1(ct_str: str, return_details: bool = True) -> dict[str, Any]:
    best_score = -1
    best_info: dict[str, Any] = {}
    exact_24_hits: list[dict[str, Any]] = []
    n_configs = 0

    for alpha_name, alpha in ALPHABETS_CORE.items():
        c_arr = encode_text(ct_str, alpha)
        p_crib = encode_text(CRIB_STR, alpha)
        for mode in MODES:
            for k in range(1, 16):
                # 1. Future PT-Autokey
                n_configs += 1
                sc_pt, seed_pt, pt_arr = exact_future_pt_autokey_single(
                    c_arr, p_crib, k, mode, reconstruct_pt=return_details
                )
                if sc_pt > best_score:
                    best_score = sc_pt
                    if return_details and pt_arr is not None:
                        pt_str = decode_text(pt_arr, alpha)
                        best_info = {
                            "type": "future_pt_ak",
                            "alphabet": alpha_name,
                            "mode": mode,
                            "k": k,
                            "score": int(sc_pt),
                            "seed": decode_text(seed_pt, alpha),
                            "plaintext": pt_str,
                            **non_crib_metrics(pt_str),
                        }
                if sc_pt == 24 and return_details:
                    exact_24_hits.append({"type": "future_pt_ak", "alphabet": alpha_name, "mode": mode, "k": k})

                # 2. Future CT-Autokey (all cribs have i <= 73 < 97 - 15 = 82 -> completely seed-independent!)
                n_configs += 1
                p_dec = decrypt_val(c_arr[CRIB_POS], c_arr[CRIB_POS + k], mode)
                sc_ct = int(np.sum(p_dec == p_crib))
                if sc_ct > best_score:
                    best_score = sc_ct
                    if return_details:
                        pt_arr_ct = future_ct_autokey_decrypt(c_arr, np.zeros(k, dtype=np.int16), mode)
                        pt_str = decode_text(pt_arr_ct, alpha)
                        best_info = {
                            "type": "future_ct_ak",
                            "alphabet": alpha_name,
                            "mode": mode,
                            "k": k,
                            "score": int(sc_ct),
                            "seed": "A" * k,
                            "plaintext": pt_str,
                            **non_crib_metrics(pt_str),
                        }
                if sc_ct == 24 and return_details:
                    exact_24_hits.append({"type": "future_ct_ak", "alphabet": alpha_name, "mode": mode, "k": k})

    return {
        "configs": n_configs,
        "best_score": int(best_score),
        "best": best_info,
        "exact_24_count": len(exact_24_hits),
        "exact_24_hits": exact_24_hits[:10],
    }


# =============================================================================
# Part D1.2: 2-stage Small Columnar Transposition (w=2..6) x Future PT/CT-Autokey (k=1..8)
# =============================================================================

def run_d1_2(
    ct_str: str,
    t_maps: np.ndarray,
    t_meta: list[dict[str, Any]],
    return_details: bool = True,
) -> dict[str, Any]:
    """
    t_maps: shape (1744, 97).
    Order A (sub_then_trans): CT = T(AK(PT)) -> undo T first: X = CT[t_map], then AK^{-1}(X) = PT.
    Order B (trans_then_sub): CT = AK(T(PT)) -> undo AK first: Y = AK^{-1}(CT), then PT = Y[t_map].
    """
    m = t_maps.shape[0]
    best_score = -1
    best_info: dict[str, Any] = {}
    exact_24_count = 0
    n_configs = 0

    crib_t_maps = t_maps[:, CRIB_POS]  # (M, 24)

    for alpha_name, alpha in ALPHABETS_CORE.items():
        c_arr = encode_text(ct_str, alpha)
        p_crib = encode_text(CRIB_STR, alpha)
        x_batch = c_arr[t_maps]  # (M, 97) for Order A

        for mode in MODES:
            for k in range(1, 9):
                res_fixed = CRIB_POS % k

                # --- Order A: Future CT-Autokey ---
                # P_i = D(X_i, X_{i+k}) for i in CRIB_POS (all i <= 73 < 97-8 = 89)
                n_configs += m
                p_dec_a = decrypt_val(x_batch[:, CRIB_POS], x_batch[:, CRIB_POS + k], mode)
                scores_a_ct = np.sum(p_dec_a == p_crib[None, :], axis=1, dtype=np.int16)
                mx = int(scores_a_ct.max())
                exact_24_count += int(np.sum(scores_a_ct == 24))
                if mx > best_score:
                    best_score = mx
                    if return_details:
                        idx_b = int(np.argmax(scores_a_ct))
                        pt_arr = future_ct_autokey_decrypt(x_batch[idx_b], np.zeros(k, dtype=np.int16), mode)
                        pt_str = decode_text(pt_arr, alpha)
                        best_info = {
                            "order": "sub_then_trans",
                            "ak_type": "future_ct_ak",
                            "alphabet": alpha_name,
                            "mode": mode,
                            "k": k,
                            "trans": t_meta[idx_b],
                            "score": mx,
                            "plaintext": pt_str,
                            **non_crib_metrics(pt_str),
                        }

                # --- Order A: Future PT-Autokey ---
                n_configs += m
                p0_a, sigma_a = future_pt_zero_pass_batch(x_batch, k, mode)
                votes_a = (sigma_a[CRIB_POS][None, :] * (p_crib[None, :] - p0_a[:, CRIB_POS])) % 26
                scores_a_pt = score_periodic_fixed_res(votes_a, res_fixed, k)
                mx = int(scores_a_pt.max())
                exact_24_count += int(np.sum(scores_a_pt == 24))
                if mx > best_score:
                    best_score = mx
                    if return_details:
                        idx_b = int(np.argmax(scores_a_pt))
                        sc_chk, seed_b, pt_arr = exact_future_pt_autokey_single(x_batch[idx_b], p_crib, k, mode)
                        assert sc_chk == mx
                        pt_str = decode_text(pt_arr, alpha)
                        best_info = {
                            "order": "sub_then_trans",
                            "ak_type": "future_pt_ak",
                            "alphabet": alpha_name,
                            "mode": mode,
                            "k": k,
                            "trans": t_meta[idx_b],
                            "seed": decode_text(seed_b, alpha),
                            "score": mx,
                            "plaintext": pt_str,
                            **non_crib_metrics(pt_str),
                        }

                # --- Order B: Future CT-Autokey ---
                # Y_u = D(C_u, C_{u+k}) for u < N-k; free seed for u >= N-k (each unique u >= N-k is a free match!)
                n_configs += m
                y_ct = np.empty(N, dtype=np.int16)
                y_ct[: N - k] = decrypt_val(c_arr[: N - k], c_arr[k:], mode)
                y_ct[N - k :] = -1  # free seed sentinel
                y_mapped = y_ct[crib_t_maps]  # (M, 24)
                # Matches either when u >= N-k (sentinel -1) or when y_mapped == p_crib
                scores_b_ct = np.sum((y_mapped == -1) | (y_mapped == p_crib[None, :]), axis=1, dtype=np.int16)
                mx = int(scores_b_ct.max())
                exact_24_count += int(np.sum(scores_b_ct == 24))
                if mx > best_score:
                    best_score = mx
                    if return_details:
                        idx_b = int(np.argmax(scores_b_ct))
                        # Reconstruct seed for any crib landing at u >= N-k
                        seed_b = np.zeros(k, dtype=np.int16)
                        for j_idx, u in enumerate(crib_t_maps[idx_b]):
                            if u >= N - k:
                                seed_b[u % k] = required_key(c_arr[u], p_crib[j_idx], mode)
                        y_full = future_ct_autokey_decrypt(c_arr, seed_b, mode)
                        pt_arr = y_full[t_maps[idx_b]]
                        pt_str = decode_text(pt_arr, alpha)
                        best_info = {
                            "order": "trans_then_sub",
                            "ak_type": "future_ct_ak",
                            "alphabet": alpha_name,
                            "mode": mode,
                            "k": k,
                            "trans": t_meta[idx_b],
                            "seed": decode_text(seed_b, alpha),
                            "score": mx,
                            "plaintext": pt_str,
                            **non_crib_metrics(pt_str),
                        }

                # --- Order B: Future PT-Autokey ---
                # Y = AK^{-1}(C) computed ONCE! Then P_i = Y_{u} where u = t_map[i].
                n_configs += m
                y0_b, sigma_b = future_pt_zero_pass_batch(c_arr[None, :], k, mode)
                y0_1d = y0_b[0]
                votes_b = (sigma_b[crib_t_maps] * (p_crib[None, :] - y0_1d[crib_t_maps])) % 26
                res_b = crib_t_maps % k
                scores_b_pt = score_periodic_var_res(votes_b, res_b, k)
                mx = int(scores_b_pt.max())
                exact_24_count += int(np.sum(scores_b_pt == 24))
                if mx >= best_score and (mx > best_score or (mx == 24 and return_details)):
                    if mx > best_score:
                        best_score = mx
                    if return_details:
                        cand_indices = np.where(scores_b_pt == mx)[0] if mx == 24 else [int(np.argmax(scores_b_pt))]
                        for idx_b in cand_indices:
                            idx_b = int(idx_b)
                            seed_b = np.zeros(k, dtype=np.int16)
                            v_row = votes_b[idx_b]
                            r_row = res_b[idx_b]
                            for r in range(k):
                                vals = v_row[r_row == r]
                                if len(vals) > 0:
                                    seed_b[r] = int(np.argmax(np.bincount(vals, minlength=26)))
                            y_full = future_pt_autokey_decrypt(c_arr, seed_b, mode)
                            pt_arr = y_full[t_maps[idx_b]]
                            pt_str = decode_text(pt_arr, alpha)
                            nc = non_crib_metrics(pt_str)
                            if (
                                not best_info
                                or mx > best_info["score"]
                                or nc["non_crib_bigram_ll"] > best_info.get("non_crib_bigram_ll", -1e9)
                            ):
                                best_info = {
                                    "order": "trans_then_sub",
                                    "ak_type": "future_pt_ak",
                                    "alphabet": alpha_name,
                                    "mode": mode,
                                    "k": k,
                                    "trans": t_meta[idx_b],
                                    "seed": decode_text(seed_b, alpha),
                                    "score": mx,
                                    "plaintext": pt_str,
                                    **nc,
                                }

    return {
        "configs": n_configs,
        "best_score": int(best_score),
        "best": best_info,
        "exact_24_count": int(exact_24_count),
    }


# =============================================================================
# Part D1.3: Adjacent-Pair Accumulation (P_i +/- P_{i+1} + k[i % p], p=1..12)
# =============================================================================

# Adjacent crib positions where BOTH i and i+1 are known cribs: 21..32 (12) and 63..72 (10) -> 22
ADJ_CRIB_POS = np.array(list(range(21, 33)) + list(range(63, 73)), dtype=np.int32)
assert len(ADJ_CRIB_POS) == 22


def adj_pair_encrypt(
    p_arr: np.ndarray, key: np.ndarray, boundary: int, sign_next: int, mode: str
) -> np.ndarray:
    """
    C_i = E_mode( (P_i + sign_next * P_{i+1}) mod 26, key[i % p] )
    where P_N = boundary.
    sign_next = +1 -> sum P_i + P_{i+1}; sign_next = -1 -> diff P_i - P_{i+1}.
    """
    n = len(p_arr)
    p_len = len(key)
    p_next = np.empty(n, dtype=np.int16)
    p_next[:-1] = p_arr[1:]
    p_next[-1] = boundary
    comb = (p_arr + sign_next * p_next) % 26
    k_stream = key[np.arange(n) % p_len]
    return encrypt_val(comb, k_stream, mode)


def adj_pair_decrypt(
    c_arr: np.ndarray, key: np.ndarray, boundary: int, sign_next: int, mode: str
) -> np.ndarray:
    """Right-to-left decryption of adjacent-pair accumulation."""
    n = len(c_arr)
    p_len = len(key)
    k_stream = key[np.arange(n) % p_len]
    comb = decrypt_val(c_arr, k_stream, mode)  # = (P_i + sign_next * P_{i+1}) mod 26
    p_arr = np.empty(n, dtype=np.int16)
    nxt = boundary
    for i in range(n - 1, -1, -1):
        val = (int(comb[i]) - sign_next * nxt) % 26
        p_arr[i] = val
        nxt = val
    return p_arr


def run_d1_3(ct_str: str, return_details: bool = True) -> dict[str, Any]:
    best_score_24 = -1
    best_adj_22 = -1
    best_info: dict[str, Any] = {}
    exact_24_count = 0
    n_configs = 0

    for alpha_name, alpha in ALPHABETS_CORE.items():
        c_arr = encode_text(ct_str, alpha)
        p_crib = encode_text(CRIB_STR, alpha)
        p_full_crib = np.full(N, -1, dtype=np.int16)
        p_full_crib[CRIB_POS] = p_crib
        p_i_adj = p_full_crib[ADJ_CRIB_POS]
        p_ip1_adj = p_full_crib[ADJ_CRIB_POS + 1]

        for sign_next, sign_name in ((1, "sum"), (-1, "diff")):
            comb_adj = (p_i_adj + sign_next * p_ip1_adj) % 26
            for mode in MODES:
                k_req_adj = required_key(c_arr[ADJ_CRIB_POS], comb_adj, mode)

                # p = 1 (k_const): exhaustive over all 26 x 26 = 676 (k_const, boundary) pairs!
                n_configs += 676
                for k_const in range(26):
                    key1 = np.array([k_const], dtype=np.int16)
                    # Check all 26 boundary seeds using affine shift!
                    # With boundary=0: P_i = P0_i + (-sign_next)^{N-i} * boundary
                    p0 = adj_pair_decrypt(c_arr, key1, 0, sign_next, mode)
                    steps = N - CRIB_POS  # 1 at i=N-1, ..., N at i=0
                    if sign_next == 1:
                        sig = np.where((steps % 2) == 0, 1, -1).astype(np.int16)
                    else:
                        sig = np.ones(24, dtype=np.int16)
                    b_votes = (sig * (p_crib - p0[CRIB_POS])) % 26
                    bc = np.bincount(b_votes, minlength=26)
                    best_b = int(np.argmax(bc))
                    sc24 = int(bc[best_b])
                    if sc24 == 24:
                        exact_24_count += 1
                    if sc24 > best_score_24:
                        best_score_24 = sc24
                        if return_details:
                            pt_arr = adj_pair_decrypt(c_arr, key1, best_b, sign_next, mode)
                            pt_str = decode_text(pt_arr, alpha)
                            best_info = {
                                "alphabet": alpha_name,
                                "pair_op": sign_name,
                                "mode": mode,
                                "p": 1,
                                "key": alpha[k_const],
                                "boundary": alpha[best_b],
                                "score_24": sc24,
                                "adj_eq_22": int(np.sum(k_req_adj == k_const)),
                                "plaintext": pt_str,
                                **non_crib_metrics(pt_str),
                            }

                # p = 2..12: exact 22-equation consistency + majority-vote key + optimal boundary
                for p in range(2, 13):
                    n_configs += 1
                    key_p = np.zeros(p, dtype=np.int16)
                    adj_sc = 0
                    for r in range(p):
                        vals = k_req_adj[(ADJ_CRIB_POS % p) == r]
                        if len(vals) > 0:
                            bc = np.bincount(vals, minlength=26)
                            bk = int(np.argmax(bc))
                            key_p[r] = bk
                            adj_sc += int(bc[bk])
                    if adj_sc > best_adj_22:
                        best_adj_22 = adj_sc
                    p0 = adj_pair_decrypt(c_arr, key_p, 0, sign_next, mode)
                    steps = N - CRIB_POS
                    if sign_next == 1:
                        sig = np.where((steps % 2) == 0, 1, -1).astype(np.int16)
                    else:
                        sig = np.ones(24, dtype=np.int16)
                    b_votes = (sig * (p_crib - p0[CRIB_POS])) % 26
                    bc = np.bincount(b_votes, minlength=26)
                    best_b = int(np.argmax(bc))
                    sc24 = int(bc[best_b])
                    if sc24 == 24:
                        exact_24_count += 1
                    if sc24 > best_score_24:
                        best_score_24 = sc24
                        if return_details:
                            pt_arr = adj_pair_decrypt(c_arr, key_p, best_b, sign_next, mode)
                            pt_str = decode_text(pt_arr, alpha)
                            best_info = {
                                "alphabet": alpha_name,
                                "pair_op": sign_name,
                                "mode": mode,
                                "p": p,
                                "key": decode_text(key_p, alpha),
                                "boundary": alpha[best_b],
                                "score_24": sc24,
                                "adj_eq_22": adj_sc,
                                "plaintext": pt_str,
                                **non_crib_metrics(pt_str),
                            }

    return {
        "configs": n_configs,
        "best_score": int(best_score_24),
        "best_adj_22": int(best_adj_22),
        "best": best_info,
        "exact_24_count": int(exact_24_count),
    }


# =============================================================================
# Part D2.1a: 1D QWERTY/QWERTZ Periodic Substitution (p=1..20, homo + hetero Quagmire IV)
# =============================================================================

def build_d2_1_alpha_pairs() -> list[tuple[str, str, str, str]]:
    """Return list of (pt_name, pt_alpha, ct_name, ct_alpha) pairs."""
    pairs: list[tuple[str, str, str, str]] = []
    # Homogeneous for all 7 1D keyboard alphabets
    for name, alpha in ALPHABETS_1D_KB.items():
        pairs.append((name, alpha, name, alpha))
    # Heterogeneous Quagmire IV: STD <-> KB and KRY <-> KB
    for base_name, base_alpha in ALPHABETS_CORE.items():
        for kb_name, kb_alpha in ALPHABETS_1D_KB.items():
            pairs.append((base_name, base_alpha, kb_name, kb_alpha))
            pairs.append((kb_name, kb_alpha, base_name, base_alpha))
    return pairs


D2_1_ALPHA_PAIRS = build_d2_1_alpha_pairs()  # 7 + 28 = 35 pairs
_UNIQ_ALPHA_NAMES = list(ALL_ALPHABETS.keys())
_UNIQ_ALPHA_IDX = {name: i for i, name in enumerate(_UNIQ_ALPHA_NAMES)}
_PAIR_PT_IDX = np.array([_UNIQ_ALPHA_IDX[pt_n] for pt_n, _, _, _ in D2_1_ALPHA_PAIRS], dtype=np.int32)
_PAIR_CT_IDX = np.array([_UNIQ_ALPHA_IDX[ct_n] for _, _, ct_n, _ in D2_1_ALPHA_PAIRS], dtype=np.int32)
_UNIQ_P_CRIB = np.stack([encode_text(CRIB_STR, ALL_ALPHABETS[n]) for n in _UNIQ_ALPHA_NAMES], axis=0)  # (9, 24)
_PAIR_P_CRIB = _UNIQ_P_CRIB[_PAIR_PT_IDX]  # (35, 24)


def run_d2_1a(ct_str: str, return_details: bool = True) -> dict[str, Any]:
    """Periodic substitution p=1..20 over all 35 1D QWERTY/QWERTZ alphabet pairs x 3 modes (batched)."""
    c_uniq = np.stack([encode_text(ct_str, ALL_ALPHABETS[n]) for n in _UNIQ_ALPHA_NAMES], axis=0)  # (9, 97)
    c_pair_crib = c_uniq[_PAIR_CT_IDX][:, CRIB_POS]  # (35, 24)
    n_pairs = len(D2_1_ALPHA_PAIRS)

    best_by_p: dict[int, int] = {p: -1 for p in range(1, 21)}
    best_info_by_p: dict[int, dict[str, Any]] = {}
    best_p_le_12 = -1
    best_info_le_12: dict[str, Any] = {}
    exact_24_count = 0
    n_configs = 0

    for mode in MODES:
        k_req = required_key(c_pair_crib, _PAIR_P_CRIB, mode)  # (35, 24)
        for p in range(1, 21):
            n_configs += n_pairs
            scores = score_periodic_fixed_res(k_req, CRIB_POS % p, p)  # (35,)
            exact_24_count += int(np.sum(scores == 24))
            mx = int(scores.max())
            if mx > best_by_p[p]:
                best_by_p[p] = mx
                if return_details:
                    idx_b = int(np.argmax(scores))
                    pt_name, pt_alpha, ct_name, ct_alpha = D2_1_ALPHA_PAIRS[idx_b]
                    sc2, key, pt_arr = best_periodic_key_and_pt(
                        c_uniq[_PAIR_CT_IDX[idx_b]], _PAIR_P_CRIB[idx_b], CRIB_POS, p, mode
                    )
                    assert sc2 == mx
                    pt_str = decode_text(pt_arr, pt_alpha)
                    best_info_by_p[p] = {
                        "pt_alpha": pt_name,
                        "ct_alpha": ct_name,
                        "mode": mode,
                        "p": p,
                        "score": mx,
                        "key_idx": key.tolist(),
                        "plaintext": pt_str,
                        **non_crib_metrics(pt_str),
                    }
            if p <= 12 and mx > best_p_le_12:
                best_p_le_12 = mx
                if return_details:
                    best_info_le_12 = best_info_by_p[p]

    overall_best = max(best_by_p.values())
    return {
        "configs": n_configs,
        "best_score": int(overall_best),
        "best_score_p_le_12": int(best_p_le_12),
        "best_p_le_12": best_info_le_12,
        "best_by_p": {str(p): int(v) for p, v in best_by_p.items()},
        "best_info_by_p": {str(p): best_info_by_p[p] for p in (6, 7, 8, 10, 12, 16, 20)} if return_details else {},
        "exact_24_count": int(exact_24_count),
    }


# =============================================================================
# Part D2.1b: 1D QWERTY/QWERTZ Autokey (Past & Future, PT & CT, L=1..12)
# =============================================================================

def run_d2_1b(ct_str: str, return_details: bool = True) -> dict[str, Any]:
    """Past & Future PT/CT Autokey (L=1..12) over all 35 1D QWERTY/QWERTZ alphabet pairs x 3 modes (batched)."""
    c_uniq = np.stack([encode_text(ct_str, ALL_ALPHABETS[n]) for n in _UNIQ_ALPHA_NAMES], axis=0)  # (9, 97)
    c_pair_crib = c_uniq[_PAIR_CT_IDX][:, CRIB_POS]  # (35, 24)
    n_pairs = len(D2_1_ALPHA_PAIRS)

    best_score = -1
    best_info: dict[str, Any] = {}
    exact_24_count = 0
    n_configs = 0

    for mode in MODES:
        for L in range(1, 13):
            res_l = CRIB_POS % L

            # 1. Past PT-Autokey (batched over 9 unique CT alphabets -> 35 pairs)
            n_configs += n_pairs
            p0_past, sig_past = past_pt_zero_pass_batch(c_uniq, L, mode)  # (9, 97)
            votes_past = (sig_past[CRIB_POS][None, :] * (_PAIR_P_CRIB - p0_past[_PAIR_CT_IDX][:, CRIB_POS])) % 26
            sc_past = score_periodic_fixed_res(votes_past, res_l, L)
            exact_24_count += int(np.sum(sc_past == 24))
            mx = int(sc_past.max())
            if mx > best_score:
                best_score = mx
                if return_details:
                    idx_b = int(np.argmax(sc_past))
                    pt_name, pt_alpha, ct_name, _ = D2_1_ALPHA_PAIRS[idx_b]
                    sc2, _, pt_arr = exact_past_pt_autokey_single(
                        c_uniq[_PAIR_CT_IDX[idx_b]], _PAIR_P_CRIB[idx_b], L, mode, reconstruct_pt=True
                    )
                    assert sc2 == mx and pt_arr is not None
                    pt_str = decode_text(pt_arr, pt_alpha)
                    best_info = {
                        "ak_type": "past_pt_ak",
                        "pt_alpha": pt_name,
                        "ct_alpha": ct_name,
                        "mode": mode,
                        "L": L,
                        "score": mx,
                        "plaintext": pt_str,
                        **non_crib_metrics(pt_str),
                    }

            # 2. Future PT-Autokey (batched)
            n_configs += n_pairs
            p0_fut, sig_fut = future_pt_zero_pass_batch(c_uniq, L, mode)
            votes_fut = (sig_fut[CRIB_POS][None, :] * (_PAIR_P_CRIB - p0_fut[_PAIR_CT_IDX][:, CRIB_POS])) % 26
            sc_fut = score_periodic_fixed_res(votes_fut, res_l, L)
            exact_24_count += int(np.sum(sc_fut == 24))
            mx = int(sc_fut.max())
            if mx > best_score:
                best_score = mx
                if return_details:
                    idx_b = int(np.argmax(sc_fut))
                    pt_name, pt_alpha, ct_name, _ = D2_1_ALPHA_PAIRS[idx_b]
                    sc2, _, pt_arr = exact_future_pt_autokey_single(
                        c_uniq[_PAIR_CT_IDX[idx_b]], _PAIR_P_CRIB[idx_b], L, mode, reconstruct_pt=True
                    )
                    assert sc2 == mx and pt_arr is not None
                    pt_str = decode_text(pt_arr, pt_alpha)
                    best_info = {
                        "ak_type": "future_pt_ak",
                        "pt_alpha": pt_name,
                        "ct_alpha": ct_name,
                        "mode": mode,
                        "L": L,
                        "score": mx,
                        "plaintext": pt_str,
                        **non_crib_metrics(pt_str),
                    }

            # 3. Past CT-Autokey (batched)
            n_configs += n_pairs
            p_dec_pct = decrypt_val(c_pair_crib, c_uniq[_PAIR_CT_IDX][:, CRIB_POS - L], mode)
            sc_pct = np.sum(p_dec_pct == _PAIR_P_CRIB, axis=1, dtype=np.int16)
            exact_24_count += int(np.sum(sc_pct == 24))
            mx = int(sc_pct.max())
            if mx > best_score:
                best_score = mx
                if return_details:
                    idx_b = int(np.argmax(sc_pct))
                    pt_name, pt_alpha, ct_name, _ = D2_1_ALPHA_PAIRS[idx_b]
                    pt_arr = past_ct_autokey_decrypt(
                        c_uniq[_PAIR_CT_IDX[idx_b]], np.zeros(L, dtype=np.int16), mode
                    )
                    pt_str = decode_text(pt_arr, pt_alpha)
                    best_info = {
                        "ak_type": "past_ct_ak",
                        "pt_alpha": pt_name,
                        "ct_alpha": ct_name,
                        "mode": mode,
                        "L": L,
                        "score": mx,
                        "plaintext": pt_str,
                        **non_crib_metrics(pt_str),
                    }

            # 4. Future CT-Autokey (batched)
            n_configs += n_pairs
            p_dec_fct = decrypt_val(c_pair_crib, c_uniq[_PAIR_CT_IDX][:, CRIB_POS + L], mode)
            sc_fct = np.sum(p_dec_fct == _PAIR_P_CRIB, axis=1, dtype=np.int16)
            exact_24_count += int(np.sum(sc_fct == 24))
            mx = int(sc_fct.max())
            if mx > best_score:
                best_score = mx
                if return_details:
                    idx_b = int(np.argmax(sc_fct))
                    pt_name, pt_alpha, ct_name, _ = D2_1_ALPHA_PAIRS[idx_b]
                    pt_arr = future_ct_autokey_decrypt(
                        c_uniq[_PAIR_CT_IDX[idx_b]], np.zeros(L, dtype=np.int16), mode
                    )
                    pt_str = decode_text(pt_arr, pt_alpha)
                    best_info = {
                        "ak_type": "future_ct_ak",
                        "pt_alpha": pt_name,
                        "ct_alpha": ct_name,
                        "mode": mode,
                        "L": L,
                        "score": mx,
                        "plaintext": pt_str,
                        **non_crib_metrics(pt_str),
                    }

    return {
        "configs": n_configs,
        "best_score": int(best_score),
        "best": best_info,
        "exact_24_count": int(exact_24_count),
    }


# =============================================================================
# Part D2.1c: Columnar Transposition (w=2..6) x QWERTY/QWERTZ Periodic (p=2..12)
# =============================================================================

D2_1C_ALPHAS: list[tuple[str, str, str, str]] = [
    ("QWERTY_ROW", ALPHABETS_1D_KB["QWERTY_ROW"], "QWERTY_ROW", ALPHABETS_1D_KB["QWERTY_ROW"]),
    ("QWERTY_ROW_REV", ALPHABETS_1D_KB["QWERTY_ROW_REV"], "QWERTY_ROW_REV", ALPHABETS_1D_KB["QWERTY_ROW_REV"]),
    ("QWERTY_COL", ALPHABETS_1D_KB["QWERTY_COL"], "QWERTY_COL", ALPHABETS_1D_KB["QWERTY_COL"]),
    ("QWERTY_COL_REV", ALPHABETS_1D_KB["QWERTY_COL_REV"], "QWERTY_COL_REV", ALPHABETS_1D_KB["QWERTY_COL_REV"]),
    ("QWERTZ_ROW", ALPHABETS_1D_KB["QWERTZ_ROW"], "QWERTZ_ROW", ALPHABETS_1D_KB["QWERTZ_ROW"]),
    ("STD", STD_ALPHABET, "QWERTY_ROW", ALPHABETS_1D_KB["QWERTY_ROW"]),
    ("KRY", KRYPTOS_ALPHABET, "QWERTY_ROW", ALPHABETS_1D_KB["QWERTY_ROW"]),
]


def run_d2_1c(
    ct_str: str,
    t_maps: np.ndarray,
    t_meta: list[dict[str, Any]],
    return_details: bool = True,
) -> dict[str, Any]:
    m = t_maps.shape[0]
    crib_t_maps = t_maps[:, CRIB_POS]  # (M, 24)
    best_score = -1
    best_info: dict[str, Any] = {}
    best_by_p: dict[int, int] = {p: -1 for p in range(2, 13)}
    exact_24_count = 0
    n_configs = 0

    for pt_name, pt_alpha, ct_name, ct_alpha in D2_1C_ALPHAS:
        c_arr = encode_text(ct_str, ct_alpha)
        p_crib = encode_text(CRIB_STR, pt_alpha)
        c_at_t = c_arr[crib_t_maps]  # (M, 24) - same values for Order A (X[crib]) and Order B (C[t_map[crib]])!

        for mode in MODES:
            k_req = required_key(c_at_t, p_crib[None, :], mode)  # (M, 24)
            for p in range(2, 13):
                # Order A (sub_then_trans): residue class is CRIB_POS % p
                n_configs += m
                sc_a = score_periodic_fixed_res(k_req, CRIB_POS % p, p)
                mx_a = int(sc_a.max())
                exact_24_count += int(np.sum(sc_a == 24))
                if mx_a > best_by_p[p]:
                    best_by_p[p] = mx_a
                if mx_a > best_score:
                    best_score = mx_a
                    if return_details:
                        idx_b = int(np.argmax(sc_a))
                        x_b = c_arr[t_maps[idx_b]]
                        sc2, key, pt_arr = best_periodic_key_and_pt(x_b, p_crib, CRIB_POS, p, mode)
                        assert sc2 == mx_a
                        pt_str = decode_text(pt_arr, pt_alpha)
                        best_info = {
                            "order": "sub_then_trans",
                            "pt_alpha": pt_name,
                            "ct_alpha": ct_name,
                            "mode": mode,
                            "p": p,
                            "trans": t_meta[idx_b],
                            "score": mx_a,
                            "plaintext": pt_str,
                            **non_crib_metrics(pt_str),
                        }

                # Order B (trans_then_sub): residue class is crib_t_maps % p
                n_configs += m
                sc_b = score_periodic_var_res(k_req, crib_t_maps % p, p)
                mx_b = int(sc_b.max())
                exact_24_count += int(np.sum(sc_b == 24))
                if mx_b > best_by_p[p]:
                    best_by_p[p] = mx_b
                if mx_b >= best_score and (mx_b > best_score or (mx_b == 24 and return_details)):
                    if mx_b > best_score:
                        best_score = mx_b
                    if return_details:
                        cand_indices = np.where(sc_b == mx_b)[0] if mx_b == 24 else [int(np.argmax(sc_b))]
                        for idx_b in cand_indices[:32]:
                            idx_b = int(idx_b)
                            u_pos = crib_t_maps[idx_b]
                            sc2, key, y_arr = best_periodic_key_and_pt(c_arr, p_crib, u_pos, p, mode)
                            assert sc2 == mx_b
                            pt_arr = y_arr[t_maps[idx_b]]
                            pt_str = decode_text(pt_arr, pt_alpha)
                            nc = non_crib_metrics(pt_str)
                            if (
                                not best_info
                                or mx_b > best_info["score"]
                                or nc["non_crib_bigram_ll"] > best_info.get("non_crib_bigram_ll", -1e9)
                            ):
                                best_info = {
                                    "order": "trans_then_sub",
                                    "pt_alpha": pt_name,
                                    "ct_alpha": ct_name,
                                    "mode": mode,
                                    "p": p,
                                    "trans": t_meta[idx_b],
                                    "score": mx_b,
                                    "plaintext": pt_str,
                                    **nc,
                                }

    return {
        "configs": n_configs,
        "best_score": int(best_score),
        "best_by_p": {str(p): int(v) for p, v in best_by_p.items()},
        "best": best_info,
        "exact_24_count": int(exact_24_count),
    }


# =============================================================================
# Part D2.2: 2D QWERTY / QWERTZ Keyboard Board Operations + Periodic Sub (p=1..16)
# =============================================================================

def _make_sub_map(src_str: str, dst_str: str) -> tuple[int, ...]:
    """Return 26-tuple mapping STD index of src_str[i] -> STD index of dst_str[i]."""
    assert len(src_str) == 26 and len(dst_str) == 26
    lut = [0] * 26
    for s_ch, d_ch in zip(src_str, dst_str):
        lut[ord(s_ch) - 65] = ord(d_ch) - 65
    assert len(set(lut)) == 26
    return tuple(lut)


def build_2d_keyboard_maps() -> tuple[np.ndarray, list[str]]:
    """
    Generate unique monoalphabetic substitution maps (as 26-letter LUTs on STD 0..25)
    from 2D QWERTY and QWERTZ (10+9+7) board operations:
      1. Independent row cyclic shifts (10 x 9 x 7 = 630)
      2. LR mirror + independent row cyclic shifts (630)
      3. Row-order permutations (all 5 non-identity orders including top-bottom flip)
         in 1D-concat mode, optionally with LR mirror and common shift
      4. 2D column-aligned row swaps & top-bottom flips (left, center, right alignments)
         optionally with LR mirror
    """
    boards = {
        "QWERTY": ("QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"),
        "QWERTZ": ("QWERTZUIOP", "ASDFGHJKL", "YXCVBNM"),
    }
    seen: dict[tuple[int, ...], str] = {}

    def add_map(src: str, dst: str, label: str) -> None:
        m = _make_sub_map(src, dst)
        if m not in seen:
            seen[m] = label

    for bname, rows in boards.items():
        base_str = "".join(rows)
        r0, r1, r2 = rows

        # 1 & 2: Independent row cyclic shifts, normal and LR-mirrored
        for mir_name, rr in (("norm", rows), ("lrmir", (r0[::-1], r1[::-1], r2[::-1]))):
            a0, a1, a2 = rr
            for s0 in range(10):
                t0 = a0[s0:] + a0[:s0]
                for s1 in range(9):
                    t1 = a1[s1:] + a1[:s1]
                    for s2 in range(7):
                        t2 = a2[s2:] + a2[:s2]
                        add_map(base_str, t0 + t1 + t2, f"{bname}_{mir_name}_shift({s0},{s1},{s2})")

        # 3: 1D-concat row permutations (including top-bottom flip (2,1,0))
        for perm in itertools.permutations((0, 1, 2)):
            if perm == (0, 1, 2):
                continue
            for mir_name, rr in (("norm", rows), ("lrmir", (r0[::-1], r1[::-1], r2[::-1]))):
                reordered = [rr[idx] for idx in perm]
                for s in range(7):
                    shifted = "".join(row[s % len(row) :] + row[: s % len(row)] for row in reordered)
                    add_map(base_str, shifted, f"{bname}_{mir_name}_rowperm{perm}_s{s}")

        # 4: 2D column-aligned swaps & top-bottom flips
        for mir_name, rr in (("norm", rows), ("lrmir", (r0[::-1], r1[::-1], r2[::-1]))):
            # Swap row 0 (len 10) and row 2 (len 7) at offsets 0,1,2,3
            for off in range(4):
                l0, l1, l2 = list(rr[0]), list(rr[1]), list(rr[2])
                for c in range(7):
                    l0[c + off], l2[c] = l2[c], l0[c + off]
                add_map(base_str, "".join(l0) + "".join(l1) + "".join(l2), f"{bname}_{mir_name}_tbflip2d_off{off}")
            # Swap row 0 (len 10) and row 1 (len 9) at offsets 0,1
            for off in range(2):
                l0, l1, l2 = list(rr[0]), list(rr[1]), list(rr[2])
                for c in range(9):
                    l0[c + off], l1[c] = l1[c], l0[c + off]
                add_map(base_str, "".join(l0) + "".join(l1) + "".join(l2), f"{bname}_{mir_name}_swap01_2d_off{off}")
            # Swap row 1 (len 9) and row 2 (len 7) at offsets 0,1,2
            for off in range(3):
                l0, l1, l2 = list(rr[0]), list(rr[1]), list(rr[2])
                for c in range(7):
                    l1[c + off], l2[c] = l2[c], l1[c + off]
                add_map(base_str, "".join(l0) + "".join(l1) + "".join(l2), f"{bname}_{mir_name}_swap12_2d_off{off}")
            # 3-row vertical cycle (up & down) on overlapping 7 columns
            for off0, off1 in ((0, 0), (1, 1), (2, 1), (3, 2)):
                for direction in ("down", "up"):
                    l0, l1, l2 = list(rr[0]), list(rr[1]), list(rr[2])
                    for c in range(7):
                        if direction == "down":
                            l0[c + off0], l1[c + off1], l2[c] = l2[c], l0[c + off0], l1[c + off1]
                        else:
                            l0[c + off0], l1[c + off1], l2[c] = l1[c + off1], l2[c], l0[c + off0]
                    add_map(
                        base_str,
                        "".join(l0) + "".join(l1) + "".join(l2),
                        f"{bname}_{mir_name}_vcyc_{direction}_{off0}_{off1}",
                    )

    maps_arr = np.array(list(seen.keys()), dtype=np.int16)  # (M, 26)
    labels = list(seen.values())
    return maps_arr, labels


def run_d2_2(
    ct_str: str,
    board_maps: np.ndarray,
    board_inv_maps: np.ndarray,
    board_labels: list[str],
    return_details: bool = True,
) -> dict[str, Any]:
    """
    Test all 2D QWERTY/QWERTZ board maps:
      - Standalone monoalphabetic (sigma and sigma^{-1})
      - Combined with periodic substitution p=1..16 over STD, KRY, QWERTY_ROW
        in both orders: sigma_on_PT (CT = Sub(sigma(PT))) and sigma_on_CT (CT = sigma(Sub(PT))).
    """
    m = board_maps.shape[0]
    c_std = encode_text(ct_str, STD_ALPHABET)
    p_crib_std = encode_text(CRIB_STR, STD_ALPHABET)

    # 1. Pure standalone monoalphabetic check
    p_mapped = board_maps[:, p_crib_std]  # (M, 24)
    sc_mono_fwd = np.sum(p_mapped == c_std[CRIB_POS][None, :], axis=1, dtype=np.int16)
    p_mapped_inv = board_inv_maps[:, p_crib_std]
    sc_mono_inv = np.sum(p_mapped_inv == c_std[CRIB_POS][None, :], axis=1, dtype=np.int16)
    best_mono = int(max(sc_mono_fwd.max(), sc_mono_inv.max()))

    # 2. 2D board ops + periodic substitution p=1..16
    base_alphas = {
        "STD": STD_ALPHABET,
        "KRY": KRYPTOS_ALPHABET,
        "QWERTY": ALPHABETS_1D_KB["QWERTY_ROW"],
    }
    best_by_p: dict[int, int] = {p: -1 for p in range(1, 17)}
    best_p_le_12 = -1
    best_info_le_12: dict[str, Any] = {}
    best_overall = best_mono
    best_overall_info: dict[str, Any] = {}
    exact_24_count = int(np.sum(sc_mono_fwd == 24) + np.sum(sc_mono_inv == 24))
    n_configs = 2 * m

    for alpha_name, alpha in base_alphas.items():
        # Map STD index -> alpha index
        std_to_a = np.array([alpha.index(ch) for ch in STD_ALPHABET], dtype=np.int16)
        a_to_std = np.array([ord(ch) - 65 for ch in alpha], dtype=np.int16)
        c_a = std_to_a[c_std]
        p_crib_a = std_to_a[p_crib_std]

        # Order 1: sigma_on_PT -> CT = Sub_A(sigma(PT))
        # P'_i = std_to_a[board_maps[m, p_crib_std[i]]]
        p_prime_a = std_to_a[board_maps[:, p_crib_std]]  # (M, 24)
        c_crib_a = c_a[CRIB_POS][None, :]  # (1, 24)

        # Order 2: sigma_on_CT -> CT = sigma(Sub_A(PT)) -> C'_i = std_to_a[board_inv_maps[m, c_std[i]]]
        c_prime_a = std_to_a[board_inv_maps[:, c_std[CRIB_POS]]]  # (M, 24)

        for order_name, c_mat, p_mat in (
            ("sigma_on_PT", c_crib_a, p_prime_a),
            ("sigma_on_CT", c_prime_a, p_crib_a[None, :]),
        ):
            for mode in MODES:
                k_req = required_key(c_mat, p_mat, mode)  # (M, 24)
                for p in range(1, 17):
                    n_configs += m
                    res = CRIB_POS % p
                    scores = score_periodic_fixed_res(k_req, res, p)
                    mx = int(scores.max())
                    exact_24_count += int(np.sum(scores == 24))
                    if mx > best_by_p[p]:
                        best_by_p[p] = mx
                    if mx > best_overall or (p <= 12 and mx > best_p_le_12):
                        idx_b = int(np.argmax(scores))
                        info_cand: dict[str, Any] = {}
                        if return_details:
                            if order_name == "sigma_on_PT":
                                sc2, key, pt_prime_a = best_periodic_key_and_pt(
                                    c_a, p_prime_a[idx_b], CRIB_POS, p, mode
                                )
                                assert sc2 == mx
                                pt_std = board_inv_maps[idx_b, a_to_std[pt_prime_a]]
                                pt_str = decode_text(pt_std, STD_ALPHABET)
                            else:
                                c_inv_a = std_to_a[board_inv_maps[idx_b, c_std]]
                                sc2, key, pt_a = best_periodic_key_and_pt(
                                    c_inv_a, p_crib_a, CRIB_POS, p, mode
                                )
                                assert sc2 == mx
                                pt_str = decode_text(pt_a, alpha)
                            info_cand = {
                                "order": order_name,
                                "board_op": board_labels[idx_b],
                                "alphabet": alpha_name,
                                "mode": mode,
                                "p": p,
                                "score": mx,
                                "plaintext": pt_str,
                                **non_crib_metrics(pt_str),
                            }
                        if mx > best_overall:
                            best_overall = mx
                            if return_details:
                                best_overall_info = info_cand
                        if p <= 12 and mx > best_p_le_12:
                            best_p_le_12 = mx
                            if return_details:
                                best_info_le_12 = info_cand

    return {
        "unique_board_maps": m,
        "configs": n_configs,
        "best_mono_score": best_mono,
        "best_score": int(best_overall),
        "best_score_p_le_12": int(best_p_le_12),
        "best_p_le_12": best_info_le_12,
        "best_overall": best_overall_info,
        "best_by_p": {str(p): int(v) for p, v in best_by_p.items()},
        "exact_24_count": int(exact_24_count),
    }


# =============================================================================
# Planted Synthetic Positive Tests (100% Detection & Recovery Asserts)
# =============================================================================

SYNTH_PT = (
    "ITWASTOTALLYINVISIBLE"  # 0..20 (21)
    "EASTNORTHEAST"          # 21..33 (13)
    "HOWSTHATPOSSIBLETHEYUSEDTHEEA"  # 34..62 (29)
    "BERLINCLOCK"            # 63..73 (11)
    "RTHSMAGNETICFIELDXTHEIN"  # 74..96 (23)
)
assert len(SYNTH_PT) == 97
assert SYNTH_PT[21:34] == "EASTNORTHEAST"
assert SYNTH_PT[63:74] == "BERLINCLOCK"


def run_synthetic_positive_tests(
    t_maps: np.ndarray,
    t_meta: list[dict[str, Any]],
    board_maps: np.ndarray,
    board_inv_maps: np.ndarray,
    board_labels: list[str],
) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. D1.1: Future PT-Autokey (k=7, KRY, vig) & (k=14 cross-crib, STD, beau) & Future CT-Autokey (k=11, KRY, var)
    p_kry = encode_text(SYNTH_PT, KRYPTOS_ALPHABET)
    seed7 = encode_text("PALIMPS", KRYPTOS_ALPHABET)
    ct_d1_1a = decode_text(future_pt_autokey_encrypt(p_kry, seed7, "vig"), KRYPTOS_ALPHABET)
    res_1a = run_d1_1(ct_d1_1a, return_details=True)
    assert res_1a["best_score"] == 24 and res_1a["best"]["plaintext"] == SYNTH_PT, f"D1.1a failed: {res_1a}"

    p_std = encode_text(SYNTH_PT, STD_ALPHABET)
    seed14 = encode_text("ABSCISSABERLIN", STD_ALPHABET)
    ct_d1_1b = decode_text(future_pt_autokey_encrypt(p_std, seed14, "beau"), STD_ALPHABET)
    res_1b = run_d1_1(ct_d1_1b, return_details=True)
    assert res_1b["best_score"] == 24, f"D1.1b (k=14) failed: {res_1b}"

    seed11 = encode_text("SHADOWFORCES"[:11], KRYPTOS_ALPHABET)
    ct_d1_1c = decode_text(future_ct_autokey_encrypt(p_kry, seed11, "var"), KRYPTOS_ALPHABET)
    res_1c = run_d1_1(ct_d1_1c, return_details=True)
    assert res_1c["best_score"] == 24, f"D1.1c (Future CT) failed: {res_1c}"
    results["D1_1"] = {
        "passed": True,
        "cases": [
            {"name": "future_pt_k7_KRY_vig", "score": res_1a["best_score"], "full_pt_recovered": res_1a["best"]["plaintext"] == SYNTH_PT},
            {"name": "future_pt_k14_STD_beau", "score": res_1b["best_score"]},
            {"name": "future_ct_k11_KRY_var", "score": res_1c["best_score"]},
        ],
    }

    # 2. D1.2: 2-stage Coltrans x Future PT/CT-Autokey (Order A & Order B)
    # Pick a w=5 perm (index 300 in t_maps)
    idx_t1 = 300
    t_fwd = t_maps[idx_t1]
    t_inv = np.empty(N, dtype=np.int32)
    t_inv[t_fwd] = np.arange(N, dtype=np.int32)
    # Order A: CT = T(FuturePT_AK(PT)) -> undo T via X = CT[t_inv] -> so CT = AK[t_fwd]
    ak_out = future_pt_autokey_encrypt(p_kry, encode_text("KRYPT", KRYPTOS_ALPHABET), "vig")
    ct_d1_2a = decode_text(ak_out[t_fwd], KRYPTOS_ALPHABET)
    res_2a = run_d1_2(ct_d1_2a, t_maps, t_meta, return_details=True)
    assert res_2a["best_score"] == 24 and res_2a["best"]["plaintext"] == SYNTH_PT, f"D1.2a failed: {res_2a}"

    # Order B: CT = FuturePT_AK(T(PT)) -> undo AK first, then PT = Y[t_fwd] -> so T(PT) = PT[t_inv]
    # Use w=6 with k=5 (coprime so all 5 residue classes are constrained by cribs -> unique 97-char recovery)
    idx_t2 = 1200  # w=6
    t_fwd2 = t_maps[idx_t2]
    t_inv2 = np.empty(N, dtype=np.int32)
    t_inv2[t_fwd2] = np.arange(N, dtype=np.int32)
    ct_d1_2b = decode_text(
        future_pt_autokey_encrypt(p_std[t_inv2], encode_text("CLOCK", STD_ALPHABET), "beau"),
        STD_ALPHABET,
    )
    res_2b = run_d1_2(ct_d1_2b, t_maps, t_meta, return_details=True)
    assert res_2b["best_score"] == 24 and res_2b["best"]["plaintext"] == SYNTH_PT, f"D1.2b failed: {res_2b}"

    # Order B Future CT-Autokey
    ct_d1_2c = decode_text(
        future_ct_autokey_encrypt(p_kry[t_inv2], encode_text("SANBORN"[:6], KRYPTOS_ALPHABET), "var"),
        KRYPTOS_ALPHABET,
    )
    res_2c = run_d1_2(ct_d1_2c, t_maps, t_meta, return_details=True)
    assert res_2c["best_score"] == 24, f"D1.2c failed: {res_2c}"
    results["D1_2"] = {
        "passed": True,
        "cases": [
            {"name": "orderA_w5_future_pt_k5", "score": res_2a["best_score"], "full_pt_recovered": res_2a["best"]["plaintext"] == SYNTH_PT},
            {"name": "orderB_w6_future_pt_k6", "score": res_2b["best_score"], "full_pt_recovered": res_2b["best"]["plaintext"] == SYNTH_PT},
            {"name": "orderB_w6_future_ct_k6", "score": res_2c["best_score"]},
        ],
    }

    # 3. D1.3: Adjacent-pair accumulation (const & periodic p=7)
    ct_d1_3a = decode_text(adj_pair_encrypt(p_kry, np.array([11], dtype=np.int16), 5, 1, "vig"), KRYPTOS_ALPHABET)
    res_3a = run_d1_3(ct_d1_3a, return_details=True)
    assert res_3a["best_score"] == 24 and res_3a["best"]["plaintext"] == SYNTH_PT, f"D1.3a failed: {res_3a}"

    key7 = encode_text("KRYPTOS", STD_ALPHABET)
    ct_d1_3b = decode_text(adj_pair_encrypt(p_std, key7, 17, 1, "vig"), STD_ALPHABET)
    res_3b = run_d1_3(ct_d1_3b, return_details=True)
    assert res_3b["best_score"] == 24 and res_3b["best"]["plaintext"] == SYNTH_PT, f"D1.3b failed: {res_3b}"
    results["D1_3"] = {
        "passed": True,
        "cases": [
            {"name": "adj_const_KRY_vig", "score": res_3a["best_score"], "full_pt_recovered": res_3a["best"]["plaintext"] == SYNTH_PT},
            {"name": "adj_p7_STD_vig", "score": res_3b["best_score"], "full_pt_recovered": res_3b["best"]["plaintext"] == SYNTH_PT},
        ],
    }

    # 4. D2.1a: 1D QWERTY periodic & Heterogeneous Quagmire IV (STD <-> QWERTZ)
    qwerty = ALPHABETS_1D_KB["QWERTY_ROW"]
    qwertz = ALPHABETS_1D_KB["QWERTZ_ROW"]
    p_qw = encode_text(SYNTH_PT, qwerty)
    k8 = encode_text("ABSCISSA", qwerty)
    ct_d2_1a1 = decode_text(encrypt_val(p_qw, k8[np.arange(N) % 8], "vig"), qwerty)
    res_4a = run_d2_1a(ct_d2_1a1, return_details=True)
    assert res_4a["best_by_p"]["8"] == 24 and res_4a["best_info_by_p"]["8"]["plaintext"] == SYNTH_PT

    k9 = encode_text("BERLINWAY", STD_ALPHABET)
    ct_d2_1a2 = decode_text(encrypt_val(p_std, k9[np.arange(N) % 9], "beau"), qwertz)
    res_4b = run_d2_1a(ct_d2_1a2, return_details=True)
    assert res_4b["best_by_p"]["9"] == 24
    results["D2_1a"] = {
        "passed": True,
        "cases": [
            {"name": "qwerty_row_p8_vig", "score": res_4a["best_by_p"]["8"], "full_pt_recovered": res_4a["best_info_by_p"]["8"]["plaintext"] == SYNTH_PT},
            {"name": "hetero_STD_QWERTZ_p9_beau", "score": res_4b["best_by_p"]["9"]},
        ],
    }

    # 5. D2.1b: 1D QWERTY/QWERTZ Past & Future Autokey
    qw_col = ALPHABETS_1D_KB["QWERTY_COL"]
    p_qwc = encode_text(SYNTH_PT, qw_col)
    ct_d2_1b1 = decode_text(past_pt_autokey_encrypt(p_qwc, encode_text("KRYPTO", qw_col), "vig"), qw_col)
    res_5a = run_d2_1b(ct_d2_1b1, return_details=True)
    assert res_5a["best_score"] == 24 and res_5a["best"]["plaintext"] == SYNTH_PT

    p_qz = encode_text(SYNTH_PT, qwertz)
    ct_d2_1b2 = decode_text(future_pt_autokey_encrypt(p_qz, encode_text("ZEITUHREN", qwertz), "var"), qwertz)
    res_5b = run_d2_1b(ct_d2_1b2, return_details=True)
    assert res_5b["best_score"] == 24 and res_5b["best"]["plaintext"] == SYNTH_PT
    results["D2_1b"] = {
        "passed": True,
        "cases": [
            {"name": "qwerty_col_past_pt_L6_vig", "score": res_5a["best_score"], "full_pt_recovered": res_5a["best"]["plaintext"] == SYNTH_PT},
            {"name": "qwertz_row_future_pt_L9_var", "score": res_5b["best_score"], "full_pt_recovered": res_5b["best"]["plaintext"] == SYNTH_PT},
        ],
    }

    # 6. D2.1c: Columnar trans x QWERTZ periodic (Order A & Order B)
    k7_qz = encode_text("KRYPTOS", qwertz)
    sub_qz = encrypt_val(p_qz, k7_qz[np.arange(N) % 7], "vig")
    ct_d2_1c1 = decode_text(sub_qz[t_fwd], qwertz)
    res_6a = run_d2_1c(ct_d2_1c1, t_maps, t_meta, return_details=True)
    assert res_6a["best_score"] == 24 and res_6a["best"]["plaintext"] == SYNTH_PT

    ct_d2_1c2 = decode_text(encrypt_val(p_qz[t_inv2], k7_qz[np.arange(N) % 7], "beau"), qwertz)
    res_6b = run_d2_1c(ct_d2_1c2, t_maps, t_meta, return_details=True)
    assert res_6b["best_score"] == 24 and res_6b["best"]["plaintext"] == SYNTH_PT
    results["D2_1c"] = {
        "passed": True,
        "cases": [
            {"name": "orderA_w5_qwertz_p7_vig", "score": res_6a["best_score"], "full_pt_recovered": res_6a["best"]["plaintext"] == SYNTH_PT},
            {"name": "orderB_w6_qwertz_p7_beau", "score": res_6b["best_score"], "full_pt_recovered": res_6b["best"]["plaintext"] == SYNTH_PT},
        ],
    }

    # 7. D2.2: 2D QWERTY/QWERTZ board ops + periodic substitution
    # Case A: QWERTY LR-mirror + row shift (3,5,2) on PT + KRY p=7 vig
    target_lbl_a = "QWERTY_lrmir_shift(3,5,2)"
    idx_a = board_labels.index(target_lbl_a)
    std_to_kry = np.array([KRYPTOS_ALPHABET.index(ch) for ch in STD_ALPHABET], dtype=np.int16)
    p_after_board = std_to_kry[board_maps[idx_a, p_std]]
    k7_kry = encode_text("PALIMPS", KRYPTOS_ALPHABET)
    ct_d2_2a = decode_text(encrypt_val(p_after_board, k7_kry[np.arange(N) % 7], "vig"), KRYPTOS_ALPHABET)
    res_7a = run_d2_2(ct_d2_2a, board_maps, board_inv_maps, board_labels, return_details=True)
    assert res_7a["best_by_p"]["7"] == 24 and res_7a["best_p_le_12"]["plaintext"] == SYNTH_PT

    # Case B: STD p=6 beau + QWERTZ 2D top-bottom flip on CT
    target_lbl_b = "QWERTZ_norm_tbflip2d_off1"
    idx_b = board_labels.index(target_lbl_b)
    k6_std = encode_text("BERLIN", STD_ALPHABET)
    ct_before_board = encrypt_val(p_std, k6_std[np.arange(N) % 6], "beau")
    ct_d2_2b = decode_text(board_maps[idx_b, ct_before_board], STD_ALPHABET)
    res_7b = run_d2_2(ct_d2_2b, board_maps, board_inv_maps, board_labels, return_details=True)
    assert res_7b["best_by_p"]["6"] == 24 and res_7b["best_p_le_12"]["plaintext"] == SYNTH_PT
    results["D2_2"] = {
        "passed": True,
        "cases": [
            {"name": "QWERTY_lrmir_shift352_onPT_KRY_p7_vig", "score": res_7a["best_by_p"]["7"], "full_pt_recovered": res_7a["best_p_le_12"]["plaintext"] == SYNTH_PT},
            {"name": "QWERTZ_tbflip2d_onCT_STD_p6_beau", "score": res_7b["best_by_p"]["6"], "full_pt_recovered": res_7b["best_p_le_12"]["plaintext"] == SYNTH_PT},
        ],
    }

    return results


# =============================================================================
# 200-Shuffle Negative Control Summary
# =============================================================================

def summarize_null(k4_val: int, null_vals: list[int]) -> dict[str, Any]:
    arr = np.array(null_vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    p_ge = float(np.mean(arr >= k4_val))
    z = (k4_val - mean) / std if std > 1e-12 else 0.0
    return {
        "k4": int(k4_val),
        "null_n": len(null_vals),
        "null_mean": round(mean, 3),
        "null_std": round(std, 3),
        "null_min": int(arr.min()),
        "null_max": int(arr.max()),
        "z_score": round(z, 3),
        "p_value_ge": round(p_ge, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment D: Future-Reference Autokey & QWERTY/QWERTZ Keyboard Ciphers ===")

    # Precompute tables
    t_maps, t_meta = build_columnar_transpositions(max_w=6)
    board_maps, board_labels = build_2d_keyboard_maps()
    board_inv_maps = np.empty_like(board_maps)
    for i in range(board_maps.shape[0]):
        board_inv_maps[i, board_maps[i]] = np.arange(26, dtype=np.int16)
    print(f"Precomputed {t_maps.shape[0]} columnar transpositions (w=2..6) and {board_maps.shape[0]} unique 2D keyboard maps.")

    # 1. Synthetic Positive Tests
    t_syn = time.perf_counter()
    syn_results = run_synthetic_positive_tests(t_maps, t_meta, board_maps, board_inv_maps, board_labels)
    print(f"[PASS] All synthetic positive tests passed (100% 24/24 detection & recovery) in {time.perf_counter() - t_syn:.2f}s.")

    # 2. Run on K4
    t_k4 = time.perf_counter()
    k4_res = {
        "D1_1": run_d1_1(K4_CIPHERTEXT, return_details=True),
        "D1_2": run_d1_2(K4_CIPHERTEXT, t_maps, t_meta, return_details=True),
        "D1_3": run_d1_3(K4_CIPHERTEXT, return_details=True),
        "D2_1a": run_d2_1a(K4_CIPHERTEXT, return_details=True),
        "D2_1b": run_d2_1b(K4_CIPHERTEXT, return_details=True),
        "D2_1c": run_d2_1c(K4_CIPHERTEXT, t_maps, t_meta, return_details=True),
        "D2_2": run_d2_2(K4_CIPHERTEXT, board_maps, board_inv_maps, board_labels, return_details=True),
    }
    k4_elapsed = time.perf_counter() - t_k4
    print(f"K4 full scan completed in {k4_elapsed:.2f}s:")
    for part, r in k4_res.items():
        extra = f" (p<=12: {r['best_score_p_le_12']})" if "best_score_p_le_12" in r else ""
        print(f"  {part:6s}: configs={r['configs']:>8,d}  best={r['best_score']:2d}/24{extra}  exact24={r['exact_24_count']}")

    # 3. 200-Shuffle Negative Control
    n_shuffles = 200
    rng = np.random.default_rng(20261206)
    k4_chars = np.array(list(K4_CIPHERTEXT))

    null_scores: dict[str, list[int]] = {
        "D1_1": [],
        "D1_2": [],
        "D1_3": [],
        "D2_1a_all": [],
        "D2_1a_p_le_12": [],
        "D2_1b": [],
        "D2_1c": [],
        "D2_2_all": [],
        "D2_2_p_le_12": [],
        "D2_2_mono": [],
    }
    t_null = time.perf_counter()
    for s in range(n_shuffles):
        shuf_ct = "".join(rng.permutation(k4_chars))
        null_scores["D1_1"].append(run_d1_1(shuf_ct, return_details=False)["best_score"])
        null_scores["D1_2"].append(run_d1_2(shuf_ct, t_maps, t_meta, return_details=False)["best_score"])
        null_scores["D1_3"].append(run_d1_3(shuf_ct, return_details=False)["best_score"])
        r21a = run_d2_1a(shuf_ct, return_details=False)
        null_scores["D2_1a_all"].append(r21a["best_score"])
        null_scores["D2_1a_p_le_12"].append(r21a["best_score_p_le_12"])
        null_scores["D2_1b"].append(run_d2_1b(shuf_ct, return_details=False)["best_score"])
        null_scores["D2_1c"].append(run_d2_1c(shuf_ct, t_maps, t_meta, return_details=False)["best_score"])
        r22 = run_d2_2(shuf_ct, board_maps, board_inv_maps, board_labels, return_details=False)
        null_scores["D2_2_all"].append(r22["best_score"])
        null_scores["D2_2_p_le_12"].append(r22["best_score_p_le_12"])
        null_scores["D2_2_mono"].append(r22["best_mono_score"])
        if (s + 1) % 50 == 0:
            print(f"  Shuffle control progress: {s + 1}/{n_shuffles} ({time.perf_counter() - t_null:.1f}s)", flush=True)

    null_summary = {
        "D1_1": summarize_null(k4_res["D1_1"]["best_score"], null_scores["D1_1"]),
        "D1_2": summarize_null(k4_res["D1_2"]["best_score"], null_scores["D1_2"]),
        "D1_3": summarize_null(k4_res["D1_3"]["best_score"], null_scores["D1_3"]),
        "D2_1a_all": summarize_null(k4_res["D2_1a"]["best_score"], null_scores["D2_1a_all"]),
        "D2_1a_p_le_12": summarize_null(k4_res["D2_1a"]["best_score_p_le_12"], null_scores["D2_1a_p_le_12"]),
        "D2_1b": summarize_null(k4_res["D2_1b"]["best_score"], null_scores["D2_1b"]),
        "D2_1c": summarize_null(k4_res["D2_1c"]["best_score"], null_scores["D2_1c"]),
        "D2_2_all": summarize_null(k4_res["D2_2"]["best_score"], null_scores["D2_2_all"]),
        "D2_2_p_le_12": summarize_null(k4_res["D2_2"]["best_score_p_le_12"], null_scores["D2_2_p_le_12"]),
        "D2_2_mono": summarize_null(k4_res["D2_2"]["best_mono_score"], null_scores["D2_2_mono"]),
    }

    total_elapsed = time.perf_counter() - t0
    total_configs = sum(r["configs"] for r in k4_res.values())
    print("\n=== 200-Shuffle Negative Control Comparison ===")
    for k, st in null_summary.items():
        print(
            f"  {k:14s}: K4={st['k4']:2d}/24  null={st['null_mean']:.2f}+/-{st['null_std']:.2f} "
            f"[{st['null_min']},{st['null_max']}]  z={st['z_score']:+.2f}  p={st['p_value_ge']:.4f}"
        )
    print(f"\nTotal configurations evaluated on K4: {total_configs:,d}")
    print(f"Total runtime (including synthetic tests + 200 shuffles): {total_elapsed:.2f}s")

    out_path = Path(__file__).resolve().parent / "exp_d_results.json"
    payload = {
        "experiment": "exp_d_future_ak_qwerty",
        "total_configs_k4": total_configs,
        "elapsed_seconds": round(total_elapsed, 2),
        "k4_scan_seconds": round(k4_elapsed, 3),
        "n_shuffles": n_shuffles,
        "synthetic_positive_tests": syn_results,
        "k4_results": k4_res,
        "shuffle_control_200": null_summary,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
