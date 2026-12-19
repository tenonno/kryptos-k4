"""Experiment A: Folding & Mirror-Pair Cipher verification against Kryptos K4.

Tests the striking mirror-symmetry coincidence at M = 96 (j = 96 - i):
  EASTNORTHEAST[2..12] (indices 23..33: "STNORTHEAST", 11 chars)
  maps 1-to-1 onto
  BERLINCLOCK[0..10]   (indices 63..73: "BERLINCLOCK", 11 chars)
  since 23 + 73 = 96, ..., 33 + 63 = 96.

Three parts:
  Part A1: Mirror-pair (P_i, P_{96-i}), general symmetry axis j = (M - i) mod 97,
           and parallel fold j = (i + D) mod 97:
    - A1.1: Exact algebraic solver for 2x2 invertible affine cipher mod 26
            (GF(2) x GF(13) + CRT) over STD & KRYPTOS for all M=0..96 and D=1..96
            with >= 4 known pairs, plus exact max-partial-match via triples.
    - A1.2: Feistel-type folding C_L = op1(P_L, P_R, k_L), C_R = op2(P_R, C_L, k_R)
            (all 16 invertible sign patterns covering all 9 Vig/Beau/Var combos,
            both directions, STD/KRYPTOS, constant & periodic keys p=1..12).
    - A1.3: Tableau self-folding (one half as key for the other half, PT-key or
            CT-key, Vig/Beau/Var + optional constant shift, plus periodic sub
            p=1..12 on the key half) over M=96 and all valid M, D.
  Part A2: Mirror-pair invertible mixing (12 maps: add/sub/swap/unimodular)
           before or after periodic key p=1..12 x 6 modes (STD/KRY x Vig/Beau/Var).
  Part A3: Multi-fold accordion folding (k = 2..8 zig-zag layers) x periodic sub p=1..16:
    - A3.1: Vertical piercing transposition (all layouts, col/layer read orders,
            fwd/inv, Trans-Sub & Sub-Trans).
    - A3.2: Stacked layer addition (10 invertible column-stack ops x unfold/pierce
            x Key-then-StackAdd & StackAdd-then-Key).

Includes:
  - Planted synthetic positive tests (assert 100% recovery) for every sub-part.
  - 200-trial shuffled-ciphertext negative control with empirical p-values.
  - Non-crib IoC and English bigram log-likelihood evaluation for best K4 candidates.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
)
from k4.stats import ENGLISH_FREQ, index_of_coincidence  # noqa: E402

N = len(K4_CIPHERTEXT)
assert N == 97

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vig", "beau", "var")
CRIB_POSITIONS = sorted(CRIB_CHARS.keys())  # 24 positions
NON_CRIB_POSITIONS = [i for i in range(N) if i not in CRIB_CHARS]
assert len(CRIB_POSITIONS) == 24 and len(NON_CRIB_POSITIONS) == 73

# ---------------------------------------------------------------------------
# English Bigram Scoring (standard corpus log-probabilities)
# ---------------------------------------------------------------------------

# Top English bigrams with approximate relative frequencies (%) from Norvig / Lewand
_TOP_BIGRAMS: dict[str, float] = {
    "TH": 3.56, "HE": 3.07, "IN": 2.43, "ER": 2.05, "AN": 1.99, "RE": 1.85,
    "ON": 1.76, "AT": 1.49, "EN": 1.45, "ND": 1.35, "TI": 1.34, "ES": 1.34,
    "OR": 1.28, "TE": 1.20, "OF": 1.17, "ED": 1.17, "IS": 1.13, "IT": 1.12,
    "AL": 1.09, "AR": 1.07, "ST": 1.05, "TO": 1.04, "NT": 1.04, "NG": 0.95,
    "SE": 0.93, "HA": 0.93, "AS": 0.87, "OU": 0.87, "IO": 0.83, "LE": 0.83,
    "VE": 0.83, "CO": 0.79, "ME": 0.79, "DE": 0.76, "HI": 0.76, "RI": 0.73,
    "RO": 0.73, "IC": 0.70, "NE": 0.69, "EA": 0.69, "RA": 0.69, "CE": 0.65,
    "LI": 0.62, "CH": 0.60, "LL": 0.58, "BE": 0.58, "MA": 0.57, "SI": 0.55,
    "OM": 0.55, "UR": 0.54, "CA": 0.54, "EL": 0.53, "TA": 0.53, "LA": 0.53,
    "NS": 0.51, "DI": 0.49, "FO": 0.49, "HO": 0.49, "PE": 0.48, "EC": 0.48,
    "PR": 0.47, "NO": 0.47, "CT": 0.46, "US": 0.45, "AC": 0.45, "OT": 0.44,
    "IL": 0.43, "TR": 0.43, "LY": 0.43, "NC": 0.42, "ET": 0.41, "UT": 0.41,
    "SS": 0.41, "SO": 0.40, "RS": 0.40, "UN": 0.40, "LO": 0.39, "WA": 0.39,
    "GE": 0.39, "IE": 0.39, "WH": 0.38, "EE": 0.38, "WI": 0.37, "EM": 0.37,
    "AD": 0.37, "OL": 0.37, "RT": 0.36, "PO": 0.36, "WE": 0.36, "NA": 0.35,
    "UL": 0.35, "NI": 0.34, "TS": 0.34, "MO": 0.33, "OW": 0.33, "PA": 0.32,
    "IM": 0.32, "MI": 0.32, "AI": 0.32, "SH": 0.32, "IR": 0.32, "SU": 0.31,
    "ID": 0.30, "OS": 0.29, "IV": 0.29, "IA": 0.29, "AM": 0.28, "FI": 0.28,
    "CI": 0.28, "VI": 0.27, "PL": 0.26, "IG": 0.26, "TU": 0.26, "EV": 0.26,
    "LD": 0.25, "RY": 0.25, "MP": 0.24, "FE": 0.24, "BL": 0.23, "AB": 0.23,
    "GH": 0.23, "TY": 0.23, "OP": 0.22, "WO": 0.22, "SA": 0.22, "AY": 0.22,
    "EX": 0.21, "KE": 0.21, "FR": 0.21, "OO": 0.21, "AV": 0.21, "AG": 0.20,
    "IF": 0.20, "AP": 0.20, "GR": 0.20, "OD": 0.20, "BO": 0.20, "SP": 0.19,
    "RD": 0.19, "DO": 0.19, "UC": 0.19, "BU": 0.19, "EI": 0.18, "OV": 0.18,
    "BY": 0.18, "RM": 0.18, "EP": 0.17, "TT": 0.17, "OC": 0.17, "FA": 0.17,
    "EF": 0.16, "CU": 0.16, "RN": 0.16, "SC": 0.16, "GI": 0.15, "DA": 0.15,
    "YO": 0.15, "CR": 0.15, "CL": 0.15, "DU": 0.15, "GA": 0.15, "QU": 0.15,
    "UE": 0.15, "FF": 0.15, "BA": 0.15, "EY": 0.14, "LS": 0.14, "VA": 0.14,
    "UM": 0.14, "PP": 0.14, "UA": 0.14, "UP": 0.14, "LU": 0.14, "GO": 0.13,
    "HT": 0.13, "RU": 0.13, "UG": 0.13, "DS": 0.13, "LT": 0.13, "PI": 0.13,
    "RC": 0.13, "RR": 0.13, "EG": 0.12, "AU": 0.12, "CK": 0.12, "EW": 0.12,
    "MU": 0.12, "BR": 0.12, "BI": 0.11, "PT": 0.11, "AK": 0.11, "PU": 0.11,
    "UI": 0.11, "RG": 0.11, "IB": 0.11, "TL": 0.11, "NY": 0.11, "KI": 0.10,
    "RK": 0.10, "YS": 0.10, "OB": 0.10, "MM": 0.10, "FU": 0.10, "PH": 0.10,
    "OG": 0.10, "MS": 0.10, "YE": 0.10, "UD": 0.10, "MB": 0.10, "IP": 0.09,
    "UB": 0.09, "TW": 0.09, "DR": 0.09, "NM": 0.09, "GL": 0.09, "FL": 0.09,
    "WN": 0.09, "GU": 0.09, "NK": 0.08, "SK": 0.08, "LP": 0.08, "OK": 0.08,
    "RF": 0.08, "SW": 0.08, "AW": 0.08, "SL": 0.08, "RV": 0.08, "EQ": 0.08,
}


def _build_bigram_logp() -> dict[str, float]:
    table: dict[str, float] = {}
    # Fallback to monogram product scaled down for unseen bigrams
    raw: dict[str, float] = {}
    for a in STD_ALPHABET:
        for b in STD_ALPHABET:
            bg = a + b
            if bg in _TOP_BIGRAMS:
                raw[bg] = _TOP_BIGRAMS[bg] / 100.0
            else:
                # Smoothed monogram fallback
                raw[bg] = max(1e-5, 0.25 * (ENGLISH_FREQ[a] / 100.0) * (ENGLISH_FREQ[b] / 100.0))
    total = sum(raw.values())
    for bg, val in raw.items():
        table[bg] = math.log(val / total)
    return table


BIGRAM_LOGP: dict[str, float] = _build_bigram_logp()


def english_bigram_score(text: str) -> float:
    """Average log-probability per bigram (English ~ -4.9, random ~ -6.7)."""
    clean = [ch for ch in text.upper() if ch in STD_ALPHABET]
    if len(clean) < 2:
        return -10.0
    total = sum(BIGRAM_LOGP[clean[i] + clean[i + 1]] for i in range(len(clean) - 1))
    return total / (len(clean) - 1)


def non_crib_metrics(candidate: str) -> dict[str, float]:
    """Compute IoC and English bigram score on the 73 non-crib characters."""
    non_crib_str = "".join(candidate[i] for i in NON_CRIB_POSITIONS)
    # Also compute bigram score only over adjacent pairs inside non-crib runs
    bg_vals = []
    for i in range(N - 1):
        if i not in CRIB_CHARS and (i + 1) not in CRIB_CHARS:
            bg_vals.append(BIGRAM_LOGP[candidate[i] + candidate[i + 1]])
    return {
        "full_ioc": round(index_of_coincidence(candidate), 5),
        "non_crib_ioc": round(index_of_coincidence(non_crib_str), 5),
        "full_bigram": round(english_bigram_score(candidate), 4),
        "non_crib_bigram": round(sum(bg_vals) / len(bg_vals), 4) if bg_vals else -10.0,
    }


def text_to_arr(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text.upper()], dtype=np.int16)


def arr_to_text(arr: np.ndarray | list[int], alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


def sub_encrypt_val(p: int, k: int, mode: str) -> int:
    if mode == "vig":
        return (p + k) % 26
    if mode == "beau":
        return (k - p) % 26
    if mode == "var":
        return (p - k) % 26
    raise ValueError(mode)


def sub_decrypt_val(c: int, k: int, mode: str) -> int:
    if mode == "vig":
        return (c - k) % 26
    if mode == "beau":
        return (k - c) % 26
    if mode == "var":
        return (c + k) % 26
    raise ValueError(mode)


def sub_recover_key_val(c: int, p: int, mode: str) -> int:
    if mode == "vig":
        return (c - p) % 26
    if mode == "beau":
        return (c + p) % 26
    if mode == "var":
        return (p - c) % 26
    raise ValueError(mode)


def sub_recover_key_arr(c: np.ndarray, p: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c - p) % 26
    if mode == "beau":
        return (c + p) % 26
    if mode == "var":
        return (p - c) % 26
    raise ValueError(mode)


def sub_encrypt_arr(p: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    per = len(key)
    k_stream = key[np.arange(len(p)) % per]
    if mode == "vig":
        return (p + k_stream) % 26
    if mode == "beau":
        return (k_stream - p) % 26
    if mode == "var":
        return (p - k_stream) % 26
    raise ValueError(mode)


def sub_decrypt_arr(c: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    per = len(key)
    k_stream = key[np.arange(len(c)) % per]
    if mode == "vig":
        return (c - k_stream) % 26
    if mode == "beau":
        return (k_stream - c) % 26
    if mode == "var":
        return (c + k_stream) % 26
    raise ValueError(mode)


def best_periodic_key_fit(positions: list[int], key_vals: list[int], period: int) -> tuple[int, list[int]]:
    """Given (position, required_key_val) constraints, return (max_matches, key_array)."""
    buckets: list[list[int]] = [[] for _ in range(period)]
    for pos, kv in zip(positions, key_vals):
        buckets[pos % period].append(int(kv) % 26)
    matches = 0
    key = [0] * period
    for r in range(period):
        if buckets[r]:
            val, cnt = Counter(buckets[r]).most_common(1)[0]
            matches += cnt
            key[r] = val
    return matches, key


# ---------------------------------------------------------------------------
# Modular Linear Algebra over Z_26 (GF(2) x GF(13) + CRT)
# ---------------------------------------------------------------------------

INV_MOD_13 = {x: pow(x, -1, 13) for x in range(1, 13)}
INV_MOD_26 = {x: pow(x, -1, 26) for x in range(1, 26) if math.gcd(x, 26) == 1}
# CRT: x = r2 (mod 2), x = r13 (mod 13) -> x = (13 * r2 + 14 * r13) mod 26
CRT_TABLE = [[(13 * r2 + 14 * r13) % 26 for r13 in range(13)] for r2 in range(2)]


def solve_linear_mod_p(X: np.ndarray, y: np.ndarray, p: int) -> list[tuple[int, int, int]]:
    """Solve X @ v = y (mod p) where X is (K, 3) and y is (K,).

    Returns all solutions v = (a, b, c) in GF(p)^3.
    For p=2, brute-force all 8 vectors (trivial & exact).
    For p=13, Gaussian elimination + back-substitution over GF(13).
    """
    if p == 2:
        X2 = X % 2
        y2 = y % 2
        sols = []
        for v0 in (0, 1):
            for v1 in (0, 1):
                for v2 in (0, 1):
                    pred = (X2[:, 0] * v0 + X2[:, 1] * v1 + X2[:, 2] * v2) % 2
                    if np.all(pred == y2):
                        sols.append((v0, v1, v2))
        return sols

    # Gaussian elimination over GF(13)
    K = X.shape[0]
    aug = np.zeros((K, 4), dtype=np.int16)
    aug[:, :3] = X % p
    aug[:, 3] = y % p

    pivot_cols: list[int] = []
    row = 0
    for col in range(3):
        piv = -1
        for r in range(row, K):
            if aug[r, col] % p != 0:
                piv = r
                break
        if piv == -1:
            continue
        if piv != row:
            aug[[row, piv]] = aug[[piv, row]]
        inv = INV_MOD_13[int(aug[row, col] % p)]
        aug[row] = (aug[row] * inv) % p
        for r in range(K):
            if r != row and aug[r, col] != 0:
                factor = aug[r, col]
                aug[r] = (aug[r] - factor * aug[row]) % p
        pivot_cols.append(col)
        row += 1

    # Check consistency
    for r in range(row, K):
        if aug[r, 3] % p != 0:
            return []

    free_cols = [c for c in range(3) if c not in pivot_cols]
    sols = []
    for free_vals in itertools.product(range(p), repeat=len(free_cols)):
        v = [0, 0, 0]
        for c, fv in zip(free_cols, free_vals):
            v[c] = fv
        for r_idx, pcol in enumerate(pivot_cols):
            val = int(aug[r_idx, 3])
            for fc in free_cols:
                val = (val - int(aug[r_idx, fc]) * v[fc]) % p
            v[pcol] = val % p
        sols.append((v[0], v[1], v[2]))
    return sols


def solve_2x2_affine_exact(
    p_pairs: np.ndarray, c_pairs: np.ndarray
) -> list[tuple[tuple[int, int, int, int], tuple[int, int]]]:
    """Exact algebraic solver for (C_i, C_j)^T = A (P_i, P_j)^T + b (mod 26)
    with A in GL_2(Z_26). Returns all valid ((a11, a12, a21, a22), (b1, b2)).
    """
    K = p_pairs.shape[0]
    X = np.ones((K, 3), dtype=np.int16)
    X[:, 0] = p_pairs[:, 0]
    X[:, 1] = p_pairs[:, 1]

    r1_mod2 = solve_linear_mod_p(X, c_pairs[:, 0], 2)
    if not r1_mod2:
        return []
    r2_mod2 = solve_linear_mod_p(X, c_pairs[:, 1], 2)
    if not r2_mod2:
        return []
    # Filter invertible mod 2
    pairs_mod2 = [
        (u, v) for u in r1_mod2 for v in r2_mod2
        if (u[0] * v[1] - u[1] * v[0]) % 2 == 1
    ]
    if not pairs_mod2:
        return []

    r1_mod13 = solve_linear_mod_p(X, c_pairs[:, 0], 13)
    if not r1_mod13:
        return []
    r2_mod13 = solve_linear_mod_p(X, c_pairs[:, 1], 13)
    if not r2_mod13:
        return []
    pairs_mod13 = [
        (u, v) for u in r1_mod13 for v in r2_mod13
        if (u[0] * v[1] - u[1] * v[0]) % 13 != 0
    ]
    if not pairs_mod13:
        return []

    solutions = []
    for (u2, v2) in pairs_mod2:
        for (u13, v13) in pairs_mod13:
            a11 = CRT_TABLE[u2[0]][u13[0]]
            a12 = CRT_TABLE[u2[1]][u13[1]]
            b1 = CRT_TABLE[u2[2]][u13[2]]
            a21 = CRT_TABLE[v2[0]][v13[0]]
            a22 = CRT_TABLE[v2[1]][v13[1]]
            b2 = CRT_TABLE[v2[2]][v13[2]]
            solutions.append(((a11, a12, a21, a22), (b1, b2)))
    return solutions


def invert_3x3_mod26(M: np.ndarray) -> np.ndarray | None:
    """Invert a 3x3 integer matrix mod 26 if invertible, else return None."""
    a, b, c = int(M[0, 0]), int(M[0, 1]), int(M[0, 2])
    d, e, f = int(M[1, 0]), int(M[1, 1]), int(M[1, 2])
    g, h, i = int(M[2, 0]), int(M[2, 1]), int(M[2, 2])
    det = (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)) % 26
    if det not in INV_MOD_26:
        return None
    inv_det = INV_MOD_26[det]
    cof = np.array([
        [(e * i - f * h), -(b * i - c * h), (b * f - c * e)],
        [-(d * i - f * g), (a * i - c * g), -(a * f - c * d)],
        [(d * h - e * g), -(a * h - b * g), (a * e - b * d)],
    ], dtype=np.int32)
    return ((cof * inv_det) % 26).astype(np.int16)


def encrypt_2x2_affine(
    p_arr: np.ndarray,
    pairs: list[tuple[int, int]],
    A: tuple[int, int, int, int],
    b: tuple[int, int],
) -> np.ndarray:
    a11, a12, a21, a22 = A
    b1, b2 = b
    c_arr = p_arr.copy()
    for i, j in pairs:
        pi, pj = int(p_arr[i]), int(p_arr[j])
        c_arr[i] = (a11 * pi + a12 * pj + b1) % 26
        c_arr[j] = (a21 * pi + a22 * pj + b2) % 26
    return c_arr


def decrypt_2x2_affine(
    c_arr: np.ndarray,
    pairs: list[tuple[int, int]],
    A: tuple[int, int, int, int],
    b: tuple[int, int],
) -> np.ndarray:
    a11, a12, a21, a22 = A
    b1, b2 = b
    det = (a11 * a22 - a12 * a21) % 26
    inv_det = INV_MOD_26[det]
    ia11 = (a22 * inv_det) % 26
    ia12 = (-a12 * inv_det) % 26
    ia21 = (-a21 * inv_det) % 26
    ia22 = (a11 * inv_det) % 26
    p_arr = c_arr.copy()
    for i, j in pairs:
        ci = (int(c_arr[i]) - b1) % 26
        cj = (int(c_arr[j]) - b2) % 26
        p_arr[i] = (ia11 * ci + ia12 * cj) % 26
        p_arr[j] = (ia21 * ci + ia22 * cj) % 26
    return p_arr


def get_mirror_pairs(M: int) -> list[tuple[int, int]]:
    """All unordered pairs (i, j) with i < j and (i + j) % 97 == M."""
    pairs = []
    for i in range(N):
        j = (M - i) % N
        if i < j:
            pairs.append((i, j))
    return pairs


def get_known_mirror_pairs(M: int) -> list[tuple[int, int]]:
    return [(i, j) for i, j in get_mirror_pairs(M) if i in CRIB_CHARS and j in CRIB_CHARS]


def get_known_shift_pairs(D: int) -> list[tuple[int, int]]:
    return [(i, (i + D) % N) for i in CRIB_POSITIONS if ((i + D) % N) in CRIB_CHARS]


# Precompute valid A1.1 configurations (K >= 4 known pairs)
A1_CONFIGS: list[tuple[str, int, list[tuple[int, int]]]] = []
for _M in range(N):
    _kp = get_known_mirror_pairs(_M)
    if len(_kp) >= 4:
        A1_CONFIGS.append(("mirror", _M, _kp))
for _D in range(1, N):
    _kp = get_known_shift_pairs(_D)
    if len(_kp) >= 4:
        A1_CONFIGS.append(("shift", _D, _kp))


# Precompute invertible 3x3 triples for M=96 (11 known pairs) for fast partial-match scoring
def _precompute_m96_triples() -> dict[str, tuple[np.ndarray, list[tuple[tuple[int, int, int], np.ndarray]]]]:
    kp = get_known_mirror_pairs(96)
    assert len(kp) == 11
    out = {}
    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        X = np.ones((11, 3), dtype=np.int16)
        for t, (i, j) in enumerate(kp):
            X[t, 0] = idx[CRIB_CHARS[i]]
            X[t, 1] = idx[CRIB_CHARS[j]]
        inv_list = []
        for tri in itertools.combinations(range(11), 3):
            invM = invert_3x3_mod26(X[list(tri)])
            if invM is not None:
                inv_list.append((tri, invM))
        out[aname] = (X, inv_list)
    return out


M96_KNOWN_PAIRS = get_known_mirror_pairs(96)
assert len(M96_KNOWN_PAIRS) == 11
M96_ALL_PAIRS = get_mirror_pairs(96)
assert len(M96_ALL_PAIRS) == 48
M96_TRIPLES = _precompute_m96_triples()


def run_a1_1(ct_by_alpha: dict[str, np.ndarray], compute_partial: bool = True) -> dict[str, Any]:
    """Run Part A1.1: Exact 2x2 affine mod 26 over all M=0..96 and D=1..96 (K>=4),
    plus exact max partial match on M=96 (11 pairs) via invertible triples."""
    exact_hits = []
    configs_checked = 0
    for kind, param, kp in A1_CONFIGS:
        for aname, alpha in ALPHABETS.items():
            configs_checked += 1
            idx = {ch: i for i, ch in enumerate(alpha)}
            c_arr = ct_by_alpha[aname]
            p_pairs = np.array([[idx[CRIB_CHARS[i]], idx[CRIB_CHARS[j]]] for i, j in kp], dtype=np.int16)
            c_pairs = np.array([[c_arr[i], c_arr[j]] for i, j in kp], dtype=np.int16)
            sols = solve_2x2_affine_exact(p_pairs, c_pairs)
            if sols:
                exact_hits.append({
                    "kind": kind,
                    "param": param,
                    "alphabet": aname,
                    "num_pairs": len(kp),
                    "num_solutions": len(sols),
                    "sample_solution": {"A": sols[0][0], "b": sols[0][1]},
                })

    best_m96_pair_matches = 0
    best_m96_coord_matches = 0
    best_m96_info: dict[str, Any] = {}
    if compute_partial:
        for aname, alpha in ALPHABETS.items():
            c_arr = ct_by_alpha[aname]
            c_pairs = np.array([[c_arr[i], c_arr[j]] for i, j in M96_KNOWN_PAIRS], dtype=np.int16)
            X, inv_list = M96_TRIPLES[aname]
            for tri, invM in inv_list:
                c_sub = c_pairs[list(tri)]  # (3, 2)
                AB = (invM @ c_sub) % 26  # (3, 2): col0=(a11,a12,b1), col1=(a21,a22,b2)
                det = (int(AB[0, 0]) * int(AB[1, 1]) - int(AB[1, 0]) * int(AB[0, 1])) % 26
                if det not in INV_MOD_26:
                    continue
                pred = (X @ AB) % 26
                eq = (pred == c_pairs)
                pair_m = int(np.sum(eq[:, 0] & eq[:, 1]))
                coord_m = int(np.sum(eq))
                if (pair_m, coord_m) > (best_m96_pair_matches, best_m96_coord_matches):
                    best_m96_pair_matches = pair_m
                    best_m96_coord_matches = coord_m
                    best_m96_info = {
                        "alphabet": aname,
                        "A": (int(AB[0, 0]), int(AB[1, 0]), int(AB[0, 1]), int(AB[1, 1])),
                        "b": (int(AB[2, 0]), int(AB[2, 1])),
                        "pair_matches": pair_m,
                        "coord_matches": coord_m,
                    }

    return {
        "configs_checked": configs_checked,
        "exact_hits": exact_hits,
        "exact_hit_count": len(exact_hits),
        "best_m96_pair_matches": best_m96_pair_matches,
        "best_m96_coord_matches": best_m96_coord_matches,
        "best_m96_info": best_m96_info,
    }


# ---------------------------------------------------------------------------
# Part A1.2: Feistel-Type Folding
# ---------------------------------------------------------------------------

SIGN_PATTERNS = list(itertools.product((1, -1), repeat=4))  # 16 invertible sign patterns


def feistel_encrypt(
    p_arr: np.ndarray,
    pairs: list[tuple[int, int]],
    signs: tuple[int, int, int, int],
    direction: str,
    kL: np.ndarray,
    kR: np.ndarray,
    shared_key: bool,
) -> np.ndarray:
    """Invertible Feistel-like pair encryption."""
    s1, s2, t1, t2 = signs
    c_arr = p_arr.copy()
    per_L = len(kL)
    per_R = len(kR)
    for i, j in pairs:
        if direction == "LR":
            pL, pR = int(p_arr[i]), int(p_arr[j])
            kl = int(kL[i % per_L])
            kr = int(kR[j % per_R]) if shared_key else int(kR[i % per_R])
            cL = (s1 * pL + s2 * pR + kl) % 26
            cR = (t1 * pR + t2 * cL + kr) % 26
            c_arr[i], c_arr[j] = cL, cR
        else:
            pR, pL = int(p_arr[j]), int(p_arr[i])
            kr = int(kL[j % per_L]) if shared_key else int(kL[i % per_L])
            kl = int(kR[i % per_R])
            cR = (s1 * pR + s2 * pL + kr) % 26
            cL = (t1 * pL + t2 * cR + kl) % 26
            c_arr[i], c_arr[j] = cL, cR
    return c_arr


def feistel_decrypt(
    c_arr: np.ndarray,
    pairs: list[tuple[int, int]],
    signs: tuple[int, int, int, int],
    direction: str,
    kL: np.ndarray,
    kR: np.ndarray,
    shared_key: bool,
) -> np.ndarray:
    s1, s2, t1, t2 = signs
    p_arr = c_arr.copy()
    per_L = len(kL)
    per_R = len(kR)
    for i, j in pairs:
        if direction == "LR":
            cL, cR = int(c_arr[i]), int(c_arr[j])
            kl = int(kL[i % per_L])
            kr = int(kR[j % per_R]) if shared_key else int(kR[i % per_R])
            pR = (t1 * (cR - t2 * cL - kr)) % 26
            pL = (s1 * (cL - s2 * pR - kl)) % 26
            p_arr[i], p_arr[j] = pL, pR
        else:
            cL, cR = int(c_arr[i]), int(c_arr[j])
            kr = int(kL[j % per_L]) if shared_key else int(kL[i % per_L])
            kl = int(kR[i % per_R])
            pL = (t1 * (cL - t2 * cR - kl)) % 26
            pR = (s1 * (cR - s2 * pL - kr)) % 26
            p_arr[i], p_arr[j] = pL, pR
    return p_arr


def run_a1_2(ct_by_alpha: dict[str, np.ndarray]) -> dict[str, Any]:
    """Run Part A1.2: Feistel-type folding on M=96 (11 pairs = 22 eqs)."""
    kp = M96_KNOWN_PAIRS
    pos_i = [i for i, _ in kp]
    pos_j = [j for _, j in kp]
    pos_both = pos_i + pos_j

    best_shared = (-1, {})
    best_indep = (-1, {})
    exact_hits_shared = []
    exact_hits_indep = []
    configs_checked = 0

    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        c_arr = ct_by_alpha[aname]
        pL = np.array([idx[CRIB_CHARS[i]] for i in pos_i], dtype=np.int16)
        pR = np.array([idx[CRIB_CHARS[j]] for j in pos_j], dtype=np.int16)
        cL = np.array([c_arr[i] for i in pos_i], dtype=np.int16)
        cR = np.array([c_arr[j] for j in pos_j], dtype=np.int16)

        for direction in ("LR", "RL"):
            for signs in SIGN_PATTERNS:
                s1, s2, t1, t2 = signs
                if direction == "LR":
                    req_L = ((cL - s1 * pL - s2 * pR) % 26).tolist()
                    req_R = ((cR - t1 * pR - t2 * cL) % 26).tolist()
                    req_both = req_L + req_R
                else:
                    req_R = ((cR - s1 * pR - s2 * pL) % 26).tolist()
                    req_L = ((cL - t1 * pL - t2 * cR) % 26).tolist()
                    req_both = req_L + req_R

                # Shared periodic key p=1..12 (22 constraints, overdetermined for all p<=12)
                for p in range(1, 13):
                    configs_checked += 1
                    m, key = best_periodic_key_fit(pos_both, req_both, p)
                    if m > best_shared[0]:
                        best_shared = (m, {
                            "alphabet": aname, "direction": direction, "signs": signs,
                            "period": p, "matches": m, "total": 22, "key": key,
                        })
                    if m == 22:
                        exact_hits_shared.append({
                            "alphabet": aname, "direction": direction, "signs": signs,
                            "period": p, "key": key,
                        })

                # Independent periodic keys p=1..10 (11+11 constraints, overdetermined for p<=10)
                for p in range(1, 11):
                    configs_checked += 1
                    mL, kL = best_periodic_key_fit(pos_i, req_L, p)
                    mR, kR = best_periodic_key_fit(pos_i, req_R, p)
                    tot = mL + mR
                    if tot > best_indep[0]:
                        best_indep = (tot, {
                            "alphabet": aname, "direction": direction, "signs": signs,
                            "period": p, "matches": tot, "mL": mL, "mR": mR,
                            "total": 22, "kL": kL, "kR": kR,
                        })
                    if tot == 22:
                        exact_hits_indep.append({
                            "alphabet": aname, "direction": direction, "signs": signs,
                            "period": p, "kL": kL, "kR": kR,
                        })

    return {
        "configs_checked": configs_checked,
        "best_shared_matches": best_shared[0],
        "best_shared_info": best_shared[1],
        "exact_hits_shared": exact_hits_shared,
        "best_indep_matches": best_indep[0],
        "best_indep_info": best_indep[1],
        "exact_hits_indep": exact_hits_indep,
    }


# ---------------------------------------------------------------------------
# Part A1.3: Tableau Self-Folding
# ---------------------------------------------------------------------------

def tableau_self_fold_encrypt(
    p_arr: np.ndarray,
    direction: str,  # "first_keys_second" or "second_keys_first"
    key_source: str,  # "PT" or "CT"
    fold_mode: str,
    fold_offset: int,
    sub_mode: str,
    sub_key: np.ndarray,
) -> np.ndarray:
    """Fold at M=96: one half is encrypted with periodic sub, the other half uses
    the mirror half (PT or CT) + optional constant offset as its tableau key."""
    c_arr = p_arr.copy()
    per = len(sub_key)
    # First encrypt the key half with periodic sub
    if direction == "first_keys_second":
        for i in range(49):  # 0..48
            c_arr[i] = sub_encrypt_val(int(p_arr[i]), int(sub_key[i % per]), sub_mode)
        for i, j in M96_ALL_PAIRS:
            k_val = (int(p_arr[i]) if key_source == "PT" else int(c_arr[i]))
            k_eff = (k_val + fold_offset) % 26
            c_arr[j] = sub_encrypt_val(int(p_arr[j]), k_eff, fold_mode)
    else:
        for j in range(48, N):  # 48..96
            c_arr[j] = sub_encrypt_val(int(p_arr[j]), int(sub_key[j % per]), sub_mode)
        for i, j in M96_ALL_PAIRS:
            k_val = (int(p_arr[j]) if key_source == "PT" else int(c_arr[j]))
            k_eff = (k_val + fold_offset) % 26
            c_arr[i] = sub_encrypt_val(int(p_arr[i]), k_eff, fold_mode)
    return c_arr


def tableau_self_fold_decrypt(
    c_arr: np.ndarray,
    direction: str,
    key_source: str,
    fold_mode: str,
    fold_offset: int,
    sub_mode: str,
    sub_key: np.ndarray,
) -> np.ndarray:
    p_arr = c_arr.copy()
    per = len(sub_key)
    if direction == "first_keys_second":
        for i in range(49):
            p_arr[i] = sub_decrypt_val(int(c_arr[i]), int(sub_key[i % per]), sub_mode)
        for i, j in M96_ALL_PAIRS:
            k_val = (int(p_arr[i]) if key_source == "PT" else int(c_arr[i]))
            k_eff = (k_val + fold_offset) % 26
            p_arr[j] = sub_decrypt_val(int(c_arr[j]), k_eff, fold_mode)
    else:
        for j in range(48, N):
            p_arr[j] = sub_decrypt_val(int(c_arr[j]), int(sub_key[j % per]), sub_mode)
        for i, j in M96_ALL_PAIRS:
            k_val = (int(p_arr[j]) if key_source == "PT" else int(c_arr[j]))
            k_eff = (k_val + fold_offset) % 26
            p_arr[i] = sub_decrypt_val(int(c_arr[i]), k_eff, fold_mode)
    return p_arr


def run_a1_3(ct_by_alpha: dict[str, np.ndarray]) -> dict[str, Any]:
    """Run Part A1.3: Tableau self-folding on M=96 (11 pairs + periodic key half)
    and direct 0-offset fold check across all valid M and D (K >= 6)."""
    kp = M96_KNOWN_PAIRS
    pos_i = [i for i, _ in kp]
    pos_j = [j for _, j in kp]
    ene_pos = list(range(21, 34))  # 13 chars
    bc_pos = list(range(63, 74))   # 11 chars

    best_m96_fold_0 = (-1, {})
    best_m96_fold_any_off = (-1, {})
    best_m96_combined = (-1, {})
    exact_hits = []
    configs_checked = 0

    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        c_arr = ct_by_alpha[aname]
        p_i = np.array([idx[CRIB_CHARS[i]] for i in pos_i], dtype=np.int16)
        p_j = np.array([idx[CRIB_CHARS[j]] for j in pos_j], dtype=np.int16)
        c_i = np.array([c_arr[i] for i in pos_i], dtype=np.int16)
        c_j = np.array([c_arr[j] for j in pos_j], dtype=np.int16)

        p_ene = np.array([idx[CRIB_CHARS[i]] for i in ene_pos], dtype=np.int16)
        c_ene = np.array([c_arr[i] for i in ene_pos], dtype=np.int16)
        p_bc = np.array([idx[CRIB_CHARS[j]] for j in bc_pos], dtype=np.int16)
        c_bc = np.array([c_arr[j] for j in bc_pos], dtype=np.int16)

        # Precompute best periodic sub fit on ENE (13) and BC (11) for p=1..10 (overdetermined)
        # Note: for ENE (13 consecutive), p=1..12 is overdetermined! For BC (11 consecutive), p=1..10 is overdetermined.
        sub_fits = {}
        for half_name, hpos, hp, hc, max_p in [
            ("first", ene_pos, p_ene, c_ene, 12),
            ("second", bc_pos, p_bc, c_bc, 10),
        ]:
            best_sub = (-1, {})
            for smode in MODES:
                rk = sub_recover_key_arr(hc, hp, smode).tolist()
                for p in range(1, max_p + 1):
                    m, key = best_periodic_key_fit(hpos, rk, p)
                    if m > best_sub[0]:
                        best_sub = (m, {"sub_mode": smode, "period": p, "key": key, "sub_matches": m, "sub_total": len(hpos)})
            sub_fits[half_name] = best_sub

        for direction in ("first_keys_second", "second_keys_first"):
            key_half = "first" if direction == "first_keys_second" else "second"
            sub_m, sub_info = sub_fits[key_half]
            for key_source in ("PT", "CT"):
                if direction == "first_keys_second":
                    target_c, target_p = c_j, p_j
                    src_k = p_i if key_source == "PT" else c_i
                else:
                    target_c, target_p = c_i, p_i
                    src_k = p_j if key_source == "PT" else c_j

                for fmode in MODES:
                    configs_checked += 1
                    req_k_eff = sub_recover_key_arr(target_c, target_p, fmode)
                    req_off = (req_k_eff - src_k) % 26
                    m0 = int(np.sum(req_off == 0))
                    off_val, m_any = Counter(req_off.tolist()).most_common(1)[0]
                    if m0 > best_m96_fold_0[0]:
                        best_m96_fold_0 = (m0, {
                            "alphabet": aname, "direction": direction,
                            "key_source": key_source, "fold_mode": fmode,
                            "fold_matches_off0": m0, "total": 11,
                        })
                    if m_any > best_m96_fold_any_off[0]:
                        best_m96_fold_any_off = (m_any, {
                            "alphabet": aname, "direction": direction,
                            "key_source": key_source, "fold_mode": fmode,
                            "fold_offset": int(off_val), "fold_matches": m_any, "total": 11,
                        })
                    comb = m_any + sub_m
                    if comb > best_m96_combined[0]:
                        best_m96_combined = (comb, {
                            "alphabet": aname, "direction": direction,
                            "key_source": key_source, "fold_mode": fmode,
                            "fold_offset": int(off_val), "fold_matches": m_any,
                            "combined_matches": comb,
                            "combined_total": 11 + sub_info["sub_total"],
                            **sub_info,
                        })
                    if m_any == 11 and sub_m == sub_info["sub_total"]:
                        exact_hits.append({
                            "alphabet": aname, "direction": direction,
                            "key_source": key_source, "fold_mode": fmode,
                            "fold_offset": int(off_val), **sub_info,
                        })

    # Also check direct tableau self-fold (0-offset and constant-offset) across all M, D with K >= 6
    best_general_ratio = 0.0
    best_general_info: dict[str, Any] = {}
    for kind, param, pairs in A1_CONFIGS:
        if len(pairs) < 6:
            continue
        K = len(pairs)
        for aname, alpha in ALPHABETS.items():
            idx = {ch: i for i, ch in enumerate(alpha)}
            c_arr = ct_by_alpha[aname]
            pi = np.array([idx[CRIB_CHARS[i]] for i, _ in pairs], dtype=np.int16)
            pj = np.array([idx[CRIB_CHARS[j]] for _, j in pairs], dtype=np.int16)
            ci = np.array([c_arr[i] for i, _ in pairs], dtype=np.int16)
            cj = np.array([c_arr[j] for _, j in pairs], dtype=np.int16)
            for tc, tp, sk, label in [
                (cj, pj, pi, "PT_i->j"), (cj, pj, ci, "CT_i->j"),
                (ci, pi, pj, "PT_j->i"), (ci, pi, cj, "CT_j->i"),
            ]:
                for fmode in MODES:
                    configs_checked += 1
                    req_off = (sub_recover_key_arr(tc, tp, fmode) - sk) % 26
                    off_val, m_any = Counter(req_off.tolist()).most_common(1)[0]
                    ratio = m_any / K
                    if ratio > best_general_ratio:
                        best_general_ratio = ratio
                        best_general_info = {
                            "kind": kind, "param": param, "alphabet": aname,
                            "dir": label, "fold_mode": fmode,
                            "offset": int(off_val), "matches": m_any, "total": K,
                        }

    return {
        "configs_checked": configs_checked,
        "best_m96_fold_0_matches": best_m96_fold_0[0],
        "best_m96_fold_0_info": best_m96_fold_0[1],
        "best_m96_fold_any_off_matches": best_m96_fold_any_off[0],
        "best_m96_fold_any_off_info": best_m96_fold_any_off[1],
        "best_m96_combined_matches": best_m96_combined[0],
        "best_m96_combined_info": best_m96_combined[1],
        "best_general_ratio": round(best_general_ratio, 4),
        "best_general_info": best_general_info,
        "exact_hits": exact_hits,
    }


# ---------------------------------------------------------------------------
# Part A2: Mirror-Pair Invertible Mixing + Periodic Key (p=1..12 x 6 modes)
# ---------------------------------------------------------------------------

# 12 invertible 2x2 unimodular/mixing maps on (x, y) -> (u, v) mod 26
# Stored as (name, fwd_matrix_2x2, inv_matrix_2x2)
A2_FOLD_MAPS: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]] = [
    ("add_L",       (1, 1, 0, 1),   (1, 25, 0, 1)),
    ("add_R",       (1, 0, 1, 1),   (1, 0, 25, 1)),
    ("sub_L",       (1, 25, 0, 1),  (1, 1, 0, 1)),
    ("sub_R",       (1, 0, 25, 1),  (1, 0, 1, 1)),
    ("swap_add_L",  (0, 1, 1, 1),   (25, 1, 1, 0)),
    ("swap_sub_L",  (0, 1, 1, 25),  (1, 1, 1, 0)),
    ("swap_add_R",  (1, 1, 1, 0),   (0, 1, 1, 25)),
    ("swap_sub_R",  (25, 1, 1, 0),  (0, 1, 1, 1)),
    ("swap",        (0, 1, 1, 0),   (0, 1, 1, 0)),
    ("unimod_1",    (1, 1, 1, 2),   (2, 25, 25, 1)),
    ("unimod_2",    (2, 1, 1, 1),   (1, 25, 25, 2)),
    ("unimod_3",    (1, 25, 1, 24), (2, 25, 1, 25)),
]

# Verify every A2 map is exact inverse mod 26
for _name, _F, _Finv in A2_FOLD_MAPS:
    _M = np.array([[_F[0], _F[1]], [_F[2], _F[3]]], dtype=np.int32)
    _Minv = np.array([[_Finv[0], _Finv[1]], [_Finv[2], _Finv[3]]], dtype=np.int32)
    assert np.array_equal((_M @ _Minv) % 26, np.eye(2, dtype=np.int32)), f"Bad inverse for {_name}"


def apply_mirror_fold(arr: np.ndarray, mat: tuple[int, int, int, int]) -> np.ndarray:
    a, b, c, d = mat
    out = arr.copy()
    for i, j in M96_ALL_PAIRS:
        x, y = int(arr[i]), int(arr[j])
        out[i] = (a * x + b * y) % 26
        out[j] = (c * x + d * y) % 26
    return out


def a2_encrypt(
    p_arr: np.ndarray,
    fold_name: str,
    order: str,  # "fold_then_key" or "key_then_fold"
    mode: str,
    key: np.ndarray,
) -> np.ndarray:
    mat = dict((n, F) for n, F, _ in A2_FOLD_MAPS)[fold_name]
    if order == "fold_then_key":
        u = apply_mirror_fold(p_arr, mat)
        return sub_encrypt_arr(u, key, mode)
    else:
        v = sub_encrypt_arr(p_arr, key, mode)
        return apply_mirror_fold(v, mat)


def a2_decrypt(
    c_arr: np.ndarray,
    fold_name: str,
    order: str,
    mode: str,
    key: np.ndarray,
) -> np.ndarray:
    inv_mat = dict((n, Finv) for n, _, Finv in A2_FOLD_MAPS)[fold_name]
    if order == "fold_then_key":
        u = sub_decrypt_arr(c_arr, key, mode)
        return apply_mirror_fold(u, inv_mat)
    else:
        v = apply_mirror_fold(c_arr, inv_mat)
        return sub_decrypt_arr(v, key, mode)


def run_a2(ct_by_alpha: dict[str, np.ndarray]) -> dict[str, Any]:
    """Run Part A2: 12 mirror-pair maps x 2 orders x 6 modes x p=1..12."""
    best_ktf = (-1, {})  # key_then_fold (out of 24)
    best_ftk = (-1, {})  # fold_then_key (out of 22 or 24)
    exact_hits = []
    configs_checked = 0

    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        c_arr = ct_by_alpha[aname]
        p_crib_24 = np.array([idx[CRIB_CHARS[i]] for i in CRIB_POSITIONS], dtype=np.int16)

        for fname, F, Finv in A2_FOLD_MAPS:
            a, b, c, d = F

            # Order 1: Key-then-Fold -> invert fold on C, then check all 24 cribs
            v_arr = apply_mirror_fold(c_arr, Finv)
            v_crib_24 = v_arr[CRIB_POSITIONS]
            for mode in MODES:
                rk = sub_recover_key_arr(v_crib_24, p_crib_24, mode).tolist()
                for p in range(1, 13):
                    configs_checked += 1
                    m, key = best_periodic_key_fit(CRIB_POSITIONS, rk, p)
                    if m > best_ktf[0]:
                        best_ktf = (m, {
                            "alphabet": aname, "fold": fname, "order": "key_then_fold",
                            "mode": mode, "period": p, "matches": m, "total": 24, "key": key,
                        })
                    if m == 24:
                        exact_hits.append({
                            "alphabet": aname, "fold": fname, "order": "key_then_fold",
                            "mode": mode, "period": p, "key": key,
                        })

            # Order 2: Fold-then-Key -> compute U on all known pairs (plus i=21,22 if b==0)
            u_pos: list[int] = []
            u_vals: list[int] = []
            for i, j in M96_KNOWN_PAIRS:
                x, y = idx[CRIB_CHARS[i]], idx[CRIB_CHARS[j]]
                u_pos.append(i)
                u_vals.append((a * x + b * y) % 26)
                u_pos.append(j)
                u_vals.append((c * x + d * y) % 26)
            if b == 0:
                for i in (21, 22):
                    u_pos.append(i)
                    u_vals.append((a * idx[CRIB_CHARS[i]]) % 26)
            u_arr = np.array(u_vals, dtype=np.int16)
            c_sub = c_arr[u_pos]
            tot = len(u_pos)
            for mode in MODES:
                rk = sub_recover_key_arr(c_sub, u_arr, mode).tolist()
                for p in range(1, 13):
                    configs_checked += 1
                    m, key = best_periodic_key_fit(u_pos, rk, p)
                    if (m / tot, m) > (best_ftk[0] / best_ftk[1].get("total", 22) if best_ftk[0] >= 0 else -1, best_ftk[0]):
                        best_ftk = (m, {
                            "alphabet": aname, "fold": fname, "order": "fold_then_key",
                            "mode": mode, "period": p, "matches": m, "total": tot, "key": key,
                        })
                    if m == tot:
                        exact_hits.append({
                            "alphabet": aname, "fold": fname, "order": "fold_then_key",
                            "mode": mode, "period": p, "key": key, "total": tot,
                        })

    return {
        "configs_checked": configs_checked,
        "best_ktf_matches": best_ktf[0],
        "best_ktf_info": best_ktf[1],
        "best_ftk_matches": best_ftk[0],
        "best_ftk_info": best_ftk[1],
        "exact_hits": exact_hits,
    }


# ---------------------------------------------------------------------------
# Part A3: Multi-Fold Accordion Folding (k = 2..8) x Periodic Sub (p = 1..16)
# ---------------------------------------------------------------------------

def build_accordion_grid(k: int, layout: str) -> list[list[int | None]]:
    """Place linear indices 0..96 onto a k-row accordion (zig-zag) grid.

    Layouts:
      - 'fixed_crease': panels 0..k-2 have width W=ceil(97/k), last panel has remainder,
                        odd panels start at right crease (col W-1) going left.
      - 'fixed_left':   same widths, odd last panel aligned to col 0..rem-1.
      - 'bal_long':     first (97%k) panels have width ceil(97/k), rest floor(97/k), crease-aligned.
      - 'bal_short':    last (97%k) panels have width ceil(97/k), rest floor(97/k), crease-aligned.
    """
    q, rem = divmod(N, k)
    W = q + (1 if rem > 0 else 0)
    if layout in ("fixed_crease", "fixed_left"):
        widths = [W] * (k - 1) + [N - (k - 1) * W]
        if widths[-1] <= 0:
            # Happens only if (k-1)*W >= N; fallback to balanced
            widths = [q + (1 if r < rem else 0) for r in range(k)]
    elif layout == "bal_long":
        widths = [q + (1 if r < rem else 0) for r in range(k)]
    elif layout == "bal_short":
        widths = [q + (1 if r >= k - rem else 0) for r in range(k)]
    else:
        raise ValueError(layout)

    grid: list[list[int | None]] = [[None] * W for _ in range(k)]
    pos = 0
    for r, w in enumerate(widths):
        if r % 2 == 0:
            # Left to right from col 0
            for c in range(w):
                grid[r][c] = pos
                pos += 1
        else:
            # Right to left
            if layout == "fixed_left":
                for c in range(w - 1, -1, -1):
                    grid[r][c] = pos
                    pos += 1
            else:
                # Physical crease at right edge col W-1
                for step in range(w):
                    grid[r][W - 1 - step] = pos
                    pos += 1
    assert pos == N
    return grid


def accordion_pierce_perm(grid: list[list[int | None]], col_order: str, row_order: str) -> list[int]:
    """Return permutation perm where out[t] = in[perm[t]]."""
    k = len(grid)
    W = len(grid[0])
    cols = list(range(W)) if col_order == "LR" else list(range(W - 1, -1, -1))
    perm: list[int] = []
    for ci, c in enumerate(cols):
        if row_order == "TD":
            rows = range(k)
        elif row_order == "BU":
            rows = range(k - 1, -1, -1)
        elif row_order == "snake_TD":
            rows = range(k) if ci % 2 == 0 else range(k - 1, -1, -1)
        elif row_order == "snake_BU":
            rows = range(k - 1, -1, -1) if ci % 2 == 0 else range(k)
        else:
            raise ValueError(row_order)
        for r in rows:
            val = grid[r][c]
            if val is not None:
                perm.append(val)
    assert len(perm) == N
    return perm


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def build_a3_1_permutations() -> list[tuple[str, np.ndarray]]:
    """Build all unique accordion piercing permutations (k=2..8, fwd & inv)."""
    seen: set[tuple[int, ...]] = set()
    perms: list[tuple[str, np.ndarray]] = []
    for k in range(2, 9):
        for layout in ("fixed_crease", "fixed_left", "bal_long", "bal_short"):
            grid = build_accordion_grid(k, layout)
            for col_order in ("LR", "RL"):
                for row_order in ("TD", "BU", "snake_TD", "snake_BU"):
                    p = accordion_pierce_perm(grid, col_order, row_order)
                    for dname, perm in (("fwd", p), ("inv", invert_perm(p))):
                        t = tuple(perm)
                        if t not in seen:
                            seen.add(t)
                            label = f"k{k}_{layout}_{col_order}_{row_order}_{dname}"
                            perms.append((label, np.array(perm, dtype=np.int16)))
    return perms


A3_1_PERMS = build_a3_1_permutations()

# Precompute residue buckets for fixed CRIB_POSITIONS for p=1..16 (for fast vectorized Sub-then-Trans)
_CRIB_RES_BUCKETS: dict[int, list[list[int]]] = {}
for _p in range(1, 17):
    _b = [[] for _ in range(_p)]
    for _idx, _pos in enumerate(CRIB_POSITIONS):
        _b[_pos % _p].append(_idx)
    _CRIB_RES_BUCKETS[_p] = [x for x in _b if x]

# Precompute inverted perms and target crib positions for Trans-then-Sub
_A3_1_PERM_MAT = np.stack([p for _, p in A3_1_PERMS], axis=0)  # (M, 97)
_A3_1_INV_MAT = np.argsort(_A3_1_PERM_MAT, axis=1).astype(np.int16)  # (M, 97): inv[m, orig_pos] = out_pos
_A3_1_CT_FOR_SUBTRANS = _A3_1_INV_MAT[:, CRIB_POSITIONS]  # (M, 24): where each crib lands in CT
_A3_1_TARGET_POS_TRANSSUB = _A3_1_INV_MAT[:, CRIB_POSITIONS]  # (M, 24): output pos t where perm[t] = crib_pos


def _vectorized_periodic_max_fixed_pos(key_mat: np.ndarray, max_p: int = 16) -> tuple[int, int, int]:
    """Given key_mat of shape (M, 24) at fixed CRIB_POSITIONS, return (best_m, best_row, best_p)."""
    M = key_mat.shape[0]
    vals = np.arange(26, dtype=np.int16)
    best_m = -1
    best_row = 0
    best_p = 1
    for p in range(1, max_p + 1):
        scores = np.zeros(M, dtype=np.int16)
        for cols in _CRIB_RES_BUCKETS[p]:
            if len(cols) == 1:
                scores += 1
            else:
                sub = key_mat[:, cols]  # (M, L)
                counts = (sub[:, :, None] == vals).sum(axis=1)  # (M, 26)
                scores += counts.max(axis=1)
        idx_max = int(np.argmax(scores))
        m_val = int(scores[idx_max])
        if m_val > best_m:
            best_m = m_val
            best_row = idx_max
            best_p = p
    return best_m, best_row, best_p


def _vectorized_periodic_max_var_pos(key_mat: np.ndarray, pos_mat: np.ndarray, max_p: int = 16) -> tuple[int, int, int]:
    """Given key_mat (M, 24) and pos_mat (M, 24), return (best_m, best_row, best_p)."""
    M = key_mat.shape[0]
    best_m = -1
    best_row = 0
    best_p = 1
    # Vectorize across M using encoded (residue * 26 + key_val) histogram via bincount or broadcasting
    for p in range(1, max_p + 1):
        res = pos_mat % p  # (M, 24)
        # Count occurrences of each (r, k) per row: shape (M, p, 26)
        # Fast trick: flat code = r * 26 + k in [0, 26*p)
        flat = res * 26 + key_mat  # (M, 24)
        offsets = (np.arange(M, dtype=np.int32) * (26 * p))[:, None]
        counts = np.bincount((flat + offsets).ravel(), minlength=M * 26 * p).reshape(M, p, 26)
        scores = counts.max(axis=2).sum(axis=1)
        idx_max = int(np.argmax(scores))
        m_val = int(scores[idx_max])
        if m_val > best_m:
            best_m = m_val
            best_row = idx_max
            best_p = p
    return best_m, best_row, best_p


def run_a3_1(ct_by_alpha: dict[str, np.ndarray]) -> dict[str, Any]:
    """Run Part A3.1: All accordion piercing permutations x 2 orders x 6 sub modes x p=1..16."""
    M = len(A3_1_PERMS)
    best_overall = (-1, {})
    exact_hits = []
    configs_checked = M * 2 * 2 * 3 * 16

    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        c_arr = ct_by_alpha[aname]
        p_crib = np.array([idx[CRIB_CHARS[i]] for i in CRIB_POSITIONS], dtype=np.int16)  # (24,)
        c_at_targets = c_arr[_A3_1_CT_FOR_SUBTRANS]  # (M, 24)

        for mode in MODES:
            key_mat = sub_recover_key_arr(c_at_targets, p_crib[None, :], mode)  # (M, 24)

            # Order 1: Sub-then-Trans (positions are fixed CRIB_POSITIONS)
            m1, r1, p1 = _vectorized_periodic_max_fixed_pos(key_mat, max_p=16)
            if m1 > best_overall[0]:
                _, key = best_periodic_key_fit(CRIB_POSITIONS, key_mat[r1].tolist(), p1)
                best_overall = (m1, {
                    "alphabet": aname, "mode": mode, "order": "sub_then_trans",
                    "perm_label": A3_1_PERMS[r1][0], "perm_idx": r1,
                    "period": p1, "matches": m1, "total": 24, "key": key,
                })
            if m1 == 24:
                _, key = best_periodic_key_fit(CRIB_POSITIONS, key_mat[r1].tolist(), p1)
                exact_hits.append({
                    "alphabet": aname, "mode": mode, "order": "sub_then_trans",
                    "perm_label": A3_1_PERMS[r1][0], "period": p1, "key": key,
                })

            # Order 2: Trans-then-Sub (positions are _A3_1_TARGET_POS_TRANSSUB)
            m2, r2, p2 = _vectorized_periodic_max_var_pos(key_mat, _A3_1_TARGET_POS_TRANSSUB, max_p=16)
            if m2 > best_overall[0]:
                tpos = _A3_1_TARGET_POS_TRANSSUB[r2].tolist()
                _, key = best_periodic_key_fit(tpos, key_mat[r2].tolist(), p2)
                best_overall = (m2, {
                    "alphabet": aname, "mode": mode, "order": "trans_then_sub",
                    "perm_label": A3_1_PERMS[r2][0], "perm_idx": r2,
                    "period": p2, "matches": m2, "total": 24, "key": key,
                })
            if m2 == 24:
                tpos = _A3_1_TARGET_POS_TRANSSUB[r2].tolist()
                _, key = best_periodic_key_fit(tpos, key_mat[r2].tolist(), p2)
                exact_hits.append({
                    "alphabet": aname, "mode": mode, "order": "trans_then_sub",
                    "perm_label": A3_1_PERMS[r2][0], "period": p2, "key": key,
                })

    return {
        "unique_perms": M,
        "configs_checked": configs_checked,
        "best_matches": best_overall[0],
        "best_info": best_overall[1],
        "exact_hits": exact_hits,
    }


# ---------------------------------------------------------------------------
# Part A3.2: Stacked Layer Addition on Accordion Folds (k = 2..8)
# ---------------------------------------------------------------------------

STACK_OPS = (
    "cumsum_down", "cumsum_up",
    "adj_sum_down", "adj_sum_up",
    "adj_diff_down", "adj_diff_up",
    "top_key_add", "top_key_sub",
    "bot_key_add", "bot_key_sub",
)


def stack_col_fwd(vals: list[int], op: str) -> list[int]:
    m = len(vals)
    if m <= 1:
        return list(vals)
    out = list(vals)
    if op == "cumsum_down":
        for r in range(1, m):
            out[r] = (out[r - 1] + vals[r]) % 26
    elif op == "cumsum_up":
        for r in range(m - 2, -1, -1):
            out[r] = (out[r + 1] + vals[r]) % 26
    elif op == "adj_sum_down":
        for r in range(1, m):
            out[r] = (vals[r] + vals[r - 1]) % 26
    elif op == "adj_sum_up":
        for r in range(m - 2, -1, -1):
            out[r] = (vals[r] + vals[r + 1]) % 26
    elif op == "adj_diff_down":
        for r in range(1, m):
            out[r] = (vals[r] - vals[r - 1]) % 26
    elif op == "adj_diff_up":
        for r in range(m - 2, -1, -1):
            out[r] = (vals[r] - vals[r + 1]) % 26
    elif op == "top_key_add":
        for r in range(1, m):
            out[r] = (vals[r] + vals[0]) % 26
    elif op == "top_key_sub":
        for r in range(1, m):
            out[r] = (vals[r] - vals[0]) % 26
    elif op == "bot_key_add":
        for r in range(m - 1):
            out[r] = (vals[r] + vals[m - 1]) % 26
    elif op == "bot_key_sub":
        for r in range(m - 1):
            out[r] = (vals[r] - vals[m - 1]) % 26
    else:
        raise ValueError(op)
    return out


def stack_col_inv(vals: list[int], op: str) -> list[int]:
    m = len(vals)
    if m <= 1:
        return list(vals)
    out = list(vals)
    if op == "cumsum_down":
        for r in range(1, m):
            out[r] = (vals[r] - vals[r - 1]) % 26
    elif op == "cumsum_up":
        for r in range(m - 2, -1, -1):
            out[r] = (vals[r] - vals[r + 1]) % 26
    elif op == "adj_sum_down":
        for r in range(1, m):
            out[r] = (vals[r] - out[r - 1]) % 26
    elif op == "adj_sum_up":
        for r in range(m - 2, -1, -1):
            out[r] = (vals[r] - out[r + 1]) % 26
    elif op == "adj_diff_down":
        for r in range(1, m):
            out[r] = (vals[r] + out[r - 1]) % 26
    elif op == "adj_diff_up":
        for r in range(m - 2, -1, -1):
            out[r] = (vals[r] + out[r + 1]) % 26
    elif op == "top_key_add":
        for r in range(1, m):
            out[r] = (vals[r] - vals[0]) % 26
    elif op == "top_key_sub":
        for r in range(1, m):
            out[r] = (vals[r] + vals[0]) % 26
    elif op == "bot_key_add":
        for r in range(m - 1):
            out[r] = (vals[r] - vals[m - 1]) % 26
    elif op == "bot_key_sub":
        for r in range(m - 1):
            out[r] = (vals[r] + vals[m - 1]) % 26
    else:
        raise ValueError(op)
    return out


def stack_add_transform(arr: np.ndarray, grid: list[list[int | None]], op: str, readout: str, inverse: bool = False) -> np.ndarray:
    """Apply (or invert) stacked column addition + unfold/pierce readout."""
    k = len(grid)
    W = len(grid[0])
    # Extract column index lists
    cols_idx: list[list[int]] = []
    for c in range(W):
        col = [grid[r][c] for r in range(k) if grid[r][c] is not None]
        cols_idx.append(col)

    if not inverse:
        tmp = np.zeros(N, dtype=np.int16)
        pierced: list[int] = []
        for col in cols_idx:
            in_vals = [int(arr[pos]) for pos in col]
            out_vals = stack_col_fwd(in_vals, op)
            for pos, v in zip(col, out_vals):
                tmp[pos] = v
                pierced.append(v)
        return tmp if readout == "unfold" else np.array(pierced, dtype=np.int16)
    else:
        out = np.zeros(N, dtype=np.int16)
        if readout == "unfold":
            for col in cols_idx:
                in_vals = [int(arr[pos]) for pos in col]
                rec_vals = stack_col_inv(in_vals, op)
                for pos, v in zip(col, rec_vals):
                    out[pos] = v
        else:
            ptr = 0
            for col in cols_idx:
                m = len(col)
                in_vals = [int(arr[ptr + t]) for t in range(m)]
                ptr += m
                rec_vals = stack_col_inv(in_vals, op)
                for pos, v in zip(col, rec_vals):
                    out[pos] = v
        return out


# Precompute linear transformation matrices (97x97 mod 26) for A3.2!
# Because every stack_add_transform is linear mod 26, we can represent both F and F^{-1}
# as sparse/dense integer matrices! That makes BOTH K4 and 200 shuffles blazing fast!
def _build_a3_2_specs() -> list[dict[str, Any]]:
    specs = []
    for k in range(2, 9):
        for layout in ("fixed_crease", "bal_long"):
            grid = build_accordion_grid(k, layout)
            W = len(grid[0])
            cols_idx = [[grid[r][c] for r in range(k) if grid[r][c] is not None] for c in range(W)]
            # For pierce readout, map each linear pos to its pierced output index
            pierce_pos_map = {}
            ptr = 0
            for col in cols_idx:
                for pos in col:
                    pierce_pos_map[pos] = ptr
                    ptr += 1

            for op in STACK_OPS:
                for readout in ("unfold", "pierce"):
                    # Build inverse matrix (24 x 97) only for the 24 crib output rows!
                    # Actually, building full 97x97 inverse is tiny, or even faster:
                    # each row of F^{-1} has at most k nonzeros! Let's build the 24x97 inverse matrix
                    # for Key-then-StackAdd (v[crib_i] = (F_inv_24 @ C) % 26).
                    F_inv_24 = np.zeros((24, N), dtype=np.int16)
                    # Determine F_inv_24 by applying stack_add_transform(..., inverse=True) to basis?
                    # Even faster: compute directly per column!
                    crib_set = set(CRIB_POSITIONS)
                    crib_row_idx = {pos: r for r, pos in enumerate(CRIB_POSITIONS)}
                    ptr = 0
                    for col in cols_idx:
                        m = len(col)
                        col_in_indices = col if readout == "unfold" else list(range(ptr, ptr + m))
                        ptr += m
                        if any(pos in crib_set for pos in col):
                            # Compute m x m inverse matrix for this column
                            for j_local in range(m):
                                e = [0] * m
                                e[j_local] = 1
                                rec = stack_col_inv(e, op)
                                for r_local, pos in enumerate(col):
                                    if pos in crib_row_idx and rec[r_local] != 0:
                                        F_inv_24[crib_row_idx[pos], col_in_indices[j_local]] = rec[r_local] % 26

                    # Also determine which output positions for StackAdd-then-Key depend ONLY on CRIB_POSITIONS
                    known_out_pos: list[int] = []
                    known_out_deps: list[list[tuple[int, int]]] = []  # list of (crib_pos, coeff)
                    for col in cols_idx:
                        m = len(col)
                        # Compute m x m forward matrix for this column
                        fwd_mat = [[0] * m for _ in range(m)]
                        for j_local in range(m):
                            e = [0] * m
                            e[j_local] = 1
                            res = stack_col_fwd(e, op)
                            for r_local in range(m):
                                fwd_mat[r_local][j_local] = res[r_local] % 26
                        for r_local, pos in enumerate(col):
                            deps = [(col[j_local], fwd_mat[r_local][j_local]) for j_local in range(m) if fwd_mat[r_local][j_local] != 0]
                            if all(dp in crib_set for dp, _ in deps):
                                out_pos = pos if readout == "unfold" else pierce_pos_map[pos]
                                known_out_pos.append(out_pos)
                                known_out_deps.append(deps)

                    specs.append({
                        "label": f"k{k}_{layout}_{op}_{readout}",
                        "k": k, "layout": layout, "op": op, "readout": readout,
                        "grid": grid,
                        "F_inv_24": F_inv_24,
                        "known_out_pos": known_out_pos,
                        "known_out_deps": known_out_deps,
                    })
    return specs


A3_2_SPECS = _build_a3_2_specs()
# Stack all F_inv_24 into (S, 24, 97) for super-fast vectorized matmul!
_A3_2_FINV_TENSOR = np.stack([s["F_inv_24"] for s in A3_2_SPECS], axis=0)  # (280, 24, 97)
# Filter specs that have >= 12 known output positions for StackAdd-then-Key
_A3_2_STK_INDICES = [i for i, s in enumerate(A3_2_SPECS) if len(s["known_out_pos"]) >= 12]


def run_a3_2(ct_by_alpha: dict[str, np.ndarray]) -> dict[str, Any]:
    """Run Part A3.2: Accordion stacked layer addition x periodic sub p=1..16."""
    S = len(A3_2_SPECS)
    best_kts = (-1, {})  # Key-then-StackAdd (24 constraints)
    best_stk = (-1, {})  # StackAdd-then-Key (>= 12 constraints)
    exact_hits = []
    configs_checked = S * 6 * 16 + len(_A3_2_STK_INDICES) * 6 * 16

    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        c_arr = ct_by_alpha[aname]
        p_crib = np.array([idx[CRIB_CHARS[i]] for i in CRIB_POSITIONS], dtype=np.int16)

        # Order 1: Key-then-StackAdd -> V_crib = (F_inv_24 @ C) % 26 for all S specs at once!
        v_mat = np.einsum("sij,j->si", _A3_2_FINV_TENSOR, c_arr) % 26  # (S, 24)
        for mode in MODES:
            key_mat = sub_recover_key_arr(v_mat, p_crib[None, :], mode)
            m, r, p = _vectorized_periodic_max_fixed_pos(key_mat, max_p=16)
            if m > best_kts[0]:
                _, key = best_periodic_key_fit(CRIB_POSITIONS, key_mat[r].tolist(), p)
                best_kts = (m, {
                    "alphabet": aname, "mode": mode, "order": "key_then_stackadd",
                    "spec_label": A3_2_SPECS[r]["label"], "spec_idx": r,
                    "period": p, "matches": m, "total": 24, "key": key,
                })
            if m == 24:
                _, key = best_periodic_key_fit(CRIB_POSITIONS, key_mat[r].tolist(), p)
                exact_hits.append({
                    "alphabet": aname, "mode": mode, "order": "key_then_stackadd",
                    "spec_label": A3_2_SPECS[r]["label"], "period": p, "key": key,
                })

        # Order 2: StackAdd-then-Key (for specs with >= 12 known output positions)
        for s_idx in _A3_2_STK_INDICES:
            spec = A3_2_SPECS[s_idx]
            opos = spec["known_out_pos"]
            tot = len(opos)
            u_vals = np.array([
                sum(idx[CRIB_CHARS[dp]] * coeff for dp, coeff in deps) % 26
                for deps in spec["known_out_deps"]
            ], dtype=np.int16)
            c_sub = c_arr[opos]
            for mode in MODES:
                rk = sub_recover_key_arr(c_sub, u_vals, mode).tolist()
                for p in range(1, 17):
                    if p >= tot:
                        continue  # skip vacuous p >= tot
                    m, key = best_periodic_key_fit(opos, rk, p)
                    # Score by (m - p) or ratio m/tot, tie-break by m
                    cur_best_ratio = (best_stk[0] / best_stk[1]["total"]) if best_stk[0] >= 0 else -1.0
                    if (m / tot, m) > (cur_best_ratio, best_stk[0]):
                        best_stk = (m, {
                            "alphabet": aname, "mode": mode, "order": "stackadd_then_key",
                            "spec_label": spec["label"], "spec_idx": s_idx,
                            "period": p, "matches": m, "total": tot, "key": key,
                        })
                    if m == tot:
                        exact_hits.append({
                            "alphabet": aname, "mode": mode, "order": "stackadd_then_key",
                            "spec_label": spec["label"], "period": p, "key": key, "total": tot,
                        })

    return {
        "specs_count": S,
        "stk_specs_count": len(_A3_2_STK_INDICES),
        "configs_checked": configs_checked,
        "best_kts_matches": best_kts[0],
        "best_kts_info": best_kts[1],
        "best_stk_matches": best_stk[0],
        "best_stk_info": best_stk[1],
        "exact_hits": exact_hits,
    }


# ---------------------------------------------------------------------------
# Planted Synthetic Positive Tests (100% recovery assertions)
# ---------------------------------------------------------------------------

def make_synthetic_plaintext() -> str:
    """Create a 97-char realistic English plaintext with K4's exact cribs embedded."""
    base = (
        "ITWASTOTALLYINVISIBLE"
        "EASTNORTHEAST"
        "SLOWLYDESPARATLYSLOWLYTHEREMA"
        "BERLINCLOCK"
        "SHADOWFORCESLUCIDMEMORY"
    )
    assert len(base) == 97
    for pos, ch in CRIB_CHARS.items():
        assert base[pos] == ch
    return base


def run_synthetic_tests() -> dict[str, Any]:
    pt_str = make_synthetic_plaintext()
    results = {}

    # 1. Part A1.1: Planted 2x2 affine mod 26 on M=96 (STD) and D=42 (KRYPTOS)
    for tag, alpha_name, pairs, A, b in [
        ("A1.1_M96_STD", "STD", M96_ALL_PAIRS, (3, 5, 2, 7), (11, 19)),  # det=11 (coprime to 26)
        ("A1.1_D42_KRY", "KRYPTOS", [(i, (i + 42) % N) for i in range(42)], (5, 3, 4, 7), (4, 17)),  # det=23
    ]:
        alpha = ALPHABETS[alpha_name]
        p_arr = text_to_arr(pt_str, alpha)
        c_arr = encrypt_2x2_affine(p_arr, pairs, A, b)
        ct_str = arr_to_text(c_arr, alpha)
        ct_map = {an: text_to_arr(ct_str, al) for an, al in ALPHABETS.items()}
        res = run_a1_1(ct_map, compute_partial=(tag == "A1.1_M96_STD"))
        found = [
            h for h in res["exact_hits"]
            if h["alphabet"] == alpha_name and h["sample_solution"]["A"] == A and h["sample_solution"]["b"] == b
        ]
        assert len(found) >= 1, f"{tag} failed to recover exact (A, b)!"
        rec_p = arr_to_text(decrypt_2x2_affine(c_arr, pairs, A, b), alpha)
        assert rec_p == pt_str, f"{tag} decryption mismatch!"
        results[tag] = "PASS (exact A,b + 97/97 PT recovered)"

    # 2. Part A1.2: Planted Feistel folding (shared p=7, and independent p=5)
    for tag, shared, per in [("A1.2_shared_p7", True, 7), ("A1.2_indep_p5", False, 5)]:
        alpha = ALPHABETS["KRYPTOS"]
        p_arr = text_to_arr(pt_str, alpha)
        signs = (1, -1, -1, 1)
        kL = np.array([3, 14, 7, 22, 9, 1, 18][:per], dtype=np.int16)
        kR = kL if shared else np.array([11, 5, 24, 8, 16][:per], dtype=np.int16)
        c_arr = feistel_encrypt(p_arr, M96_ALL_PAIRS, signs, "LR", kL, kR, shared_key=shared)
        ct_str = arr_to_text(c_arr, alpha)
        ct_map = {an: text_to_arr(ct_str, al) for an, al in ALPHABETS.items()}
        res = run_a1_2(ct_map)
        if shared:
            assert res["best_shared_matches"] == 22, f"{tag} failed: {res['best_shared_matches']}"
            hit = [h for h in res["exact_hits_shared"] if h["alphabet"] == "KRYPTOS" and h["period"] == per and h["signs"] == signs and h["direction"] == "LR"]
            assert hit, f"{tag} exact hit missing!"
            rec_k = np.array(hit[0]["key"], dtype=np.int16)
            rec_p = arr_to_text(feistel_decrypt(c_arr, M96_ALL_PAIRS, signs, "LR", rec_k, rec_k, True), alpha)
        else:
            assert res["best_indep_matches"] == 22, f"{tag} failed: {res['best_indep_matches']}"
            hit = [h for h in res["exact_hits_indep"] if h["alphabet"] == "KRYPTOS" and h["period"] == per and h["signs"] == signs and h["direction"] == "LR"]
            assert hit, f"{tag} exact hit missing!"
            rec_p = arr_to_text(
                feistel_decrypt(c_arr, M96_ALL_PAIRS, signs, "LR", np.array(hit[0]["kL"]), np.array(hit[0]["kR"]), False),
                alpha,
            )
        assert rec_p == pt_str, f"{tag} decryption mismatch!"
        results[tag] = "PASS (22/22 exact + 97/97 PT recovered)"

    # 3. Part A1.3: Planted Tableau self-folding
    alpha = ALPHABETS["STD"]
    p_arr = text_to_arr(pt_str, alpha)
    sub_key = np.array([10, 17, 24, 15, 19, 14], dtype=np.int16)  # p=6
    c_arr = tableau_self_fold_encrypt(p_arr, "first_keys_second", "PT", "beau", 5, "vig", sub_key)
    ct_str = arr_to_text(c_arr, alpha)
    ct_map = {an: text_to_arr(ct_str, al) for an, al in ALPHABETS.items()}
    res = run_a1_3(ct_map)
    hit = [
        h for h in res["exact_hits"]
        if h["alphabet"] == "STD" and h["direction"] == "first_keys_second"
        and h["key_source"] == "PT" and h["fold_mode"] == "beau" and h["fold_offset"] == 5
        and h["sub_mode"] == "vig" and h["period"] == 6
    ]
    assert hit, f"A1.3 synthetic failed! exact_hits={res['exact_hits']}"
    rec_p = arr_to_text(
        tableau_self_fold_decrypt(c_arr, "first_keys_second", "PT", "beau", 5, "vig", np.array(hit[0]["key"])),
        alpha,
    )
    assert rec_p == pt_str, "A1.3 decryption mismatch!"
    results["A1.3_tableau_self_fold"] = "PASS (11/11 fold + 13/13 sub + 97/97 PT recovered)"

    # 4. Part A2: Planted Mirror-Pair Mixing (both orders)
    for tag, fname, order, aname, mode, key_list in [
        ("A2_fold_then_key", "swap_add_L", "fold_then_key", "KRYPTOS", "beau", [2, 9, 14, 21, 5, 17, 0, 12]),
        ("A2_key_then_fold", "unimod_1", "key_then_fold", "STD", "vig", [7, 19, 3, 25, 11, 4, 16, 20, 8]),
    ]:
        alpha = ALPHABETS[aname]
        p_arr = text_to_arr(pt_str, alpha)
        k_arr = np.array(key_list, dtype=np.int16)
        c_arr = a2_encrypt(p_arr, fname, order, mode, k_arr)
        ct_str = arr_to_text(c_arr, alpha)
        ct_map = {an: text_to_arr(ct_str, al) for an, al in ALPHABETS.items()}
        res = run_a2(ct_map)
        hit = [
            h for h in res["exact_hits"]
            if h["alphabet"] == aname and h["fold"] == fname and h["order"] == order
            and h["mode"] == mode and h["period"] == len(key_list)
        ]
        assert hit, f"{tag} failed!"
        rec_p = arr_to_text(a2_decrypt(c_arr, fname, order, mode, np.array(hit[0]["key"])), alpha)
        assert rec_p == pt_str, f"{tag} decryption mismatch!"
        results[tag] = f"PASS (100% crib match + 97/97 PT recovered)"

    # 5. Part A3.1: Planted 4-fold Accordion Piercing Transposition (both orders)
    for tag, order, aname, mode, key_list in [
        ("A3.1_sub_then_trans", "sub_then_trans", "KRYPTOS", "vig", [4, 11, 22, 8, 19, 3, 15, 25, 7, 13, 1]),
        ("A3.1_trans_then_sub", "trans_then_sub", "STD", "var", [9, 2, 18, 24, 6, 14, 20, 5, 12]),
    ]:
        alpha = ALPHABETS[aname]
        p_arr = text_to_arr(pt_str, alpha)
        k_arr = np.array(key_list, dtype=np.int16)
        perm_label = "k4_fixed_crease_LR_snake_TD_fwd"
        perm = dict(A3_1_PERMS)[perm_label]
        if order == "sub_then_trans":
            c_arr = sub_encrypt_arr(p_arr, k_arr, mode)[perm]
        else:
            c_arr = sub_encrypt_arr(p_arr[perm], k_arr, mode)
        ct_str = arr_to_text(c_arr, alpha)
        ct_map = {an: text_to_arr(ct_str, al) for an, al in ALPHABETS.items()}
        res = run_a3_1(ct_map)
        assert res["best_matches"] == 24, f"{tag} failed: best={res['best_matches']}"
        hit = [
            h for h in res["exact_hits"]
            if h["alphabet"] == aname and h["mode"] == mode and h["order"] == order
            and h["perm_label"] == perm_label and h["period"] == len(key_list)
        ]
        assert hit, f"{tag} exact hit missing!"
        inv_p = invert_perm(perm.tolist())
        rec_k = np.array(hit[0]["key"], dtype=np.int16)
        if order == "sub_then_trans":
            rec_p = arr_to_text(sub_decrypt_arr(c_arr[inv_p], rec_k, mode), alpha)
        else:
            rec_p = arr_to_text(sub_decrypt_arr(c_arr, rec_k, mode)[inv_p], alpha)
        assert rec_p == pt_str, f"{tag} decryption mismatch!"
        results[tag] = "PASS (24/24 exact + 97/97 PT recovered)"

    # 6. Part A3.2: Planted Accordion Stacked Layer Addition (both orders)
    for tag, spec_label, order, aname, mode, key_list in [
        ("A3.2_key_then_stackadd", "k3_fixed_crease_cumsum_down_pierce", "key_then_stackadd", "STD", "beau", [5, 13, 21, 2, 17, 9, 24, 6, 11]),
        ("A3.2_stackadd_then_key", "k2_fixed_crease_cumsum_down_unfold", "stackadd_then_key", "KRYPTOS", "vig", [8, 19, 4, 23, 12, 7, 15]),
    ]:
        alpha = ALPHABETS[aname]
        p_arr = text_to_arr(pt_str, alpha)
        k_arr = np.array(key_list, dtype=np.int16)
        spec = [s for s in A3_2_SPECS if s["label"] == spec_label][0]
        if order == "key_then_stackadd":
            v = sub_encrypt_arr(p_arr, k_arr, mode)
            c_arr = stack_add_transform(v, spec["grid"], spec["op"], spec["readout"], inverse=False)
        else:
            u = stack_add_transform(p_arr, spec["grid"], spec["op"], spec["readout"], inverse=False)
            c_arr = sub_encrypt_arr(u, k_arr, mode)
        ct_str = arr_to_text(c_arr, alpha)
        ct_map = {an: text_to_arr(ct_str, al) for an, al in ALPHABETS.items()}
        res = run_a3_2(ct_map)
        hit = [
            h for h in res["exact_hits"]
            if h["alphabet"] == aname and h["mode"] == mode and h["order"] == order
            and h["spec_label"] == spec_label and h["period"] == len(key_list)
        ]
        assert hit, f"{tag} failed! exact_hits={res['exact_hits']}"
        rec_k = np.array(hit[0]["key"], dtype=np.int16)
        if order == "key_then_stackadd":
            rec_v = stack_add_transform(c_arr, spec["grid"], spec["op"], spec["readout"], inverse=True)
            rec_p = arr_to_text(sub_decrypt_arr(rec_v, rec_k, mode), alpha)
        else:
            rec_u = sub_decrypt_arr(c_arr, rec_k, mode)
            rec_p = arr_to_text(stack_add_transform(rec_u, spec["grid"], spec["op"], spec["readout"], inverse=True), alpha)
        assert rec_p == pt_str, f"{tag} decryption mismatch!"
        results[tag] = "PASS (100% exact + 97/97 PT recovered)"

    return results


# ---------------------------------------------------------------------------
# Reconstruct Best K4 Candidates & Compute Non-Crib IoC / Bigram Score
# ---------------------------------------------------------------------------

def evaluate_best_k4_candidates(
    k4_ct_map: dict[str, np.ndarray],
    res_a1_1: dict[str, Any],
    res_a1_2: dict[str, Any],
    res_a1_3: dict[str, Any],
    res_a2: dict[str, Any],
    res_a3_1: dict[str, Any],
    res_a3_2: dict[str, Any],
) -> dict[str, Any]:
    out = {}

    # A1.1 best M=96 partial candidate
    info = res_a1_1["best_m96_info"]
    if info:
        alpha = ALPHABETS[info["alphabet"]]
        pt = arr_to_text(decrypt_2x2_affine(k4_ct_map[info["alphabet"]], M96_ALL_PAIRS, info["A"], info["b"]), alpha)
        out["A1.1_best_m96"] = {"plaintext": pt, **non_crib_metrics(pt)}

    # A1.2 best shared Feistel candidate
    info = res_a1_2["best_shared_info"]
    if info:
        alpha = ALPHABETS[info["alphabet"]]
        k = np.array(info["key"], dtype=np.int16)
        pt = arr_to_text(feistel_decrypt(k4_ct_map[info["alphabet"]], M96_ALL_PAIRS, info["signs"], info["direction"], k, k, True), alpha)
        out["A1.2_best_shared"] = {"plaintext": pt, **non_crib_metrics(pt)}

    # A1.3 best combined Tableau self-fold candidate
    info = res_a1_3["best_m96_combined_info"]
    if info:
        alpha = ALPHABETS[info["alphabet"]]
        k = np.array(info["key"], dtype=np.int16)
        pt = arr_to_text(
            tableau_self_fold_decrypt(
                k4_ct_map[info["alphabet"]], info["direction"], info["key_source"],
                info["fold_mode"], info["fold_offset"], info["sub_mode"], k,
            ),
            alpha,
        )
        out["A1.3_best_combined"] = {"plaintext": pt, **non_crib_metrics(pt)}

    # A2 best Key-then-Fold and Fold-then-Key
    for key_name, info in [("A2_best_ktf", res_a2["best_ktf_info"]), ("A2_best_ftk", res_a2["best_ftk_info"])]:
        if info:
            alpha = ALPHABETS[info["alphabet"]]
            k = np.array(info["key"], dtype=np.int16)
            pt = arr_to_text(a2_decrypt(k4_ct_map[info["alphabet"]], info["fold"], info["order"], info["mode"], k), alpha)
            out[key_name] = {"plaintext": pt, **non_crib_metrics(pt)}

    # A3.1 best accordion piercing
    info = res_a3_1["best_info"]
    if info:
        alpha = ALPHABETS[info["alphabet"]]
        k = np.array(info["key"], dtype=np.int16)
        perm = A3_1_PERMS[info["perm_idx"]][1]
        inv_p = invert_perm(perm.tolist())
        c_arr = k4_ct_map[info["alphabet"]]
        if info["order"] == "sub_then_trans":
            pt = arr_to_text(sub_decrypt_arr(c_arr[inv_p], k, info["mode"]), alpha)
        else:
            pt = arr_to_text(sub_decrypt_arr(c_arr, k, info["mode"])[inv_p], alpha)
        out["A3.1_best"] = {"plaintext": pt, **non_crib_metrics(pt)}

    # A3.2 best Key-then-StackAdd and StackAdd-then-Key
    for key_name, info in [("A3.2_best_kts", res_a3_2["best_kts_info"]), ("A3.2_best_stk", res_a3_2["best_stk_info"])]:
        if info:
            alpha = ALPHABETS[info["alphabet"]]
            k = np.array(info["key"], dtype=np.int16)
            spec = A3_2_SPECS[info["spec_idx"]]
            c_arr = k4_ct_map[info["alphabet"]]
            if info["order"] == "key_then_stackadd":
                v = stack_add_transform(c_arr, spec["grid"], spec["op"], spec["readout"], inverse=True)
                pt = arr_to_text(sub_decrypt_arr(v, k, info["mode"]), alpha)
            else:
                u = sub_decrypt_arr(c_arr, k, info["mode"])
                pt = arr_to_text(stack_add_transform(u, spec["grid"], spec["op"], spec["readout"], inverse=True), alpha)
            out[key_name] = {"plaintext": pt, **non_crib_metrics(pt)}

    return out


# ---------------------------------------------------------------------------
# 200-Trial Shuffled Negative Control
# ---------------------------------------------------------------------------

def summarize_null(k4_val: float, null_vals: list[float]) -> dict[str, Any]:
    arr = np.array(null_vals, dtype=np.float64)
    p_emp = float(np.mean(arr >= k4_val))
    return {
        "k4": k4_val,
        "null_mean": round(float(np.mean(arr)), 4),
        "null_std": round(float(np.std(arr)), 4),
        "null_p95": round(float(np.percentile(arr, 95)), 4),
        "null_max": float(np.max(arr)),
        "p_value_ge_k4": round(p_emp, 4),
    }


def run_negative_controls(
    n_trials: int,
    k4_results: dict[str, Any],
    seed: int = 20261206,
) -> dict[str, Any]:
    rng = random.Random(seed)
    chars = list(K4_CIPHERTEXT)

    null_a1_1_exact: list[float] = []
    null_a1_1_m96_pairs: list[float] = []
    null_a1_1_m96_coords: list[float] = []
    null_a1_2_shared: list[float] = []
    null_a1_2_indep: list[float] = []
    null_a1_3_fold0: list[float] = []
    null_a1_3_fold_any: list[float] = []
    null_a1_3_comb: list[float] = []
    null_a2_ktf: list[float] = []
    null_a2_ftk: list[float] = []
    null_a3_1: list[float] = []
    null_a3_2_kts: list[float] = []
    null_a3_2_stk_ratio: list[float] = []

    for _ in range(n_trials):
        shuf = chars[:]
        rng.shuffle(shuf)
        shuf_str = "".join(shuf)
        ct_map = {an: text_to_arr(shuf_str, al) for an, al in ALPHABETS.items()}

        r11 = run_a1_1(ct_map, compute_partial=True)
        null_a1_1_exact.append(r11["exact_hit_count"])
        null_a1_1_m96_pairs.append(r11["best_m96_pair_matches"])
        null_a1_1_m96_coords.append(r11["best_m96_coord_matches"])

        r12 = run_a1_2(ct_map)
        null_a1_2_shared.append(r12["best_shared_matches"])
        null_a1_2_indep.append(r12["best_indep_matches"])

        r13 = run_a1_3(ct_map)
        null_a1_3_fold0.append(r13["best_m96_fold_0_matches"])
        null_a1_3_fold_any.append(r13["best_m96_fold_any_off_matches"])
        null_a1_3_comb.append(r13["best_m96_combined_matches"])

        r2 = run_a2(ct_map)
        null_a2_ktf.append(r2["best_ktf_matches"])
        null_a2_ftk.append(r2["best_ftk_matches"])

        r31 = run_a3_1(ct_map)
        null_a3_1.append(r31["best_matches"])

        r32 = run_a3_2(ct_map)
        null_a3_2_kts.append(r32["best_kts_matches"])
        null_a3_2_stk_ratio.append(r32["best_stk_matches"] / r32["best_stk_info"]["total"])

    k4_stk_ratio = k4_results["A3.2"]["best_stk_matches"] / k4_results["A3.2"]["best_stk_info"]["total"]
    return {
        "n_trials": n_trials,
        "seed": seed,
        "A1.1_exact_hits": summarize_null(k4_results["A1.1"]["exact_hit_count"], null_a1_1_exact),
        "A1.1_m96_pair_matches": summarize_null(k4_results["A1.1"]["best_m96_pair_matches"], null_a1_1_m96_pairs),
        "A1.1_m96_coord_matches": summarize_null(k4_results["A1.1"]["best_m96_coord_matches"], null_a1_1_m96_coords),
        "A1.2_feistel_shared": summarize_null(k4_results["A1.2"]["best_shared_matches"], null_a1_2_shared),
        "A1.2_feistel_indep": summarize_null(k4_results["A1.2"]["best_indep_matches"], null_a1_2_indep),
        "A1.3_fold_off0": summarize_null(k4_results["A1.3"]["best_m96_fold_0_matches"], null_a1_3_fold0),
        "A1.3_fold_any_off": summarize_null(k4_results["A1.3"]["best_m96_fold_any_off_matches"], null_a1_3_fold_any),
        "A1.3_combined": summarize_null(k4_results["A1.3"]["best_m96_combined_matches"], null_a1_3_comb),
        "A2_key_then_fold": summarize_null(k4_results["A2"]["best_ktf_matches"], null_a2_ktf),
        "A2_fold_then_key": summarize_null(k4_results["A2"]["best_ftk_matches"], null_a2_ftk),
        "A3.1_accordion_pierce": summarize_null(k4_results["A3.1"]["best_matches"], null_a3_1),
        "A3.2_key_then_stackadd": summarize_null(k4_results["A3.2"]["best_kts_matches"], null_a3_2_kts),
        "A3.2_stackadd_then_key_ratio": summarize_null(round(k4_stk_ratio, 4), null_a3_2_stk_ratio),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment A: Folding & Mirror-Pair Cipher ===")

    # Step 1: Planted Synthetic Positive Tests
    t_syn = time.perf_counter()
    syn_results = run_synthetic_tests()
    dt_syn = time.perf_counter() - t_syn
    print(f"[Synthetic Positive Tests] ALL PASSED in {dt_syn:.2f}s")
    for k, v in syn_results.items():
        print(f"  - {k}: {v}")

    # Step 2: Run K4 Exact Verification
    t_k4 = time.perf_counter()
    k4_ct_map = {an: text_to_arr(K4_CIPHERTEXT, al) for an, al in ALPHABETS.items()}
    res_a1_1 = run_a1_1(k4_ct_map, compute_partial=True)
    res_a1_2 = run_a1_2(k4_ct_map)
    res_a1_3 = run_a1_3(k4_ct_map)
    res_a2 = run_a2(k4_ct_map)
    res_a3_1 = run_a3_1(k4_ct_map)
    res_a3_2 = run_a3_2(k4_ct_map)
    dt_k4 = time.perf_counter() - t_k4
    print(f"[K4 Scan] Completed in {dt_k4:.2f}s")

    k4_results = {
        "A1.1": res_a1_1,
        "A1.2": res_a1_2,
        "A1.3": res_a1_3,
        "A2": res_a2,
        "A3.1": res_a3_1,
        "A3.2": res_a3_2,
    }

    # Step 3: Evaluate Non-Crib IoC and English Bigram for Best K4 Candidates
    cand_metrics = evaluate_best_k4_candidates(
        k4_ct_map, res_a1_1, res_a1_2, res_a1_3, res_a2, res_a3_1, res_a3_2
    )

    # Step 4: 200-Trial Shuffled Negative Control
    t_null = time.perf_counter()
    null_results = run_negative_controls(200, k4_results, seed=20261206)
    dt_null = time.perf_counter() - t_null
    print(f"[200-Trial Negative Control] Completed in {dt_null:.2f}s")

    total_time = time.perf_counter() - t0
    print(f"[Total Runtime] {total_time:.2f}s")

    # Summary print
    print("\n--- K4 vs 200-Shuffle Negative Control ---")
    for metric, stats in null_results.items():
        if isinstance(stats, dict):
            print(
                f"  {metric:30s}: K4={stats['k4']} | "
                f"null={stats['null_mean']}±{stats['null_std']} (max={stats['null_max']}) | "
                f"p={stats['p_value_ge_k4']}"
            )

    print("\n--- Best K4 Candidate Non-Crib Metrics ---")
    for name, m in cand_metrics.items():
        print(
            f"  {name:20s}: non_crib_ioc={m['non_crib_ioc']:.5f}, "
            f"non_crib_bigram={m['non_crib_bigram']:.4f} | {m['plaintext'][:40]}..."
        )

    out_path = Path(__file__).resolve().parent / "exp_a_results.json"
    payload = {
        "experiment": "Exp A: Folding & Mirror-Pair Cipher",
        "runtime_seconds": {
            "synthetic_tests": round(dt_syn, 3),
            "k4_scan": round(dt_k4, 3),
            "negative_control_200": round(dt_null, 3),
            "total": round(total_time, 3),
        },
        "search_scale": {
            "A1.1_valid_M_D_configs_K_ge_4": len(A1_CONFIGS),
            "A1.1_total_checks": res_a1_1["configs_checked"],
            "A1.2_feistel_configs": res_a1_2["configs_checked"],
            "A1.3_tableau_configs": res_a1_3["configs_checked"],
            "A2_mirror_mix_configs": res_a2["configs_checked"],
            "A3.1_unique_accordion_perms": res_a3_1["unique_perms"],
            "A3.1_total_checks": res_a3_1["configs_checked"],
            "A3.2_stackadd_specs": res_a3_2["specs_count"],
            "A3.2_total_checks": res_a3_2["configs_checked"],
            "grand_total_configs": (
                res_a1_1["configs_checked"]
                + res_a1_2["configs_checked"]
                + res_a1_3["configs_checked"]
                + res_a2["configs_checked"]
                + res_a3_1["configs_checked"]
                + res_a3_2["configs_checked"]
            ),
        },
        "synthetic_positive_tests": syn_results,
        "k4_results": k4_results,
        "best_k4_candidate_metrics": cand_metrics,
        "negative_control_200": null_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
