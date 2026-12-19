"""Milestone 3: Non-English Plaintext Profile & English-Free Structural Search for K4.

Tests the blindspot hypothesis:
"What if K4's 73 non-crib characters are reversed English, German, X-delimited
telegraphic/coordinate text, or a language-agnostic structured/repetitive format
that caused standard English-guided searches to discard the true solution?"

Three parts:
  Part A: Exhaustive / broad re-evaluation of existing candidate spaces
          (single-layer periodic p=1..26, physical 4x31 routes, K3-style routes,
          columnar transposition w=2..7 all permutations x p=2..12, and reversed
          97-char K4 ciphertext) using 4 non-English profiles.
  Part B: English-free Simulated Annealing for wide columnar (w=8..14) and
          24-column Weltzeituhr (4x24+1) transpositions, plus one-sided holdout
          prediction (fit BERLINCLOCK only -> predict EASTNORTHEAST).
  Part C: Synthetic positive controls (with strict assertions) and 100-shuffle
          strictly matched-budget negative controls (z-score & empirical p-values).
"""

from __future__ import annotations

import itertools
import json
import math
import random
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import vigenere_encrypt
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

N_LEN = 97
NON_CRIB_SPANS = ((0, 21), (34, 63), (74, 97))
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
BERLIN_POS = np.array(list(range(63, 74)), dtype=np.int32)
ENE_POS = np.array(list(range(21, 34)), dtype=np.int32)

# Reversed-plaintext mirrored crib positions (if entire 97-char PT was reversed)
MIRROR_CRIB_CHARS: dict[int, str] = {
    N_LEN - 1 - idx: ch for idx, ch in CRIB_CHARS.items()
}
MIRROR_CRIB_POS = np.array(sorted(MIRROR_CRIB_CHARS.keys()), dtype=np.int32)

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}
KRY_TO_STD = np.array([STD_MAP[ch] for ch in KRYPTOS_ALPHABET], dtype=np.int32)


def str_to_arr(text: str, alpha_map: dict[str, int] = STD_MAP) -> np.ndarray:
    return np.array([alpha_map[ch] for ch in text], dtype=np.int32)


def arr_to_str(arr: np.ndarray, alphabet: str = STD_ALPHABET) -> str:
    return "".join(alphabet[int(x)] for x in arr)


# ---------------------------------------------------------------------------
# 1. Four Non-English Scoring Profiles (+ Forward English Reference)
# ---------------------------------------------------------------------------

ENGLISH_MONO = {
    "A": 8.167, "B": 1.492, "C": 2.782, "D": 4.253, "E": 12.702,
    "F": 2.228, "G": 2.015, "H": 6.094, "I": 6.966, "J": 0.153,
    "K": 0.772, "L": 4.025, "M": 2.406, "N": 6.749, "O": 7.507,
    "P": 1.929, "Q": 0.095, "R": 5.987, "S": 6.327, "T": 9.056,
    "U": 2.758, "V": 0.978, "W": 2.360, "X": 0.150, "Y": 1.974,
    "Z": 0.074,
}

ENGLISH_BIGRAMS_PCT: dict[str, float] = {
    "TH": 3.56, "HE": 3.07, "IN": 2.43, "ER": 2.05, "AN": 1.99,
    "RE": 1.85, "ON": 1.76, "AT": 1.49, "EN": 1.45, "ND": 1.35,
    "TI": 1.34, "ES": 1.34, "OR": 1.28, "TE": 1.20, "OF": 1.17,
    "ED": 1.17, "IS": 1.13, "IT": 1.12, "AL": 1.09, "AR": 1.07,
    "ST": 1.05, "TO": 1.04, "NT": 1.04, "NG": 0.95, "SE": 0.93,
    "HA": 0.93, "AS": 0.87, "OU": 0.87, "IO": 0.83, "LE": 0.83,
    "VE": 0.83, "CO": 0.79, "ME": 0.79, "DE": 0.76, "HI": 0.76,
    "RI": 0.73, "RO": 0.73, "IC": 0.70, "NE": 0.69, "EA": 0.69,
    "RA": 0.69, "CE": 0.65, "LI": 0.62, "CH": 0.60, "LL": 0.58,
    "BE": 0.58, "MA": 0.57, "SI": 0.55, "OM": 0.55, "UR": 0.54,
    "CA": 0.54, "EL": 0.53, "TA": 0.53, "LA": 0.53, "NS": 0.51,
    "DI": 0.50, "FO": 0.49, "HO": 0.48, "PE": 0.48, "EC": 0.48,
    "PR": 0.47, "NO": 0.46, "CT": 0.46, "US": 0.45, "AC": 0.45,
    "OT": 0.44, "IL": 0.43, "TR": 0.43, "LY": 0.42, "NC": 0.42,
    "ET": 0.41, "UT": 0.41, "SS": 0.41, "SO": 0.40, "RS": 0.40,
    "UN": 0.39, "LO": 0.39, "WA": 0.39, "GE": 0.38, "IE": 0.38,
    "WH": 0.38, "EE": 0.38, "WI": 0.37, "EM": 0.37, "AD": 0.37,
    "OL": 0.36, "RT": 0.36, "PO": 0.36, "WE": 0.36, "NA": 0.35,
    "UL": 0.35, "NI": 0.34, "TS": 0.33, "MO": 0.33, "OW": 0.33,
    "PA": 0.32, "IM": 0.32, "MI": 0.32, "AI": 0.32, "SH": 0.31,
    "IR": 0.31, "SU": 0.31, "ID": 0.30, "OS": 0.29, "IV": 0.29,
    "IA": 0.29, "AM": 0.28, "FI": 0.28, "CI": 0.28, "VI": 0.27,
    "PL": 0.26, "IG": 0.26, "TU": 0.26, "EV": 0.26, "LD": 0.25,
    "RY": 0.25, "MP": 0.24, "FE": 0.24, "BL": 0.23, "AB": 0.23,
    "GH": 0.23, "TY": 0.23, "OP": 0.22, "WO": 0.22, "SA": 0.22,
    "AY": 0.22, "EX": 0.21, "KE": 0.21, "FR": 0.21, "OO": 0.21,
    "AV": 0.20, "AG": 0.20, "IF": 0.20, "AP": 0.20, "GR": 0.20,
    "OD": 0.20, "BO": 0.19, "SP": 0.19, "RD": 0.19, "DO": 0.19,
    "UC": 0.19, "BU": 0.19, "EI": 0.18, "OV": 0.18, "BY": 0.18,
    "RM": 0.18, "EP": 0.17, "TT": 0.17, "OC": 0.17, "FA": 0.17,
    "EF": 0.16, "CU": 0.16, "RN": 0.16, "SC": 0.16, "GI": 0.15,
    "DA": 0.15, "YO": 0.15, "CR": 0.15, "CL": 0.15, "DU": 0.15,
    "GA": 0.15, "QU": 0.15, "UG": 0.14, "AK": 0.14, "CK": 0.14,
}

GERMAN_MONO = {
    "E": 17.40, "N": 9.78, "I": 7.55, "S": 7.27, "R": 7.00,
    "A": 6.51, "T": 6.15, "D": 5.08, "H": 4.76, "U": 4.35,
    "L": 3.44, "C": 3.06, "G": 3.01, "M": 2.53, "O": 2.51,
    "B": 1.89, "W": 1.89, "F": 1.66, "K": 1.21, "Z": 1.13,
    "P": 0.79, "V": 0.67, "J": 0.27, "Y": 0.04, "X": 0.03,
    "Q": 0.02,
}

GERMAN_BIGRAMS_PCT: dict[str, float] = {
    "EN": 3.99, "ER": 3.90, "CH": 2.36, "DE": 2.31, "EI": 1.98,
    "TE": 1.98, "IN": 1.71, "ND": 1.68, "IE": 1.48, "GE": 1.45,
    "ST": 1.21, "NE": 1.19, "BE": 1.17, "ES": 1.17, "UN": 1.13,
    "RE": 1.11, "AN": 1.07, "HE": 1.07, "AU": 0.89, "NG": 0.87,
    "SE": 0.83, "IT": 0.82, "DI": 0.79, "IC": 0.78, "SC": 0.77,
    "LE": 0.73, "DA": 0.72, "NS": 0.71, "IS": 0.70, "RA": 0.69,
    "AL": 0.68, "RI": 0.67, "NA": 0.66, "LL": 0.65, "EL": 0.64,
    "LI": 0.63, "AR": 0.62, "AT": 0.61, "NI": 0.60, "SI": 0.59,
    "EM": 0.58, "ME": 0.57, "SO": 0.56, "US": 0.55, "VE": 0.54,
    "HA": 0.53, "TA": 0.52, "TR": 0.51, "UR": 0.50, "HT": 0.49,
    "ON": 0.48, "OR": 0.47, "NT": 0.46, "RO": 0.45, "EU": 0.44,
    "SS": 0.44, "LA": 0.43, "ED": 0.42, "CK": 0.41, "AS": 0.40,
    "WE": 0.39, "ZU": 0.39, "MI": 0.38, "WI": 0.38, "MA": 0.37,
    "AM": 0.36, "SP": 0.36, "NN": 0.35, "TZ": 0.35, "ET": 0.35,
    "VO": 0.34, "TI": 0.34, "IG": 0.34, "IM": 0.33, "KE": 0.33,
    "UM": 0.32, "HR": 0.32, "EG": 0.31, "SA": 0.31, "IL": 0.30,
    "ZE": 0.30, "RT": 0.30, "RS": 0.29, "EB": 0.29, "WA": 0.28,
    "RU": 0.28, "TS": 0.28, "AB": 0.27, "KO": 0.27, "NO": 0.27,
    "UE": 0.27, "AE": 0.26, "OE": 0.26, "OL": 0.26, "KA": 0.25,
    "FE": 0.25, "BI": 0.25, "BA": 0.24, "GA": 0.24, "AG": 0.24,
    "KL": 0.23, "KR": 0.23, "GR": 0.23, "PR": 0.23, "BR": 0.22,
    "FR": 0.22, "DR": 0.22, "PL": 0.21, "BL": 0.21, "FL": 0.21,
    "PF": 0.20, "RN": 0.20, "RD": 0.20, "RG": 0.19, "RK": 0.19,
    "RM": 0.19, "RL": 0.18, "LT": 0.18, "LD": 0.18, "LG": 0.18,
    "LK": 0.17, "LM": 0.17, "LS": 0.17, "LF": 0.17, "LB": 0.17,
    "AH": 0.25, "EH": 0.28, "IH": 0.22, "OH": 0.22, "UH": 0.20,
    "AC": 0.26, "EC": 0.24, "OC": 0.22, "UC": 0.22, "TT": 0.25,
    "MM": 0.22, "FF": 0.18, "PP": 0.15, "RR": 0.16, "EE": 0.20,
    "AA": 0.12, "OO": 0.10, "ZI": 0.20, "ZA": 0.18, "ZO": 0.14,
    "WO": 0.19, "WU": 0.17, "GL": 0.16, "GN": 0.15, "KN": 0.14,
    "QU": 0.08, "PH": 0.10, "TH": 0.12, "SH": 0.06,
}


def build_bigram_matrix(
    bigrams_pct: dict[str, float], mono_pct: dict[str, float]
) -> np.ndarray:
    mat = np.zeros((26, 26), dtype=np.float64)
    for i, a in enumerate(STD_ALPHABET):
        pa = mono_pct[a] / 100.0
        for j, b in enumerate(STD_ALPHABET):
            pb = mono_pct[b] / 100.0
            bg = a + b
            if bg in bigrams_pct:
                mat[i, j] = bigrams_pct[bg] / 100.0
            else:
                mat[i, j] = max(1e-6, 0.12 * pa * pb)
    mat /= mat.sum()
    return np.log(mat)


EN_BG_MAT = build_bigram_matrix(ENGLISH_BIGRAMS_PCT, ENGLISH_MONO)
REV_EN_BG_MAT = EN_BG_MAT.T.copy()
DE_BG_MAT = build_bigram_matrix(GERMAN_BIGRAMS_PCT, GERMAN_MONO)

NC_BG_LEFT = np.array(
    [i for a, b in NON_CRIB_SPANS for i in range(a, b - 1)], dtype=np.int32
)
NC_BG_RIGHT = NC_BG_LEFT + 1

TELEGRAPH_TOKENS: list[tuple[str, float]] = [
    ("NORTH", 5.0), ("SOUTH", 5.0), ("EAST", 4.0), ("WEST", 4.0),
    ("DEGREE", 6.0), ("DEGREES", 6.5), ("POINT", 5.0), ("CLOCK", 5.0),
    ("BERLIN", 6.0), ("ZERO", 4.0), ("ONE", 2.5), ("TWO", 2.5),
    ("THREE", 5.0), ("FOUR", 4.0), ("FIVE", 4.0), ("SIX", 2.8),
    ("SEVEN", 5.0), ("EIGHT", 5.0), ("NINE", 4.0), ("TEN", 2.2),
    ("TWENTY", 5.5), ("THIRTY", 5.5), ("FORTY", 5.0), ("FIFTY", 5.0),
    ("SIXTY", 5.0), ("SEVENTY", 6.0), ("EIGHTY", 5.5), ("NINETY", 5.5),
    ("HUNDRED", 6.5), ("MINUTE", 5.5), ("SECOND", 5.5),
    ("LATITUDE", 7.0), ("LONGITUDE", 7.5), ("LAYER", 4.5),
    ("SHADOW", 5.5), ("LIGHT", 4.5), ("TIME", 3.5), ("WALL", 3.5),
    ("GATE", 3.5), ("TOWER", 4.5), ("GRAD", 4.0), ("NORD", 4.0),
    ("SUD", 2.5), ("OST", 2.5), ("UHR", 3.0), ("PUNKT", 5.0),
    ("STOP", 3.5), ("DEG", 2.5), ("MIN", 2.2), ("SEC", 2.2),
    ("LAT", 2.2), ("LON", 2.2), ("POS", 2.2), ("LOC", 2.2),
    ("NNE", 2.5), ("ENE", 2.5), ("ESE", 2.5), ("SSE", 2.5),
    ("SSW", 2.5), ("WSW", 2.5), ("WNW", 2.5), ("NNW", 2.5),
]
VOWELS = set("AEIOU")


def score_fwd_en_arr(arr: np.ndarray) -> float:
    return float(EN_BG_MAT[arr[NC_BG_LEFT], arr[NC_BG_RIGHT]].mean())


def score_rev_en_arr(arr: np.ndarray) -> float:
    return float(REV_EN_BG_MAT[arr[NC_BG_LEFT], arr[NC_BG_RIGHT]].mean())


def score_german_arr(arr: np.ndarray) -> float:
    return float(DE_BG_MAT[arr[NC_BG_LEFT], arr[NC_BG_RIGHT]].mean())


def score_telegraph_text(pt: str) -> float:
    segs = [pt[a:b] for a, b in NON_CRIB_SPANS]
    nc = "".join(segs)
    n = len(nc)

    token_score = 0.0
    for seg in segs:
        for tok, wt in TELEGRAPH_TOKENS:
            cnt = seg.count(tok)
            if cnt:
                token_score += cnt * wt

    x_cnt = nc.count("X")
    x_ratio = x_cnt / n
    if x_cnt >= 2:
        x_density = 4.0 * math.exp(-((x_ratio - 0.11) / 0.065) ** 2)
        good_chunks = 0
        for seg in segs:
            parts = seg.split("X")
            if len(parts) > 1:
                for p in parts:
                    if 2 <= len(p) <= 9:
                        good_chunks += 1
        x_struct = min(good_chunks, 14) * 0.45
    else:
        x_density = 0.0
        x_struct = 0.0

    v_cnt = sum(1 for c in nc if c in VOWELS)
    v_ratio = v_cnt / n
    if 0.16 <= v_ratio <= 0.36:
        v_score = 1.0
    else:
        v_score = max(-2.0, 1.0 - 8.0 * min(abs(v_ratio - 0.16), abs(v_ratio - 0.36)))

    return token_score + x_density + x_struct + v_score


def score_lang_agnostic_text(pt: str) -> float:
    segs = [pt[a:b] for a, b in NON_CRIB_SPANS]
    nc = "".join(segs)
    n = len(nc)

    zlen = len(zlib.compress(nc.encode("ascii"), level=9))
    counts = Counter(nc)
    h1 = -sum((c / n) * math.log2(c / n) for c in counts.values())
    ioc = sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))

    bgs = [seg[i : i + 2] for seg in segs for i in range(len(seg) - 1)]
    tgs = [seg[i : i + 3] for seg in segs for i in range(len(seg) - 2)]
    rep2 = len(bgs) - len(set(bgs))
    rep3 = len(tgs) - len(set(tgs))

    return (
        (70.0 - zlen) * 0.5
        + (4.45 - h1) * 4.0
        + rep2 * 0.35
        + rep3 * 1.2
        + (ioc - 0.0385) * 40.0
    )


def score_all_profiles(pt: str) -> dict[str, float]:
    arr = str_to_arr(pt)
    return {
        "fwd_en_bigram": score_fwd_en_arr(arr),
        "rev_en_bigram": score_rev_en_arr(arr),
        "german_bigram": score_german_arr(arr),
        "telegraph_coord": score_telegraph_text(pt),
        "lang_agnostic_struct": score_lang_agnostic_text(pt),
    }


# ---------------------------------------------------------------------------
# 2. Cipher, Key-Fitting & Transposition Primitives
# ---------------------------------------------------------------------------

def make_columnar_perm(n: int, width: int, col_order: tuple[int, ...] | list[int]) -> np.ndarray:
    full_rows, rem = divmod(n, width)
    perm = np.empty(n, dtype=np.int32)
    idx = 0
    for c in col_order:
        col_len = full_rows + (1 if c < rem else 0)
        for r in range(col_len):
            perm[idx] = r * width + c
            idx += 1
    return perm


def invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def make_weltzeituhr_perm(col_order: list[int] | tuple[int, ...], anchor_end: bool = True) -> np.ndarray:
    perm = np.empty(N_LEN, dtype=np.int32)
    if anchor_end:
        for r in range(4):
            for new_c, old_c in enumerate(col_order):
                perm[r * 24 + new_c] = r * 24 + old_c
        perm[96] = 96
    else:
        perm[0] = 0
        for r in range(4):
            for new_c, old_c in enumerate(col_order):
                perm[1 + r * 24 + new_c] = 1 + r * 24 + old_c
    return perm


def generate_4x31_routes() -> list[tuple[str, np.ndarray]]:
    grid = np.full((4, 31), -1, dtype=np.int32)
    idx = 0
    for c in range(27, 31):
        grid[0, c] = idx
        idx += 1
    for r in range(1, 4):
        for c in range(31):
            grid[r, c] = idx
            idx += 1
    assert idx == 97

    routes: list[tuple[str, np.ndarray]] = []

    def add_route(name: str, seq: list[int]) -> None:
        arr = np.array(seq, dtype=np.int32)
        assert len(arr) == 97 and len(set(seq)) == 97
        routes.append((name, arr))
        routes.append((name + "_inv", invert_perm(arr)))

    for rev_r in (False, True):
        r_order = range(3, -1, -1) if rev_r else range(4)
        for rev_c in (False, True):
            for snake in (False, True):
                seq = []
                for step, r in enumerate(r_order):
                    c_rev = rev_c ^ (snake and (step % 2 == 1))
                    c_order = range(30, -1, -1) if c_rev else range(31)
                    for c in c_order:
                        if grid[r, c] >= 0:
                            seq.append(int(grid[r, c]))
                tag = f"4x31_row_r{'D' if not rev_r else 'U'}_c{'L' if not rev_c else 'R'}{'_snake' if snake else ''}"
                add_route(tag, seq)

    for rev_c in (False, True):
        c_order = range(30, -1, -1) if rev_c else range(31)
        for rev_r in (False, True):
            for snake in (False, True):
                seq = []
                for step, c in enumerate(c_order):
                    r_rev = rev_r ^ (snake and (step % 2 == 1))
                    r_order = range(3, -1, -1) if r_rev else range(4)
                    for r in r_order:
                        if grid[r, c] >= 0:
                            seq.append(int(grid[r, c]))
                tag = f"4x31_col_c{'L' if not rev_c else 'R'}_r{'D' if not rev_r else 'U'}{'_snake' if snake else ''}"
                add_route(tag, seq)

    for anti in (False, True):
        seq = []
        if not anti:
            for s in range(4 + 31 - 1):
                for r in range(4):
                    c = s - r
                    if 0 <= c < 31 and grid[r, c] >= 0:
                        seq.append(int(grid[r, c]))
        else:
            for diff in range(-30, 4):
                for r in range(4):
                    c = r - diff
                    if 0 <= c < 31 and grid[r, c] >= 0:
                        seq.append(int(grid[r, c]))
        add_route(f"4x31_{'antidiag' if anti else 'diag'}", seq)

    seen: set[bytes] = set()
    uniq: list[tuple[str, np.ndarray]] = []
    for name, arr in routes:
        key = arr.tobytes()
        if key not in seen:
            seen.add(key)
            uniq.append((name, arr))
    return uniq


def _rot_cw_grid(grid: list[list[int]]) -> list[list[int]]:
    rows = len(grid)
    cols = len(grid[0])
    return [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]


def _rot_ccw_grid(grid: list[list[int]]) -> list[list[int]]:
    rows = len(grid)
    cols = len(grid[0])
    return [[grid[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]


def generate_k3_analog_routes() -> list[tuple[str, np.ndarray]]:
    dims = [
        (4, 25), (5, 20), (7, 14), (8, 13), (9, 11), (10, 10),
        (11, 9), (13, 8), (14, 7), (20, 5), (25, 4),
    ]
    routes: list[tuple[str, np.ndarray]] = []
    seen: set[bytes] = set()

    def register(name: str, seq: list[int]) -> None:
        arr = np.array(seq, dtype=np.int32)
        assert len(arr) == N_LEN
        for nm, a in ((name, arr), (name + "_inv", invert_perm(arr))):
            b = a.tobytes()
            if b not in seen:
                seen.add(b)
                routes.append((nm, a))

    def rot_perm(r: int, c: int, cw: bool) -> list[int]:
        grid = [[-1] * c for _ in range(r)]
        for i in range(N_LEN):
            grid[i // c][i % c] = i
        g2 = _rot_cw_grid(grid) if cw else _rot_ccw_grid(grid)
        return [cell for row in g2 for cell in row if cell >= 0]

    for r, c in dims:
        for cw in (True, False):
            p = rot_perm(r, c, cw)
            register(f"k3_1rot_{r}x{c}_{'cw' if cw else 'ccw'}", p)

    k3_pairs = [
        ((7, 14), (14, 7)), ((8, 13), (13, 8)), ((10, 10), (10, 10)),
        ((4, 25), (25, 4)), ((5, 20), (20, 5)), ((9, 11), (11, 9)),
        ((7, 14), (8, 13)), ((8, 13), (7, 14)), ((10, 10), (7, 14)),
        ((14, 7), (8, 13)), ((4, 25), (7, 14)), ((5, 20), (10, 10)),
    ]
    for (r1, c1), (r2, c2) in k3_pairs:
        for cw1 in (True, False):
            p1 = rot_perm(r1, c1, cw1)
            for cw2 in (True, False):
                p2 = rot_perm(r2, c2, cw2)
                composed = [p1[idx] for idx in p2]
                register(
                    f"k3_2rot_{r1}x{c1}{'cw' if cw1 else 'ccw'}_{r2}x{c2}{'cw' if cw2 else 'ccw'}",
                    composed,
                )

    return routes


def fit_periodic_key_and_decrypt(
    ct_aligned: np.ndarray,
    period: int,
    mode: str,
    crib_pos: np.ndarray,
    crib_vals: np.ndarray,
    alphabet: str,
) -> tuple[int, np.ndarray, np.ndarray]:
    c_crib = ct_aligned[crib_pos]
    if mode == "vig":
        req_k = (c_crib - crib_vals) % 26
    elif mode == "beau":
        req_k = (c_crib + crib_vals) % 26
    else:
        req_k = (crib_vals - c_crib) % 26

    key = np.zeros(period, dtype=np.int32)
    matches = 0
    residues = crib_pos % period
    for r in range(period):
        mask = residues == r
        if np.any(mask):
            vals = req_k[mask]
            if len(vals) == 1:
                key[r] = vals[0]
                matches += 1
            else:
                bc = np.bincount(vals, minlength=26)
                best_k = int(np.argmax(bc))
                key[r] = best_k
                matches += int(bc[best_k])

    k_stream = key[np.arange(N_LEN) % period]
    if mode == "vig":
        pt_alpha = (ct_aligned - k_stream) % 26
    elif mode == "beau":
        pt_alpha = (k_stream - ct_aligned) % 26
    else:
        pt_alpha = (ct_aligned + k_stream) % 26

    pt_std = pt_alpha if alphabet == STD_ALPHABET else KRY_TO_STD[pt_alpha]
    return matches, pt_std, key


def batch_eval_perms_periodic(
    ct_arr_alpha: np.ndarray,
    perms: np.ndarray,
    period: int,
    mode: str,
    crib_pos: np.ndarray,
    crib_vals: np.ndarray,
    is_kryptos: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B = perms.shape[0]
    ct_aligned = ct_arr_alpha[perms]
    c_crib = ct_aligned[:, crib_pos]

    if mode == "vig":
        req_k = (c_crib - crib_vals[None, :]) % 26
    elif mode == "beau":
        req_k = (c_crib + crib_vals[None, :]) % 26
    else:
        req_k = (crib_vals[None, :] - c_crib) % 26

    keys = np.zeros((B, period), dtype=np.int32)
    matches = np.zeros(B, dtype=np.int32)
    residues = crib_pos % period
    row_idx = np.arange(B)

    for r in range(period):
        pos_in_r = np.where(residues == r)[0]
        cnt = len(pos_in_r)
        if cnt == 0:
            continue
        elif cnt == 1:
            keys[:, r] = req_k[:, pos_in_r[0]]
            matches += 1
        elif cnt == 2:
            k0 = req_k[:, pos_in_r[0]]
            k1 = req_k[:, pos_in_r[1]]
            keys[:, r] = k0
            matches += 1 + (k0 == k1).astype(np.int32)
        else:
            counts = np.zeros((B, 26), dtype=np.int32)
            for idx_c in pos_in_r:
                np.add.at(counts, (row_idx, req_k[:, idx_c]), 1)
            best_k = np.argmax(counts, axis=1)
            keys[:, r] = best_k
            matches += counts[row_idx, best_k]

    k_stream = keys[:, np.arange(N_LEN) % period]
    if mode == "vig":
        pt_alpha = (ct_aligned - k_stream) % 26
    elif mode == "beau":
        pt_alpha = (k_stream - ct_aligned) % 26
    else:
        pt_alpha = (ct_aligned + k_stream) % 26

    pt_std = KRY_TO_STD[pt_alpha] if is_kryptos else pt_alpha
    left = pt_std[:, NC_BG_LEFT]
    right = pt_std[:, NC_BG_RIGHT]
    rev_en_scores = REV_EN_BG_MAT[left, right].mean(axis=1)
    german_scores = DE_BG_MAT[left, right].mean(axis=1)
    return matches, rev_en_scores, german_scores


# ---------------------------------------------------------------------------
# 3. Part C (Synthetic Positive Controls with Assertions)
# ---------------------------------------------------------------------------

def build_synthetic_plaintexts() -> dict[str, str]:
    en_s0 = "THEMESSAGEISHIDDENNOW"[:21]
    en_s1 = "UNDERNEATHTHEGROUNDATTHECLOCK"[:29]
    en_s2 = "LOOKFORTHELIGHTATMIDDAY"[:23]
    pt_rev_en = en_s0[::-1] + "EASTNORTHEAST" + en_s1[::-1] + "BERLINCLOCK" + en_s2[::-1]

    de_s0 = "DIEGEHEIMEBOTSCHAFTIS"[:21]
    de_s1 = "TVERSTECKTUNDERDERWELTZEITUHR"[:29]
    de_s2 = "IMZENTRUMVONDEUTSCHLAND"[:23]
    pt_german = de_s0 + "EASTNORTHEAST" + de_s1 + "BERLINCLOCK" + de_s2

    tg_s0 = "NORTHXTHREEXEIGHTXDEG"[:21]
    tg_s1 = "XFIFTYXSEVENXPOINTXSIXFXWESTX"[:29]
    tg_s2 = "SEVENXSEVENXDEGREEXSTOP"[:23]
    pt_telegraph = tg_s0 + "EASTNORTHEAST" + tg_s1 + "BERLINCLOCK" + tg_s2

    rp_s0 = "QZXVQZXVQZXVQZXVQZXVQ"[:21]
    rp_s1 = "WJKZWJKZWJKZWJKZWJKZWJKZWJKZW"[:29]
    rp_s2 = "QZXVQZXVQZXVQZXVQZXVQZX"[:23]
    pt_struct = rp_s0 + "EASTNORTHEAST" + rp_s1 + "BERLINCLOCK" + rp_s2

    out = {
        "reversed_english": pt_rev_en,
        "german": pt_german,
        "telegraph_coord": pt_telegraph,
        "repetitive_struct": pt_struct,
    }
    for name, pt in out.items():
        assert len(pt) == N_LEN, f"{name} len={len(pt)}"
        assert pt[21:34] == "EASTNORTHEAST"
        assert pt[63:74] == "BERLINCLOCK"
    return out


def encrypt_synthetic(pt: str, key: str, width: int, col_order: tuple[int, ...]) -> str:
    sub = vigenere_encrypt(pt, key, STD_ALPHABET)
    perm = make_columnar_perm(N_LEN, width, col_order)
    return "".join(sub[i] for i in perm)


def run_synthetic_positive_controls(rng: random.Random) -> dict[str, Any]:
    synthetics = build_synthetic_plaintexts()

    normal_en_pt = (
        "BETWEENSUBTLESHADINGA"
        + "EASTNORTHEAST"
        + "NDTHEABSENCEOFLIGHTLIESTHENUA"
        + "BERLINCLOCK"
        + "NCEOFMLLUSIONANDSHADOWS"
    )
    normal_en_scores = score_all_profiles(normal_en_pt)

    rand_scores: dict[str, list[float]] = {k: [] for k in normal_en_scores}
    for _ in range(100):
        rchars = "".join(rng.choice(STD_ALPHABET) for _ in range(N_LEN))
        rpt = rchars[:21] + "EASTNORTHEAST" + rchars[34:63] + "BERLINCLOCK" + rchars[74:]
        sc = score_all_profiles(rpt)
        for k, v in sc.items():
            rand_scores[k].append(v)

    rand_stats = {
        k: (float(np.mean(v)), float(np.std(v) + 1e-12))
        for k, v in rand_scores.items()
    }

    profile_map = {
        "reversed_english": "rev_en_bigram",
        "german": "german_bigram",
        "telegraph_coord": "telegraph_coord",
        "repetitive_struct": "lang_agnostic_struct",
    }

    test_key = "KRYPTOS"
    test_width = 5
    test_col_order = (2, 0, 4, 1, 3)

    all_w5_perms = np.array(
        [invert_perm(make_columnar_perm(N_LEN, test_width, p)) for p in itertools.permutations(range(test_width))],
        dtype=np.int32,
    )
    crib_vals_std = np.array([STD_MAP[CRIB_CHARS[i]] for i in CRIB_POS], dtype=np.int32)
    berlin_vals_std = np.array([STD_MAP[CRIB_CHARS[i]] for i in BERLIN_POS], dtype=np.int32)
    ene_vals_std = np.array([STD_MAP[CRIB_CHARS[i]] for i in ENE_POS], dtype=np.int32)

    results: dict[str, Any] = {
        "normal_english_reference": normal_en_scores,
        "random_baseline_mean_std": {k: {"mean": m, "std": s} for k, (m, s) in rand_stats.items()},
        "cases": {},
    }

    for case_name, pt in synthetics.items():
        target_prof = profile_map[case_name]
        sc = score_all_profiles(pt)
        z_scores = {k: (sc[k] - rand_stats[k][0]) / rand_stats[k][1] for k in sc}

        assert z_scores[target_prof] > 4.0, f"{case_name}: {target_prof} z={z_scores[target_prof]:.2f}"
        assert sc["fwd_en_bigram"] < normal_en_scores["fwd_en_bigram"] - 0.35, (
            f"{case_name}: fwd_en too high ({sc['fwd_en_bigram']:.3f} vs {normal_en_scores['fwd_en_bigram']:.3f})"
        )
        assert z_scores[target_prof] > z_scores["fwd_en_bigram"] + 1.5, (
            f"{case_name}: target z ({z_scores[target_prof]:.2f}) did not beat fwd_en z ({z_scores['fwd_en_bigram']:.2f})"
        )

        ct = encrypt_synthetic(pt, test_key, test_width, test_col_order)
        ct_arr = str_to_arr(ct, STD_MAP)

        scored_candidates: list[tuple[float, float, int, str]] = []
        for pidx in range(len(all_w5_perms)):
            perm = all_w5_perms[pidx]
            m, pt_arr, _ = fit_periodic_key_and_decrypt(
                ct_arr[perm], 7, "vig", CRIB_POS, crib_vals_std, STD_ALPHABET
            )
            pt_cand = arr_to_str(pt_arr, STD_ALPHABET)
            cand_sc = score_all_profiles(pt_cand)
            scored_candidates.append((cand_sc[target_prof], cand_sc["fwd_en_bigram"], m, pt_cand))

        scored_by_target = sorted(scored_candidates, key=lambda x: (x[2], x[0]), reverse=True)
        scored_by_target_nocrib = sorted(scored_candidates, key=lambda x: x[0], reverse=True)
        scored_by_fwd_en_nocrib = sorted(scored_candidates, key=lambda x: x[1], reverse=True)

        assert scored_by_target[0][3] == pt, f"{case_name}: failed crib+target recovery"
        assert scored_by_target_nocrib[0][3] == pt, f"{case_name}: failed pure target recovery"
        fwd_en_rank = next(i + 1 for i, x in enumerate(scored_by_fwd_en_nocrib) if x[3] == pt)

        holdout_cands = []
        for pidx in range(len(all_w5_perms)):
            perm = all_w5_perms[pidx]
            mb, pt_arr, _ = fit_periodic_key_and_decrypt(
                ct_arr[perm], 7, "vig", BERLIN_POS, berlin_vals_std, STD_ALPHABET
            )
            ene_pred = int(np.sum(pt_arr[ENE_POS] == ene_vals_std))
            pt_cand = arr_to_str(pt_arr, STD_ALPHABET)
            cand_sc = score_all_profiles(pt_cand)
            holdout_cands.append((mb, cand_sc[target_prof], ene_pred, pt_cand))

        holdout_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        top_holdout_ene = holdout_cands[0][2]
        assert top_holdout_ene == 13, (
            f"{case_name}: holdout BERLIN->ENE predicted {top_holdout_ene}/13 instead of 13/13"
        )

        results["cases"][case_name] = {
            "target_profile": target_prof,
            "scores": sc,
            "z_scores_vs_random": z_scores,
            "fwd_en_drop_vs_normal": round(sc["fwd_en_bigram"] - normal_en_scores["fwd_en_bigram"], 4),
            "recovery_rank_with_crib": 1,
            "recovery_rank_pure_target_profile": 1,
            "recovery_rank_pure_fwd_en": fwd_en_rank,
            "holdout_berlin_to_ene_predicted": top_holdout_ene,
            "holdout_passed": True,
        }

    return results


# ---------------------------------------------------------------------------
# 4. Part A: Exhaustive / Broad Re-Evaluation of Existing Candidate Spaces
# ---------------------------------------------------------------------------

def run_part_a_on_ciphertext(
    ct: str,
    crib_pos: np.ndarray,
    crib_chars_map: dict[int, str],
    label: str = "K4",
) -> dict[str, Any]:
    ct_std = str_to_arr(ct, STD_MAP)
    ct_kry = str_to_arr(ct, KRY_MAP)
    crib_std = np.array([STD_MAP[crib_chars_map[int(i)]] for i in crib_pos], dtype=np.int32)
    crib_kry = np.array([KRY_MAP[crib_chars_map[int(i)]] for i in crib_pos], dtype=np.int32)

    modes = ("vig", "beau", "varbeau")
    alphas = ((STD_ALPHABET, ct_std, crib_std, False), (KRYPTOS_ALPHABET, ct_kry, crib_kry, True))
    summary: dict[str, Any] = {"label": label, "families": {}}

    def init_tracker() -> dict[str, Any]:
        return {
            "evaluated": 0,
            "max_crib": 0,
            "max_crib_p2_12": 0,
            "best_by_crib": None,
            "best_by_crib_p2_12": None,
            "best_by_rev_en": (-1e9, None),
            "best_by_german": (-1e9, None),
            "best_by_telegraph": (-1e9, None),
            "best_by_lang_agnostic": (-1e9, None),
        }

    def update_tracker(tr: dict[str, Any], crib_m: int, pt: str, meta: dict[str, Any]) -> None:
        tr["evaluated"] += 1
        sc = score_all_profiles(pt)
        rec = {"crib_matches": crib_m, "scores": sc, "meta": meta, "plaintext": pt}
        if crib_m > tr["max_crib"] or (
            crib_m == tr["max_crib"]
            and (
                tr["best_by_crib"] is None
                or sc["lang_agnostic_struct"] > tr["best_by_crib"]["scores"]["lang_agnostic_struct"]
            )
        ):
            tr["max_crib"] = crib_m
            tr["best_by_crib"] = rec
        p_val = meta.get("period", 0)
        if 2 <= p_val <= 12:
            if crib_m > tr["max_crib_p2_12"] or (
                crib_m == tr["max_crib_p2_12"]
                and (
                    tr["best_by_crib_p2_12"] is None
                    or sc["lang_agnostic_struct"] > tr["best_by_crib_p2_12"]["scores"]["lang_agnostic_struct"]
                )
            ):
                tr["max_crib_p2_12"] = crib_m
                tr["best_by_crib_p2_12"] = rec
        if sc["rev_en_bigram"] > tr["best_by_rev_en"][0]:
            tr["best_by_rev_en"] = (sc["rev_en_bigram"], rec)
        if sc["german_bigram"] > tr["best_by_german"][0]:
            tr["best_by_german"] = (sc["german_bigram"], rec)
        if sc["telegraph_coord"] > tr["best_by_telegraph"][0]:
            tr["best_by_telegraph"] = (sc["telegraph_coord"], rec)
        if sc["lang_agnostic_struct"] > tr["best_by_lang_agnostic"][0]:
            tr["best_by_lang_agnostic"] = (sc["lang_agnostic_struct"], rec)

    def finalize_tracker(tr: dict[str, Any]) -> dict[str, Any]:
        return {
            "evaluated": tr["evaluated"],
            "max_crib": tr["max_crib"],
            "max_crib_p2_12": tr["max_crib_p2_12"],
            "best_by_crib": tr["best_by_crib"],
            "best_by_crib_p2_12": tr["best_by_crib_p2_12"],
            "best_by_rev_en": tr["best_by_rev_en"][1],
            "best_by_german": tr["best_by_german"][1],
            "best_by_telegraph": tr["best_by_telegraph"][1],
            "best_by_lang_agnostic": tr["best_by_lang_agnostic"][1],
        }

    # --- Family 1: Single-layer periodic p=1..26 ---
    tr1 = init_tracker()
    for alpha_str, ct_a, cr_a, _ in alphas:
        aname = "STD" if alpha_str == STD_ALPHABET else "KRYPTOS"
        for mode in modes:
            for p in range(1, 27):
                m, pt_arr, key = fit_periodic_key_and_decrypt(
                    ct_a, p, mode, crib_pos, cr_a, alpha_str
                )
                pt = arr_to_str(pt_arr, STD_ALPHABET)
                update_tracker(
                    tr1, m, pt,
                    {"alphabet": aname, "mode": mode, "period": p, "key": arr_to_str(key, alpha_str)},
                )
    summary["families"]["single_periodic_p1_26"] = finalize_tracker(tr1)

    # --- Family 2: Physical 4x31 sculpture routes x p=1..26 ---
    routes_4x31 = generate_4x31_routes()
    tr2 = init_tracker()
    for rname, perm in routes_4x31:
        for alpha_str, ct_a, cr_a, _ in alphas:
            aname = "STD" if alpha_str == STD_ALPHABET else "KRYPTOS"
            ct_p = ct_a[perm]
            for mode in modes:
                for p in range(1, 27):
                    m, pt_arr, key = fit_periodic_key_and_decrypt(
                        ct_p, p, mode, crib_pos, cr_a, alpha_str
                    )
                    pt = arr_to_str(pt_arr, STD_ALPHABET)
                    update_tracker(
                        tr2, m, pt,
                        {"route": rname, "alphabet": aname, "mode": mode, "period": p, "key": arr_to_str(key, alpha_str)},
                    )
    summary["families"]["physical_4x31_routes"] = finalize_tracker(tr2)

    # --- Family 3: K3-analogous grid rotation routes x p=1..26 ---
    routes_k3 = generate_k3_analog_routes()
    tr3 = init_tracker()
    for rname, perm in routes_k3:
        for alpha_str, ct_a, cr_a, _ in alphas:
            aname = "STD" if alpha_str == STD_ALPHABET else "KRYPTOS"
            ct_p = ct_a[perm]
            for mode in modes:
                for p in range(1, 27):
                    m, pt_arr, key = fit_periodic_key_and_decrypt(
                        ct_p, p, mode, crib_pos, cr_a, alpha_str
                    )
                    pt = arr_to_str(pt_arr, STD_ALPHABET)
                    update_tracker(
                        tr3, m, pt,
                        {"route": rname, "alphabet": aname, "mode": mode, "period": p, "key": arr_to_str(key, alpha_str)},
                    )
    summary["families"]["k3_analog_routes"] = finalize_tracker(tr3)

    # --- Family 4: Columnar transposition w=2..7 (all perms) x p=2..12 ---
    # Also track w=2..6 STD vig separately for exact 1-to-1 matched null comparison!
    tr4 = init_tracker()
    tr4_matched = init_tracker()
    total_col_evals = 0
    matched_col_evals = 0

    for w in range(2, 8):
        col_orders = list(itertools.permutations(range(w)))
        perm_list = []
        perm_meta = []
        for co in col_orders:
            p_fwd = make_columnar_perm(N_LEN, w, co)
            p_inv = invert_perm(p_fwd)
            perm_list.append(p_inv)
            perm_meta.append((w, co, "dec"))
            perm_list.append(p_fwd)
            perm_meta.append((w, co, "enc"))
        perms_arr = np.array(perm_list, dtype=np.int32)

        for alpha_str, ct_a, cr_a, is_kry in alphas:
            aname = "STD" if not is_kry else "KRYPTOS"
            for mode in modes:
                for p in range(2, 13):
                    matches, rev_sc, de_sc = batch_eval_perms_periodic(
                        ct_a, perms_arr, p, mode, crib_pos, cr_a, is_kry
                    )
                    total_col_evals += len(perms_arr)
                    is_matched_slice = (w <= 6) and (not is_kry) and (mode == "vig")
                    if is_matched_slice:
                        matched_col_evals += len(perms_arr)

                    top_idxs = {
                        int(np.argmax(matches)),
                        int(np.argmax(rev_sc)),
                        int(np.argmax(de_sc)),
                    }
                    best_m = int(matches.max())
                    if best_m >= max(14, tr4["max_crib"] - 1):
                        for idx in np.where(matches >= best_m - 1)[0][:5]:
                            top_idxs.add(int(idx))
                    if len(perms_arr) > 5:
                        for idx in np.argpartition(rev_sc, -3)[-3:]:
                            top_idxs.add(int(idx))
                        for idx in np.argpartition(de_sc, -3)[-3:]:
                            top_idxs.add(int(idx))

                    for idx in top_idxs:
                        perm = perms_arr[idx]
                        m, pt_arr, key = fit_periodic_key_and_decrypt(
                            ct_a[perm], p, mode, crib_pos, cr_a, alpha_str
                        )
                        pt = arr_to_str(pt_arr, STD_ALPHABET)
                        ww, co, drc = perm_meta[idx]
                        meta = {
                            "width": ww,
                            "col_order": list(co),
                            "direction": drc,
                            "alphabet": aname,
                            "mode": mode,
                            "period": p,
                            "key": arr_to_str(key, alpha_str),
                        }
                        update_tracker(tr4, m, pt, meta)
                        if is_matched_slice:
                            update_tracker(tr4_matched, m, pt, meta)

    tr4["evaluated"] = total_col_evals
    tr4_matched["evaluated"] = matched_col_evals
    summary["families"]["columnar_w2_7_p2_12"] = finalize_tracker(tr4)
    summary["families"]["columnar_w2_6_std_vig_matched"] = finalize_tracker(tr4_matched)
    return summary


# ---------------------------------------------------------------------------
# 5. Part B: English-Free Guided SA (w=8..14 & Weltzeituhr 4x24+1) + Holdout
# ---------------------------------------------------------------------------

def _eval_sa_candidate(
    ct_a: np.ndarray,
    perm: np.ndarray,
    period: int,
    mode: str,
    crib_pos: np.ndarray,
    crib_vals: np.ndarray,
    alpha_str: str,
    objective: str,
) -> tuple[float, int, float, str, np.ndarray]:
    m, pt_arr, key = fit_periodic_key_and_decrypt(
        ct_a[perm], period, mode, crib_pos, crib_vals, alpha_str
    )
    if objective == "rev_en_bigram":
        prof = score_rev_en_arr(pt_arr)
        total = m * 1.5 + (prof + 6.0) * 6.0
        pt_str = ""
    elif objective == "german_bigram":
        prof = score_german_arr(pt_arr)
        total = m * 1.5 + (prof + 6.0) * 6.0
        pt_str = ""
    elif objective == "telegraph_coord":
        pt_str = arr_to_str(pt_arr, STD_ALPHABET)
        prof = score_telegraph_text(pt_str)
        total = m * 1.5 + prof * 0.45
    elif objective == "lang_agnostic_struct":
        pt_str = arr_to_str(pt_arr, STD_ALPHABET)
        prof = score_lang_agnostic_text(pt_str)
        total = m * 1.5 + prof * 0.65
    else:
        raise ValueError(f"Unknown objective: {objective}")

    if not pt_str:
        pt_str = arr_to_str(pt_arr, STD_ALPHABET)
    return total, m, prof, pt_str, key


def run_sa_transposition(
    ct_a: np.ndarray,
    kind: str,
    width: int,
    period: int,
    mode: str,
    crib_pos: np.ndarray,
    crib_vals: np.ndarray,
    alpha_str: str,
    objective: str,
    steps: int,
    restarts: int,
    rng: random.Random,
    holdout_pos: np.ndarray | None = None,
    holdout_vals: np.ndarray | None = None,
) -> dict[str, Any]:
    best_overall = None

    for _ in range(restarts):
        order = list(range(width))
        rng.shuffle(order)

        def build_p(ord_list: list[int]) -> np.ndarray:
            if kind == "columnar":
                return invert_perm(make_columnar_perm(N_LEN, width, ord_list))
            else:
                return make_weltzeituhr_perm(ord_list, anchor_end=True)

        perm = build_p(order)
        cur_tot, cur_m, cur_prof, cur_pt, cur_key = _eval_sa_candidate(
            ct_a, perm, period, mode, crib_pos, crib_vals, alpha_str, objective
        )
        best_tot, best_m, best_prof, best_pt, best_key, best_order = (
            cur_tot, cur_m, cur_prof, cur_pt, cur_key.copy(), order[:]
        )

        t0, t1 = 2.0, 0.05
        for step in range(steps):
            temp = t0 * ((t1 / t0) ** (step / max(1, steps - 1)))
            cand_order = order[:]
            if rng.random() < 0.75:
                i, j = rng.sample(range(width), 2)
                cand_order[i], cand_order[j] = cand_order[j], cand_order[i]
            else:
                i, j = sorted(rng.sample(range(width), 2))
                cand_order[i : j + 1] = reversed(cand_order[i : j + 1])

            cand_perm = build_p(cand_order)
            tot, m, prof, pt, key = _eval_sa_candidate(
                ct_a, cand_perm, period, mode, crib_pos, crib_vals, alpha_str, objective
            )
            delta = tot - cur_tot
            if delta >= 0 or rng.random() < math.exp(delta / temp):
                order = cand_order
                cur_tot, cur_m, cur_prof, cur_pt, cur_key = tot, m, prof, pt, key
                if tot > best_tot:
                    best_tot, best_m, best_prof, best_pt, best_key, best_order = (
                        tot, m, prof, pt, key.copy(), order[:]
                    )

        if best_overall is None or best_tot > best_overall["total_score"]:
            holdout_hits = None
            if holdout_pos is not None and holdout_vals is not None:
                pt_arr = str_to_arr(best_pt, STD_MAP)
                holdout_hits = int(np.sum(pt_arr[holdout_pos] == holdout_vals))
            best_overall = {
                "total_score": round(best_tot, 4),
                "crib_matches": best_m,
                "profile_score": round(best_prof, 4),
                "holdout_hits": holdout_hits,
                "order": best_order,
                "key": arr_to_str(best_key, alpha_str),
                "plaintext": best_pt,
                "all_scores": score_all_profiles(best_pt),
            }

    assert best_overall is not None
    return best_overall


def run_part_b(ct: str, rng: random.Random) -> dict[str, Any]:
    ct_std = str_to_arr(ct, STD_MAP)
    ct_kry = str_to_arr(ct, KRY_MAP)
    crib_std = np.array([STD_MAP[CRIB_CHARS[int(i)]] for i in CRIB_POS], dtype=np.int32)
    crib_kry = np.array([KRY_MAP[CRIB_CHARS[int(i)]] for i in CRIB_POS], dtype=np.int32)
    berlin_std = np.array([STD_MAP[CRIB_CHARS[int(i)]] for i in BERLIN_POS], dtype=np.int32)
    ene_std = np.array([STD_MAP[CRIB_CHARS[int(i)]] for i in ENE_POS], dtype=np.int32)

    objectives = ("lang_agnostic_struct", "rev_en_bigram", "german_bigram", "telegraph_coord")

    out: dict[str, Any] = {
        "wide_columnar_full_crib": {},
        "weltzeituhr_24col_full_crib": {},
        "holdout_berlin_to_ene": {},
        "matched_benchmark_k4": {},
    }

    # 1. Broad search: Wide columnar w=8..14
    for obj in objectives:
        best_for_obj = None
        for w in range(8, 15):
            for p in sorted({w, 7}):
                for aname, ct_a, cr_a, a_str in (
                    ("STD", ct_std, crib_std, STD_ALPHABET),
                    ("KRYPTOS", ct_kry, crib_kry, KRYPTOS_ALPHABET),
                ):
                    res = run_sa_transposition(
                        ct_a, "columnar", w, p, "vig", CRIB_POS, cr_a, a_str,
                        obj, steps=500, restarts=2, rng=rng,
                    )
                    res["width"] = w
                    res["period"] = p
                    res["alphabet"] = aname
                    if best_for_obj is None or res["total_score"] > best_for_obj["total_score"]:
                        best_for_obj = res
        out["wide_columnar_full_crib"][obj] = best_for_obj

    # 2. Broad search: Weltzeituhr 24-column (4x24+1)
    for obj in objectives:
        best_for_obj = None
        for p in (6, 8, 12):
            for aname, ct_a, cr_a, a_str in (
                ("STD", ct_std, crib_std, STD_ALPHABET),
                ("KRYPTOS", ct_kry, crib_kry, KRYPTOS_ALPHABET),
            ):
                res = run_sa_transposition(
                    ct_a, "weltzeituhr", 24, p, "vig", CRIB_POS, cr_a, a_str,
                    obj, steps=750, restarts=3, rng=rng,
                )
                res["width"] = 24
                res["period"] = p
                res["alphabet"] = aname
                if best_for_obj is None or res["total_score"] > best_for_obj["total_score"]:
                    best_for_obj = res
        out["weltzeituhr_24col_full_crib"][obj] = best_for_obj

    # 3. Broad search: One-sided Holdout (fit ONLY BERLINCLOCK -> predict EASTNORTHEAST)
    for obj in objectives:
        best_holdout = None
        configs = [
            ("columnar", 8, 7), ("columnar", 10, 7), ("columnar", 12, 7),
            ("columnar", 14, 7), ("weltzeituhr", 24, 6), ("weltzeituhr", 24, 8),
        ]
        for kind, w, p in configs:
            res = run_sa_transposition(
                ct_std, kind, w, p, "vig", BERLIN_POS, berlin_std, STD_ALPHABET,
                obj, steps=500, restarts=2, rng=rng,
                holdout_pos=ENE_POS, holdout_vals=ene_std,
            )
            res["kind"] = kind
            res["width"] = w
            res["period"] = p
            if best_holdout is None or (
                res["holdout_hits"], res["profile_score"]
            ) > (
                best_holdout["holdout_hits"], best_holdout["profile_score"]
            ):
                best_holdout = res
        out["holdout_berlin_to_ene"][obj] = best_holdout

    # 4. Strictly matched-budget benchmark on K4 (identical config run on 100 shuffles!)
    out["matched_benchmark_k4"] = run_part_b_matched_slice(ct_std, crib_std, berlin_std, ene_std, rng)
    return out


def run_part_b_matched_slice(
    ct_std: np.ndarray,
    crib_std: np.ndarray,
    berlin_std: np.ndarray,
    ene_std: np.ndarray,
    rng: random.Random,
) -> dict[str, dict[str, Any]]:
    """Exact same SA budget & hyperparameters run on both real K4 and all 100 shuffles."""
    return {
        "col_w12_p10_lang_agnostic": run_sa_transposition(
            ct_std, "columnar", 12, 10, "vig", CRIB_POS, crib_std, STD_ALPHABET,
            "lang_agnostic_struct", steps=250, restarts=2, rng=rng,
        ),
        "col_w12_p10_rev_en": run_sa_transposition(
            ct_std, "columnar", 12, 10, "vig", CRIB_POS, crib_std, STD_ALPHABET,
            "rev_en_bigram", steps=250, restarts=2, rng=rng,
        ),
        "col_w12_p10_german": run_sa_transposition(
            ct_std, "columnar", 12, 10, "vig", CRIB_POS, crib_std, STD_ALPHABET,
            "german_bigram", steps=250, restarts=2, rng=rng,
        ),
        "col_w12_p10_telegraph": run_sa_transposition(
            ct_std, "columnar", 12, 10, "vig", CRIB_POS, crib_std, STD_ALPHABET,
            "telegraph_coord", steps=250, restarts=2, rng=rng,
        ),
        "w24_p12_lang_agnostic": run_sa_transposition(
            ct_std, "weltzeituhr", 24, 12, "vig", CRIB_POS, crib_std, STD_ALPHABET,
            "lang_agnostic_struct", steps=300, restarts=2, rng=rng,
        ),
        "holdout_w10_p7_lang_agnostic": run_sa_transposition(
            ct_std, "columnar", 10, 7, "vig", BERLIN_POS, berlin_std, STD_ALPHABET,
            "lang_agnostic_struct", steps=250, restarts=2, rng=rng,
            holdout_pos=ENE_POS, holdout_vals=ene_std,
        ),
        "holdout_w24_p8_german": run_sa_transposition(
            ct_std, "weltzeituhr", 24, 8, "vig", BERLIN_POS, berlin_std, STD_ALPHABET,
            "german_bigram", steps=250, restarts=2, rng=rng,
            holdout_pos=ENE_POS, holdout_vals=ene_std,
        ),
    }


# ---------------------------------------------------------------------------
# 6. Strictly Matched-Budget 100-Shuffle Negative Controls
# ---------------------------------------------------------------------------

def compute_z_and_p(observed: float, null_vals: list[float]) -> dict[str, float]:
    arr = np.array(null_vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 1e-12
    z = (observed - mean) / max(std, 1e-12)
    emp_p = (1.0 + float(np.sum(arr >= observed))) / (len(arr) + 1.0)
    return {
        "observed": round(observed, 4),
        "null_mean": round(mean, 4),
        "null_std": round(std, 4),
        "z_score": round(z, 3),
        "empirical_p": round(emp_p, 4),
    }


def run_100_shuffle_nulls(rng: random.Random, n_shuffles: int = 100) -> dict[str, list[float]]:
    """Run 100 shuffled-K4 negative controls with STRICTLY MATCHED search spaces & budgets."""
    k4_chars = list(K4_CIPHERTEXT)
    crib_std = np.array([STD_MAP[CRIB_CHARS[int(i)]] for i in CRIB_POS], dtype=np.int32)
    crib_kry = np.array([KRY_MAP[CRIB_CHARS[int(i)]] for i in CRIB_POS], dtype=np.int32)
    berlin_std = np.array([STD_MAP[CRIB_CHARS[int(i)]] for i in BERLIN_POS], dtype=np.int32)
    ene_std = np.array([STD_MAP[CRIB_CHARS[int(i)]] for i in ENE_POS], dtype=np.int32)

    col_perms_by_w: list[np.ndarray] = []
    for w in range(2, 7):
        plist = []
        for co in itertools.permutations(range(w)):
            pf = make_columnar_perm(N_LEN, w, co)
            plist.append(invert_perm(pf))
            plist.append(pf)
        col_perms_by_w.append(np.array(plist, dtype=np.int32))
    all_w26_perms = np.vstack(col_perms_by_w)  # (1744, 97)

    route_4x31_arr = np.array([p for _, p in generate_4x31_routes()], dtype=np.int32)
    route_k3_arr = np.array([p for _, p in generate_k3_analog_routes()], dtype=np.int32)

    null_dist: dict[str, list[float]] = {
        # Part A: Single periodic (EXACT 156 evals: p=1..26 x 6 variants)
        "partA_single_max_crib_p2_12": [],
        "partA_single_rev_en": [],
        "partA_single_german": [],
        "partA_single_telegraph": [],
        "partA_single_lang_agnostic": [],
        # Part A: 4x31 routes (EXACT p=1..26 x 6 variants)
        "partA_4x31_max_crib_p2_12": [],
        "partA_4x31_rev_en": [],
        "partA_4x31_german": [],
        # Part A: K3 routes (EXACT p=1..26 x 6 variants)
        "partA_k3_max_crib_p2_12": [],
        "partA_k3_rev_en": [],
        "partA_k3_german": [],
        # Part A: Columnar w=2..6 STD vig x p=2..12 (EXACT 19,184 evals)
        "partA_col_w26_max_crib": [],
        "partA_col_w26_rev_en": [],
        "partA_col_w26_german": [],
        "partA_col_w26_telegraph": [],
        "partA_col_w26_lang_agnostic": [],
        # Part B: Strictly matched-budget SA (identical steps, restarts, width, period)
        "partB_col_w12_lang_agnostic_prof": [],
        "partB_col_w12_lang_agnostic_crib": [],
        "partB_col_w12_rev_en_prof": [],
        "partB_col_w12_german_prof": [],
        "partB_col_w12_telegraph_prof": [],
        "partB_w24_lang_agnostic_prof": [],
        "partB_w24_lang_agnostic_crib": [],
        "partB_holdout_w10_ene_hits": [],
        "partB_holdout_w24_ene_hits": [],
    }

    for _ in range(n_shuffles):
        shuf = k4_chars[:]
        rng.shuffle(shuf)
        sct = "".join(shuf)
        sct_std = str_to_arr(sct, STD_MAP)
        sct_kry = str_to_arr(sct, KRY_MAP)
        alphas = ((STD_ALPHABET, sct_std, crib_std, False), (KRYPTOS_ALPHABET, sct_kry, crib_kry, True))

        # 1. Single periodic (exact match: 156 evals)
        m1_12, re1, de1, tg1, la1 = 0, -1e9, -1e9, -1e9, -1e9
        for alpha_str, ct_a, cr_a, _ in alphas:
            for mode in ("vig", "beau", "varbeau"):
                for p in range(1, 27):
                    m, pt_arr, _ = fit_periodic_key_and_decrypt(
                        ct_a, p, mode, CRIB_POS, cr_a, alpha_str
                    )
                    pt = arr_to_str(pt_arr, STD_ALPHABET)
                    sc = score_all_profiles(pt)
                    if 2 <= p <= 12 and m > m1_12:
                        m1_12 = m
                    if sc["rev_en_bigram"] > re1: re1 = sc["rev_en_bigram"]
                    if sc["german_bigram"] > de1: de1 = sc["german_bigram"]
                    if sc["telegraph_coord"] > tg1: tg1 = sc["telegraph_coord"]
                    if sc["lang_agnostic_struct"] > la1: la1 = sc["lang_agnostic_struct"]
        null_dist["partA_single_max_crib_p2_12"].append(float(m1_12))
        null_dist["partA_single_rev_en"].append(re1)
        null_dist["partA_single_german"].append(de1)
        null_dist["partA_single_telegraph"].append(tg1)
        null_dist["partA_single_lang_agnostic"].append(la1)

        # 2. 4x31 routes (exact match: p=1..26 x 6 variants, vectorized)
        m2_12, re2, de2 = 0, -1e9, -1e9
        for _, ct_a, cr_a, is_kry in alphas:
            for mode in ("vig", "beau", "varbeau"):
                for p in range(1, 27):
                    ms, res, des = batch_eval_perms_periodic(
                        ct_a, route_4x31_arr, p, mode, CRIB_POS, cr_a, is_kry
                    )
                    if 2 <= p <= 12:
                        m2_12 = max(m2_12, int(ms.max()))
                    re2 = max(re2, float(res.max()))
                    de2 = max(de2, float(des.max()))
        null_dist["partA_4x31_max_crib_p2_12"].append(float(m2_12))
        null_dist["partA_4x31_rev_en"].append(re2)
        null_dist["partA_4x31_german"].append(de2)

        # 3. K3 routes (exact match: p=1..26 x 6 variants, vectorized)
        m3_12, re3, de3 = 0, -1e9, -1e9
        for _, ct_a, cr_a, is_kry in alphas:
            for mode in ("vig", "beau", "varbeau"):
                for p in range(1, 27):
                    ms, res, des = batch_eval_perms_periodic(
                        ct_a, route_k3_arr, p, mode, CRIB_POS, cr_a, is_kry
                    )
                    if 2 <= p <= 12:
                        m3_12 = max(m3_12, int(ms.max()))
                    re3 = max(re3, float(res.max()))
                    de3 = max(de3, float(des.max()))
        null_dist["partA_k3_max_crib_p2_12"].append(float(m3_12))
        null_dist["partA_k3_rev_en"].append(re3)
        null_dist["partA_k3_german"].append(de3)

        # 4. Columnar w=2..6 STD vig x p=2..12 (exact match!)
        m4, re4, de4, tg4, la4 = 0, -1e9, -1e9, -1e9, -1e9
        for p in range(2, 13):
            ms, res, des = batch_eval_perms_periodic(
                sct_std, all_w26_perms, p, "vig", CRIB_POS, crib_std, False
            )
            m4 = max(m4, int(ms.max()))
            re4 = max(re4, float(res.max()))
            de4 = max(de4, float(des.max()))
            top_idxs = {int(np.argmax(ms)), int(np.argmax(res)), int(np.argmax(des))}
            for idx in np.argpartition(res, -3)[-3:]:
                top_idxs.add(int(idx))
            for idx in np.argpartition(des, -3)[-3:]:
                top_idxs.add(int(idx))
            for idx in top_idxs:
                _, pt_arr, _ = fit_periodic_key_and_decrypt(
                    sct_std[all_w26_perms[idx]], p, "vig", CRIB_POS, crib_std, STD_ALPHABET
                )
                pt = arr_to_str(pt_arr, STD_ALPHABET)
                tg4 = max(tg4, score_telegraph_text(pt))
                la4 = max(la4, score_lang_agnostic_text(pt))
        null_dist["partA_col_w26_max_crib"].append(float(m4))
        null_dist["partA_col_w26_rev_en"].append(re4)
        null_dist["partA_col_w26_german"].append(de4)
        null_dist["partA_col_w26_telegraph"].append(tg4)
        null_dist["partA_col_w26_lang_agnostic"].append(la4)

        # 5. Part B strictly matched-budget SA slice
        mb = run_part_b_matched_slice(sct_std, crib_std, berlin_std, ene_std, rng)
        null_dist["partB_col_w12_lang_agnostic_prof"].append(mb["col_w12_p10_lang_agnostic"]["profile_score"])
        null_dist["partB_col_w12_lang_agnostic_crib"].append(float(mb["col_w12_p10_lang_agnostic"]["crib_matches"]))
        null_dist["partB_col_w12_rev_en_prof"].append(mb["col_w12_p10_rev_en"]["profile_score"])
        null_dist["partB_col_w12_german_prof"].append(mb["col_w12_p10_german"]["profile_score"])
        null_dist["partB_col_w12_telegraph_prof"].append(mb["col_w12_p10_telegraph"]["profile_score"])
        null_dist["partB_w24_lang_agnostic_prof"].append(mb["w24_p12_lang_agnostic"]["profile_score"])
        null_dist["partB_w24_lang_agnostic_crib"].append(float(mb["w24_p12_lang_agnostic"]["crib_matches"]))
        null_dist["partB_holdout_w10_ene_hits"].append(float(mb["holdout_w10_p7_lang_agnostic"]["holdout_hits"] or 0))
        null_dist["partB_holdout_w24_ene_hits"].append(float(mb["holdout_w24_p8_german"]["holdout_hits"] or 0))

    return null_dist


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    rng = random.Random(20261207)
    out_dir = Path(__file__).resolve().parent

    print("=== Milestone 3: Non-English Plaintext Profile & English-Free Search ===")

    # 1. Part C (Synthetic Positive Controls with strict assertions)
    t0 = time.time()
    print("[1/5] Running Part C: Synthetic Positive Controls (4 non-English profiles)...")
    synth_res = run_synthetic_positive_controls(rng)
    print(f"      PASSED all assertions in {time.time() - t0:.2f}s!")
    for cname, cdata in synth_res["cases"].items():
        tp = cdata["target_profile"]
        print(
            f"      - {cname:18s}: target({tp}) z={cdata['z_scores_vs_random'][tp]:+.2f}, "
            f"fwd_en z={cdata['z_scores_vs_random']['fwd_en_bigram']:+.2f}, "
            f"rank_target={cdata['recovery_rank_pure_target_profile']}, "
            f"rank_fwd_en={cdata['recovery_rank_pure_fwd_en']}, "
            f"holdout={cdata['holdout_berlin_to_ene_predicted']}/13"
        )

    # 2. Part A on forward K4
    t0 = time.time()
    print("[2/5] Running Part A: Forward K4 (periodic, 4x31, K3, columnar w=2..7 x p=2..12)...")
    part_a_fwd = run_part_a_on_ciphertext(K4_CIPHERTEXT, CRIB_POS, CRIB_CHARS, label="K4_forward")
    print(f"      Done in {time.time() - t0:.2f}s")
    for fam, fdata in part_a_fwd["families"].items():
        print(
            f"      - {fam:30s}: evals={fdata['evaluated']:7d}, crib(p2..12)={fdata['max_crib_p2_12']:2d}/24, "
            f"rev_en={fdata['best_by_rev_en']['scores']['rev_en_bigram']:.3f}, "
            f"de={fdata['best_by_german']['scores']['german_bigram']:.3f}, "
            f"tg={fdata['best_by_telegraph']['scores']['telegraph_coord']:.2f}, "
            f"la={fdata['best_by_lang_agnostic']['scores']['lang_agnostic_struct']:.2f}"
        )

    # 3. Part A on reversed 97-char K4 (std & mirrored cribs)
    t0 = time.time()
    print("[3/5] Running Part A: Reversed K4 (97-char ciphertext reversed, std & mirrored cribs)...")
    k4_rev = K4_CIPHERTEXT[::-1]
    part_a_rev_std = run_part_a_on_ciphertext(k4_rev, CRIB_POS, CRIB_CHARS, label="K4_reversed_std_cribs")
    part_a_rev_mir = run_part_a_on_ciphertext(k4_rev, MIRROR_CRIB_POS, MIRROR_CRIB_CHARS, label="K4_reversed_mirror_cribs")
    print(f"      Done in {time.time() - t0:.2f}s")
    for tag, res_obj in (("rev_K4_std", part_a_rev_std), ("rev_K4_mir", part_a_rev_mir)):
        col_f = res_obj["families"]["columnar_w2_7_p2_12"]
        print(
            f"      - {tag:14s} col w=2..7: max_crib={col_f['max_crib']:2d}/24, "
            f"rev_en={col_f['best_by_rev_en']['scores']['rev_en_bigram']:.3f}, "
            f"de={col_f['best_by_german']['scores']['german_bigram']:.3f}, "
            f"la={col_f['best_by_lang_agnostic']['scores']['lang_agnostic_struct']:.2f}"
        )

    # 4. Part B: English-free SA on K4
    t0 = time.time()
    print("[4/5] Running Part B: English-Free SA (w=8..14, 24-col Weltzeituhr, Holdout)...")
    part_b_k4 = run_part_b(K4_CIPHERTEXT, rng)
    print(f"      Done in {time.time() - t0:.2f}s")
    for section in ("wide_columnar_full_crib", "weltzeituhr_24col_full_crib", "holdout_berlin_to_ene"):
        print(f"      [{section}]")
        for obj, r in part_b_k4[section].items():
            ho_str = f", holdout_ENE={r['holdout_hits']}/13" if r["holdout_hits"] is not None else ""
            print(
                f"        - {obj:20s}: w={r['width']:2d} p={r['period']:2d} "
                f"crib={r['crib_matches']:2d} prof={r['profile_score']:.3f}{ho_str}"
            )

    # 5. Part C: Strictly Matched-Budget 100-Shuffle Negative Controls
    t0 = time.time()
    print("[5/5] Running Part C: Strictly Matched-Budget 100-Shuffle Negative Controls...")
    null_dist = run_100_shuffle_nulls(rng, n_shuffles=100)
    print(f"      Done in {time.time() - t0:.2f}s")

    f1 = part_a_fwd["families"]["single_periodic_p1_26"]
    f2 = part_a_fwd["families"]["physical_4x31_routes"]
    f3 = part_a_fwd["families"]["k3_analog_routes"]
    f4m = part_a_fwd["families"]["columnar_w2_6_std_vig_matched"]
    mb_k4 = part_b_k4["matched_benchmark_k4"]

    sig_table: dict[str, Any] = {
        "partA_single_max_crib_p2_12": compute_z_and_p(float(f1["max_crib_p2_12"]), null_dist["partA_single_max_crib_p2_12"]),
        "partA_single_rev_en": compute_z_and_p(f1["best_by_rev_en"]["scores"]["rev_en_bigram"], null_dist["partA_single_rev_en"]),
        "partA_single_german": compute_z_and_p(f1["best_by_german"]["scores"]["german_bigram"], null_dist["partA_single_german"]),
        "partA_single_telegraph": compute_z_and_p(f1["best_by_telegraph"]["scores"]["telegraph_coord"], null_dist["partA_single_telegraph"]),
        "partA_single_lang_agnostic": compute_z_and_p(f1["best_by_lang_agnostic"]["scores"]["lang_agnostic_struct"], null_dist["partA_single_lang_agnostic"]),
        "partA_4x31_max_crib_p2_12": compute_z_and_p(float(f2["max_crib_p2_12"]), null_dist["partA_4x31_max_crib_p2_12"]),
        "partA_4x31_rev_en": compute_z_and_p(f2["best_by_rev_en"]["scores"]["rev_en_bigram"], null_dist["partA_4x31_rev_en"]),
        "partA_4x31_german": compute_z_and_p(f2["best_by_german"]["scores"]["german_bigram"], null_dist["partA_4x31_german"]),
        "partA_k3_max_crib_p2_12": compute_z_and_p(float(f3["max_crib_p2_12"]), null_dist["partA_k3_max_crib_p2_12"]),
        "partA_k3_rev_en": compute_z_and_p(f3["best_by_rev_en"]["scores"]["rev_en_bigram"], null_dist["partA_k3_rev_en"]),
        "partA_k3_german": compute_z_and_p(f3["best_by_german"]["scores"]["german_bigram"], null_dist["partA_k3_german"]),
        "partA_col_w26_max_crib": compute_z_and_p(float(f4m["max_crib"]), null_dist["partA_col_w26_max_crib"]),
        "partA_col_w26_rev_en": compute_z_and_p(f4m["best_by_rev_en"]["scores"]["rev_en_bigram"], null_dist["partA_col_w26_rev_en"]),
        "partA_col_w26_german": compute_z_and_p(f4m["best_by_german"]["scores"]["german_bigram"], null_dist["partA_col_w26_german"]),
        "partA_col_w26_telegraph": compute_z_and_p(f4m["best_by_telegraph"]["scores"]["telegraph_coord"], null_dist["partA_col_w26_telegraph"]),
        "partA_col_w26_lang_agnostic": compute_z_and_p(f4m["best_by_lang_agnostic"]["scores"]["lang_agnostic_struct"], null_dist["partA_col_w26_lang_agnostic"]),
        "partB_col_w12_lang_agnostic_prof": compute_z_and_p(mb_k4["col_w12_p10_lang_agnostic"]["profile_score"], null_dist["partB_col_w12_lang_agnostic_prof"]),
        "partB_col_w12_lang_agnostic_crib": compute_z_and_p(float(mb_k4["col_w12_p10_lang_agnostic"]["crib_matches"]), null_dist["partB_col_w12_lang_agnostic_crib"]),
        "partB_col_w12_rev_en_prof": compute_z_and_p(mb_k4["col_w12_p10_rev_en"]["profile_score"], null_dist["partB_col_w12_rev_en_prof"]),
        "partB_col_w12_german_prof": compute_z_and_p(mb_k4["col_w12_p10_german"]["profile_score"], null_dist["partB_col_w12_german_prof"]),
        "partB_col_w12_telegraph_prof": compute_z_and_p(mb_k4["col_w12_p10_telegraph"]["profile_score"], null_dist["partB_col_w12_telegraph_prof"]),
        "partB_w24_lang_agnostic_prof": compute_z_and_p(mb_k4["w24_p12_lang_agnostic"]["profile_score"], null_dist["partB_w24_lang_agnostic_prof"]),
        "partB_w24_lang_agnostic_crib": compute_z_and_p(float(mb_k4["w24_p12_lang_agnostic"]["crib_matches"]), null_dist["partB_w24_lang_agnostic_crib"]),
        "partB_holdout_w10_ene_hits": compute_z_and_p(float(mb_k4["holdout_w10_p7_lang_agnostic"]["holdout_hits"] or 0), null_dist["partB_holdout_w10_ene_hits"]),
        "partB_holdout_w24_ene_hits": compute_z_and_p(float(mb_k4["holdout_w24_p8_german"]["holdout_hits"] or 0), null_dist["partB_holdout_w24_ene_hits"]),
    }

    print("\n=== Strictly Matched-Budget Significance Summary (K4 vs 100 Shuffles) ===")
    for k, v in sig_table.items():
        print(
            f"  {k:34s}: obs={v['observed']:8.3f}, null={v['null_mean']:7.3f}±{v['null_std']:5.3f}, "
            f"z={v['z_score']:+6.2f}, p={v['empirical_p']:.4f}"
        )

    elapsed = round(time.time() - t_start, 2)
    payload = {
        "experiment": "milestone3_non_english_pt_search",
        "elapsed_seconds": elapsed,
        "part_c_synthetic_positive_controls": synth_res,
        "part_a_forward_k4": part_a_fwd,
        "part_a_reversed_k4_std_cribs": part_a_rev_std,
        "part_a_reversed_k4_mirror_cribs": part_a_rev_mir,
        "part_b_english_free_sa": part_b_k4,
        "part_c_significance_vs_100_shuffles_matched": sig_table,
    }

    out_json = out_dir / "non_english_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results to {out_json} (total elapsed: {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
