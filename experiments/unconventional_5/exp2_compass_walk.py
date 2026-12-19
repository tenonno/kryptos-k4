"""Experiment 2 (Unconventional 5): 2D Compass Walk on Tableau for Kryptos K4.

Rigorous exhaustive evaluation of 2D compass walks and coordinate jumps on
Vigenere/KRYPTOS/physical-sculpture tableaux:
  - Part A: Constant-vector 2D compass walk keystreams (torus & bounce)
  - Part B: Rotating (8/16-compass, knight, k=1..8, CW/CCW) & zigzag 2D walks
  - Part C: Character-driven 2D tableau coordinate jumps (C1) and walks (C2)

Includes:
  1. Planted synthetic positive tests for every part (strict 24/24 + exact PT assert).
  2. Non-crib 73-char IoC & English bigram scoring for top K4 candidates.
  3. 200-trial shuffle negative control for empirical null distributions.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence

# =============================================================================
# Core Constants & Encodings
# =============================================================================

N_LEN = len(K4_CIPHERTEXT)  # 97
STD_TO_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_TO_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

# Conversion arrays between STD (0..25 = A..Z) and KRYPTOS (0..25)
STD_TO_KRY = np.array([KRY_TO_IDX[ch] for ch in STD_ALPHABET], dtype=np.int16)
KRY_TO_STD = np.array([STD_TO_IDX[ch] for ch in KRYPTOS_ALPHABET], dtype=np.int16)

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_PT_STD = np.array([STD_TO_IDX[CRIB_CHARS[i]] for i in CRIB_POS], dtype=np.int16)
NON_CRIB_POS = [i for i in range(N_LEN) if i not in CRIB_CHARS]

VOWEL_MASK_STD = np.array(
    [1 if ch in "AEIOU" else 0 for ch in STD_ALPHABET], dtype=np.int16
)

# 6 decryption modes: (alphabet_name, mode_name)
MODES: list[tuple[str, str]] = [
    ("STD", "vig"),
    ("STD", "beau"),
    ("STD", "var"),
    ("KRYPTOS", "vig"),
    ("KRYPTOS", "beau"),
    ("KRYPTOS", "var"),
]

# Precomputed decrypt lookup tables: DEC_LUT[mode_idx, c_std, k_std] -> p_std
DEC_LUT = np.zeros((6, 26, 26), dtype=np.int16)
ENC_LUT = np.zeros((6, 26, 26), dtype=np.int16)
for _m_idx, (_alpha_name, _mode) in enumerate(MODES):
    _alpha = STD_ALPHABET if _alpha_name == "STD" else KRYPTOS_ALPHABET
    _a2i = STD_TO_IDX if _alpha_name == "STD" else KRY_TO_IDX
    for _c_std in range(26):
        _c_a = _a2i[STD_ALPHABET[_c_std]]
        for _k_std in range(26):
            _k_a = _a2i[STD_ALPHABET[_k_std]]
            if _mode == "vig":
                _p_a = (_c_a - _k_a) % 26
                _enc_a = (_c_a + _k_a) % 26  # here _c_std acts as _p_std
            elif _mode == "beau":
                _p_a = (_k_a - _c_a) % 26
                _enc_a = (_k_a - _c_a) % 26
            else:  # var
                _p_a = (_c_a + _k_a) % 26
                _enc_a = (_c_a - _k_a) % 26
            DEC_LUT[_m_idx, _c_std, _k_std] = STD_TO_IDX[_alpha[_p_a]]
            ENC_LUT[_m_idx, _c_std, _k_std] = STD_TO_IDX[_alpha[_enc_a]]

# =============================================================================
# English Bigram Scorer (for 73-char non-crib verification)
# =============================================================================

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
    "NS": 0.51, "DI": 0.50, "FO": 0.49, "HO": 0.48, "PE": 0.48, "EC": 0.48,
    "PR": 0.47, "NO": 0.47, "CT": 0.46, "US": 0.45, "AC": 0.45, "OT": 0.44,
    "IL": 0.43, "TR": 0.43, "LY": 0.43, "NC": 0.42, "ET": 0.41, "UT": 0.41,
    "SS": 0.41, "SO": 0.40, "RS": 0.40, "UN": 0.40, "LO": 0.39, "WA": 0.39,
    "GE": 0.39, "IE": 0.39, "WH": 0.38, "EE": 0.38, "WI": 0.37, "EM": 0.37,
    "AD": 0.37, "OL": 0.37, "RT": 0.36, "PO": 0.36, "WE": 0.36, "NA": 0.35,
    "UL": 0.35, "NI": 0.34, "TS": 0.34, "MO": 0.33, "OW": 0.33, "PA": 0.32,
    "IM": 0.32, "MI": 0.32, "AI": 0.32, "SH": 0.32, "IR": 0.32, "SU": 0.31,
    "ID": 0.30, "OS": 0.29, "IV": 0.29, "IA": 0.29, "AM": 0.28, "FI": 0.28,
    "CI": 0.28, "VI": 0.27, "PL": 0.26, "IG": 0.26, "TU": 0.26, "EV": 0.25,
    "LD": 0.25, "RY": 0.25, "MP": 0.24, "FE": 0.24, "BL": 0.23, "AB": 0.23,
    "GH": 0.23, "TY": 0.23, "OP": 0.22, "WO": 0.22, "SA": 0.22, "AY": 0.22,
    "EX": 0.21, "KE": 0.21, "FR": 0.21, "OO": 0.21, "AV": 0.21, "AG": 0.20,
    "IF": 0.20, "AP": 0.20, "GR": 0.20, "OD": 0.20, "BO": 0.20, "SP": 0.19,
    "RD": 0.19, "DO": 0.19, "UC": 0.19, "BU": 0.19, "EI": 0.18, "OV": 0.18,
    "BY": 0.18, "RM": 0.18, "EP": 0.18, "TT": 0.18, "OC": 0.18, "FA": 0.18,
    "EF": 0.17, "CU": 0.17, "RN": 0.17, "SC": 0.17, "GI": 0.15, "DA": 0.15,
    "YO": 0.15, "CR": 0.15, "CL": 0.15, "DU": 0.15, "GA": 0.15, "QU": 0.15,
    "CK": 0.15, "EY": 0.14, "UP": 0.14, "GO": 0.14, "MY": 0.13, "KI": 0.12,
}
_BG_FLOOR = math.log(0.0002)
_BG_LOG: dict[str, float] = {k: math.log(v / 100.0) for k, v in _TOP_BIGRAMS.items()}


def bigram_log_score(text: str) -> float:
    """Average English bigram log-likelihood per bigram."""
    if len(text) < 2:
        return _BG_FLOOR
    s = text.upper()
    total = sum(_BG_LOG.get(s[i : i + 2], _BG_FLOOR) for i in range(len(s) - 1))
    return total / (len(s) - 1)


def non_crib_stats(plaintext: str) -> dict[str, float]:
    """Compute IoC and bigram score on the 73 non-crib characters."""
    nc = "".join(plaintext[i] for i in NON_CRIB_POS)
    # Also compute contiguous non-crib segments for honest bigram score
    segs = [plaintext[0:21], plaintext[34:63], plaintext[74:97]]
    bg_total = 0.0
    bg_cnt = 0
    for seg in segs:
        for i in range(len(seg) - 1):
            bg_total += _BG_LOG.get(seg[i : i + 2], _BG_FLOOR)
            bg_cnt += 1
    return {
        "non_crib_ioc": round(index_of_coincidence(nc), 5),
        "non_crib_bigram": round(bg_total / max(1, bg_cnt), 5),
        "full_ioc": round(index_of_coincidence(plaintext), 5),
    }


# =============================================================================
# Tableaux Definitions (stored as int16 arrays of STD indices 0..25, -1=blank)
# =============================================================================

def build_tableaux() -> dict[str, np.ndarray]:
    """Build 2D tableaux:
      - STD_26x26:     Standard 26x26 Vigenere tableau
      - KRYPTOS_26x26: KRYPTOS-keyed 26x26 tableau
      - PHYS_28x31:    Exact physical 28x31 right-side sculpture tableau
                       (blank at (0,0) and (27,0) encoded as -1)
      - BODY_26x30:    Pure 26x30 body of the physical sculpture tableau
    """
    std_tab = np.zeros((26, 26), dtype=np.int16)
    kry_tab = np.zeros((26, 26), dtype=np.int16)
    for r in range(26):
        for c in range(26):
            std_tab[r, c] = (r + c) % 26
            kry_tab[r, c] = STD_TO_IDX[KRYPTOS_ALPHABET[(r + c) % 26]]

    hdr = "ABCDEFGHIJKLMNOPQRSTUVWXYZABCD"  # 30 chars
    phys_tab = np.full((28, 31), -1, dtype=np.int16)
    for c, ch in enumerate(hdr):
        phys_tab[0, c + 1] = STD_TO_IDX[ch]
        phys_tab[27, c + 1] = STD_TO_IDX[ch]
    body_tab = np.zeros((26, 30), dtype=np.int16)
    for r in range(26):
        phys_tab[r + 1, 0] = r  # left key column A..Z
        shifted = KRYPTOS_ALPHABET[r:] + KRYPTOS_ALPHABET[:r]
        body30 = shifted + shifted[:4]
        for c, ch in enumerate(body30):
            val = STD_TO_IDX[ch]
            phys_tab[r + 1, c + 1] = val
            body_tab[r, c] = val

    assert phys_tab.shape == (28, 31)
    assert phys_tab[0, 0] == -1 and phys_tab[27, 0] == -1
    assert phys_tab[1, 0] == STD_TO_IDX["A"] and phys_tab[1, 1] == STD_TO_IDX["K"]
    assert body_tab.shape == (26, 30)

    return {
        "STD_26x26": std_tab,
        "KRYPTOS_26x26": kry_tab,
        "PHYS_28x31": phys_tab,
        "BODY_26x30": body_tab,
    }


TABLEAUX = build_tableaux()

# Compass direction tables
DIR4_CARD = [(-1, 0), (0, 1), (1, 0), (0, -1)]
DIR4_ORD = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
DIR8 = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
DIR16 = [
    (-1, 0), (-2, 1), (-1, 1), (-1, 2),
    (0, 1), (1, 2), (1, 1), (2, 1),
    (1, 0), (2, -1), (1, -1), (1, -2),
    (0, -1), (-1, -2), (-1, -1), (-2, -1),
]
KNIGHT8 = [(-2, 1), (-1, 2), (1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1)]
ALL_VECS_5 = [
    (dr, dc)
    for dr in range(-5, 6)
    for dc in range(-5, 6)
    if not (dr == 0 and dc == 0)
]
assert len(ALL_VECS_5) == 120


# =============================================================================
# Target Key Computation & Decryption Helpers
# =============================================================================

def compute_target_keys(ct_str: str) -> np.ndarray:
    """Return TARGET_KEYS of shape (6, 24) int16: required STD key index at CRIB_POS."""
    ct_std = np.array([STD_TO_IDX[ch] for ch in ct_str], dtype=np.int16)
    targets = np.zeros((6, len(CRIB_POS)), dtype=np.int16)
    for m_idx, (alpha_name, mode) in enumerate(MODES):
        alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
        a2i = STD_TO_IDX if alpha_name == "STD" else KRY_TO_IDX
        for j, pos in enumerate(CRIB_POS):
            c_a = a2i[ct_str[pos]]
            p_a = a2i[CRIB_CHARS[pos]]
            if mode == "vig":
                k_a = (c_a - p_a) % 26
            elif mode == "beau":
                k_a = (c_a + p_a) % 26
            else:  # var
                k_a = (p_a - c_a) % 26
            targets[m_idx, j] = STD_TO_IDX[alpha[k_a]]
    return targets


def decrypt_with_keystream(ct_str: str, ks_std: np.ndarray, mode_idx: int) -> str:
    ct_std = np.array([STD_TO_IDX[ch] for ch in ct_str], dtype=np.int16)
    pt_std = DEC_LUT[mode_idx, ct_std, ks_std]
    return "".join(STD_ALPHABET[i] for i in pt_std)


def encrypt_with_keystream(pt_str: str, ks_std: np.ndarray, mode_idx: int) -> str:
    pt_std = np.array([STD_TO_IDX[ch] for ch in pt_str], dtype=np.int16)
    ct_std = ENC_LUT[mode_idx, pt_std, ks_std]
    return "".join(STD_ALPHABET[i] for i in ct_std)


def reflect_1d_vec(pos: np.ndarray, vel: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Elastic bounce reflection on [0, limit-1] for vectorized arrays."""
    npos = pos + vel
    nvel = vel.copy()
    # Handle reflection (at most 1 bounce since |vel| <= 5 < limit-1)
    neg = npos < 0
    if np.any(neg):
        npos[neg] = -npos[neg]
        nvel[neg] = -nvel[neg]
    over = npos >= limit
    if np.any(over):
        npos[over] = 2 * (limit - 1) - npos[over]
        nvel[over] = -nvel[over]
    return npos, nvel


def reflect_1d_scalar(pos: int, vel: int, limit: int) -> tuple[int, int]:
    npos = pos + vel
    nvel = vel
    if npos < 0:
        npos = -npos
        nvel = -nvel
    elif npos >= limit:
        npos = 2 * (limit - 1) - npos
        nvel = -nvel
    return npos, nvel


def generate_single_walk_keystream(
    tab: np.ndarray,
    r0: int,
    c0: int,
    dr_seq: list[int],
    dc_seq: list[int],
    boundary: str,
    bounce_invert_vel: bool = True,
) -> np.ndarray:
    """Generate a single 97-char keystream (STD indices 0..25) for verification/encryption."""
    H, W = tab.shape
    ks = np.empty(N_LEN, dtype=np.int16)
    r, c = r0, c0
    sr, sc = 1, 1  # sign multipliers for bounce
    for t in range(N_LEN):
        val = tab[r, c]
        if val < 0:
            # Skip blank cell on physical sculpture by stepping once more
            dr = dr_seq[t - 1] * sr if t > 0 else dr_seq[0]
            dc = dc_seq[t - 1] * sc if t > 0 else dc_seq[0]
            if boundary == "torus":
                r = (r + dr) % H
                c = (c + dc) % W
            else:
                r, dr_new = reflect_1d_scalar(r, dr, H)
                c, dc_new = reflect_1d_scalar(c, dc, W)
                if bounce_invert_vel and dr != 0 and dr_new == -dr:
                    sr = -sr
                if bounce_invert_vel and dc != 0 and dc_new == -dc:
                    sc = -sc
            val = tab[r, c]
        ks[t] = val
        if t < N_LEN - 1:
            dr = dr_seq[t] * sr
            dc = dc_seq[t] * sc
            if boundary == "torus":
                r = (r + dr) % H
                c = (c + dc) % W
            else:
                r, dr_new = reflect_1d_scalar(r, dr, H)
                c, dc_new = reflect_1d_scalar(c, dc, W)
                if bounce_invert_vel and dr != 0 and dr_new == -dr:
                    sr = -sr
                if bounce_invert_vel and dc != 0 and dc_new == -dc:
                    sc = -sc
    return ks


# =============================================================================
# Vectorized Walk Keystream Evaluators (Parts A & B)
# =============================================================================

def _valid_starts(tab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H, W = tab.shape
    rs, cs = np.meshgrid(np.arange(H, dtype=np.int16), np.arange(W, dtype=np.int16), indexing="ij")
    rs = rs.ravel()
    cs = cs.ravel()
    valid = tab[rs, cs] >= 0
    return rs[valid], cs[valid]


def eval_walk_schedule_all_starts(
    tab: np.ndarray,
    r_starts: np.ndarray,
    c_starts: np.ndarray,
    dr_seq: np.ndarray,
    dc_seq: np.ndarray,
    boundary: str,
    target_keys: np.ndarray,
) -> tuple[int, int, int, int]:
    """Evaluate all starting coords (r_starts, c_starts) for one walk schedule.
    Returns (best_score, best_start_idx, best_mode_idx, count_ge_8).
    """
    H, W = tab.shape
    M = len(r_starts)
    has_blanks = (tab[0, 0] < 0)

    if boundary == "torus" and not has_blanks:
        # O(24) direct lookup using cumulative displacements!
        cum_r = np.zeros(N_LEN, dtype=np.int32)
        cum_c = np.zeros(N_LEN, dtype=np.int32)
        cum_r[1:] = np.cumsum(dr_seq)
        cum_c[1:] = np.cumsum(dc_seq)
        rr = (r_starts[:, None] + cum_r[CRIB_POS][None, :]) % H
        cc = (c_starts[:, None] + cum_c[CRIB_POS][None, :]) % W
        ks_crib = tab[rr, cc]  # (M, 24)
    else:
        r = r_starts.copy()
        c = c_starts.copy()
        sr = np.ones(M, dtype=np.int16)
        sc = np.ones(M, dtype=np.int16)
        ks_crib = np.empty((M, len(CRIB_POS)), dtype=np.int16)
        crib_ptr = 0
        next_crib = int(CRIB_POS[0])
        for t in range(N_LEN):
            vals = tab[r, c]
            if has_blanks:
                bl = vals < 0
                if np.any(bl):
                    dr_b = (dr_seq[t - 1] if t > 0 else dr_seq[0]) * sr[bl]
                    dc_b = (dc_seq[t - 1] if t > 0 else dc_seq[0]) * sc[bl]
                    if boundary == "torus":
                        r[bl] = (r[bl] + dr_b) % H
                        c[bl] = (c[bl] + dc_b) % W
                    else:
                        nr, ndr = reflect_1d_vec(r[bl], dr_b, H)
                        nc, ndc = reflect_1d_vec(c[bl], dc_b, W)
                        r[bl] = nr
                        c[bl] = nc
                        if (dr_seq[t - 1] if t > 0 else dr_seq[0]) != 0:
                            sr[bl] = np.where(ndr == -dr_b, -sr[bl], sr[bl])
                        if (dc_seq[t - 1] if t > 0 else dc_seq[0]) != 0:
                            sc[bl] = np.where(ndc == -dc_b, -sc[bl], sc[bl])
                    vals = tab[r, c]
            if t == next_crib:
                ks_crib[:, crib_ptr] = vals
                crib_ptr += 1
                if crib_ptr == len(CRIB_POS):
                    break
                next_crib = int(CRIB_POS[crib_ptr])
            dr_t = int(dr_seq[t])
            dc_t = int(dc_seq[t])
            if boundary == "torus":
                if dr_t:
                    r = (r + dr_t) % H
                if dc_t:
                    c = (c + dc_t) % W
            else:
                if dr_t:
                    vr = dr_t * sr
                    r, nvr = reflect_1d_vec(r, vr, H)
                    sr = np.where(nvr == -vr, -sr, sr)
                if dc_t:
                    vc = dc_t * sc
                    c, nvc = reflect_1d_vec(c, vc, W)
                    sc = np.where(nvc == -vc, -sc, sc)

    # Score against all 6 modes: (M, 6)
    scores = (ks_crib[:, None, :] == target_keys[None, :, :]).sum(axis=2)
    flat_idx = int(np.argmax(scores))
    s_idx, m_idx = divmod(flat_idx, 6)
    best_score = int(scores[s_idx, m_idx])
    ge8 = int(np.sum(scores >= 8))
    return best_score, s_idx, m_idx, ge8


# =============================================================================
# Part A: Constant-Vector 2D Compass Walk
# =============================================================================

def run_part_a(
    ct_str: str,
    tableaux_to_run: list[str] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    target_keys = compute_target_keys(ct_str)
    if tableaux_to_run is None:
        tableaux_to_run = ["STD_26x26", "KRYPTOS_26x26", "PHYS_28x31", "BODY_26x30"]

    total_keystreams = 0
    total_evals = 0
    best_overall = -1
    count_ge8 = 0
    top_hits: list[dict[str, Any]] = []

    for tname in tableaux_to_run:
        tab = TABLEAUX[tname]
        r_starts, c_starts = _valid_starts(tab)
        n_starts = len(r_starts)
        for boundary in ("torus", "bounce"):
            for dr, dc in ALL_VECS_5:
                dr_seq = np.full(N_LEN - 1, dr, dtype=np.int16)
                dc_seq = np.full(N_LEN - 1, dc, dtype=np.int16)
                sc, s_idx, m_idx, ge8 = eval_walk_schedule_all_starts(
                    tab, r_starts, c_starts, dr_seq, dc_seq, boundary, target_keys
                )
                total_keystreams += n_starts
                total_evals += n_starts * 6
                count_ge8 += ge8
                if sc > best_overall:
                    best_overall = sc
                if sc >= max(6, best_overall - 1):
                    r0 = int(r_starts[s_idx])
                    c0 = int(c_starts[s_idx])
                    top_hits.append({
                        "score": sc,
                        "tableau": tname,
                        "boundary": boundary,
                        "r0": r0,
                        "c0": c0,
                        "dr": dr,
                        "dc": dc,
                        "mode": f"{MODES[m_idx][0]}/{MODES[m_idx][1]}",
                        "mode_idx": m_idx,
                    })

    top_hits.sort(key=lambda x: (-x["score"], x["tableau"], x["boundary"]))
    top_hits = top_hits[:top_k]
    # Reconstruct full plaintext & non-crib stats for top hits
    for hit in top_hits:
        tab = TABLEAUX[hit["tableau"]]
        dr_seq = [hit["dr"]] * (N_LEN - 1)
        dc_seq = [hit["dc"]] * (N_LEN - 1)
        ks = generate_single_walk_keystream(
            tab, hit["r0"], hit["c0"], dr_seq, dc_seq, hit["boundary"]
        )
        pt = decrypt_with_keystream(ct_str, ks, hit["mode_idx"])
        hit["plaintext"] = pt
        hit["stats"] = non_crib_stats(pt)
        m_chk, _ = check_cribs(pt)
        assert m_chk == hit["score"], f"Part A verify mismatch: {m_chk} != {hit['score']}"

    return {
        "total_keystreams": total_keystreams,
        "total_evals": total_evals,
        "best_score": best_overall,
        "count_ge8": count_ge8,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "top_hits": top_hits,
    }


# =============================================================================
# Part B: Rotating & Zigzag 2D Compass Walks
# =============================================================================

def _make_rotating_schedule(
    dirs: list[tuple[int, int]], d0: int, k: int, sense: int
) -> tuple[np.ndarray, np.ndarray]:
    n_dirs = len(dirs)
    dr_seq = np.empty(N_LEN - 1, dtype=np.int16)
    dc_seq = np.empty(N_LEN - 1, dtype=np.int16)
    for t in range(N_LEN - 1):
        d_idx = (d0 + sense * (t // k)) % n_dirs
        dr_seq[t] = dirs[d_idx][0]
        dc_seq[t] = dirs[d_idx][1]
    return dr_seq, dc_seq


def _make_zigzag_schedule(
    v1: tuple[int, int], v2: tuple[int, int], m: int
) -> tuple[np.ndarray, np.ndarray]:
    dr_seq = np.empty(N_LEN - 1, dtype=np.int16)
    dc_seq = np.empty(N_LEN - 1, dtype=np.int16)
    for t in range(N_LEN - 1):
        v = v1 if ((t // m) % 2 == 0) else v2
        dr_seq[t] = v[0]
        dc_seq[t] = v[1]
    return dr_seq, dc_seq


def run_part_b(
    ct_str: str,
    tableaux_to_run: list[str] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    target_keys = compute_target_keys(ct_str)
    if tableaux_to_run is None:
        tableaux_to_run = ["STD_26x26", "KRYPTOS_26x26", "PHYS_28x31"]

    # Pre-build schedules
    rot_schedules: list[tuple[str, int, int, int, np.ndarray, np.ndarray]] = []
    for dname, dirs in (("DIR8", DIR8), ("DIR16", DIR16), ("KNIGHT8", KNIGHT8)):
        for d0 in range(len(dirs)):
            for k in range(1, 9):
                for sense in (1, -1):
                    dr_seq, dc_seq = _make_rotating_schedule(dirs, d0, k, sense)
                    rot_schedules.append((dname, d0, k, sense, dr_seq, dc_seq))

    zz_schedules: list[tuple[tuple[int, int], tuple[int, int], int, np.ndarray, np.ndarray]] = []
    for i, v1 in enumerate(DIR16):
        for j, v2 in enumerate(DIR16):
            if i == j:
                continue
            for m in (1, 2):
                dr_seq, dc_seq = _make_zigzag_schedule(v1, v2, m)
                zz_schedules.append((v1, v2, m, dr_seq, dc_seq))

    # Run B1 (Rotating)
    b1_ks, b1_evals, b1_best, b1_ge8 = 0, 0, -1, 0
    b1_hits: list[dict[str, Any]] = []
    for tname in tableaux_to_run:
        tab = TABLEAUX[tname]
        r_starts, c_starts = _valid_starts(tab)
        n_starts = len(r_starts)
        for boundary in ("torus", "bounce"):
            for dname, d0, k, sense, dr_seq, dc_seq in rot_schedules:
                sc, s_idx, m_idx, ge8 = eval_walk_schedule_all_starts(
                    tab, r_starts, c_starts, dr_seq, dc_seq, boundary, target_keys
                )
                b1_ks += n_starts
                b1_evals += n_starts * 6
                b1_ge8 += ge8
                if sc > b1_best:
                    b1_best = sc
                if sc >= max(7, b1_best - 1):
                    b1_hits.append({
                        "score": sc,
                        "sub": "rotating",
                        "tableau": tname,
                        "boundary": boundary,
                        "dir_list": dname,
                        "d0": d0,
                        "k": k,
                        "sense": "CW" if sense == 1 else "CCW",
                        "r0": int(r_starts[s_idx]),
                        "c0": int(c_starts[s_idx]),
                        "mode": f"{MODES[m_idx][0]}/{MODES[m_idx][1]}",
                        "mode_idx": m_idx,
                    })

    b1_hits.sort(key=lambda x: -x["score"])
    b1_hits = b1_hits[:top_k]
    dir_map = {"DIR8": DIR8, "DIR16": DIR16, "KNIGHT8": KNIGHT8}
    for hit in b1_hits:
        dr_seq, dc_seq = _make_rotating_schedule(
            dir_map[hit["dir_list"]], hit["d0"], hit["k"], 1 if hit["sense"] == "CW" else -1
        )
        ks = generate_single_walk_keystream(
            TABLEAUX[hit["tableau"]], hit["r0"], hit["c0"], dr_seq.tolist(), dc_seq.tolist(), hit["boundary"]
        )
        pt = decrypt_with_keystream(ct_str, ks, hit["mode_idx"])
        hit["plaintext"] = pt
        hit["stats"] = non_crib_stats(pt)
        assert check_cribs(pt)[0] == hit["score"]

    # Run B2 (Zigzag)
    b2_ks, b2_evals, b2_best, b2_ge8 = 0, 0, -1, 0
    b2_hits: list[dict[str, Any]] = []
    for tname in tableaux_to_run:
        tab = TABLEAUX[tname]
        r_starts, c_starts = _valid_starts(tab)
        n_starts = len(r_starts)
        for boundary in ("torus", "bounce"):
            for v1, v2, m, dr_seq, dc_seq in zz_schedules:
                sc, s_idx, m_idx, ge8 = eval_walk_schedule_all_starts(
                    tab, r_starts, c_starts, dr_seq, dc_seq, boundary, target_keys
                )
                b2_ks += n_starts
                b2_evals += n_starts * 6
                b2_ge8 += ge8
                if sc > b2_best:
                    b2_best = sc
                if sc >= max(7, b2_best - 1):
                    b2_hits.append({
                        "score": sc,
                        "sub": "zigzag",
                        "tableau": tname,
                        "boundary": boundary,
                        "v1": list(v1),
                        "v2": list(v2),
                        "m": m,
                        "r0": int(r_starts[s_idx]),
                        "c0": int(c_starts[s_idx]),
                        "mode": f"{MODES[m_idx][0]}/{MODES[m_idx][1]}",
                        "mode_idx": m_idx,
                    })

    b2_hits.sort(key=lambda x: -x["score"])
    b2_hits = b2_hits[:top_k]
    for hit in b2_hits:
        dr_seq, dc_seq = _make_zigzag_schedule(tuple(hit["v1"]), tuple(hit["v2"]), hit["m"])
        ks = generate_single_walk_keystream(
            TABLEAUX[hit["tableau"]], hit["r0"], hit["c0"], dr_seq.tolist(), dc_seq.tolist(), hit["boundary"]
        )
        pt = decrypt_with_keystream(ct_str, ks, hit["mode_idx"])
        hit["plaintext"] = pt
        hit["stats"] = non_crib_stats(pt)
        assert check_cribs(pt)[0] == hit["score"]

    return {
        "rotating": {
            "n_schedules": len(rot_schedules),
            "total_keystreams": b1_ks,
            "total_evals": b1_evals,
            "best_score": b1_best,
            "count_ge8": b1_ge8,
            "top_hits": b1_hits,
        },
        "zigzag": {
            "n_schedules": len(zz_schedules),
            "total_keystreams": b2_ks,
            "total_evals": b2_evals,
            "best_score": b2_best,
            "count_ge8": b2_ge8,
            "top_hits": b2_hits,
        },
        "total_evals": b1_evals + b2_evals,
        "best_score": max(b1_best, b2_best),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Part C1: Coordinate Jump Ciphers (Fixed, Periodic, Prev-Char-Dependent)
# =============================================================================

def _jump_coord(r: np.ndarray, c: np.ndarray, dr: np.ndarray | int, dc: np.ndarray | int, H: int, W: int, boundary: str) -> tuple[np.ndarray, np.ndarray]:
    if boundary == "torus":
        return (r + dr) % H, (c + dc) % W
    # Bounce jump (single reflection on [0, H-1], [0, W-1])
    nr = r + dr
    nr = np.where(nr < 0, -nr, np.where(nr >= H, 2 * (H - 1) - nr, nr))
    nc = c + dc
    nc = np.where(nc < 0, -nc, np.where(nc >= W, 2 * (W - 1) - nc, nc))
    return nr, nc


def decrypt_c1_batch(
    ct_std: np.ndarray,
    tab: np.ndarray,
    state_model: str,
    jump_type: str,
    jump_param: Any,
    boundary: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized C1 decryption across all 26 seeds x 6 modes = 156 trajectories.
    state_model: 'prevP_prevC', 'prevC_pos', 'prevP_pos'
    jump_type: 'fixed' ((dr,dc)), 'periodic' (dr_arr, dc_arr), 'prev_dep' (dir_table, driver)
    Returns (scores[156], pts[156, 97]).
    """
    H, W = tab.shape
    has_blanks = (tab[0, 0] < 0)
    # 156 trajectories: seed in 0..25, mode in 0..5
    seeds = np.repeat(np.arange(26, dtype=np.int16), 6)
    modes = np.tile(np.arange(6, dtype=np.int16), 26)
    M = 156

    prev_p = seeds.copy()
    prev_c = seeds.copy()
    pts = np.empty((M, N_LEN), dtype=np.int16)

    if jump_type == "prev_dep":
        dir_r_lut, dir_c_lut, driver_kind = jump_param
        n_dirs = len(dir_r_lut)

    for t in range(N_LEN):
        if state_model == "prevP_prevC":
            base_r = prev_p % H
            base_c = prev_c % W
        elif state_model == "prevC_pos":
            base_r = prev_c % H
            base_c = np.full(M, t % W, dtype=np.int16)
        else:  # prevP_pos
            base_r = prev_p % H
            base_c = np.full(M, t % W, dtype=np.int16)

        if jump_type == "fixed":
            dr, dc = jump_param
        elif jump_type == "periodic":
            dr = int(jump_param[0][t])
            dc = int(jump_param[1][t])
        else:  # prev_dep
            drv = prev_p if driver_kind == "P" else prev_c
            d_idx = drv % n_dirs
            dr = dir_r_lut[d_idx]
            dc = dir_c_lut[d_idx]

        r, c = _jump_coord(base_r, base_c, dr, dc, H, W, boundary)
        k_val = tab[r, c]
        if has_blanks:
            bl = k_val < 0
            if np.any(bl):
                r2 = (r[bl] + 1) % H
                c2 = (c[bl] + 1) % W
                k_val = k_val.copy()
                k_val[bl] = tab[r2, c2]

        c_t = int(ct_std[t])
        p_t = DEC_LUT[modes, c_t, k_val]
        pts[:, t] = p_t
        prev_p = p_t
        prev_c = np.full(M, c_t, dtype=np.int16)

    scores = (pts[:, CRIB_POS] == CRIB_PT_STD[None, :]).sum(axis=1)
    return scores, pts


def encrypt_c1_single(
    pt_str: str,
    tab: np.ndarray,
    state_model: str,
    jump_type: str,
    jump_param: Any,
    boundary: str,
    seed: int,
    mode_idx: int,
) -> str:
    """Single-trajectory C1 encryption for planted synthetic positive tests."""
    H, W = tab.shape
    has_blanks = (tab[0, 0] < 0)
    prev_p = seed
    prev_c = seed
    ct_out: list[str] = []
    if jump_type == "prev_dep":
        dir_r_lut, dir_c_lut, driver_kind = jump_param
        n_dirs = len(dir_r_lut)
    for t, ch in enumerate(pt_str):
        p_t = STD_TO_IDX[ch]
        if state_model == "prevP_prevC":
            base_r, base_c = prev_p % H, prev_c % W
        elif state_model == "prevC_pos":
            base_r, base_c = prev_c % H, t % W
        else:
            base_r, base_c = prev_p % H, t % W

        if jump_type == "fixed":
            dr, dc = jump_param
        elif jump_type == "periodic":
            dr, dc = int(jump_param[0][t]), int(jump_param[1][t])
        else:
            drv = prev_p if driver_kind == "P" else prev_c
            d_idx = drv % n_dirs
            dr, dc = int(dir_r_lut[d_idx]), int(dir_c_lut[d_idx])

        r_arr, c_arr = _jump_coord(
            np.array([base_r], dtype=np.int16),
            np.array([base_c], dtype=np.int16),
            dr, dc, H, W, boundary,
        )
        r, c = int(r_arr[0]), int(c_arr[0])
        k_val = int(tab[r, c])
        if has_blanks and k_val < 0:
            k_val = int(tab[(r + 1) % H, (c + 1) % W])
        c_t = int(ENC_LUT[mode_idx, p_t, k_val])
        ct_out.append(STD_ALPHABET[c_t])
        prev_p = p_t
        prev_c = c_t
    return "".join(ct_out)


def run_part_c1(ct_str: str, top_k: int = 10) -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_std = np.array([STD_TO_IDX[ch] for ch in ct_str], dtype=np.int16)
    total_evals = 0
    best_overall = -1
    count_ge8 = 0
    top_hits: list[dict[str, Any]] = []

    def _record(scores: np.ndarray, pts: np.ndarray, meta: dict[str, Any]) -> None:
        nonlocal total_evals, best_overall, count_ge8
        total_evals += len(scores)
        count_ge8 += int(np.sum(scores >= 8))
        idx = int(np.argmax(scores))
        sc = int(scores[idx])
        if sc > best_overall:
            best_overall = sc
        if sc >= max(6, best_overall - 1):
            seed = idx // 6
            m_idx = idx % 6
            pt = "".join(STD_ALPHABET[v] for v in pts[idx])
            hit = dict(meta)
            hit.update({
                "score": sc,
                "seed": seed,
                "mode": f"{MODES[m_idx][0]}/{MODES[m_idx][1]}",
                "plaintext": pt,
                "stats": non_crib_stats(pt),
            })
            top_hits.append(hit)

    # 1) Fixed vector jumps
    for tname in ("STD_26x26", "KRYPTOS_26x26", "PHYS_28x31"):
        tab = TABLEAUX[tname]
        for boundary in ("torus", "bounce"):
            for state_model in ("prevP_prevC", "prevC_pos", "prevP_pos"):
                for dr, dc in ALL_VECS_5:
                    scores, pts = decrypt_c1_batch(
                        ct_std, tab, state_model, "fixed", (dr, dc), boundary
                    )
                    _record(scores, pts, {
                        "sub": "c1_fixed",
                        "tableau": tname,
                        "boundary": boundary,
                        "state_model": state_model,
                        "dr": dr,
                        "dc": dc,
                    })

    # 2) Periodic vector jumps (DIR4_card, DIR4_ord, DIR8, DIR16, KNIGHT8 x CW/CCW x start phase)
    per_tables = [
        ("DIR4_CARD", DIR4_CARD),
        ("DIR4_ORD", DIR4_ORD),
        ("DIR8", DIR8),
        ("DIR16", DIR16),
        ("KNIGHT8", KNIGHT8),
    ]
    for tname in ("STD_26x26", "KRYPTOS_26x26"):
        tab = TABLEAUX[tname]
        for boundary in ("torus", "bounce"):
            for state_model in ("prevP_prevC", "prevC_pos", "prevP_pos"):
                for dname, dirs in per_tables:
                    nd = len(dirs)
                    for sense in (1, -1):
                        for d0 in range(nd):
                            dr_arr = np.array([dirs[(d0 + sense * t) % nd][0] for t in range(N_LEN)], dtype=np.int16)
                            dc_arr = np.array([dirs[(d0 + sense * t) % nd][1] for t in range(N_LEN)], dtype=np.int16)
                            scores, pts = decrypt_c1_batch(
                                ct_std, tab, state_model, "periodic", (dr_arr, dc_arr), boundary
                            )
                            _record(scores, pts, {
                                "sub": "c1_periodic",
                                "tableau": tname,
                                "boundary": boundary,
                                "state_model": state_model,
                                "dir_list": dname,
                                "sense": "CW" if sense == 1 else "CCW",
                                "d0": d0,
                            })

    # 3) Prev-char-dependent jump vectors
    for tname in ("STD_26x26", "KRYPTOS_26x26"):
        tab = TABLEAUX[tname]
        for boundary in ("torus", "bounce"):
            for state_model in ("prevP_prevC", "prevC_pos", "prevP_pos"):
                for dname, dirs in per_tables:
                    for sense in (1, -1):
                        d_ordered = dirs if sense == 1 else dirs[::-1]
                        dr_lut = np.array([v[0] for v in d_ordered], dtype=np.int16)
                        dc_lut = np.array([v[1] for v in d_ordered], dtype=np.int16)
                        for drv in ("P", "C"):
                            scores, pts = decrypt_c1_batch(
                                ct_std, tab, state_model, "prev_dep", (dr_lut, dc_lut, drv), boundary
                            )
                            _record(scores, pts, {
                                "sub": "c1_prev_dep",
                                "tableau": tname,
                                "boundary": boundary,
                                "state_model": state_model,
                                "dir_list": dname,
                                "sense": "CW" if sense == 1 else "CCW",
                                "driver": drv,
                            })

    top_hits.sort(key=lambda x: -x["score"])
    top_hits = top_hits[:top_k]
    for hit in top_hits:
        assert check_cribs(hit["plaintext"])[0] == hit["score"]

    return {
        "total_evals": total_evals,
        "best_score": best_overall,
        "count_ge8": count_ge8,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "top_hits": top_hits,
    }


# =============================================================================
# Part C2: Character-Driven 2D Tableau Walk (All 26x26 starts x 6 modes)
# =============================================================================

def _build_char_step_lut(rule_kind: str, param: Any, alpha_order: str = "STD") -> tuple[np.ndarray, np.ndarray]:
    """Return (dr_lut[26], dc_lut[26]) indexed by STD letter index 0..25."""
    dr_lut = np.zeros(26, dtype=np.int16)
    dc_lut = np.zeros(26, dtype=np.int16)
    order_idx = np.arange(26) if alpha_order == "STD" else STD_TO_KRY
    if rule_kind == "vowel_cons":
        v_vow, v_con = param
        for i in range(26):
            v = v_vow if VOWEL_MASK_STD[i] else v_con
            dr_lut[i], dc_lut[i] = v[0], v[1]
    else:
        dirs = param
        nd = len(dirs)
        for i in range(26):
            v = dirs[int(order_idx[i]) % nd]
            dr_lut[i], dc_lut[i] = v[0], v[1]
    return dr_lut, dc_lut


def eval_c2_walk_all_starts(
    ct_std: np.ndarray,
    tab: np.ndarray,
    r_starts: np.ndarray,
    c_starts: np.ndarray,
    dr_lut: np.ndarray,
    dc_lut: np.ndarray,
    driver: str,
    boundary: str,
    target_keys: np.ndarray,
) -> tuple[int, int, int, int]:
    """Vectorized C2 evaluation across all (r0, c0) x 6 modes.
    Returns (best_score, best_start_idx, best_mode_idx, count_ge8).
    """
    H, W = tab.shape
    has_blanks = (tab[0, 0] < 0)
    n_starts = len(r_starts)

    if driver == "C":
        # CT-driven: step sequence is independent of cipher mode!
        dr_seq = dr_lut[ct_std[:-1]]
        dc_seq = dc_lut[ct_std[:-1]]
        sc, s_idx, m_idx, ge8 = eval_walk_schedule_all_starts(
            tab, r_starts, c_starts, dr_seq, dc_seq, boundary, target_keys
        )
        return sc, [(s_idx, m_idx)], ge8

    # PT-driven: vectorize across n_starts * 6 trajectories
    M = n_starts * 6
    r = np.repeat(r_starts, 6).astype(np.int16)
    c = np.repeat(c_starts, 6).astype(np.int16)
    modes = np.tile(np.arange(6, dtype=np.int16), n_starts)
    scores = np.zeros(M, dtype=np.int16)

    crib_map = {int(pos): int(CRIB_PT_STD[j]) for j, pos in enumerate(CRIB_POS)}

    for t in range(N_LEN):
        k_val = tab[r, c]
        if has_blanks:
            bl = k_val < 0
            if np.any(bl):
                r[bl] = (r[bl] + 1) % H
                c[bl] = (c[bl] + 1) % W
                k_val = tab[r, c]
        p_t = DEC_LUT[modes, int(ct_std[t]), k_val]
        if t in crib_map:
            scores += (p_t == crib_map[t])
        if t < N_LEN - 1:
            dr = dr_lut[p_t]
            dc = dc_lut[p_t]
            if boundary == "torus":
                r = (r + dr) % H
                c = (c + dc) % W
            else:
                r, _ = reflect_1d_vec(r, dr, H)
                c, _ = reflect_1d_vec(c, dc, W)

    flat_idx = int(np.argmax(scores))
    best_score = int(scores[flat_idx])
    ge8 = int(np.sum(scores >= 8))
    if best_score >= 20:
        ties = np.flatnonzero(scores == best_score)[:30]
        pairs = [(int(fi) // 6, int(fi) % 6) for fi in ties]
    else:
        pairs = [(flat_idx // 6, flat_idx % 6)]
    return best_score, pairs, ge8


def simulate_c2_single(
    text_str: str,
    tab: np.ndarray,
    r0: int,
    c0: int,
    dr_lut: np.ndarray,
    dc_lut: np.ndarray,
    driver: str,
    boundary: str,
    mode_idx: int,
    encrypt: bool = False,
) -> str:
    """Single-trajectory C2 encrypt/decrypt for verification & planted synthetic tests."""
    H, W = tab.shape
    has_blanks = (tab[0, 0] < 0)
    r, c = r0, c0
    sr, sc = 1, 1  # only used for CT-driven bounce to match eval_walk_schedule_all_starts
    out: list[str] = []
    for t, ch in enumerate(text_str):
        in_val = STD_TO_IDX[ch]
        k_val = int(tab[r, c])
        if has_blanks and k_val < 0:
            if driver == "C":
                dr_b = int(dr_lut[STD_TO_IDX[text_str[t - 1]] if t > 0 else 0]) * sr
                dc_b = int(dc_lut[STD_TO_IDX[text_str[t - 1]] if t > 0 else 0]) * sc
                if boundary == "torus":
                    r, c = (r + dr_b) % H, (c + dc_b) % W
                else:
                    r, nr = reflect_1d_scalar(r, dr_b, H)
                    c, nc = reflect_1d_scalar(c, dc_b, W)
                    if dr_b != 0 and nr == -dr_b:
                        sr = -sr
                    if dc_b != 0 and nc == -dc_b:
                        sc = -sc
            else:
                r, c = (r + 1) % H, (c + 1) % W
            k_val = int(tab[r, c])

        if encrypt:
            p_t = in_val
            c_t = int(ENC_LUT[mode_idx, p_t, k_val])
            out.append(STD_ALPHABET[c_t])
        else:
            c_t = in_val
            p_t = int(DEC_LUT[mode_idx, c_t, k_val])
            out.append(STD_ALPHABET[p_t])

        if t < N_LEN - 1:
            drv_val = p_t if driver == "P" else c_t
            dr = int(dr_lut[drv_val])
            dc = int(dc_lut[drv_val])
            if boundary == "torus":
                r = (r + dr) % H
                c = (c + dc) % W
            else:
                if driver == "C":
                    dr_s = dr * sr
                    dc_s = dc * sc
                    r, nr = reflect_1d_scalar(r, dr_s, H)
                    c, nc = reflect_1d_scalar(c, dc_s, W)
                    if dr != 0 and nr == -dr_s:
                        sr = -sr
                    if dc != 0 and nc == -dc_s:
                        sc = -sc
                else:
                    r, _ = reflect_1d_scalar(r, dr, H)
                    c, _ = reflect_1d_scalar(c, dc, W)
    return "".join(out)


def run_part_c2(ct_str: str, top_k: int = 10) -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_std = np.array([STD_TO_IDX[ch] for ch in ct_str], dtype=np.int16)
    target_keys = compute_target_keys(ct_str)

    # Build all C2 attribute rules
    rules: list[tuple[str, np.ndarray, np.ndarray]] = []
    # 1) Vowel/Consonant: all 56 ordered pairs from DIR8 + ENE/WSW pairs
    vc_pairs = [(v1, v2) for i, v1 in enumerate(DIR8) for j, v2 in enumerate(DIR8) if i != j]
    vc_pairs.extend([
        ((-1, 2), (1, -2)),
        ((1, -2), (-1, 2)),
        ((-1, 2), (0, 1)),
        ((0, 1), (-1, 2)),
    ])
    for v1, v2 in vc_pairs:
        dr_lut, dc_lut = _build_char_step_lut("vowel_cons", (v1, v2))
        rules.append((f"vowel_cons_{v1}_{v2}", dr_lut, dc_lut))

    # 2) mod4, mod8, mod16 (CW & CCW, STD & KRYPTOS ordering)
    mod_specs = [
        ("mod4_card", DIR4_CARD),
        ("mod4_ord", DIR4_ORD),
        ("mod8_dir8", DIR8),
        ("mod8_knight8", KNIGHT8),
        ("mod16_dir16", DIR16),
    ]
    for mname, dirs in mod_specs:
        for sense, d_ord in (("CW", dirs), ("CCW", dirs[::-1])):
            for a_ord in ("STD", "KRYPTOS"):
                dr_lut, dc_lut = _build_char_step_lut("mod", d_ord, a_ord)
                rules.append((f"{mname}_{sense}_{a_ord}", dr_lut, dc_lut))

    total_evals = 0
    best_overall = -1
    count_ge8 = 0
    top_hits: list[dict[str, Any]] = []

    for tname in ("STD_26x26", "KRYPTOS_26x26"):
        tab = TABLEAUX[tname]
        r_starts, c_starts = _valid_starts(tab)
        n_starts = len(r_starts)
        for boundary in ("torus", "bounce"):
            for driver in ("P", "C"):
                for rname, dr_lut, dc_lut in rules:
                    sc, pairs, ge8 = eval_c2_walk_all_starts(
                        ct_std, tab, r_starts, c_starts, dr_lut, dc_lut, driver, boundary, target_keys
                    )
                    total_evals += n_starts * 6
                    count_ge8 += ge8
                    if sc > best_overall:
                        best_overall = sc
                    if sc >= max(7, best_overall - 1):
                        for s_idx, m_idx in pairs:
                            top_hits.append({
                                "score": sc,
                                "tableau": tname,
                                "boundary": boundary,
                                "driver": "prev_PT" if driver == "P" else "prev_CT",
                                "driver_code": driver,
                                "rule": rname,
                                "r0": int(r_starts[s_idx]),
                                "c0": int(c_starts[s_idx]),
                                "mode": f"{MODES[m_idx][0]}/{MODES[m_idx][1]}",
                                "mode_idx": m_idx,
                                "_dr_lut": dr_lut,
                                "_dc_lut": dc_lut,
                            })

    # Also test mod4/mod8/mod16 on PHYS_28x31
    phys_tab = TABLEAUX["PHYS_28x31"]
    pr_starts, pc_starts = _valid_starts(phys_tab)
    pn_starts = len(pr_starts)
    mod_only_rules = [r for r in rules if r[0].startswith("mod")]
    for boundary in ("torus", "bounce"):
        for driver in ("P", "C"):
            for rname, dr_lut, dc_lut in mod_only_rules:
                sc, pairs, ge8 = eval_c2_walk_all_starts(
                    ct_std, phys_tab, pr_starts, pc_starts, dr_lut, dc_lut, driver, boundary, target_keys
                )
                total_evals += pn_starts * 6
                count_ge8 += ge8
                if sc > best_overall:
                    best_overall = sc
                if sc >= max(7, best_overall - 1):
                    for s_idx, m_idx in pairs:
                        top_hits.append({
                            "score": sc,
                            "tableau": "PHYS_28x31",
                            "boundary": boundary,
                            "driver": "prev_PT" if driver == "P" else "prev_CT",
                            "driver_code": driver,
                            "rule": rname,
                            "r0": int(pr_starts[s_idx]),
                            "c0": int(pc_starts[s_idx]),
                            "mode": f"{MODES[m_idx][0]}/{MODES[m_idx][1]}",
                            "mode_idx": m_idx,
                            "_dr_lut": dr_lut,
                            "_dc_lut": dc_lut,
                        })

    top_hits.sort(key=lambda x: -x["score"])
    # Keep all 24/24 ties (up to 60) so we can rank by non-crib English bigram
    keep_n = max(top_k, sum(1 for h in top_hits if h["score"] >= 20))
    top_hits = top_hits[: min(keep_n, 60)]
    for hit in top_hits:
        pt = simulate_c2_single(
            ct_str,
            TABLEAUX[hit["tableau"]],
            hit["r0"],
            hit["c0"],
            hit.pop("_dr_lut"),
            hit.pop("_dc_lut"),
            hit.pop("driver_code"),
            hit["boundary"],
            hit["mode_idx"],
            encrypt=False,
        )
        hit["plaintext"] = pt
        hit["stats"] = non_crib_stats(pt)
        assert check_cribs(pt)[0] == hit["score"], f"C2 verify failed: {check_cribs(pt)[0]} != {hit['score']}"
    top_hits.sort(key=lambda x: (-x["score"], -x["stats"]["non_crib_bigram"]))
    top_hits = top_hits[:top_k]

    return {
        "n_rules": len(rules),
        "total_evals": total_evals,
        "best_score": best_overall,
        "count_ge8": count_ge8,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "top_hits": top_hits,
    }


# =============================================================================
# Planted Synthetic Positive Tests (Requirement 1)
# =============================================================================

SYNTHETIC_PT = (
    "THECOMPASSPOINTSTOWAR"  # 0..20 (21)
    "EASTNORTHEAST"          # 21..33 (13)
    "INTHEGARDENSNEARTHEOLDWALLSOF"  # 34..62 (29)
    "BERLINCLOCK"            # 63..73 (11)
    "WHEREALLTHESECRETSLIEIN"  # 74..96 (23)
)
assert len(SYNTHETIC_PT) == 97
assert check_cribs(SYNTHETIC_PT) == (24, 24)


def run_synthetic_positives() -> dict[str, Any]:
    """Plant synthetic ciphertexts for Parts A, B1, B2, C1, C2 and assert 100% recovery."""
    results: dict[str, Any] = {}

    # 1) Part A positive: KRYPTOS_26x26, bounce, r0=7, c0=13, ENE (-1, +2), KRYPTOS/vig (mode 3)
    ks_a = generate_single_walk_keystream(
        TABLEAUX["KRYPTOS_26x26"], 7, 13, [-1] * (N_LEN - 1), [2] * (N_LEN - 1), "bounce"
    )
    ct_a = encrypt_with_keystream(SYNTHETIC_PT, ks_a, 3)
    res_a = run_part_a(ct_a, tableaux_to_run=["KRYPTOS_26x26"], top_k=3)
    assert res_a["best_score"] == 24, f"Part A positive failed: {res_a['best_score']}"
    assert any(h["plaintext"] == SYNTHETIC_PT for h in res_a["top_hits"]), "Part A exact PT not recovered!"
    results["part_a"] = {"passed": True, "score": res_a["best_score"], "exact_pt": True, "hit": res_a["top_hits"][0]}

    # 2) Part B1 positive: STD_26x26, torus, DIR16, d0=3, k=4, CCW (-1), r0=11, c0=5, STD/beau (mode 1)
    dr_b1, dc_b1 = _make_rotating_schedule(DIR16, 3, 4, -1)
    ks_b1 = generate_single_walk_keystream(
        TABLEAUX["STD_26x26"], 11, 5, dr_b1.tolist(), dc_b1.tolist(), "torus"
    )
    ct_b1 = encrypt_with_keystream(SYNTHETIC_PT, ks_b1, 1)
    res_b1 = run_part_b(ct_b1, tableaux_to_run=["STD_26x26"], top_k=3)
    assert res_b1["rotating"]["best_score"] == 24
    assert any(h["plaintext"] == SYNTHETIC_PT for h in res_b1["rotating"]["top_hits"])
    results["part_b_rotating"] = {"passed": True, "score": 24, "exact_pt": True, "hit": res_b1["rotating"]["top_hits"][0]}

    # 3) Part B2 positive: PHYS_28x31, bounce, zigzag (-1,2) & (1,1), m=1, r0=10, c0=15, KRYPTOS/var (mode 5)
    dr_b2, dc_b2 = _make_zigzag_schedule((-1, 2), (1, 1), 1)
    ks_b2 = generate_single_walk_keystream(
        TABLEAUX["PHYS_28x31"], 10, 15, dr_b2.tolist(), dc_b2.tolist(), "bounce"
    )
    ct_b2 = encrypt_with_keystream(SYNTHETIC_PT, ks_b2, 5)
    res_b2 = run_part_b(ct_b2, tableaux_to_run=["PHYS_28x31"], top_k=3)
    assert res_b2["zigzag"]["best_score"] == 24
    assert any(h["plaintext"] == SYNTHETIC_PT for h in res_b2["zigzag"]["top_hits"])
    results["part_b_zigzag"] = {"passed": True, "score": 24, "exact_pt": True, "hit": res_b2["zigzag"]["top_hits"][0]}

    # 4) Part C1 positive: KRYPTOS_26x26, bounce, prevP_prevC, fixed (-1, 2), seed=19, STD/vig (mode 0)
    ct_c1 = encrypt_c1_single(
        SYNTHETIC_PT, TABLEAUX["KRYPTOS_26x26"], "prevP_prevC", "fixed", (-1, 2), "bounce", 19, 0
    )
    res_c1 = run_part_c1(ct_c1, top_k=3)
    assert res_c1["best_score"] == 24
    assert any(h["plaintext"] == SYNTHETIC_PT for h in res_c1["top_hits"])
    results["part_c1_jump"] = {"passed": True, "score": 24, "exact_pt": True, "hit": res_c1["top_hits"][0]}

    # 5) Part C2 positive: KRYPTOS_26x26, bounce, prev_PT, mod8_dir8 CW STD, r0=0, c0=1, KRYPTOS/vig (mode 3)
    dr_lut, dc_lut = _build_char_step_lut("mod", DIR8, "STD")
    ct_c2 = simulate_c2_single(
        SYNTHETIC_PT, TABLEAUX["KRYPTOS_26x26"], 0, 1, dr_lut, dc_lut, "P", "bounce", 3, encrypt=True
    )
    res_c2 = run_part_c2(ct_c2, top_k=5)
    assert res_c2["best_score"] == 24
    assert any(h["plaintext"] == SYNTHETIC_PT for h in res_c2["top_hits"])
    results["part_c2_walk"] = {"passed": True, "score": 24, "exact_pt": True, "hit": res_c2["top_hits"][0]}

    return results


# =============================================================================
# 200-Trial Shuffle Negative Control (Requirement 2)
# =============================================================================

def run_shuffle_negative_controls(n_trials: int = 200) -> dict[str, Any]:
    """Run 200 shuffled K4 ciphertexts to measure:
      1. Empirical null max-crib distribution on Part A (KRYPTOS_26x26 torus, 486,720 evals/trial)
      2. Empirical null non-crib 73-char IoC and bigram distributions (200 random decryptions)
    """
    t0 = time.perf_counter()
    rng = random.Random(20261206)
    chars = list(K4_CIPHERTEXT)

    # Precompute all 676 x 120 = 81,120 keystreams at CRIB_POS for KRYPTOS_26x26 torus
    tab = TABLEAUX["KRYPTOS_26x26"]
    r_starts, c_starts = _valid_starts(tab)
    ks_list = []
    for dr, dc in ALL_VECS_5:
        cum_r = (np.arange(N_LEN, dtype=np.int32) * dr)[CRIB_POS]
        cum_c = (np.arange(N_LEN, dtype=np.int32) * dc)[CRIB_POS]
        rr = (r_starts[:, None] + cum_r[None, :]) % 26
        cc = (c_starts[:, None] + cum_c[None, :]) % 26
        ks_list.append(tab[rr, cc])
    ks_all = np.vstack(ks_list)  # (81120, 24)

    null_max_scores: list[int] = []
    null_nc_iocs: list[float] = []
    null_nc_bgs: list[float] = []

    for _ in range(n_trials):
        shuf = chars[:]
        rng.shuffle(shuf)
        shuf_ct = "".join(shuf)
        targets = compute_target_keys(shuf_ct)  # (6, 24)
        # Score all 81,120 keystreams x 6 modes
        best_s = 0
        for m in range(6):
            s = int(np.max((ks_all == targets[m][None, :]).sum(axis=1)))
            if s > best_s:
                best_s = s
        null_max_scores.append(best_s)

        # Also measure non-crib 73-char IoC & bigram on shuffled ciphertext itself
        st = non_crib_stats(shuf_ct)
        null_nc_iocs.append(st["non_crib_ioc"])
        null_nc_bgs.append(st["non_crib_bigram"])

    arr_s = np.array(null_max_scores, dtype=np.float64)
    arr_ioc = np.array(null_nc_iocs, dtype=np.float64)
    arr_bg = np.array(null_nc_bgs, dtype=np.float64)

    return {
        "n_trials": n_trials,
        "evals_per_trial_partA_kry_torus": int(ks_all.shape[0] * 6),
        "null_max_crib": {
            "mean": round(float(np.mean(arr_s)), 3),
            "std": round(float(np.std(arr_s)), 3),
            "min": int(np.min(arr_s)),
            "max": int(np.max(arr_s)),
            "p95": round(float(np.percentile(arr_s, 95)), 2),
            "hist": {str(k): int(np.sum(arr_s == k)) for k in range(int(np.min(arr_s)), int(np.max(arr_s)) + 1)},
        },
        "null_non_crib_ioc": {
            "mean": round(float(np.mean(arr_ioc)), 5),
            "std": round(float(np.std(arr_ioc)), 5),
            "p95": round(float(np.percentile(arr_ioc, 95)), 5),
        },
        "null_non_crib_bigram": {
            "mean": round(float(np.mean(arr_bg)), 5),
            "std": round(float(np.std(arr_bg)), 5),
            "p95": round(float(np.percentile(arr_bg, 95)), 5),
        },
        "synthetic_english_ref": non_crib_stats(SYNTHETIC_PT),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def expected_null_max_binomial(n_trials: int, n_crib: int = 24, p: float = 1.0 / 26.0) -> dict[str, float]:
    """Analytical expected max of n_trials i.i.d. Binomial(n_crib, p) variables."""
    # Compute CDF F(k) = P(X <= k)
    pmf = [math.comb(n_crib, k) * (p ** k) * ((1.0 - p) ** (n_crib - k)) for k in range(n_crib + 1)]
    cdf = []
    acc = 0.0
    for pr in pmf:
        acc += pr
        cdf.append(min(1.0, acc))
    # E[max] = sum_{k=0}^{n_crib-1} (1 - F(k)^N)
    e_max = sum(1.0 - (cdf[k] ** n_trials) for k in range(n_crib))
    p_ge_10 = 1.0 - (cdf[9] ** n_trials)
    p_ge_12 = 1.0 - (cdf[11] ** n_trials)
    return {
        "expected_max": round(e_max, 3),
        "p_max_ge_10": round(p_ge_10, 6),
        "p_max_ge_12": round(p_ge_12, 6),
    }


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    t_all = time.perf_counter()
    print("=== Experiment 2: 2D Compass Walk on Tableau (Kryptos K4) ===", flush=True)

    # 1. Synthetic Positive Tests
    print("\n[1/5] Running planted synthetic positive tests (Parts A, B1, B2, C1, C2)...", flush=True)
    pos_res = run_synthetic_positives()
    for k, v in pos_res.items():
        print(f"  PASS {k}: score={v['score']}/24, exact_pt={v['exact_pt']}", flush=True)

    # 2. Part A on K4
    print("\n[2/5] Running Part A (Constant-Vector 2D Compass Walk) on K4...", flush=True)
    part_a = run_part_a(K4_CIPHERTEXT)
    part_a["analytical_null"] = expected_null_max_binomial(part_a["total_evals"])
    print(
        f"  Part A done in {part_a['elapsed_sec']}s | evals={part_a['total_evals']:,} "
        f"| best={part_a['best_score']}/24 | null_E[max]={part_a['analytical_null']['expected_max']}",
        flush=True,
    )

    # 3. Part B on K4
    print("\n[3/5] Running Part B (Rotating & Zigzag 2D Compass Walks) on K4...", flush=True)
    part_b = run_part_b(K4_CIPHERTEXT)
    part_b["analytical_null"] = expected_null_max_binomial(part_b["total_evals"])
    print(
        f"  Part B done in {part_b['elapsed_sec']}s | evals={part_b['total_evals']:,} "
        f"| best_rot={part_b['rotating']['best_score']}/24 | best_zz={part_b['zigzag']['best_score']}/24 "
        f"| null_E[max]={part_b['analytical_null']['expected_max']}",
        flush=True,
    )

    # 4. Part C on K4
    print("\n[4/5] Running Part C (C1 Coordinate Jump + C2 Char-Driven Walk) on K4...", flush=True)
    part_c1 = run_part_c1(K4_CIPHERTEXT)
    part_c1["analytical_null"] = expected_null_max_binomial(part_c1["total_evals"])
    print(
        f"  Part C1 done in {part_c1['elapsed_sec']}s | evals={part_c1['total_evals']:,} "
        f"| best={part_c1['best_score']}/24 | null_E[max]={part_c1['analytical_null']['expected_max']}",
        flush=True,
    )
    part_c2 = run_part_c2(K4_CIPHERTEXT)
    part_c2["analytical_null"] = expected_null_max_binomial(part_c2["total_evals"])
    print(
        f"  Part C2 done in {part_c2['elapsed_sec']}s | evals={part_c2['total_evals']:,} "
        f"| best={part_c2['best_score']}/24 | null_E[max]={part_c2['analytical_null']['expected_max']}",
        flush=True,
    )

    # 5. 200-Trial Shuffle Negative Control
    print("\n[5/5] Running 200-trial shuffle negative control...", flush=True)
    neg_ctrl = run_shuffle_negative_controls(n_trials=200)
    print(
        f"  Negative control done in {neg_ctrl['elapsed_sec']}s | "
        f"null max crib mean={neg_ctrl['null_max_crib']['mean']} (max={neg_ctrl['null_max_crib']['max']}, p95={neg_ctrl['null_max_crib']['p95']}) | "
        f"null nc_ioc={neg_ctrl['null_non_crib_ioc']['mean']} | null nc_bg={neg_ctrl['null_non_crib_bigram']['mean']}",
        flush=True,
    )

    total_evals = (
        part_a["total_evals"]
        + part_b["total_evals"]
        + part_c1["total_evals"]
        + part_c2["total_evals"]
    )
    global_best = max(
        part_a["best_score"],
        part_b["best_score"],
        part_c1["best_score"],
        part_c2["best_score"],
    )
    total_elapsed = round(time.perf_counter() - t_all, 3)

    summary = {
        "experiment": "exp2_compass_walk",
        "total_evals": total_evals,
        "global_best_score": global_best,
        "global_analytical_null": expected_null_max_binomial(total_evals),
        "total_elapsed_sec": total_elapsed,
        "synthetic_positives": pos_res,
        "part_a": part_a,
        "part_b": part_b,
        "part_c1": part_c1,
        "part_c2": part_c2,
        "negative_control_200": neg_ctrl,
    }

    out_path = Path(__file__).resolve().parent / "exp2_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results to {out_path} (total_evals={total_evals:,}, global_best={global_best}/24, {total_elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
