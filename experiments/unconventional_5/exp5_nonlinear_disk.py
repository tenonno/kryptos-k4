"""Experiment 5: Paper Nonlinear Rotating Disk Evading the ST->RV/SS Loophole.

Tests three mechanisms for Kryptos K4:
  - Part A: Ciphertext-driven arbitrary nonlinear disk (exact batch test over ALL 26!
            arbitrary bijections R in S_26), with 250 matched fixed-composition shuffles
            and BC->ENE predictive scoring.
  - Part B: Notched / state-dependent-step and trigger-letter-step paper rotating disks
            (single notch, double notch, CT-trigger, PT-trigger) over 6 shift readouts
            and 50 keyword 1-rotor conjugations.
  - Part C: Plaintext-driven nonlinear 1-rotor conjugation over 50 keyword wirings
            (forward & inverse = 100 wirings) x structured w(P_i) rules x all 26^2
            independent crib initial phases (s_21, s_63).

Run single-threaded from repo root:
    python experiments/unconventional_5/exp5_nonlinear_disk.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Enforce single-threaded BLAS/NumPy execution.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

# Allow importing k4 package from repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "exp5_results.json"

RNG_SEED = 20261206
N_SHUFFLES_PART_A = 250
N_SHUFFLES_PART_B = 50
N_SHUFFLES_PART_C = 100

# ---------------------------------------------------------------------------
# Alphabet & Crib Constants
# ---------------------------------------------------------------------------
STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # len 24
ENE_POS = np.arange(21, 34, dtype=np.int32)  # len 13
BC_POS = np.arange(63, 74, dtype=np.int32)  # len 11
ENE_MASK_IN_CRIB = np.isin(CRIB_POS, ENE_POS)
BC_MASK_IN_CRIB = np.isin(CRIB_POS, BC_POS)

CRIB_PT_STD = np.array([STD_IDX[CRIB_CHARS[i]] for i in CRIB_POS], dtype=np.int32)
CRIB_PT_KRY = np.array([KRY_IDX[CRIB_CHARS[i]] for i in CRIB_POS], dtype=np.int32)
ENE_PT_STD = np.array([STD_IDX[CRIB_CHARS[i]] for i in ENE_POS], dtype=np.int32)
BC_PT_STD = np.array([STD_IDX[CRIB_CHARS[i]] for i in BC_POS], dtype=np.int32)

K4_CT_STD = np.array([STD_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)
K4_CT_KRY = np.array([KRY_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)

# Map from STD index to KRY index
STD_TO_KRY = np.array([KRY_IDX[ch] for ch in STD_ALPHABET], dtype=np.int32)
KRY_TO_STD = np.array([STD_IDX[ch] for ch in KRYPTOS_ALPHABET], dtype=np.int32)

# International Morse code for A-Z
MORSE_CODE: dict[str, str] = {
    "A": ".-",    "B": "-...",  "C": "-.-.",  "D": "-..",   "E": ".",
    "F": "..-.",  "G": "--.",   "H": "....",  "I": "..",    "J": ".---",
    "K": "-.-",   "L": ".-..",  "M": "--",    "N": "-.",    "O": "---",
    "P": ".--.",  "Q": "--.-",  "R": ".-.",   "S": "...",   "T": "-",
    "U": "..-",   "V": "...-",  "W": ".--",   "X": "-..-",  "Y": "-.--",
    "Z": "--..",
}
MORSE_LEN_STD = np.array([len(MORSE_CODE[ch]) for ch in STD_ALPHABET], dtype=np.int32)
MORSE_DASH_STD = np.array([MORSE_CODE[ch].count("-") for ch in STD_ALPHABET], dtype=np.int32)
MORSE_DOT_STD = np.array([MORSE_CODE[ch].count(".") for ch in STD_ALPHABET], dtype=np.int32)

VOWEL_5_STD = np.array([1 if ch in "AEIOU" else 0 for ch in STD_ALPHABET], dtype=np.int32)
VOWEL_6_STD = np.array([1 if ch in "AEIOUY" else 0 for ch in STD_ALPHABET], dtype=np.int32)
PARITY_STD = np.array([i % 2 for i in range(26)], dtype=np.int32)
PARITY_KRY_BY_STD = np.array([KRY_IDX[ch] % 2 for ch in STD_ALPHABET], dtype=np.int32)

# 50 thematic / canonical Kryptos keywords -> 50 distinct keyed alphabets
KEYWORDS_50: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK",
    "BERLINCLOCK", "WELTZEITUHR", "EASTNORTHEAST", "NORTHEAST", "SANBORN",
    "SCHEIDT", "EDSCHEIDT", "JIMSANBORN", "LANGLEY", "VIRGINIA",
    "SHADOW", "LIGHT", "INVISIBLE", "DIGETAL", "INTERPRETATIU",
    "UNDERGROUND", "CARTER", "TUTANKHAMUN", "EGYPT", "PHARAOH",
    "WONDERFUL", "MAGNETIC", "COMPASS", "LODESTONE", "ENIGMA",
    "ROTOR", "CIPHER", "SECRET", "MYSTERY", "ANTIPODES",
    "ALEXANDERPLATZ", "MENGENLEHREUHR", "CHECKPOINT", "CHARLIE", "WALL",
    "TIME", "POINT", "COORDINATES", "LATITUDE", "LONGITUDE",
    "LAYER", "DELIVERING", "MESSAGE", "WEBSTER", "CIA",
]


def build_keyword_wirings() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (names, R_fwd[50, 26], R_inv[50, 26]) in STD index space."""
    seen: set[str] = set()
    names: list[str] = []
    r_fwd_list: list[np.ndarray] = []
    r_inv_list: list[np.ndarray] = []
    for kw in KEYWORDS_50:
        alpha = make_keyed_alphabet(kw, STD_ALPHABET)
        assert alpha not in seen, f"Duplicate keyed alphabet for keyword {kw}"
        seen.add(alpha)
        arr = np.array([STD_IDX[ch] for ch in alpha], dtype=np.int32)
        inv = np.empty(26, dtype=np.int32)
        inv[arr] = np.arange(26, dtype=np.int32)
        names.append(kw)
        r_fwd_list.append(arr)
        r_inv_list.append(inv)
    assert len(names) == 50
    return names, np.stack(r_fwd_list, axis=0), np.stack(r_inv_list, axis=0)


KW_NAMES, KW_R_FWD, KW_R_INV = build_keyword_wirings()


def make_synthetic_plaintext(rng: np.random.Generator) -> np.ndarray:
    """Create a 97-char STD-indexed plaintext containing the official K4 cribs."""
    pt = rng.integers(0, 26, size=97, dtype=np.int32)
    pt[CRIB_POS] = CRIB_PT_STD
    return pt


def shuffle_ct_std(ct_std: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fixed-composition shuffle of a 97-char ciphertext."""
    out = ct_std.copy()
    rng.shuffle(out)
    return out


# ===========================================================================
# PART A: Ciphertext-driven arbitrary nonlinear disk (all 26! R in S_26)
# ===========================================================================
def build_part_a_step_tables() -> tuple[list[str], np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Build step lookup tables for Part A.

    Returns:
      cum_names: list of rule names for cumulative stepping s_{i+1} = (s_i + f(C_i)) mod 26
      cum_lut:   (N_cum_lut, 26) int32 table mapping C_i (STD idx) -> step mod 26
      cum_diff_params: (N_cum_diff, 3) int32 rows (is_kry, sign, offset) for prev-2-char diff
      dir_names: list of rule names for direct positioning s_{i+1} = f(C_i) mod 26
      dir_lut:   (N_dir_lut, 26) int32 table mapping C_i (STD idx) -> s_{i+1} mod 26
      dir_diff_params: (N_dir_diff, 2) int32 rows (is_kry, sign)
    """
    cum_names: list[str] = []
    cum_rows: list[np.ndarray] = []

    # 1. Rank: STD/KRY x sign (+1, -1) x offset (0..25) [covers 0-based & 1-based]
    std_ranks = np.arange(26, dtype=np.int32)
    kry_ranks = STD_TO_KRY.copy()
    for aname, ranks in [("STD", std_ranks), ("KRY", kry_ranks)]:
        for sign in (1, -1):
            sname = "+" if sign == 1 else "-"
            for c in range(26):
                cum_names.append(f"cum:rank:{aname}:{sname}r+{c}")
                cum_rows.append((sign * ranks + c) % 26)

    # 2. Vowel / Consonant (AEIOU and AEIOUY): all (sv, sc) in 0..25^2
    for vname, vmask in [("AEIOU", VOWEL_5_STD), ("AEIOUY", VOWEL_6_STD)]:
        for sv in range(26):
            for sc in range(26):
                cum_names.append(f"cum:vc:{vname}:sv={sv},sc={sc}")
                cum_rows.append(np.where(vmask == 1, sv, sc).astype(np.int32))

    # 3. Parity (STD and KRY): all (s_even, s_odd) in 0..25^2
    for pname, pmask in [("STD", PARITY_STD), ("KRY", PARITY_KRY_BY_STD)]:
        for se in range(26):
            for so in range(26):
                cum_names.append(f"cum:parity:{pname}:e={se},o={so}")
                cum_rows.append(np.where(pmask == 0, se, so).astype(np.int32))

    # 4. Morse (len, dashes, dots): (a * m + b) mod 26, a in 1..25, b in 0..25
    for mname, mvals in [("len", MORSE_LEN_STD), ("dash", MORSE_DASH_STD), ("dot", MORSE_DOT_STD)]:
        for a in range(1, 26):
            for b in range(26):
                cum_names.append(f"cum:morse_{mname}:{a}*m+{b}")
                cum_rows.append((a * mvals + b) % 26)

    cum_lut = np.stack(cum_rows, axis=0)

    # 5. Prev 2-char diff: s_{i+1} = (s_i + sign * (r(C_i) - r(C_{i-1})) + c) mod 26
    cum_diff_params_list: list[tuple[int, int, int]] = []
    for is_kry, aname in [(0, "STD"), (1, "KRY")]:
        for sign in (1, -1):
            sname = "+" if sign == 1 else "-"
            for c in range(26):
                cum_names.append(f"cum:diff2:{aname}:{sname}d+{c}")
                cum_diff_params_list.append((is_kry, sign, c))
    cum_diff_params = np.array(cum_diff_params_list, dtype=np.int32)

    # Direct positioning s_{i+1} = f(C_i) mod 26
    # Note: additive constant offset in direct positioning shifts all s_i equally,
    # which is absorbed into arbitrary R in S_26. We keep canonical representatives.
    dir_names: list[str] = []
    dir_rows: list[np.ndarray] = []

    for aname, ranks in [("STD", std_ranks), ("KRY", kry_ranks)]:
        for sign in (1, -1):
            sname = "+" if sign == 1 else "-"
            dir_names.append(f"dir:rank:{aname}:{sname}r")
            dir_rows.append((sign * ranks) % 26)

    for vname, vmask in [("AEIOU", VOWEL_5_STD), ("AEIOUY", VOWEL_6_STD)]:
        for dv in range(26):
            dir_names.append(f"dir:vc:{vname}:dv={dv}")
            dir_rows.append(np.where(vmask == 1, dv, 0).astype(np.int32))

    for pname, pmask in [("STD", PARITY_STD), ("KRY", PARITY_KRY_BY_STD)]:
        for do in range(26):
            dir_names.append(f"dir:parity:{pname}:do={do}")
            dir_rows.append(np.where(pmask == 1, do, 0).astype(np.int32))

    for mname, mvals in [("len", MORSE_LEN_STD), ("dash", MORSE_DASH_STD), ("dot", MORSE_DOT_STD)]:
        for a in range(1, 26):
            dir_names.append(f"dir:morse_{mname}:{a}*m")
            dir_rows.append((a * mvals) % 26)

    dir_lut = np.stack(dir_rows, axis=0)

    dir_diff_params_list: list[tuple[int, int]] = []
    for is_kry, aname in [(0, "STD"), (1, "KRY")]:
        for sign in (1, -1):
            sname = "+" if sign == 1 else "-"
            dir_names.append(f"dir:diff2:{aname}:{sname}d")
            dir_diff_params_list.append((is_kry, sign))
    dir_diff_params = np.array(dir_diff_params_list, dtype=np.int32)

    return cum_names, cum_lut, cum_diff_params, dir_names, dir_lut, dir_diff_params


def compute_part_a_states_at_cribs(
    ct_std: np.ndarray,
    cum_lut: np.ndarray,
    cum_diff_params: np.ndarray,
    dir_lut: np.ndarray,
    dir_diff_params: np.ndarray,
) -> np.ndarray:
    """Compute state s_i at the 24 crib positions for all Part A rules (with s_0 = 0).

    Because s_0 shifts all s_i by +s_0 mod 26, and all three readouts are
    exact-bijection invariant under s_i -> (s_i + s_0) mod 26 (verified by assertion),
    evaluating s_0 = 0 is mathematically identical to testing all 26 initial states.
    Returns array S of shape (N_rules, 24) with values in 0..25.
    """
    n_len = len(ct_std)
    ct_kry = STD_TO_KRY[ct_std]

    # 1. Cumulative LUT rules: s_0 = 0, s_{i+1} = (s_i + lut[r, ct[i]]) % 26
    # steps[:, i] = step from i to i+1
    steps_cum = cum_lut[:, ct_std[:-1]]  # (N_cum_lut, 96)
    s_cum_full = np.empty((cum_lut.shape[0], n_len), dtype=np.int32)
    s_cum_full[:, 0] = 0
    np.cumsum(steps_cum, axis=1, out=s_cum_full[:, 1:])
    s_cum_crib = s_cum_full[:, CRIB_POS] % 26

    # 2. Cumulative prev-2-char diff rules
    diff_std = np.zeros(n_len, dtype=np.int32)
    diff_std[1:] = (ct_std[1:] - ct_std[:-1]) % 26
    diff_kry = np.zeros(n_len, dtype=np.int32)
    diff_kry[1:] = (ct_kry[1:] - ct_kry[:-1]) % 26

    n_cd = cum_diff_params.shape[0]
    s_cd_crib = np.empty((n_cd, len(CRIB_POS)), dtype=np.int32)
    for idx in range(n_cd):
        is_kry, sign, c = cum_diff_params[idx]
        d = diff_kry if is_kry else diff_std
        st = np.zeros(n_len, dtype=np.int32)
        st[1:] = np.cumsum((sign * d[:-1] + c) % 26) % 26
        s_cd_crib[idx] = st[CRIB_POS]

    # 3. Direct LUT rules: s_i = lut[r, ct[i-1]] for i >= 1
    s_dir_crib = dir_lut[:, ct_std[CRIB_POS - 1]]

    # 4. Direct prev-2-char diff rules: s_i = (sign * diff[i-1]) % 26
    n_dd = dir_diff_params.shape[0]
    s_dd_crib = np.empty((n_dd, len(CRIB_POS)), dtype=np.int32)
    for idx in range(n_dd):
        is_kry, sign = dir_diff_params[idx]
        d = diff_kry if is_kry else diff_std
        s_dd_crib[idx] = (sign * d[CRIB_POS - 1]) % 26

    return np.concatenate([s_cum_crib, s_cd_crib, s_dir_crib, s_dd_crib], axis=0)


def eval_part_a_batch(
    s_crib: np.ndarray,
    ct_crib: np.ndarray,
    pt_crib: np.ndarray,
    readout: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact bijection compatibility over all 26! R in S_26.

    readout:
      - 'conj': R[(P_i + s_i) % 26] = (C_i + s_i) % 26
      - 'fwd':  R[(P_i + s_i) % 26] = C_i
      - 'inv':  R[(C_i + s_i) % 26] = P_i

    Returns:
      conflicts: (N,) int32 count of conflicting pairs (k < l) where (x_k==x_l) != (y_k==y_l)
      confirmations: (N,) int32 count of confirming pairs (k < l) where (x_k==x_l) & (y_k==y_l)
    """
    if readout == "conj":
        x = (pt_crib[None, :] + s_crib) % 26
        y = (ct_crib[None, :] + s_crib) % 26
    elif readout == "fwd":
        x = (pt_crib[None, :] + s_crib) % 26
        y = np.broadcast_to(ct_crib[None, :], s_crib.shape)
    elif readout == "inv":
        x = (ct_crib[None, :] + s_crib) % 26
        y = np.broadcast_to(pt_crib[None, :], s_crib.shape)
    else:
        raise ValueError(f"Unknown readout: {readout}")

    eq_x = x[:, :, None] == x[:, None, :]
    eq_y = y[:, :, None] == y[:, None, :]
    # Count unordered pairs (k < l)
    conflicts = np.sum(eq_x != eq_y, axis=(1, 2), dtype=np.int32) // 2
    # Confirmations: subtract 24 diagonal entries
    confirmations = (np.sum(eq_x & eq_y, axis=(1, 2), dtype=np.int32) - 24) // 2
    return conflicts, confirmations


def bc_to_ene_stats(
    s_row: np.ndarray,
    ct_crib: np.ndarray,
    pt_crib: np.ndarray,
    readout: str,
) -> dict[str, int]:
    """Compute BC->ENE predictive matches and freedom metrics for a single rule."""
    if readout == "conj":
        x = (pt_crib + s_row) % 26
        y = (ct_crib + s_row) % 26
    elif readout == "fwd":
        x = (pt_crib + s_row) % 26
        y = ct_crib
    elif readout == "inv":
        x = (ct_crib + s_row) % 26
        y = pt_crib
    else:
        raise ValueError(readout)

    # Train partial map on BC (indices 13..23 in CRIB_POS)
    x_bc = x[BC_MASK_IN_CRIB]
    y_bc = y[BC_MASK_IN_CRIB]
    x_ene = x[ENE_MASK_IN_CRIB]
    y_ene = y[ENE_MASK_IN_CRIB]

    bc_map_xy: dict[int, int] = {}
    bc_map_yx: dict[int, int] = {}
    bc_consistent = True
    for xb, yb in zip(x_bc.tolist(), y_bc.tolist()):
        if xb in bc_map_xy and bc_map_xy[xb] != yb:
            bc_consistent = False
        if yb in bc_map_yx and bc_map_yx[yb] != xb:
            bc_consistent = False
        bc_map_xy[xb] = yb
        bc_map_yx[yb] = xb

    # Predict ENE from BC
    ene_predicted = 0
    ene_correct = 0
    if bc_consistent:
        for xe, ye in zip(x_ene.tolist(), y_ene.tolist()):
            if readout in ("conj", "fwd"):
                if ye in bc_map_yx:
                    ene_predicted += 1
                    if bc_map_yx[ye] == xe:
                        ene_correct += 1
            else:  # inv
                if xe in bc_map_xy:
                    ene_predicted += 1
                    if bc_map_xy[xe] == ye:
                        ene_correct += 1

    unique_x = len(set(x.tolist()))
    unique_y = len(set(y.tolist()))
    return {
        "unique_x": unique_x,
        "unique_y": unique_y,
        "repeat_hits": 24 - unique_x,
        "free_slots": 26 - unique_x,
        "bc_to_ene_predicted": ene_predicted,
        "bc_to_ene_correct": ene_correct,
    }


def encrypt_part_a_synthetic(
    pt_std: np.ndarray,
    r_perm: np.ndarray,
    step_fn,
    mode: str,
    readout: str,
    use_kry: bool,
    s0: int,
) -> np.ndarray:
    """Encrypt a 97-char STD plaintext under a Part A model, returning STD ciphertext."""
    r_inv = np.empty(26, dtype=np.int32)
    r_inv[r_perm] = np.arange(26, dtype=np.int32)
    pt = STD_TO_KRY[pt_std] if use_kry else pt_std
    ct = np.empty(len(pt), dtype=np.int32)
    ct_std = np.empty(len(pt), dtype=np.int32)

    s = s0 % 26
    for i in range(len(pt)):
        p = int(pt[i])
        if readout == "conj":
            c = (int(r_perm[(p + s) % 26]) - s) % 26
        elif readout == "fwd":
            c = int(r_perm[(p + s) % 26])
        elif readout == "inv":
            c = (int(r_inv[p]) - s) % 26
        else:
            raise ValueError(readout)
        ct[i] = c
        c_std = int(KRY_TO_STD[c]) if use_kry else c
        ct_std[i] = c_std
        prev_std = int(ct_std[i - 1]) if i > 0 else -1
        step_val = step_fn(c_std, prev_std, i)
        if mode == "cum":
            s = (s + step_val) % 26
        elif mode == "dir":
            s = step_val % 26
        else:
            raise ValueError(mode)
    return ct_std


def run_part_a_synthetic_tests(
    all_names: list[str],
    cum_lut: np.ndarray,
    cum_diff_params: np.ndarray,
    dir_lut: np.ndarray,
    dir_diff_params: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Planted synthetic positive tests for Part A + s_0-invariance verification."""
    test_cases = [
        ("cum:rank:STD:+r+1", "cum", lambda c, p, i: (c + 1) % 26, "conj", False, 7),
        ("cum:rank:KRY:-r+5", "cum", lambda c, p, i: (-int(STD_TO_KRY[c]) + 5) % 26, "fwd", True, 19),
        ("cum:vc:AEIOU:sv=3,sc=1", "cum", lambda c, p, i: 3 if VOWEL_5_STD[c] else 1, "conj", False, 13),
        ("cum:parity:STD:e=2,o=5", "cum", lambda c, p, i: 2 if PARITY_STD[c] == 0 else 5, "inv", False, 22),
        ("cum:morse_dash:2*m+1", "cum", lambda c, p, i: (2 * int(MORSE_DASH_STD[c]) + 1) % 26, "conj", True, 4),
        ("cum:diff2:STD:+d+3", "cum", lambda c, p, i: (((c - p) % 26 if i > 0 else 0) + 3) % 26, "fwd", False, 11),
        ("dir:rank:STD:+r", "dir", lambda c, p, i: c, "conj", False, 9),
        ("dir:morse_len:3*m", "dir", lambda c, p, i: (3 * int(MORSE_LEN_STD[c])) % 26, "inv", True, 15),
    ]

    passed = 0
    details = []
    for rule_name, mode, step_fn, readout, use_kry, s0 in test_cases:
        pt_std = make_synthetic_plaintext(rng)
        r_perm = rng.permutation(26).astype(np.int32)
        ct_std = encrypt_part_a_synthetic(pt_std, r_perm, step_fn, mode, readout, use_kry, s0)

        s_crib = compute_part_a_states_at_cribs(ct_std, cum_lut, cum_diff_params, dir_lut, dir_diff_params)
        ct_crib = STD_TO_KRY[ct_std[CRIB_POS]] if use_kry else ct_std[CRIB_POS]
        pt_crib = CRIB_PT_KRY if use_kry else CRIB_PT_STD

        conflicts, confirmations = eval_part_a_batch(s_crib, ct_crib, pt_crib, readout)
        rule_idx = all_names.index(rule_name)
        assert int(conflicts[rule_idx]) == 0, f"Part A synthetic failed for {rule_name}: conflicts={conflicts[rule_idx]}"

        # Verify exact s_0-invariance across all 26 initial states
        s_row0 = s_crib[rule_idx]
        for s_test in range(26):
            c_t, cf_t = eval_part_a_batch(((s_row0 + s_test) % 26)[None, :], ct_crib, pt_crib, readout)
            assert int(c_t[0]) == 0 and int(cf_t[0]) == int(confirmations[rule_idx])

        stats = bc_to_ene_stats(s_row0, ct_crib, pt_crib, readout)
        passed += 1
        details.append({
            "rule": rule_name,
            "readout": readout,
            "alphabet": "KRY" if use_kry else "STD",
            "s0": s0,
            "conflicts": int(conflicts[rule_idx]),
            "confirmations": int(confirmations[rule_idx]),
            "bc_to_ene_correct": stats["bc_to_ene_correct"],
            "total_survivors_on_syn": int(np.sum(conflicts == 0)),
        })

    assert passed == len(test_cases)
    return {"passed": passed, "total": len(test_cases), "s0_invariance_verified": True, "cases": details}


def run_part_a(rng: np.random.Generator) -> dict[str, Any]:
    t0 = time.perf_counter()
    cum_names, cum_lut, cum_diff_params, dir_names, dir_lut, dir_diff_params = build_part_a_step_tables()
    all_names = cum_names + dir_names
    n_rules = len(all_names)
    readouts = ("conj", "fwd", "inv")
    alphabets = (("STD", False), ("KRY", True))
    total_configs = n_rules * len(readouts) * len(alphabets)

    syn_res = run_part_a_synthetic_tests(
        all_names, cum_lut, cum_diff_params, dir_lut, dir_diff_params, rng
    )

    def scan_one(ct_std: np.ndarray, collect_survivors: bool = False) -> dict[str, Any]:
        s_crib = compute_part_a_states_at_cribs(ct_std, cum_lut, cum_diff_params, dir_lut, dir_diff_params)
        ct_crib_std = ct_std[CRIB_POS]
        ct_crib_kry = STD_TO_KRY[ct_crib_std]

        total_surv = 0
        global_min_conf = 999
        per_mode_min: dict[str, int] = {}
        per_mode_surv: dict[str, int] = {}
        survivors_detail: list[dict[str, Any]] = []
        best_rule_info: dict[str, Any] = {}

        for aname, use_kry in alphabets:
            ct_c = ct_crib_kry if use_kry else ct_crib_std
            pt_c = CRIB_PT_KRY if use_kry else CRIB_PT_STD
            for ro in readouts:
                conflicts, confirmations = eval_part_a_batch(s_crib, ct_c, pt_c, ro)
                key = f"{aname}:{ro}"
                min_c = int(np.min(conflicts))
                surv_idx = np.flatnonzero(conflicts == 0)
                n_surv = int(len(surv_idx))
                per_mode_min[key] = min_c
                per_mode_surv[key] = n_surv
                total_surv += n_surv
                if min_c < global_min_conf:
                    global_min_conf = min_c
                    bi = int(np.argmin(conflicts))
                    best_rule_info = {
                        "rule": all_names[bi],
                        "alphabet": aname,
                        "readout": ro,
                        "conflicts": min_c,
                        "confirmations": int(confirmations[bi]),
                        **bc_to_ene_stats(s_crib[bi], ct_c, pt_c, ro),
                    }
                if collect_survivors and n_surv > 0:
                    for idx in surv_idx[:50]:
                        st = bc_to_ene_stats(s_crib[idx], ct_c, pt_c, ro)
                        survivors_detail.append({
                            "rule": all_names[int(idx)],
                            "alphabet": aname,
                            "readout": ro,
                            "confirmations": int(confirmations[idx]),
                            **st,
                        })

        return {
            "total_survivors": total_surv,
            "global_min_conflicts": global_min_conf,
            "per_mode_min_conflicts": per_mode_min,
            "per_mode_survivors": per_mode_surv,
            "best_rule": best_rule_info,
            "survivors_detail": survivors_detail,
        }

    k4_res = scan_one(K4_CT_STD, collect_survivors=True)

    # 250 matched fixed-composition shuffled controls
    ctrl_min_conf = np.empty(N_SHUFFLES_PART_A, dtype=np.int32)
    ctrl_survivors = np.empty(N_SHUFFLES_PART_A, dtype=np.int32)
    ctrl_mode_mins: dict[str, list[int]] = {
        f"{aname}:{ro}": [] for aname, _ in alphabets for ro in readouts
    }
    for t in range(N_SHUFFLES_PART_A):
        shuf_ct = shuffle_ct_std(K4_CT_STD, rng)
        r = scan_one(shuf_ct, collect_survivors=False)
        ctrl_min_conf[t] = r["global_min_conflicts"]
        ctrl_survivors[t] = r["total_survivors"]
        for k, v in r["per_mode_min_conflicts"].items():
            ctrl_mode_mins[k].append(v)

    p_val_min_conf = float((1 + np.sum(ctrl_min_conf <= k4_res["global_min_conflicts"])) / (N_SHUFFLES_PART_A + 1))
    per_mode_p = {
        k: float((1 + sum(1 for v in vals if v <= k4_res["per_mode_min_conflicts"][k])) / (N_SHUFFLES_PART_A + 1))
        for k, vals in ctrl_mode_mins.items()
    }

    elapsed = time.perf_counter() - t0
    return {
        "n_step_rules": n_rules,
        "n_cum_rules": len(cum_names),
        "n_dir_rules": len(dir_names),
        "n_configs": total_configs,
        "s0_states_covered": 26,
        "bijections_per_config": "26! (~4.03e26)",
        "synthetic_tests": syn_res,
        "k4": k4_res,
        "controls": {
            "n_shuffles": N_SHUFFLES_PART_A,
            "min_conflicts_mean": float(np.mean(ctrl_min_conf)),
            "min_conflicts_median": float(np.median(ctrl_min_conf)),
            "min_conflicts_min": int(np.min(ctrl_min_conf)),
            "min_conflicts_max": int(np.max(ctrl_min_conf)),
            "total_survivors_across_controls": int(np.sum(ctrl_survivors)),
            "controls_with_any_survivor": int(np.sum(ctrl_survivors > 0)),
            "p_value_min_conflicts": p_val_min_conf,
            "per_mode_p_value": per_mode_p,
        },
        "elapsed_sec": round(elapsed, 2),
    }


# ===========================================================================
# Shared Readout Scorer for Part B & Part C
# ===========================================================================
def build_readout_validity_tables(ct_std: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Build VALID[M_readouts, 24, 26] uint8 table for a given 97-char ciphertext.

    Readouts included (56 total):
      - 6 shift readouts: (STD, KRY) x (Vig, Beau, Var)
      - 50 keyword 1-rotor conjugations: C_i = (R[(P_i + s_i) % 26] - s_i) % 26
    """
    names: list[str] = []
    tables: list[np.ndarray] = []

    ct_crib_std = ct_std[CRIB_POS]
    ct_crib_kry = STD_TO_KRY[ct_crib_std]
    s_vals = np.arange(26, dtype=np.int32)[None, :]  # (1, 26)

    # 6 shift readouts
    for aname, p_c, c_c in [("STD", CRIB_PT_STD, ct_crib_std), ("KRY", CRIB_PT_KRY, ct_crib_kry)]:
        for mname, req in [
            ("Vig", (c_c - p_c) % 26),
            ("Beau", (c_c + p_c) % 26),
            ("Var", (p_c - c_c) % 26),
        ]:
            names.append(f"shift:{aname}:{mname}")
            tables.append((s_vals == req[:, None]).astype(np.uint8))

    # 50 keyword 1-rotor conjugations
    p_plus_s = (CRIB_PT_STD[:, None] + s_vals) % 26  # (24, 26)
    c_plus_s = (ct_crib_std[:, None] + s_vals) % 26  # (24, 26)
    for idx, kw in enumerate(KW_NAMES):
        r = KW_R_FWD[idx]
        valid = (r[p_plus_s] == c_plus_s).astype(np.uint8)
        names.append(f"rotor1:{kw}")
        tables.append(valid)

    return names, np.stack(tables, axis=0)  # (56, 24, 26)


def score_trajectories_against_readouts(
    s_crib: np.ndarray,
    valid_tables: np.ndarray,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score trajectories S (N, 24) against VALID (M, 24, 26).

    Returns:
      best_score_per_readout: (M,) int32
      best_traj_idx_per_readout: (M,) int32
      survivors_per_readout: (M,) int32 (count of trajectories scoring 24/24)
    """
    n_traj = s_crib.shape[0]
    n_ro = valid_tables.shape[0]
    k_idx = np.arange(24, dtype=np.int32)[None, :]

    best_score = np.full(n_ro, -1, dtype=np.int32)
    best_idx = np.zeros(n_ro, dtype=np.int32)
    surv_cnt = np.zeros(n_ro, dtype=np.int32)

    for start in range(0, n_traj, chunk_size):
        end = min(start + chunk_size, n_traj)
        sc = s_crib[start:end]  # (B, 24)
        # scores: (M, B)
        # Evaluate via sum over k=0..23
        scores = np.zeros((n_ro, end - start), dtype=np.int32)
        for k in range(24):
            scores += valid_tables[:, k, sc[:, k]]
        chunk_max_idx = np.argmax(scores, axis=1)
        chunk_max = scores[np.arange(n_ro), chunk_max_idx]
        improved = chunk_max > best_score
        best_score = np.where(improved, chunk_max, best_score)
        best_idx = np.where(improved, start + chunk_max_idx, best_idx)
        surv_cnt += np.sum(scores == 24, axis=1, dtype=np.int32)

    return best_score, best_idx, surv_cnt


# ===========================================================================
# PART B: Notched / State-Dependent & Trigger-Letter Rotating Disks
# ===========================================================================
def generate_single_notch_trajectories() -> tuple[np.ndarray, np.ndarray]:
    """Generate all single-notch trajectories at the 24 crib positions.

    d in 1..25 (25), notch in 0..25 (26), extra in {1, 2, -1} (3), s0 in 0..25 (26).
    Total = 50,700 trajectories.
    """
    extras = np.array([1, 2, 25], dtype=np.int32)
    n_cfg = 25 * 26 * 3
    params = np.empty((n_cfg, 3), dtype=np.int32)
    idx = 0
    for d in range(1, 26):
        for notch in range(26):
            for ex in extras:
                params[idx] = (d, notch, ex)
                idx += 1

    # Vectorize across all 26 initial states s0 simultaneously!
    # state: (n_cfg, 26)
    d_col = params[:, 0:1]
    n_col = params[:, 1:2]
    e_col = params[:, 2:3]

    s = np.broadcast_to(np.arange(26, dtype=np.int32)[None, :], (n_cfg, 26)).copy()
    out = np.empty((n_cfg, 26, 24), dtype=np.int32)
    crib_lookup = {int(pos): k for k, pos in enumerate(CRIB_POS)}
    max_pos = int(CRIB_POS[-1])

    for i in range(max_pos + 1):
        if i in crib_lookup:
            out[:, :, crib_lookup[i]] = s
        if i < max_pos:
            s = (s + d_col + np.where(s == n_col, e_col, 0)) % 26

    # Flatten to (n_cfg * 26, 24)
    return params, out.reshape(-1, 24)


def generate_double_notch_trajectories() -> tuple[np.ndarray, np.ndarray]:
    """Generate double-notch trajectories at the 24 crib positions.

    d in {1, 2, 3, 5, 7, 11, 25} (7), 0 <= n1 < n2 < 26 (325), extra in {1, 2, -1} (3), s0 in 0..25 (26).
    Total = 7 * 325 * 3 * 26 = 177,450 trajectories.
    """
    ds = [1, 2, 3, 5, 7, 11, 25]
    extras = [1, 2, 25]
    pairs = [(n1, n2) for n1 in range(26) for n2 in range(n1 + 1, 26)]
    n_cfg = len(ds) * len(pairs) * len(extras)
    params = np.empty((n_cfg, 4), dtype=np.int32)
    idx = 0
    for d in ds:
        for n1, n2 in pairs:
            for ex in extras:
                params[idx] = (d, n1, n2, ex)
                idx += 1

    d_col = params[:, 0:1]
    n1_col = params[:, 1:2]
    n2_col = params[:, 2:3]
    e_col = params[:, 3:4]

    s = np.broadcast_to(np.arange(26, dtype=np.int32)[None, :], (n_cfg, 26)).copy()
    out = np.empty((n_cfg, 26, 24), dtype=np.int32)
    crib_lookup = {int(pos): k for k, pos in enumerate(CRIB_POS)}
    max_pos = int(CRIB_POS[-1])

    for i in range(max_pos + 1):
        if i in crib_lookup:
            out[:, :, crib_lookup[i]] = s
        if i < max_pos:
            hit = (s == n1_col) | (s == n2_col)
            s = (s + d_col + np.where(hit, e_col, 0)) % 26

    return params, out.reshape(-1, 24)


def generate_ct_trigger_trajectories(ct_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Generate CT-trigger trajectories: s_{i+1} = (s_i + d + extra * I[C_i == t]) % 26.

    d in 1..25 (25), t in 0..25 (26), extra in {1, 2, -1} (3), s0 in 0..25 (26).
    Total = 50,700 trajectories.
    """
    extras = np.array([1, 2, 25], dtype=np.int32)
    max_pos = int(CRIB_POS[-1])
    # Precompute cumulative trigger counts for each letter t in 0..25 at positions 0..max_pos
    # trig_cum[t, i] = count of j < i where ct_std[j] == t
    trig_cum = np.zeros((26, max_pos + 1), dtype=np.int32)
    for t in range(26):
        hits = (ct_std[:max_pos] == t).astype(np.int32)
        trig_cum[t, 1:] = np.cumsum(hits)
    trig_crib = trig_cum[:, CRIB_POS]  # (26, 24)

    n_cfg = 25 * 26 * 3
    params = np.empty((n_cfg, 3), dtype=np.int32)
    base_traj = np.empty((n_cfg, 24), dtype=np.int32)
    idx = 0
    for d in range(1, 26):
        d_pos = (d * CRIB_POS) % 26
        for t in range(26):
            tc = trig_crib[t]
            for ex in extras:
                params[idx] = (d, t, ex)
                base_traj[idx] = (d_pos + ex * tc) % 26
                idx += 1

    # Add all 26 initial states s0
    s0 = np.arange(26, dtype=np.int32)[None, :, None]
    out = (base_traj[:, None, :] + s0) % 26
    return params, out.reshape(-1, 24)


def eval_pt_trigger_independent(valid_tables: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate PT-trigger stepping s_{i+1} = (s_i + d + extra * I[P_i == t]) % 26.

    Because P_i is unknown outside cribs, initial phases s_21 and s_63 are independent
    (exact full search over 26^2 = 676 phase pairs per (d, t, extra)).
    Returns (params, best_score_per_ro, best_cfg_idx_per_ro, surv_cnt_per_ro).
    """
    extras = np.array([1, 2, 25], dtype=np.int32)
    # Relative shifts on ENE (len 13) and BC (len 11)
    ene_trig = np.zeros((26, 13), dtype=np.int32)
    bc_trig = np.zeros((26, 11), dtype=np.int32)
    for t in range(26):
        ene_trig[t, 1:] = np.cumsum((ENE_PT_STD[:-1] == t).astype(np.int32))
        bc_trig[t, 1:] = np.cumsum((BC_PT_STD[:-1] == t).astype(np.int32))

    ene_offsets = np.arange(13, dtype=np.int32)
    bc_offsets = np.arange(11, dtype=np.int32)

    n_cfg = 25 * 26 * 3
    params = np.empty((n_cfg, 3), dtype=np.int32)
    rel_ene = np.empty((n_cfg, 13), dtype=np.int32)
    rel_bc = np.empty((n_cfg, 11), dtype=np.int32)
    idx = 0
    for d in range(1, 26):
        de = (d * ene_offsets) % 26
        db = (d * bc_offsets) % 26
        for t in range(26):
            te = ene_trig[t]
            tb = bc_trig[t]
            for ex in extras:
                params[idx] = (d, t, ex)
                rel_ene[idx] = (de + ex * te) % 26
                rel_bc[idx] = (db + ex * tb) % 26
                idx += 1

    # Add 26 phases independently
    s_init = np.arange(26, dtype=np.int32)[None, :, None]
    s_ene = (rel_ene[:, None, :] + s_init) % 26  # (n_cfg, 26, 13)
    s_bc = (rel_bc[:, None, :] + s_init) % 26    # (n_cfg, 26, 11)

    n_ro = valid_tables.shape[0]
    v_ene = valid_tables[:, :13, :]  # (M, 13, 26)
    v_bc = valid_tables[:, 13:, :]   # (M, 11, 26)

    best_score = np.full(n_ro, -1, dtype=np.int32)
    best_cfg = np.zeros(n_ro, dtype=np.int32)
    surv_cnt = np.zeros(n_ro, dtype=np.int32)

    # Evaluate in chunks of configs
    chunk = 256
    for start in range(0, n_cfg, chunk):
        end = min(start + chunk, n_cfg)
        se = s_ene[start:end]  # (B, 26, 13)
        sb = s_bc[start:end]   # (B, 26, 11)

        sc_ene = np.zeros((n_ro, end - start, 26), dtype=np.int32)
        for k in range(13):
            sc_ene += v_ene[:, k, se[:, :, k]]
        max_ene = np.max(sc_ene, axis=2)  # (M, B)
        cnt_ene_full = np.sum(sc_ene == 13, axis=2, dtype=np.int32)

        sc_bc = np.zeros((n_ro, end - start, 26), dtype=np.int32)
        for k in range(11):
            sc_bc += v_bc[:, k, sb[:, :, k]]
        max_bc = np.max(sc_bc, axis=2)  # (M, B)
        cnt_bc_full = np.sum(sc_bc == 11, axis=2, dtype=np.int32)

        tot = max_ene + max_bc  # (M, B)
        c_max_idx = np.argmax(tot, axis=1)
        c_max = tot[np.arange(n_ro), c_max_idx]
        imp = c_max > best_score
        best_score = np.where(imp, c_max, best_score)
        best_cfg = np.where(imp, start + c_max_idx, best_cfg)
        surv_cnt += np.sum(cnt_ene_full * cnt_bc_full, axis=1, dtype=np.int32)

    return params, best_score, best_cfg, surv_cnt


def encrypt_part_b_synthetic(
    pt_std: np.ndarray,
    step_type: str,
    step_params: tuple,
    s0: int,
    readout_type: str,
    kw_idx: int = 0,
) -> np.ndarray:
    """Encrypt 97-char STD plaintext under a Part B model."""
    ct_std = np.empty(len(pt_std), dtype=np.int32)
    s = s0 % 26
    r = KW_R_FWD[kw_idx]
    for i in range(len(pt_std)):
        p = int(pt_std[i])
        if readout_type == "shift_std_vig":
            c = (p + s) % 26
        elif readout_type == "shift_kry_beau":
            pk = int(STD_TO_KRY[p])
            ck = (s - pk) % 26
            c = int(KRY_TO_STD[ck])
        elif readout_type == "rotor1":
            c = (int(r[(p + s) % 26]) - s) % 26
        else:
            raise ValueError(readout_type)
        ct_std[i] = c

        if step_type == "single_notch":
            d, notch, ex = step_params
            s = (s + d + (ex if s == notch else 0)) % 26
        elif step_type == "double_notch":
            d, n1, n2, ex = step_params
            s = (s + d + (ex if (s == n1 or s == n2) else 0)) % 26
        elif step_type == "ct_trigger":
            d, trig, ex = step_params
            s = (s + d + (ex if c == trig else 0)) % 26
        elif step_type == "pt_trigger":
            d, trig, ex = step_params
            s = (s + d + (ex if p == trig else 0)) % 26
        else:
            raise ValueError(step_type)
    return ct_std


def run_part_b(rng: np.random.Generator) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Precompute state-notch trajectories (ciphertext-independent!)
    sn_params, sn_traj = generate_single_notch_trajectories()
    dn_params, dn_traj = generate_double_notch_trajectories()

    # --- Synthetic Positive Tests ---
    syn_cases = [
        ("single_notch", (1, 14, 1), 5, "shift_std_vig", 0, "shift:STD:Vig"),
        ("single_notch", (3, 7, 25), 18, "rotor1", 0, "rotor1:KRYPTOS"),
        ("double_notch", (1, 4, 19, 2), 11, "shift_kry_beau", 0, "shift:KRY:Beau"),
        ("double_notch", (5, 2, 21, 1), 9, "rotor1", 6, "rotor1:WELTZEITUHR"),
        ("ct_trigger", (1, 17, 2), 3, "shift_std_vig", 0, "shift:STD:Vig"),
        ("ct_trigger", (7, 4, 25), 20, "rotor1", 1, "rotor1:PALIMPSEST"),
        ("pt_trigger", (1, 4, 1), 12, "rotor1", 3, "rotor1:BERLIN"),
        ("pt_trigger", (3, 19, 2), 6, "rotor1", 10, "rotor1:SCHEIDT"),
    ]
    syn_passed = 0
    for stype, sparams, s0, rtype, kw_idx, expected_ro in syn_cases:
        pt_std = make_synthetic_plaintext(rng)
        ct_std = encrypt_part_b_synthetic(pt_std, stype, sparams, s0, rtype, kw_idx)
        ro_names, valid_tables = build_readout_validity_tables(ct_std)
        ro_idx = ro_names.index(expected_ro)
        if stype == "single_notch":
            bs, _, sc = score_trajectories_against_readouts(sn_traj, valid_tables)
        elif stype == "double_notch":
            bs, _, sc = score_trajectories_against_readouts(dn_traj, valid_tables)
        elif stype == "ct_trigger":
            _, ct_traj = generate_ct_trigger_trajectories(ct_std)
            bs, _, sc = score_trajectories_against_readouts(ct_traj, valid_tables)
        elif stype == "pt_trigger":
            _, bs, _, sc = eval_pt_trigger_independent(valid_tables)
        assert int(bs[ro_idx]) == 24 and int(sc[ro_idx]) >= 1, (
            f"Part B synthetic failed for {stype}/{expected_ro}: best={bs[ro_idx]}"
        )
        syn_passed += 1

    # --- K4 Evaluation ---
    ro_names, k4_valid = build_readout_validity_tables(K4_CT_STD)
    _, k4_ct_traj = generate_ct_trigger_trajectories(K4_CT_STD)

    def summarize_subfamily(
        best_scores: np.ndarray,
        best_indices: np.ndarray,
        surv_counts: np.ndarray,
        n_traj: int,
    ) -> dict[str, Any]:
        # Split into shift (0..5) and rotor1 (6..55)
        shift_best = int(np.max(best_scores[:6]))
        shift_ro = ro_names[int(np.argmax(best_scores[:6]))]
        rotor_best = int(np.max(best_scores[6:]))
        rotor_ro = ro_names[6 + int(np.argmax(best_scores[6:]))]
        return {
            "trajectories_per_readout": int(n_traj),
            "total_configs": int(n_traj * len(ro_names)),
            "shift_best_matches": shift_best,
            "shift_best_readout": shift_ro,
            "shift_survivors": int(np.sum(surv_counts[:6])),
            "rotor1_best_matches": rotor_best,
            "rotor1_best_readout": rotor_ro,
            "rotor1_survivors": int(np.sum(surv_counts[6:])),
            "overall_best_matches": int(np.max(best_scores)),
            "overall_survivors": int(np.sum(surv_counts)),
        }

    sn_bs, sn_bi, sn_sc = score_trajectories_against_readouts(sn_traj, k4_valid)
    dn_bs, dn_bi, dn_sc = score_trajectories_against_readouts(dn_traj, k4_valid)
    ct_bs, ct_bi, ct_sc = score_trajectories_against_readouts(k4_ct_traj, k4_valid)
    _, pt_bs, pt_bi, pt_sc = eval_pt_trigger_independent(k4_valid)

    k4_summary = {
        "single_notch": summarize_subfamily(sn_bs, sn_bi, sn_sc, sn_traj.shape[0]),
        "double_notch": summarize_subfamily(dn_bs, dn_bi, dn_sc, dn_traj.shape[0]),
        "ct_trigger": summarize_subfamily(ct_bs, ct_bi, ct_sc, k4_ct_traj.shape[0]),
        "pt_trigger": summarize_subfamily(pt_bs, pt_bi, pt_sc, 25 * 26 * 3 * 26 * 26),
    }

    # --- Shuffled Negative Controls for Part B (50 shuffles) ---
    ctrl_best: dict[str, list[int]] = {
        "single_notch": [], "double_notch": [], "ct_trigger": [], "pt_trigger": []
    }
    ctrl_surv: dict[str, int] = {
        "single_notch": 0, "double_notch": 0, "ct_trigger": 0, "pt_trigger": 0
    }
    for _ in range(N_SHUFFLES_PART_B):
        shuf_ct = shuffle_ct_std(K4_CT_STD, rng)
        _, v_shuf = build_readout_validity_tables(shuf_ct)
        b1, _, s1 = score_trajectories_against_readouts(sn_traj, v_shuf)
        b2, _, s2 = score_trajectories_against_readouts(dn_traj, v_shuf)
        _, ct_tr = generate_ct_trigger_trajectories(shuf_ct)
        b3, _, s3 = score_trajectories_against_readouts(ct_tr, v_shuf)
        _, b4, _, s4 = eval_pt_trigger_independent(v_shuf)
        for key, b, s in [
            ("single_notch", b1, s1),
            ("double_notch", b2, s2),
            ("ct_trigger", b3, s3),
            ("pt_trigger", b4, s4),
        ]:
            ctrl_best[key].append(int(np.max(b)))
            ctrl_surv[key] += int(np.sum(s))

    controls_summary = {}
    for key in ctrl_best:
        arr = np.array(ctrl_best[key], dtype=np.int32)
        k4_val = k4_summary[key]["overall_best_matches"]
        p_val = float((1 + np.sum(arr >= k4_val)) / (N_SHUFFLES_PART_B + 1))
        controls_summary[key] = {
            "n_shuffles": N_SHUFFLES_PART_B,
            "mean_best": float(np.mean(arr)),
            "median_best": float(np.median(arr)),
            "max_best": int(np.max(arr)),
            "total_survivors": ctrl_surv[key],
            "p_value": p_val,
        }

    elapsed = time.perf_counter() - t0
    return {
        "n_readouts": len(ro_names),
        "synthetic_tests": {"passed": syn_passed, "total": len(syn_cases)},
        "k4": k4_summary,
        "controls": controls_summary,
        "elapsed_sec": round(elapsed, 2),
    }


# ===========================================================================
# PART C: Plaintext-driven Nonlinear 1-Rotor Conjugation (Known Keywords)
# ===========================================================================
def build_part_c_pt_step_rules() -> tuple[list[str], np.ndarray]:
    """Build structured plaintext step rules w(P_i) -> step mod 26 (table of shape (N, 26))."""
    names: list[str] = []
    rows: list[np.ndarray] = []

    std_ranks = np.arange(26, dtype=np.int32)
    kry_ranks = STD_TO_KRY.copy()

    # 1. Vowel / Consonant (AEIOU, AEIOUY): all (sv, sc) in 0..25^2
    for vname, vmask in [("AEIOU", VOWEL_5_STD), ("AEIOUY", VOWEL_6_STD)]:
        for sv in range(26):
            for sc in range(26):
                names.append(f"pt:vc:{vname}:sv={sv},sc={sc}")
                rows.append(np.where(vmask == 1, sv, sc).astype(np.int32))

    # 2. STD / KRY rank linear: (a * r + c) mod 26 for a in {1, -1, 2, -2, 3, -3}, c in 0..25
    for aname, ranks in [("STD", std_ranks), ("KRY", kry_ranks)]:
        for a in (1, -1, 2, -2, 3, -3):
            for c in range(26):
                names.append(f"pt:rank:{aname}:{a}*r+{c}")
                rows.append((a * ranks + c) % 26)

    # 3. Parity (STD, KRY): all (se, so) in 0..25^2
    for pname, pmask in [("STD", PARITY_STD), ("KRY", PARITY_KRY_BY_STD)]:
        for se in range(26):
            for so in range(26):
                names.append(f"pt:parity:{pname}:e={se},o={so}")
                rows.append(np.where(pmask == 0, se, so).astype(np.int32))

    # 4. Morse (len, dashes, dots): (a * m + b) mod 26, a in 1..25, b in 0..25
    for mname, mvals in [("len", MORSE_LEN_STD), ("dash", MORSE_DASH_STD), ("dot", MORSE_DOT_STD)]:
        for a in range(1, 26):
            for b in range(26):
                names.append(f"pt:morse_{mname}:{a}*m+{b}")
                rows.append((a * mvals + b) % 26)

    return names, np.stack(rows, axis=0)


def build_part_c_wiring_validity(ct_std: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build VALID_ENE (100, 13, 26) and VALID_BC (100, 11, 26) for 50 keywords x (fwd, inv)."""
    s_vals = np.arange(26, dtype=np.int32)[None, :]
    ene_p_plus_s = (ENE_PT_STD[:, None] + s_vals) % 26
    ene_c_plus_s = (ct_std[ENE_POS][:, None] + s_vals) % 26
    bc_p_plus_s = (BC_PT_STD[:, None] + s_vals) % 26
    bc_c_plus_s = (ct_std[BC_POS][:, None] + s_vals) % 26

    w_names: list[str] = []
    v_ene_list: list[np.ndarray] = []
    v_bc_list: list[np.ndarray] = []
    for idx, kw in enumerate(KW_NAMES):
        for tag, r in [("fwd", KW_R_FWD[idx]), ("inv", KW_R_INV[idx])]:
            w_names.append(f"{kw}:{tag}")
            v_ene_list.append((r[ene_p_plus_s] == ene_c_plus_s).astype(np.uint8))
            v_bc_list.append((r[bc_p_plus_s] == bc_c_plus_s).astype(np.uint8))

    return w_names, np.stack(v_ene_list, axis=0), np.stack(v_bc_list, axis=0)


def score_part_c(
    s_ene: np.ndarray,
    s_bc: np.ndarray,
    v_ene: np.ndarray,
    v_bc: np.ndarray,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exhaustively score all (rule, s21, s63) against all 100 keyword wirings.

    s_ene: (N_rules, 26, 13), s_bc: (N_rules, 26, 11)
    v_ene: (M, 13, 26),       v_bc: (M, 11, 26)
    """
    n_rules = s_ene.shape[0]
    n_w = v_ene.shape[0]
    best_score = np.full(n_w, -1, dtype=np.int32)
    best_rule = np.zeros(n_w, dtype=np.int32)
    surv_cnt = np.zeros(n_w, dtype=np.int32)

    for start in range(0, n_rules, chunk_size):
        end = min(start + chunk_size, n_rules)
        se = s_ene[start:end]  # (B, 26, 13)
        sb = s_bc[start:end]   # (B, 26, 11)

        sc_ene = np.zeros((n_w, end - start, 26), dtype=np.int32)
        for k in range(13):
            sc_ene += v_ene[:, k, se[:, :, k]]
        max_ene = np.max(sc_ene, axis=2)  # (M, B)
        cnt_ene_full = np.sum(sc_ene == 13, axis=2, dtype=np.int32)

        sc_bc = np.zeros((n_w, end - start, 26), dtype=np.int32)
        for k in range(11):
            sc_bc += v_bc[:, k, sb[:, :, k]]
        max_bc = np.max(sc_bc, axis=2)  # (M, B)
        cnt_bc_full = np.sum(sc_bc == 11, axis=2, dtype=np.int32)

        tot = max_ene + max_bc
        c_idx = np.argmax(tot, axis=1)
        c_max = tot[np.arange(n_w), c_idx]
        imp = c_max > best_score
        best_score = np.where(imp, c_max, best_score)
        best_rule = np.where(imp, start + c_idx, best_rule)
        surv_cnt += np.sum(cnt_ene_full * cnt_bc_full, axis=1, dtype=np.int32)

    return best_score, best_rule, surv_cnt


def encrypt_part_c_synthetic(
    pt_std: np.ndarray,
    w_lut: np.ndarray,
    r_perm: np.ndarray,
    s0: int,
) -> np.ndarray:
    """Encrypt 97-char STD plaintext under plaintext-driven 1-rotor conjugation."""
    ct_std = np.empty(len(pt_std), dtype=np.int32)
    s = s0 % 26
    for i in range(len(pt_std)):
        p = int(pt_std[i])
        ct_std[i] = (int(r_perm[(p + s) % 26]) - s) % 26
        s = (s + int(w_lut[p])) % 26
    return ct_std


def run_part_c(rng: np.random.Generator) -> dict[str, Any]:
    t0 = time.perf_counter()
    rule_names, w_luts = build_part_c_pt_step_rules()
    n_rules = len(rule_names)

    # Precompute relative crib trajectories for all PT-driven rules (independent of CT!)
    rel_ene = np.zeros((n_rules, 13), dtype=np.int32)
    rel_ene[:, 1:] = np.cumsum(w_luts[:, ENE_PT_STD[:-1]], axis=1) % 26
    rel_bc = np.zeros((n_rules, 11), dtype=np.int32)
    rel_bc[:, 1:] = np.cumsum(w_luts[:, BC_PT_STD[:-1]], axis=1) % 26

    s_init = np.arange(26, dtype=np.int32)[None, :, None]
    s_ene = (rel_ene[:, None, :] + s_init) % 26  # (N_rules, 26, 13)
    s_bc = (rel_bc[:, None, :] + s_init) % 26    # (N_rules, 26, 11)

    # --- Synthetic Positive Tests ---
    syn_cases = [
        ("pt:vc:AEIOU:sv=4,sc=1", 0, "fwd", 13),
        ("pt:rank:STD:1*r+3", 1, "inv", 7),
        ("pt:parity:KRY:e=2,o=9", 6, "fwd", 21),
        ("pt:morse_len:3*m+2", 3, "inv", 5),
        ("pt:rank:KRY:-2*r+11", 10, "fwd", 17),
    ]
    syn_passed = 0
    for rname, kw_idx, tag, s0 in syn_cases:
        r_idx = rule_names.index(rname)
        r_perm = KW_R_FWD[kw_idx] if tag == "fwd" else KW_R_INV[kw_idx]
        pt_std = make_synthetic_plaintext(rng)
        ct_std = encrypt_part_c_synthetic(pt_std, w_luts[r_idx], r_perm, s0)
        w_names, v_ene, v_bc = build_part_c_wiring_validity(ct_std)
        bs, br, sc = score_part_c(s_ene, s_bc, v_ene, v_bc)
        w_idx = w_names.index(f"{KW_NAMES[kw_idx]}:{tag}")
        assert int(bs[w_idx]) == 24 and int(sc[w_idx]) >= 1, (
            f"Part C synthetic failed for {rname}/{KW_NAMES[kw_idx]}:{tag}: best={bs[w_idx]}"
        )
        syn_passed += 1

    # --- K4 Evaluation ---
    w_names, k4_ve, k4_vb = build_part_c_wiring_validity(K4_CT_STD)
    k4_bs, k4_br, k4_sc = score_part_c(s_ene, s_bc, k4_ve, k4_vb)
    best_w_idx = int(np.argmax(k4_bs))
    k4_best_matches = int(k4_bs[best_w_idx])
    k4_survivors = int(np.sum(k4_sc))

    # --- 100 Shuffled Negative Controls ---
    ctrl_best = np.empty(N_SHUFFLES_PART_C, dtype=np.int32)
    ctrl_surv = 0
    for t in range(N_SHUFFLES_PART_C):
        shuf_ct = shuffle_ct_std(K4_CT_STD, rng)
        _, ve, vb = build_part_c_wiring_validity(shuf_ct)
        bs, _, sc = score_part_c(s_ene, s_bc, ve, vb)
        ctrl_best[t] = int(np.max(bs))
        ctrl_surv += int(np.sum(sc))

    p_val = float((1 + np.sum(ctrl_best >= k4_best_matches)) / (N_SHUFFLES_PART_C + 1))
    elapsed = time.perf_counter() - t0
    return {
        "n_wirings": len(w_names),
        "n_pt_rules": n_rules,
        "phase_pairs_per_rule": 676,
        "total_configs": int(len(w_names) * n_rules * 676),
        "synthetic_tests": {"passed": syn_passed, "total": len(syn_cases)},
        "k4": {
            "best_matches": k4_best_matches,
            "best_wiring": w_names[best_w_idx],
            "best_rule": rule_names[int(k4_br[best_w_idx])],
            "survivors": k4_survivors,
        },
        "controls": {
            "n_shuffles": N_SHUFFLES_PART_C,
            "mean_best": float(np.mean(ctrl_best)),
            "median_best": float(np.median(ctrl_best)),
            "max_best": int(np.max(ctrl_best)),
            "total_survivors": ctrl_surv,
            "p_value": p_val,
        },
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    t_start = time.perf_counter()
    rng = np.random.default_rng(RNG_SEED)

    print("=== Part A: Ciphertext-driven arbitrary nonlinear disk (all 26! R) ===", flush=True)
    res_a = run_part_a(rng)
    print(
        f"Part A done in {res_a['elapsed_sec']}s | syn={res_a['synthetic_tests']['passed']}/{res_a['synthetic_tests']['total']} | "
        f"K4 surv={res_a['k4']['total_survivors']} min_conf={res_a['k4']['global_min_conflicts']} | "
        f"ctrl({res_a['controls']['n_shuffles']}) mean={res_a['controls']['min_conflicts_mean']:.2f} "
        f"min={res_a['controls']['min_conflicts_min']} p={res_a['controls']['p_value_min_conflicts']:.4f}",
        flush=True,
    )

    print("=== Part B: Notched / state-dependent & trigger-letter rotating disks ===", flush=True)
    res_b = run_part_b(rng)
    print(
        f"Part B done in {res_b['elapsed_sec']}s | syn={res_b['synthetic_tests']['passed']}/{res_b['synthetic_tests']['total']}",
        flush=True,
    )
    for k, v in res_b["k4"].items():
        c = res_b["controls"][k]
        print(
            f"  {k:13s}: configs={v['total_configs']:10,d} | K4 best={v['overall_best_matches']:2d}/24 "
            f"(shift={v['shift_best_matches']}, rotor1={v['rotor1_best_matches']}) surv={v['overall_survivors']} | "
            f"ctrl({c['n_shuffles']}) mean={c['mean_best']:.2f} max={c['max_best']} p={c['p_value']:.4f}",
            flush=True,
        )

    print("=== Part C: Plaintext-driven nonlinear 1-rotor conjugation (50 keywords x fwd/inv) ===", flush=True)
    res_c = run_part_c(rng)
    print(
        f"Part C done in {res_c['elapsed_sec']}s | syn={res_c['synthetic_tests']['passed']}/{res_c['synthetic_tests']['total']} | "
        f"configs={res_c['total_configs']:,d} | K4 best={res_c['k4']['best_matches']}/24 "
        f"({res_c['k4']['best_wiring']} / {res_c['k4']['best_rule']}) surv={res_c['k4']['survivors']} | "
        f"ctrl({res_c['controls']['n_shuffles']}) mean={res_c['controls']['mean_best']:.2f} "
        f"max={res_c['controls']['max_best']} p={res_c['controls']['p_value']:.4f}",
        flush=True,
    )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    output = {
        "experiment": "unconventional_5_nonlinear_rotating_disk",
        "rng_seed": RNG_SEED,
        "total_elapsed_sec": total_elapsed,
        "part_a": res_a,
        "part_b": res_b,
        "part_c": res_c,
    }
    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_JSON} (total {total_elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
