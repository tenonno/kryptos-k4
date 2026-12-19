"""Experiment H31: Quagmire III/IV Autokey, Progressive Key & Periodic+Feedback (CBC-Style) Ciphers.

Closes two major blind spots between H01 (periodic polyalphabetic only) and H02
(STD/KRYPTOS autokey & progressive key only):

Part A: Periodic Key + Previous-Character Feedback (CBC-style)
  - CT-feedback:
      Vigenere: C_i = (P_i + K_{i%p} + s * C_{i-L}) mod 26
      Beaufort: C_i = (K_{i%p} - P_i + s * C_{i-L}) mod 26
      Variant:  C_i = (P_i - K_{i%p} + s * C_{i-L}) mod 26
  - PT-feedback:
      Vigenere: C_i = (P_i + K_{i%p} + s * P_{i-L}) mod 26
      Beaufort: C_i = (K_{i%p} - P_i + s * P_{i-L}) mod 26
      Variant:  C_i = (P_i - K_{i%p} + s * P_{i-L}) mod 26
  - Parameters: s in {+1, -1}, lag L = 1..12, period p = 1..20,
    alphabets in {STD, KRYPTOS}, modes in {vigenere, beaufort, variant}.
  - For CT-feedback, K_{i%p} is directly determined at all 24 crib positions.
  - For PT-feedback, K_{i%p} is directly determined at all internal crib pairs
    (i - L, i) in EASTNORTHEAST and BERLINCLOCK; any 0-conflict periodic key
    with <= 1 undetermined residue is also forward-propagated from EASTNORTHEAST
    (21..33) to BERLINCLOCK (63..73) to test full 24/24 crib consistency.

Part B: Quagmire III / IV Autokey & Progressive Key over 60+ Keyed Alphabets
  - 65+ distinct Kryptos/historical keyed alphabets (STD, KRYPTOS, PALIMPSEST,
    ABSCISSA, BERLINCLOCK, EASTNORTHEAST, MENGENLEHREUHR, WELTZEITUHR, SANBORN,
    SCHEIDT, LANGLEY, HILL, YAR, LAYERTWO, SHADOW, LIGHT, INVISIBLE, MAGNETIC, ...).
  - Quagmire III (same keyed alphabet for PT & CT) and Quagmire IV (all ordered
    pairs of distinct keyed alphabets, testing both CT-alphabet and PT-alphabet
    key lookup for autokey):
      * Plaintext Autokey (L = 1..12, all 26 indicator offsets)
      * Ciphertext Autokey (L = 1..20, all 26 indicator offsets)
      * Progressive Key (p = 2..16, delta = 1..25)
      * All 3 modes: Vigenere, Beaufort, Variant Beaufort.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)

CRIB_POSITIONS: list[int] = sorted(CRIB_CHARS.keys())
CRIB_POS_ARR = np.array(CRIB_POSITIONS, dtype=np.int32)
TOTAL_CRIBS = len(CRIB_POSITIONS)
MODES = ("vigenere", "beaufort", "variant")

# ---------------------------------------------------------------------------
# Curated Kryptos / Historical Keyword List (65+ distinct keyed alphabets)
# ---------------------------------------------------------------------------
RAW_KEYWORDS: list[tuple[str, str]] = [
    ("STD", ""),
    ("KRYPTOS", "KRYPTOS"),
    ("PALIMPSEST", "PALIMPSEST"),
    ("ABSCISSA", "ABSCISSA"),
    ("BERLINCLOCK", "BERLINCLOCK"),
    ("EASTNORTHEAST", "EASTNORTHEAST"),
    ("MENGENLEHREUHR", "MENGENLEHREUHR"),
    ("WELTZEITUHR", "WELTZEITUHR"),
    ("SANBORN", "SANBORN"),
    ("SCHEIDT", "SCHEIDT"),
    ("LANGLEY", "LANGLEY"),
    ("HILL", "HILL"),
    ("YAR", "YAR"),
    ("LAYERTWO", "LAYERTWO"),
    ("SHADOW", "SHADOW"),
    ("LIGHT", "LIGHT"),
    ("INVISIBLE", "INVISIBLE"),
    ("MAGNETIC", "MAGNETIC"),
    ("BERLIN", "BERLIN"),
    ("CLOCK", "CLOCK"),
    ("EAST", "EAST"),
    ("NORTHEAST", "NORTHEAST"),
    ("PALIMPSESTK", "PALIMPSESTKRYPTOS"),
    ("ABSCISSAK", "ABSCISSAKRYPTOS"),
    ("IQLUSION", "IQLUSION"),
    ("ILLUSION", "ILLUSION"),
    ("DESPARATLY", "DESPARATLY"),
    ("UNDERGRUUND", "UNDERGRUUND"),
    ("DIGETAL", "DIGETAL"),
    ("INTERPRETATU", "INTERPRETATU"),
    ("FORCES", "FORCES"),
    ("LUCID", "LUCID"),
    ("MEMORY", "MEMORY"),
    ("VIRTUALLY", "VIRTUALLY"),
    ("POSITION", "POSITION"),
    ("UNKNOWN", "UNKNOWN"),
    ("FIELD", "FIELD"),
    ("SUBTLE", "SUBTLE"),
    ("SHADING", "SHADING"),
    ("ABSENCE", "ABSENCE"),
    ("NUANCE", "NUANCE"),
    ("IDBYROWS", "IDBYROWS"),
    ("ALEXANDERPLATZ", "ALEXANDERPLATZ"),
    ("COMPASS", "COMPASS"),
    ("LODESTONE", "LODESTONE"),
    ("MERIDIAN", "MERIDIAN"),
    ("COORDINATES", "COORDINATES"),
    ("LATITUDE", "LATITUDE"),
    ("LONGITUDE", "LONGITUDE"),
    ("JIMSANBORN", "JIMSANBORN"),
    ("EDSCHEIDT", "EDSCHEIDT"),
    ("VIRGINIA", "VIRGINIA"),
    ("CENTRAL", "CENTRAL"),
    ("INTELLIGENCE", "INTELLIGENCE"),
    ("AGENCY", "AGENCY"),
    ("CARTER", "CARTER"),
    ("HOWARDCARTER", "HOWARDCARTER"),
    ("TUTANKHAMUN", "TUTANKHAMUN"),
    ("CAIRO", "CAIRO"),
    ("EGYPT", "EGYPT"),
    ("CHAMBER", "CHAMBER"),
    ("CANDLE", "CANDLE"),
    ("WONDERFUL", "WONDERFUL"),
    ("DYAR", "DYAR"),
    ("ENIGMA", "ENIGMA"),
    ("QUAGMIRE", "QUAGMIRE"),
    ("VIGENERE", "VIGENERE"),
    ("BEAUFORT", "BEAUFORT"),
    ("AUTOKEY", "AUTOKEY"),
    ("SCULPTURE", "SCULPTURE"),
    ("COPPER", "COPPER"),
    ("GRANITE", "GRANITE"),
    ("WHIRLPOOL", "WHIRLPOOL"),
    ("MORSE", "MORSE"),
    ("MATRIX", "MATRIX"),
]


def build_keyed_alphabets() -> list[tuple[str, str]]:
    """Build deduplicated list of (name, 26-letter alphabet)."""
    seen: dict[str, str] = {}
    out: list[tuple[str, str]] = []
    for name, kw in RAW_KEYWORDS:
        alpha = STD_ALPHABET if kw == "" else make_keyed_alphabet(kw)
        if alpha not in seen:
            seen[alpha] = name
            out.append((name, alpha))
    return out


# ---------------------------------------------------------------------------
# Helper: Full decryption & IoC for Part A (Periodic + Feedback CBC-style)
# ---------------------------------------------------------------------------
def decrypt_cbc_ct(
    ct_vals: list[int],
    key: list[int],
    mode: str,
    sign: int,
    lag: int,
    alpha: str,
) -> str:
    """Decrypt CT-feedback periodic cipher (IV=0 for i < lag)."""
    p = len(key)
    out: list[str] = []
    for i, c in enumerate(ct_vals):
        fb = (sign * ct_vals[i - lag]) if i >= lag else 0
        k = key[i % p]
        if mode == "vigenere":
            # C = P + K + fb -> P = C - K - fb
            pt = (c - k - fb) % 26
        elif mode == "beaufort":
            # C = K - P + fb -> P = K - C + fb
            pt = (k - c + fb) % 26
        else:
            # C = P - K + fb -> P = C + K - fb
            pt = (c + k - fb) % 26
        out.append(alpha[pt])
    return "".join(out)


def decrypt_cbc_pt_from_crib(
    ct_vals: list[int],
    key: list[int],
    mode: str,
    sign: int,
    lag: int,
    alpha: str,
    pt_crib_vals: dict[int, int],
) -> str:
    """Propagate PT-feedback forward from 21..33 and backward from 21..33."""
    n = len(ct_vals)
    p = len(key)
    pt = [0] * n
    # Seed EASTNORTHEAST at 21..33
    for pos in range(21, 34):
        pt[pos] = pt_crib_vals[pos]
    # Forward from 34..n-1
    for i in range(34, n):
        fb = sign * pt[i - lag]
        k = key[i % p]
        c = ct_vals[i]
        if mode == "vigenere":
            pt[i] = (c - k - fb) % 26
        elif mode == "beaufort":
            pt[i] = (k - c + fb) % 26
        else:
            pt[i] = (c + k - fb) % 26
    # Backward from 20..0 using P_{i} from equation at i + lag
    # Since s in {+1, -1}, s^-1 = s mod 26
    for i in range(20, -1, -1):
        j = i + lag
        k = key[j % p]
        c = ct_vals[j]
        pj = pt[j]
        if mode == "vigenere":
            # C_j = P_j + K + s * P_i -> s * P_i = C_j - P_j - K
            pt[i] = (sign * (c - pj - k)) % 26
        elif mode == "beaufort":
            # C_j = K - P_j + s * P_i -> s * P_i = C_j + P_j - K
            pt[i] = (sign * (c + pj - k)) % 26
        else:
            # C_j = P_j - K + s * P_i -> s * P_i = C_j - P_j + K
            pt[i] = (sign * (c - pj + k)) % 26
    return "".join(alpha[v] for v in pt)


# ---------------------------------------------------------------------------
# PART A: Periodic Key + Previous-Character Feedback (CBC-style)
# ---------------------------------------------------------------------------
def run_part_a() -> dict:
    print("=" * 76)
    print("PART A: PERIODIC KEY + PREVIOUS-CHARACTER FEEDBACK (CBC-STYLE)")
    print("=" * 76)

    alphabets = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]
    signs = (1, -1)
    lags = range(1, 13)
    periods = range(1, 21)

    ct_tested = 0
    best_ct = None  # (matches, ioc, desc, pt_sample)
    ct_hits_24 = []

    pt_tested = 0
    best_pt_internal = None  # (ratio, matches, total_pairs, desc)
    best_pt_full = None  # (full_cribs, ioc, desc, pt_sample)
    pt_overdet_zero_conflict = 0
    pt_prop_checked = 0

    for alpha_name, alpha in alphabets:
        idx = {ch: i for i, ch in enumerate(alpha)}
        ct_vals = [idx[ch] for ch in K4_CIPHERTEXT]
        pt_crib_vals = {pos: idx[ch] for pos, ch in CRIB_CHARS.items()}

        for mode in MODES:
            for sign in signs:
                for lag in lags:
                    # 1. CT-feedback: req_k[pos] determined for all 24 cribs
                    req_k_ct: dict[int, int] = {}
                    for pos in CRIB_POSITIONS:
                        c = ct_vals[pos]
                        pv = pt_crib_vals[pos]
                        fb = sign * ct_vals[pos - lag]
                        if mode == "vigenere":
                            req_k_ct[pos] = (c - pv - fb) % 26
                        elif mode == "beaufort":
                            req_k_ct[pos] = (c + pv - fb) % 26
                        else:
                            req_k_ct[pos] = (pv - c + fb) % 26

                    for p in periods:
                        ct_tested += 1
                        buckets: list[list[int]] = [[] for _ in range(p)]
                        for pos in CRIB_POSITIONS:
                            buckets[pos % p].append(req_k_ct[pos])
                        matches = 0
                        key = [0] * p
                        for r, vals in enumerate(buckets):
                            if vals:
                                top_val, top_cnt = Counter(vals).most_common(1)[0]
                                matches += top_cnt
                                key[r] = top_val

                        if best_ct is None or matches > best_ct[0]:
                            pt_str = decrypt_cbc_ct(ct_vals, key, mode, sign, lag, alpha)
                            ioc = index_of_coincidence(pt_str)
                            desc = f"CT-CBC {alpha_name}/{mode} s={sign:+d} L={lag} p={p}"
                            best_ct = (matches, ioc, desc, pt_str)
                        elif matches == best_ct[0]:
                            pt_str = decrypt_cbc_ct(ct_vals, key, mode, sign, lag, alpha)
                            ioc = index_of_coincidence(pt_str)
                            if ioc > best_ct[1]:
                                desc = f"CT-CBC {alpha_name}/{mode} s={sign:+d} L={lag} p={p}"
                                best_ct = (matches, ioc, desc, pt_str)

                        if matches == TOTAL_CRIBS:
                            pt_str = decrypt_cbc_ct(ct_vals, key, mode, sign, lag, alpha)
                            ct_hits_24.append(
                                (f"CT-CBC {alpha_name}/{mode} s={sign:+d} L={lag} p={p}",
                                 index_of_coincidence(pt_str), pt_str)
                            )

                    # 2. PT-feedback: req_k[pos] determined whenever (pos - lag) in CRIB_CHARS
                    valid_positions = [
                        pos for pos in CRIB_POSITIONS if (pos - lag) in pt_crib_vals
                    ]
                    req_k_pt: dict[int, int] = {}
                    for pos in valid_positions:
                        c = ct_vals[pos]
                        pv = pt_crib_vals[pos]
                        fb = sign * pt_crib_vals[pos - lag]
                        if mode == "vigenere":
                            req_k_pt[pos] = (c - pv - fb) % 26
                        elif mode == "beaufort":
                            req_k_pt[pos] = (c + pv - fb) % 26
                        else:
                            req_k_pt[pos] = (pv - c + fb) % 26

                    total_pairs = len(valid_positions)
                    for p in periods:
                        pt_tested += 1
                        buckets = [[] for _ in range(p)]
                        for pos in valid_positions:
                            buckets[pos % p].append(req_k_pt[pos])

                        matches = 0
                        occupied = 0
                        key = [-1] * p
                        for r, vals in enumerate(buckets):
                            if vals:
                                occupied += 1
                                top_val, top_cnt = Counter(vals).most_common(1)[0]
                                matches += top_cnt
                                key[r] = top_val

                        constraints = total_pairs - occupied
                        # Track best overdetermined (constraints >= 2) internal match ratio
                        if constraints >= 2:
                            ratio = matches / total_pairs
                            cand = (
                                ratio,
                                matches,
                                total_pairs,
                                f"PT-CBC {alpha_name}/{mode} s={sign:+d} L={lag} p={p} (constr={constraints})",
                            )
                            if best_pt_internal is None or cand[:2] > best_pt_internal[:2]:
                                best_pt_internal = cand
                            if matches == total_pairs:
                                pt_overdet_zero_conflict += 1

                        # If all residues known (or <= 1 missing) and 0 conflicts on S_L,
                        # forward-propagate EASTNORTHEAST -> BERLINCLOCK to check all 24 cribs!
                        missing = [r for r in range(p) if key[r] == -1]
                        if matches == total_pairs and len(missing) <= 1:
                            trial_keys = (
                                [key]
                                if not missing
                                else [
                                    [v if r == missing[0] else key[r] for r in range(p)]
                                    for v in range(26)
                                ]
                            )
                            for tk in trial_keys:
                                pt_prop_checked += 1
                                pt_str = decrypt_cbc_pt_from_crib(
                                    ct_vals, tk, mode, sign, lag, alpha, pt_crib_vals
                                )
                                full_cribs, _ = check_cribs(pt_str)
                                ioc = index_of_coincidence(pt_str)
                                if best_pt_full is None or (full_cribs, ioc) > (
                                    best_pt_full[0],
                                    best_pt_full[1],
                                ):
                                    desc = f"PT-CBC {alpha_name}/{mode} s={sign:+d} L={lag} p={p}"
                                    best_pt_full = (full_cribs, ioc, desc, pt_str)

                        # Also evaluate best-effort full propagation when all residues are known
                        # (even if S_L had conflicts) so we always have a full-crib baseline
                        if not missing and (best_pt_full is None or matches >= total_pairs - 2):
                            pt_str = decrypt_cbc_pt_from_crib(
                                ct_vals, key, mode, sign, lag, alpha, pt_crib_vals
                            )
                            full_cribs, _ = check_cribs(pt_str)
                            ioc = index_of_coincidence(pt_str)
                            if best_pt_full is None or (full_cribs, ioc) > (
                                best_pt_full[0],
                                best_pt_full[1],
                            ):
                                desc = f"PT-CBC {alpha_name}/{mode} s={sign:+d} L={lag} p={p}"
                                best_pt_full = (full_cribs, ioc, desc, pt_str)

    print(f"CT-feedback configs tested: {ct_tested:,}")
    print(f"  Exact 24/24 hits: {len(ct_hits_24)}")
    if best_ct:
        print(f"  Best CT-feedback: {best_ct[0]}/24 | IoC={best_ct[1]:.4f} | {best_ct[2]}")
        print(f"    PT sample: {best_ct[3][:60]}...")

    print(f"PT-feedback configs tested: {pt_tested:,} (full propagations checked: {pt_prop_checked:,})")
    print(f"  Overdetermined (constraints>=2) 0-conflict survivors: {pt_overdet_zero_conflict}")
    if best_pt_internal:
        print(
            f"  Best overdetermined internal: {best_pt_internal[1]}/{best_pt_internal[2]} "
            f"({best_pt_internal[0]*100:.1f}%) | {best_pt_internal[3]}"
        )
    if best_pt_full:
        print(f"  Best PT-feedback full 24-crib: {best_pt_full[0]}/24 | IoC={best_pt_full[1]:.4f} | {best_pt_full[2]}")
        print(f"    PT sample: {best_pt_full[3][:60]}...")

    return {
        "ct_tested": ct_tested,
        "pt_tested": pt_tested,
        "ct_hits_24": len(ct_hits_24),
        "best_ct": best_ct,
        "best_pt_internal": best_pt_internal,
        "best_pt_full": best_pt_full,
        "pt_overdet_zero_conflict": pt_overdet_zero_conflict,
    }


# ---------------------------------------------------------------------------
# PART B: Quagmire III / IV Autokey & Progressive Key over 60+ Keyed Alphabets
# ---------------------------------------------------------------------------
def _max_freq_along_last(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_count, argmax_val) along the last axis for values in 0..25."""
    # arr shape: (..., M)
    vals = np.arange(26, dtype=arr.dtype)
    # Broadcast comparison: (..., M, 26) -> sum over M -> (..., 26)
    counts = (arr[..., None] == vals).sum(axis=-2)
    argmax = counts.argmax(axis=-1)
    max_cnt = counts.max(axis=-1)
    return max_cnt, argmax


def _decrypt_q_ct_autokey(
    ct_text: str,
    pt_alpha: str,
    ct_alpha: str,
    key_alpha: str,
    mode: str,
    lag: int,
    off: int,
) -> str:
    """Decrypt Quagmire III/IV CT-autokey (IV=0 for i < lag)."""
    ct_idx = {ch: i for i, ch in enumerate(ct_alpha)}
    key_idx = {ch: i for i, ch in enumerate(key_alpha)}
    out: list[str] = []
    for i, ch in enumerate(ct_text):
        c = ct_idx[ch]
        k = (key_idx[ct_text[i - lag]] - off) % 26 if i >= lag else 0
        if mode == "vigenere":
            p = (c - k) % 26
        elif mode == "beaufort":
            p = (k - c) % 26
        else:
            p = (c + k) % 26
        out.append(pt_alpha[p])
    return "".join(out)


def _decrypt_q_pt_autokey_from_crib(
    ct_text: str,
    pt_alpha: str,
    ct_alpha: str,
    key_alpha: str,
    mode: str,
    lag: int,
    off: int,
) -> str:
    """Forward-propagate Quagmire III/IV PT-autokey from EASTNORTHEAST (21..33)."""
    ct_idx = {ch: i for i, ch in enumerate(ct_alpha)}
    key_idx = {ch: i for i, ch in enumerate(key_alpha)}
    n = len(ct_text)
    pt = ["A"] * n
    for pos in range(21, 34):
        pt[pos] = CRIB_CHARS[pos]
    for i in range(34, n):
        c = ct_idx[ct_text[i]]
        k = (key_idx[pt[i - lag]] - off) % 26
        if mode == "vigenere":
            p = (c - k) % 26
        elif mode == "beaufort":
            p = (k - c) % 26
        else:
            p = (c + k) % 26
        pt[i] = pt_alpha[p]
    # Also fill 0..20 backward if key_alpha == pt_alpha or invertible
    # (key_idx is a bijection on A-Z, so backward is always uniquely defined!)
    key_rev = {i: ch for ch, i in key_idx.items()}
    pt_idx = {ch: i for i, ch in enumerate(pt_alpha)}
    for i in range(20, -1, -1):
        j = i + lag
        c = ct_idx[ct_text[j]]
        p = pt_idx[pt[j]]
        if mode == "vigenere":
            k = (c - p) % 26
        elif mode == "beaufort":
            k = (c + p) % 26
        else:
            k = (p - c) % 26
        pt[i] = key_rev[(k + off) % 26]
    return "".join(pt)


def _decrypt_q_progressive(
    ct_text: str,
    pt_alpha: str,
    ct_alpha: str,
    mode: str,
    period: int,
    delta: int,
    base_key: list[int],
) -> str:
    """Decrypt Quagmire III/IV Progressive Key cipher."""
    ct_idx = {ch: i for i, ch in enumerate(ct_alpha)}
    out: list[str] = []
    for i, ch in enumerate(ct_text):
        c = ct_idx[ch]
        k = (base_key[i % period] + delta * (i // period)) % 26
        if mode == "vigenere":
            p = (c - k) % 26
        elif mode == "beaufort":
            p = (k - c) % 26
        else:
            p = (c + k) % 26
        out.append(pt_alpha[p])
    return "".join(out)


def run_part_b() -> dict:
    print("\n" + "=" * 76)
    print("PART B: QUAGMIRE III / IV AUTOKEY & PROGRESSIVE KEY (60+ KEYED ALPHABETS)")
    print("=" * 76)

    alphabets = build_keyed_alphabets()
    n_alpha = len(alphabets)
    names = [nm for nm, _ in alphabets]
    alphas = [al for _, al in alphabets]
    print(f"Distinct keyed alphabets built: {n_alpha} (Q3={n_alpha}, Q4 pairs={n_alpha * (n_alpha - 1):,})")

    # Precompute index tables: (N, 24) for crib CT and crib PT
    c_crib = np.zeros((n_alpha, TOTAL_CRIBS), dtype=np.int16)
    p_crib = np.zeros((n_alpha, TOTAL_CRIBS), dtype=np.int16)
    c_lags = {}  # lag -> (N, 24)

    for a, alpha in enumerate(alphas):
        idx = {ch: i for i, ch in enumerate(alpha)}
        for j, pos in enumerate(CRIB_POSITIONS):
            c_crib[a, j] = idx[K4_CIPHERTEXT[pos]]
            p_crib[a, j] = idx[CRIB_CHARS[pos]]
        for lag in range(1, 21):
            if lag not in c_lags:
                c_lags[lag] = np.zeros((n_alpha, TOTAL_CRIBS), dtype=np.int16)
            for j, pos in enumerate(CRIB_POSITIONS):
                c_lags[lag][a, j] = idx[K4_CIPHERTEXT[pos - lag]]

    # Precompute internal crib pairs for PT autokey L = 1..12
    pos_to_j = {pos: j for j, pos in enumerate(CRIB_POSITIONS)}
    pt_lag_pairs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for lag in range(1, 13):
        prev_js, curr_js = [], []
        for pos in CRIB_POSITIONS:
            if (pos - lag) in pos_to_j:
                prev_js.append(pos_to_j[pos - lag])
                curr_js.append(pos_to_j[pos])
        pt_lag_pairs[lag] = (
            np.array(prev_js, dtype=np.int32),
            np.array(curr_js, dtype=np.int32),
        )

    # Trackers
    diag_idx = np.arange(n_alpha)
    off_diag_mask = ~np.eye(n_alpha, dtype=bool)

    stats = {
        "n_alpha": n_alpha,
        "q3_ct_tested": 0,
        "q3_pt_tested": 0,
        "q3_prog_tested": 0,
        "q4_ct_tested": 0,
        "q4_pt_tested": 0,
        "q4_prog_tested": 0,
        "best_q3_ct": None,
        "best_q3_pt": None,
        "best_q3_prog": None,
        "best_q4_ct": None,
        "best_q4_pt": None,
        "best_q4_prog": None,
        "pt_autokey_full_survivors": 0,
        "best_pt_autokey_full": None,
    }

    # Precompute residue buckets for Progressive Key p = 2..16
    prog_buckets: dict[int, list[list[int]]] = {}
    prog_block_idx: dict[int, np.ndarray] = {}
    for p in range(2, 17):
        b = [[] for _ in range(p)]
        for j, pos in enumerate(CRIB_POSITIONS):
            b[pos % p].append(j)
        prog_buckets[p] = b
        prog_block_idx[p] = (CRIB_POS_ARR // p).astype(np.int16)

    for mode in MODES:
        # req_shift[a_pt, a_ct, j] shape (N, N, 24)
        if mode == "vigenere":
            req_shift = (c_crib[None, :, :] - p_crib[:, None, :]) % 26
        elif mode == "beaufort":
            req_shift = (c_crib[None, :, :] + p_crib[:, None, :]) % 26
        else:
            req_shift = (p_crib[:, None, :] - c_crib[None, :, :]) % 26

        # ------------------------------------------------------------------
        # B1. Ciphertext Autokey (L = 1..20, all 26 indicator offsets)
        # ------------------------------------------------------------------
        for lag in range(1, 21):
            cl = c_lags[lag]  # (N, 24)
            # Key lookup in CT alphabet (covers Q3 on diagonal + standard Q4 off-diagonal)
            # and key lookup in PT alphabet (extra Q4 variant off-diagonal)
            for key_src in ("ct_alpha", "pt_alpha"):
                if key_src == "ct_alpha":
                    diff = (req_shift - cl[None, :, :]) % 26
                else:
                    diff = (req_shift - cl[:, None, :]) % 26

                max_cnt, argmax = _max_freq_along_last(diff)  # (N, N)

                # Q3 (diagonal) — only count once (ct_alpha == pt_alpha on diagonal)
                if key_src == "ct_alpha":
                    stats["q3_ct_tested"] += n_alpha * 26
                    q3_cnt = max_cnt[diag_idx, diag_idx]
                    best_a = int(q3_cnt.argmax())
                    score = int(q3_cnt[best_a])
                    if stats["best_q3_ct"] is None or score > stats["best_q3_ct"][0]:
                        off = (-int(argmax[best_a, best_a])) % 26
                        pt_str = _decrypt_q_ct_autokey(
                            K4_CIPHERTEXT, alphas[best_a], alphas[best_a], alphas[best_a], mode, lag, off
                        )
                        ioc = index_of_coincidence(pt_str)
                        desc = f"Q3-CT-Autokey {names[best_a]}/{mode} L={lag} off={off}"
                        stats["best_q3_ct"] = (score, ioc, desc, pt_str)

                # Q4 (off-diagonal)
                stats["q4_ct_tested"] += n_alpha * (n_alpha - 1) * 26
                q4_cnt = np.where(off_diag_mask, max_cnt, -1)
                flat_idx = int(q4_cnt.argmax())
                a_pt, a_ct = divmod(flat_idx, n_alpha)
                score = int(q4_cnt[a_pt, a_ct])
                if stats["best_q4_ct"] is None or score > stats["best_q4_ct"][0]:
                    off = (-int(argmax[a_pt, a_ct])) % 26
                    k_alpha = alphas[a_ct] if key_src == "ct_alpha" else alphas[a_pt]
                    pt_str = _decrypt_q_ct_autokey(
                        K4_CIPHERTEXT, alphas[a_pt], alphas[a_ct], k_alpha, mode, lag, off
                    )
                    ioc = index_of_coincidence(pt_str)
                    desc = f"Q4-CT-Autokey ({names[a_pt]},{names[a_ct]},key={key_src})/{mode} L={lag} off={off}"
                    stats["best_q4_ct"] = (score, ioc, desc, pt_str)

        # ------------------------------------------------------------------
        # B2. Plaintext Autokey (L = 1..12, all 26 indicator offsets)
        # ------------------------------------------------------------------
        for lag in range(1, 13):
            prev_js, curr_js = pt_lag_pairs[lag]
            n_pairs = len(prev_js)
            req_curr = req_shift[:, :, curr_js]  # (N, N, n_pairs)

            for key_src in ("ct_alpha", "pt_alpha"):
                if key_src == "ct_alpha":
                    p_prev = p_crib[:, prev_js][None, :, :]
                else:
                    p_prev = p_crib[:, prev_js][:, None, :]

                diff = (req_curr - p_prev) % 26
                max_cnt, argmax = _max_freq_along_last(diff)  # (N, N)

                # Q3 (diagonal)
                if key_src == "ct_alpha":
                    stats["q3_pt_tested"] += n_alpha * 26
                    q3_cnt = max_cnt[diag_idx, diag_idx]
                    best_a = int(q3_cnt.argmax())
                    score = int(q3_cnt[best_a])
                    ratio = score / n_pairs
                    # Track best for meaningful lags (n_pairs >= 4, i.e., L <= 10)
                    if n_pairs >= 4:
                        cand = (
                            ratio,
                            score,
                            n_pairs,
                            f"Q3-PT-Autokey {names[best_a]}/{mode} L={lag} off={(-int(argmax[best_a, best_a]))%26}",
                        )
                        if stats["best_q3_pt"] is None or cand[:2] > stats["best_q3_pt"][:2]:
                            stats["best_q3_pt"] = cand

                # Q4 (off-diagonal)
                stats["q4_pt_tested"] += n_alpha * (n_alpha - 1) * 26
                q4_cnt = np.where(off_diag_mask, max_cnt, -1)
                flat_idx = int(q4_cnt.argmax())
                a_pt, a_ct = divmod(flat_idx, n_alpha)
                score = int(q4_cnt[a_pt, a_ct])
                if n_pairs >= 4:
                    ratio = score / n_pairs
                    cand = (
                        ratio,
                        score,
                        n_pairs,
                        f"Q4-PT-Autokey ({names[a_pt]},{names[a_ct]},key={key_src})/{mode} L={lag} off={(-int(argmax[a_pt, a_ct]))%26}",
                    )
                    if stats["best_q4_pt"] is None or cand[:2] > stats["best_q4_pt"][:2]:
                        stats["best_q4_pt"] = cand

                # For ANY 100% internal survivor (max_cnt == n_pairs), forward-propagate
                # EASTNORTHEAST -> BERLINCLOCK to check full 24/24 crib consistency!
                if n_pairs >= 3:
                    hits_pt, hits_ct = np.where(max_cnt == n_pairs)
                    for apt_i, act_i in zip(hits_pt.tolist(), hits_ct.tolist()):
                        if key_src == "pt_alpha" and apt_i == act_i:
                            continue
                        stats["pt_autokey_full_survivors"] += 1
                        off = (-int(argmax[apt_i, act_i])) % 26
                        k_alpha = alphas[act_i] if key_src == "ct_alpha" else alphas[apt_i]
                        pt_str = _decrypt_q_pt_autokey_from_crib(
                            K4_CIPHERTEXT, alphas[apt_i], alphas[act_i], k_alpha, mode, lag, off
                        )
                        full_cribs, _ = check_cribs(pt_str)
                        ioc = index_of_coincidence(pt_str)
                        if stats["best_pt_autokey_full"] is None or (full_cribs, ioc) > (
                            stats["best_pt_autokey_full"][0],
                            stats["best_pt_autokey_full"][1],
                        ):
                            tag = "Q3" if apt_i == act_i else "Q4"
                            desc = (
                                f"{tag}-PT-Autokey ({names[apt_i]},{names[act_i]},key={key_src})"
                                f"/{mode} L={lag} off={off}"
                            )
                            stats["best_pt_autokey_full"] = (full_cribs, ioc, desc, pt_str)

        # ------------------------------------------------------------------
        # B3. Progressive Key (p = 2..16, delta = 1..25)
        # ------------------------------------------------------------------
        for p in range(2, 17):
            buckets = prog_buckets[p]
            blk = prog_block_idx[p]  # (24,)
            const_ones = sum(1 for cols in buckets if len(cols) == 1)
            pairs_cols = [cols for cols in buckets if len(cols) == 2]
            triples_cols = [cols for cols in buckets if len(cols) == 3]
            large_cols = [cols for cols in buckets if len(cols) >= 4]

            for delta in range(1, 26):
                prog = ((delta * blk) % 26).astype(np.int16)  # (24,)
                base = (req_shift - prog[None, None, :]) % 26  # (N, N, 24)

                total_score = np.full((n_alpha, n_alpha), const_ones, dtype=np.int16)
                for c0, c1 in pairs_cols:
                    total_score += 1 + (base[:, :, c0] == base[:, :, c1])
                for c0, c1, c2 in triples_cols:
                    eq01 = base[:, :, c0] == base[:, :, c1]
                    eq12 = base[:, :, c1] == base[:, :, c2]
                    eq02 = base[:, :, c0] == base[:, :, c2]
                    total_score += 1 + (eq01 | eq12 | eq02).astype(np.int16) + (eq01 & eq12).astype(np.int16)
                for cols in large_cols:
                    mc, _ = _max_freq_along_last(base[:, :, cols])
                    total_score += mc.astype(np.int16)

                # Q3 (diagonal)
                stats["q3_prog_tested"] += n_alpha
                q3_sc = total_score[diag_idx, diag_idx]
                best_a = int(q3_sc.argmax())
                score = int(q3_sc[best_a])
                if stats["best_q3_prog"] is None or score > stats["best_q3_prog"][0]:
                    # Recover base key for decryption & IoC
                    b_vals = base[best_a, best_a]
                    bkey = [
                        Counter(int(b_vals[j]) for j in cols).most_common(1)[0][0] if cols else 0
                        for cols in buckets
                    ]
                    pt_str = _decrypt_q_progressive(
                        K4_CIPHERTEXT, alphas[best_a], alphas[best_a], mode, p, delta, bkey
                    )
                    ioc = index_of_coincidence(pt_str)
                    desc = f"Q3-Progressive {names[best_a]}/{mode} p={p} delta={delta}"
                    stats["best_q3_prog"] = (score, ioc, desc, pt_str)

                # Q4 (off-diagonal)
                stats["q4_prog_tested"] += n_alpha * (n_alpha - 1)
                q4_sc = np.where(off_diag_mask, total_score, -1)
                flat_idx = int(q4_sc.argmax())
                a_pt, a_ct = divmod(flat_idx, n_alpha)
                score = int(q4_sc[a_pt, a_ct])
                if stats["best_q4_prog"] is None or score > stats["best_q4_prog"][0]:
                    b_vals = base[a_pt, a_ct]
                    bkey = [
                        Counter(int(b_vals[j]) for j in cols).most_common(1)[0][0] if cols else 0
                        for cols in buckets
                    ]
                    pt_str = _decrypt_q_progressive(
                        K4_CIPHERTEXT, alphas[a_pt], alphas[a_ct], mode, p, delta, bkey
                    )
                    ioc = index_of_coincidence(pt_str)
                    desc = f"Q4-Progressive ({names[a_pt]},{names[a_ct]})/{mode} p={p} delta={delta}"
                    stats["best_q4_prog"] = (score, ioc, desc, pt_str)

    # Print Part B summary
    print(f"\n[Q3] CT-Autokey tested:    {stats['q3_ct_tested']:,}")
    if stats["best_q3_ct"]:
        s, ioc, desc, pt = stats["best_q3_ct"]
        print(f"     Best: {s}/24 | IoC={ioc:.4f} | {desc}")
    print(f"[Q3] PT-Autokey tested:    {stats['q3_pt_tested']:,}")
    if stats["best_q3_pt"]:
        r, s, tot, desc = stats["best_q3_pt"]
        print(f"     Best internal (L<=10): {s}/{tot} ({r*100:.1f}%) | {desc}")
    print(f"[Q3] Progressive tested:   {stats['q3_prog_tested']:,}")
    if stats["best_q3_prog"]:
        s, ioc, desc, pt = stats["best_q3_prog"]
        print(f"     Best: {s}/24 | IoC={ioc:.4f} | {desc}")

    print(f"\n[Q4] CT-Autokey tested:    {stats['q4_ct_tested']:,}")
    if stats["best_q4_ct"]:
        s, ioc, desc, pt = stats["best_q4_ct"]
        print(f"     Best: {s}/24 | IoC={ioc:.4f} | {desc}")
    print(f"[Q4] PT-Autokey tested:    {stats['q4_pt_tested']:,}")
    if stats["best_q4_pt"]:
        r, s, tot, desc = stats["best_q4_pt"]
        print(f"     Best internal (L<=10): {s}/{tot} ({r*100:.1f}%) | {desc}")
    print(f"[Q4] Progressive tested:   {stats['q4_prog_tested']:,}")
    if stats["best_q4_prog"]:
        s, ioc, desc, pt = stats["best_q4_prog"]
        print(f"     Best: {s}/24 | IoC={ioc:.4f} | {desc}")
        print(f"     PT sample: {pt[:60]}...")

    print(
        f"\n[Q3/Q4 PT-Autokey] 100% internal survivors (L<=10) propagated to full 24 cribs: "
        f"{stats['pt_autokey_full_survivors']:,}"
    )
    if stats["best_pt_autokey_full"]:
        s, ioc, desc, pt = stats["best_pt_autokey_full"]
        print(f"     Best full 24-crib: {s}/24 | IoC={ioc:.4f} | {desc}")

    return stats


def main() -> None:
    t0 = time.perf_counter()
    res_a = run_part_a()
    res_b = run_part_b()
    elapsed = time.perf_counter() - t0

    total_tested = (
        res_a["ct_tested"]
        + res_a["pt_tested"]
        + res_b["q3_ct_tested"]
        + res_b["q3_pt_tested"]
        + res_b["q3_prog_tested"]
        + res_b["q4_ct_tested"]
        + res_b["q4_pt_tested"]
        + res_b["q4_prog_tested"]
    )

    # Collect all full-24-crib candidates to find global crib_best and its IoC
    full_candidates = []
    for key in ("best_ct", "best_pt_full"):
        if res_a[key] is not None:
            full_candidates.append(res_a[key])
    for key in ("best_q3_ct", "best_q3_prog", "best_q4_ct", "best_q4_prog", "best_pt_autokey_full"):
        if res_b[key] is not None:
            full_candidates.append(res_b[key])

    best_overall = max(full_candidates, key=lambda x: (x[0], x[1]))
    crib_best, best_ioc, best_desc, best_pt = best_overall
    ll = monogram_log_likelihood(best_pt)

    print("\n" + "=" * 76)
    print("H31 OVERALL SUMMARY")
    print("=" * 76)
    print(f"Total configurations tested: {total_tested:,}")
    print(f"Global crib_best (out of 24): {crib_best}/24")
    print(f"Best candidate: {best_desc}")
    print(f"Best candidate IoC: {best_ioc:.4f} (English ~0.0667, random ~0.0385)")
    print(f"Best candidate monogram LL: {ll:.4f}")
    print(f"Elapsed time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
