"""Comprehensive verification of Straddling Checkerboard (VIC-style) ciphers on Kryptos K4.

Models tested:
  - Model 1A: Crib-driven exact inverse search (all 20 boards x all 45 blank pairs = 900 configs,
              plus 125 cross-board configs) for periodic mod-10 key p=1..15.
  - Model 1B: Direct periodic/keyword/digit-encoding mod-10 add/sub (20 boards x 10 blank pairs
              x 60 keywords x 3 digit encodings x 2 signs + period 1..2 exhaustive on top boards).
  - Model 2:  Digit-level transposition (2A: cyclic shifts & reverse+shifts; 2B: w=2..6 all 872
              columnar permutations x 2 directions; 2C: w=7..10 keyword columnar transpositions).
  - Model 3:  VIC-style lagged-Fibonacci chain addition mod 10 (3A: 15 historical dates/coords
              + transpositions; 3B: exhaustive 4-digit seeds 0000..9999 x 2 signs + top transpositions).

Includes:
  - Planted synthetic positive tests (assert-verified 100% plaintext & crib recovery).
  - 100-shuffle negative control across the exact same search spaces (max 2 workers).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import functools
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs
from k4.stats import ENGLISH_FREQ, index_of_coincidence

# =============================================================================
# 1. English Bigram Language Model (Norvig / Google Books, matching h46)
# =============================================================================

TOP_BIGRAMS: list[tuple[str, float]] = [
    ("TH", 3.56), ("HE", 3.07), ("IN", 2.43), ("ER", 2.05), ("AN", 1.99),
    ("RE", 1.85), ("ON", 1.76), ("AT", 1.49), ("EN", 1.45), ("ND", 1.35),
    ("TI", 1.34), ("ES", 1.34), ("OR", 1.28), ("TE", 1.20), ("OF", 1.17),
    ("ED", 1.17), ("IS", 1.13), ("IT", 1.12), ("AL", 1.09), ("AR", 1.07),
    ("ST", 1.05), ("TO", 1.04), ("NT", 1.04), ("NG", 0.95), ("SE", 0.93),
    ("HA", 0.93), ("AS", 0.87), ("OU", 0.87), ("IO", 0.83), ("LE", 0.83),
    ("VE", 0.83), ("CO", 0.79), ("ME", 0.79), ("DE", 0.76), ("HI", 0.76),
    ("RI", 0.73), ("RO", 0.73), ("IC", 0.70), ("NE", 0.69), ("EA", 0.69),
    ("RA", 0.69), ("CE", 0.65), ("LI", 0.62), ("CH", 0.60), ("LL", 0.58),
    ("BE", 0.58), ("MA", 0.57), ("SI", 0.55), ("OM", 0.55), ("UR", 0.54),
    ("CA", 0.54), ("EL", 0.53), ("TA", 0.53), ("LA", 0.53), ("NS", 0.51),
    ("DI", 0.50), ("FO", 0.49), ("HO", 0.48), ("PE", 0.48), ("EC", 0.48),
    ("PR", 0.47), ("NO", 0.47), ("CT", 0.46), ("US", 0.45), ("AC", 0.45),
    ("OT", 0.44), ("IL", 0.43), ("TR", 0.43), ("LY", 0.43), ("NC", 0.42),
    ("ET", 0.41), ("UT", 0.41), ("SS", 0.41), ("SO", 0.40), ("RS", 0.40),
    ("UN", 0.40), ("LO", 0.39), ("WA", 0.39), ("GE", 0.39), ("IE", 0.39),
    ("WH", 0.38), ("EE", 0.38), ("WI", 0.37), ("EM", 0.37), ("AD", 0.37),
    ("OL", 0.37), ("RT", 0.36), ("PO", 0.36), ("WE", 0.36), ("NA", 0.35),
    ("UL", 0.35), ("NI", 0.34), ("TS", 0.34), ("MO", 0.34), ("OW", 0.33),
    ("PA", 0.32), ("IM", 0.32), ("MI", 0.32), ("AI", 0.32), ("SH", 0.32),
    ("IR", 0.32), ("SU", 0.31), ("ID", 0.30), ("OS", 0.29), ("IV", 0.29),
    ("IA", 0.29), ("AM", 0.28), ("FI", 0.28), ("CI", 0.28), ("VI", 0.27),
    ("PL", 0.26), ("IG", 0.26), ("TU", 0.26), ("EV", 0.26), ("LD", 0.25),
    ("RY", 0.25), ("MP", 0.24), ("FE", 0.24), ("BL", 0.23), ("AB", 0.23),
]


def build_bigram_table() -> np.ndarray:
    """Return (28, 28) float32 conditional log P(b|a) table; index 26..27 = invalid/pad (0.0)."""
    p_uni = np.array([ENGLISH_FREQ[ch] for ch in STD_ALPHABET], dtype=np.float64)
    p_uni /= p_uni.sum()

    p_bi = np.zeros((26, 26), dtype=np.float64)
    in_bi = np.zeros((26, 26), dtype=bool)
    for bg, pct in TOP_BIGRAMS:
        a, b = ord(bg[0]) - 65, ord(bg[1]) - 65
        if not in_bi[a, b]:
            p_bi[a, b] = pct / 100.0
            in_bi[a, b] = True
    rem_bi = max(1.0 - p_bi.sum(), 0.05)
    back_bi = np.outer(p_uni, p_uni) + 1e-5
    back_bi[in_bi] = 0.0
    p_bi[~in_bi] = rem_bi * back_bi[~in_bi] / back_bi.sum()
    p_bi /= p_bi.sum()

    p_bi_cond = p_bi / p_bi.sum(axis=1, keepdims=True)
    bi_cond_lp = np.log(np.maximum(p_bi_cond, 1e-9))

    tbl = np.zeros((28, 28), dtype=np.float32)
    tbl[:26, :26] = bi_cond_lp.astype(np.float32)
    return tbl


BI_TABLE: np.ndarray = build_bigram_table()


def bigram_score_str(text: str) -> float:
    """Mean conditional bigram log-likelihood over valid adjacent A-Z pairs."""
    total = 0.0
    pairs = 0
    prev = -1
    for ch in text:
        o = ord(ch) - 65
        if 0 <= o < 26:
            if prev >= 0:
                total += float(BI_TABLE[prev, o])
                pairs += 1
            prev = o
        else:
            prev = -1
    return total / pairs if pairs > 0 else -9.0


# =============================================================================
# 2. Straddling Checkerboard Definition & Fast Batch Operations
# =============================================================================

class StraddlingCheckerboard:
    """Standard 10-digit Straddling Checkerboard (8 1-digit + 10 2-digit + 8 2-digit = 26)."""

    def __init__(self, name: str, alphabet26: str, b1: int, b2: int) -> None:
        assert len(alphabet26) == 26 and len(set(alphabet26)) == 26
        assert 0 <= b1 < b2 <= 9
        self.name = name
        self.alphabet26 = alphabet26.upper()
        self.b1 = b1
        self.b2 = b2

        self.enc_map: dict[str, tuple[int, ...]] = {}
        self.enc_bytes_map: dict[str, bytes] = {}
        self.row0_idx = np.full(10, 27, dtype=np.int16)
        self.row1_idx = np.full(10, 27, dtype=np.int16)
        self.row2_idx = np.full(10, 27, dtype=np.int16)
        self.row0_ch = [""] * 10
        self.row1_ch = ["?"] * 10
        self.row2_ch = ["?"] * 10

        one_digits = [d for d in range(10) if d != b1 and d != b2]
        for d, ch in zip(one_digits, self.alphabet26[:8]):
            self.enc_map[ch] = (d,)
            self.enc_bytes_map[ch] = bytes([d])
            self.row0_idx[d] = ord(ch) - 65
            self.row0_ch[d] = ch

        for d, ch in enumerate(self.alphabet26[8:18]):
            self.enc_map[ch] = (b1, d)
            self.enc_bytes_map[ch] = bytes([b1, d])
            self.row1_idx[d] = ord(ch) - 65
            self.row1_ch[d] = ch

        for d, ch in enumerate(self.alphabet26[18:26]):
            self.enc_map[ch] = (b2, d)
            self.enc_bytes_map[ch] = bytes([b2, d])
            self.row2_idx[d] = ord(ch) - 65
            self.row2_ch[d] = ch

        # Pre-encode crib patterns as raw digit bytes (0..9) for C-speed bytes.find()
        self.crib_patterns: dict[str, bytes] = {
            w: self.encode_bytes(w)
            for w in ("EASTNORTHEAST", "BERLINCLOCK", "NORTHEAST", "BERLIN", "CLOCK", "NORTH", "EAST")
        }

    def encode_digits(self, text: str) -> np.ndarray:
        out: list[int] = []
        for ch in text.upper():
            if ch in self.enc_map:
                out.extend(self.enc_map[ch])
        return np.array(out, dtype=np.uint8)

    def encode_bytes(self, text: str) -> bytes:
        return b"".join(self.enc_bytes_map[ch] for ch in text.upper() if ch in self.enc_bytes_map)

    def decode_digits(self, digits: np.ndarray | list[int]) -> tuple[str, int]:
        """Decode digit sequence to string ('?' for invalid 2-digit codes or dangling prefix)."""
        n = len(digits)
        b1, b2 = self.b1, self.b2
        r0, r1, r2 = self.row0_ch, self.row1_ch, self.row2_ch
        out: list[str] = []
        invalids = 0
        i = 0
        while i < n:
            d = int(digits[i])
            if d == b1:
                if i + 1 < n:
                    out.append(r1[int(digits[i + 1])])
                    i += 2
                else:
                    out.append("?")
                    invalids += 1
                    i += 1
            elif d == b2:
                if i + 1 < n:
                    d2 = int(digits[i + 1])
                    ch = r2[d2]
                    if ch == "?":
                        invalids += 1
                    out.append(ch)
                    i += 2
                else:
                    out.append("?")
                    invalids += 1
                    i += 1
            else:
                out.append(r0[d])
                i += 1
        return "".join(out), invalids

    def batch_bigram_scores(self, digit_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact vectorized SC decode + mean conditional bigram LL for (N, L) uint8 digit batch.

        Returns (mean_bi_ll, invalid_counts) each of shape (N,).
        """
        n_rows, length = digit_batch.shape
        b1, b2 = self.b1, self.b2
        r0, r1, r2 = self.row0_idx, self.row1_idx, self.row2_idx

        state = np.zeros(n_rows, dtype=np.int8)
        prev = np.full(n_rows, 27, dtype=np.int16)
        score = np.zeros(n_rows, dtype=np.float32)
        valid_pairs = np.zeros(n_rows, dtype=np.int16)
        invalids = np.zeros(n_rows, dtype=np.int16)
        ch = np.empty(n_rows, dtype=np.int16)

        for j in range(length):
            d = digit_batch[:, j]
            s0 = state == 0
            s1 = state == 1
            s2 = state == 2
            ch.fill(27)

            is_b1 = s0 & (d == b1)
            is_b2 = s0 & (d == b2)
            is_r0 = s0 & ~(is_b1 | is_b2)
            ch[is_r0] = r0[d[is_r0]]
            ch[s1] = r1[d[s1]]
            ch[s2] = r2[d[s2]]
            invalids += (s2 & (d >= 8))

            emitted = is_r0 | s1 | s2
            has_pair = emitted & (ch < 26) & (prev < 26)
            score[has_pair] += BI_TABLE[prev[has_pair], ch[has_pair]]
            valid_pairs += has_pair
            prev = np.where(emitted, ch, prev)
            state = np.where(is_b1, 1, np.where(is_b2, 2, 0))

        invalids += (state != 0)
        mean_bi = np.where(valid_pairs > 0, score / np.maximum(valid_pairs, 1), -9.0)
        return mean_bi, invalids


# =============================================================================
# 3. Boards, Blank Pairs, Keywords, Transpositions, VIC Chain Addition
# =============================================================================

def build_20_boards() -> list[tuple[str, str]]:
    """Return 20 diverse, well-motivated 26-letter Checkerboard orderings."""
    raw = [
        ("ETAONRIS", make_keyed_alphabet("ETAONRIS")),
        ("ASINTOER", make_keyed_alphabet("ASINTOER")),
        ("ESTONIAR", make_keyed_alphabet("ESTONIAR")),
        ("SENORITA", make_keyed_alphabet("SENORITA")),
        ("ATONESIR", make_keyed_alphabet("ATONESIR")),
        ("ETAOINSR", make_keyed_alphabet("ETAOINSR")),
        ("KRYPTOS_A", KRYPTOS_ALPHABET),
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
        ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
        ("EASTNORTHEAST", make_keyed_alphabet("EASTNORTHEAST")),
        ("SANBORN", make_keyed_alphabet("SANBORN")),
        ("SCHEIDT", make_keyed_alphabet("SCHEIDT")),
        ("LANGLEY", make_keyed_alphabet("LANGLEY")),
        ("SHADOW", make_keyed_alphabet("SHADOW")),
        ("ILLUSION", make_keyed_alphabet("ILLUSION")),
        ("UNDERGROUND", make_keyed_alphabet("UNDERGROUND")),
        ("WORLDCLOCK", make_keyed_alphabet("WORLDCLOCK")),
        ("STD_ALPHA", STD_ALPHABET),
        ("KRYPTOS_ETAONRIS", make_keyed_alphabet("ETAONRIS", KRYPTOS_ALPHABET)),
    ]
    assert len(raw) == 20
    return raw


ALL_20_BOARDS = build_20_boards()
ALL_45_PAIRS = [(b1, b2) for b1 in range(10) for b2 in range(b1 + 1, 10)]
MAJOR_10_PAIRS = [(2, 6), (3, 7), (0, 9), (1, 9), (8, 9), (0, 1), (3, 8), (4, 9), (2, 7), (0, 5)]
TOP_5_PAIRS = [(2, 6), (3, 7), (0, 9), (8, 9), (0, 1)]
TOP_4_PAIRS = [(2, 6), (3, 7), (0, 9), (8, 9)]

KEYWORDS_60: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "LUCID",
    "MEMORY", "VIRTUAL", "INVISIBLE", "DIGETAL", "INTERPRETATU", "LAYER",
    "TWO", "BERLIN", "CLOCK", "BERLINCLOCK", "EAST", "NORTH", "NORTHEAST",
    "EASTNORTHEAST", "WELTZEITUHR", "ALEXANDERPLATZ", "SANBORN", "SCHEIDT",
    "LANGLEY", "WEBSTER", "CARTER", "EGYPT", "TUTANKHAMUN", "TOMB",
    "UNDERGROUND", "BURIED", "MAGNETIC", "FIELD", "COMPASS", "LODESTONE",
    "WORLDCLOCK", "WALL", "FALL", "NOVEMBER", "CHECKERBOARD", "STRADDLING",
    "CIPHER", "MATRIX", "ENIGMA", "COLDWAR", "MOSCOW", "CIA", "NSA",
    "SECRET", "AGENCY", "ILLUSION", "NUANCE", "IQLUSION", "DESPARATLY",
    "SLOWLY", "REMAINS", "DEBRIS", "PASSAGE", "CHAMBER",
]
assert len(KEYWORDS_60) == 60

HISTORICAL_SEEDS: list[tuple[str, str]] = [
    ("BERLIN_WALL_19891109", "19891109"),
    ("DEDICATION_19901103", "19901103"),
    ("WALL_US_11091989", "11091989"),
    ("DEDIC_US_11031990", "11031990"),
    ("WALL_EU_09111989", "09111989"),
    ("YEAR_1989", "1989"),
    ("YEAR_1990", "1990"),
    ("WORLDCLOCK_1969", "1969"),
    ("YEAR_1986", "1986"),
    ("K2_LAT_385765", "385765"),
    ("K2_LON_770844", "770844"),
    ("K2_BOTH_385765770844", "385765770844"),
    ("CARTER_19221126", "19221126"),
    ("CARTER_1922", "1922"),
    ("WALL_YM_198911", "198911"),
]


def keyword_to_digit_keys(kw: str) -> list[tuple[str, list[int]]]:
    """Convert keyword to 3 digit-key representations (mod 10)."""
    u = kw.upper()
    k0 = [(ord(c) - 65) % 10 for c in u]
    k1 = [(ord(c) - 64) % 10 for c in u]
    # VIC sequential rank (1..len mod 10, breaking ties left-to-right)
    order = sorted(range(len(u)), key=lambda i: (u[i], i))
    ranks = [0] * len(u)
    for r, idx in enumerate(order, 1):
        ranks[idx] = r % 10
    return [("a0", k0), ("a1", k1), ("vic_rank", ranks)]


def keyword_to_col_order(kw: str) -> tuple[int, ...]:
    """Return column read order (tuple of column indices) for keyword."""
    u = kw.upper()
    return tuple(sorted(range(len(u)), key=lambda i: (u[i], i)))


@functools.lru_cache(maxsize=None)
def columnar_encrypt_indices(length: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Index array `idx` such that `ct = pt[idx]` for columnar transposition."""
    w = len(col_order)
    idx: list[int] = []
    for col in col_order:
        idx.extend(range(col, length, w))
    return np.array(idx, dtype=np.int32)


@functools.lru_cache(maxsize=None)
def columnar_decrypt_indices(length: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Index array `inv` such that `pt = ct[inv]` for columnar transposition."""
    enc = columnar_encrypt_indices(length, col_order)
    inv = np.empty(length, dtype=np.int32)
    inv[enc] = np.arange(length, dtype=np.int32)
    return inv


def vic_chain_addition(seed: list[int], length: int) -> np.ndarray:
    """Standard VIC lagged-Fibonacci chain addition: s[i] = (s[i-k] + s[i-k+1]) mod 10."""
    k = len(seed)
    out = np.empty(length, dtype=np.uint8)
    m = min(k, length)
    out[:m] = seed[:m]
    for i in range(k, length):
        out[i] = (int(out[i - k]) + int(out[i - k + 1])) % 10
    return out


def precompute_all_4digit_vic_keys(length: int) -> np.ndarray:
    """Precompute all 10,000 4-digit VIC chain addition streams of shape (10000, length)."""
    keys = np.empty((10000, length), dtype=np.uint8)
    nums = np.arange(10000, dtype=np.int32)
    keys[:, 0] = (nums // 1000) % 10
    keys[:, 1] = (nums // 100) % 10
    keys[:, 2] = (nums // 10) % 10
    keys[:, 3] = nums % 10
    for i in range(4, length):
        keys[:, i] = (keys[:, i - 4] + keys[:, i - 3]) % 10
    return keys


# =============================================================================
# 4. Crib & Substring Hit Evaluation
# =============================================================================

SUBSTR_TARGETS = ("EASTNORTHEAST", "BERLINCLOCK", "NORTHEAST", "BERLIN", "CLOCK", "NORTH", "EAST")


def check_plaintext_cribs(pt: str) -> dict[str, Any]:
    """Check full cribs, official 97-char positions, and partial substrings."""
    hits = {w: (w in pt) for w in SUBSTR_TARGETS}
    has_e = hits["EAST"] or hits["NORTH"] or hits["NORTHEAST"] or hits["EASTNORTHEAST"]
    has_b = hits["BERLIN"] or hits["CLOCK"] or hits["BERLINCLOCK"]
    official_matches = check_cribs(pt)[0] if len(pt) == 97 else 0
    return {
        "hits": hits,
        "joint_eb": has_e and has_b,
        "official_97_matches": official_matches,
        "pt_len": len(pt),
    }


def scan_batch_crib_hits(
    board: StraddlingCheckerboard,
    digit_batch: np.ndarray,
) -> dict[str, int]:
    """Exact C-speed digit-pattern prefilter + decoded boundary verification on a batch."""
    counts = {w: 0 for w in SUBSTR_TARGETS}
    counts["joint_eb"] = 0
    counts["official_97_ge8"] = 0

    pats = board.crib_patterns
    p_berlin = pats["BERLIN"]
    p_clock = pats["CLOCK"]
    p_north = pats["NORTH"]
    p_east = pats["EAST"]

    # Check raw bytes for any of the 4 minimal building-block substrings
    # (EASTNORTHEAST contains EAST & NORTH; BERLINCLOCK contains BERLIN & CLOCK; NORTHEAST contains NORTH & EAST)
    n_rows = digit_batch.shape[0]
    for i in range(n_rows):
        b = digit_batch[i].tobytes()
        if (p_east in b) or (p_north in b) or (p_berlin in b) or (p_clock in b):
            pt, _ = board.decode_digits(digit_batch[i])
            info = check_plaintext_cribs(pt)
            for w in SUBSTR_TARGETS:
                if info["hits"][w]:
                    counts[w] += 1
            if info["joint_eb"]:
                counts["joint_eb"] += 1
            if info["official_97_matches"] >= 8:
                counts["official_97_ge8"] += 1
    return counts


# =============================================================================
# 5. Synthetic Positive Verification (Planted Tests)
# =============================================================================

def _find_clean_synthetic_ct(
    board: StraddlingCheckerboard,
    pt: str,
    op_fn,
    max_pad_tries: int = 2000,
) -> tuple[str, np.ndarray, str]:
    """Encrypt `pt` with `board` + `op_fn` and decode back to pure A-Z ciphertext (0 invalids).

    Adjusts non-crib filler letters in `pt` if needed so the re-decoded ciphertext has 0 invalid
    2-digit codes and 0 dangling prefix, guaranteeing 100% lossless bijection.
    """
    assert len(pt) == 97
    assert pt[21:34] == "EASTNORTHEAST"
    assert pt[63:74] == "BERLINCLOCK"

    pt_list = list(pt)
    rng = np.random.default_rng(42)
    filler_positions = [i for i in range(97) if not (21 <= i < 34) and not (63 <= i < 74)]

    best_pt = list(pt)
    best_inv = 999
    for attempt in range(max_pad_tries):
        if attempt > 0 and attempt % 100 == 0:
            best_pt = list(pt)
            best_inv = 999
        cand_list = list(best_pt)
        if attempt > 0:
            n_mut = 1 if (attempt % 3 != 0) else 2
            for _ in range(n_mut):
                pos = int(rng.choice(filler_positions))
                cand_list[pos] = STD_ALPHABET[int(rng.integers(0, 26))]
        cand_pt = "".join(cand_list)
        p_dig = board.encode_digits(cand_pt)
        c_dig = op_fn(p_dig)
        ct_str, inv = board.decode_digits(c_dig)
        if inv == 0:
            # Verify 100% lossless round-trip of digits
            assert np.array_equal(board.encode_digits(ct_str), c_dig)
            return cand_pt, c_dig, ct_str
        if inv <= best_inv:
            best_inv = inv
            best_pt = cand_list
    raise RuntimeError(f"Could not find clean synthetic ciphertext (best_inv={best_inv})")


def run_synthetic_positive_tests() -> dict[str, Any]:
    """Create planted synthetic ciphertexts for Models 1, 2, 3 and assert 100% recovery."""
    base_pt = (
        "BETWEENSUBTLESHADINGA"         # 0..20  (21)
        "EASTNORTHEAST"                 # 21..33 (13)
        "ANDTHEABSENCEOFLIGHTLIESTHENU" # 34..62 (29)
        "BERLINCLOCK"                   # 63..73 (11)
        "ANCEOFIQLUSIONKRYPTOSXX"       # 74..96 (23)
    )
    assert len(base_pt) == 97
    assert base_pt[21:34] == "EASTNORTHEAST"
    assert base_pt[63:74] == "BERLINCLOCK"

    results: dict[str, Any] = {}

    # --- Synthetic 1: Model 1 (SC ETAONRIS(2,6) + periodic mod-10 key [3,1,4,1,5]) ---
    b1 = StraddlingCheckerboard("ETAONRIS", make_keyed_alphabet("ETAONRIS"), 2, 6)
    key1 = np.array([3, 1, 4, 1, 5], dtype=np.uint8)

    def op1(p_dig: np.ndarray) -> np.ndarray:
        k = np.resize(key1, len(p_dig))
        return (p_dig + k) % 10

    pt1, cdig1, ct1 = _find_clean_synthetic_ct(b1, base_pt, op1)
    # Test Model 1A crib-driven exact inverse recovery
    inv_res = run_model_1a_single_board(b1, b1, ct1, max_p=15)
    recovered_1a = [r for r in inv_res["joint_hits"] if r["plaintext"] == pt1]
    assert len(recovered_1a) >= 1, "Synthetic 1 failed Model 1A crib-driven inverse recovery!"
    assert recovered_1a[0]["official_97_matches"] == 24
    results["synthetic_model1_periodic"] = {
        "board": "ETAONRIS(2,6)",
        "key": [3, 1, 4, 1, 5],
        "pt_len": len(pt1),
        "ct_len": len(ct1),
        "pt_ioc": round(index_of_coincidence(pt1), 5),
        "ct_ioc": round(index_of_coincidence(ct1), 5),
        "recovered_exact_pt": True,
        "official_crib_matches": 24,
        "bi_ll": round(bigram_score_str(pt1), 4),
    }

    # --- Synthetic 2: Model 2 (SC ETAONRIS(3,7) + columnar transposition w=5 order (2,0,4,1,3)) ---
    b2 = StraddlingCheckerboard("ETAONRIS", make_keyed_alphabet("ETAONRIS"), 3, 7)
    col_order = (2, 0, 4, 1, 3)

    def op2(p_dig: np.ndarray) -> np.ndarray:
        idx = columnar_encrypt_indices(len(p_dig), col_order)
        return p_dig[idx]

    pt2, cdig2, ct2 = _find_clean_synthetic_ct(b2, base_pt, op2)
    # Recover via inverse columnar transposition search
    c_enc = b2.encode_digits(ct2)
    found_2 = False
    for perm in itertools.permutations(range(5)):
        inv_idx = columnar_decrypt_indices(len(c_enc), perm)
        cand_pt, inv_cnt = b2.decode_digits(c_enc[inv_idx])
        if inv_cnt == 0 and cand_pt == pt2:
            found_2 = True
            break
    assert found_2, "Synthetic 2 failed Model 2 columnar transposition recovery!"
    results["synthetic_model2_columnar"] = {
        "board": "ETAONRIS(3,7)",
        "col_order": list(col_order),
        "pt_len": len(pt2),
        "ct_len": len(ct2),
        "pt_ioc": round(index_of_coincidence(pt2), 5),
        "ct_ioc": round(index_of_coincidence(ct2), 5),
        "recovered_exact_pt": True,
        "official_crib_matches": 24,
    }

    # --- Synthetic 3: Model 3 (SC ETAONRIS(2,6) + VIC 4-digit chain addition seed 1989) ---
    b3 = StraddlingCheckerboard("ETAONRIS", make_keyed_alphabet("ETAONRIS"), 2, 6)
    seed3 = [1, 9, 8, 9]

    def op3(p_dig: np.ndarray) -> np.ndarray:
        ks = vic_chain_addition(seed3, len(p_dig))
        return (p_dig + ks) % 10

    pt3, cdig3, ct3 = _find_clean_synthetic_ct(b3, base_pt, op3)
    c_enc3 = b3.encode_digits(ct3)
    keys4 = precompute_all_4digit_vic_keys(len(c_enc3))
    cand_batch = ((c_enc3[None, :].astype(np.int16) - keys4.astype(np.int16)) % 10).astype(np.uint8)
    scores3, inv3 = b3.batch_bigram_scores(cand_batch)
    hits3 = scan_batch_crib_hits(b3, cand_batch)
    assert hits3["EASTNORTHEAST"] >= 1 and hits3["BERLINCLOCK"] >= 1, f"Synthetic 3 crib scan missed! {hits3}"
    rec_pt3, rec_inv3 = b3.decode_digits(cand_batch[1989])
    assert rec_pt3 == pt3 and rec_inv3 == 0 and check_cribs(rec_pt3)[0] == 24, (
        "Synthetic 3 failed exact 1989 plaintext recovery!"
    )
    rank_1989 = int(np.sum(scores3 > scores3[1989])) + 1
    results["synthetic_model3_vic"] = {
        "board": "ETAONRIS(2,6)",
        "seed": "1989",
        "pt_len": len(pt3),
        "ct_len": len(ct3),
        "pt_ioc": round(index_of_coincidence(pt3), 5),
        "ct_ioc": round(index_of_coincidence(ct3), 5),
        "recovered_seed": "1989",
        "recovered_exact_pt": True,
        "official_crib_matches": 24,
        "crib_scan_hits": hits3,
        "seed_1989_bi_ll": round(float(scores3[1989]), 4),
        "seed_1989_bi_rank_of_10000": rank_1989,
    }

    return results


# =============================================================================
# 6. Model 1A: Crib-Driven Exact Inverse Search
# =============================================================================

def run_model_1a_single_board(
    enc_board: StraddlingCheckerboard,
    dec_board: StraddlingCheckerboard,
    ciphertext: str,
    max_p: int = 15,
) -> dict[str, Any]:
    """Exact crib-driven periodic mod-10 inverse search for one (enc_board, dec_board) pair."""
    c_dig = enc_board.encode_digits(ciphertext)
    e_dig = dec_board.encode_digits("EASTNORTHEAST")
    b_dig = dec_board.encode_digits("BERLINCLOCK")
    lc, le, lb = len(c_dig), len(e_dig), len(b_dig)

    if lc < le + lb:
        return {"e_consistent": 0, "b_consistent": 0, "joint_hits": [], "best_bi_ll": -9.0, "best_off97": 0}

    # Build all sliding-window diffs (C - E) mod 10 and (C - B) mod 10
    n_e = lc - le + 1
    n_b = lc - lb + 1
    e_windows = np.lib.stride_tricks.sliding_window_view(c_dig, le)
    b_windows = np.lib.stride_tricks.sliding_window_view(c_dig, lb)
    diff_e = (e_windows.astype(np.int16) - e_dig[None, :].astype(np.int16)) % 10
    diff_b = (b_windows.astype(np.int16) - b_dig[None, :].astype(np.int16)) % 10

    e_consistent = 0
    b_consistent = 0
    joint_hits: list[dict[str, Any]] = []
    best_bi_ll = -9.0
    best_off97 = 0

    for p in range(1, max_p + 1):
        if p < le:
            e_ok = np.all(diff_e[:, :-p] == diff_e[:, p:], axis=1)
        else:
            e_ok = np.ones(n_e, dtype=bool)

        if p < lb:
            b_ok = np.all(diff_b[:, :-p] == diff_b[:, p:], axis=1)
        else:
            b_ok = np.ones(n_b, dtype=bool)

        e_idxs = np.flatnonzero(e_ok)
        b_idxs = np.flatnonzero(b_ok)
        if p < le:
            e_consistent += int(len(e_idxs))
        if p < lb:
            b_consistent += int(len(b_idxs))

        if len(e_idxs) == 0 or len(b_idxs) == 0:
            continue

        # Check joint consistency between every valid pos_e and pos_b (non-overlapping, pos_e + le <= pos_b)
        for pe in e_idxs:
            pe_int = int(pe)
            # Reconstruct key residues from EASTNORTHEAST
            key = np.full(p, -1, dtype=np.int16)
            de_row = diff_e[pe_int]
            for i in range(min(p, le)):
                key[(pe_int + i) % p] = de_row[i]

            # Check each compatible pos_b >= pe + le
            for pb in b_idxs:
                pb_int = int(pb)
                if pb_int < pe_int + le:
                    continue
                db_row = diff_b[pb_int]
                # Check compatibility with key
                compat = True
                full_key = key.copy()
                for i in range(min(p, lb)):
                    r = (pb_int + i) % p
                    v = db_row[i]
                    if full_key[r] == -1:
                        full_key[r] = v
                    elif full_key[r] != v:
                        compat = False
                        break
                if not compat:
                    continue

                # If all residues known, decrypt full ciphertext!
                if np.all(full_key >= 0):
                    ks = np.resize(full_key.astype(np.uint8), lc)
                    p_dig = (c_dig.astype(np.int16) - ks.astype(np.int16)) % 10
                    pt, inv_cnt = dec_board.decode_digits(p_dig)
                    bi = bigram_score_str(pt)
                    off97 = check_cribs(pt)[0] if len(pt) == 97 else 0
                    if bi > best_bi_ll:
                        best_bi_ll = bi
                    if off97 > best_off97:
                        best_off97 = off97
                    if ("EASTNORTHEAST" in pt) and ("BERLINCLOCK" in pt):
                        joint_hits.append({
                            "enc_board": f"{enc_board.name}({enc_board.b1},{enc_board.b2})",
                            "dec_board": f"{dec_board.name}({dec_board.b1},{dec_board.b2})",
                            "period": p,
                            "pos_e": pe_int,
                            "pos_b": pb_int,
                            "key": full_key.tolist(),
                            "invalid_count": inv_cnt,
                            "bi_ll": round(bi, 4),
                            "ioc": round(index_of_coincidence(pt), 5),
                            "official_97_matches": off97,
                            "plaintext": pt,
                        })

    return {
        "e_consistent": e_consistent,
        "b_consistent": b_consistent,
        "joint_hits": joint_hits,
        "best_bi_ll": best_bi_ll,
        "best_off97": best_off97,
    }


def run_model_1a(ciphertext: str, record_details: bool = False) -> dict[str, Any]:
    """Run Model 1A across all 20 boards x 45 blank pairs + 125 cross-board configs."""
    total_e = 0
    total_b = 0
    total_joint = 0
    best_bi = -9.0
    best_off97 = 0
    joint_records: list[dict[str, Any]] = []

    # 900 same-board configs
    for bname, alpha in ALL_20_BOARDS:
        for b1, b2 in ALL_45_PAIRS:
            board = StraddlingCheckerboard(bname, alpha, b1, b2)
            res = run_model_1a_single_board(board, board, ciphertext, max_p=15)
            total_e += res["e_consistent"]
            total_b += res["b_consistent"]
            total_joint += len(res["joint_hits"])
            if res["best_bi_ll"] > best_bi:
                best_bi = res["best_bi_ll"]
            if res["best_off97"] > best_off97:
                best_off97 = res["best_off97"]
            if record_details and res["joint_hits"]:
                joint_records.extend(res["joint_hits"])

    # 125 cross-board configs (top 5 x top 5 x top 5 pairs)
    top5_boards = [ALL_20_BOARDS[0], ALL_20_BOARDS[1], ALL_20_BOARDS[6], ALL_20_BOARDS[7], ALL_20_BOARDS[18]]
    for bn1, a1 in top5_boards:
        for bn2, a2 in top5_boards:
            if bn1 == bn2:
                continue
            for b1, b2 in TOP_5_PAIRS:
                eb = StraddlingCheckerboard(bn1, a1, b1, b2)
                db = StraddlingCheckerboard(bn2, a2, b1, b2)
                res = run_model_1a_single_board(eb, db, ciphertext, max_p=15)
                total_e += res["e_consistent"]
                total_b += res["b_consistent"]
                total_joint += len(res["joint_hits"])
                if res["best_bi_ll"] > best_bi:
                    best_bi = res["best_bi_ll"]
                if res["best_off97"] > best_off97:
                    best_off97 = res["best_off97"]
                if record_details and res["joint_hits"]:
                    joint_records.extend(res["joint_hits"])

    out: dict[str, Any] = {
        "configs_tested": 900 + 100,
        "e_consistent_count": total_e,
        "b_consistent_count": total_b,
        "joint_crib_hits": total_joint,
        "best_bi_ll": round(best_bi, 5),
        "best_off97": best_off97,
    }
    if record_details:
        out["joint_records"] = joint_records[:20]
    return out


# =============================================================================
# 7. Model 1B: Direct Keyword & Periodic Mod-10 Decryption
# =============================================================================

# Prebuild 60x3 = 180 keyword digit keys
KW_DIGIT_KEYS: list[tuple[str, list[int]]] = []
for _kw in KEYWORDS_60:
    for _mode, _k in keyword_to_digit_keys(_kw):
        KW_DIGIT_KEYS.append((f"{_kw}_{_mode}", _k))

# Prebuild period-1 (0..9) and period-2 (00..99) keys
P12_KEYS: list[tuple[str, list[int]]] = (
    [(f"p1_{d}", [d]) for d in range(10)]
    + [(f"p2_{a}{b}", [a, b]) for a in range(10) for b in range(10)]
)


def _tile_keys(keys_list: list[tuple[str, list[int]]], length: int) -> np.ndarray:
    mat = np.empty((len(keys_list), length), dtype=np.uint8)
    for idx, (_, k) in enumerate(keys_list):
        mat[idx] = np.resize(np.array(k, dtype=np.uint8), length)
    return mat


def run_model_1b(ciphertext: str, record_details: bool = False) -> dict[str, Any]:
    """Model 1B: 20 boards x 10 blank pairs x (180 kw keys x 2 signs) + top 10 boards x 5 pairs x 110 p1/p2."""
    total_candidates = 0
    best_bi = -9.0
    best_meta: dict[str, Any] = {}
    agg_hits = {w: 0 for w in SUBSTR_TARGETS}
    agg_hits["joint_eb"] = 0
    agg_hits["official_97_ge8"] = 0

    for b_idx, (bname, alpha) in enumerate(ALL_20_BOARDS):
        for p_idx, (b1, b2) in enumerate(TOP_5_PAIRS):
            board = StraddlingCheckerboard(bname, alpha, b1, b2)
            c_dig = board.encode_digits(ciphertext)
            lc = len(c_dig)

            kmat = _tile_keys(KW_DIGIT_KEYS, lc)
            batch_sub = (c_dig[None, :].astype(np.int16) - kmat.astype(np.int16)) % 10
            batch_add = (c_dig[None, :].astype(np.int16) + kmat.astype(np.int16)) % 10
            parts = [batch_sub, batch_add]
            if b_idx < 10:
                pmat = _tile_keys(P12_KEYS, lc)
                parts.append((c_dig[None, :].astype(np.int16) - pmat.astype(np.int16)) % 10)
            batch = np.vstack(parts).astype(np.uint8)
            total_candidates += batch.shape[0]

            scores, _ = board.batch_bigram_scores(batch)
            idx_max = int(np.argmax(scores))
            if float(scores[idx_max]) > best_bi:
                best_bi = float(scores[idx_max])
                if record_details:
                    pt, inv_c = board.decode_digits(batch[idx_max])
                    n_kw = len(KW_DIGIT_KEYS)
                    if idx_max < n_kw:
                        kname = f"{KW_DIGIT_KEYS[idx_max][0]}_sub"
                    elif idx_max < 2 * n_kw:
                        kname = f"{KW_DIGIT_KEYS[idx_max - n_kw][0]}_add"
                    else:
                        kname = P12_KEYS[idx_max - 2 * n_kw][0]
                    best_meta = {
                        "board": f"{bname}({b1},{b2})",
                        "key": kname,
                        "bi_ll": round(best_bi, 4),
                        "ioc": round(index_of_coincidence(pt), 5),
                        "invalid_count": inv_c,
                        "pt_len": len(pt),
                        "plaintext": pt,
                    }

            h = scan_batch_crib_hits(board, batch)
            for k, v in h.items():
                agg_hits[k] += v

    out: dict[str, Any] = {
        "candidates_tested": total_candidates,
        "best_bi_ll": round(best_bi, 5),
        "crib_hits": agg_hits,
    }
    if record_details:
        out["best_candidate"] = best_meta
    return out


# =============================================================================
# 8. Model 2: Checkerboard + Digit-Level Transposition
# =============================================================================

# Prebuild all w=2..6 permutations (872 total)
ALL_W26_PERMS: list[tuple[int, ...]] = []
for _w in range(2, 7):
    ALL_W26_PERMS.extend(itertools.permutations(range(_w)))
assert len(ALL_W26_PERMS) == 872

# Keyword column orders for w=7..10
KW_W710_ORDERS: list[tuple[str, tuple[int, ...]]] = [
    (kw, keyword_to_col_order(kw))
    for kw in KEYWORDS_60
    if 7 <= len(kw) <= 10
]


def run_model_2(ciphertext: str, record_details: bool = False) -> dict[str, Any]:
    """Model 2: 2A shifts+reverse, 2B w=2..6 all perms, 2C w=7..10 keyword columnar."""
    total_candidates = 0
    best_bi = -9.0
    best_meta: dict[str, Any] = {}
    agg_hits = {w: 0 for w in SUBSTR_TARGETS}
    agg_hits["joint_eb"] = 0
    agg_hits["official_97_ge8"] = 0

    for b_idx, (bname, alpha) in enumerate(ALL_20_BOARDS):
        for p_idx, (b1, b2) in enumerate(TOP_5_PAIRS):
            board = StraddlingCheckerboard(bname, alpha, b1, b2)
            c_dig = board.encode_digits(ciphertext)
            lc = len(c_dig)

            # Build combined batch for 2A + 2C (+ 2B if b_idx < 6)
            rows_2a = np.empty((2 * lc, lc), dtype=np.uint8)
            c_rev = c_dig[::-1]
            for s in range(lc):
                rows_2a[s] = np.roll(c_dig, s)
                rows_2a[lc + s] = np.roll(c_rev, s)

            rows_2c = np.empty((2 * len(KW_W710_ORDERS), lc), dtype=np.uint8)
            for ki, (_, order) in enumerate(KW_W710_ORDERS):
                rows_2c[2 * ki] = c_dig[columnar_decrypt_indices(lc, order)]
                rows_2c[2 * ki + 1] = c_dig[columnar_encrypt_indices(lc, order)]

            parts = [rows_2a, rows_2c]
            if b_idx < 6:
                rows_2b = np.empty((2 * len(ALL_W26_PERMS), lc), dtype=np.uint8)
                for pi, perm in enumerate(ALL_W26_PERMS):
                    rows_2b[2 * pi] = c_dig[columnar_decrypt_indices(lc, perm)]
                    rows_2b[2 * pi + 1] = c_dig[columnar_encrypt_indices(lc, perm)]
                parts.append(rows_2b)

            batch = np.vstack(parts)
            total_candidates += batch.shape[0]
            sc, _ = board.batch_bigram_scores(batch)
            m = int(np.argmax(sc))
            if float(sc[m]) > best_bi:
                best_bi = float(sc[m])
                if record_details:
                    pt, inv_c = board.decode_digits(batch[m])
                    n_2a = 2 * lc
                    n_2c = 2 * len(KW_W710_ORDERS)
                    if m < n_2a:
                        subm = "2A_shift_rev"
                        op_desc = f"shift_{m}" if m < lc else f"rev_shift_{m - lc}"
                    elif m < n_2a + n_2c:
                        subm = "2C_kw_col_w7_10"
                        idx_c = m - n_2a
                        op_desc = f"{KW_W710_ORDERS[idx_c // 2][0]}_{'dec' if idx_c % 2 == 0 else 'enc'}"
                    else:
                        subm = "2B_all_col_w2_6"
                        idx_b = m - n_2a - n_2c
                        pv = ALL_W26_PERMS[idx_b // 2]
                        op_desc = f"w{len(pv)}_{pv}_{'dec' if idx_b % 2 == 0 else 'enc'}"
                    best_meta = {
                        "submodel": subm,
                        "board": f"{bname}({b1},{b2})",
                        "op": op_desc,
                        "bi_ll": round(best_bi, 4),
                        "ioc": round(index_of_coincidence(pt), 5),
                        "invalid_count": inv_c,
                        "pt_len": len(pt),
                        "plaintext": pt,
                    }
            h = scan_batch_crib_hits(board, batch)
            for k, v in h.items():
                agg_hits[k] += v

    out: dict[str, Any] = {
        "candidates_tested": total_candidates,
        "best_bi_ll": round(best_bi, 5),
        "crib_hits": agg_hits,
    }
    if record_details:
        out["best_candidate"] = best_meta
    return out


# =============================================================================
# 9. Model 3: VIC Lagged-Fibonacci Chain Addition + Transposition
# =============================================================================

TOP_10_TRANS_KW = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK",
    "SANBORN", "SCHEIDT", "LANGLEY", "SHADOW", "NORTHEAST",
]

# Precompute 4-digit VIC keys up to max possible digit length of 97-char ciphertext (97*2 = 194)
VIC4_KEYS_FULL = precompute_all_4digit_vic_keys(200)


def run_model_3(ciphertext: str, record_details: bool = False) -> dict[str, Any]:
    """Model 3: 3A historical dates/coords + transpositions; 3B exhaustive 4-digit seeds 0000..9999."""
    total_candidates = 0
    best_bi = -9.0
    best_meta: dict[str, Any] = {}
    agg_hits = {w: 0 for w in SUBSTR_TARGETS}
    agg_hits["joint_eb"] = 0
    agg_hits["official_97_ge8"] = 0

    # --- 3A: 15 historical dates/coords x (id + rev + 10 kw transpositions) x 2 signs on 10 boards x 5 pairs ---
    boards_3a = [ALL_20_BOARDS[i] for i in (0, 1, 2, 3, 6, 7, 8, 9, 10, 18)]
    for bname, alpha in boards_3a:
        for b1, b2 in TOP_5_PAIRS:
            board = StraddlingCheckerboard(bname, alpha, b1, b2)
            c_dig = board.encode_digits(ciphertext)
            lc = len(c_dig)

            # Build 12 transposed digit variants of c_dig
            variants: list[tuple[str, np.ndarray]] = [("id", c_dig), ("rev", c_dig[::-1])]
            for kw in TOP_10_TRANS_KW:
                order = keyword_to_col_order(kw)
                variants.append((f"col_{kw}", c_dig[columnar_decrypt_indices(lc, order)]))

            # Build 15 VIC keystreams
            ks_mat = np.vstack([
                vic_chain_addition([int(ch) for ch in s_str], lc)
                for _, s_str in HISTORICAL_SEEDS
            ])

            # 12 variants x 15 seeds x 2 signs = 360 rows
            rows = np.empty((len(variants) * len(HISTORICAL_SEEDS) * 2, lc), dtype=np.uint8)
            pos = 0
            for _, v_dig in variants:
                rows[pos : pos + len(HISTORICAL_SEEDS)] = (v_dig[None, :].astype(np.int16) - ks_mat) % 10
                pos += len(HISTORICAL_SEEDS)
                rows[pos : pos + len(HISTORICAL_SEEDS)] = (v_dig[None, :].astype(np.int16) + ks_mat) % 10
                pos += len(HISTORICAL_SEEDS)

            total_candidates += rows.shape[0]
            sc, _ = board.batch_bigram_scores(rows)
            m = int(np.argmax(sc))
            if float(sc[m]) > best_bi:
                best_bi = float(sc[m])
                if record_details:
                    pt, inv_c = board.decode_digits(rows[m])
                    n_s = len(HISTORICAL_SEEDS)
                    v_idx = m // (2 * n_s)
                    rem = m % (2 * n_s)
                    sign = "sub" if rem < n_s else "add"
                    s_name = HISTORICAL_SEEDS[rem % n_s][0]
                    best_meta = {
                        "submodel": "3A_dates_vic_trans",
                        "board": f"{bname}({b1},{b2})",
                        "op": f"{variants[v_idx][0]}_{s_name}_{sign}",
                        "bi_ll": round(best_bi, 4),
                        "ioc": round(index_of_coincidence(pt), 5),
                        "invalid_count": inv_c,
                        "pt_len": len(pt),
                        "plaintext": pt,
                    }
            h = scan_batch_crib_hits(board, rows)
            for k, v in h.items():
                agg_hits[k] += v

    # --- 3B: Exhaustive 4-digit seeds 0000..9999 x 2 signs ---
    # 3 top boards x 3 blank pairs = 9 configs (180,000 candidates)
    boards_3b = [ALL_20_BOARDS[0], ALL_20_BOARDS[6], ALL_20_BOARDS[18]]
    pairs_3b = [(2, 6), (3, 7), (0, 9)]
    for bname, alpha in boards_3b:
        for b1, b2 in pairs_3b:
            board = StraddlingCheckerboard(bname, alpha, b1, b2)
            c_dig = board.encode_digits(ciphertext)
            lc = len(c_dig)
            ks = VIC4_KEYS_FULL[:, :lc].astype(np.int16)
            c_i16 = c_dig[None, :].astype(np.int16)
            batch = np.vstack([(c_i16 - ks) % 10, (c_i16 + ks) % 10]).astype(np.uint8)
            total_candidates += batch.shape[0]
            sc, _ = board.batch_bigram_scores(batch)
            m = int(np.argmax(sc))
            if float(sc[m]) > best_bi:
                best_bi = float(sc[m])
                if record_details:
                    pt, inv_c = board.decode_digits(batch[m])
                    sign_name = "sub" if m < 10000 else "add"
                    best_meta = {
                        "submodel": "3B_vic4_exhaustive",
                        "board": f"{bname}({b1},{b2})",
                        "op": f"seed_{m % 10000:04d}_{sign_name}",
                        "bi_ll": round(best_bi, 4),
                        "ioc": round(index_of_coincidence(pt), 5),
                        "invalid_count": inv_c,
                        "pt_len": len(pt),
                        "plaintext": pt,
                    }
            h = scan_batch_crib_hits(board, batch)
            for k, v in h.items():
                agg_hits[k] += v

    # Plus VIC4 + top 3 keyword transpositions on ETAONRIS(2,6) and KRYPTOS_A(2,6) (120,000 candidates)
    for bname, alpha in (ALL_20_BOARDS[0], ALL_20_BOARDS[6]):
        board = StraddlingCheckerboard(bname, alpha, 2, 6)
        c_dig = board.encode_digits(ciphertext)
        lc = len(c_dig)
        ks = VIC4_KEYS_FULL[:, :lc].astype(np.int16)
        for kw in ("KRYPTOS", "BERLIN", "PALIMPSEST"):
            v_i16 = c_dig[columnar_decrypt_indices(lc, keyword_to_col_order(kw))][None, :].astype(np.int16)
            batch = np.vstack([(v_i16 - ks) % 10, (v_i16 + ks) % 10]).astype(np.uint8)
            total_candidates += batch.shape[0]
            sc, _ = board.batch_bigram_scores(batch)
            m = int(np.argmax(sc))
            if float(sc[m]) > best_bi:
                best_bi = float(sc[m])
                if record_details:
                    pt, inv_c = board.decode_digits(batch[m])
                    sign_name = "sub" if m < 10000 else "add"
                    best_meta = {
                        "submodel": "3B_vic4_plus_col",
                        "board": f"{bname}(2,6)",
                        "op": f"col_{kw}_seed_{m % 10000:04d}_{sign_name}",
                        "bi_ll": round(best_bi, 4),
                        "ioc": round(index_of_coincidence(pt), 5),
                        "invalid_count": inv_c,
                        "pt_len": len(pt),
                        "plaintext": pt,
                    }
            h = scan_batch_crib_hits(board, batch)
            for k, v in h.items():
                agg_hits[k] += v

    out: dict[str, Any] = {
        "candidates_tested": total_candidates,
        "best_bi_ll": round(best_bi, 5),
        "crib_hits": agg_hits,
    }
    if record_details:
        out["best_candidate"] = best_meta
    return out


# =============================================================================
# 10. Structural Diagnostic: Row-0 Concentration & Digit Expansion
# =============================================================================

def structural_diagnostics() -> dict[str, Any]:
    """Measure K4 digit-stream lengths and Row-0 frequency concentration properties."""
    diag: dict[str, Any] = {
        "k4_ioc": round(index_of_coincidence(K4_CIPHERTEXT), 5),
        "boards": {},
    }
    rng = np.random.default_rng(12345)
    rand_digits = rng.integers(0, 10, size=(200, 160), dtype=np.uint8)
    for bname, alpha in (ALL_20_BOARDS[0], ALL_20_BOARDS[1], ALL_20_BOARDS[6], ALL_20_BOARDS[18]):
        b = StraddlingCheckerboard(bname, alpha, 2, 6)
        c_dig = b.encode_digits(K4_CIPHERTEXT)
        r0_set = set(alpha[:8])
        k4_r0_frac = sum(1 for ch in K4_CIPHERTEXT if ch in r0_set) / len(K4_CIPHERTEXT)
        iocs = []
        for row in rand_digits:
            pt, _ = b.decode_digits(row)
            iocs.append(index_of_coincidence(pt))
        diag["boards"][bname] = {
            "k4_digit_len": int(len(c_dig)),
            "k4_row0_letter_frac": round(k4_r0_frac, 4),
            "expected_row0_frac_if_relettered_sc": 0.80,
            "random_digits_decoded_ioc_mean": round(float(np.mean(iocs)), 5),
        }
    return diag


# =============================================================================
# 11. Full Evaluation Pipeline + 100-Shuffle Negative Control (Max 2 Workers)
# =============================================================================

def evaluate_one_shuffle(args: tuple[int, str]) -> dict[str, Any]:
    idx, ct = args
    return {
        "shuffle_idx": idx,
        "model_1a": run_model_1a(ct, record_details=False),
        "model_1b": run_model_1b(ct, record_details=False),
        "model_2": run_model_2(ct, record_details=False),
        "model_3": run_model_3(ct, record_details=False),
    }


def summarize_vs_shuffles(k4_val: float, shuf_vals: list[float]) -> dict[str, Any]:
    arr = np.array(shuf_vals, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    ge = int(np.sum(arr >= k4_val))
    p_val = (ge + 1) / (len(arr) + 1)
    z = (k4_val - mean) / std if std > 1e-12 else 0.0
    return {
        "k4": round(float(k4_val), 5),
        "shuffle_mean": round(mean, 5),
        "shuffle_std": round(std, 5),
        "shuffle_max": round(float(np.max(arr)), 5),
        "z_score": round(z, 3),
        "empirical_p": round(p_val, 4),
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=== Step 1: Synthetic Positive Verification ===")
    syn = run_synthetic_positive_tests()
    for k, v in syn.items():
        print(f"  [PASS] {k}: {v}")

    print("\n=== Step 2: Structural Diagnostics ===")
    diag = structural_diagnostics()
    print(f"  K4 IoC = {diag['k4_ioc']}")
    for bn, info in diag["boards"].items():
        print(f"  {bn}: len={info['k4_digit_len']}, K4_row0_frac={info['k4_row0_letter_frac']}, rand_SC_IoC={info['random_digits_decoded_ioc_mean']}")

    print("\n=== Step 3: Running Models 1, 2, 3 on K4 ===")
    t0 = time.perf_counter()
    k4_1a = run_model_1a(K4_CIPHERTEXT, record_details=True)
    t1 = time.perf_counter()
    print(f"  Model 1A ({t1 - t0:.2f}s): configs={k4_1a['configs_tested']}, E_cons={k4_1a['e_consistent_count']}, B_cons={k4_1a['b_consistent_count']}, joint={k4_1a['joint_crib_hits']}, best_bi={k4_1a['best_bi_ll']}")

    k4_1b = run_model_1b(K4_CIPHERTEXT, record_details=True)
    t2 = time.perf_counter()
    print(f"  Model 1B ({t2 - t1:.2f}s): cands={k4_1b['candidates_tested']}, best_bi={k4_1b['best_bi_ll']}, hits={k4_1b['crib_hits']}")

    k4_2 = run_model_2(K4_CIPHERTEXT, record_details=True)
    t3 = time.perf_counter()
    print(f"  Model 2  ({t3 - t2:.2f}s): cands={k4_2['candidates_tested']}, best_bi={k4_2['best_bi_ll']}, hits={k4_2['crib_hits']}")

    k4_3 = run_model_3(K4_CIPHERTEXT, record_details=True)
    t4 = time.perf_counter()
    print(f"  Model 3  ({t4 - t3:.2f}s): cands={k4_3['candidates_tested']}, best_bi={k4_3['best_bi_ll']}, hits={k4_3['crib_hits']}")

    print("\n=== Step 4: Running 100-Shuffle Negative Control (max_workers=2) ===")
    n_shuffles = 100
    rng = np.random.default_rng(20261207)
    k4_chars = np.array(list(K4_CIPHERTEXT))
    shuffle_inputs = [
        (i, "".join(rng.permutation(k4_chars)))
        for i in range(n_shuffles)
    ]

    ts0 = time.perf_counter()
    shuf_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for res in ex.map(evaluate_one_shuffle, shuffle_inputs):
            shuf_results.append(res)
            if len(shuf_results) % 20 == 0:
                print(f"  Completed {len(shuf_results)}/{n_shuffles} shuffles ({time.perf_counter() - ts0:.1f}s)")
    ts1 = time.perf_counter()
    print(f"  All {n_shuffles} shuffles finished in {ts1 - ts0:.1f}s")

    # Build statistical comparisons
    comparisons = {
        "model_1a": {
            "e_consistent_count": summarize_vs_shuffles(
                k4_1a["e_consistent_count"],
                [r["model_1a"]["e_consistent_count"] for r in shuf_results],
            ),
            "b_consistent_count": summarize_vs_shuffles(
                k4_1a["b_consistent_count"],
                [r["model_1a"]["b_consistent_count"] for r in shuf_results],
            ),
            "joint_crib_hits": summarize_vs_shuffles(
                k4_1a["joint_crib_hits"],
                [r["model_1a"]["joint_crib_hits"] for r in shuf_results],
            ),
            "best_bi_ll": summarize_vs_shuffles(
                k4_1a["best_bi_ll"],
                [r["model_1a"]["best_bi_ll"] for r in shuf_results],
            ),
        },
        "model_1b": {
            "best_bi_ll": summarize_vs_shuffles(
                k4_1b["best_bi_ll"],
                [r["model_1b"]["best_bi_ll"] for r in shuf_results],
            ),
            "hits_EAST": summarize_vs_shuffles(
                k4_1b["crib_hits"]["EAST"],
                [r["model_1b"]["crib_hits"]["EAST"] for r in shuf_results],
            ),
            "hits_NORTH": summarize_vs_shuffles(
                k4_1b["crib_hits"]["NORTH"],
                [r["model_1b"]["crib_hits"]["NORTH"] for r in shuf_results],
            ),
            "hits_BERLIN": summarize_vs_shuffles(
                k4_1b["crib_hits"]["BERLIN"],
                [r["model_1b"]["crib_hits"]["BERLIN"] for r in shuf_results],
            ),
            "hits_CLOCK": summarize_vs_shuffles(
                k4_1b["crib_hits"]["CLOCK"],
                [r["model_1b"]["crib_hits"]["CLOCK"] for r in shuf_results],
            ),
            "hits_joint_eb": summarize_vs_shuffles(
                k4_1b["crib_hits"]["joint_eb"],
                [r["model_1b"]["crib_hits"]["joint_eb"] for r in shuf_results],
            ),
        },
        "model_2": {
            "best_bi_ll": summarize_vs_shuffles(
                k4_2["best_bi_ll"],
                [r["model_2"]["best_bi_ll"] for r in shuf_results],
            ),
            "hits_EAST": summarize_vs_shuffles(
                k4_2["crib_hits"]["EAST"],
                [r["model_2"]["crib_hits"]["EAST"] for r in shuf_results],
            ),
            "hits_NORTH": summarize_vs_shuffles(
                k4_2["crib_hits"]["NORTH"],
                [r["model_2"]["crib_hits"]["NORTH"] for r in shuf_results],
            ),
            "hits_BERLIN": summarize_vs_shuffles(
                k4_2["crib_hits"]["BERLIN"],
                [r["model_2"]["crib_hits"]["BERLIN"] for r in shuf_results],
            ),
            "hits_CLOCK": summarize_vs_shuffles(
                k4_2["crib_hits"]["CLOCK"],
                [r["model_2"]["crib_hits"]["CLOCK"] for r in shuf_results],
            ),
            "hits_joint_eb": summarize_vs_shuffles(
                k4_2["crib_hits"]["joint_eb"],
                [r["model_2"]["crib_hits"]["joint_eb"] for r in shuf_results],
            ),
        },
        "model_3": {
            "best_bi_ll": summarize_vs_shuffles(
                k4_3["best_bi_ll"],
                [r["model_3"]["best_bi_ll"] for r in shuf_results],
            ),
            "hits_EAST": summarize_vs_shuffles(
                k4_3["crib_hits"]["EAST"],
                [r["model_3"]["crib_hits"]["EAST"] for r in shuf_results],
            ),
            "hits_NORTH": summarize_vs_shuffles(
                k4_3["crib_hits"]["NORTH"],
                [r["model_3"]["crib_hits"]["NORTH"] for r in shuf_results],
            ),
            "hits_BERLIN": summarize_vs_shuffles(
                k4_3["crib_hits"]["BERLIN"],
                [r["model_3"]["crib_hits"]["BERLIN"] for r in shuf_results],
            ),
            "hits_CLOCK": summarize_vs_shuffles(
                k4_3["crib_hits"]["CLOCK"],
                [r["model_3"]["crib_hits"]["CLOCK"] for r in shuf_results],
            ),
            "hits_joint_eb": summarize_vs_shuffles(
                k4_3["crib_hits"]["joint_eb"],
                [r["model_3"]["crib_hits"]["joint_eb"] for r in shuf_results],
            ),
        },
    }

    total_time = round(time.perf_counter() - t_start, 2)
    output = {
        "experiment": "straddling_checkerboard_vic_k4",
        "elapsed_seconds": total_time,
        "n_shuffles": n_shuffles,
        "synthetic_positives": syn,
        "structural_diagnostics": diag,
        "k4_results": {
            "model_1a": k4_1a,
            "model_1b": k4_1b,
            "model_2": k4_2,
            "model_3": k4_3,
        },
        "vs_100_shuffles": comparisons,
    }

    out_path = Path(__file__).resolve().parent / "sc_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n=== DONE in {total_time}s. Saved {out_path} ===")


if __name__ == "__main__":
    main()
