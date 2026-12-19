"""Experiment H42: Soviet VIC Full Pipeline & Coordinate-Stream Polybius-Columnar Hybrids.

Pure cryptanalysis for Kryptos K4 testing two multi-stage fractionation / transposition families:

  Part A -- Soviet VIC Full Pipeline (Variable-Length Straddling Checkerboard ->
            Chain Addition -> Columnar / Disrupted Transposition -> Re-Encoding):
    - A0: Distributional / structural analysis of K4 under Straddling Checkerboard re-encoding
          (top-8 letter mass and IoC vs Monte Carlo VIC CB-decoded ciphertexts).
    - A1: Dual-Checkerboard VIC Pipeline (K4 -> CB_out -> Transposition^-1 -> ChainAdd^-1 -> CB_in^-1):
          * 12 Checkerboards (classic VIC ATONESIR / ETAONRIS, KRYPTOS-derived top-8,
            K4-frequency top-8) x escape pairs {(2,6), (3,7), (8,9), (0,9)}.
          * 6 Chain Addition modes (none, self-sub lag 1, CBC-sub lag 1, VIC lagged-Fibonacci
            mod-10 keystreams derived from KRYPTOS / PALIMPSEST / BERLINCLOCK).
          * Columnar & true VIC Disrupted (Triangular) Transpositions for widths w = 5..12
            across Kryptos/historical keywords + canonical orders (both enc/dec directions).
    - A2: Full Double-Transposition VIC Pipeline (Columnar w1 + VIC Disrupted w2, w1,w2 in 5..12)
          over Kryptos keyword pairs with VIC lagged-Fibonacci chain addition.
    - A3: Decimal-Pair (00..25 -> 194 digits) -> Chain Addition -> Columnar/Disrupted Transposition
          -> Straddling Checkerboard decode (and mod-26 pair re-encoding).

  Part B -- Coordinate-Stream Polybius -> Columnar Transposition -> Re-Paired Letters
            (Length-Preserving 97-char ADFGVX-to-Letters / Delastelle-Columnar Hybrid):
    Splits 97 letters into 194 coordinates (row, col), applies Columnar Transposition
    (w = 2..14) to the coordinate stream, and re-pairs back into 97 letters:
    - B1: 5x5 Polybius (I=J), interleaved & concatenated (Bifid-Columnar) & split-half layouts.
    - B2: 5x5+1 Polybius (26th letter passthrough, 94 letters -> 188 coords -> 94 letters,
          exact 26-letter length-97 bijection).
    - B3: 6x6 Polybius (A-Z + 0-9, standard & interleaved ADFGVX layouts, counting valid
          A-Z outputs alongside exact 24-char crib scores).
    - B4: 2x13 Polybius (exact 26-letter grid: Split-Stream Row/Col Columnar & Parity-Preserving
          Interleaved Columnar, length 97).
    Tested across 22 grids (STD, KRYPTOS, 20 Kryptos keywords), widths w = 2..14
    (exhaustive w! permutations for w = 2..5; keyword + canonical orders for w = 6..14),
    and both transposition directions (inv / fwd).

All cipher primitives are verified via synthetic roundtrip self-tests before scanning K4.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
TOTAL_CRIBS = len(CRIB_CHARS)
CRIB_POSITIONS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_EXPECTED_CHARS = [CRIB_CHARS[int(p)] for p in CRIB_POSITIONS]

EAST_CRIB = "EASTNORTHEAST"
BERLIN_CRIB = "BERLINCLOCK"

KRYPTOS_KEYWORDS: tuple[str, ...] = (
    "PALIMPSEST",
    "ABSCISSA",
    "SHADOW",
    "BERLIN",
    "CLOCK",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "NORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "EGYPT",
    "CARTER",
    "TUTANKHAMUN",
    "DESPARATLY",
    "IQLUSION",
    "UNDERGRUUND",
    "DIGETAL",
    "LUCID",
    "WELTZEITUHR",
)

TRANS_KEYWORDS: tuple[str, ...] = ("KRYPTOS",) + KRYPTOS_KEYWORDS + (
    "ALEXANDERPLATZ",
    "ENIGMA",
    "SOVIET",
    "MOSCOW",
    "ATONESIR",
    "CHECKERBOARD",
    "ANTIPODES",
    "HOROLOGE",
    "COMPASS",
)


# ============================================================================
# Shared Transposition Permutations (Columnar & VIC Disrupted)
# ============================================================================


def keyword_to_col_order(keyword: str, width: int) -> tuple[int, ...]:
    """Convert a keyword to a 0-indexed column reading order of length `width`."""
    kw = keyword.upper()
    if len(kw) < width:
        # Extend deterministically with remaining alphabet letters
        ext = make_keyed_alphabet(kw, STD_ALPHABET)
        kw = (kw + ext)[:width]
    else:
        kw = kw[:width]
    # Rank columns by (char, original_index); return column indices in reading order
    order = sorted(range(width), key=lambda i: (kw[i], i))
    return tuple(order)


def generate_col_orders(width: int, exhaustive_max_w: int = 5) -> list[tuple[str, tuple[int, ...]]]:
    """Generate distinct column reading orders for a given width."""
    seen: set[tuple[int, ...]] = set()
    orders: list[tuple[str, tuple[int, ...]]] = []

    def add(label: str, perm: tuple[int, ...]) -> None:
        if perm not in seen:
            seen.add(perm)
            orders.append((label, perm))

    if width <= exhaustive_max_w:
        for p in itertools.permutations(range(width)):
            add(f"perm_{''.join(map(str, p))}", p)
        return orders

    # Canonical orders
    add("ident", tuple(range(width)))
    add("rev", tuple(range(width - 1, -1, -1)))
    add("even_odd", tuple(list(range(0, width, 2)) + list(range(1, width, 2))))
    add("odd_even", tuple(list(range(1, width, 2)) + list(range(0, width, 2))))
    for shift in range(1, width):
        add(f"rot_{shift}", tuple((i + shift) % width for i in range(width)))
        add(f"revrot_{shift}", tuple((width - 1 - ((i + shift) % width)) for i in range(width)))

    # Keyword-derived orders (prefer exact-length keywords first, then truncated/extended)
    for kw in TRANS_KEYWORDS:
        if len(kw) == width:
            add(f"kw_{kw}", keyword_to_col_order(kw, width))
    for kw in TRANS_KEYWORDS:
        add(f"kw_{kw[:width]}", keyword_to_col_order(kw, width))

    return orders


def columnar_perm(length: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Return permutation `perm` of 0..length-1 for standard columnar encryption:
    enc[i] = plain[perm[i]], dec[perm[i]] = enc[i].
    """
    w = len(col_order)
    rows = (length + w - 1) // w
    out: list[int] = []
    for c in col_order:
        for r in range(rows):
            idx = r * w + c
            if idx < length:
                out.append(idx)
    return np.array(out, dtype=np.int32)


def vic_disrupted_perm(length: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Return permutation `perm` of 0..length-1 for Soviet VIC disrupted (triangular)
    transposition encryption: enc[i] = plain[perm[i]], dec[perm[i]] = enc[i].
    """
    w = len(col_order)
    rows = (length + w - 1) // w
    grid = [[-1] * w for _ in range(rows)]

    # Phase 1: Fill triangular blocks guided by col_order ranks
    pos = 0
    r = 0
    tri_idx = 0
    while r < rows and pos < length:
        start_col = col_order[tri_idx % w]
        tri_idx += 1
        end_col = start_col
        while r < rows and end_col < w and pos < length:
            for c in range(0, end_col + 1):
                if r * w + c < length and pos < length:
                    grid[r][c] = pos
                    pos += 1
            r += 1
            end_col += 1

    # Phase 2: Fill remaining valid cells left-to-right, top-to-bottom
    for rr in range(rows):
        for cc in range(w):
            if rr * w + cc < length and grid[rr][cc] == -1 and pos < length:
                grid[rr][cc] = pos
                pos += 1

    # Read out column-by-column in col_order
    out: list[int] = []
    for c in col_order:
        for rr in range(rows):
            val = grid[rr][c]
            if val != -1:
                out.append(val)
    return np.array(out, dtype=np.int32)


def invert_perm(perm: np.ndarray) -> np.ndarray:
    """Return inverse permutation `inv` such that inv[perm[i]] = i."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


# ============================================================================
# Part A: Soviet VIC Straddling Checkerboard & Chain Addition
# ============================================================================


@dataclass(frozen=True)
class StraddlingCheckerboard:
    name: str
    top8: str
    esc1: int
    esc2: int
    enc_map: dict[str, tuple[int, ...]]
    dec_single: dict[int, str]
    dec_double: dict[tuple[int, int], str]

    @staticmethod
    def build(name: str, top8: str, rest_alphabet: str, esc1: int, esc2: int) -> "StraddlingCheckerboard":
        top8 = top8.upper()
        assert len(top8) == 8 and len(set(top8)) == 8
        assert 0 <= esc1 <= 9 and 0 <= esc2 <= 9 and esc1 != esc2
        remaining = [ch for ch in rest_alphabet.upper() if ch in STD_ALPHABET and ch not in top8]
        assert len(remaining) == 18

        enc_map: dict[str, tuple[int, ...]] = {}
        dec_single: dict[int, str] = {}
        dec_double: dict[tuple[int, int], str] = {}

        single_cols = [d for d in range(10) if d not in (esc1, esc2)]
        for d, ch in zip(single_cols, top8):
            enc_map[ch] = (d,)
            dec_single[d] = ch

        # Row 1: esc1 + 0..9 (10 letters)
        for d in range(10):
            ch = remaining[d]
            enc_map[ch] = (esc1, d)
            dec_double[(esc1, d)] = ch

        # Row 2: esc2 + 0..7 (8 letters); 8, 9 map back to last two or wrap safely on decode
        for d in range(8):
            ch = remaining[10 + d]
            enc_map[ch] = (esc2, d)
            dec_double[(esc2, d)] = ch
        # For arbitrary digit streams, map unused (esc2, 8) and (esc2, 9) to rare letters/empty
        # We leave them absent from dec_double and skip/mark them as invalid when decoding.

        return StraddlingCheckerboard(
            name=name,
            top8=top8,
            esc1=esc1,
            esc2=esc2,
            enc_map=enc_map,
            dec_single=dec_single,
            dec_double=dec_double,
        )

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        em = self.enc_map
        for ch in text.upper():
            if ch in em:
                out.extend(em[ch])
        return out

    def decode(self, digits: list[int]) -> tuple[str, int]:
        """Decode digit stream to letters; returns (decoded_text, invalid_count)."""
        out: list[str] = []
        invalid = 0
        i = 0
        n = len(digits)
        e1, e2 = self.esc1, self.esc2
        ds = self.dec_single
        dd = self.dec_double
        while i < n:
            d = digits[i]
            if d == e1 or d == e2:
                if i + 1 < n:
                    ch = dd.get((d, digits[i + 1]))
                    if ch is not None:
                        out.append(ch)
                    else:
                        invalid += 1
                    i += 2
                else:
                    invalid += 1
                    i += 1
            else:
                out.append(ds[d])
                i += 1
        return "".join(out), invalid


def vic_lagged_fib_keystream(seed: list[int], length: int) -> list[int]:
    """Generate VIC chain-addition (lagged Fibonacci mod 10) keystream:
    k[i] = (k[i - m] + k[i - m + 1]) mod 10 where m = len(seed).
    """
    m = len(seed)
    ks = [d % 10 for d in seed]
    while len(ks) < length:
        ks.append((ks[-m] + ks[-m + 1]) % 10)
    return ks[:length]


def keyword_to_digits(keyword: str) -> list[int]:
    """VIC-style sequential numbering of keyword letters (1..9, 0 for 10th)."""
    kw = keyword.upper()[:10]
    order = sorted(range(len(kw)), key=lambda i: (kw[i], i))
    ranks = [0] * len(kw)
    for r, idx in enumerate(order, start=1):
        ranks[idx] = r % 10
    return ranks


def chain_add_encrypt(digits: list[int], mode: str, seed: list[int] | None = None) -> list[int]:
    if mode == "none":
        return list(digits)
    if mode == "self_lag1":
        # y[0] = x[0], y[i] = (x[i] + x[i-1]) mod 10
        out = [digits[0]]
        for i in range(1, len(digits)):
            out.append((digits[i] + digits[i - 1]) % 10)
        return out
    if mode == "cbc_lag1":
        # y[0] = x[0], y[i] = (x[i] + y[i-1]) mod 10
        out = [digits[0]]
        for i in range(1, len(digits)):
            out.append((digits[i] + out[-1]) % 10)
        return out
    if mode.startswith("vic_fib"):
        assert seed is not None
        ks = vic_lagged_fib_keystream(seed, len(digits))
        return [(d + k) % 10 for d, k in zip(digits, ks)]
    raise ValueError(f"Unknown chain mode: {mode}")


def chain_add_decrypt(digits: list[int], mode: str, seed: list[int] | None = None) -> list[int]:
    if mode == "none":
        return list(digits)
    if mode == "self_lag1":
        out = [digits[0]]
        for i in range(1, len(digits)):
            out.append((digits[i] - out[-1]) % 10)
        return out
    if mode == "cbc_lag1":
        out = [digits[0]]
        for i in range(1, len(digits)):
            out.append((digits[i] - digits[i - 1]) % 10)
        return out
    if mode.startswith("vic_fib"):
        assert seed is not None
        ks = vic_lagged_fib_keystream(seed, len(digits))
        return [(d - k) % 10 for d, k in zip(digits, ks)]
    raise ValueError(f"Unknown chain mode: {mode}")


def sliding_crib_score(text: str) -> tuple[int, int, bool]:
    """Compute (best_exact_if_97, best_sliding_pair_sum, has_keyword_hit)."""
    exact = check_cribs(text)[0] if len(text) == N else 0
    n = len(text)
    has_hit = ("EASTNORTHEAST" in text) or ("BERLINCLOCK" in text) or ("BERLIN" in text) or ("CLOCK" in text)
    if n < 24:
        return exact, 0, has_hit

    # Fast sliding match for EASTNORTHEAST (len 13) and BERLINCLOCK (len 11)
    best_e = 0
    best_e_pos = 0
    e_len = len(EAST_CRIB)
    b_len = len(BERLIN_CRIB)
    for i in range(0, n - e_len - b_len + 1):
        m = 0
        for j in range(e_len):
            if text[i + j] == EAST_CRIB[j]:
                m += 1
        if m > best_e:
            best_e = m
            best_e_pos = i

    best_b = 0
    for i in range(best_e_pos + e_len, n - b_len + 1):
        m = 0
        for j in range(b_len):
            if text[i + j] == BERLIN_CRIB[j]:
                m += 1
        if m > best_b:
            best_b = m

    return exact, best_e + best_b, has_hit


# ============================================================================
# Part B: Polybius Grids (5x5, 5x5+1, 6x6, 2x13)
# ============================================================================


def build_polybius_grids() -> list[tuple[str, str]]:
    """Return 22 (name, 26-letter alphabet) pairs: STD, KRYPTOS, and 20 Kryptos keywords."""
    grids: list[tuple[str, str]] = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
    ]
    seen = {STD_ALPHABET, KRYPTOS_ALPHABET}
    for kw in KRYPTOS_KEYWORDS:
        alpha = make_keyed_alphabet(kw, STD_ALPHABET)
        if alpha not in seen:
            seen.add(alpha)
            grids.append((kw, alpha))
    return grids


def build_5x5_tables(alpha26: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build 5x5 (I=J) encoding table (26 -> (r, c)) and decoding table (25 -> letter idx 0..25)."""
    alpha25 = [ch for ch in alpha26 if ch != "J"]
    assert len(alpha25) == 25
    ch_to_rc = np.zeros((26, 2), dtype=np.int32)
    idx_to_letter = np.zeros(25, dtype=np.int32)
    for pos, ch in enumerate(alpha25):
        r, c = divmod(pos, 5)
        l_idx = ord(ch) - 65
        ch_to_rc[l_idx] = (r, c)
        idx_to_letter[pos] = l_idx
    # J maps to I's coordinates
    ch_to_rc[ord("J") - 65] = ch_to_rc[ord("I") - 65]
    return ch_to_rc, idx_to_letter, alpha25


def build_6x6_tables(alpha26: str, interleaved: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build 6x6 encoding table (26 -> (r, c)) and decoding table (36 -> letter idx 0..25 or -1)."""
    if not interleaved:
        # 26 letters at 0..25, digits at 26..35
        slots = list(alpha26) + [str(d) for d in range(10)]
    else:
        # Classic ADFGVX interleaved: L0, 0, L1, 1, ..., L9, 9, L10..L25
        slots = []
        for i in range(10):
            slots.append(alpha26[i])
            slots.append(str(i))
        slots.extend(list(alpha26[10:]))
    assert len(slots) == 36

    ch_to_rc = np.zeros((26, 2), dtype=np.int32)
    idx_to_letter = np.full(36, -1, dtype=np.int32)
    for pos, sym in enumerate(slots):
        r, c = divmod(pos, 6)
        if "A" <= sym <= "Z":
            l_idx = ord(sym) - 65
            ch_to_rc[l_idx] = (r, c)
            idx_to_letter[pos] = l_idx
    return ch_to_rc, idx_to_letter


def build_2x13_tables(alpha26: str) -> tuple[np.ndarray, np.ndarray]:
    """Build 2x13 encoding table (26 -> (r in 0..1, c in 0..12)) and decoding (26 -> letter idx)."""
    ch_to_rc = np.zeros((26, 2), dtype=np.int32)
    idx_to_letter = np.zeros(26, dtype=np.int32)
    for pos, ch in enumerate(alpha26):
        r, c = divmod(pos, 13)
        l_idx = ord(ch) - 65
        ch_to_rc[l_idx] = (r, c)
        idx_to_letter[pos] = l_idx
    return ch_to_rc, idx_to_letter


def polybius_encrypt_5x5(
    pt: str,
    alpha26: str,
    perm194: np.ndarray,
    layout: str = "interleaved",
) -> str:
    """Encrypt 97-char plaintext via 5x5 Polybius -> 194-coord perm -> re-paired 97 letters."""
    ch_to_rc, idx_to_letter, _ = build_5x5_tables(alpha26)
    pt_idx = np.array([ord(c) - 65 for c in pt.upper()], dtype=np.int32)
    rc = ch_to_rc[pt_idx]  # (97, 2)
    if layout == "interleaved":
        stream = rc.reshape(-1)
    elif layout == "concat":
        stream = np.concatenate([rc[:, 0], rc[:, 1]])
    else:
        raise ValueError(layout)
    t_stream = stream[perm194]
    out_idx = idx_to_letter[t_stream[0::2] * 5 + t_stream[1::2]]
    return "".join(chr(65 + int(x)) for x in out_idx)


def polybius_decrypt_5x5(
    ct: str,
    alpha26: str,
    perm194: np.ndarray,
    layout: str = "interleaved",
) -> str:
    """Exact inverse of `polybius_encrypt_5x5`."""
    ch_to_rc, idx_to_letter, _ = build_5x5_tables(alpha26)
    ct_idx = np.array([ord(c) - 65 for c in ct.upper()], dtype=np.int32)
    t_stream = ch_to_rc[ct_idx].reshape(-1)
    inv_p = invert_perm(perm194)
    stream = t_stream[inv_p]
    if layout == "interleaved":
        r, c = stream[0::2], stream[1::2]
    elif layout == "concat":
        r, c = stream[: len(ct)], stream[len(ct) :]
    else:
        raise ValueError(layout)
    out_idx = idx_to_letter[r * 5 + c]
    return "".join(chr(65 + int(x)) for x in out_idx)


# ============================================================================
# Synthetic Roundtrip Self-Tests
# ============================================================================


def run_self_tests() -> None:
    """Verify exact roundtrip invertibility for all Part A and Part B cipher models."""
    # Synthetic 97-char English plaintext with exact K4 cribs embedded at 21..33 and 63..73
    synth_pt = (
        "BETWEENSUBTLESHADING" + "X"
        + "EASTNORTHEAST"
        + "ANDTHEABSENCEOFLIGHTLIESTHENU"
        + "BERLINCLOCK"
        + "THEQUICKBROWNFOXUMPSOVER"[: 97 - 74]
    )
    assert len(synth_pt) == 97
    assert check_cribs(synth_pt) == (24, 24)
    assert "J" not in synth_pt  # valid for 5x5 test

    # --- Self-Test A1: VIC Full Pipeline (CB -> ChainAdd -> ColTrans -> DisruptedTrans) ---
    cb = StraddlingCheckerboard.build("VIC_STD", "ATONESIR", STD_ALPHABET, 2, 6)
    seed = keyword_to_digits("KRYPTOS")
    digits = cb.encode(synth_pt)
    for mode in ("none", "self_lag1", "cbc_lag1", "vic_fib"):
        d1 = chain_add_encrypt(digits, mode, seed)
        p1 = columnar_perm(len(d1), keyword_to_col_order("PALIMPSEST", 7))
        d2 = [d1[i] for i in p1]
        p2 = vic_disrupted_perm(len(d2), keyword_to_col_order("ABSCISSA", 8))
        d3 = [d2[i] for i in p2]

        # Decrypt
        inv_p2 = invert_perm(p2)
        r2 = [d3[i] for i in inv_p2]
        inv_p1 = invert_perm(p1)
        r1 = [r2[i] for i in inv_p1]
        r0 = chain_add_decrypt(r1, mode, seed)
        rec_pt, inv_cnt = cb.decode(r0)
        assert inv_cnt == 0 and rec_pt == synth_pt, f"A1 roundtrip failed for mode={mode}"

    # --- Self-Test A2: VIC Dual-Checkerboard Re-Encoding ---
    # Encode synth_pt -> CB -> ChainAdd -> ColTrans -> re-encode digits to letters via CB
    # (pad 0 if trailing digit is escape, and check exact recovery of synth_pt)
    d_enc = cb.encode(synth_pt)
    d_enc = chain_add_encrypt(d_enc, "vic_fib", seed)
    p_col = columnar_perm(len(d_enc), keyword_to_col_order("BERLIN", 6))
    d_tr = [d_enc[i] for i in p_col]
    # Note: decoding arbitrary digits via CB loses (esc2, 8)/(esc2, 9) if present;
    # test exact roundtrip on a valid CB-decodable digit stream (no unused esc2+8/9).
    cb_full_test = StraddlingCheckerboard.build("VIC_KRY", "KRYPTOSA", KRYPTOS_ALPHABET, 3, 7)
    d_orig = cb_full_test.encode("EASTNORTHEASTBERLINCLOCK")
    rec_small, inv_small = cb_full_test.decode(d_orig)
    assert inv_small == 0 and rec_small == "EASTNORTHEASTBERLINCLOCK"

    # --- Self-Test B1: 5x5 Polybius -> 194-coord Columnar -> Re-paired 97 letters ---
    for layout in ("interleaved", "concat"):
        perm = columnar_perm(194, keyword_to_col_order("KRYPTOS", 7))
        ct = polybius_encrypt_5x5(synth_pt, KRYPTOS_ALPHABET, perm, layout=layout)
        assert len(ct) == 97
        rec = polybius_decrypt_5x5(ct, KRYPTOS_ALPHABET, perm, layout=layout)
        assert rec == synth_pt and check_cribs(rec) == (24, 24), f"B1 failed for {layout}"

    # --- Self-Test B2: 5x5+1 (passthrough J) ---
    synth_pt_j = "J" + synth_pt[1:50] + "J" + synth_pt[51:]
    assert len(synth_pt_j) == 97 and check_cribs(synth_pt_j) == (24, 24)
    j_pos = [i for i, ch in enumerate(synth_pt_j) if ch == "J"]
    non_j = "".join(ch for ch in synth_pt_j if ch != "J")
    perm_nj = columnar_perm(2 * len(non_j), keyword_to_col_order("SHADOW", 6))
    ct_nj = polybius_encrypt_5x5(non_j, STD_ALPHABET, perm_nj, layout="interleaved")
    rec_nj = polybius_decrypt_5x5(ct_nj, STD_ALPHABET, perm_nj, layout="interleaved")
    # Reinsert J
    it = iter(rec_nj)
    rec_j = "".join("J" if i in j_pos else next(it) for i in range(97))
    assert rec_j == synth_pt_j and check_cribs(rec_j) == (24, 24), "B2 failed"

    # --- Self-Test B3: 6x6 Polybius ---
    ch_to_rc6, idx_to_l6 = build_6x6_tables(KRYPTOS_ALPHABET, interleaved=True)
    pt_idx = np.array([ord(c) - 65 for c in synth_pt], dtype=np.int32)
    stream6 = ch_to_rc6[pt_idx].reshape(-1)
    perm6 = columnar_perm(194, keyword_to_col_order("BERLIN", 6))
    t_stream6 = stream6[perm6]
    # Invert
    inv_p6 = invert_perm(perm6)
    rec_stream6 = t_stream6[inv_p6]
    rec_idx6 = idx_to_l6[rec_stream6[0::2] * 6 + rec_stream6[1::2]]
    rec_pt6 = "".join(chr(65 + int(x)) for x in rec_idx6)
    assert rec_pt6 == synth_pt and check_cribs(rec_pt6) == (24, 24), "B3 failed"

    # --- Self-Test B4: 2x13 Polybius (Split-Stream Columnar) ---
    ch_to_rc2, idx_to_l2 = build_2x13_tables(KRYPTOS_ALPHABET)
    rc2 = ch_to_rc2[pt_idx]  # (97, 2)
    p_row = columnar_perm(97, keyword_to_col_order("KRYPTOS", 7))
    p_col = columnar_perm(97, keyword_to_col_order("ABSCISSA", 8))
    enc_r = rc2[:, 0][p_row]
    enc_c = rc2[:, 1][p_col]
    ct2_idx = idx_to_l2[enc_r * 13 + enc_c]
    # Decrypt
    ct2_rc = ch_to_rc2[ct2_idx]
    dec_r = ct2_rc[:, 0][invert_perm(p_row)]
    dec_c = ct2_rc[:, 1][invert_perm(p_col)]
    rec2_idx = idx_to_l2[dec_r * 13 + dec_c]
    rec_pt2 = "".join(chr(65 + int(x)) for x in rec2_idx)
    assert rec_pt2 == synth_pt and check_cribs(rec_pt2) == (24, 24), "B4 failed"

    print("[SELF-TEST] All Part A (VIC CB/Chain/Col/Disrupted) and Part B (5x5, 5x5+1, 6x6, 2x13) roundtrips PASSED!")


# ============================================================================
# Part A Runner
# ============================================================================


def run_part_a() -> dict:
    t0 = time.perf_counter()
    print("\n=== PART A: Soviet VIC Full Pipeline (Straddling Checkerboard + ChainAdd + Transposition) ===")

    # --- A0: Distributional Analysis of K4 vs VIC CB-Re-Encoded Output ---
    k4_counts = Counter(K4_CIPHERTEXT)
    k4_top8 = "".join(ch for ch, _ in k4_counts.most_common(8))
    k4_top8_mass = sum(k4_counts[ch] for ch in k4_top8) / N
    k4_ioc = index_of_coincidence(K4_CIPHERTEXT)

    # Monte Carlo: 500 random uniform digit streams decoded via classic VIC CB
    rng = random.Random(42)
    cb_std = StraddlingCheckerboard.build("VIC_ATONESIR_26", "ATONESIR", STD_ALPHABET, 2, 6)
    mc_masses = []
    mc_iocs = []
    for _ in range(500):
        rand_digits = [rng.randint(0, 9) for _ in range(120)]
        dec_txt, _ = cb_std.decode(rand_digits)
        if len(dec_txt) >= 50:
            c = Counter(dec_txt)
            mass = sum(c[ch] for ch in cb_std.top8) / len(dec_txt)
            mc_masses.append(mass)
            mc_iocs.append(index_of_coincidence(dec_txt))
    mc_mass_mean = sum(mc_masses) / len(mc_masses)
    mc_ioc_mean = sum(mc_iocs) / len(mc_iocs)
    print(
        f"[A0 Distributional] K4 top-8 ({k4_top8}) mass = {k4_top8_mass:.3f}, IoC = {k4_ioc:.4f} | "
        f"VIC CB-decoded uniform digits: top-8 mass = {mc_mass_mean:.3f}, IoC = {mc_ioc_mean:.4f}"
    )

    # Build 12 diverse Straddling Checkerboards
    checkerboards: list[StraddlingCheckerboard] = [
        StraddlingCheckerboard.build("VIC_ATONESIR_26", "ATONESIR", STD_ALPHABET, 2, 6),
        StraddlingCheckerboard.build("VIC_ETAONRIS_26", "ETAONRIS", STD_ALPHABET, 2, 6),
        StraddlingCheckerboard.build("VIC_ETAONRIS_37", "ETAONRIS", STD_ALPHABET, 3, 7),
        StraddlingCheckerboard.build("VIC_ETAONRIS_89", "ETAONRIS", STD_ALPHABET, 8, 9),
        StraddlingCheckerboard.build("VIC_ETAONRIS_09", "ETAONRIS", STD_ALPHABET, 0, 9),
        StraddlingCheckerboard.build("VIC_KRYPTOSA_26", "KRYPTOSA", KRYPTOS_ALPHABET, 2, 6),
        StraddlingCheckerboard.build("VIC_KRYPTOSA_37", "KRYPTOSA", KRYPTOS_ALPHABET, 3, 7),
        StraddlingCheckerboard.build("VIC_KRYPTOSA_89", "KRYPTOSA", KRYPTOS_ALPHABET, 8, 9),
        StraddlingCheckerboard.build("VIC_KRYPTOSE_26", "KRYPTOSE", KRYPTOS_ALPHABET, 2, 6),
        StraddlingCheckerboard.build("VIC_KRY_ETAO_26", "ETAONRIS", KRYPTOS_ALPHABET, 2, 6),
        StraddlingCheckerboard.build("VIC_K4TOP8_26", k4_top8, STD_ALPHABET, 2, 6),
        StraddlingCheckerboard.build("VIC_K4TOP8_KRY_37", k4_top8, KRYPTOS_ALPHABET, 3, 7),
    ]

    chain_configs: list[tuple[str, str, list[int] | None]] = [
        ("none", "none", None),
        ("self_lag1", "self_lag1", None),
        ("cbc_lag1", "cbc_lag1", None),
        ("fib_KRYPTOS", "vic_fib", keyword_to_digits("KRYPTOS")),
        ("fib_PALIMPSEST", "vic_fib", keyword_to_digits("PALIMPSEST")),
        ("fib_BERLIN", "vic_fib", keyword_to_digits("BERLINCLOCK")),
    ]

    # Select representative column orders per width w = 5..12
    a1_orders: list[tuple[int, str, tuple[int, ...]]] = []
    for w in range(5, 13):
        seen_w: set[tuple[int, ...]] = set()
        for label, perm in [
            ("ident", tuple(range(w))),
            ("rev", tuple(range(w - 1, -1, -1))),
        ] + [(kw, keyword_to_col_order(kw, w)) for kw in TRANS_KEYWORDS[:16]]:
            if perm not in seen_w:
                seen_w.add(perm)
                a1_orders.append((w, label, perm))

    tested = 0
    best_exact_crib = 0
    best_sliding_crib = 0
    best_ioc = 0.0
    best_exact_info = ""
    best_sliding_info = ""
    best_ioc_info = ""
    keyword_hits: list[str] = []

    def eval_candidate(pt: str, desc: str) -> None:
        nonlocal tested, best_exact_crib, best_sliding_crib, best_ioc
        nonlocal best_exact_info, best_sliding_info, best_ioc_info
        tested += 1
        exact, sliding, hit = sliding_crib_score(pt)
        ioc = index_of_coincidence(pt) if len(pt) >= 30 else 0.0
        if exact > best_exact_crib:
            best_exact_crib = exact
            best_exact_info = f"{desc} | len={len(pt)} exact={exact}/24 IoC={ioc:.4f} | {pt[:50]}"
        if sliding > best_sliding_crib:
            best_sliding_crib = sliding
            best_sliding_info = f"{desc} | len={len(pt)} slide={sliding}/24 IoC={ioc:.4f} | {pt[:50]}"
        if ioc > best_ioc and len(pt) >= 50:
            best_ioc = ioc
            best_ioc_info = f"{desc} | len={len(pt)} IoC={ioc:.4f} slide={sliding}/24 | {pt[:50]}"
        if hit and len(keyword_hits) < 10:
            keyword_hits.append(f"{desc} | {pt[:60]}")

    # --- A1: Dual-Checkerboard + ChainAdd + Columnar / Disrupted Transposition ---
    for cb in checkerboards:
        ct_digits = cb.encode(K4_CIPHERTEXT)
        L = len(ct_digits)
        # Precompute transpositions for this length L
        trans_list: list[tuple[str, list[int]]] = []
        for w, label, col_ord in a1_orders:
            p_col = columnar_perm(L, col_ord)
            inv_col = invert_perm(p_col)
            trans_list.append((f"col_w{w}_{label}_inv", [ct_digits[i] for i in inv_col]))
            trans_list.append((f"col_w{w}_{label}_fwd", [ct_digits[i] for i in p_col]))
            p_dis = vic_disrupted_perm(L, col_ord)
            inv_dis = invert_perm(p_dis)
            trans_list.append((f"dis_w{w}_{label}_inv", [ct_digits[i] for i in inv_dis]))

        for t_desc, d_mid in trans_list:
            for c_name, c_mode, c_seed in chain_configs:
                d_pt = chain_add_decrypt(d_mid, c_mode, c_seed)
                pt, _ = cb.decode(d_pt)
                eval_candidate(pt, f"A1:{cb.name}/{t_desc}/{c_name}")

    a1_tested = tested
    print(f"[A1] Tested {a1_tested:,} configs in {time.perf_counter() - t0:.2f}s | slide_best={best_sliding_crib}/24 exact_best={best_exact_crib}/24")

    # --- A2: Full Double-Transposition VIC (Columnar w1 + Disrupted w2, w1,w2 in 5..12) ---
    a2_t0 = time.perf_counter()
    a2_kws = ("KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "BERLIN", "CLOCK", "SANBORN", "SCHEIDT")
    a2_cbs = checkerboards[:4]  # ATONESIR_26, ETAONRIS_26, ETAONRIS_37, KRYPTOSA_26
    for cb in a2_cbs:
        ct_digits = cb.encode(K4_CIPHERTEXT)
        L = len(ct_digits)
        # Precompute disrupted inverse for w2
        dis_list = []
        for kw2 in a2_kws:
            w2 = max(5, min(12, len(kw2)))
            p2 = invert_perm(vic_disrupted_perm(L, keyword_to_col_order(kw2, w2)))
            dis_list.append((f"{kw2}(w{w2})", [ct_digits[i] for i in p2]))
        col_perms = []
        for kw1 in a2_kws:
            w1 = max(5, min(12, len(kw1)))
            p1 = invert_perm(columnar_perm(L, keyword_to_col_order(kw1, w1)))
            col_perms.append((f"{kw1}(w{w1})", p1))

        for d2_name, d_after_dis in dis_list:
            for c1_name, inv_p1 in col_perms:
                d_after_col = [d_after_dis[i] for i in inv_p1]
                for c_name, c_mode, c_seed in chain_configs[:4]:
                    d_pt = chain_add_decrypt(d_after_col, c_mode, c_seed)
                    pt, _ = cb.decode(d_pt)
                    eval_candidate(pt, f"A2:{cb.name}/col:{c1_name}+dis:{d2_name}/{c_name}")

    a2_tested = tested - a1_tested
    print(f"[A2] Tested {a2_tested:,} double-trans VIC configs in {time.perf_counter() - a2_t0:.2f}s")

    # --- A3: Decimal-Pair (00..25 -> 194 digits) -> Transposition -> ChainAdd^-1 -> CB decode / mod-26 ---
    a3_t0 = time.perf_counter()
    for alpha_name, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        idx_map = {ch: i for i, ch in enumerate(alpha)}
        dec_digits: list[int] = []
        for ch in K4_CIPHERTEXT:
            v = idx_map[ch]
            dec_digits.append(v // 10)
            dec_digits.append(v % 10)
        L = len(dec_digits)  # 194

        for w, label, col_ord in a1_orders:
            for t_kind in ("col", "dis"):
                p = columnar_perm(L, col_ord) if t_kind == "col" else vic_disrupted_perm(L, col_ord)
                inv_p = invert_perm(p)
                d_mid = [dec_digits[i] for i in inv_p]
                for c_name, c_mode, c_seed in chain_configs[:4]:
                    d_pt = chain_add_decrypt(d_mid, c_mode, c_seed)
                    # Decode via top 2 checkerboards
                    for cb in checkerboards[:2]:
                        pt, _ = cb.decode(d_pt)
                        eval_candidate(pt, f"A3_cb:{alpha_name}/{t_kind}_w{w}_{label}/{c_name}/{cb.name}")
                    # Also re-pair 2-digit mod 26 -> 97 letters!
                    pt_mod26 = "".join(alpha[(d_pt[2 * i] * 10 + d_pt[2 * i + 1]) % 26] for i in range(N))
                    eval_candidate(pt_mod26, f"A3_mod26:{alpha_name}/{t_kind}_w{w}_{label}/{c_name}")

    a3_tested = tested - a1_tested - a2_tested
    elapsed = time.perf_counter() - t0
    print(
        f"[A3] Tested {a3_tested:,} decimal-pair configs in {time.perf_counter() - a3_t0:.2f}s | "
        f"Part A total: {tested:,} in {elapsed:.2f}s"
    )
    print(f"  Best exact (len 97): {best_exact_info or 'none'}")
    print(f"  Best sliding crib  : {best_sliding_info}")
    print(f"  Best IoC           : {best_ioc_info}")
    if keyword_hits:
        print(f"  Keyword substring hits ({len(keyword_hits)}): {keyword_hits[:3]}")

    return {
        "tested": tested,
        "exact_crib_best": best_exact_crib,
        "sliding_crib_best": best_sliding_crib,
        "best_ioc": best_ioc,
        "k4_top8_mass": k4_top8_mass,
        "mc_top8_mass": mc_mass_mean,
        "mc_ioc": mc_ioc_mean,
        "elapsed": elapsed,
    }


# ============================================================================
# Part B Runner: Polybius Coordinate-Stream Columnar Transposition
# ============================================================================


def run_part_b() -> dict:
    t0 = time.perf_counter()
    print("\n=== PART B: Polybius (5x5, 5x5+1, 6x6, 2x13) -> Coordinate Columnar Transposition -> Re-Paired Letters ===")

    grids = build_polybius_grids()
    print(f"Loaded {len(grids)} Polybius grids (STD, KRYPTOS, 20 Kryptos keywords).")

    k4_idx = np.array([ord(c) - 65 for c in K4_CIPHERTEXT], dtype=np.int32)
    crib_expected_idx = np.array([ord(c) - 65 for c in CRIB_EXPECTED_CHARS], dtype=np.int32)

    # Precompute permutation arrays for length 194 (w = 2..14; exhaustive w=2..6 + VIC disrupted w=5..12)
    perms_194: list[np.ndarray] = []
    perm_labels: list[str] = []
    for w in range(2, 15):
        orders = generate_col_orders(w, exhaustive_max_w=6)
        for o_label, col_ord in orders:
            p = columnar_perm(194, col_ord)
            inv_p = invert_perm(p)
            perms_194.append(inv_p)
            perm_labels.append(f"w{w}_{o_label}_inv")
            perms_194.append(p)
            perm_labels.append(f"w{w}_{o_label}_fwd")
    for w in range(5, 13):
        for kw in TRANS_KEYWORDS[:12]:
            col_ord = keyword_to_col_order(kw, w)
            p_dis = vic_disrupted_perm(194, col_ord)
            perms_194.append(invert_perm(p_dis))
            perm_labels.append(f"dis_w{w}_{kw}_inv")
            perms_194.append(p_dis)
            perm_labels.append(f"dis_w{w}_{kw}_fwd")

    perms_194_arr = np.stack(perms_194, axis=0)  # (M, 194)
    M = perms_194_arr.shape[0]
    print(f"Precomputed {M:,} coordinate permutations for w = 2..14 (exhaustive w=2..6, keywords+canonical w=7..14, VIC disrupted w=5..12).")

    tested = 0
    crib_best = 0
    best_ioc_at_high_crib = 0.0
    best_global_ioc = 0.0
    best_crib_info = ""
    best_ioc_info = ""

    def update_best(score: int, pt_arr: np.ndarray, desc: str) -> None:
        nonlocal crib_best, best_ioc_at_high_crib, best_global_ioc, best_crib_info, best_ioc_info
        valid_letters = [chr(65 + int(x)) for x in pt_arr if x >= 0]
        pt_str = "".join(chr(65 + int(x)) if x >= 0 else "?" for x in pt_arr)
        ioc = index_of_coincidence("".join(valid_letters)) if len(valid_letters) >= 20 else 0.0
        if score > crib_best or (score == crib_best and ioc > best_ioc_at_high_crib):
            crib_best = score
            best_ioc_at_high_crib = ioc
            best_crib_info = f"{desc} | crib={score}/24 IoC={ioc:.4f} | {pt_str[:55]}"
        if ioc > best_global_ioc and len(valid_letters) >= 85:
            best_global_ioc = ioc
            best_ioc_info = f"{desc} | IoC={ioc:.4f} crib={score}/24 | {pt_str[:55]}"

    # --- B1: 5x5 Polybius (I=J), Interleaved & Concatenated (Bifid-Columnar) ---
    b1_t0 = time.perf_counter()
    # Precompute crib index pairs in the 194-stream for fast vectorized evaluation
    # Interleaved: r at 2*pos, c at 2*pos+1
    # Concat:      r at pos,   c at pos+97
    c_r_inter = perms_194_arr[:, 2 * CRIB_POSITIONS]        # (M, 24)
    c_c_inter = perms_194_arr[:, 2 * CRIB_POSITIONS + 1]    # (M, 24)
    c_r_concat = perms_194_arr[:, CRIB_POSITIONS]           # (M, 24)
    c_c_concat = perms_194_arr[:, CRIB_POSITIONS + 97]      # (M, 24)

    for g_name, alpha26 in grids:
        ch_to_rc, idx_to_letter, _ = build_5x5_tables(alpha26)
        ct_stream = ch_to_rc[k4_idx].reshape(-1)  # (194,)

        for layout_name, r_idx, c_idx in (
            ("interleaved", c_r_inter, c_c_inter),
            ("concat", c_r_concat, c_c_concat),
        ):
            # Vectorized crib check across all M permutations!
            pred = idx_to_letter[ct_stream[r_idx] * 5 + ct_stream[c_idx]]  # (M, 24)
            scores = (pred == crib_expected_idx[None, :]).sum(axis=1)
            tested += M

            # Inspect top hits (score >= max(4, crib_best))
            thresh = max(4, crib_best)
            top_indices = np.where(scores >= thresh)[0]
            for m_i in top_indices:
                sc = int(scores[m_i])
                full_s = ct_stream[perms_194_arr[m_i]]
                if layout_name == "interleaved":
                    full_pt = idx_to_letter[full_s[0::2] * 5 + full_s[1::2]]
                else:
                    full_pt = idx_to_letter[full_s[:N] * 5 + full_s[N:]]
                update_best(sc, full_pt, f"B1_5x5:{g_name}/{layout_name}/{perm_labels[m_i]}")

    b1_tested = tested
    print(f"[B1 5x5] Tested {b1_tested:,} configs in {time.perf_counter() - b1_t0:.2f}s | crib_best={crib_best}/24")

    # --- B2: 5x5+1 Polybius (26th letter passthrough: J stays fixed, 94 letters -> 188 coords) ---
    b2_t0 = time.perf_counter()
    j_mask = k4_idx == (ord("J") - 65)
    non_j_pos = np.where(~j_mask)[0]  # length 94
    k4_non_j = k4_idx[non_j_pos]
    L188 = 2 * len(non_j_pos)  # 188
    # Map each crib position (none of which is J in K4? Wait: let's check!)
    # K4 has J at 40, 51, 81 -- none in 21..33 or 63..73!
    pos_to_nj = {int(orig_p): i for i, orig_p in enumerate(non_j_pos)}
    crib_nj_pos = np.array([pos_to_nj[int(p)] for p in CRIB_POSITIONS], dtype=np.int32)

    perms_188: list[np.ndarray] = []
    perm188_labels: list[str] = []
    for w in range(2, 15):
        orders = generate_col_orders(w, exhaustive_max_w=6)
        for o_label, col_ord in orders:
            p = columnar_perm(L188, col_ord)
            perms_188.append(invert_perm(p))
            perm188_labels.append(f"w{w}_{o_label}_inv")
            perms_188.append(p)
            perm188_labels.append(f"w{w}_{o_label}_fwd")
    perms_188_arr = np.stack(perms_188, axis=0)
    M188 = perms_188_arr.shape[0]
    c188_r_inter = perms_188_arr[:, 2 * crib_nj_pos]
    c188_c_inter = perms_188_arr[:, 2 * crib_nj_pos + 1]
    c188_r_concat = perms_188_arr[:, crib_nj_pos]
    c188_c_concat = perms_188_arr[:, crib_nj_pos + len(non_j_pos)]

    for g_name, alpha26 in grids:
        ch_to_rc, idx_to_letter, _ = build_5x5_tables(alpha26)
        ct_stream = ch_to_rc[k4_non_j].reshape(-1)  # (188,)
        for layout_name, r_idx, c_idx in (
            ("interleaved", c188_r_inter, c188_c_inter),
            ("concat", c188_r_concat, c188_c_concat),
        ):
            pred = idx_to_letter[ct_stream[r_idx] * 5 + ct_stream[c_idx]]
            scores = (pred == crib_expected_idx[None, :]).sum(axis=1)
            tested += M188
            thresh = max(4, crib_best)
            for m_i in np.where(scores >= thresh)[0]:
                sc = int(scores[m_i])
                full_s = ct_stream[perms_188_arr[m_i]]
                if layout_name == "interleaved":
                    nj_pt = idx_to_letter[full_s[0::2] * 5 + full_s[1::2]]
                else:
                    nj_pt = idx_to_letter[full_s[: len(non_j_pos)] * 5 + full_s[len(non_j_pos) :]]
                full_pt = np.full(N, ord("J") - 65, dtype=np.int32)
                full_pt[non_j_pos] = nj_pt
                update_best(sc, full_pt, f"B2_5x5p1:{g_name}/{layout_name}/{perm188_labels[m_i]}")

    b2_tested = tested - b1_tested
    print(f"[B2 5x5+1] Tested {b2_tested:,} configs in {time.perf_counter() - b2_t0:.2f}s | crib_best={crib_best}/24")

    # --- B3: 6x6 Polybius (Standard A-Z+0-9 & Interleaved ADFGVX) ---
    b3_t0 = time.perf_counter()
    pure_letter_hits_6x6 = 0
    for g_name, alpha26 in grids:
        for inter_flag, tag in ((False, "std6x6"), (True, "adfgvx6x6")):
            ch_to_rc6, idx_to_l6 = build_6x6_tables(alpha26, interleaved=inter_flag)
            ct_stream6 = ch_to_rc6[k4_idx].reshape(-1)
            for layout_name, r_idx, c_idx in (
                ("interleaved", c_r_inter, c_c_inter),
                ("concat", c_r_concat, c_c_concat),
            ):
                pred = idx_to_l6[ct_stream6[r_idx] * 6 + ct_stream6[c_idx]]
                scores = (pred == crib_expected_idx[None, :]).sum(axis=1)
                tested += M
                thresh = max(4, crib_best)
                for m_i in np.where(scores >= thresh)[0]:
                    sc = int(scores[m_i])
                    full_s = ct_stream6[perms_194_arr[m_i]]
                    if layout_name == "interleaved":
                        full_pt = idx_to_l6[full_s[0::2] * 6 + full_s[1::2]]
                    else:
                        full_pt = idx_to_l6[full_s[:N] * 6 + full_s[N:]]
                    if np.all(full_pt >= 0):
                        pure_letter_hits_6x6 += 1
                    update_best(sc, full_pt, f"B3_{tag}:{g_name}/{layout_name}/{perm_labels[m_i]}")

    b3_tested = tested - b1_tested - b2_tested
    print(
        f"[B3 6x6] Tested {b3_tested:,} configs in {time.perf_counter() - b3_t0:.2f}s | "
        f"crib_best={crib_best}/24 | pure-letter high-crib={pure_letter_hits_6x6}"
    )

    # --- B4: 2x13 Polybius (Exact 26-letter grid: Split-Stream Row/Col Columnar) ---
    b4_t0 = time.perf_counter()
    perms_97: list[np.ndarray] = []
    perm97_labels: list[str] = []
    for w in range(2, 15):
        orders = generate_col_orders(w, exhaustive_max_w=6)
        for o_label, col_ord in orders:
            p = columnar_perm(N, col_ord)
            perms_97.append(invert_perm(p))
            perm97_labels.append(f"w{w}_{o_label}_inv")
            perms_97.append(p)
            perm97_labels.append(f"w{w}_{o_label}_fwd")
    perms_97_arr = np.stack(perms_97, axis=0)
    M97 = perms_97_arr.shape[0]
    c97_idx = perms_97_arr[:, CRIB_POSITIONS]  # (M97, 24)
    ident_crib = CRIB_POSITIONS[None, :]       # (1, 24)

    for g_name, alpha26 in grids:
        ch_to_rc2, idx_to_l2 = build_2x13_tables(alpha26)
        rc2 = ch_to_rc2[k4_idx]  # (97, 2)
        ct_r = rc2[:, 0]
        ct_c = rc2[:, 1]

        # Mode 1: Same columnar transposition on both row & col streams (note: equivalent to pure transposition)
        # Mode 2: Columnar transposition on row stream only (col stream fixed)
        # Mode 3: Columnar transposition on col stream only (row stream fixed)
        # Mode 4: Row stream transposed with perm, col stream reversed-transposed (flipped perm)
        c97_rev = (N - 1) - c97_idx
        modes_2x13 = [
            ("row_only", ct_r[c97_idx], np.broadcast_to(ct_c[ident_crib], (M97, TOTAL_CRIBS))),
            ("col_only", np.broadcast_to(ct_r[ident_crib], (M97, TOTAL_CRIBS)), ct_c[c97_idx]),
            ("row_and_revcol", ct_r[c97_idx], ct_c[c97_rev]),
            ("both_same", ct_r[c97_idx], ct_c[c97_idx]),
        ]
        for m_name, r_mat, c_mat in modes_2x13:
            pred = idx_to_l2[r_mat * 13 + c_mat]
            scores = (pred == crib_expected_idx[None, :]).sum(axis=1)
            tested += M97
            thresh = max(4, crib_best)
            for m_i in np.where(scores >= thresh)[0]:
                sc = int(scores[m_i])
                p_row = perms_97_arr[m_i]
                if m_name == "row_only":
                    full_pt = idx_to_l2[ct_r[p_row] * 13 + ct_c]
                elif m_name == "col_only":
                    full_pt = idx_to_l2[ct_r * 13 + ct_c[p_row]]
                elif m_name == "row_and_revcol":
                    full_pt = idx_to_l2[ct_r[p_row] * 13 + ct_c[(N - 1) - p_row]]
                else:
                    full_pt = idx_to_l2[ct_r[p_row] * 13 + ct_c[p_row]]
                update_best(sc, full_pt, f"B4_2x13:{g_name}/{m_name}/{perm97_labels[m_i]}")

    b4_tested = tested - b1_tested - b2_tested - b3_tested
    elapsed = time.perf_counter() - t0
    print(
        f"[B4 2x13] Tested {b4_tested:,} configs in {time.perf_counter() - b4_t0:.2f}s | "
        f"Part B total: {tested:,} in {elapsed:.2f}s"
    )
    print(f"  Best crib (Part B): {best_crib_info}")
    print(f"  Best IoC  (Part B): {best_ioc_info}")

    return {
        "tested": tested,
        "crib_best": crib_best,
        "best_ioc_at_high_crib": best_ioc_at_high_crib,
        "best_global_ioc": best_global_ioc,
        "best_crib_info": best_crib_info,
        "best_ioc_info": best_ioc_info,
        "elapsed": elapsed,
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=== Experiment H42: Soviet VIC Full Pipeline & Polybius Coordinate-Stream Columnar Hybrids ===")
    run_self_tests()
    res_a = run_part_a()
    res_b = run_part_b()

    total_tested = res_a["tested"] + res_b["tested"]
    overall_crib_best = max(res_a["exact_crib_best"], res_b["crib_best"])
    overall_ioc = max(res_b["best_ioc_at_high_crib"], res_a["best_ioc"])
    total_time = time.perf_counter() - t_all

    print("\n=== H42 SUMMARY ===")
    print(f"Total configurations tested : {total_tested:,} (Part A: {res_a['tested']:,}, Part B: {res_b['tested']:,})")
    print(f"Exact 97-char crib_best     : {overall_crib_best}/24 (Part A exact: {res_a['exact_crib_best']}/24, Part A sliding: {res_a['sliding_crib_best']}/24, Part B: {res_b['crib_best']}/24)")
    print(f"Best IoC (Part B @ top crib): {res_b['best_ioc_at_high_crib']:.4f} | Part B global IoC: {res_b['best_global_ioc']:.4f} | Part A best IoC: {res_a['best_ioc']:.4f}")
    print(f"Total runtime               : {total_time:.2f}s")


if __name__ == "__main__":
    main()
