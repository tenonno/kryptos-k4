"""Experiment H34: 26-Letter Digraphs (Slidefair & Portax), Reverse-Order Fractionation
(Inner Polyalphabetic -> Outer Trifid / 2x13 Bifid), and Outer Polyalphabetic -> Inner Four-Square.

Four targeted cryptanalytic tests closing remaining polygraphic & fractionation blind spots:

  A. ACA Slidefair Cipher (26-letter digraph cipher):
     - Modes: Vigenere (covers Variant Beaufort via key negation) & Beaufort, plus swapped-output variant.
     - Alphabets: STD & KRYPTOS.
     - Alignments: offset = 0, 1.
     - Periods: p = 1..20 plus arbitrary non-periodic key (p = 48).
     - Provably exact optimum over ALL 26^p keys per (mode, alpha, offset, p) via per-residue
       key maximization across all 24 crib chars (complete + boundary partial digrams).

  B. ACA Portax Cipher (26-letter digraph cipher):
     - Exact 4-row ACA Portax slide (fixed top A..M, sliding N..Z / ACE... / BDF..., 13 key shifts),
       plus alternate fixed-top-half variant (fixed A..M & N..Z, sliding ACE.../BDF...).
     - Pairings: adjacent pairs (offset = 0, 1) AND classic ACA vertical-block pairs (offset = 0, 1).
     - Alphabets: STD & KRYPTOS.
     - Periods: p = 1..20 plus arbitrary non-periodic key.
     - Provably exact optimum over ALL 13^p keys per (variant, pairing, alpha, offset, p).

  C. Reverse-Order Fractionation (Inner Polyalphabetic -> Outer Trifid / 2x13 Bifid):
     - H24 only tested Outer Poly -> Inner Trifid/Bifid. Here we test the reverse order:
       undo Outer Trifid (STD+#, KRYPTOS+#, + 25 Kryptos keyword cubes, p = 3..20, 97)
       or Outer 2x13 Bifid (27 grids, p = 2..20, 97, shift_col/shift_row/rev_col/rev_row)
       on K4, then check if the intermediate text matches ANY periodic Vigenere/Beaufort/Variant
       (p = 1..15, STD & KRYPTOS) on the 24 cribs (exact max crib score over all 26^p_in keys).

  D. Outer Polyalphabetic -> Inner Four-Square:
     - Reuses H24's outer polyalphabetic sweep to find all layers reducing K4 to <= 25 unique letters.
     - Runs exact Four-Square (K1, K2) bijection/cell-assignment constraint checks for TL=BR in
       {STD, KRYPTOS} (offset = 0, 1), fixed Kryptos keyword (K1, K2) sweeps, and fast SA over
       (K1, K2) optimizing crib consistency + English monogram/IoC score.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)

N_LEN = len(K4_CIPHERTEXT)
CHAR_TO_ID = {ch: i for i, ch in enumerate(STD_ALPHABET)}
CRIB_ITEMS = sorted((pos, CHAR_TO_ID[ch]) for pos, ch in CRIB_CHARS.items())
CRIB_LETTER_SET = set(CRIB_CHARS.values())
TOTAL_CRIBS = len(CRIB_ITEMS)

EXTRA_CHAR = "#"
ALPHA27 = STD_ALPHABET + EXTRA_CHAR
ALPHA27_TO_ID = {ch: i for i, ch in enumerate(ALPHA27)}

# 25 Kryptos keyword cubes/grids (used in Part C & Part D)
KRYPTOS_KEYWORDS_25: list[str] = [
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "SHADOW",
    "LIGHT",
    "MENGENLEHREUHR",
    "CLOCK",
    "BERLIN",
    "COMPASS",
    "LODESTONE",
    "ENIGMA",
    "EGYPT",
    "CARTER",
    "WEBSTER",
    "VIRGINIA",
    "SCULPTURE",
    "ILLUSION",
    "IQLUSION",
    "DESPARATLY",
    "ANTIPODES",
    "DELASTELLE",
]

# Extended outer polyalphabetic keywords (matching H24)
OUTER_KEYWORDS: list[str] = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "SHADOW",
    "LIGHT",
    "MENGENLEHREUHR",
    "CLOCK",
    "BERLIN",
    "NORTHEAST",
    "EAST",
    "NORTH",
    "COMPASS",
    "LODESTONE",
    "ENIGMA",
    "EGYPT",
    "CARTER",
    "WEBSTER",
    "CIA",
    "VIRGINIA",
    "SCULPTURE",
    "COPPER",
    "GRANITE",
    "PETRIFIED",
    "WOOD",
    "WATER",
    "POOL",
    "MORSE",
    "CODE",
    "ILLUSION",
    "NUANCE",
    "IQLUSION",
    "DESPARATLY",
    "SLOWLY",
    "TREMBLING",
    "BREACH",
    "CANDLE",
    "FLAME",
    "CHAMBER",
    "TOMB",
    "TUTANKHAMUN",
    "PHARAOH",
    "CAIRO",
    "LUXOR",
    "VALLEY",
    "KINGS",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "WALL",
    "CHECKPOINT",
    "CHARLIE",
    "COLDWAR",
    "SECRET",
    "BURIED",
    "UNDERGROUND",
    "COORDINATES",
    "MAGNETIC",
    "DEFLECTION",
    "LAYER",
    "TWO",
    "POINT",
    "WHATSTHEPOINT",
    "MATRIX",
    "MASK",
    "CIPHER",
    "DECODE",
    "QUAGMIRE",
    "VIGENERE",
    "BEAUFORT",
    "PLAYFAIR",
    "BIFID",
    "TRIFID",
    "DELASTELLE",
    "WHEATSTONE",
    "ANTIPODES",
    "CYRILLIC",
    "PROJECTOR",
    "LUCID",
    "MEMORY",
    "SHADOWFORCES",
    "VIRTUAL",
    "INVISIBLE",
    "DIGETAL",
    "INTERPRETATU",
    "TISR",
    "SOS",
    "DYAHR",
    "ENDYAHR",
    "IDBYROWS",
]


# =============================================================================
# PART A: ACA Slidefair Cipher (26-letter digraph cipher)
# =============================================================================
def slidefair_pair_encrypt(
    p1: int, p2: int, k: int, mode: str, swapped: bool = False
) -> tuple[int, int]:
    """Encrypt one digram (p1, p2) in 0..25 under ACA Slidefair with shift k in 0..25."""
    x1 = p1
    if mode == "vigenere":
        # Top[x] = x, Bottom[x] = (x + k) % 26
        x2 = (p2 - k) % 26
        if x1 == x2:
            c_top = (x1 + 1) % 26
            c_bot = (x1 + 1 + k) % 26
        else:
            c_top = x2
            c_bot = (x1 + k) % 26
    elif mode == "beaufort":
        # Top[x] = x, Bottom[x] = (k - x) % 26
        x2 = (k - p2) % 26
        if x1 == x2:
            c_top = (x1 + 1) % 26
            c_bot = (k - (x1 + 1)) % 26
        else:
            c_top = x2
            c_bot = (k - x1) % 26
    else:
        raise ValueError(f"Unknown Slidefair mode: {mode}")
    return (c_bot, c_top) if swapped else (c_top, c_bot)


def slidefair_pair_decrypt(
    c1: int, c2: int, k: int, mode: str, swapped: bool = False
) -> tuple[int, int]:
    """Decrypt one digram (c1, c2) in 0..25 under ACA Slidefair with shift k in 0..25."""
    c_top, c_bot = (c2, c1) if swapped else (c1, c2)
    x1 = c_top
    if mode == "vigenere":
        x2 = (c_bot - k) % 26
        if x1 == x2:
            p1 = (x1 - 1) % 26
            p2 = (x1 - 1 + k) % 26
        else:
            p1 = x2
            p2 = (x1 + k) % 26
    elif mode == "beaufort":
        x2 = (k - c_bot) % 26
        if x1 == x2:
            p1 = (x1 - 1) % 26
            p2 = (k - (x1 - 1)) % 26
        else:
            p1 = x2
            p2 = (k - x1) % 26
    else:
        raise ValueError(f"Unknown Slidefair mode: {mode}")
    return (p1, p2)


def slidefair_encrypt(
    text: str, key: list[int], alpha: str, mode: str, offset: int = 0, swapped: bool = False
) -> str:
    pos = {ch: i for i, ch in enumerate(alpha)}
    out = list(text)
    p = len(key)
    pair_idx = 0
    for s in range(offset, len(text) - 1, 2):
        k = key[pair_idx % p]
        c1, c2 = slidefair_pair_encrypt(pos[text[s]], pos[text[s + 1]], k, mode, swapped)
        out[s] = alpha[c1]
        out[s + 1] = alpha[c2]
        pair_idx += 1
    return "".join(out)


def slidefair_decrypt(
    text: str, key: list[int], alpha: str, mode: str, offset: int = 0, swapped: bool = False
) -> str:
    pos = {ch: i for i, ch in enumerate(alpha)}
    out = list(text)
    p = len(key)
    pair_idx = 0
    for s in range(offset, len(text) - 1, 2):
        k = key[pair_idx % p]
        p1, p2 = slidefair_pair_decrypt(pos[text[s]], pos[text[s + 1]], k, mode, swapped)
        out[s] = alpha[p1]
        out[s + 1] = alpha[p2]
        pair_idx += 1
    return "".join(out)


def run_part_a() -> dict:
    """Exact optimal crib check for ACA Slidefair across modes, alphabets, offsets, and periods."""
    tested_configs = 0
    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None
    nonperiodic_summary: list[dict] = []
    # Note: p = 1..20 plus p = 48 (arbitrary non-periodic key, 1 independent key per digram)
    periods = list(range(1, 21)) + [48]

    for aname, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        pos_map = {ch: i for i, ch in enumerate(alpha)}
        ct_ids = [pos_map[ch] for ch in K4_CIPHERTEXT]
        crib_ids = {idx: pos_map[ch] for idx, ch in CRIB_CHARS.items()}

        for mode in ("vigenere", "beaufort"):
            for swapped in (False, True):
                for offset in (0, 1):
                    # Build list of (pair_idx, pos0, pos1) that touch at least one crib position
                    pairs: list[tuple[int, int, int]] = []
                    pair_idx = 0
                    for s in range(offset, N_LEN - 1, 2):
                        if s in crib_ids or (s + 1) in crib_ids:
                            pairs.append((pair_idx, s, s + 1))
                        pair_idx += 1

                    # Precompute score_table[pair_idx][k] = crib matches (0, 1, or 2)
                    pair_scores: dict[int, list[int]] = {}
                    possible_complete_pairs = 0
                    total_complete_pairs = 0
                    for pidx, s0, s1 in pairs:
                        c1, c2 = ct_ids[s0], ct_ids[s1]
                        t0 = crib_ids.get(s0, -1)
                        t1 = crib_ids.get(s1, -1)
                        scores = [0] * 26
                        for k in range(26):
                            p1, p2 = slidefair_pair_decrypt(c1, c2, k, mode, swapped)
                            sc = (1 if p1 == t0 else 0) + (1 if p2 == t1 else 0)
                            scores[k] = sc
                        pair_scores[pidx] = scores
                        if t0 != -1 and t1 != -1:
                            total_complete_pairs += 1
                            if max(scores) == 2:
                                possible_complete_pairs += 1

                    if not swapped:
                        nonperiodic_summary.append(
                            {
                                "alpha": aname,
                                "mode": mode,
                                "offset": offset,
                                "possible_complete_pairs": possible_complete_pairs,
                                "total_complete_pairs": total_complete_pairs,
                                "max_nonperiodic_cribs": sum(max(sc) for sc in pair_scores.values()),
                            }
                        )

                    for p in periods:
                        # Exact maximization over all 26^p keys
                        key = [0] * p
                        total_matches = 0
                        for r in range(p):
                            rel_pairs = [pidx for pidx, _, _ in pairs if pidx % p == r]
                            if not rel_pairs:
                                key[r] = 0
                                continue
                            best_k = 0
                            best_sc = -1
                            for k in range(26):
                                sc = sum(pair_scores[pidx][k] for pidx in rel_pairs)
                                if sc > best_sc:
                                    best_sc = sc
                                    best_k = k
                            key[r] = best_k
                            total_matches += best_sc

                        tested_configs += 1
                        # Only track periodic (p <= 20) for primary best_crib, or track all
                        if p <= 20 and total_matches >= best_crib:
                            pt = slidefair_decrypt(K4_CIPHERTEXT, key, alpha, mode, offset, swapped)
                            ioc = index_of_coincidence(pt)
                            if total_matches > best_crib or (
                                total_matches == best_crib and ioc > best_ioc
                            ):
                                best_crib = total_matches
                                best_ioc = ioc
                                best_rec = {
                                    "alpha": aname,
                                    "mode": mode,
                                    "swapped": swapped,
                                    "offset": offset,
                                    "period": p,
                                    "key": "".join(alpha[k] for k in key),
                                    "cribs": total_matches,
                                    "ioc": ioc,
                                    "pt": pt,
                                }

    return {
        "tested": tested_configs,
        "crib_best": best_crib,
        "ioc_best": best_ioc,
        "best_rec": best_rec,
        "nonperiodic_summary": nonperiodic_summary,
    }


# =============================================================================
# PART B: ACA Portax Cipher (26-letter digraph cipher)
# =============================================================================
def build_portax_tables(alpha: str, variant: str = "aca") -> list[tuple[list[int], list[int]]]:
    """Precompute 13 Portax lookup tables (one per shift s in 0..12).

    Each table is a pair of flat 26*26 lists (out1, out2) mapping (p1*26 + p2) -> (c1, c2).
    Variants:
      - 'aca': Standard ACA Portax:
          Row 0 (fixed):   alpha[0..12]
          Row 1 (sliding): alpha[13 + (c + s) % 13]
          Row 2 (sliding): alpha[2 * ((c + s) % 13)]
          Row 3 (sliding): alpha[2 * ((c + s) % 13) + 1]
      - 'fixed_top': Alternate variant where Row 0 & Row 1 are fixed, Rows 2 & 3 slide.
    """
    pos = {ch: i for i, ch in enumerate(alpha)}
    tables: list[tuple[list[int], list[int]]] = []
    for s in range(13):
        r0 = [pos[alpha[c]] for c in range(13)]
        if variant == "aca":
            r1 = [pos[alpha[13 + (c + s) % 13]] for c in range(13)]
        elif variant == "fixed_top":
            r1 = [pos[alpha[13 + c]] for c in range(13)]
        else:
            raise ValueError(f"Unknown Portax variant: {variant}")
        r2 = [pos[alpha[2 * ((c + s) % 13)]] for c in range(13)]
        r3 = [pos[alpha[2 * ((c + s) % 13) + 1]] for c in range(13)]
        grid = [r0, r1, r2, r3]

        up_loc = [(0, 0)] * 26
        lo_loc = [(0, 0)] * 26
        for c in range(13):
            up_loc[r0[c]] = (0, c)
            up_loc[r1[c]] = (1, c)
            lo_loc[r2[c]] = (2, c)
            lo_loc[r3[c]] = (3, c)

        out1 = [0] * (26 * 26)
        out2 = [0] * (26 * 26)
        for a in range(26):
            ra, ca = up_loc[a]
            base = a * 26
            for b in range(26):
                rb, cb = lo_loc[b]
                if ca == cb:
                    c1 = grid[1 - ra][ca]
                    c2 = grid[5 - rb][ca]
                else:
                    c1 = grid[ra][cb]
                    c2 = grid[rb][ca]
                out1[base + b] = c1
                out2[base + b] = c2
        tables.append((out1, out2))
    return tables


def portax_pair_positions(n: int, period: int, pairing: str, offset: int) -> list[tuple[int, int, int]]:
    """Return list of (key_slot, pos1, pos2) for Portax pairings."""
    pairs: list[tuple[int, int, int]] = []
    if pairing == "adjacent":
        pidx = 0
        for s in range(offset, n - 1, 2):
            pairs.append((pidx % period, s, s + 1))
            pidx += 1
    elif pairing == "vertical":
        # Classic ACA Portax: write in rows of width `period`, pair row 2b with row 2b+1
        start = offset
        while start < n:
            rem = n - start
            if rem >= 2 * period:
                for col in range(period):
                    pairs.append((col, start + col, start + period + col))
                start += 2 * period
            else:
                # Partial final block: split remaining into two rows of width rem // 2
                half = rem // 2
                for col in range(half):
                    pairs.append((col % period, start + col, start + half + col))
                break
    else:
        raise ValueError(f"Unknown Portax pairing: {pairing}")
    return pairs


def portax_transform(
    text: str,
    key_shifts: list[int],
    alpha: str,
    tables: list[tuple[list[int], list[int]]],
    pairing: str,
    offset: int = 0,
) -> str:
    """Reciprocal Portax encryption/decryption."""
    pos = {ch: i for i, ch in enumerate(alpha)}
    out = list(text)
    pairs = portax_pair_positions(len(text), len(key_shifts), pairing, offset)
    for slot, i1, i2 in pairs:
        s = key_shifts[slot]
        out1, out2 = tables[s]
        idx = pos[text[i1]] * 26 + pos[text[i2]]
        out[i1] = alpha[out1[idx]]
        out[i2] = alpha[out2[idx]]
    return "".join(out)


def run_part_b() -> dict:
    """Exact optimal crib check for ACA Portax across variants, pairings, alphas, offsets, p=1..20."""
    tested_configs = 0
    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None
    nonperiodic_summary: list[dict] = []

    for aname, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        pos_map = {ch: i for i, ch in enumerate(alpha)}
        ct_ids = [pos_map[ch] for ch in K4_CIPHERTEXT]
        crib_ids = {idx: pos_map[ch] for idx, ch in CRIB_CHARS.items()}

        for variant in ("aca", "fixed_top"):
            tables = build_portax_tables(alpha, variant)

            for pairing in ("adjacent", "vertical"):
                for offset in (0, 1):
                    periods = list(range(1, 21))
                    if pairing == "adjacent":
                        # Also check arbitrary non-periodic (p = 48)
                        periods_ext = periods + [48]
                    else:
                        periods_ext = periods

                    for p in periods_ext:
                        all_pairs = portax_pair_positions(N_LEN, p, pairing, offset)
                        crib_pairs = [
                            (slot, i1, i2)
                            for slot, i1, i2 in all_pairs
                            if i1 in crib_ids or i2 in crib_ids
                        ]
                        # Group crib_pairs by key slot
                        by_slot: dict[int, list[tuple[int, int]]] = {}
                        for slot, i1, i2 in crib_pairs:
                            by_slot.setdefault(slot, []).append((i1, i2))

                        key_shifts = [0] * p
                        total_matches = 0
                        for slot in range(p):
                            spairs = by_slot.get(slot)
                            if not spairs:
                                continue
                            best_s = 0
                            best_sc = -1
                            for s in range(13):
                                out1, out2 = tables[s]
                                sc = 0
                                for i1, i2 in spairs:
                                    idx = ct_ids[i1] * 26 + ct_ids[i2]
                                    if i1 in crib_ids and out1[idx] == crib_ids[i1]:
                                        sc += 1
                                    if i2 in crib_ids and out2[idx] == crib_ids[i2]:
                                        sc += 1
                                if sc > best_sc:
                                    best_sc = sc
                                    best_s = s
                            key_shifts[slot] = best_s
                            total_matches += best_sc

                        # Account for any unpaired leftover char that happens to be a crib
                        paired_pos = set()
                        for _, i1, i2 in all_pairs:
                            paired_pos.add(i1)
                            paired_pos.add(i2)
                        for idx, target in crib_ids.items():
                            if idx not in paired_pos and ct_ids[idx] == target:
                                total_matches += 1

                        tested_configs += 1
                        if pairing == "adjacent" and p == 48 and variant == "aca":
                            nonperiodic_summary.append(
                                {
                                    "alpha": aname,
                                    "offset": offset,
                                    "max_nonperiodic_cribs": total_matches,
                                }
                            )
                        if p <= 20 and total_matches >= best_crib:
                            pt = portax_transform(
                                K4_CIPHERTEXT, key_shifts, alpha, tables, pairing, offset
                            )
                            ioc = index_of_coincidence(pt)
                            if total_matches > best_crib or (
                                total_matches == best_crib and ioc > best_ioc
                            ):
                                best_crib = total_matches
                                best_ioc = ioc
                                best_rec = {
                                    "alpha": aname,
                                    "variant": variant,
                                    "pairing": pairing,
                                    "offset": offset,
                                    "period": p,
                                    "key_shifts": key_shifts,
                                    "cribs": total_matches,
                                    "ioc": ioc,
                                    "pt": pt,
                                }

    return {
        "tested": tested_configs,
        "crib_best": best_crib,
        "ioc_best": best_ioc,
        "best_rec": best_rec,
        "nonperiodic_summary": nonperiodic_summary,
    }


# =============================================================================
# PART C: Reverse-Order Fractionation (Inner Polyalphabetic -> Outer Trifid / 2x13 Bifid)
# =============================================================================
def trifid_encrypt(pt: str, cube: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(cube)}
    out: list[str] = []
    n = len(pt)
    for start in range(0, n, period):
        block = pt[start : start + period]
        m = len(block)
        layers = [inv[ch] // 9 for ch in block]
        rows = [(inv[ch] // 3) % 3 for ch in block]
        cols = [inv[ch] % 3 for ch in block]
        seq = layers + rows + cols
        for k in range(m):
            out.append(cube[seq[3 * k] * 9 + seq[3 * k + 1] * 3 + seq[3 * k + 2]])
    return "".join(out)


def trifid_decrypt(ct: str, cube: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(cube)}
    out: list[str] = []
    n = len(ct)
    for start in range(0, n, period):
        block = ct[start : start + period]
        m = len(block)
        seq: list[int] = []
        for ch in block:
            idx = inv[ch]
            seq.append(idx // 9)
            seq.append((idx // 3) % 3)
            seq.append(idx % 3)
        for i in range(m):
            out.append(cube[seq[i] * 9 + seq[m + i] * 3 + seq[2 * m + i]])
    return "".join(out)


def rect_bifid_encrypt(pt: str, grid: str, period: int, mode: str, shift: int = 1) -> str:
    """2x13 rectangular Bifid encryption."""
    inv = {ch: idx for idx, ch in enumerate(grid)}
    out: list[str] = []
    n = len(pt)
    for start in range(0, n, period):
        block = pt[start : start + period]
        m = len(block)
        rows = [inv[ch] // 13 for ch in block]
        cols = [inv[ch] % 13 for ch in block]
        if mode == "shift_col":
            s = shift % m
            for i in range(m):
                out.append(grid[rows[i] * 13 + cols[(i + s) % m]])
        elif mode == "shift_row":
            s = shift % m
            for i in range(m):
                out.append(grid[rows[(i + s) % m] * 13 + cols[i]])
        elif mode == "rev_col":
            for i in range(m):
                out.append(grid[rows[i] * 13 + cols[m - 1 - i]])
        elif mode == "rev_row":
            for i in range(m):
                out.append(grid[rows[m - 1 - i] * 13 + cols[i]])
        else:
            raise ValueError(f"Unknown rect_bifid mode: {mode}")
    return "".join(out)


def rect_bifid_decrypt(ct: str, grid: str, period: int, mode: str, shift: int = 1) -> str:
    """2x13 rectangular Bifid decryption (exact inverse of rect_bifid_encrypt)."""
    inv = {ch: idx for idx, ch in enumerate(grid)}
    out: list[str] = []
    n = len(ct)
    for start in range(0, n, period):
        block = ct[start : start + period]
        m = len(block)
        rows = [inv[ch] // 13 for ch in block]
        cols = [inv[ch] % 13 for ch in block]
        if mode == "shift_col":
            s = shift % m
            for i in range(m):
                out.append(grid[rows[i] * 13 + cols[(i - s) % m]])
        elif mode == "shift_row":
            s = shift % m
            for i in range(m):
                out.append(grid[rows[(i - s) % m] * 13 + cols[i]])
        elif mode == "rev_col":
            for i in range(m):
                out.append(grid[rows[i] * 13 + cols[m - 1 - i]])
        elif mode == "rev_row":
            for i in range(m):
                out.append(grid[rows[m - 1 - i] * 13 + cols[i]])
        else:
            raise ValueError(f"Unknown rect_bifid mode: {mode}")
    return "".join(out)


def best_inner_poly_cribs(
    mid: str,
    alpha_maps: list[tuple[str, str, dict[str, int], list[tuple[int, int]]]],
    max_p: int = 15,
) -> tuple[int, str, str, int, list[int]]:
    """Find the exact maximum crib match count (out of 24) for `mid` under ANY periodic
    Vigenere / Beaufort / Variant Beaufort cipher (p = 1..max_p) across given alphabets.

    Returns (best_crib, aname, mode, period, best_key_ids).
    """
    best_crib = -1
    best_aname = ""
    best_mode = ""
    best_p = 1
    best_key: list[int] = []

    for aname, _alpha, pos_map, crib_pos_ids in alpha_maps:
        # Precompute key values at the 24 crib positions for Vig/Var and Beau
        # Note: Variant Beaufort key is (-vig_key) % 26, so periodicity match count is identical!
        vig_keys: list[tuple[int, int]] = []
        beau_keys: list[tuple[int, int]] = []
        for pos, pid in crib_pos_ids:
            ch = mid[pos]
            if ch == EXTRA_CHAR:
                continue
            cid = pos_map[ch]
            vig_keys.append((pos, (cid - pid) % 26))
            beau_keys.append((pos, (cid + pid) % 26))

        for mode, klist in (("vig/var", vig_keys), ("beau", beau_keys)):
            for p in range(1, max_p + 1):
                # Group by pos % p
                buckets: list[list[int]] = [[] for _ in range(p)]
                for pos, kv in klist:
                    buckets[pos % p].append(kv)
                sc = 0
                for b in buckets:
                    if not b:
                        continue
                    if len(b) == 1:
                        sc += 1
                    else:
                        sc += Counter(b).most_common(1)[0][1]
                if sc > best_crib:
                    best_crib = sc
                    best_aname = aname
                    best_mode = mode
                    best_p = p
                    best_key = [
                        Counter(b).most_common(1)[0][0] if b else 0 for b in buckets
                    ]

    return best_crib, best_aname, best_mode, best_p, best_key


def decrypt_inner_poly(mid: str, alpha: str, mode: str, key_ids: list[int]) -> str:
    pos_map = {ch: i for i, ch in enumerate(alpha)}
    p = len(key_ids)
    out: list[str] = []
    for i, ch in enumerate(mid):
        if ch == EXTRA_CHAR:
            out.append(EXTRA_CHAR)
            continue
        cid = pos_map[ch]
        k = key_ids[i % p]
        if mode == "vig/var":
            out.append(alpha[(cid - k) % 26])
        else:
            out.append(alpha[(k - cid) % 26])
    return "".join(out)


def run_part_c() -> dict:
    """Reverse-order fractionation: Inner Poly (p=1..15) -> Outer Trifid / 2x13 Bifid."""
    alpha_maps = []
    for aname, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        pm = {ch: i for i, ch in enumerate(alpha)}
        crib_pos_ids = sorted((pos, pm[ch]) for pos, ch in CRIB_CHARS.items())
        alpha_maps.append((aname, alpha, pm, crib_pos_ids))
    alpha_lookup = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

    # Build 27 alphabets: STD, KRYPTOS, + 25 Kryptos keywords
    grids_26: list[tuple[str, str]] = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]
    seen_g = {STD_ALPHABET, KRYPTOS_ALPHABET}
    for kw in KRYPTOS_KEYWORDS_25:
        g = make_keyed_alphabet(kw, STD_ALPHABET)
        if g not in seen_g:
            seen_g.add(g)
            grids_26.append((kw, g))

    # 1. Outer Trifid: 27 cubes x p in [3..20, 97]
    trifid_periods = list(range(3, 21)) + [97]
    trifid_outer_count = 0
    trifid_eval_count = 0
    trifid_best_crib = -1
    trifid_best_ioc = -1.0
    trifid_best_rec: dict | None = None
    trifid_exact_24 = 0

    for gname, g26 in grids_26:
        cube = g26 + EXTRA_CHAR
        for p_out in trifid_periods:
            mid = trifid_decrypt(K4_CIPHERTEXT, cube, p_out)
            trifid_outer_count += 1
            # 2 alphas x 3 modes (vig, var, beau) x 15 inner periods = 90 inner configs
            trifid_eval_count += 90
            sc, aname, mode, p_in, key_ids = best_inner_poly_cribs(mid, alpha_maps, max_p=15)
            if sc == TOTAL_CRIBS:
                trifid_exact_24 += 1
            if sc >= trifid_best_crib:
                pt = decrypt_inner_poly(mid, alpha_lookup[aname], mode, key_ids)
                alpha_only = "".join(c for c in pt if c != EXTRA_CHAR)
                ioc = index_of_coincidence(alpha_only) if len(alpha_only) >= 2 else 0.0
                if sc > trifid_best_crib or (sc == trifid_best_crib and ioc > trifid_best_ioc):
                    trifid_best_crib = sc
                    trifid_best_ioc = ioc
                    trifid_best_rec = {
                        "outer": f"TRIFID({gname}+#,p={p_out})",
                        "inner": f"{mode}({aname},p={p_in})",
                        "hash_in_mid": mid.count(EXTRA_CHAR),
                        "cribs": sc,
                        "ioc": ioc,
                        "pt": pt,
                    }

    # 2. Outer 2x13 Bifid: 27 grids x p in [2..20, 97] x modes
    bifid_periods = list(range(2, 21)) + [97]
    bifid_outer_count = 0
    bifid_eval_count = 0
    bifid_best_crib = -1
    bifid_best_ioc = -1.0
    bifid_best_rec: dict | None = None
    bifid_exact_24 = 0

    for gname, g26 in grids_26:
        for p_out in bifid_periods:
            mode_specs: list[tuple[str, int]] = [
                ("shift_col", 1),
                ("shift_row", 1),
                ("rev_col", 0),
                ("rev_row", 0),
            ]
            if p_out > 2:
                mode_specs.append(("shift_col", p_out - 1))
                mode_specs.append(("shift_row", p_out - 1))

            for bmode, sh in mode_specs:
                mid = rect_bifid_decrypt(K4_CIPHERTEXT, g26, p_out, bmode, sh)
                bifid_outer_count += 1
                bifid_eval_count += 90
                sc, aname, mode, p_in, key_ids = best_inner_poly_cribs(mid, alpha_maps, max_p=15)
                if sc == TOTAL_CRIBS:
                    bifid_exact_24 += 1
                if sc >= bifid_best_crib:
                    pt = decrypt_inner_poly(mid, alpha_lookup[aname], mode, key_ids)
                    ioc = index_of_coincidence(pt)
                    if sc > bifid_best_crib or (sc == bifid_best_crib and ioc > bifid_best_ioc):
                        bifid_best_crib = sc
                        bifid_best_ioc = ioc
                        bifid_best_rec = {
                            "outer": f"BIFID2x13({gname},p={p_out},{bmode},s={sh})",
                            "inner": f"{mode}({aname},p={p_in})",
                            "cribs": sc,
                            "ioc": ioc,
                            "pt": pt,
                        }

    best_crib = max(trifid_best_crib, bifid_best_crib)
    if trifid_best_crib > bifid_best_crib or (
        trifid_best_crib == bifid_best_crib and trifid_best_ioc >= bifid_best_ioc
    ):
        best_ioc = trifid_best_ioc
        best_rec = trifid_best_rec
    else:
        best_ioc = bifid_best_ioc
        best_rec = bifid_best_rec

    return {
        "trifid_outer_count": trifid_outer_count,
        "trifid_eval_count": trifid_eval_count,
        "trifid_best_crib": trifid_best_crib,
        "trifid_best_ioc": trifid_best_ioc,
        "trifid_best_rec": trifid_best_rec,
        "trifid_exact_24": trifid_exact_24,
        "bifid_outer_count": bifid_outer_count,
        "bifid_eval_count": bifid_eval_count,
        "bifid_best_crib": bifid_best_crib,
        "bifid_best_ioc": bifid_best_ioc,
        "bifid_best_rec": bifid_best_rec,
        "bifid_exact_24": bifid_exact_24,
        "tested": trifid_eval_count + bifid_eval_count,
        "crib_best": best_crib,
        "ioc_best": best_ioc,
        "best_rec": best_rec,
    }


# =============================================================================
# PART D: Outer Polyalphabetic -> Inner Four-Square
# =============================================================================
def build_outer_layers(ct: str) -> list[tuple[str, str]]:
    """Generate unique peeled intermediate ciphertexts matching H24's outer poly sweep."""
    layers: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(label: str, mid: str) -> None:
        if mid not in seen:
            seen.add(mid)
            layers.append((label, mid))

    for aname, alpha in (("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)):
        for shift in range(26):
            add(f"CAESAR({aname},s={shift})", vigenere_decrypt(ct, alpha[shift], alpha))
        rev = alpha[::-1]
        add(f"ATBASH({aname})", ct.translate(str.maketrans(alpha, rev)))

    for kw in OUTER_KEYWORDS:
        for aname, alpha in (("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)):
            add(f"VIG({aname},{kw})", vigenere_decrypt(ct, kw, alpha))
            add(f"BEAU({aname},{kw})", beaufort_decrypt(ct, kw, alpha))
            add(f"VAR({aname},{kw})", variant_beaufort_decrypt(ct, kw, alpha))

    return layers


def make_25_alphabet(base: str, omit: str) -> str:
    return "".join(ch for ch in base if ch != omit)


def foursquare_encrypt(
    pt: str, tl: str, br: str, k1: str, k2: str, offset: int = 0
) -> str:
    """Four-Square encryption (25-letter squares, 5x5)."""
    tl_pos = {ch: (i // 5, i % 5) for i, ch in enumerate(tl)}
    br_pos = {ch: (i // 5, i % 5) for i, ch in enumerate(br)}
    out = list(pt)
    for s in range(offset, len(pt) - 1, 2):
        r1, c1 = tl_pos[pt[s]]
        r2, c2 = br_pos[pt[s + 1]]
        out[s] = k1[r1 * 5 + c2]
        out[s + 1] = k2[r2 * 5 + c1]
    return "".join(out)


def foursquare_decrypt(
    ct: str, tl: str, br: str, k1: str, k2: str, offset: int = 0
) -> str:
    """Four-Square decryption (25-letter squares, 5x5)."""
    k1_pos = {ch: (i // 5, i % 5) for i, ch in enumerate(k1)}
    k2_pos = {ch: (i // 5, i % 5) for i, ch in enumerate(k2)}
    out = list(ct)
    for s in range(offset, len(ct) - 1, 2):
        r1, c2 = k1_pos[ct[s]]
        r2, c1 = k2_pos[ct[s + 1]]
        out[s] = tl[r1 * 5 + c1]
        out[s + 1] = br[r2 * 5 + c2]
    return "".join(out)


def check_foursquare_exact_constraints(
    mid: str, tl: str, br: str, offset: int, omit_char: str
) -> tuple[int, int, dict[int, str], dict[int, str]]:
    """Exact Four-Square cell-assignment check for fixed (TL, BR) over ALL 25! x 25! (K1, K2).

    Returns (conflicts, clean_digram_count, k1_fixed_cells, k2_fixed_cells) where:
      - k1_fixed_cells maps cell_idx (0..24) -> required CT char in K1
      - k2_fixed_cells maps cell_idx (0..24) -> required CT char in K2
    """
    tl_pos = {ch: (i // 5, i % 5) for i, ch in enumerate(tl)}
    br_pos = {ch: (i // 5, i % 5) for i, ch in enumerate(br)}

    k1_cell_to_ch: dict[int, str] = {}
    k1_ch_to_cell: dict[str, int] = {}
    k2_cell_to_ch: dict[int, str] = {}
    k2_ch_to_cell: dict[str, int] = {}

    conflicts = 0
    clean_count = 0

    for s in range(offset, N_LEN - 1, 2):
        if s in CRIB_CHARS and (s + 1) in CRIB_CHARS:
            p1, p2 = CRIB_CHARS[s], CRIB_CHARS[s + 1]
            if p1 == omit_char or p2 == omit_char:
                continue
            clean_count += 1
            c1, c2 = mid[s], mid[s + 1]
            r1, col1 = tl_pos[p1]
            r2, col2 = br_pos[p2]
            cell1 = r1 * 5 + col2
            cell2 = r2 * 5 + col1

            # Check K1 consistency
            if cell1 in k1_cell_to_ch and k1_cell_to_ch[cell1] != c1:
                conflicts += 1
            elif c1 in k1_ch_to_cell and k1_ch_to_cell[c1] != cell1:
                conflicts += 1
            else:
                k1_cell_to_ch[cell1] = c1
                k1_ch_to_cell[c1] = cell1

            # Check K2 consistency
            if cell2 in k2_cell_to_ch and k2_cell_to_ch[cell2] != c2:
                conflicts += 1
            elif c2 in k2_ch_to_cell and k2_ch_to_cell[c2] != cell2:
                conflicts += 1
            else:
                k2_cell_to_ch[cell2] = c2
                k2_ch_to_cell[c2] = cell2

    return conflicts, clean_count, k1_cell_to_ch, k2_cell_to_ch


def sa_foursquare(
    mid: str,
    tl: str,
    br: str,
    alpha25: str,
    offset: int,
    k1_fixed: dict[int, str],
    k2_fixed: dict[int, str],
    rng: random.Random,
    steps: int = 2500,
) -> tuple[int, float, float, str, str, str]:
    """Fast SA optimizing free cells of (K1, K2) for crib matches + English monogram/IoC score."""
    # Initialize K1 and K2 respecting fixed cells
    def init_square(fixed: dict[int, str]) -> tuple[list[str], list[int]]:
        sq = [""] * 25
        used = set(fixed.values())
        for cell, ch in fixed.items():
            sq[cell] = ch
        rem = [ch for ch in alpha25 if ch not in used]
        rng.shuffle(rem)
        free_cells = [i for i in range(25) if i not in fixed]
        for cell, ch in zip(free_cells, rem):
            sq[cell] = ch
        return sq, free_cells

    k1, free1 = init_square(k1_fixed)
    k2, free2 = init_square(k2_fixed)

    def eval_sq(sq1: list[str], sq2: list[str]) -> tuple[float, int, float, str]:
        pt = foursquare_decrypt(mid, tl, br, "".join(sq1), "".join(sq2), offset)
        cribs, _ = check_cribs(pt)
        ll = monogram_log_likelihood(pt)
        ioc = index_of_coincidence(pt)
        # Prioritize exact crib hits heavily, then English monogram + IoC
        score = cribs * 25.0 + ll + ioc * 200.0
        return score, cribs, ioc, pt

    cur_score, cur_cribs, cur_ioc, cur_pt = eval_sq(k1, k2)
    best_score, best_cribs, best_ioc, best_pt = cur_score, cur_cribs, cur_ioc, cur_pt
    best_k1, best_k2 = "".join(k1), "".join(k2)

    if len(free1) < 2 and len(free2) < 2:
        return best_cribs, best_ioc, best_score, best_pt, best_k1, best_k2

    t0, t1 = 15.0, 0.2
    for step in range(steps):
        temp = t0 * ((t1 / t0) ** (step / max(1, steps - 1)))
        choose_k1 = (len(free1) >= 2) and (len(free2) < 2 or rng.random() < 0.5)
        if choose_k1:
            a, b = rng.sample(free1, 2)
            k1[a], k1[b] = k1[b], k1[a]
        else:
            a, b = rng.sample(free2, 2)
            k2[a], k2[b] = k2[b], k2[a]

        sc, cr, ic, pt = eval_sq(k1, k2)
        delta = sc - cur_score
        if delta >= 0 or rng.random() < math.exp(delta / temp):
            cur_score, cur_cribs, cur_ioc, cur_pt = sc, cr, ic, pt
            if sc > best_score:
                best_score, best_cribs, best_ioc, best_pt = sc, cr, ic, pt
                best_k1, best_k2 = "".join(k1), "".join(k2)
        else:
            if choose_k1:
                k1[a], k1[b] = k1[b], k1[a]
            else:
                k2[a], k2[b] = k2[b], k2[a]

    return best_cribs, best_ioc, best_score, best_pt, best_k1, best_k2


def run_part_d() -> dict:
    """Outer Polyalphabetic -> Inner Four-Square on all <= 25 unique letter survivors."""
    layers = build_outer_layers(K4_CIPHERTEXT)
    survivors_25: list[tuple[str, str, set[str]]] = []
    for label, mid in layers:
        present = set(mid)
        if len(present) <= 25:
            missing = set(STD_ALPHABET) - present
            survivors_25.append((label, mid, missing))

    exact_checked = 0
    exact_zero_conflict = 0
    min_conflicts_clean11 = 999
    min_conflicts_any = 999
    candidate_cases: list[
        tuple[int, int, str, str, str, str, str, int, str, dict[int, str], dict[int, str]]
    ] = []
    kw_tested = 0
    sa_runs = 0

    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None

    # Prebuild top 12 Kryptos keywords for fixed (K1, K2) sweep on survivors
    kw_list_short = ["KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "SANBORN", "SCHEIDT",
                     "LANGLEY", "SHADOW", "LIGHT", "CLOCK", "BERLIN", "ENIGMA"]

    for label, mid, missing in survivors_25:
        omits = sorted(missing)
        for omit_ch in omits:
            std25 = make_25_alphabet(STD_ALPHABET, omit_ch)
            kry25 = make_25_alphabet(KRYPTOS_ALPHABET, omit_ch)
            base_pairs = (
                ("STD/STD", std25, std25),
                ("KRY/KRY", kry25, kry25),
                ("STD/KRY", std25, kry25),
                ("KRY/STD", kry25, std25),
            )
            for bname, tl25, br25 in base_pairs:
                for offset in (0, 1):
                    conflicts, clean_n, k1_fix, k2_fix = check_foursquare_exact_constraints(
                        mid, tl25, br25, offset, omit_ch
                    )
                    exact_checked += 1
                    if conflicts < min_conflicts_any:
                        min_conflicts_any = conflicts
                    if clean_n == 11 and conflicts < min_conflicts_clean11:
                        min_conflicts_clean11 = conflicts
                    if conflicts == 0 and clean_n == 11:
                        exact_zero_conflict += 1
                    if clean_n == 11 and conflicts <= 2:
                        candidate_cases.append(
                            (conflicts, clean_n, label, mid, bname, tl25, br25, offset, omit_ch, k1_fix, k2_fix)
                        )

            # Fixed Kryptos keyword (K1, K2) sweep (12 x 12 = 144 pairs x 2 offsets)
            kw_squares = [
                (kw, make_25_alphabet(make_keyed_alphabet(kw, STD_ALPHABET), omit_ch))
                for kw in kw_list_short
            ]
            for offset in (0, 1):
                for kw1, sq1 in kw_squares:
                    for kw2, sq2 in kw_squares:
                        pt = foursquare_decrypt(mid, std25, std25, sq1, sq2, offset)
                        cr, _ = check_cribs(pt)
                        kw_tested += 1
                        if cr >= best_crib:
                            ioc = index_of_coincidence(pt)
                            if cr > best_crib or (cr == best_crib and ioc > best_ioc):
                                best_crib = cr
                                best_ioc = ioc
                                best_rec = {
                                    "method": "fixed_kw",
                                    "outer": label,
                                    "omit": omit_ch,
                                    "base": "STD/STD",
                                    "offset": offset,
                                    "k1": kw1,
                                    "k2": kw2,
                                    "cribs": cr,
                                    "ioc": ioc,
                                    "pt": pt,
                                }

    # Sort lowest-conflict clean_n==11 cases and run fast SA on top 16
    candidate_cases.sort(key=lambda x: x[0])
    rng = random.Random(3404)
    sa_best_crib = -1
    sa_best_ioc = -1.0
    sa_best_rec: dict | None = None
    for conf, _cn, label, mid, bname, tl25, br25, offset, omit_ch, k1_fix, k2_fix in candidate_cases[:16]:
        # Run unconstrained SA (freeing all 25 cells) initialized via SA to see true max crib+English
        cr, ioc, sc, pt, sq1, sq2 = sa_foursquare(
            mid, tl25, br25, tl25, offset, k1_fix, k2_fix, rng, steps=1500
        )
        sa_runs += 1
        if cr > sa_best_crib or (cr == sa_best_crib and ioc > sa_best_ioc):
            sa_best_crib = cr
            sa_best_ioc = ioc
            sa_best_rec = {
                "method": f"SA(conf={conf})",
                "outer": label,
                "omit": omit_ch,
                "base": bname,
                "offset": offset,
                "k1": sq1,
                "k2": sq2,
                "cribs": cr,
                "ioc": ioc,
                "pt": pt,
            }

    return {
        "outer_total": len(layers),
        "survivors_25_count": len(survivors_25),
        "survivors_25_labels": [lbl for lbl, _, _ in survivors_25],
        "exact_checked": exact_checked,
        "exact_zero_conflict": exact_zero_conflict,
        "min_conflicts_clean11": min_conflicts_clean11,
        "min_conflicts_any": min_conflicts_any,
        "kw_tested": kw_tested,
        "sa_runs": sa_runs,
        "tested": exact_checked + kw_tested + sa_runs,
        "kw_best_crib": best_crib,
        "kw_best_ioc": best_ioc,
        "kw_best_rec": best_rec,
        "sa_best_crib": sa_best_crib,
        "sa_best_ioc": sa_best_ioc,
        "sa_best_rec": sa_best_rec,
    }


# =============================================================================
# Roundtrip Self-Tests
# =============================================================================
def run_self_tests() -> None:
    rng = random.Random(12345)
    sample97 = "".join(rng.choice(STD_ALPHABET) for _ in range(97))
    # Embed K4 cribs into sample97 for end-to-end solver verification
    s_list = list(sample97)
    for pos, ch in CRIB_CHARS.items():
        s_list[pos] = ch
    sample_crib = "".join(s_list)

    # 1. Slidefair roundtrip (both modes, both alphas, both offsets, swapped & normal, same-col hit)
    for alpha in (STD_ALPHABET, KRYPTOS_ALPHABET):
        for mode in ("vigenere", "beaufort"):
            for swapped in (False, True):
                for offset in (0, 1):
                    key = [0, 3, 7, 13, 25]
                    ct = slidefair_encrypt(sample97, key, alpha, mode, offset, swapped)
                    pt = slidefair_decrypt(ct, key, alpha, mode, offset, swapped)
                    assert pt == sample97, f"Slidefair roundtrip failed: {mode} {offset} {swapped}"
    # Explicit same-column check for Slidefair
    c_sc = slidefair_pair_encrypt(5, (5 + 3) % 26, 3, "vigenere", False)
    assert c_sc == (6, 9)
    assert slidefair_pair_decrypt(c_sc[0], c_sc[1], 3, "vigenere", False) == (5, 8)

    # 2. Portax roundtrip (reciprocity across both variants, pairings, alphas, offsets)
    for alpha in (STD_ALPHABET, KRYPTOS_ALPHABET):
        for variant in ("aca", "fixed_top"):
            tables = build_portax_tables(alpha, variant)
            for pairing in ("adjacent", "vertical"):
                for offset in (0, 1):
                    ks = [0, 4, 7, 11, 2]
                    ct = portax_transform(sample97, ks, alpha, tables, pairing, offset)
                    pt = portax_transform(ct, ks, alpha, tables, pairing, offset)
                    assert pt == sample97, f"Portax roundtrip failed: {variant} {pairing} {offset}"

    # 3. Reverse-Order Fractionation roundtrip (Inner Vig -> Outer Trifid / 2x13 Bifid)
    cube = KRYPTOS_ALPHABET + EXTRA_CHAR
    mid_vig = vigenere_encrypt(sample_crib, "PALIMPSEST", KRYPTOS_ALPHABET)
    ct_tri = trifid_encrypt(mid_vig, cube, 7)
    rec_mid = trifid_decrypt(ct_tri, cube, 7)
    assert rec_mid == mid_vig, "Trifid roundtrip failed"
    alpha_maps = [
        ("STD", STD_ALPHABET, {c: i for i, c in enumerate(STD_ALPHABET)}, CRIB_ITEMS),
        (
            "KRYPTOS",
            KRYPTOS_ALPHABET,
            {c: i for i, c in enumerate(KRYPTOS_ALPHABET)},
            sorted((p, KRYPTOS_ALPHABET.index(ch)) for p, ch in CRIB_CHARS.items()),
        ),
    ]
    sc_tri, _, _, _, _ = best_inner_poly_cribs(rec_mid, alpha_maps, max_p=15)
    assert sc_tri == TOTAL_CRIBS, f"Reverse Trifid solver expected 24, got {sc_tri}"

    for bmode in ("shift_col", "shift_row", "rev_col", "rev_row"):
        ct_bi = rect_bifid_encrypt(mid_vig, KRYPTOS_ALPHABET, 9, bmode, shift=2)
        rec_bi = rect_bifid_decrypt(ct_bi, KRYPTOS_ALPHABET, 9, bmode, shift=2)
        assert rec_bi == mid_vig, f"2x13 Bifid roundtrip failed: {bmode}"
    sc_bi, _, _, _, _ = best_inner_poly_cribs(rec_bi, alpha_maps, max_p=15)
    assert sc_bi == TOTAL_CRIBS, f"Reverse 2x13 Bifid solver expected 24, got {sc_bi}"

    # 4. Four-Square roundtrip + exact constraint check
    std25 = make_25_alphabet(STD_ALPHABET, "J")
    k1 = make_25_alphabet(make_keyed_alphabet("PALIMPSEST", STD_ALPHABET), "J")
    k2 = make_25_alphabet(make_keyed_alphabet("ABSCISSA", STD_ALPHABET), "J")
    sample25 = sample_crib.replace("J", "I")
    for offset in (0, 1):
        ct_fs = foursquare_encrypt(sample25, std25, std25, k1, k2, offset)
        pt_fs = foursquare_decrypt(ct_fs, std25, std25, k1, k2, offset)
        assert pt_fs == sample25, f"Four-Square roundtrip failed: offset={offset}"
        conf, clean_n, _, _ = check_foursquare_exact_constraints(
            ct_fs, std25, std25, offset, "J"
        )
        assert conf == 0 and clean_n == 11, f"Four-Square exact check failed: {conf}, {clean_n}"


def main() -> None:
    t0 = time.perf_counter()
    print("=== H34: Slidefair, Portax, Reverse-Order Fractionation, Outer-Sub -> Four-Square ===")
    run_self_tests()
    print("[PASS] All roundtrip & solver self-tests passed (Slidefair, Portax, Rev-Trifid, Rev-2x13-Bifid, Four-Square).")

    t_a = time.perf_counter()
    res_a = run_part_a()
    dt_a = time.perf_counter() - t_a
    print(f"\n--- Part A: ACA Slidefair ({dt_a:.2f}s) ---")
    print(f"Tested configs (exact optimal over 26^p): {res_a['tested']}")
    print(f"Best periodic (p=1..20): crib_best={res_a['crib_best']}/24, ioc={res_a['ioc_best']:.5f}")
    if res_a["best_rec"]:
        r = res_a["best_rec"]
        print(
            f"  Best rec: {r['mode']}({r['alpha']}, swapped={r['swapped']}, offset={r['offset']}, "
            f"p={r['period']}, key={r['key']})"
        )
    print("  Arbitrary non-periodic (p=48) impossible-pair check (standard ACA Slidefair):")
    for item in res_a["nonperiodic_summary"]:
        print(
            f"    {item['mode']:8s} {item['alpha']:7s} off={item['offset']}: "
            f"possible_complete={item['possible_complete_pairs']}/{item['total_complete_pairs']}, "
            f"max_cribs={item['max_nonperiodic_cribs']}/24"
        )

    t_b = time.perf_counter()
    res_b = run_part_b()
    dt_b = time.perf_counter() - t_b
    print(f"\n--- Part B: ACA Portax ({dt_b:.2f}s) ---")
    print(f"Tested configs (exact optimal over 13^p): {res_b['tested']}")
    print(f"Best periodic (p=1..20): crib_best={res_b['crib_best']}/24, ioc={res_b['ioc_best']:.5f}")
    if res_b["best_rec"]:
        r = res_b["best_rec"]
        print(
            f"  Best rec: {r['variant']} {r['pairing']}({r['alpha']}, offset={r['offset']}, "
            f"p={r['period']}, shifts={r['key_shifts']})"
        )
    print("  Arbitrary non-periodic (p=48, adjacent ACA Portax):")
    for item in res_b["nonperiodic_summary"]:
        print(
            f"    {item['alpha']:7s} off={item['offset']}: max_cribs={item['max_nonperiodic_cribs']}/24"
        )

    t_c = time.perf_counter()
    res_c = run_part_c()
    dt_c = time.perf_counter() - t_c
    print(f"\n--- Part C: Reverse-Order Fractionation ({dt_c:.2f}s) ---")
    print(
        f"Outer Trifid: {res_c['trifid_outer_count']} outer x 90 inner = {res_c['trifid_eval_count']} evals, "
        f"exact_24={res_c['trifid_exact_24']}, crib_best={res_c['trifid_best_crib']}/24, "
        f"ioc={res_c['trifid_best_ioc']:.5f}"
    )
    if res_c["trifid_best_rec"]:
        r = res_c["trifid_best_rec"]
        print(f"  Best Trifid: {r['outer']} <- {r['inner']} (# in mid={r['hash_in_mid']})")
    print(
        f"Outer 2x13 Bifid: {res_c['bifid_outer_count']} outer x 90 inner = {res_c['bifid_eval_count']} evals, "
        f"exact_24={res_c['bifid_exact_24']}, crib_best={res_c['bifid_best_crib']}/24, "
        f"ioc={res_c['bifid_best_ioc']:.5f}"
    )
    if res_c["bifid_best_rec"]:
        r = res_c["bifid_best_rec"]
        print(f"  Best 2x13 Bifid: {r['outer']} <- {r['inner']}")

    t_d = time.perf_counter()
    res_d = run_part_d()
    dt_d = time.perf_counter() - t_d
    print(f"\n--- Part D: Outer Polyalphabetic -> Inner Four-Square ({dt_d:.2f}s) ---")
    print(
        f"Outer layers: {res_d['outer_total']}, <=25-letter survivors: {res_d['survivors_25_count']}"
    )
    print(
        f"Exact Four-Square checks: {res_d['exact_checked']}, zero-conflict (clean11): {res_d['exact_zero_conflict']}, "
        f"min_conflicts(clean11)={res_d['min_conflicts_clean11']}, min_conflicts(any)={res_d['min_conflicts_any']}"
    )
    print(
        f"Fixed Kryptos-kw (K1,K2) sweep: {res_d['kw_tested']} tested, "
        f"crib_best={res_d['kw_best_crib']}/24, ioc={res_d['kw_best_ioc']:.5f}"
    )
    if res_d["kw_best_rec"]:
        r = res_d["kw_best_rec"]
        print(
            f"  Best kw: outer={r['outer']}, omit={r['omit']}, off={r['offset']}, "
            f"k1={r['k1']}, k2={r['k2']}"
        )
    print(
        f"Exact-constrained SA runs: {res_d['sa_runs']}, "
        f"sa_crib_best={res_d['sa_best_crib']}/24, sa_ioc={res_d['sa_best_ioc']:.5f}"
    )
    if res_d["sa_best_rec"]:
        r = res_d["sa_best_rec"]
        print(
            f"  Best SA: outer={r['outer']}, base={r['base']}, omit={r['omit']}, off={r['offset']}, "
            f"cribs={r['cribs']}/24, ioc={r['ioc']:.5f}"
        )
        print(f"  Best SA PT: {r['pt']}")

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"] + res_d["tested"]
    dt_total = time.perf_counter() - t0
    print(f"\n=== H34 SUMMARY ({dt_total:.2f}s total) ===")
    print(f"Total evaluations: {total_tested}")
    print(
        f"Part A (Slidefair p=1..20): crib_best={res_a['crib_best']}/24, ioc={res_a['ioc_best']:.5f}"
    )
    print(
        f"Part B (Portax p=1..20):    crib_best={res_b['crib_best']}/24, ioc={res_b['ioc_best']:.5f}"
    )
    print(
        f"Part C (Rev-Fractionation): crib_best={res_c['crib_best']}/24, ioc={res_c['ioc_best']:.5f}"
    )
    print(
        f"Part D (Outer->4-Square):   kw_crib_best={res_d['kw_best_crib']}/24 (ioc={res_d['kw_best_ioc']:.5f}), "
        f"sa_crib_best={res_d['sa_best_crib']}/24 (ioc={res_d['sa_best_ioc']:.5f})"
    )


if __name__ == "__main__":
    main()
