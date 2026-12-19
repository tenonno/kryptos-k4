"""Experiment H51: Book-Free Running Key x Transposition over Quagmire III/IV
Keyed Tableaux & Non-Standard Physical Tableau Extraction.

Two untouched frontiers extending H46's book-free English 2nd-order Markov
(Unigram + Bigram + Trigram) keystream detector and physical tableau analysis:

  Part A — Book-Free Unknown-Book Running Key over Quagmire III / IV x Transposition:
    * 15 distinct Kryptos-themed keyed alphabets -> 15 x 15 = 225 (A_P, A_C)
      Quagmire III (A_P == A_C, 15) and Quagmire IV (A_P != A_C, 210) tableaux.
    * ~2,326 unique transpositions:
        - Identity (no transposition)
        - All Columnar transpositions w=2..6 (all 872 permutations, fwd & inv)
        - K3 matrix routes & double rotations (7x14, 14x7, 9x11, 11x9, 10x10)
        - Kryptos-themed keyword columnar transpositions w=7..14 (STD & KRYPTOS)
    * 3 polyalphabetic modes (Vigenere, Beaufort, Variant Beaufort)
    * 2 composition orders (RK->Trans and Trans->RK)
    * 2 key-column readout conventions:
        - Standard Quagmire III/IV (key letter read in A_C)
        - Physical Kryptos Tableau readout (key letter read in STD A..Z)
    * Calibrated against real 13+11 English (K2/K3/Howard Carter), synthetic
      Quagmire IV roundtrip injections, and a full Shuffled-K4 Null Control.

  Part B — Non-Standard Physical Tableau Extraction (28x31 Right-Side KRYPTOS Tableau):
    * Exact physical 28-row right-side KRYPTOS tableau (Header + Rows A..Z + Footer),
      tested BOTH without and with the famous physical extra 'L' on Row 'N'
      (32 chars on Row N), plus the pure 26x30 body tableau.
    * Extraction geometries generating 97-char keystreams:
        1) Variable step vectors (dr, dc) in [-3..3] x [-3..3] \\ {(0,0)}
           (covers diagonals, anti-diagonals, all 8 knight's moves, and slopes)
           from every cell (r0, c0), both toroidal wrap and bounce/reflect.
        2) Spirals (inward/outward from corners & expanding centered spirals
           CW/CCW from every cell).
        3) Progressive-row / progressive-col shifts & boustrophedon (snake)
           and diagonal zig-zag extractions.
        4) Flattened row-major & col-major strided extractions (strides 1..35).
    * Evaluated across STD & KRYPTOS x Vigenere / Beaufort / Variant Beaufort
      (both forward and reversed keystream), scoring exact crib matches (/24)
      and full 97-char IoC + English trigram score.

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)
from k4.k123 import decrypt_k2, decrypt_k3_steps
from k4.stats import ENGLISH_FREQ

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS: list[int] = list(range(21, 34)) + list(range(63, 74))
CRIB_POS_ARR = np.array(CRIB_POS, dtype=np.int32)
CRIB_PT_STR: str = "".join(CRIB_CHARS[i] for i in CRIB_POS)
assert CRIB_PT_STR == "EASTNORTHEASTBERLINCLOCK"
assert len(CRIB_POS) == 24

MODES: tuple[str, ...] = ("vig", "beau", "var")

# =============================================================================
# 15 Distinct Kryptos Keyed Alphabets
# =============================================================================

KEYED_ALPHA_NAMES: list[tuple[str, str]] = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
    ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
    ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
    ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
    ("EASTNORTHEAST", make_keyed_alphabet("EASTNORTHEAST")),
    ("SHADOW", make_keyed_alphabet("SHADOW")),
    ("IQLUSION", make_keyed_alphabet("IQLUSION")),
    ("DESPARATLY", make_keyed_alphabet("DESPARATLY")),
    ("ANTIPODES", make_keyed_alphabet("ANTIPODES")),
    ("SANBORN", make_keyed_alphabet("SANBORN")),
    ("SCHEIDT", make_keyed_alphabet("SCHEIDT")),
    ("LANGLEY", make_keyed_alphabet("LANGLEY")),
    ("WELTZEITUHR", make_keyed_alphabet("WELTZEITUHR")),
    ("INTERPRETATU", make_keyed_alphabet("INTERPRETATU")),
]
assert len(KEYED_ALPHA_NAMES) == 15
assert len({a for _, a in KEYED_ALPHA_NAMES}) == 15, "All 15 keyed alphabets must be distinct"

# =============================================================================
# Real English 2nd-Order Markov (Unigram + Bigram + Trigram) Scorer (from H46)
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

TOP_TRIGRAMS: list[tuple[str, float]] = [
    ("THE", 1.81), ("AND", 0.73), ("ING", 0.72), ("ENT", 0.42), ("ION", 0.42),
    ("HER", 0.36), ("FOR", 0.34), ("THA", 0.33), ("NTH", 0.33), ("INT", 0.32),
    ("ERE", 0.31), ("TIO", 0.31), ("TER", 0.30), ("EST", 0.28), ("ERS", 0.28),
    ("ATI", 0.26), ("HAT", 0.26), ("ATE", 0.25), ("ALL", 0.25), ("ETH", 0.24),
    ("HES", 0.24), ("VER", 0.24), ("HIS", 0.24), ("OFT", 0.22), ("ITH", 0.21),
    ("FTH", 0.21), ("STH", 0.21), ("OTH", 0.21), ("RES", 0.21), ("ONT", 0.20),
    ("DTH", 0.20), ("ARE", 0.20), ("REA", 0.19), ("EAR", 0.19), ("WAS", 0.19),
    ("SIN", 0.19), ("STO", 0.19), ("TTH", 0.19), ("STA", 0.19), ("THI", 0.19),
    ("TIN", 0.18), ("TED", 0.18), ("WIT", 0.18), ("SAN", 0.18), ("EDI", 0.18),
    ("RTH", 0.18), ("EVE", 0.18), ("CON", 0.18), ("COM", 0.18), ("ONE", 0.17),
    ("OUR", 0.17), ("PRO", 0.17), ("YOU", 0.17), ("NOT", 0.17), ("ORT", 0.17),
    ("AVE", 0.17), ("MEN", 0.17), ("NDE", 0.17), ("ONS", 0.17), ("STR", 0.16),
    ("OUT", 0.16), ("IST", 0.16), ("INE", 0.16), ("OME", 0.16), ("MAN", 0.16),
    ("PER", 0.16), ("DIN", 0.16), ("NCE", 0.16), ("IVE", 0.16), ("ART", 0.16),
    ("ILL", 0.15), ("ESS", 0.15), ("IND", 0.15), ("ROM", 0.15), ("FRO", 0.15),
    ("HAV", 0.15), ("HIN", 0.15), ("HEN", 0.15), ("ORE", 0.15), ("LES", 0.15),
    ("AIN", 0.15), ("UND", 0.15), ("EAS", 0.15), ("CAN", 0.15), ("TRA", 0.14),
    ("TOR", 0.14), ("RAT", 0.14), ("PRE", 0.14), ("WHO", 0.14), ("ANT", 0.14),
    ("CTI", 0.14), ("BLE", 0.14), ("DIS", 0.14), ("ECT", 0.14), ("END", 0.14),
    ("USE", 0.14), ("DER", 0.14), ("PAR", 0.14), ("BUT", 0.14), ("AGE", 0.13),
    ("HAS", 0.13), ("WHI", 0.13), ("HIC", 0.13), ("ICH", 0.13), ("RED", 0.13),
    ("MOR", 0.13), ("SEN", 0.13), ("AST", 0.13), ("SER", 0.13), ("RAN", 0.13),
    ("SIO", 0.13), ("TAN", 0.13), ("WER", 0.13), ("NES", 0.13), ("OUS", 0.13),
    ("LAN", 0.13), ("CAL", 0.13), ("TEN", 0.13), ("LAT", 0.12), ("LIN", 0.12),
    ("PRI", 0.12), ("NAL", 0.12), ("NAT", 0.12), ("ANG", 0.12), ("NOR", 0.12),
    ("BER", 0.12), ("ERA", 0.12), ("SHE", 0.12), ("ANS", 0.12), ("TIC", 0.12),
    ("ICA", 0.12), ("ACE", 0.12), ("ACT", 0.12), ("INS", 0.12), ("MIN", 0.12),
    ("POS", 0.12), ("REC", 0.12), ("INC", 0.12), ("DES", 0.12), ("LOW", 0.11),
    ("WOR", 0.11), ("OLD", 0.11), ("NEW", 0.11), ("DAY", 0.11), ("WAY", 0.11),
    ("MAY", 0.11), ("ANY", 0.11), ("NOW", 0.11), ("TWO", 0.11),
]


def build_language_model() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_uni = np.array([ENGLISH_FREQ[ch] for ch in STD_ALPHABET], dtype=np.float64)
    p_uni /= p_uni.sum()
    uni_lp = np.log(p_uni)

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

    p_tri = np.zeros((26, 26, 26), dtype=np.float64)
    in_tri = np.zeros((26, 26, 26), dtype=bool)
    for tg, pct in TOP_TRIGRAMS:
        a, b, c = ord(tg[0]) - 65, ord(tg[1]) - 65, ord(tg[2]) - 65
        if not in_tri[a, b, c]:
            p_tri[a, b, c] = pct / 100.0
            in_tri[a, b, c] = True
    rem_tri = max(1.0 - p_tri.sum(), 0.10)
    back_tri = p_bi[:, :, None] * p_bi_cond[None, :, :] + 1e-7
    back_tri[in_tri] = 0.0
    p_tri[~in_tri] = rem_tri * back_tri[~in_tri] / back_tri.sum()
    p_tri /= p_tri.sum()

    p_tri_cond = p_tri / p_tri.sum(axis=2, keepdims=True)
    tri_cond_lp = np.log(np.maximum(p_tri_cond, 1e-9))

    return (
        uni_lp.astype(np.float32),
        bi_cond_lp.astype(np.float32),
        tri_cond_lp.astype(np.float32),
    )


UNI_LP, BI_COND_LP, TRI_COND_LP = build_language_model()
MU_UNI = float(UNI_LP.mean())
VAR_UNI = float(UNI_LP.var())
MU_BI = float(BI_COND_LP.mean())
VAR_BI = float(BI_COND_LP.var())
MU_TRI = float(TRI_COND_LP.mean())
VAR_TRI = float(TRI_COND_LP.var())


def score_13_11_batch(k_arr: np.ndarray) -> np.ndarray:
    ll = (
        UNI_LP[k_arr[:, 0]]
        + BI_COND_LP[k_arr[:, 0], k_arr[:, 1]]
        + TRI_COND_LP[k_arr[:, 0:11], k_arr[:, 1:12], k_arr[:, 2:13]].sum(axis=1)
        + UNI_LP[k_arr[:, 13]]
        + BI_COND_LP[k_arr[:, 13], k_arr[:, 14]]
        + TRI_COND_LP[k_arr[:, 13:22], k_arr[:, 14:23], k_arr[:, 15:24]].sum(axis=1)
    )
    return ll / 24.0


def score_text_ll(text: str) -> float:
    a = np.array([ord(c) - 65 for c in text], dtype=np.int32)
    if len(a) < 3:
        return float(UNI_LP[a].mean())
    total = float(UNI_LP[a[0]] + BI_COND_LP[a[0], a[1]] + TRI_COND_LP[a[:-2], a[1:-1], a[2:]].sum())
    return total / len(a)


# =============================================================================
# Transposition Suite (~2,326 transpositions)
# =============================================================================

KRYPTOS_KEYWORDS_7_14: list[str] = [
    # Length 7
    "KRYPTOS", "SANBORN", "SCHEIDT", "LANGLEY", "SHADOWS", "COMPASS",
    "PYRAMID", "PHARAOH", "MYSTERY", "ENIGMAS", "CIPHERS", "TABLEAU",
    # Length 8
    "ABSCISSA", "ILLUSION", "IQLUSION", "MAGNETIC", "VIRGINIA",
    "TREASURE", "POLYBIUS", "VIGENERE", "BEAUFORT", "QUESTION",
    "CHAMBERS", "LOCATION", "DESPERAT", "SHADOWED",
    # Length 9
    "NORTHEAST", "INVISIBLE", "ANTIPODES", "SCULPTURE", "COMPASSES",
    "LABYRINTH", "CLOCKWORK", "LODESTONE", "WORLDTIME",
    # Length 10
    "PALIMPSEST", "DESPARATLY", "PASSAGEWAY", "CIPHERTEXT",
    "ALEXANDRIA", "LONGITUDES", "BERLINWALL", "KRYPTOSKRY",
    # Length 11
    "BERLINCLOCK", "LUCIDMEMORY", "UNDERGROUND", "WELTZEITUHR",
    "TUTANKHAMUN", "COORDINATES", "INFORMATION",
    # Length 12
    "INTERPRETATU", "SHADOWFORCES", "HOWARDCARTER", "HIEROGLYPHIC",
    "SLOWLYDESPAR",
    # Length 13
    "EASTNORTHEAST", "VALLEYOFKINGS", "MAGNETICFIELD",
    # Length 14
    "ALEXANDERPLATZ", "KRYPTOSKRYPTOS", "BETWEENSHADOWS", "INVISIBLEFORCE",
]


def invert_perm(pi: list[int]) -> list[int]:
    inv = [0] * len(pi)
    for j, src in enumerate(pi):
        inv[src] = j
    return inv


def columnar_pi(width: int, col_order: tuple[int, ...], length: int = N) -> list[int]:
    q, r = divmod(length, width)
    pi: list[int] = []
    for col in col_order:
        col_len = q + (1 if col < r else 0)
        for row in range(col_len):
            pi.append(row * width + col)
    return pi


def keyword_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> tuple[int, ...]:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return tuple(sorted(range(len(keyword)), key=lambda i: (idx[keyword[i]], i)))


def _spiral_coords(h: int, w: int, clockwise: bool = True) -> list[tuple[int, int]]:
    top, bottom, left, right = 0, h - 1, 0, w - 1
    coords: list[tuple[int, int]] = []
    if clockwise:
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                coords.append((top, c))
            top += 1
            for r in range(top, bottom + 1):
                coords.append((r, right))
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((bottom, c))
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, left))
                left += 1
    else:
        while top <= bottom and left <= right:
            for r in range(top, bottom + 1):
                coords.append((r, left))
            left += 1
            for c in range(left, right + 1):
                coords.append((bottom, c))
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, right))
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((top, c))
                top += 1
    return coords


def grid_routes(h: int, w: int) -> dict[str, list[tuple[int, int]]]:
    routes: dict[str, list[tuple[int, int]]] = {}
    routes["rot90_cw"] = [(r, c) for c in range(w) for r in range(h - 1, -1, -1)]
    routes["rot90_ccw"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h)]
    routes["rot180"] = [(r, c) for r in range(h - 1, -1, -1) for c in range(w - 1, -1, -1)]
    routes["col_tb_lr"] = [(r, c) for c in range(w) for r in range(h)]
    routes["col_bt_rl"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h - 1, -1, -1)]
    routes["snake_row_lr"] = [
        (r, c) for r in range(h) for c in (range(w) if r % 2 == 0 else range(w - 1, -1, -1))
    ]
    routes["snake_row_rl"] = [
        (r, c) for r in range(h) for c in (range(w - 1, -1, -1) if r % 2 == 0 else range(w))
    ]
    routes["snake_col_tb"] = [
        (r, c) for c in range(w) for r in (range(h) if c % 2 == 0 else range(h - 1, -1, -1))
    ]
    routes["snake_col_bt"] = [
        (r, c) for c in range(w) for r in (range(h - 1, -1, -1) if c % 2 == 0 else range(h))
    ]
    sp_cw = _spiral_coords(h, w, clockwise=True)
    sp_ccw = _spiral_coords(h, w, clockwise=False)
    routes["spiral_cw_in"] = sp_cw
    routes["spiral_ccw_in"] = sp_ccw
    routes["spiral_cw_out"] = list(reversed(sp_cw))
    routes["spiral_ccw_out"] = list(reversed(sp_ccw))
    diag1: list[tuple[int, int]] = []
    diag_zz: list[tuple[int, int]] = []
    for s in range(h + w - 1):
        d = [(r, s - r) for r in range(max(0, s - w + 1), min(h, s + 1))]
        diag1.extend(d)
        diag_zz.extend(d if s % 2 == 0 else reversed(d))
    routes["diag_tl_br"] = diag1
    routes["diag_zigzag"] = diag_zz
    diag2: list[tuple[int, int]] = []
    for diff in range(-(w - 1), h):
        for r in range(h):
            c = r - diff
            if 0 <= c < w:
                diag2.append((r, c))
    routes["diag_anti"] = diag2
    return routes


def route_pi(
    h: int,
    w: int,
    coords: list[tuple[int, int]],
    pad_pos: str = "end",
    length: int = N,
) -> list[int]:
    total = h * w
    pad = total - length
    cells = (
        list(range(length)) + [-1] * pad
        if pad_pos == "end"
        else [-1] * pad + list(range(length))
    )
    return [cells[r * w + c] for r, c in coords if cells[r * w + c] != -1]


def build_transposition_suite() -> tuple[list[str], list[list[int]]]:
    """Build ~2,326 unique transpositions:
      - Identity
      - Columnar w=2..6 (all 872 perms, fwd & inv)
      - Kryptos keywords w=7..14 (STD & KRYPTOS, fwd & inv)
      - K3 matrix routes & double rotations
    """
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(desc: str, sigma: list[int]) -> None:
        t = tuple(sigma)
        if t not in seen:
            seen.add(t)
            descs.append(desc)
            sigmas.append(sigma)

    # 1. Identity (pure Quagmire III/IV running key without transposition)
    add("identity", list(range(N)))

    # 2. All Columnar w=2..6 (2!+3!+4!+5!+6! = 872 perms, fwd & inv)
    for w in range(2, 7):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm)
            add(f"col_w{w}_fwd_{perm}", invert_perm(pi))
            add(f"col_w{w}_inv_{perm}", pi)

    # 3. Kryptos keywords w=7..14 (STD & KRYPTOS, fwd & inv)
    for kw in KRYPTOS_KEYWORDS_7_14:
        for aname, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
            order = keyword_col_order(kw, alpha)
            pi = columnar_pi(len(kw), order)
            add(f"kw_{kw}_{aname}_fwd", invert_perm(pi))
            add(f"kw_{kw}_{aname}_inv", pi)

    # 4. K3 matrix routes & double rotations
    shapes = [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]
    for h, w in shapes:
        routes = grid_routes(h, w)
        for pad_pos in ("end", "start"):
            for rname, coords in routes.items():
                pi = route_pi(h, w, coords, pad_pos=pad_pos)
                add(f"grid_{h}x{w}_{pad_pos}_{rname}_fwd", invert_perm(pi))
                add(f"grid_{h}x{w}_{pad_pos}_{rname}_inv", pi)

    paired = [
        ((7, 14), (14, 7)),
        ((9, 11), (11, 9)),
        ((10, 10), (10, 10)),
    ]
    for (h1, w1), (h2, w2) in paired:
        r1 = grid_routes(h1, w1)
        r2 = grid_routes(h2, w2)
        for pad_pos in ("end", "start"):
            for d1 in ("rot90_cw", "rot90_ccw"):
                pi1 = route_pi(h1, w1, r1[d1], pad_pos=pad_pos)
                for d2 in ("rot90_cw", "rot90_ccw"):
                    pi2 = route_pi(h2, w2, r2[d2], pad_pos=pad_pos)
                    comp = [pi1[j] for j in pi2]
                    add(f"k3dbl_{h1}x{w1}_{d1}__{h2}x{w2}_{d2}_{pad_pos}_fwd", invert_perm(comp))
                    add(f"k3dbl_{h1}x{w1}_{d1}__{h2}x{w2}_{d2}_{pad_pos}_inv", comp)

    return descs, sigmas


# =============================================================================
# Real English Calibration Corpus (K2 + K3 + Howard Carter 1923)
# =============================================================================

CARTER_EXCERPT = re.sub(
    r"[^A-Z]",
    "",
    (
        "SLOWLY DESPARATLY SLOWLY THE REMAINS OF PASSAGE DEBRIS THAT ENCUMBERED "
        "THE LOWER PART OF THE DOORWAY WAS REMOVED WITH TREMBLING HANDS I MADE "
        "A TINY BREACH IN THE UPPER LEFTHAND CORNER AND THEN WIDENING THE HOLE "
        "A LITTLE I INSERTED THE CANDLE AND PEERED IN THE HOT AIR ESCAPING FROM "
        "THE CHAMBER CAUSED THE FLAME TO FLICKER BUT PRESENTLY DETAILS OF THE ROOM "
        "WITHIN EMERGED FROM THE MIST STRANGE ANIMALS STATUES AND GOLD EVERYWHERE "
        "THE GLINT OF GOLD FOR THE MOMENT AN ETERNITY IT MUST HAVE SEEMED TO THE "
        "OTHERS STANDING BY I WAS STRUCK DUMB WITH AMAZEMENT AND WHEN LORD CARNARVON "
        "UNABLE TO STAND THE SUSPENSE ANY LONGER INQUIRED ANXIOUSLY CAN YOU SEE "
        "ANYTHING IT WAS ALL I COULD DO TO GET OUT THE WORDS YES WONDERFUL THINGS "
        "THEN WIDENING THE HOLE A LITTLE FURTHER SO THAT WE BOTH COULD SEE WE "
        "INSERTED AN ELECTRIC TORCH THE FIRST IMPRESSION OF WHICH SUGGESTED THE "
        "PROPERTY ROOM OF AN OPERA HOUSE OF A VANISHED CIVILIZATION"
    ).upper(),
)


def calibrate_english_vs_random() -> dict:
    k2_pt = re.sub(r"[^A-Z]", "", decrypt_k2().upper())
    k3_pt = re.sub(r"[^A-Z]", "", decrypt_k3_steps()["plaintext"].upper())
    sources = [("K2", k2_pt), ("K3", k3_pt), ("CARTER", CARTER_EXCERPT)]

    eng_arrays: list[list[int]] = []
    for _, txt in sources:
        for off in range(0, len(txt) - 53):
            s1 = txt[off : off + 13]
            s2 = txt[off + 42 : off + 53]
            eng_arrays.append([ord(c) - 65 for c in (s1 + s2)])

    eng_mat = np.array(eng_arrays, dtype=np.int32)
    eng_scores = score_13_11_batch(eng_mat)

    rng = np.random.default_rng(42)
    rand_mat = rng.integers(0, 26, size=(100_000, 24), dtype=np.int32)
    rand_scores = score_13_11_batch(rand_mat)

    return {
        "n_eng": len(eng_scores),
        "eng_mean": float(eng_scores.mean()),
        "eng_median": float(np.median(eng_scores)),
        "eng_p05": float(np.percentile(eng_scores, 5)),
        "eng_min": float(eng_scores.min()),
        "eng_max": float(eng_scores.max()),
        "rand_mean": float(rand_scores.mean()),
        "rand_std": float(rand_scores.std()),
        "rand_p999": float(np.percentile(rand_scores, 99.9)),
        "rand_max": float(rand_scores.max()),
    }


# =============================================================================
# Part A: Vectorized Quagmire III/IV Running Key x Transposition Scanner
# =============================================================================

def format_runs(pos_list: np.ndarray, char_idx: np.ndarray) -> str:
    runs: list[str] = []
    cur = [STD_ALPHABET[int(char_idx[0])]]
    for k in range(1, len(pos_list)):
        if int(pos_list[k]) == int(pos_list[k - 1]) + 1:
            cur.append(STD_ALPHABET[int(char_idx[k])])
        else:
            runs.append("".join(cur))
            cur = [STD_ALPHABET[int(char_idx[k])]]
    runs.append("".join(cur))
    return "|".join(runs)


def scan_quagmire_part_a(
    ct_str: str,
    descs: list[str],
    sigma_crib: np.ndarray,
    rand_mean: float,
    rand_std: float,
    top_k: int = 8,
    include_std_readout: bool = True,
) -> dict:
    """Scan all 15x15 Quagmire III/IV tableaux x n_trans x 3 modes x 2 orders."""
    n_trans = len(descs)

    # Precompute Trans->RK run structure per transposition
    sort_order = np.argsort(sigma_crib, axis=1)
    sorted_pos = np.take_along_axis(sigma_crib, sort_order, axis=1)
    adj = (sorted_pos[:, 1:] - sorted_pos[:, :-1]) == 1

    is_uni = np.zeros((n_trans, 24), dtype=bool)
    is_bi = np.zeros((n_trans, 24), dtype=bool)
    is_tri = np.zeros((n_trans, 24), dtype=bool)
    is_uni[:, 0] = True
    is_uni[:, 1:] = ~adj
    is_bi[:, 1] = adj[:, 0]
    is_bi[:, 2:] = adj[:, 1:] & (~adj[:, :-1])
    is_tri[:, 2:] = adj[:, 1:] & adj[:, :-1]

    n_uni = is_uni.sum(axis=1).astype(np.float64)
    n_bi = is_bi.sum(axis=1).astype(np.float64)
    n_tri = is_tri.sum(axis=1).astype(np.float64)
    trk_mu = (n_uni * MU_UNI + n_bi * MU_BI + n_tri * MU_TRI).astype(np.float32)
    trk_std = np.sqrt(n_uni * VAR_UNI + n_bi * VAR_BI + n_tri * VAR_TRI).astype(np.float32)

    # Precompute per-alphabet arrays
    ct_by_alpha: dict[str, np.ndarray] = {}
    pt_by_alpha: dict[str, np.ndarray] = {}
    alpha_to_std: dict[str, np.ndarray] = {}
    for aname, alpha in KEYED_ALPHA_NAMES:
        idx = {ch: i for i, ch in enumerate(alpha)}
        ct_by_alpha[aname] = np.array([idx[ch] for ch in ct_str], dtype=np.int32)
        pt_by_alpha[aname] = np.array([idx[ch] for ch in CRIB_PT_STR], dtype=np.int32)
        alpha_to_std[aname] = np.array([ord(ch) - 65 for ch in alpha], dtype=np.int32)

    rk_best: list[tuple[float, float, int, str, str, str, str, np.ndarray]] = []
    trk_best: list[tuple[float, float, int, str, str, str, str, np.ndarray]] = []
    rk_thresh = -1e9
    trk_thresh = -1e9
    tested = 0

    def push_rk(z_arr: np.ndarray, ll_arr: np.ndarray, k_std: np.ndarray, ap: str, ac: str, mode: str, readout: str) -> None:
        nonlocal rk_thresh
        mx = float(z_arr.max())
        if mx <= rk_thresh and len(rk_best) >= top_k:
            return
        idx_top = np.argpartition(z_arr, -min(3, n_trans))[-min(3, n_trans):]
        for t in idx_top:
            ti = int(t)
            zv = float(z_arr[ti])
            if len(rk_best) < top_k or zv > rk_thresh:
                rk_best.append((zv, float(ll_arr[ti]), ti, ap, ac, mode, readout, k_std[ti].copy()))
        rk_best.sort(key=lambda x: x[0], reverse=True)
        if len(rk_best) > top_k:
            del rk_best[top_k:]
        if len(rk_best) == top_k:
            rk_thresh = rk_best[-1][0]

    def push_trk(z_arr: np.ndarray, ll_arr: np.ndarray, ks: np.ndarray, ap: str, ac: str, mode: str, readout: str) -> None:
        nonlocal trk_thresh
        mx = float(z_arr.max())
        if mx <= trk_thresh and len(trk_best) >= top_k:
            return
        idx_top = np.argpartition(z_arr, -min(3, n_trans))[-min(3, n_trans):]
        for t in idx_top:
            ti = int(t)
            zv = float(z_arr[ti])
            if len(trk_best) < top_k or zv > trk_thresh:
                trk_best.append((zv, float(ll_arr[ti]), ti, ap, ac, mode, readout, ks[ti].copy()))
        trk_best.sort(key=lambda x: x[0], reverse=True)
        if len(trk_best) > top_k:
            del trk_best[top_k:]
        if len(trk_best) == top_k:
            trk_thresh = trk_best[-1][0]

    for ac_name, _ in KEYED_ALPHA_NAMES:
        ct_arr = ct_by_alpha[ac_name][sigma_crib]  # (n_trans, 24)
        to_std = alpha_to_std[ac_name]

        for ap_name, _ in KEYED_ALPHA_NAMES:
            pt_arr = pt_by_alpha[ap_name][None, :]  # (1, 24)

            for mode in MODES:
                if mode == "vig":
                    k_alpha = (ct_arr - pt_arr) % 26
                elif mode == "beau":
                    k_alpha = (ct_arr + pt_arr) % 26
                else:
                    k_alpha = (pt_arr - ct_arr) % 26

                # Readout 1: Standard Quagmire III/IV (key letter read in A_C)
                k_std = to_std[k_alpha]

                rk_ll = score_13_11_batch(k_std)
                rk_z = (rk_ll - rand_mean) / rand_std
                tested += n_trans
                push_rk(rk_z, rk_ll, k_std, ap_name, ac_name, mode, "AC")

                ks = np.take_along_axis(k_std, sort_order, axis=1)
                u_sc = np.where(is_uni, UNI_LP[ks], 0.0).sum(axis=1)
                b_sc = np.where(is_bi[:, 1:], BI_COND_LP[ks[:, :-1], ks[:, 1:]], 0.0).sum(axis=1)
                t_sc = np.where(is_tri[:, 2:], TRI_COND_LP[ks[:, :-2], ks[:, 1:-1], ks[:, 2:]], 0.0).sum(axis=1)
                trk_tot = u_sc + b_sc + t_sc
                trk_z = (trk_tot - trk_mu) / trk_std
                tested += n_trans
                push_trk(trk_z, trk_tot / 24.0, ks, ap_name, ac_name, mode, "AC")

                # Readout 2: Physical Kryptos tableau style (key index read in STD A..Z)
                # Skip when A_C == STD because AC readout already equals STD readout
                if include_std_readout and ac_name != "STD":
                    k_std2 = k_alpha
                    rk_ll2 = score_13_11_batch(k_std2)
                    rk_z2 = (rk_ll2 - rand_mean) / rand_std
                    tested += n_trans
                    push_rk(rk_z2, rk_ll2, k_std2, ap_name, ac_name, mode, "STD_ROW")

                    ks2 = np.take_along_axis(k_std2, sort_order, axis=1)
                    u2 = np.where(is_uni, UNI_LP[ks2], 0.0).sum(axis=1)
                    b2 = np.where(is_bi[:, 1:], BI_COND_LP[ks2[:, :-1], ks2[:, 1:]], 0.0).sum(axis=1)
                    t2 = np.where(is_tri[:, 2:], TRI_COND_LP[ks2[:, :-2], ks2[:, 1:-1], ks2[:, 2:]], 0.0).sum(axis=1)
                    trk_tot2 = u2 + b2 + t2
                    trk_z2 = (trk_tot2 - trk_mu) / trk_std
                    tested += n_trans
                    push_trk(trk_z2, trk_tot2 / 24.0, ks2, ap_name, ac_name, mode, "STD_ROW")

    top_rk = []
    for z, ll, ti, ap, ac, mode, ro, kv in rk_best:
        s1 = "".join(STD_ALPHABET[int(x)] for x in kv[:13])
        s2 = "".join(STD_ALPHABET[int(x)] for x in kv[13:])
        qtype = "Quag3" if ap == ac else "Quag4"
        top_rk.append({
            "order": "RK->Trans",
            "qtype": qtype,
            "z": z,
            "ll": ll,
            "ioc": index_of_coincidence(s1 + s2),
            "ap": ap,
            "ac": ac,
            "mode": mode,
            "readout": ro,
            "trans": descs[ti],
            "key_display": f"{s1} / {s2}",
        })

    top_trk = []
    for z, ll, ti, ap, ac, mode, ro, kv in trk_best:
        full_s = "".join(STD_ALPHABET[int(x)] for x in kv)
        qtype = "Quag3" if ap == ac else "Quag4"
        top_trk.append({
            "order": "Trans->RK",
            "qtype": qtype,
            "z": z,
            "ll": ll,
            "ioc": index_of_coincidence(full_s),
            "ap": ap,
            "ac": ac,
            "mode": mode,
            "readout": ro,
            "trans": descs[ti],
            "key_display": format_runs(sorted_pos[ti], kv),
        })

    combined = sorted(top_rk + top_trk, key=lambda r: r["z"], reverse=True)[:top_k]
    return {
        "tested": tested,
        "top_rk": top_rk,
        "top_trk": top_trk,
        "top_combined": combined,
    }


def verify_quag4_synthetic(
    descs: list[str],
    sigmas: list[list[int]],
    sigma_crib: np.ndarray,
    rand_mean: float,
    rand_std: float,
) -> dict:
    """Inject real Carter English RK into Quagmire IV (PALIMPSEST / KRYPTOS / vig) + col_w5."""
    rng = random.Random(2026)
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)
    rk_book = CARTER_EXCERPT[:N]

    ap_alpha = dict(KEYED_ALPHA_NAMES)["PALIMPSEST"]
    ac_alpha = dict(KEYED_ALPHA_NAMES)["KRYPTOS"]
    ap_idx = {c: i for i, c in enumerate(ap_alpha)}
    ac_idx = {c: i for i, c in enumerate(ac_alpha)}

    # Quagmire IV encrypt: c_idx = (p_idx + k_idx) mod 26, C = ac_alpha[c_idx]
    mid = "".join(ac_alpha[(ap_idx[p] + ac_idx[k]) % 26] for p, k in zip(synth_pt, rk_book))
    target_trans = "col_w5_fwd_(2, 4, 0, 3, 1)"
    t_idx = descs.index(target_trans)
    pi = invert_perm(sigmas[t_idx])
    ct_synth = "".join(mid[j] for j in pi)

    res = scan_quagmire_part_a(
        ct_synth, descs, sigma_crib, rand_mean, rand_std, top_k=3, include_std_readout=False
    )
    hit = res["top_rk"][0]
    assert (
        hit["ap"] == "PALIMPSEST"
        and hit["ac"] == "KRYPTOS"
        and hit["mode"] == "vig"
        and hit["trans"] == target_trans
    ), f"Synthetic Quagmire IV roundtrip failed! Got: {hit}"
    return hit


# =============================================================================
# Part B: Non-Standard Physical Tableau Extraction (28x31 Right-Side Tableau)
# =============================================================================

def build_physical_tableaux() -> dict[str, list[str]]:
    """Build exact physical right-side KRYPTOS Vigenere tableau variants:
      1) 'full_28x31_noL':   Header + 26 key rows A..Z + Footer (30/31 chars, no extra L)
      2) 'full_28x31_withL': Exact physical sculpture tableau (extra 'L' on Row N -> 32 chars)
      3) 'body_26x30_noL':   Pure 26x30 body rows A..Z (no header/footer/left key column)
      4) 'body_26x30_withL': Pure 26 body rows A..Z with extra 'L' on Row N (31 chars on Row N)
    """
    hdr = "ABCDEFGHIJKLMNOPQRSTUVWXYZABCD"  # 30 letters (col 0 is blank on sculpture)
    rows_full_noL = [hdr]
    rows_full_withL = [hdr]
    rows_body_noL = []
    rows_body_withL = []

    for i in range(26):
        label = STD_ALPHABET[i]
        shifted = KRYPTOS_ALPHABET[i:] + KRYPTOS_ALPHABET[:i]
        body30 = shifted + shifted[:4]
        assert len(body30) == 30
        rows_body_noL.append(body30)
        rows_full_noL.append(label + body30)

        if label == "N":
            # Physical sculpture anomaly: Row N has an extra 'L' at the right end
            body_n = body30 + "L"
            assert body_n == "GHIJLMNQUVWXZKRYPTOSABCDEFGHIJL"
            rows_body_withL.append(body_n)
            rows_full_withL.append(label + body_n)
        else:
            rows_body_withL.append(body30)
            rows_full_withL.append(label + body30)

    rows_full_noL.append(hdr)
    rows_full_withL.append(hdr)

    assert len(rows_full_noL) == 28 and len(rows_full_withL) == 28
    assert len(rows_full_noL[14]) == 31 and len(rows_full_withL[14]) == 32
    assert rows_full_withL[14].startswith("NGHIJ") and rows_full_withL[14].endswith("JL")

    return {
        "full_28x31_noL": rows_full_noL,
        "full_28x31_withL": rows_full_withL,
        "body_26x30_noL": rows_body_noL,
        "body_26x30_withL": rows_body_withL,
    }


def generate_tableau_keystreams(tableaux: dict[str, list[str]]) -> tuple[np.ndarray, list[str]]:
    """Generate unique 97-char keystreams from non-standard extraction geometries."""
    ks_bytes_seen: set[bytes] = set()
    ks_list: list[np.ndarray] = []
    ks_descs: list[str] = []

    def add_ks(arr: np.ndarray, desc: str) -> None:
        b = arr.tobytes()
        if b not in ks_bytes_seen:
            ks_bytes_seen.add(b)
            ks_list.append(arr)
            ks_descs.append(desc)

    # Precompute integer grids
    grids: dict[str, list[np.ndarray]] = {}
    for tname, rows in tableaux.items():
        grids[tname] = [np.array([ord(c) - 65 for c in row], dtype=np.uint8) for row in rows]

    # Step vectors: all (dr, dc) in [-3..3] x [-3..3] \ {(0,0)}
    # Includes diagonals (±1,±1), anti-diagonals, all 8 knight moves (±1,±2)/(±2,±1), etc.
    step_vectors = [
        (dr, dc)
        for dr in range(-3, 4)
        for dc in range(-3, 4)
        if not (dr == 0 and dc == 0)
    ]

    for tname, grid in grids.items():
        H = len(grid)
        row_lens = [len(r) for r in grid]
        max_w = max(row_lens)

        # 1) Variable step vectors (dr, dc) with toroidal wrap from all cells (r0, c0)
        #    Vectorized over all start cells for speed!
        #    Build a padded 2D grid (H, max_w) + row_lens array
        t_idx = np.arange(N, dtype=np.int32)
        for dr, dc in step_vectors:
            # Determine tag for readability
            if abs(dr) == 1 and abs(dc) == 1:
                vtag = f"diag({dr},{dc})"
            elif {abs(dr), abs(dc)} == {1, 2}:
                vtag = f"knight({dr},{dc})"
            else:
                vtag = f"vec({dr},{dc})"

            # Vectorize across all c0 in 0..max_w-1 for each r0
            for r0 in range(H):
                rows_seq = (r0 + t_idx * dr) % H
                lens_seq = np.array([row_lens[r] for r in rows_seq], dtype=np.int32)
                c_step = t_idx * dc
                for c0 in range(row_lens[r0]):
                    cols_seq = (c0 + c_step) % lens_seq
                    arr = np.array(
                        [grid[rows_seq[k]][cols_seq[k]] for k in range(N)],
                        dtype=np.uint8,
                    )
                    add_ks(arr, f"{tname}:{vtag}@({r0},{c0})_wrap")

        # 2) Bounce / reflect diagonals & knight's moves from all cells (r0, c0)
        bounce_vecs = [
            (1, 1), (1, -1), (-1, 1), (-1, -1),
            (1, 2), (2, 1), (-1, 2), (2, -1),
            (1, -2), (-2, 1), (-1, -2), (-2, -1),
        ]
        for dr0, dc0 in bounce_vecs:
            vtag = "bdiag" if abs(dr0) == 1 and abs(dc0) == 1 else "bknight"
            for r0 in range(0, H, 2):
                for c0 in range(0, row_lens[r0], 2):
                    r, c, dr, dc = r0, c0, dr0, dc0
                    out = np.empty(N, dtype=np.uint8)
                    for k in range(N):
                        out[k] = grid[r][c % row_lens[r]]
                        nr, nc = r + dr, c + dc
                        if nr < 0 or nr >= H:
                            dr = -dr
                            nr = max(0, min(H - 1, r + dr))
                        w_nr = row_lens[nr]
                        if nc < 0 or nc >= w_nr:
                            dc = -dc
                            nc = max(0, min(w_nr - 1, c + dc))
                        r, c = nr, nc
                    add_ks(out, f"{tname}:{vtag}({dr0},{dc0})@({r0},{c0})")

        # 3) Expanding centered spirals (CW & CCW, 4 initial dirs) from every (r0, c0)
        #    Precompute relative spiral offsets of length N
        spiral_rel_paths: list[tuple[str, np.ndarray, np.ndarray]] = []
        dirs_cw = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        dirs_ccw = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        for sname, dlist in (("spiral_cw", dirs_cw), ("spiral_ccw", dirs_ccw)):
            for rot in range(4):
                dseq = dlist[rot:] + dlist[:rot]
                rs, cs = [0], [0]
                cr, cc = 0, 0
                step_len = 1
                d_i = 0
                while len(rs) < N:
                    for _ in range(2):
                        dr, dc = dseq[d_i % 4]
                        d_i += 1
                        for _ in range(step_len):
                            if len(rs) >= N:
                                break
                            cr += dr
                            cc += dc
                            rs.append(cr)
                            cs.append(cc)
                    step_len += 1
                spiral_rel_paths.append(
                    (f"{sname}_r{rot}", np.array(rs, dtype=np.int32), np.array(cs, dtype=np.int32))
                )

        for sname, drs, dcs in spiral_rel_paths:
            for r0 in range(H):
                rows_seq = (r0 + drs) % H
                lens_seq = np.array([row_lens[r] for r in rows_seq], dtype=np.int32)
                for c0 in range(row_lens[r0]):
                    cols_seq = (c0 + dcs) % lens_seq
                    arr = np.array(
                        [grid[rows_seq[k]][cols_seq[k]] for k in range(N)],
                        dtype=np.uint8,
                    )
                    add_ks(arr, f"{tname}:{sname}@({r0},{c0})")

        # 4) Boundary inward & outward spirals + boustrophedon (snake) & diagonal zig-zag
        #    Using uniform rectangle (H, min_w) for exact boundary walks
        min_w = min(row_lens)
        routes_rect = grid_routes(H, min_w)
        for rname, coords in routes_rect.items():
            stream = np.array([grid[r][c] for r, c in coords], dtype=np.uint8)
            L = len(stream)
            for start in range(0, L, 1):
                if start + N <= L:
                    arr = stream[start : start + N]
                else:
                    arr = np.concatenate([stream[start:], stream[: (start + N) - L]])
                add_ks(arr, f"{tname}:route_{rname}@{start}")

        # 5) Progressive-row / progressive-col extraction:
        #    Read L_row chars on row r, then advance row by dr and shift start col by col_shift
        for seg_len in (1, 2, 3, 4, 5, 7, 8, 10, 11, 13, 14, 26, 30, 31):
            for dr in (1, -1, 2, 3):
                for c_shift in (0, 1, -1, 2, 3, 5, 7):
                    for r0 in range(H):
                        out = np.empty(N, dtype=np.uint8)
                        r = r0
                        c = 0
                        k = 0
                        while k < N:
                            w_r = row_lens[r]
                            for j in range(seg_len):
                                if k >= N:
                                    break
                                out[k] = grid[r][(c + j) % w_r]
                                k += 1
                            r = (r + dr) % H
                            c = c + c_shift
                        add_ks(out, f"{tname}:prog_seg{seg_len}_dr{dr}_cs{c_shift}@r{r0}")

        # 6) Flattened linear stream (row-major) with strides 1..35 from all start offsets
        flat_rm = np.concatenate(grid)
        L_flat = len(flat_rm)
        for stride in range(1, 36):
            offsets = (t_idx * stride) % L_flat
            for start in range(L_flat):
                arr = flat_rm[(start + offsets) % L_flat]
                add_ks(arr, f"{tname}:flat_s{stride}@{start}")

    ks_mat = np.vstack(ks_list) if ks_list else np.empty((0, N), dtype=np.uint8)
    return ks_mat, ks_descs


def scan_tableau_part_b(ks_mat: np.ndarray, ks_descs: list[str]) -> dict:
    """Test all generated 97-char tableau keystreams (fwd & rev) across STD/KRYPTOS x Vig/Beau/Var."""
    n_ks = ks_mat.shape[0]
    ct_std = np.array([ord(c) - 65 for c in K4_CIPHERTEXT], dtype=np.int32)
    pt_crib_std = np.array([ord(c) - 65 for c in CRIB_PT_STR], dtype=np.int32)

    # Precompute required 24 crib key letters (in STD 0..25) for each (alpha, mode)
    # and decryption lookup tables
    best_crib = -1
    best_records: list[dict] = []
    tested = 0

    for direction, mat in (("fwd", ks_mat), ("rev", ks_mat[:, ::-1])):
        k_crib = mat[:, CRIB_POS_ARR]  # (n_ks, 24) uint8

        for aname, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
            a_idx = {ch: i for i, ch in enumerate(alpha)}
            std_to_a = np.array([a_idx[ch] for ch in STD_ALPHABET], dtype=np.int32)
            a_to_std = np.array([ord(ch) - 65 for ch in alpha], dtype=np.uint8)

            ct_a = std_to_a[ct_std]
            pt_crib_a = std_to_a[pt_crib_std]
            ct_crib_a = ct_a[CRIB_POS_ARR]

            for mode in MODES:
                if mode == "vig":
                    req_k_a = (ct_crib_a - pt_crib_a) % 26
                elif mode == "beau":
                    req_k_a = (ct_crib_a + pt_crib_a) % 26
                else:
                    req_k_a = (pt_crib_a - ct_crib_a) % 26

                req_k_std = a_to_std[req_k_a]  # (24,) uint8
                matches = (k_crib == req_k_std[None, :]).sum(axis=1)  # (n_ks,)
                tested += n_ks

                max_m = int(matches.max())
                if max_m >= best_crib:
                    # Collect top hits with matches >= max(max_m - 1, 6)
                    cand_idx = np.where(matches >= max(max_m, 6))[0]
                    if max_m > best_crib:
                        best_crib = max_m
                    for idx_i in cand_idx[:20]:
                        ii = int(idx_i)
                        k_full = mat[ii]
                        k_a = std_to_a[k_full]
                        if mode == "vig":
                            pt_a = (ct_a - k_a) % 26
                        elif mode == "beau":
                            pt_a = (k_a - ct_a) % 26
                        else:
                            pt_a = (ct_a + k_a) % 26
                        pt_str = "".join(alpha[int(x)] for x in pt_a)
                        k_str = "".join(STD_ALPHABET[int(x)] for x in k_full)
                        m_chk, _ = check_cribs(pt_str)
                        assert m_chk == int(matches[ii])
                        best_records.append({
                            "cribs": m_chk,
                            "ioc": index_of_coincidence(pt_str),
                            "ll": score_text_ll(pt_str),
                            "alpha": aname,
                            "mode": mode,
                            "dir": direction,
                            "desc": ks_descs[ii],
                            "key_preview": k_str[:30],
                            "pt_preview": pt_str,
                        })

    best_records.sort(key=lambda r: (r["cribs"], r["ll"], r["ioc"]), reverse=True)
    return {
        "tested": tested,
        "unique_keystreams": n_ks,
        "crib_best": best_crib,
        "top": best_records[:10],
    }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H51: Quagmire III/IV RK x Trans & Non-Standard Tableau Extraction ===")

    # 1. Build transposition suite (~2,326)
    descs, sigmas = build_transposition_suite()
    n_trans = len(sigmas)
    sigma_crib = np.array([[s[i] for i in CRIB_POS] for s in sigmas], dtype=np.int32)
    t1 = time.perf_counter()
    print(f"[1] Transposition suite: {n_trans:,} unique transpositions ({t1 - t0:.2f}s)")

    # 2. Calibrate English vs Random
    cal = calibrate_english_vs_random()
    eng_mean_z = (cal["eng_mean"] - cal["rand_mean"]) / cal["rand_std"]
    eng_p05_z = (cal["eng_p05"] - cal["rand_mean"]) / cal["rand_std"]
    t2 = time.perf_counter()
    print(f"[2] Calibration ({t2 - t1:.2f}s):")
    print(
        f"    Real English 13+11 (n={cal['n_eng']}): mean={cal['eng_mean']:.4f} (z={eng_mean_z:+.2f}), "
        f"5th-pct={cal['eng_p05']:.4f} (z={eng_p05_z:+.2f}), min={cal['eng_min']:.4f}"
    )
    print(
        f"    Random 100k (13+11): mean={cal['rand_mean']:.4f}, std={cal['rand_std']:.4f}, "
        f"max={cal['rand_max']:.4f}"
    )

    # 3. Synthetic Quagmire IV roundtrip verification
    syn_hit = verify_quag4_synthetic(descs, sigmas, sigma_crib, cal["rand_mean"], cal["rand_std"])
    t3 = time.perf_counter()
    print(
        f"[3] Synthetic Quagmire IV roundtrip PASSED ({t3 - t2:.2f}s): "
        f"Rank #1 z={syn_hit['z']:+.2f}, ll={syn_hit['ll']:.4f}, "
        f"{syn_hit['ap']}/{syn_hit['ac']}/{syn_hit['mode']} + {syn_hit['trans']} -> {syn_hit['key_display']}"
    )

    # 4. Part A: Real K4 Quagmire III/IV Running Key x Transposition Scan
    res_a = scan_quagmire_part_a(
        K4_CIPHERTEXT, descs, sigma_crib, cal["rand_mean"], cal["rand_std"], top_k=10, include_std_readout=True
    )
    t4 = time.perf_counter()
    print(f"\n[4] Part A (Real K4 Quagmire III/IV x Trans): tested={res_a['tested']:,} ({t4 - t3:.2f}s)")
    print("    Top 5 Combined (RK->Trans & Trans->RK):")
    for rank, r in enumerate(res_a["top_combined"][:5], 1):
        print(
            f"      #{rank} z={r['z']:+.2f} ll={r['ll']:.4f} IoC={r['ioc']:.4f} "
            f"[{r['order']}|{r['qtype']}|{r['ap']}->{r['ac']}|{r['mode']}|{r['readout']}] "
            f"{r['trans']} => {r['key_display']}"
        )

    # 5. Shuffled-K4 Null Control (identical Part A scan)
    rng_null = random.Random(9797)
    k4_list = list(K4_CIPHERTEXT)
    rng_null.shuffle(k4_list)
    k4_shuf = "".join(k4_list)
    res_null = scan_quagmire_part_a(
        k4_shuf, descs, sigma_crib, cal["rand_mean"], cal["rand_std"], top_k=5, include_std_readout=True
    )
    t5 = time.perf_counter()
    null_top = res_null["top_combined"][0]
    print(
        f"[5] Shuffled-K4 Null Control ({t5 - t4:.2f}s): "
        f"top z={null_top['z']:+.2f} (ll={null_top['ll']:.4f}, IoC={null_top['ioc']:.4f}) "
        f"[{null_top['order']}|{null_top['qtype']}|{null_top['ap']}->{null_top['ac']}|{null_top['mode']}|{null_top['readout']}] "
        f"=> {null_top['key_display']}"
    )

    # 6. Part B: Non-Standard Physical Tableau Extraction (28x31 Right-Side KRYPTOS Tableau)
    tableaux = build_physical_tableaux()
    ks_mat, ks_descs = generate_tableau_keystreams(tableaux)
    t6 = time.perf_counter()
    res_b = scan_tableau_part_b(ks_mat, ks_descs)
    t7 = time.perf_counter()
    print(
        f"\n[6] Part B (Physical 28x31 KRYPTOS Tableau Extraction): "
        f"unique_keystreams={res_b['unique_keystreams']:,}, tested={res_b['tested']:,} "
        f"(gen={t6 - t5:.2f}s, scan={t7 - t6:.2f}s)"
    )
    print(f"    Best crib match: {res_b['crib_best']}/24")
    for rank, r in enumerate(res_b["top"][:5], 1):
        print(
            f"      #{rank} cribs={r['cribs']}/24 IoC={r['ioc']:.4f} ll={r['ll']:.4f} "
            f"[{r['alpha']}/{r['mode']}/{r['dir']}] {r['desc']} | key={r['key_preview']}..."
        )

    total_tested = res_a["tested"] + res_b["tested"]
    elapsed = t7 - t0
    print(f"\n=== H51 Summary: total_tested={total_tested:,} (Part A={res_a['tested']:,}, Part B={res_b['tested']:,}), elapsed={elapsed:.2f}s ===")


if __name__ == "__main__":
    main()
