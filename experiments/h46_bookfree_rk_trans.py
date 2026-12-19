"""Experiment H46: Unknown-Book Running Key x Transposition Detector.

Book-free English Bigram + Trigram log-likelihood scan of the 24 recovered crib
keystream letters across all 12,340 transpositions x 2 orders (RK->Trans and
Trans->RK) x 6 substitution modes (STD/KRYPTOS x Vigenere/Beaufort/Variant) =
148,080 configurations.

Core idea:
  Suppose K4 = T(RK(P, K))  [RK->Trans]  or  K4 = RK(T(P), K)  [Trans->RK],
  where K is an unknown English running key from ANY English book, and T is a
  transposition with gather permutation pi (Y[j] = X[pi[j]]) and scatter
  permutation sigma = pi^{-1} (Y[sigma[i]] = X[i]).

  At the 24 known crib positions i in [21..33] U [63..73] (EASTNORTHEAST +
  BERLINCLOCK):
    - In RK->Trans: K[i] = RecoverKey(C[sigma[i]], P[i]) at contiguous book
      positions 21..33 (len 13) and 63..73 (len 11).
    - In Trans->RK: K[sigma[i]] = RecoverKey(C[sigma[i]], P[i]) at book
      positions j = sigma[i]. Sorting j ascending decomposes the 24 recovered
      key letters into maximal contiguous runs in the unknown book K (preserving
      all surviving bigrams and trigrams, e.g., adjacent rows in columnar
      columns or matrix routes).

  We score every recovered 24-char keystream using a calibrated 2nd-order
  Markov (Unigram + Bigram + Trigram) English log-likelihood model (Norvig /
  Google Books frequencies), calibrated against:
    1) Real 13+11 English snippets from K2, K3, and Howard Carter (1923)
    2) 100,000 random 24-char trials (for exact extreme-value threshold)
    3) Synthetic roundtrip injections (both RK->Trans and Trans->RK) to verify
       that a true English running key + transposition jumps straight to Rank #1.

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations
import math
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
    index_of_coincidence,
)
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps
from k4.stats import ENGLISH_FREQ

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS: list[int] = list(range(21, 34)) + list(range(63, 74))
CRIB_PT_STR: str = "".join(CRIB_CHARS[i] for i in CRIB_POS)
assert CRIB_PT_STR == "EASTNORTHEASTBERLINCLOCK"
assert len(CRIB_POS) == 24

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES: tuple[str, ...] = ("vig", "beau", "var")

# =============================================================================
# Real English Bigram + Trigram Language Model (Norvig / Google Books)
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


def build_language_model() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build normalized log-probability tables:
      - uni_lp:      shape (26,)       log P(a)
      - bi_cond_lp:  shape (26, 26)    log P(b | a)
      - tri_cond_lp: shape (26, 26, 26) log P(c | a, b)
      - bi_joint_lp: shape (26, 26)    log P(a, b)
    """
    p_uni = np.array([ENGLISH_FREQ[ch] for ch in STD_ALPHABET], dtype=np.float64)
    p_uni /= p_uni.sum()
    uni_lp = np.log(p_uni)

    # Smoothed 26x26 bigram joint probabilities P(a, b)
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

    # Conditional P(b | a)
    p_bi_cond = p_bi / p_bi.sum(axis=1, keepdims=True)
    bi_cond_lp = np.log(np.maximum(p_bi_cond, 1e-9))
    bi_joint_lp = np.log(np.maximum(p_bi, 1e-9))

    # Smoothed 26x26x26 trigram joint probabilities P(a, b, c)
    p_tri = np.zeros((26, 26, 26), dtype=np.float64)
    in_tri = np.zeros((26, 26, 26), dtype=bool)
    for tg, pct in TOP_TRIGRAMS:
        a, b, c = ord(tg[0]) - 65, ord(tg[1]) - 65, ord(tg[2]) - 65
        if not in_tri[a, b, c]:
            p_tri[a, b, c] = pct / 100.0
            in_tri[a, b, c] = True
    rem_tri = max(1.0 - p_tri.sum(), 0.10)
    # Markov bigram backoff: P(a,b) * P(c|b) + floor
    back_tri = p_bi[:, :, None] * p_bi_cond[None, :, :] + 1e-7
    back_tri[in_tri] = 0.0
    p_tri[~in_tri] = rem_tri * back_tri[~in_tri] / back_tri.sum()
    p_tri /= p_tri.sum()

    # Conditional P(c | a, b)
    p_tri_cond = p_tri / p_tri.sum(axis=2, keepdims=True)
    tri_cond_lp = np.log(np.maximum(p_tri_cond, 1e-9))

    return (
        uni_lp.astype(np.float32),
        bi_cond_lp.astype(np.float32),
        tri_cond_lp.astype(np.float32),
        bi_joint_lp.astype(np.float32),
    )


UNI_LP, BI_COND_LP, TRI_COND_LP, BI_JOINT_LP = build_language_model()

# Exact mean and variance of each transition type under uniform random A-Z
MU_UNI = float(UNI_LP.mean())
VAR_UNI = float(UNI_LP.var())
MU_BI = float(BI_COND_LP.mean())
VAR_BI = float(BI_COND_LP.var())
MU_TRI = float(TRI_COND_LP.mean())
VAR_TRI = float(TRI_COND_LP.var())


def score_13_11_batch(k_arr: np.ndarray) -> np.ndarray:
    """Vectorized 2nd-order Markov log-likelihood per char for shape (M, 24) int array.

    k_arr[:, 0:13] is seg1 (EASTNORTHEAST key), k_arr[:, 13:24] is seg2 (BERLINCLOCK key).
    """
    ll = (
        UNI_LP[k_arr[:, 0]]
        + BI_COND_LP[k_arr[:, 0], k_arr[:, 1]]
        + TRI_COND_LP[k_arr[:, 0:11], k_arr[:, 1:12], k_arr[:, 2:13]].sum(axis=1)
        + UNI_LP[k_arr[:, 13]]
        + BI_COND_LP[k_arr[:, 13], k_arr[:, 14]]
        + TRI_COND_LP[k_arr[:, 13:22], k_arr[:, 14:23], k_arr[:, 15:24]].sum(axis=1)
    )
    return ll / 24.0


def score_bigram_13_11(s1: str, s2: str) -> float:
    """1st-order Markov (bigram) log-likelihood per char for a 13+11 pair."""
    a1 = [ord(c) - 65 for c in s1]
    a2 = [ord(c) - 65 for c in s2]
    total = float(UNI_LP[a1[0]]) + sum(float(BI_COND_LP[a1[i], a1[i + 1]]) for i in range(len(a1) - 1))
    total += float(UNI_LP[a2[0]]) + sum(float(BI_COND_LP[a2[i], a2[i + 1]]) for i in range(len(a2) - 1))
    return total / 24.0


# =============================================================================
# 12,340-Transposition Suite (identical to H21)
# =============================================================================

KRYPTOS_KEYWORDS_8_14: list[str] = [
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


def build_columnar_transpositions() -> tuple[list[str], list[list[int]]]:
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(desc: str, sigma: list[int]) -> None:
        t = tuple(sigma)
        if t not in seen:
            seen.add(t)
            descs.append(desc)
            sigmas.append(sigma)

    for w in range(2, 8):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm)
            add(f"col_w{w}_fwd_{perm}", invert_perm(pi))
            add(f"col_w{w}_inv_{perm}", pi)

    for kw in KRYPTOS_KEYWORDS_8_14:
        for aname, alpha in ALPHABETS.items():
            order = keyword_col_order(kw, alpha)
            pi = columnar_pi(len(kw), order)
            add(f"kw_{kw}_{aname}_fwd", invert_perm(pi))
            add(f"kw_{kw}_{aname}_inv", pi)

    return descs, sigmas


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


def build_matrix_transpositions() -> tuple[list[str], list[list[int]]]:
    shapes = [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(desc: str, pi: list[int]) -> None:
        inv = invert_perm(pi)
        for suffix, s in (("fwd", inv), ("inv", pi)):
            t = tuple(s)
            if t not in seen:
                seen.add(t)
                descs.append(f"{desc}_{suffix}")
                sigmas.append(s)

    for h, w in shapes:
        routes = grid_routes(h, w)
        for pad_pos in ("end", "start"):
            for rname, coords in routes.items():
                pi = route_pi(h, w, coords, pad_pos=pad_pos)
                add(f"grid_{h}x{w}_{pad_pos}_{rname}", pi)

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
                    add(f"k3dbl_{h1}x{w1}_{d1}__{h2}x{w2}_{d2}_{pad_pos}", comp)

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
    """Calibrate real 13+11 English (K2/K3/Carter) vs 100,000 random trials."""
    k2_pt = re.sub(r"[^A-Z]", "", decrypt_k2().upper())
    k3_pt = re.sub(r"[^A-Z]", "", decrypt_k3_steps()["plaintext"].upper())
    sources = [("K2", k2_pt), ("K3", k3_pt), ("CARTER", CARTER_EXCERPT)]

    eng_arrays: list[list[int]] = []
    eng_labels: list[tuple[str, str, str]] = []
    for name, txt in sources:
        # Match K4 crib spacing: seg1 = [off : off+13], seg2 = [off+42 : off+53]
        for off in range(0, len(txt) - 53):
            s1 = txt[off : off + 13]
            s2 = txt[off + 42 : off + 53]
            eng_arrays.append([ord(c) - 65 for c in (s1 + s2)])
            eng_labels.append((name, s1, s2))

    eng_mat = np.array(eng_arrays, dtype=np.int32)
    eng_scores = score_13_11_batch(eng_mat)

    # 100,000 random uniform 24-char trials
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
        "rand_p9999": float(np.percentile(rand_scores, 99.99)),
        "rand_max": float(rand_scores.max()),
    }


# =============================================================================
# Core Vectorized Scanner (Both RK->Trans and Trans->RK)
# =============================================================================

def format_runs(pos_list: np.ndarray, char_idx: np.ndarray) -> str:
    """Format sorted (book_pos, char) into contiguous runs separated by '|'."""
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


def scan_ciphertext(
    ct_str: str,
    descs: list[str],
    sigma_crib: np.ndarray,
    rand_mean_13_11: float,
    rand_std_13_11: float,
    top_k: int = 10,
) -> dict:
    """Scan all transpositions x 2 orders x 6 modes on `ct_str`."""
    n_trans = len(descs)
    assert sigma_crib.shape == (n_trans, 24)

    # Precompute Trans->RK sort order and contiguous run masks per transposition
    sort_order = np.argsort(sigma_crib, axis=1)  # (n_trans, 24)
    sorted_pos = np.take_along_axis(sigma_crib, sort_order, axis=1)  # (n_trans, 24)
    adj = (sorted_pos[:, 1:] - sorted_pos[:, :-1]) == 1  # (n_trans, 23)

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
    assert np.all((n_uni + n_bi + n_tri) == 24)

    # Expected mean and std of total Markov LL under uniform random letters
    # for each transposition's exact run structure in Trans->RK
    trk_mu = n_uni * MU_UNI + n_bi * MU_BI + n_tri * MU_TRI
    trk_std = np.sqrt(n_uni * VAR_UNI + n_bi * VAR_BI + n_tri * VAR_TRI)

    # Precompute ciphertext & plaintext indices per alphabet
    ct_by_alpha: dict[str, np.ndarray] = {}
    pt_by_alpha: dict[str, np.ndarray] = {}
    alpha_to_std: dict[str, np.ndarray] = {}
    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        ct_by_alpha[aname] = np.array([idx[ch] for ch in ct_str], dtype=np.int32)
        pt_by_alpha[aname] = np.array([idx[ch] for ch in CRIB_PT_STR], dtype=np.int32)
        alpha_to_std[aname] = np.array([ord(ch) - 65 for ch in alpha], dtype=np.int32)

    rk_trans_candidates: list[tuple[float, float, int, str, str, np.ndarray]] = []
    trans_rk_candidates: list[tuple[float, float, int, str, str, np.ndarray]] = []

    tested = 0
    for aname in ("STD", "KRYPTOS"):
        ct_arr = ct_by_alpha[aname][sigma_crib]  # (n_trans, 24)
        pt_arr = pt_by_alpha[aname][None, :]     # (1, 24)
        to_std = alpha_to_std[aname]

        for mode in MODES:
            if mode == "vig":
                k_alpha = (ct_arr - pt_arr) % 26
            elif mode == "beau":
                k_alpha = (ct_arr + pt_arr) % 26
            else:  # var
                k_alpha = (pt_arr - ct_arr) % 26

            k_std = to_std[k_alpha]  # (n_trans, 24) in 0..25 (A..Z)

            # 1) RK -> Trans (contiguous 13 + 11 runs)
            rk_ll = score_13_11_batch(k_std)  # (n_trans,)
            rk_z = (rk_ll - rand_mean_13_11) / rand_std_13_11
            tested += n_trans

            # Keep top_k from this (aname, mode)
            top_idx = np.argpartition(rk_ll, -top_k)[-top_k:]
            for t in top_idx:
                t_int = int(t)
                rk_trans_candidates.append(
                    (float(rk_z[t_int]), float(rk_ll[t_int]), t_int, aname, mode, k_std[t_int].copy())
                )

            # 2) Trans -> RK (sorted book positions j = sigma[i])
            ks = np.take_along_axis(k_std, sort_order, axis=1)  # (n_trans, 24)
            u_sc = np.where(is_uni, UNI_LP[ks], 0.0).sum(axis=1)
            b_sc = np.where(is_bi[:, 1:], BI_COND_LP[ks[:, :-1], ks[:, 1:]], 0.0).sum(axis=1)
            t_sc = np.where(is_tri[:, 2:], TRI_COND_LP[ks[:, :-2], ks[:, 1:-1], ks[:, 2:]], 0.0).sum(axis=1)
            trk_total_ll = u_sc + b_sc + t_sc
            trk_ll_per_char = trk_total_ll / 24.0
            trk_z = (trk_total_ll - trk_mu) / trk_std
            tested += n_trans

            top_idx2 = np.argpartition(trk_z, -top_k)[-top_k:]
            for t in top_idx2:
                t_int = int(t)
                trans_rk_candidates.append(
                    (float(trk_z[t_int]), float(trk_ll_per_char[t_int]), t_int, aname, mode, ks[t_int].copy())
                )

    rk_trans_candidates.sort(key=lambda x: x[0], reverse=True)
    trans_rk_candidates.sort(key=lambda x: x[0], reverse=True)

    # Build formatted top-k records
    top_rk_trans = []
    for z, ll, t_int, aname, mode, k_vec in rk_trans_candidates[:top_k]:
        s1 = "".join(STD_ALPHABET[int(x)] for x in k_vec[:13])
        s2 = "".join(STD_ALPHABET[int(x)] for x in k_vec[13:])
        top_rk_trans.append({
            "order": "RK->Trans",
            "z": z,
            "ll": ll,
            "bi_ll": score_bigram_13_11(s1, s2),
            "ioc": index_of_coincidence(s1 + s2),
            "trans": descs[t_int],
            "alpha": aname,
            "mode": mode,
            "seg1": s1,
            "seg2": s2,
            "key_display": f"{s1} / {s2}",
            "n_bi": 22,
            "n_tri": 20,
        })

    top_trans_rk = []
    for z, ll, t_int, aname, mode, ks_vec in trans_rk_candidates[:top_k]:
        full_s = "".join(STD_ALPHABET[int(x)] for x in ks_vec)
        runs_disp = format_runs(sorted_pos[t_int], ks_vec)
        top_trans_rk.append({
            "order": "Trans->RK",
            "z": z,
            "ll": ll,
            "ioc": index_of_coincidence(full_s),
            "trans": descs[t_int],
            "alpha": aname,
            "mode": mode,
            "key_display": runs_disp,
            "n_runs": int(n_uni[t_int]),
            "n_bi": int(n_bi[t_int]),
            "n_tri": int(n_tri[t_int]),
        })

    # Combined top-k across all 148,080 ranked by z-score
    combined = sorted(top_rk_trans + top_trans_rk, key=lambda r: r["z"], reverse=True)[:top_k]

    return {
        "tested": tested,
        "top_rk_trans": top_rk_trans,
        "top_trans_rk": top_trans_rk,
        "top_combined": combined,
    }


# =============================================================================
# Synthetic Roundtrip Verification (Prove Detector Catches Real English RK)
# =============================================================================

def verify_synthetic_roundtrips(
    descs: list[str],
    sigmas: list[list[int]],
    sigma_crib: np.ndarray,
    rand_mean_13_11: float,
    rand_std_13_11: float,
) -> list[dict]:
    """Inject real Carter English running key + transposition (both orders) and verify Rank #1 detection."""
    rng = random.Random(12345)
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)
    rk_book = CARTER_EXCERPT[:N]
    assert len(rk_book) == N

    def rk_encrypt(text: str, key: str, alpha: str, mode: str) -> str:
        idx = {c: i for i, c in enumerate(alpha)}
        out = []
        for p, k in zip(text, key):
            pv, kv = idx[p], idx[k]
            if mode == "vig":
                cv = (pv + kv) % 26
            elif mode == "beau":
                cv = (kv - pv) % 26
            else:  # var
                cv = (pv - kv) % 26
            out.append(alpha[cv])
        return "".join(out)

    # Pick two non-trivial transpositions from the suite:
    # 1) Columnar w=7 perm (3,0,5,1,6,2,4) fwd
    # 2) Columnar w=5 perm (2,4,0,3,1) fwd (for Trans->RK where runs of len 2-3 survive)
    target1 = "col_w7_fwd_(3, 0, 5, 1, 6, 2, 4)"
    target2 = "col_w5_fwd_(2, 4, 0, 3, 1)"
    idx1 = descs.index(target1)
    idx2 = descs.index(target2)

    results = []

    # Test 1: RK -> Trans (KRYPTOS / beaufort / col_w7)
    pi1 = invert_perm(sigmas[idx1])
    mid1 = rk_encrypt(synth_pt, rk_book, KRYPTOS_ALPHABET, "beau")
    ct1 = "".join(mid1[j] for j in pi1)
    res1 = scan_ciphertext(ct1, descs, sigma_crib, rand_mean_13_11, rand_std_13_11, top_k=3)
    hit1 = res1["top_rk_trans"][0]
    assert hit1["trans"] == target1 and hit1["alpha"] == "KRYPTOS" and hit1["mode"] == "beau", (
        f"Synthetic RK->Trans failed: got {hit1}"
    )
    results.append({"case": "Synth RK->Trans (col_w7, KRYPTOS/beau)", "rank1": hit1})

    # Test 2: Trans -> RK (STD / vig / col_w5)
    pi2 = invert_perm(sigmas[idx2])
    mid2 = "".join(synth_pt[j] for j in pi2)
    ct2 = rk_encrypt(mid2, rk_book, STD_ALPHABET, "vig")
    res2 = scan_ciphertext(ct2, descs, sigma_crib, rand_mean_13_11, rand_std_13_11, top_k=3)
    hit2 = res2["top_trans_rk"][0]
    assert hit2["trans"] == target2 and hit2["alpha"] == "STD" and hit2["mode"] == "vig", (
        f"Synthetic Trans->RK failed: got {hit2}"
    )
    results.append({"case": "Synth Trans->RK (col_w5, STD/vig)", "rank1": hit2})

    return results


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H46: Book-Free Running Key x Transposition Detector ===")

    # 1. Build 12,340-transposition suite
    col_descs, col_sigmas = build_columnar_transpositions()
    mat_descs, mat_sigmas = build_matrix_transpositions()
    descs = col_descs + mat_descs
    sigmas = col_sigmas + mat_sigmas
    n_trans = len(sigmas)
    assert n_trans == 12_340, f"Expected 12,340 transpositions, got {n_trans}"
    sigma_crib = np.array([[s[i] for i in CRIB_POS] for s in sigmas], dtype=np.int32)
    t_build = time.perf_counter()
    print(
        f"[1] Transposition suite: {len(col_sigmas):,} columnar + {len(mat_sigmas):,} matrix "
        f"= {n_trans:,} transpositions ({t_build - t0:.2f}s)"
    )

    # 2. Calibrate Real English (K2/K3/Carter) vs 100k Random Trials
    cal = calibrate_english_vs_random()
    eng_mean_z = (cal["eng_mean"] - cal["rand_mean"]) / cal["rand_std"]
    eng_p05_z = (cal["eng_p05"] - cal["rand_mean"]) / cal["rand_std"]
    rand_max_z = (cal["rand_max"] - cal["rand_mean"]) / cal["rand_std"]
    t_cal = time.perf_counter()
    print(f"[2] Calibration ({t_cal - t_build:.2f}s):")
    print(
        f"    Real English 13+11 (n={cal['n_eng']} from K2/K3/Carter): "
        f"mean={cal['eng_mean']:.4f} (z={eng_mean_z:+.2f}), "
        f"median={cal['eng_median']:.4f}, 5th-pct={cal['eng_p05']:.4f} (z={eng_p05_z:+.2f}), "
        f"min={cal['eng_min']:.4f}, max={cal['eng_max']:.4f}"
    )
    print(
        f"    Random 100,000 trials (13+11): "
        f"mean={cal['rand_mean']:.4f}, std={cal['rand_std']:.4f}, "
        f"99.9%={cal['rand_p999']:.4f}, 99.99%={cal['rand_p9999']:.4f}, "
        f"max={cal['rand_max']:.4f} (z={rand_max_z:+.2f})"
    )

    # 3. Synthetic roundtrip verification
    synth_res = verify_synthetic_roundtrips(
        descs, sigmas, sigma_crib, cal["rand_mean"], cal["rand_std"]
    )
    t_syn = time.perf_counter()
    print(f"[3] Synthetic roundtrip verification PASSED ({t_syn - t_cal:.2f}s):")
    for sr in synth_res:
        h = sr["rank1"]
        print(
            f"    {sr['case']} -> DETECTED #1! "
            f"LL={h['ll']:.4f}, z={h['z']:+.2f}, key={h['key_display']}"
        )

    # 4. Run full 148,080 scan on K4
    res = scan_ciphertext(
        K4_CIPHERTEXT, descs, sigma_crib, cal["rand_mean"], cal["rand_std"], top_k=10
    )
    t_scan = time.perf_counter()
    print(
        f"\n[4] K4 Full Scan complete: {res['tested']:,} configs "
        f"(12,340 trans x 2 orders x 6 modes) in {t_scan - t_syn:.2f}s"
    )

    print("\n--- Top 10: RK -> Trans (74,040 configs; 13+11 contiguous keystream) ---")
    print(f"{'#':>2}  {'LL/ch':>7}  {'z':>6}  {'BiLL':>7}  {'IoC':>6}  {'Alpha/Mode':<12}  {'Transposition':<34}  {'Recovered 13 / 11 Keystream'}")
    for i, r in enumerate(res["top_rk_trans"], 1):
        print(
            f"{i:>2}  {r['ll']:>7.4f}  {r['z']:>+6.2f}  {r['bi_ll']:>7.4f}  {r['ioc']:>6.4f}  "
            f"{r['alpha'] + '/' + r['mode']:<12}  {r['trans']:<34}  {r['key_display']}"
        )

    print("\n--- Top 10: Trans -> RK (74,040 configs; sorted book-position runs) ---")
    print(f"{'#':>2}  {'z':>6}  {'LL/ch':>7}  {'IoC':>6}  {'Runs/Bi/Tri':<11}  {'Alpha/Mode':<12}  {'Transposition':<30}  {'Recovered Book Runs'}")
    for i, r in enumerate(res["top_trans_rk"], 1):
        rbt = f"{r['n_runs']}/{r['n_bi']}/{r['n_tri']}"
        print(
            f"{i:>2}  {r['z']:>+6.2f}  {r['ll']:>7.4f}  {r['ioc']:>6.4f}  {rbt:<11}  "
            f"{r['alpha'] + '/' + r['mode']:<12}  {r['trans']:<30}  {r['key_display']}"
        )

    print("\n--- Overall Top 10 Across All 148,080 Configs (by z-score) ---")
    for i, r in enumerate(res["top_combined"], 1):
        print(
            f"{i:>2}  [{r['order']:<9}] z={r['z']:>+6.2f}  LL={r['ll']:>7.4f}  IoC={r['ioc']:.4f}  "
            f"{r['alpha']}/{r['mode']:<4}  {r['trans']:<32}  {r['key_display']}"
        )

    best_rk = res["top_rk_trans"][0]
    best_trk = res["top_trans_rk"][0]
    best_all = res["top_combined"][0]

    # 5. Empirical Null Control: 100 Full 148,080 Scans on Shuffled K4 Ciphertexts
    #    (Accounts for K4 letter frequencies, crib letter frequencies, and
    #     columnar permutation correlations across all 148,080 trials.)
    t_nc0 = time.perf_counter()
    nc_rng = random.Random(2026)
    nc_rk_lls: list[float] = []
    nc_rk_zs: list[float] = []
    nc_trk_zs: list[float] = []
    k4_chars = list(K4_CIPHERTEXT)
    n_null = 100
    for _ in range(n_null):
        nc_rng.shuffle(k4_chars)
        r_nc = scan_ciphertext(
            "".join(k4_chars), descs, sigma_crib, cal["rand_mean"], cal["rand_std"], top_k=1
        )
        nc_rk_lls.append(r_nc["top_rk_trans"][0]["ll"])
        nc_rk_zs.append(r_nc["top_rk_trans"][0]["z"])
        nc_trk_zs.append(r_nc["top_trans_rk"][0]["z"])
    t_nc1 = time.perf_counter()

    nc_rk_ll_arr = np.array(nc_rk_lls, dtype=np.float64)
    nc_rk_z_arr = np.array(nc_rk_zs, dtype=np.float64)
    nc_trk_z_arr = np.array(nc_trk_zs, dtype=np.float64)
    emp_p_rk = float((nc_rk_ll_arr >= best_rk["ll"]).sum() + 1) / (n_null + 1)
    emp_p_trk = float((nc_trk_z_arr >= best_trk["z"]).sum() + 1) / (n_null + 1)
    z_vs_null_rk = (best_rk["ll"] - float(nc_rk_ll_arr.mean())) / float(nc_rk_ll_arr.std())

    print(f"\n[5] Empirical Null Control ({n_null} full 148,080 scans on shuffled K4, {t_nc1 - t_nc0:.2f}s):")
    print(
        f"    Shuffled-K4 Best RK->Trans: LL mean={nc_rk_ll_arr.mean():.4f} (std={nc_rk_ll_arr.std():.4f}), "
        f"95%={np.percentile(nc_rk_ll_arr, 95):.4f}, max={nc_rk_ll_arr.max():.4f} (z={nc_rk_z_arr.max():+.2f})"
    )
    print(
        f"    Shuffled-K4 Best Trans->RK: z mean={nc_trk_z_arr.mean():+.2f} (std={nc_trk_z_arr.std():.2f}), "
        f"95%={np.percentile(nc_trk_z_arr, 95):+.2f}, max={nc_trk_z_arr.max():+.2f}"
    )
    print(
        f"    K4 vs Shuffled-K4 Null:     RK->Trans z_null={z_vs_null_rk:+.2f} (emp p={emp_p_rk:.4f}); "
        f"Trans->RK emp p={emp_p_trk:.4f}"
    )

    elapsed = time.perf_counter() - t0
    print(f"\n=== Summary (elapsed: {elapsed:.2f}s) ===")
    print(f"Tested: {res['tested']:,}")
    print(f"Real English 13+11 benchmark: mean={cal['eng_mean']:.4f} (z={eng_mean_z:+.2f}), 5th-pct={cal['eng_p05']:.4f} (z={eng_p05_z:+.2f})")
    print(f"Random 100k extreme value:    max={cal['rand_max']:.4f} (z={rand_max_z:+.2f})")
    print(f"Shuffled-K4 100-scan max:     max={nc_rk_ll_arr.max():.4f} (z={nc_rk_z_arr.max():+.2f})")
    print(f"K4 Best RK->Trans:            LL={best_rk['ll']:.4f} (z={best_rk['z']:+.2f}, z_null={z_vs_null_rk:+.2f}, emp_p={emp_p_rk:.4f}), IoC={best_rk['ioc']:.4f}, key={best_rk['key_display']}")
    print(f"K4 Best Trans->RK:            LL={best_trk['ll']:.4f} (z={best_trk['z']:+.2f}, emp_p={emp_p_trk:.4f}), IoC={best_trk['ioc']:.4f}, key={best_trk['key_display']}")
    # Require both strong separation above shuffled-K4 null (z_null > 3.5) and English-level LL
    verdict = "promising" if (z_vs_null_rk >= 3.5 and best_rk["ll"] >= cal["eng_mean"] - 0.15) else "ruled_out"
    print(f"Recommended status: {verdict}")


if __name__ == "__main__":
    main()
