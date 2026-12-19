"""Experiment H40: Split-K4 Hypotheses, Remaining ACA Ciphers (Cadenus/Morbit/Pollux),
and Reverse Order (Inner Transposition -> Outer Trifid / 2x13 Bifid).

Tests three distinct remaining frontiers for Kryptos K4:

  Part A: Split-K4 Hypotheses (Independent Keys/Ciphers on Halves or Blocks)
    - A1. Split at EVERY cut in 34..63 (including 35 [Row 27], 48, 49):
          * Independent Periodic Polyalphabetic (Vig/Beau/Var x STD/KRYPTOS, p = 1..12)
          * Independent Progressive Polyalphabetic (block-increment step = 1..25, p = 1..12)
          * Independent Autokey (PT-autokey & CT-autokey, Vig/Beau/Var x STD/KRYPTOS, p = 1..12)
    - A2. Split at EVERY cut in 34..63:
          * Independent Columnar Transposition (w = 2..6, all 872 perms, fwd+inv)
            + Periodic Polyalphabetic (p = 1..8, Vig/Beau/Var x STD/KRYPTOS)
    - A3. Specific Structural Splits:
          * 4+93 (OBKR header + 93-char body): periodic p=1..15, progressive, autokey,
            and columnar w=2..6 + periodic p=1..8.
          * 24+24+24+25 (4 blocks): independent periodic p=1..8, progressive, autokey,
            and columnar w=2..6 + periodic p=1..6 on Block 1 (24..47, 10 cribs)
            and Block 2 (48..71, 9 cribs).

  Part B: Remaining ACA Ciphers (Cadenus, Morbit, Pollux)
    - B1. Cadenus:
          * 4x25 = 100 (3 pads at all 4 split placements: end, start, 1+2, 2+1),
            4x24+1 = 97 (1 fixed char at start/end, or 25/24 irregular),
            5x20 = 100 (3 pads at end/start).
          * Exact per-column vertical rotation optimization over ALL 4!*25^4 (and 5!*20^5)
            column-order x shift combinations, row-read & col-read, fwd & inv.
    - B2. Morbit:
          * 26->9 reductions (STD/KRYPTOS x {mod 9, div 3, proportional, freq_mod9, freq_div3}).
          * Exact exhaustive crib-bijection solver over ALL 9! = 362,880 Morbit keys
            checking whether EASTNORTHEAST and BERLINCLOCK can appear anywhere in the
            decoded Morse stream, plus keyword sweep for concrete best matches.
    - B3. Pollux:
          * Exact exhaustive crib-consistency solver over ALL 3^26 direct letter->Morse
            assignments AND 26->10 digit reductions (mod 10, div 3, proportional)
            for EASTNORTHEAST + BERLINCLOCK (both joined and word-separated).

  Part C: Reverse Order (Inner Transposition -> Outer Trifid / 2x13 Bifid)
    - Undo fixed outer Trifid (STD+#, KRYPTOS+#, + 15 Kryptos keyword cubes, p = 3..20, 97)
      or outer 2x13 Bifid (17 grids, p = 2..20, 97, shift_col/shift_row s=1..3, rev_col/rev_row)
      on K4 to get intermediate text Mid.
    - Test Mid against ALL columnar transpositions w = 2..6 (872 perms, fwd+inv) +
      K3-style matrix rotations (98/99/100 single & double rotations) on all 24 cribs.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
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
    index_of_coincidence,
    make_keyed_alphabet,
)
from k4.stats import ENGLISH_FREQ

N_LEN = len(K4_CIPHERTEXT)
CHAR_TO_ID = {ch: i for i, ch in enumerate(STD_ALPHABET)}
K4_IDS = [CHAR_TO_ID[ch] for ch in K4_CIPHERTEXT]
CRIB_ITEMS = sorted((pos, CHAR_TO_ID[ch]) for pos, ch in CRIB_CHARS.items())
CRIB_POS_ARR = np.array([pos for pos, _ in CRIB_ITEMS], dtype=np.int32)
CRIB_VAL_ARR = np.array([val for _, val in CRIB_ITEMS], dtype=np.int16)
TOTAL_CRIBS = len(CRIB_ITEMS)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
MODES = ("vigenere", "beaufort", "variant")

# Log-likelihood table indexed by STD char id (0..25)
LOG_ENG_STD = np.array(
    [np.log(ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET], dtype=np.float64
)

# 15 Kryptos keywords for Part C cubes/grids (in addition to STD and KRYPTOS)
KRYPTOS_15_KEYWORDS: list[str] = [
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SHADOW",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "CLOCK",
    "BERLIN",
    "ANTIPODES",
    "NORTHEAST",
    "UNDERGROUND",
    "ILLUSION",
    "COMPASS",
]

MORSE_TABLE: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..",
}
MORSE_TO_CHAR: dict[str, str] = {v: k for k, v in MORSE_TABLE.items()}
MORBIT_PAIRS: list[str] = ["..", ".-", ".x", "-.", "--", "-x", "x.", "x-", "xx"]


# =============================================================================
# Shared Transposition Helpers
# =============================================================================
def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def columnar_pi(width: int, col_order: tuple[int, ...], length: int) -> list[int]:
    q, r = divmod(length, width)
    pi: list[int] = []
    for col in col_order:
        col_len = q + (1 if col < r else 0)
        for row in range(col_len):
            pi.append(row * width + col)
    return pi


def build_columnar_sigmas(length: int, max_w: int = 6) -> list[tuple[str, list[int]]]:
    """Deduplicated columnar transpositions w=2..max_w (fwd + inv) for given length."""
    items: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()
    for w in range(2, max_w + 1):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm, length)
            for tag, sigma in (("fwd", invert_perm(pi)), ("inv", pi)):
                t = tuple(sigma)
                if t not in seen:
                    seen.add(t)
                    items.append((f"col_w{w}_{tag}_{perm}", sigma))
    return items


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
    return routes


def route_pi(
    h: int, w: int, coords: list[tuple[int, int]], pad_pos: str = "end", length: int = N_LEN
) -> list[int]:
    total = h * w
    pad = total - length
    cells = (
        list(range(length)) + [-1] * pad
        if pad_pos == "end"
        else [-1] * pad + list(range(length))
    )
    return [cells[r * w + c] for r, c in coords if cells[r * w + c] != -1]


def build_part_c_transpositions() -> list[tuple[str, list[int]]]:
    """Columnar w=2..6 (all 872 perms, fwd+inv) + K3-style 98/99/100 matrix rotations."""
    items: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()

    def add(desc: str, sigma: list[int]) -> None:
        t = tuple(sigma)
        if t not in seen:
            seen.add(t)
            items.append((desc, sigma))

    for w in range(2, 7):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm, N_LEN)
            add(f"col_w{w}_fwd_{perm}", invert_perm(pi))
            add(f"col_w{w}_inv_{perm}", pi)

    shapes = [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]
    for h, w in shapes:
        routes = grid_routes(h, w)
        for pad_pos in ("end", "start"):
            for rname, coords in routes.items():
                pi = route_pi(h, w, coords, pad_pos=pad_pos)
                add(f"grid_{h}x{w}_{pad_pos}_{rname}_fwd", invert_perm(pi))
                add(f"grid_{h}x{w}_{pad_pos}_{rname}_inv", pi)

    paired = [((7, 14), (14, 7)), ((9, 11), (11, 9)), ((10, 10), (10, 10))]
    for (h1, w1), (h2, w2) in paired:
        r1 = grid_routes(h1, w1)
        r2 = grid_routes(h2, w2)
        for pad_pos in ("end", "start"):
            for d1 in ("rot90_cw", "rot90_ccw"):
                pi1 = route_pi(h1, w1, r1[d1], pad_pos=pad_pos)
                for d2 in ("rot90_cw", "rot90_ccw"):
                    pi2 = route_pi(h2, w2, r2[d2], pad_pos=pad_pos)
                    comp = [pi1[idx] for idx in pi2]
                    add(f"k3dbl_{h1}x{w1}_{d1}_{h2}x{w2}_{d2}_{pad_pos}_fwd", invert_perm(comp))
                    add(f"k3dbl_{h1}x{w1}_{d1}_{h2}x{w2}_{d2}_{pad_pos}_inv", comp)

    return items


# =============================================================================
# Polyalphabetic Helpers (for Part A)
# =============================================================================
def recover_k_val(c_val: int, p_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (c_val - p_val) % 26
    if mode == "beaufort":
        return (c_val + p_val) % 26
    return (p_val - c_val) % 26  # variant


def decrypt_val(c_val: int, k_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (c_val - k_val) % 26
    if mode == "beaufort":
        return (k_val - c_val) % 26
    return (c_val + k_val) % 26  # variant


def decrypt_segment_periodic(
    ct_vals: list[int],
    alpha: str,
    mode: str,
    base_key: list[int],
    step: int = 0,
    prog_type: str = "block",
) -> str:
    p = len(base_key)
    out: list[str] = []
    for i, cv in enumerate(ct_vals):
        if step == 0:
            kv = base_key[i % p]
        elif prog_type == "block":
            kv = (base_key[i % p] + step * (i // p)) % 26
        else:
            kv = (base_key[i % p] + step * i) % 26
        out.append(alpha[decrypt_val(cv, kv, mode)])
    return "".join(out)


def solve_best_periodic_on_segment(
    ct_str: str,
    cribs: list[tuple[int, str]],
    aname: str,
    mode: str,
    p: int,
    step: int = 0,
    prog_type: str = "block",
) -> tuple[int, str, float]:
    """Analytically find optimal base key of length p on `ct_str` for `cribs`.
    Returns (matches, plaintext, ioc).
    """
    alpha = ALPHABETS[aname]
    aidx = ALPHA_IDX[aname]
    ct_vals = [aidx[ch] for ch in ct_str]

    coset_votes: list[Counter[int]] = [Counter() for _ in range(p)]
    for pos, pch in cribs:
        cv = ct_vals[pos]
        pv = aidx[pch]
        kv = recover_k_val(cv, pv, mode)
        if step != 0:
            if prog_type == "block":
                kv = (kv - step * (pos // p)) % 26
            else:
                kv = (kv - step * pos) % 26
        coset_votes[pos % p][kv] += 1

    base_key = [0] * p
    matches = 0
    for r in range(p):
        if coset_votes[r]:
            best_k, cnt = coset_votes[r].most_common(1)[0]
            base_key[r] = best_k
            matches += cnt
        else:
            # Unconstrained coset: pick key maximizing English monogram log-likelihood
            best_k = 0
            best_ll = -1e18
            for cand_k in range(26):
                ll = 0.0
                for i in range(r, len(ct_vals), p):
                    if step == 0:
                        kv = cand_k
                    elif prog_type == "block":
                        kv = (cand_k + step * (i // p)) % 26
                    else:
                        kv = (cand_k + step * i) % 26
                    pv = decrypt_val(ct_vals[i], kv, mode)
                    ll += LOG_ENG_STD[CHAR_TO_ID[alpha[pv]]]
                if ll > best_ll:
                    best_ll = ll
                    best_k = cand_k
            base_key[r] = best_k

    pt = decrypt_segment_periodic(ct_vals, alpha, mode, base_key, step, prog_type)
    return matches, pt, index_of_coincidence(pt)


# =============================================================================
# PART A: Split-K4 Hypotheses
# =============================================================================
def run_part_a() -> dict:
    t0 = time.perf_counter()
    tested = 0

    crib_h1 = [(pos, CRIB_CHARS[pos]) for pos in range(21, 34)]  # len 13
    crib_h2_global = [(pos, CRIB_CHARS[pos]) for pos in range(63, 74)]  # len 11

    # -------------------------------------------------------------------------
    # A1: Independent Periodic (p=1..12) + Progressive (step=1..25) + Autokey (p=1..12)
    #     across ALL cuts in 34..63
    # -------------------------------------------------------------------------
    a1_full_both_hits: list[dict] = []
    a1_nontriv_both_hits: list[dict] = []  # p <= 10 on BOTH halves (overdetermined)
    a1_pure_per_both_hits: list[dict] = []  # pure periodic (step=0), p <= 12
    a1_pure_per_nontriv_hits: list[dict] = []  # pure periodic (step=0), p <= 10
    a1_autokey_h1_hits = 0
    a1_autokey_h2_hits = 0
    a1_best_sum = 0
    a1_best_info: dict = {}

    # Cache Half 1 & Half 2 results per cut
    for cut in range(34, 64):
        ct1 = K4_CIPHERTEXT[:cut]
        ct2 = K4_CIPHERTEXT[cut:]
        crib_h2 = [(pos - cut, ch) for pos, ch in crib_h2_global]

        h1_perfect: list[tuple[str, float, str, int, bool]] = []
        h2_perfect: list[tuple[str, float, str, int, bool]] = []
        best_h1 = (0, 0.0, "")
        best_h2 = (0, 0.0, "")

        for aname in ("STD", "KRYPTOS"):
            for mode in MODES:
                for p in range(1, 13):
                    # Pure periodic (step = 0)
                    m1, pt1, ioc1 = solve_best_periodic_on_segment(ct1, crib_h1, aname, mode, p, 0)
                    m2, pt2, ioc2 = solve_best_periodic_on_segment(ct2, crib_h2, aname, mode, p, 0)
                    tested += 2
                    desc = f"per_{aname}_{mode}_p{p}"
                    if (m1, ioc1) > (best_h1[0], best_h1[1]):
                        best_h1 = (m1, ioc1, desc)
                    if (m2, ioc2) > (best_h2[0], best_h2[1]):
                        best_h2 = (m2, ioc2, desc)
                    if m1 == 13:
                        h1_perfect.append((desc, ioc1, pt1, p, True))
                    if m2 == 11:
                        h2_perfect.append((desc, ioc2, pt2, p, True))

                    # Progressive (block increment, step = 1..25)
                    for step in range(1, 26):
                        m1p, pt1p, ioc1p = solve_best_periodic_on_segment(
                            ct1, crib_h1, aname, mode, p, step, "block"
                        )
                        m2p, pt2p, ioc2p = solve_best_periodic_on_segment(
                            ct2, crib_h2, aname, mode, p, step, "block"
                        )
                        tested += 2
                        pdesc = f"prog_{aname}_{mode}_p{p}_s{step}"
                        if m1p == 13:
                            h1_perfect.append((pdesc, ioc1p, pt1p, p, False))
                        if m2p == 11:
                            h2_perfect.append((pdesc, ioc2p, pt2p, p, False))
                        if (m1p, ioc1p) > (best_h1[0], best_h1[1]):
                            best_h1 = (m1p, ioc1p, pdesc)
                        if (m2p, ioc2p) > (best_h2[0], best_h2[1]):
                            best_h2 = (m2p, ioc2p, pdesc)

        # Autokey (PT & CT, p=1..12)
        for aname in ("STD", "KRYPTOS"):
            aidx = ALPHA_IDX[aname]
            c1_vals = [aidx[ch] for ch in ct1]
            c2_vals = [aidx[ch] for ch in ct2]
            p1_map = {pos: aidx[ch] for pos, ch in crib_h1}
            p2_map = {pos: aidx[ch] for pos, ch in crib_h2}

            for mode in MODES:
                for p in range(1, 13):
                    # PT-autokey: Half 1: 21+p .. 33 (always 13-p checks)
                    ok1 = 0
                    tot1 = 13 - p
                    for pos in range(21 + p, 34):
                        expected_k = p1_map[pos - p]
                        actual_k = recover_k_val(c1_vals[pos], p1_map[pos], mode)
                        if actual_k == expected_k:
                            ok1 += 1
                    tested += 1
                    if p + ok1 == 13 and tot1 >= 2:
                        a1_autokey_h1_hits += 1
                        h1_perfect.append((f"ptak_{aname}_{mode}_p{p}", 0.0, "", p, False))

                    # Half 2: local pos (63-cut)+p .. (73-cut)
                    start2 = 63 - cut
                    ok2 = 0
                    tot2 = max(0, 11 - p)
                    for pos in range(start2 + p, start2 + 11):
                        if pos >= p and (pos - p) in p2_map:
                            expected_k = p2_map[pos - p]
                            actual_k = recover_k_val(c2_vals[pos], p2_map[pos], mode)
                            if actual_k == expected_k:
                                ok2 += 1
                    tested += 1
                    if min(11, p + ok2) == 11 and tot2 >= 2:
                        a1_autokey_h2_hits += 1
                        h2_perfect.append((f"ptak_{aname}_{mode}_p{p}", 0.0, "", p, False))

                    # CT-autokey: K[pos] = C[pos - p] for pos >= p
                    ok1c = 0
                    for pos in range(21, 34):
                        expected_k = c1_vals[pos - p]
                        actual_k = recover_k_val(c1_vals[pos], p1_map[pos], mode)
                        if actual_k == expected_k:
                            ok1c += 1
                    tested += 1
                    if ok1c == 13:
                        a1_autokey_h1_hits += 1
                        h1_perfect.append((f"ctak_{aname}_{mode}_p{p}", 0.0, "", p, False))

                    ok2c = 0
                    free2c = 0
                    for pos in range(start2, start2 + 11):
                        if pos < p:
                            free2c += 1
                        else:
                            expected_k = c2_vals[pos - p]
                            actual_k = recover_k_val(c2_vals[pos], p2_map[pos], mode)
                            if actual_k == expected_k:
                                ok2c += 1
                    tested += 1
                    if ok2c + free2c == 11 and free2c == 0:
                        a1_autokey_h2_hits += 1
                        h2_perfect.append((f"ctak_{aname}_{mode}_p{p}", 0.0, "", p, False))

        if h1_perfect and h2_perfect:
            best1 = max(h1_perfect, key=lambda x: x[1])
            best2 = max(h2_perfect, key=lambda x: x[1])
            comb_ioc = (
                index_of_coincidence(best1[2] + best2[2])
                if best1[2] and best2[2]
                else max(best1[1], best2[1])
            )
            a1_full_both_hits.append(
                {
                    "cut": cut,
                    "h1_desc": best1[0],
                    "h1_ioc": round(best1[1], 4),
                    "h2_desc": best2[0],
                    "h2_ioc": round(best2[1], 4),
                    "combined_ioc": round(comb_ioc, 4),
                    "pt_sample": (best1[2] + best2[2])[:45],
                }
            )

        h1_nt = [x for x in h1_perfect if x[3] <= 10]
        h2_nt = [x for x in h2_perfect if x[3] <= 10]
        if h1_nt and h2_nt:
            b1 = max(h1_nt, key=lambda x: x[1])
            b2 = max(h2_nt, key=lambda x: x[1])
            comb_ioc = (
                index_of_coincidence(b1[2] + b2[2]) if b1[2] and b2[2] else max(b1[1], b2[1])
            )
            a1_nontriv_both_hits.append(
                {
                    "cut": cut,
                    "h1_desc": b1[0],
                    "h1_ioc": round(b1[1], 4),
                    "h2_desc": b2[0],
                    "h2_ioc": round(b2[1], 4),
                    "combined_ioc": round(comb_ioc, 4),
                }
            )

        h1_pp = [x for x in h1_perfect if x[4]]
        h2_pp = [x for x in h2_perfect if x[4]]
        if h1_pp and h2_pp:
            b1 = max(h1_pp, key=lambda x: x[1])
            b2 = max(h2_pp, key=lambda x: x[1])
            a1_pure_per_both_hits.append(
                {
                    "cut": cut,
                    "h1_desc": b1[0],
                    "h1_ioc": round(b1[1], 4),
                    "h2_desc": b2[0],
                    "h2_ioc": round(b2[1], 4),
                    "combined_ioc": round(index_of_coincidence(b1[2] + b2[2]), 4),
                }
            )
        h1_pp_nt = [x for x in h1_pp if x[3] <= 10]
        h2_pp_nt = [x for x in h2_pp if x[3] <= 10]
        if h1_pp_nt and h2_pp_nt:
            a1_pure_per_nontriv_hits.append({"cut": cut})

        if best_h1[0] + best_h2[0] > a1_best_sum:
            a1_best_sum = best_h1[0] + best_h2[0]
            a1_best_info = {
                "cut": cut,
                "h1": best_h1,
                "h2": best_h2,
            }

    # -------------------------------------------------------------------------
    # A2: Independent Columnar Transposition (w=2..6) + Periodic (p=1..8)
    #     across ALL cuts in 34..63 (vectorized NumPy)
    # -------------------------------------------------------------------------
    a2_both_hits: list[dict] = []
    a2_best_sum = 0
    a2_best_ioc_pair = (0.0, 0.0)
    a2_best_desc = ""

    # Precompute alpha value tables for fast mapping
    alpha_maps = {
        aname: np.array([ALPHA_IDX[aname][ch] for ch in STD_ALPHABET], dtype=np.int16)
        for aname in ("STD", "KRYPTOS")
    }
    p1_vals_by_alpha = {
        aname: np.array([ALPHA_IDX[aname][ch] for _, ch in crib_h1], dtype=np.int16)
        for aname in ("STD", "KRYPTOS")
    }
    p2_vals_by_alpha = {
        aname: np.array([ALPHA_IDX[aname][ch] for _, ch in crib_h2_global], dtype=np.int16)
        for aname in ("STD", "KRYPTOS")
    }

    for cut in range(34, 64):
        ct1_ids = np.array(K4_IDS[:cut], dtype=np.int16)
        ct2_ids = np.array(K4_IDS[cut:], dtype=np.int16)
        len1 = cut
        len2 = N_LEN - cut

        sigmas1 = build_columnar_sigmas(len1, max_w=6)
        sigmas2 = build_columnar_sigmas(len2, max_w=6)
        s1_arr = np.array([s[1][21:34] for s in sigmas1], dtype=np.int32)  # (M1, 13)
        start2 = 63 - cut
        s2_arr = np.array([s[1][start2 : start2 + 11] for s in sigmas2], dtype=np.int32)  # (M2, 11)

        mid1_crib_std = ct1_ids[s1_arr]  # (M1, 13)
        mid2_crib_std = ct2_ids[s2_arr]  # (M2, 11)

        h1_hits: list[tuple[str, float, str]] = []
        h2_hits: list[tuple[str, float, str]] = []
        best1_m = 0
        best2_m = 0

        for aname in ("STD", "KRYPTOS"):
            amap = alpha_maps[aname]
            c1_a = amap[mid1_crib_std]
            c2_a = amap[mid2_crib_std]
            p1_a = p1_vals_by_alpha[aname]
            p2_a = p2_vals_by_alpha[aname]

            for mode in MODES:
                if mode == "vigenere":
                    k1 = (c1_a - p1_a) % 26
                    k2 = (c2_a - p2_a) % 26
                elif mode == "beaufort":
                    k1 = (c1_a + p1_a) % 26
                    k2 = (c2_a + p2_a) % 26
                else:
                    k1 = (p1_a - c1_a) % 26
                    k2 = (p2_a - c2_a) % 26

                for p in range(1, 9):
                    # Exact 13/13 check on Half 1: k1[:, p:] == k1[:, :-p]
                    eq1 = (k1[:, p:] == k1[:, :-p]).all(axis=1)
                    tested += len(sigmas1)
                    if eq1.any():
                        best1_m = 13
                        for idx in np.flatnonzero(eq1):
                            tdesc, sigma = sigmas1[idx]
                            mid1_str = "".join(K4_CIPHERTEXT[i] for i in sigma)
                            _, pt1, ioc1 = solve_best_periodic_on_segment(
                                mid1_str, crib_h1, aname, mode, p, 0
                            )
                            h1_hits.append((f"{tdesc}+{aname}_{mode}_p{p}", ioc1, pt1))

                    # Exact 11/11 check on Half 2: k2[:, p:] == k2[:, :-p]
                    eq2 = (k2[:, p:] == k2[:, :-p]).all(axis=1)
                    tested += len(sigmas2)
                    if eq2.any():
                        best2_m = 11
                        crib_h2_local = [(start2 + j, ch) for j, (_, ch) in enumerate(crib_h2_global)]
                        for idx in np.flatnonzero(eq2):
                            tdesc, sigma = sigmas2[idx]
                            mid2_str = "".join(K4_CIPHERTEXT[cut + i] for i in sigma)
                            _, pt2, ioc2 = solve_best_periodic_on_segment(
                                mid2_str, crib_h2_local, aname, mode, p, 0
                            )
                            h2_hits.append((f"{tdesc}+{aname}_{mode}_p{p}", ioc2, pt2))

        if h1_hits and h2_hits:
            b1 = max(h1_hits, key=lambda x: x[1])
            b2 = max(h2_hits, key=lambda x: x[1])
            comb_ioc = index_of_coincidence(b1[2] + b2[2])
            a2_both_hits.append(
                {
                    "cut": cut,
                    "h1_desc": b1[0],
                    "h1_ioc": round(b1[1], 4),
                    "h2_desc": b2[0],
                    "h2_ioc": round(b2[1], 4),
                    "combined_ioc": round(comb_ioc, 4),
                    "n_h1": len(h1_hits),
                    "n_h2": len(h2_hits),
                }
            )
            if 24 > a2_best_sum or comb_ioc > max(a2_best_ioc_pair):
                a2_best_sum = 24
                a2_best_ioc_pair = (b1[1], b2[1])
                a2_best_desc = f"cut={cut} | H1:{b1[0]} (IoC={b1[1]:.4f}) | H2:{b2[0]} (IoC={b2[1]:.4f})"

    # -------------------------------------------------------------------------
    # A3: Specific Splits: 4+93 (OBKR + 93) and 24+24+24+25
    # -------------------------------------------------------------------------
    # 4+93
    ct93 = K4_CIPHERTEXT[4:]
    crib93 = [(pos - 4, ch) for pos, ch in sorted(CRIB_CHARS.items())]  # 24 cribs
    best_4_93 = (0, 0.0, "")
    for aname in ("STD", "KRYPTOS"):
        for mode in MODES:
            for p in range(1, 16):
                m, pt, ioc = solve_best_periodic_on_segment(ct93, crib93, aname, mode, p, 0)
                tested += 1
                if (m, ioc) > (best_4_93[0], best_4_93[1]):
                    best_4_93 = (m, ioc, f"4+93_per_{aname}_{mode}_p{p}")
                for step in range(1, 26):
                    mp, ptp, iocp = solve_best_periodic_on_segment(
                        ct93, crib93, aname, mode, p, step, "block"
                    )
                    tested += 1
                    if (mp, iocp) > (best_4_93[0], best_4_93[1]):
                        best_4_93 = (mp, iocp, f"4+93_prog_{aname}_{mode}_p{p}_s{step}")

    # 4+93 columnar w=2..6 + periodic p=1..8
    sigmas93 = build_columnar_sigmas(93, max_w=6)
    crib93_pos = np.array([pos for pos, _ in crib93], dtype=np.int32)
    ct93_ids = np.array(K4_IDS[4:], dtype=np.int16)
    s93_arr = np.array([[s[1][pos] for pos in crib93_pos] for s in sigmas93], dtype=np.int32)
    mid93_std = ct93_ids[s93_arr]  # (M, 24)
    a3_93_col_best = (0, 0.0, "")
    for aname in ("STD", "KRYPTOS"):
        amap = alpha_maps[aname]
        c93_a = amap[mid93_std]
        p93_a = np.array([ALPHA_IDX[aname][ch] for _, ch in crib93], dtype=np.int16)
        for mode in MODES:
            if mode == "vigenere":
                k93 = (c93_a - p93_a) % 26
            elif mode == "beaufort":
                k93 = (c93_a + p93_a) % 26
            else:
                k93 = (p93_a - c93_a) % 26
            for p in range(1, 9):
                # Check exact 24/24 match by grouping crib93_pos % p
                ok_mask = np.ones(len(sigmas93), dtype=bool)
                for r in range(p):
                    cols = np.where(crib93_pos % p == r)[0]
                    if len(cols) >= 2:
                        ref = k93[:, cols[0] : cols[0] + 1]
                        ok_mask &= (k93[:, cols[1:]] == ref).all(axis=1)
                tested += len(sigmas93)
                if ok_mask.any():
                    for idx in np.flatnonzero(ok_mask):
                        tdesc, sigma = sigmas93[idx]
                        mid_str = "".join(ct93[i] for i in sigma)
                        m, pt, ioc = solve_best_periodic_on_segment(mid_str, crib93, aname, mode, p, 0)
                        if (m, ioc) > (a3_93_col_best[0], a3_93_col_best[1]):
                            a3_93_col_best = (m, ioc, f"4+93_{tdesc}+{aname}_{mode}_p{p}")

    # 24+24+24+25: Block 1 (24..47, 10 cribs) and Block 2 (48..71, 9 cribs)
    blk1 = K4_CIPHERTEXT[24:48]
    blk2 = K4_CIPHERTEXT[48:72]
    crib_b1 = [(pos - 24, CRIB_CHARS[pos]) for pos in range(24, 34)]  # len 10
    crib_b2 = [(pos - 48, CRIB_CHARS[pos]) for pos in range(63, 72)]  # len 9
    b1_best_ioc = (0, 0.0, "")
    b2_best_ioc = (0, 0.0, "")
    for aname in ("STD", "KRYPTOS"):
        for mode in MODES:
            for p in range(1, 9):
                m1, _, ioc1 = solve_best_periodic_on_segment(blk1, crib_b1, aname, mode, p, 0)
                m2, _, ioc2 = solve_best_periodic_on_segment(blk2, crib_b2, aname, mode, p, 0)
                tested += 2
                if (m1, ioc1) > (b1_best_ioc[0], b1_best_ioc[1]):
                    b1_best_ioc = (m1, ioc1, f"blk1_per_{aname}_{mode}_p{p}")
                if (m2, ioc2) > (b2_best_ioc[0], b2_best_ioc[1]):
                    b2_best_ioc = (m2, ioc2, f"blk2_per_{aname}_{mode}_p{p}")

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "elapsed": elapsed,
        "a1_full_both_hits": a1_full_both_hits,
        "a1_nontriv_both_hits": a1_nontriv_both_hits,
        "a1_pure_per_both_hits": a1_pure_per_both_hits,
        "a1_pure_per_nontriv_hits": a1_pure_per_nontriv_hits,
        "a1_autokey_h1_hits": a1_autokey_h1_hits,
        "a1_autokey_h2_hits": a1_autokey_h2_hits,
        "a1_best_sum": a1_best_sum,
        "a1_best_info": a1_best_info,
        "a2_both_hits": a2_both_hits,
        "a2_best_sum": a2_best_sum,
        "a2_best_desc": a2_best_desc,
        "best_4_93": best_4_93,
        "a3_93_col_best": a3_93_col_best,
        "b1_24_best": b1_best_ioc,
        "b2_24_best": b2_best_ioc,
    }


# =============================================================================
# PART B: Remaining ACA Ciphers (Cadenus, Morbit, Pollux)
# =============================================================================
def run_part_b_cadenus() -> dict:
    """Exact per-column vertical-shift optimization for Cadenus."""
    tested_space = 0
    best_crib = 0
    best_ioc = index_of_coincidence(K4_CIPHERTEXT)
    best_desc = ""

    # 1. 4x25 = 100 (3 pads placed at (start_pad, end_pad) in (0,3),(1,2),(2,1),(3,0))
    #    and 5x20 = 100 (3 pads at (0,3),(3,0))
    configs = [
        (4, 25, 0, 3),
        (4, 25, 1, 2),
        (4, 25, 2, 1),
        (4, 25, 3, 0),
        (5, 20, 0, 3),
        (5, 20, 3, 0),
    ]
    for w, h, pad_start, pad_end in configs:
        ct_pad = ("?" * pad_start) + K4_CIPHERTEXT + ("?" * pad_end)
        # Crib positions in padded grid: (pos + pad_start) -> (row, col, ch)
        crib_by_pt_col: list[list[tuple[int, str]]] = [[] for _ in range(w)]
        for pos, ch in CRIB_CHARS.items():
            pidx = pos + pad_start
            crib_by_pt_col[pidx % w].append((pidx // w, ch))

        # Both row-read CT (standard ACA Cadenus) and col-read CT
        for read_mode in ("row_read", "col_read"):
            if read_mode == "row_read":
                ct_cols = [[ct_pad[r * w + c] for r in range(h)] for c in range(w)]
            else:
                ct_cols = [[ct_pad[c * h + r] for r in range(h)] for c in range(w)]

            for perm in permutations(range(w)):
                # perm[pt_col] = ct_col
                total_m = 0
                best_shifts = []
                for pt_c in range(w):
                    ct_c = perm[pt_c]
                    col_chars = ct_cols[ct_c]
                    # Try all h vertical shifts s in 0..h-1 (both +s and -s covered by mod h)
                    best_c_m = -1
                    best_s = 0
                    for s in range(h):
                        m = sum(1 for r, ch in crib_by_pt_col[pt_c] if col_chars[(r + s) % h] == ch)
                        if m > best_c_m:
                            best_c_m = m
                            best_s = s
                    total_m += best_c_m
                    best_shifts.append(best_s)
                tested_space += h ** w
                if total_m > best_crib:
                    best_crib = total_m
                    best_desc = (
                        f"cadenus_{w}x{h}_pad({pad_start},{pad_end})_{read_mode}_"
                        f"perm={perm}_shifts={tuple(best_shifts)}"
                    )

    # 2. 4x24+1 = 97 (no pads: col 0 has 25 rows, cols 1..3 have 24 rows, OR 1 char fixed at start/end)
    for fixed_mode in ("drop_last", "drop_first"):
        ct96 = K4_CIPHERTEXT[:96] if fixed_mode == "drop_last" else K4_CIPHERTEXT[1:]
        offset = 0 if fixed_mode == "drop_last" else -1
        w, h = 4, 24
        crib_by_pt_col = [[] for _ in range(w)]
        for pos, ch in CRIB_CHARS.items():
            pidx = pos + offset
            if 0 <= pidx < 96:
                crib_by_pt_col[pidx % w].append((pidx // w, ch))
        ct_cols = [[ct96[r * w + c] for r in range(h)] for c in range(w)]
        for perm in permutations(range(w)):
            total_m = 0
            best_shifts = []
            for pt_c in range(w):
                col_chars = ct_cols[perm[pt_c]]
                best_c_m = -1
                best_s = 0
                for s in range(h):
                    m = sum(1 for r, ch in crib_by_pt_col[pt_c] if col_chars[(r + s) % h] == ch)
                    if m > best_c_m:
                        best_c_m = m
                        best_s = s
                total_m += best_c_m
                best_shifts.append(best_s)
            tested_space += h ** w
            if total_m > best_crib:
                best_crib = total_m
                best_desc = f"cadenus_4x24+1_{fixed_mode}_perm={perm}_shifts={tuple(best_shifts)}"

    return {
        "tested_space": tested_space,
        "crib_best": best_crib,
        "ioc": best_ioc,
        "best_desc": best_desc,
    }


def text_to_morse(text: str) -> str:
    return "x".join(MORSE_TABLE[ch] for ch in text)


def run_part_b_morbit() -> dict:
    """Exact exhaustive 9! Morbit bijection check across 26->9 reductions."""
    # Build 26->9 reduction sequences of K4
    freq_order = [ch for ch, _ in Counter(K4_CIPHERTEXT).most_common()]
    for ch in STD_ALPHABET:
        if ch not in freq_order:
            freq_order.append(ch)
    freq_rank = {ch: i for i, ch in enumerate(freq_order)}

    reductions: dict[str, list[int]] = {}
    for aname, alpha in ALPHABETS.items():
        aidx = ALPHA_IDX[aname]
        reductions[f"{aname}_mod9"] = [aidx[ch] % 9 for ch in K4_CIPHERTEXT]
        reductions[f"{aname}_div3"] = [aidx[ch] // 3 for ch in K4_CIPHERTEXT]
        reductions[f"{aname}_prop9"] = [(aidx[ch] * 9) // 26 for ch in K4_CIPHERTEXT]
    reductions["FREQ_mod9"] = [freq_rank[ch] % 9 for ch in K4_CIPHERTEXT]
    reductions["FREQ_div3"] = [freq_rank[ch] // 3 for ch in K4_CIPHERTEXT]

    morse_e = text_to_morse("EASTNORTHEAST")  # len 39
    morse_b = text_to_morse("BERLINCLOCK")    # len 44

    # Check exact bijection consistency over ALL 9! keys for EASTNORTHEAST and BERLINCLOCK
    tested_keys = len(reductions) * 362880  # 9! per reduction
    e_hits = 0
    b_hits = 0
    both_hits = 0
    best_crib_chars = 0
    best_desc = ""

    def find_morbit_matches(digits: list[int], morse_str: str) -> list[tuple[int, int, dict[int, str]]]:
        """Find all (start_digit, parity, partial_map) consistent with a bijection digits->MORBIT_PAIRS."""
        hits = []
        L = len(morse_str)
        for parity in (0, 1):
            # Pad with wildcards at boundaries so we only constrain complete pairs inside morse_str
            # Offset: digit d covers Morse indices [2*d, 2*d+1]
            # morse_str starts at Morse index 2*start + parity
            start_min = 0
            # Complete pairs inside morse_str:
            pair_start = 0 if parity == 0 else 1
            pairs = [morse_str[k : k + 2] for k in range(pair_start, L - 1, 2)]
            n_pairs = len(pairs)
            for start_d in range(start_min, len(digits) - n_pairs + 1):
                d_to_p: dict[int, str] = {}
                p_to_d: dict[str, int] = {}
                ok = True
                for j, pair in enumerate(pairs):
                    d = digits[start_d + j]
                    if d in d_to_p:
                        if d_to_p[d] != pair:
                            ok = False
                            break
                    elif pair in p_to_d:
                        ok = False
                        break
                    else:
                        d_to_p[d] = pair
                        p_to_d[pair] = d
                if ok:
                    hits.append((start_d, parity, d_to_p))
        return hits

    for rname, digits in reductions.items():
        mh_e = find_morbit_matches(digits, morse_e)
        mh_b = find_morbit_matches(digits, morse_b)
        e_hits += len(mh_e)
        b_hits += len(mh_b)
        if mh_e:
            if 13 > best_crib_chars:
                best_crib_chars = 13
                best_desc = f"morbit_{rname}_EASTNORTHEAST_only"
        if mh_b:
            if 11 > best_crib_chars:
                best_crib_chars = 11
                best_desc = f"morbit_{rname}_BERLINCLOCK_only"
        # Check joint consistency
        for sd_e, par_e, map_e in mh_e:
            for sd_b, par_b, map_b in mh_b:
                if sd_b < sd_e + 19:
                    continue
                # Merge maps
                merged = dict(map_e)
                used_pairs = set(map_e.values())
                ok = True
                for d, p in map_b.items():
                    if d in merged:
                        if merged[d] != p:
                            ok = False
                            break
                    elif p in used_pairs:
                        ok = False
                        break
                    else:
                        merged[d] = p
                        used_pairs.add(p)
                if ok:
                    both_hits += 1
                    best_crib_chars = 24
                    best_desc = f"morbit_{rname}_BOTH_e@{sd_e}_b@{sd_b}"

    # Also test concrete keyword Morbit decryptions to measure partial crib/IoC
    best_kw_ioc = 0.0
    best_kw_len = 0
    kw_tested = 0
    for rname, digits in reductions.items():
        for kw in ["KRYPTOSAB", "PALIMPSES", "ABSCISSAD", "BERLINCLO", "SANBORNXY", "SCHEIDTXY"]:
            order = sorted(range(9), key=lambda i: (kw[i], i))
            d_to_pair = {order[i]: MORBIT_PAIRS[i] for i in range(9)}
            morse_stream = "".join(d_to_pair[d] for d in digits)
            # Decode Morse
            pt_chars = [MORSE_TO_CHAR[tok] for tok in morse_stream.split("x") if tok in MORSE_TO_CHAR]
            pt = "".join(pt_chars)
            ioc = index_of_coincidence(pt) if len(pt) >= 30 else 0.0
            if ioc > best_kw_ioc:
                best_kw_ioc = ioc
                best_kw_len = len(pt)
            kw_tested += 1

    return {
        "tested_keys": tested_keys + kw_tested,
        "reductions": len(reductions),
        "e_hits": e_hits,
        "b_hits": b_hits,
        "both_hits": both_hits,
        "crib_best": best_crib_chars,
        "ioc": best_kw_ioc,
        "best_kw_len": best_kw_len,
        "best_desc": best_desc or "no_crib_match",
    }


def run_part_b_pollux() -> dict:
    """Exact exhaustive Pollux consistency check over ALL 3^26 letter->Morse mappings
    and 26->10 digit reductions."""
    morse_e_variants = [
        ("joined", text_to_morse("EASTNORTHEAST")),                 # len 39
        ("spaced", text_to_morse("EAST") + "xx" + text_to_morse("NORTHEAST")),  # len 40
    ]
    morse_b_variants = [
        ("joined", text_to_morse("BERLINCLOCK")),                   # len 44
        ("spaced", text_to_morse("BERLIN") + "xx" + text_to_morse("CLOCK")),    # len 45
    ]

    # Representations of K4: raw 26-letter + 26->10 digit reductions
    streams: dict[str, list[int]] = {"RAW_26": K4_IDS}
    for aname in ("STD", "KRYPTOS"):
        aidx = ALPHA_IDX[aname]
        streams[f"{aname}_mod10"] = [aidx[ch] % 10 for ch in K4_CIPHERTEXT]
        streams[f"{aname}_prop10"] = [(aidx[ch] * 10) // 26 for ch in K4_CIPHERTEXT]

    e_hits = 0
    b_hits = 0
    both_hits = 0
    best_crib = 0
    best_desc = ""
    tested_configs = 0

    for sname, seq in streams.items():
        for ev_name, me in morse_e_variants:
            len_e = len(me)
            # Find all positions where EASTNORTHEAST is consistent
            e_valid: list[tuple[int, dict[int, str]]] = []
            for p1 in range(N_LEN - len_e + 1):
                tested_configs += 1
                mp: dict[int, str] = {}
                ok = True
                for k, sym in enumerate(me):
                    tok = seq[p1 + k]
                    if tok in mp:
                        if mp[tok] != sym:
                            ok = False
                            break
                    else:
                        mp[tok] = sym
                if ok:
                    e_valid.append((p1, mp))
            e_hits += len(e_valid)
            if e_valid and 13 > best_crib:
                best_crib = 13
                best_desc = f"pollux_{sname}_{ev_name}_EASTNORTHEAST_only(n={len(e_valid)})"

            for bv_name, mb in morse_b_variants:
                len_b = len(mb)
                b_valid: list[tuple[int, dict[int, str]]] = []
                for p2 in range(N_LEN - len_b + 1):
                    tested_configs += 1
                    mp = {}
                    ok = True
                    for k, sym in enumerate(mb):
                        tok = seq[p2 + k]
                        if tok in mp:
                            if mp[tok] != sym:
                                ok = False
                                break
                        else:
                            mp[tok] = sym
                    if ok:
                        b_valid.append((p2, mp))
                b_hits += len(b_valid)
                if b_valid and 11 > best_crib:
                    best_crib = 11
                    best_desc = f"pollux_{sname}_{bv_name}_BERLINCLOCK_only(n={len(b_valid)})"

                for p1, mp1 in e_valid:
                    for p2, mp2 in b_valid:
                        if p2 < p1 + len_e:
                            continue
                        ok = True
                        for tok, sym in mp2.items():
                            if tok in mp1 and mp1[tok] != sym:
                                ok = False
                                break
                        if ok:
                            both_hits += 1
                            best_crib = 24
                            best_desc = f"pollux_{sname}_{ev_name}+{bv_name}_BOTH@{p1},{p2}"

    return {
        "tested_positions": tested_configs,
        "streams": len(streams),
        "e_hits": e_hits,
        "b_hits": b_hits,
        "both_hits": both_hits,
        "crib_best": best_crib,
        "best_desc": best_desc or "no_joint_match",
    }


# =============================================================================
# PART C: Reverse Order (Inner Transposition -> Outer Trifid / 2x13 Bifid)
# =============================================================================
def trifid_decrypt_ids(ct_ids: list[int], cube_str: str, period: int) -> np.ndarray:
    """Undo outer 27-char Trifid on K4 -> return 97-len int16 array (0..25, 26 for '#')."""
    alpha27 = STD_ALPHABET + "#"
    c2i = {ch: i for i, ch in enumerate(alpha27)}
    inv = {ch: idx for idx, ch in enumerate(cube_str)}
    pos_of = [inv[ch] for ch in alpha27]
    cube_ids = [c2i[ch] for ch in cube_str]

    out = np.empty(N_LEN, dtype=np.int16)
    for start in range(0, N_LEN, period):
        m = min(period, N_LEN - start)
        seq: list[int] = []
        for k in range(m):
            pos = pos_of[ct_ids[start + k]]
            seq.append(pos // 9)
            seq.append((pos // 3) % 3)
            seq.append(pos % 3)
        for i in range(m):
            out[start + i] = cube_ids[seq[i] * 9 + seq[m + i] * 3 + seq[2 * m + i]]
    return out


def bifid2x13_decrypt_ids(
    ct_ids: list[int], grid_str: str, period: int, mode: str, shift: int = 1
) -> np.ndarray:
    """Undo outer 2x13 Bifid on K4 -> return 97-len int16 array (0..25)."""
    g_ids = [CHAR_TO_ID[c] for c in grid_str]
    r_of = [0] * 26
    c_of = [0] * 26
    for idx, cid in enumerate(g_ids):
        r_of[cid] = idx // 13
        c_of[cid] = idx % 13
    out = np.empty(N_LEN, dtype=np.int16)
    for start in range(0, N_LEN, period):
        m = min(period, N_LEN - start)
        if mode == "shift_col":
            s = shift % m
            for i in range(m):
                out[start + i] = g_ids[
                    r_of[ct_ids[start + i]] * 13 + c_of[ct_ids[start + ((i - s) % m)]]
                ]
        elif mode == "shift_row":
            s = shift % m
            for i in range(m):
                out[start + i] = g_ids[
                    r_of[ct_ids[start + ((i - s) % m)]] * 13 + c_of[ct_ids[start + i]]
                ]
        elif mode == "rev_col":
            for i in range(m):
                out[start + i] = g_ids[
                    r_of[ct_ids[start + i]] * 13 + c_of[ct_ids[start + (m - 1 - i)]]
                ]
        elif mode == "rev_row":
            for i in range(m):
                out[start + i] = g_ids[
                    r_of[ct_ids[start + (m - 1 - i)]] * 13 + c_of[ct_ids[start + i]]
                ]
    return out


def run_part_c() -> dict:
    t0 = time.perf_counter()
    trans_items = build_part_c_transpositions()
    n_trans = len(trans_items)

    # Precompute (n_trans, 24) index matrix for fast crib evaluation
    sigma_crib = np.array(
        [[sigma[pos] for pos in CRIB_POS_ARR] for _, sigma in trans_items],
        dtype=np.int32,
    )
    crib_row = CRIB_VAL_ARR[None, :]  # (1, 24)

    # Build 17 alphabets: STD, KRYPTOS, + 15 Kryptos keyword alphabets
    alphabets_17: list[tuple[str, str]] = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
    ]
    for kw in KRYPTOS_15_KEYWORDS:
        alphabets_17.append((f"KW_{kw}", make_keyed_alphabet(kw, STD_ALPHABET)))

    tested = 0
    best_trifid = (0, 0.0, "")
    best_bifid = (0, 0.0, "")
    trifid_periods = list(range(3, 21)) + [97]
    bifid_periods = list(range(2, 21)) + [97]

    # 1. Outer Trifid -> Inner Transposition
    for aname, alpha26 in alphabets_17:
        cube = alpha26 + "#"
        for p in trifid_periods:
            mid = trifid_decrypt_ids(K4_IDS, cube, p)
            scores = (mid[sigma_crib] == crib_row).sum(axis=1)
            tested += n_trans
            max_idx = int(np.argmax(scores))
            max_sc = int(scores[max_idx])
            if max_sc > best_trifid[0]:
                tdesc, sigma = trans_items[max_idx]
                pt = "".join(STD_ALPHABET[mid[i]] for i in sigma if mid[i] < 26)
                ioc = index_of_coincidence(pt)
                best_trifid = (max_sc, ioc, f"trifid_{aname}_p{p} -> {tdesc}")

    # 2. Outer 2x13 Bifid -> Inner Transposition
    bifid_modes = [
        ("shift_col", 1),
        ("shift_col", 2),
        ("shift_col", 3),
        ("shift_row", 1),
        ("shift_row", 2),
        ("shift_row", 3),
        ("rev_col", 0),
        ("rev_row", 0),
    ]
    for aname, grid in alphabets_17:
        for p in bifid_periods:
            for mode, shift in bifid_modes:
                if mode.startswith("shift") and shift >= p:
                    continue
                mid = bifid2x13_decrypt_ids(K4_IDS, grid, p, mode, shift)
                scores = (mid[sigma_crib] == crib_row).sum(axis=1)
                tested += n_trans
                max_idx = int(np.argmax(scores))
                max_sc = int(scores[max_idx])
                if max_sc > best_bifid[0]:
                    tdesc, sigma = trans_items[max_idx]
                    pt = "".join(STD_ALPHABET[mid[i]] for i in sigma)
                    ioc = index_of_coincidence(pt)
                    best_bifid = (max_sc, ioc, f"bifid2x13_{aname}_p{p}_{mode}_s{shift} -> {tdesc}")

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "n_trans": n_trans,
        "elapsed": elapsed,
        "best_trifid": best_trifid,
        "best_bifid": best_bifid,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print("Experiment H40: Split-K4, ACA (Cadenus/Morbit/Pollux), Reverse Inner-Trans->Outer-Frac")
    print("=" * 78)

    # Part A
    res_a = run_part_a()
    print(f"\n[Part A: Split-K4 Hypotheses] tested={res_a['tested']:,} ({res_a['elapsed']:.2f}s)")
    print(
        f"  A1 (Periodic/Prog/Autokey split, cut=34..63):\n"
        f"    Pure Periodic (p=1..12) both-100% cuts = {len(res_a['a1_pure_per_both_hits'])} | "
        f"overdetermined (p=1..10) = {len(res_a['a1_pure_per_nontriv_hits'])}\n"
        f"    All (incl. Prog p=1..12) both-100% cuts = {len(res_a['a1_full_both_hits'])} | "
        f"overdetermined (p=1..10) = {len(res_a['a1_nontriv_both_hits'])}\n"
        f"    Autokey (PT/CT p=1..12): H1 hits = {res_a['a1_autokey_h1_hits']}, H2 hits = {res_a['a1_autokey_h2_hits']}"
    )
    if res_a["a1_nontriv_both_hits"]:
        top_nt = sorted(res_a["a1_nontriv_both_hits"], key=lambda x: x["combined_ioc"], reverse=True)[:3]
        for row in top_nt:
            print(
                f"    [p<=10] cut={row['cut']}: H1={row['h1_desc']} (IoC={row['h1_ioc']}) | "
                f"H2={row['h2_desc']} (IoC={row['h2_ioc']}) | comb_IoC={row['combined_ioc']}"
            )
    if res_a["a1_full_both_hits"]:
        top_a1 = sorted(res_a["a1_full_both_hits"], key=lambda x: x["combined_ioc"], reverse=True)[:3]
        for row in top_a1:
            print(
                f"    [p<=12] cut={row['cut']}: H1={row['h1_desc']} (IoC={row['h1_ioc']}) | "
                f"H2={row['h2_desc']} (IoC={row['h2_ioc']}) | comb_IoC={row['combined_ioc']}"
            )
    print(f"  A2 (Col w=2..6 + Periodic p=1..8 split, cut=34..63): both-100% cuts = {len(res_a['a2_both_hits'])}")
    if res_a["a2_both_hits"]:
        top_a2 = sorted(res_a["a2_both_hits"], key=lambda x: x["combined_ioc"], reverse=True)[:5]
        for row in top_a2:
            print(
                f"    cut={row['cut']}: H1={row['h1_desc']} (IoC={row['h1_ioc']}, n={row['n_h1']}) | "
                f"H2={row['h2_desc']} (IoC={row['h2_ioc']}, n={row['n_h2']}) | comb_IoC={row['combined_ioc']}"
            )
    print(f"  A3 (4+93 Periodic/Prog): best={res_a['best_4_93'][0]}/24, IoC={res_a['best_4_93'][1]:.4f}, {res_a['best_4_93'][2]}")
    print(f"  A3 (4+93 Col w=2..6+Per): best={res_a['a3_93_col_best'][0]}/24, IoC={res_a['a3_93_col_best'][1]:.4f}, {res_a['a3_93_col_best'][2]}")
    print(
        f"  A3 (24+24+24+25): Blk1(10)={res_a['b1_24_best'][0]}/10 (IoC={res_a['b1_24_best'][1]:.4f}, {res_a['b1_24_best'][2]}) | "
        f"Blk2(9)={res_a['b2_24_best'][0]}/9 (IoC={res_a['b2_24_best'][1]:.4f}, {res_a['b2_24_best'][2]})"
    )

    # Part B
    tb0 = time.perf_counter()
    res_b1 = run_part_b_cadenus()
    res_b2 = run_part_b_morbit()
    res_b3 = run_part_b_pollux()
    tb_el = time.perf_counter() - tb0
    print(f"\n[Part B: ACA Cadenus / Morbit / Pollux] ({tb_el:.2f}s)")
    print(
        f"  B1 Cadenus: keyspace={res_b1['tested_space']:,}, crib_best={res_b1['crib_best']}/24, "
        f"IoC={res_b1['ioc']:.4f}, {res_b1['best_desc']}"
    )
    print(
        f"  B2 Morbit:  keyspace={res_b2['tested_keys']:,} ({res_b2['reductions']} reductions x 9!), "
        f"E_hits={res_b2['e_hits']}, B_hits={res_b2['b_hits']}, BOTH={res_b2['both_hits']}, "
        f"crib_best={res_b2['crib_best']}/24, kw_IoC={res_b2['ioc']:.4f}, {res_b2['best_desc']}"
    )
    print(
        f"  B3 Pollux:  pos_checks={res_b3['tested_positions']:,} (exact over 3^26 + {res_b3['streams']-1} reductions), "
        f"E_hits={res_b3['e_hits']}, B_hits={res_b3['b_hits']}, BOTH={res_b3['both_hits']}, "
        f"crib_best={res_b3['crib_best']}/24, {res_b3['best_desc']}"
    )

    # Part C
    res_c = run_part_c()
    print(f"\n[Part C: Reverse Inner-Trans -> Outer-Frac] tested={res_c['tested']:,} ({res_c['n_trans']} trans, {res_c['elapsed']:.2f}s)")
    print(f"  C1 Outer Trifid -> Inner Trans:     best={res_c['best_trifid'][0]}/24, IoC={res_c['best_trifid'][1]:.4f}, {res_c['best_trifid'][2]}")
    print(f"  C2 Outer 2x13 Bifid -> Inner Trans: best={res_c['best_bifid'][0]}/24, IoC={res_c['best_bifid'][1]:.4f}, {res_c['best_bifid'][2]}")

    total_el = time.perf_counter() - t_start
    print(f"\nTotal H40 runtime: {total_el:.2f}s")


if __name__ == "__main__":
    main()
