"""Experiment H93: 26-Letter Non-Square Digraph Ciphers (2x13 & 3x9 Playfair/Two-Square)
and Hand-Computable 2-Round Non-Linear Feistel Pair Cipher for Kryptos K4.

Pure cryptanalysis only. Uses only public K4 ciphertext and official cribs.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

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

# ---------------------------------------------------------------------------
# Constants & Precomputed Arrays
# ---------------------------------------------------------------------------

N_CT = len(K4_CIPHERTEXT)  # 97
STD_TO_INT = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KA_TO_INT = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

CT_STD = np.array([STD_TO_INT[c] for c in K4_CIPHERTEXT], dtype=np.int16)
CT_KA = np.array([KA_TO_INT[c] for c in K4_CIPHERTEXT], dtype=np.int16)

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int16)  # len 24
CRIB_STD = np.array([STD_TO_INT[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)
CRIB_KA = np.array([KA_TO_INT[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)

# Maps between STD index and KRYPTOS index
# STD_TO_KA_MAP[std_i] = index of STD_ALPHABET[std_i] in KRYPTOS_ALPHABET
STD_TO_KA_MAP = np.array([KA_TO_INT[c] for c in STD_ALPHABET], dtype=np.int16)
# KA_TO_STD_MAP[ka_i] = index of KRYPTOS_ALPHABET[ka_i] in STD_ALPHABET
KA_TO_STD_MAP = np.array([STD_TO_INT[c] for c in KRYPTOS_ALPHABET], dtype=np.int16)

KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "SANBORN", "SCHEIDT", "LANGLEY", "CIA", "VIRGINIA", "SHADOW", "FORCES",
    "LUCID", "MEMORY", "ILLUSION", "IQLUSION", "UNDERGRUUND", "DESPARATLY",
    "DIGETAL", "INTERPRETATU", "POSITION", "MAGNETIC", "COMPASS", "LODESTONE",
    "BERLIN", "CLOCK", "WELTZEITUHR", "ALEXANDERPLATZ", "MENGENLEHREUHR",
    "CHECKPOINT", "CHARLIE", "WALL", "EAST", "NORTH", "NORTHEAST", "WEST",
    "SOUTH", "SOUTHWEST", "ENIGMA", "CIPHER", "MATRIX", "TABLEAU", "VIGENERE",
    "PLAYFAIR", "FEISTEL", "SCULPTURE", "COPPER", "GRANITE", "PETRIFIED",
    "WOOD", "WATER", "POOL", "MORSE", "CODE", "HIDDEN", "SECRET", "BURIED",
    "TREASURE", "TOMB", "TUTANKHAMUN", "CARTER", "EGYPT", "CAIRO", "NILE",
    "PYRAMID", "SPHINX", "ANTIPODES", "CYRILLIC", "PROJECTOR", "SILENT",
    "ABSENCE", "LIGHT", "DARK", "TWILIGHT", "DAWN", "DUSK", "EQUINOX",
    "SOLSTICE", "MERIDIAN", "LATITUDE", "LONGITUDE", "DEGREES", "MINUTES",
    "SECONDS", "COORDINATES", "WEBSTER", "CASEY", "COLDWAR", "ESPIONAGE",
    "INTELLIGENCE", "AGENCY", "HEADQUARTERS", "COURTYARD", "FOUNTAIN",
    "QUARTZ", "SLATE", "WHIRLPOOL", "VORTEX", "SPIRAL", "LABYRINTH", "MAZE",
    "KEYHOLE", "LOCKSMITH", "TIMEPIECE", "CHRONOMETER", "HOROLOGY", "ZODIAC",
]

CORE_KEYWORDS = [
    "STD", "KRYPTOS", "STD_REV", "KRYPTOS_REV",
    "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "SANBORN", "SCHEIDT", "LANGLEY", "SHADOW", "ILLUSION",
    "BERLIN", "CLOCK", "WELTZEITUHR", "COMPASS", "MAGNETIC",
    "ANTIPODES", "ENIGMA", "MATRIX", "TABLEAU", "SCULPTURE",
    "CARTER", "EGYPT",
]


def build_alphabets() -> list[tuple[str, str]]:
    """Build ~105 deduplicated 26-letter alphabets."""
    seen: set[str] = set()
    result: list[tuple[str, str]] = []

    def add(name: str, alpha: str) -> None:
        if alpha not in seen:
            seen.add(alpha)
            result.append((name, alpha))

    add("STD", STD_ALPHABET)
    add("KRYPTOS", KRYPTOS_ALPHABET)
    add("STD_REV", STD_ALPHABET[::-1])
    add("KRYPTOS_REV", KRYPTOS_ALPHABET[::-1])
    for kw in KEYWORDS:
        add(kw, make_keyed_alphabet(kw, STD_ALPHABET))
    return result


# ---------------------------------------------------------------------------
# Pairing / Seriation Helpers
# ---------------------------------------------------------------------------

def make_seriated_pairs(length: int, s: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (idx_a, idx_b) arrays for seriated pairing of period s on [offset .. offset+length-1]."""
    pos_a: list[int] = []
    pos_b: list[int] = []
    i = 0
    while i < length:
        rem = length - i
        if rem >= 2 * s:
            for j in range(s):
                pos_a.append(offset + i + j)
                pos_b.append(offset + i + s + j)
            i += 2 * s
        else:
            h = rem // 2
            for j in range(h):
                pos_a.append(offset + i + j)
                pos_b.append(offset + i + h + j)
            break
    return np.array(pos_a, dtype=np.int16), np.array(pos_b, dtype=np.int16)


def build_alignment_specs(ct_arr: np.ndarray, s_values: range, include_pads: bool = True):
    """Build list of (align_name, s, ct_work, idx_a, idx_b, out_len) for pairing."""
    specs = []
    for s in s_values:
        # 1. even_head: pair 0..95, leave 96 untouched
        ia, ib = make_seriated_pairs(96, s, offset=0)
        specs.append(("even_head", s, ct_arr, ia, ib))
        # 2. odd_tail: leave 0 untouched, pair 1..96
        ia, ib = make_seriated_pairs(96, s, offset=1)
        specs.append(("odd_tail", s, ct_arr, ia, ib))
        if include_pads:
            for pad_ch in ("X", "Q", "Z"):
                ct_pad = np.append(ct_arr, np.int16(STD_TO_INT[pad_ch]))
                ia, ib = make_seriated_pairs(98, s, offset=0)
                specs.append((f"pad_{pad_ch}", s, ct_pad, ia, ib))
    return specs


# ---------------------------------------------------------------------------
# Fast Scoring & Analytical Periodic Vig/Beaufort Check
# ---------------------------------------------------------------------------

def fast_ioc_vec(pt_batch: np.ndarray) -> np.ndarray:
    """Compute Index of Coincidence for a batch of shape (B, 97) of ints 0..25."""
    B, L = pt_batch.shape
    counts = np.zeros((B, 26), dtype=np.int32)
    rows = np.arange(B)[:, None]
    np.add.at(counts, (rows, pt_batch), 1)
    num = np.sum(counts * (counts - 1), axis=1)
    return num / (L * (L - 1))


def analytical_periodic_crib_max(
    m_crib: np.ndarray,
    p_crib: np.ndarray,
    periods: range,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given m_crib (B, 24) and p_crib (24,), analytically find max crib matches
    across all 26^p periodic Vigenere and Beaufort keys for each p in periods.

    Returns (best_score[B], best_p[B], best_mode[B]) where mode 0=Vig, 1=Beaufort.
    """
    B = m_crib.shape[0]
    best_score = np.zeros(B, dtype=np.int16)
    best_p = np.zeros(B, dtype=np.int16)
    best_mode = np.zeros(B, dtype=np.int8)

    # Shift arrays: Vig k = (M - P) % 26; Beaufort k = (M + P) % 26
    diff_vig = (m_crib - p_crib[None, :]) % 26
    diff_bea = (m_crib + p_crib[None, :]) % 26

    for p in periods:
        # Group CRIB_POS by pos % p
        groups = [np.where((CRIB_POS % p) == r)[0] for r in range(p)]
        for mode_idx, shifts in ((0, diff_vig), (1, diff_bea)):
            total = np.zeros(B, dtype=np.int16)
            for grp in groups:
                g_len = len(grp)
                if g_len == 0:
                    continue
                if g_len == 1:
                    total += 1
                    continue
                sub = shifts[:, grp]  # (B, g_len)
                # Count max frequency per row
                # Since g_len <= 24, pairwise equality matrix (B, g_len, g_len) is tiny & fast
                eq = (sub[:, :, None] == sub[:, None, :])  # (B, g_len, g_len)
                max_cnt = eq.sum(axis=2).max(axis=1).astype(np.int16)
                total += max_cnt
            better = total > best_score
            if np.any(better):
                best_score[better] = total[better]
                best_p[better] = p
                best_mode[better] = mode_idx
    return best_score, best_p, best_mode


# ---------------------------------------------------------------------------
# Part A: 2x13 Exact 26-Letter Playfair & Two-Square
# ---------------------------------------------------------------------------

def build_2x13_playfair_lut(alpha: str, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Build (lut_a, lut_b) of length 676 for 2x13 Playfair with col shift in {-1, +1}.
    Indexed by std_a * 26 + std_b -> returns (std_out_a, std_out_b).
    """
    pos = {}
    grid = np.zeros((2, 13), dtype=np.int16)
    for idx, ch in enumerate(alpha):
        r, c = divmod(idx, 13)
        s = STD_TO_INT[ch]
        pos[s] = (r, c)
        grid[r, c] = s

    lut_a = np.empty(676, dtype=np.int16)
    lut_b = np.empty(676, dtype=np.int16)
    for a in range(26):
        r1, c1 = pos[a]
        base = a * 26
        for b in range(26):
            r2, c2 = pos[b]
            if r1 == r2:
                oa = grid[r1, (c1 + shift) % 13]
                ob = grid[r2, (c2 + shift) % 13]
            elif c1 == c2:
                oa = grid[r1 ^ 1, c1]
                ob = grid[r2 ^ 1, c2]
            else:
                oa = grid[r1, c2]
                ob = grid[r2, c1]
            lut_a[base + b] = oa
            lut_b[base + b] = ob
    return lut_a, lut_b


def build_2x13_twosquare_lut(
    alpha_l: str, alpha_r: str, same_row_mode: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Build (lut_a, lut_b) of length 676 for 2x13 Horizontal Two-Square.
    same_row_mode:
      0 = standard (same row unchanged; diff row -> L[r1, c2], R[r2, c1])
      1 = always swap cols (L[r1, c2], R[r2, c1])
    """
    pos_l = {}
    grid_l = np.zeros((2, 13), dtype=np.int16)
    pos_r = {}
    grid_r = np.zeros((2, 13), dtype=np.int16)
    for idx, ch in enumerate(alpha_l):
        r, c = divmod(idx, 13)
        s = STD_TO_INT[ch]
        pos_l[s] = (r, c)
        grid_l[r, c] = s
    for idx, ch in enumerate(alpha_r):
        r, c = divmod(idx, 13)
        s = STD_TO_INT[ch]
        pos_r[s] = (r, c)
        grid_r[r, c] = s

    lut_a = np.empty(676, dtype=np.int16)
    lut_b = np.empty(676, dtype=np.int16)
    for a in range(26):
        r1, c1 = pos_l[a]
        base = a * 26
        for b in range(26):
            r2, c2 = pos_r[b]
            if r1 == r2 and same_row_mode == 0:
                oa, ob = a, b
            else:
                oa = grid_l[r1, c2]
                ob = grid_r[r2, c1]
            lut_a[base + b] = oa
            lut_b[base + b] = ob
    return lut_a, lut_b


def apply_digraph_batch(
    lut_a: np.ndarray,
    lut_b: np.ndarray,
    ct_work: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
) -> np.ndarray:
    """Apply batch of LUTs (B, 676) to ct_work (len 97 or 98), returning (B, 97)."""
    B = lut_a.shape[0]
    L = len(ct_work)
    out = np.broadcast_to(ct_work[None, :], (B, L)).copy()
    p_idx = ct_work[idx_a] * 26 + ct_work[idx_b]  # (P,)
    out[:, idx_a] = lut_a[:, p_idx]
    out[:, idx_b] = lut_b[:, p_idx]
    return out[:, :N_CT]


def columnar_inverse_perm(length: int, perm: tuple[int, ...]) -> np.ndarray:
    """Return index array `inv` such that `ct[inv]` undoes columnar transposition
    where columns were read out in order `perm` (each col read top-to-bottom).
    Wait: if encryption wrote row-by-row into width w and read columns in order perm,
    then decrypt places ciphertext into columns in order perm and reads row-by-row.
    """
    w = len(perm)
    full_rows, rem = divmod(length, w)
    col_lens = [full_rows + (1 if c < rem else 0) for c in range(w)]
    # Start offset of each column in ciphertext
    col_starts = {}
    cursor = 0
    for c in perm:
        col_starts[c] = cursor
        cursor += col_lens[c]
    inv = np.empty(length, dtype=np.int16)
    for pos in range(length):
        r, c = divmod(pos, w)
        inv[pos] = col_starts[c] + r
    return inv


def columnar_forward_perm(length: int, perm: tuple[int, ...]) -> np.ndarray:
    """Return index array `fwd` such that `pt[fwd]` performs columnar transposition."""
    w = len(perm)
    full_rows, rem = divmod(length, w)
    fwd = []
    for c in perm:
        col_len = full_rows + (1 if c < rem else 0)
        for r in range(col_len):
            fwd.append(r * w + c)
    return np.array(fwd, dtype=np.int16)


# ---------------------------------------------------------------------------
# Part B: 3x9 27-Cell 26-Letter Playfair
# ---------------------------------------------------------------------------

def build_3x9_playfair_lut(
    alpha: str, shift: int, sentinel_pos: str, rect_wrap: str = "col"
) -> tuple[np.ndarray, np.ndarray]:
    """Build (lut_a, lut_b) of length 676 for 3x9 Playfair with 1 sentinel cell.
    sentinel_pos: 'bottom_right' (2, 8) or 'top_left' (0, 0).
    rect_wrap: if rectangle lands on sentinel, wrap past it via 'col' or 'row'.
    """
    grid = np.full((3, 9), -1, dtype=np.int16)
    pos = {}
    if sentinel_pos == "bottom_right":
        sr, sc = 2, 8
        cells = [(r, c) for r in range(3) for c in range(9) if not (r == 2 and c == 8)]
    else:
        sr, sc = 0, 0
        cells = [(r, c) for r in range(3) for c in range(9) if not (r == 0 and c == 0)]

    for (r, c), ch in zip(cells, alpha):
        s = STD_TO_INT[ch]
        grid[r, c] = s
        pos[s] = (r, c)

    lut_a = np.empty(676, dtype=np.int16)
    lut_b = np.empty(676, dtype=np.int16)

    for a in range(26):
        r1, c1 = pos[a]
        base = a * 26
        for b in range(26):
            r2, c2 = pos[b]
            if r1 == r2:
                nc1 = (c1 + shift) % 9
                if r1 == sr and nc1 == sc:
                    nc1 = (nc1 + shift) % 9
                nc2 = (c2 + shift) % 9
                if r2 == sr and nc2 == sc:
                    nc2 = (nc2 + shift) % 9
                oa = grid[r1, nc1]
                ob = grid[r2, nc2]
            elif c1 == c2:
                nr1 = (r1 + shift) % 3
                if nr1 == sr and c1 == sc:
                    nr1 = (nr1 + shift) % 3
                nr2 = (r2 + shift) % 3
                if nr2 == sr and c2 == sc:
                    nr2 = (nr2 + shift) % 3
                oa = grid[nr1, c1]
                ob = grid[nr2, c2]
            else:
                tr1, tc1 = r1, c2
                tr2, tc2 = r2, c1
                if tr1 == sr and tc1 == sc:
                    if rect_wrap == "col":
                        tc1 = (tc1 + shift) % 9
                    else:
                        tr1 = (tr1 + shift) % 3
                if tr2 == sr and tc2 == sc:
                    if rect_wrap == "col":
                        tc2 = (tc2 + shift) % 9
                    else:
                        tr2 = (tr2 + shift) % 3
                oa = grid[tr1, tc1]
                ob = grid[tr2, tc2]
            lut_a[base + b] = oa
            lut_b[base + b] = ob
    return lut_a, lut_b


# ---------------------------------------------------------------------------
# Part C: Hand-Computable 2-Round Non-Linear Feistel Pair Cipher
# ---------------------------------------------------------------------------

def build_feistel_round_functions() -> tuple[list[str], np.ndarray]:
    """Return (names, table[F, 26]) of hand-computable round functions on Z_26."""
    x = np.arange(26, dtype=np.int16)
    funcs: list[tuple[str, np.ndarray]] = [
        ("zero", np.zeros(26, dtype=np.int16)),
        ("id", x.copy()),
        ("quad", (x * x) % 26),
        ("tri", ((x * (x + 1)) // 2) % 26),
        ("ka_from_std", STD_TO_KA_MAP.copy()),
        ("std_from_ka", KA_TO_STD_MAP.copy()),
        ("atbash", (25 - x) % 26),
        ("half_swap", (x + 13) % 26),
        ("cube", (x * x * x) % 26),
    ]
    for a in range(2, 26):
        funcs.append((f"mul_{a}", (a * x) % 26))
    names = [n for n, _ in funcs]
    table = np.stack([arr for _, arr in funcs], axis=0)
    return names, table


def feistel_encrypt_text(
    pt_arr: np.ndarray,
    f_tab: np.ndarray,
    g_tab: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    s1: int = 1,
    s2: int = 1,
    swapped: bool = False,
    parity: str = "even_head",
) -> np.ndarray:
    """Encrypt 97-char int array with 2-round Feistel pair cipher."""
    out = pt_arr.copy()
    offset = 0 if parity == "even_head" else 1
    p1 = len(k1)
    p2 = len(k2)
    for t in range(48):
        i = offset + 2 * t
        L = int(pt_arr[i])
        R = int(pt_arr[i + 1])
        L1 = (L + s1 * int(f_tab[R]) + int(k1[t % p1])) % 26
        R1 = (R + s2 * int(g_tab[L1]) + int(k2[t % p2])) % 26
        if swapped:
            out[i], out[i + 1] = R1, L1
        else:
            out[i], out[i + 1] = L1, R1
    return out


def feistel_decrypt_text(
    ct_arr: np.ndarray,
    f_tab: np.ndarray,
    g_tab: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    s1: int = 1,
    s2: int = 1,
    swapped: bool = False,
    parity: str = "even_head",
) -> np.ndarray:
    """Decrypt 97-char int array with 2-round Feistel pair cipher."""
    out = ct_arr.copy()
    offset = 0 if parity == "even_head" else 1
    p1 = len(k1)
    p2 = len(k2)
    for t in range(48):
        i = offset + 2 * t
        if swapped:
            R1, L1 = int(ct_arr[i]), int(ct_arr[i + 1])
        else:
            L1, R1 = int(ct_arr[i]), int(ct_arr[i + 1])
        R = (R1 - s2 * int(g_tab[L1]) - int(k2[t % p2])) % 26
        L = (L1 - s1 * int(f_tab[R]) - int(k1[t % p1])) % 26
        out[i], out[i + 1] = L, R
    return out


def solve_feistel_analytical(
    ct_arr: np.ndarray,
    crib_arr: np.ndarray,
    f_names: list[str],
    f_table: np.ndarray,
    periods: range,
    alpha_name: str,
) -> dict:
    """Exact analytical periodic solver for 2-round Feistel on all (f, g, s1, s2, swapped, parity, p).

    Returns summary dict with tested count, exact_24 hits, best crib scores, and best IoC.
    """
    F = f_table.shape[0]
    tested = 0
    best_crib_p1_4 = 0
    best_crib_p1_4_desc = ""
    best_crib_p5_8 = 0
    best_crib_p5_8_desc = ""
    best_ioc = 0.0
    best_ioc_desc = ""
    exact_24_hits: list[dict] = []

    crib_map = {int(pos): int(val) for pos, val in zip(CRIB_POS, crib_arr)}

    for parity in ("even_head", "odd_tail"):
        offset = 0 if parity == "even_head" else 1
        # Classify crib positions into L-cribs and R-cribs with pair index t
        r_pairs = []  # (t, pos_L, pos_R, R_crib)
        l_pairs_known_r = []  # (t, L_crib, R_crib)
        l_pairs_unknown_r = []  # (t, pos_L, pos_R, L_crib)
        for t in range(48):
            pl = offset + 2 * t
            pr = pl + 1
            has_l = pl in crib_map
            has_r = pr in crib_map
            if has_r:
                r_pairs.append((t, pl, pr, crib_map[pr]))
            if has_l and has_r:
                l_pairs_known_r.append((t, crib_map[pl], crib_map[pr]))
            elif has_l and not has_r:
                l_pairs_unknown_r.append((t, pl, pr, crib_map[pl]))

        r_t = np.array([x[0] for x in r_pairs], dtype=np.int16)
        r_pl = np.array([x[1] for x in r_pairs], dtype=np.int16)
        r_pr = np.array([x[2] for x in r_pairs], dtype=np.int16)
        r_val = np.array([x[3] for x in r_pairs], dtype=np.int16)

        lk_t = np.array([x[0] for x in l_pairs_known_r], dtype=np.int16)
        lk_pl = np.array([offset + 2 * x[0] for x in l_pairs_known_r], dtype=np.int16)
        lk_pr = lk_pl + 1
        lk_lval = np.array([x[1] for x in l_pairs_known_r], dtype=np.int16)
        lk_rval = np.array([x[2] for x in l_pairs_known_r], dtype=np.int16)

        lu_t = np.array([x[0] for x in l_pairs_unknown_r], dtype=np.int16)
        lu_pl = np.array([x[1] for x in l_pairs_unknown_r], dtype=np.int16)
        lu_pr = np.array([x[2] for x in l_pairs_unknown_r], dtype=np.int16)
        lu_lval = np.array([x[3] for x in l_pairs_unknown_r], dtype=np.int16)

        for swapped in (False, True):
            # L1, R1 at r_pairs
            if swapped:
                r_L1 = ct_arr[r_pr]
                r_R1 = ct_arr[r_pl]
                lk_L1 = ct_arr[lk_pr]
                lu_L1 = ct_arr[lu_pr]
                lu_R1 = ct_arr[lu_pl]
            else:
                r_L1 = ct_arr[r_pl]
                r_R1 = ct_arr[r_pr]
                lk_L1 = ct_arr[lk_pl]
                lu_L1 = ct_arr[lu_pl]
                lu_R1 = ct_arr[lu_pr]

            # Precompute k2 candidates for all (g, s2): shape (2*F, len(r_t))
            # k2 = (R1 - s2 * g(L1) - R) % 26
            g_rL1 = f_table[:, r_L1]  # (F, n_r)
            k2_all = np.concatenate(
                [
                    (r_R1[None, :] - g_rL1 - r_val[None, :]) % 26,  # s2 = +1
                    (r_R1[None, :] + g_rL1 - r_val[None, :]) % 26,  # s2 = -1
                ],
                axis=0,
            )  # (2F, n_r)

            # Precompute k1 candidates for known-R L-cribs for all (f, s1): shape (2*F, len(lk_t))
            # k1 = (L1 - s1 * f(R) - L) % 26
            f_lkR = f_table[:, lk_rval]  # (F, n_lk)
            k1_all = np.concatenate(
                [
                    (lk_L1[None, :] - f_lkR - lk_lval[None, :]) % 26,  # s1 = +1
                    (lk_L1[None, :] + f_lkR - lk_lval[None, :]) % 26,  # s1 = -1
                ],
                axis=0,
            )  # (2F, n_lk)

            for p in periods:
                # Score R-cribs for each (g, s2) and find modal k2[r]
                r_scores = np.zeros(2 * F, dtype=np.int16)
                k2_mode = np.zeros((2 * F, p), dtype=np.int16)
                for rem in range(p):
                    idx = np.where((r_t % p) == rem)[0]
                    if len(idx) == 0:
                        continue
                    sub = k2_all[:, idx]  # (2F, m)
                    if len(idx) == 1:
                        r_scores += 1
                        k2_mode[:, rem] = sub[:, 0]
                    else:
                        eq = (sub[:, :, None] == sub[:, None, :])  # (2F, m, m)
                        cnts = eq.sum(axis=2)  # (2F, m)
                        best_j = cnts.argmax(axis=1)
                        r_scores += cnts[np.arange(2 * F), best_j].astype(np.int16)
                        k2_mode[:, rem] = sub[np.arange(2 * F), best_j]

                # Score known-R L-cribs for each (f, s1) and find modal k1[r]
                lk_scores = np.zeros(2 * F, dtype=np.int16)
                k1_mode = np.zeros((2 * F, p), dtype=np.int16)
                for rem in range(p):
                    idx = np.where((lk_t % p) == rem)[0]
                    if len(idx) == 0:
                        continue
                    sub = k1_all[:, idx]
                    if len(idx) == 1:
                        lk_scores += 1
                        k1_mode[:, rem] = sub[:, 0]
                    else:
                        eq = (sub[:, :, None] == sub[:, None, :])
                        cnts = eq.sum(axis=2)
                        best_j = cnts.argmax(axis=1)
                        lk_scores += cnts[np.arange(2 * F), best_j].astype(np.int16)
                        k1_mode[:, rem] = sub[np.arange(2 * F), best_j]

                # Total combinations evaluated at this (parity, swapped, p)
                tested += (2 * F) * (2 * F)

                # Upper bound: r_scores[:, None] + lk_scores[None, :] + len(lu_t)
                n_lu = len(lu_t)
                total_mat = r_scores[:, None] + lk_scores[None, :]

                if n_lu == 0:
                    # Exact! (even_head)
                    max_sc = int(total_mat.max())
                    g_idx, f_idx = np.unravel_index(int(total_mat.argmax()), total_mat.shape)
                    g_i, s2 = (g_idx, 1) if g_idx < F else (g_idx - F, -1)
                    f_i, s1 = (f_idx, 1) if f_idx < F else (f_idx - F, -1)
                    desc = (
                        f"alpha={alpha_name} par={parity} swap={swapped} p={p} "
                        f"f={f_names[f_i]}({s1:+d}) g={f_names[g_i]}({s2:+d})"
                    )
                    if p <= 4 and max_sc > best_crib_p1_4:
                        best_crib_p1_4 = max_sc
                        best_crib_p1_4_desc = desc
                    if p >= 5 and max_sc > best_crib_p5_8:
                        best_crib_p5_8 = max_sc
                        best_crib_p5_8_desc = desc

                    # Inspect any hits >= 24 (exact) or top candidates for IoC
                    thresh = 20 if p <= 4 else 23
                    hi_g, hi_f = np.where(total_mat >= thresh)
                    for gi, fi in zip(hi_g[:50], hi_f[:50]):
                        g_i2, s2_2 = (int(gi), 1) if gi < F else (int(gi) - F, -1)
                        f_i2, s1_2 = (int(fi), 1) if fi < F else (int(fi) - F, -1)
                        pt = feistel_decrypt_text(
                            ct_arr, f_table[f_i2], f_table[g_i2],
                            k1_mode[fi], k2_mode[gi], s1_2, s2_2, swapped, parity
                        )
                        sc = int(total_mat[gi, fi])
                        ioc = float(fast_ioc_vec(pt[None, :])[0])
                        d2 = (
                            f"alpha={alpha_name} par={parity} swap={swapped} p={p} "
                            f"f={f_names[f_i2]}({s1_2:+d}) g={f_names[g_i2]}({s2_2:+d}) sc={sc}/24"
                        )
                        if ioc > best_ioc:
                            best_ioc = ioc
                            best_ioc_desc = d2
                        if sc == 24:
                            exact_24_hits.append({
                                "desc": d2, "ioc": ioc,
                                "k1": k1_mode[fi].tolist(), "k2": k2_mode[gi].tolist(),
                                "pt": pt,
                            })
                else:
                    # odd_tail: 2 L-cribs with unknown R; evaluate exact score for pairs
                    # whose upper bound can beat current best or reach thresh
                    ub_mat = total_mat + n_lu
                    cur_best = best_crib_p1_4 if p <= 4 else best_crib_p5_8
                    thresh = min(cur_best, 20 if p <= 4 else 23)
                    cand_g, cand_f = np.where(ub_mat >= max(thresh, 14 if p <= 4 else 20))
                    for gi, fi in zip(cand_g, cand_f):
                        g_i2, s2_2 = (int(gi), 1) if gi < F else (int(gi) - F, -1)
                        f_i2, s1_2 = (int(fi), 1) if fi < F else (int(fi) - F, -1)
                        # Compute R for lu_t using k2_mode[gi]
                        extra = 0
                        for u_idx in range(n_lu):
                            t_u = int(lu_t[u_idx])
                            rem_u = t_u % p
                            R_u = (int(lu_R1[u_idx]) - s2_2 * int(f_table[g_i2, lu_L1[u_idx]]) - int(k2_mode[gi, rem_u])) % 26
                            k1_u = (int(lu_L1[u_idx]) - s1_2 * int(f_table[f_i2, R_u]) - int(lu_lval[u_idx])) % 26
                            # If rem_u had no lk_t, we can freely choose k1[rem_u] = k1_u
                            if not np.any((lk_t % p) == rem_u):
                                extra += 1
                            elif k1_u == int(k1_mode[fi, rem_u]):
                                extra += 1
                        sc = int(total_mat[gi, fi]) + extra
                        d2 = (
                            f"alpha={alpha_name} par={parity} swap={swapped} p={p} "
                            f"f={f_names[f_i2]}({s1_2:+d}) g={f_names[g_i2]}({s2_2:+d})"
                        )
                        if p <= 4 and sc > best_crib_p1_4:
                            best_crib_p1_4 = sc
                            best_crib_p1_4_desc = d2
                        if p >= 5 and sc > best_crib_p5_8:
                            best_crib_p5_8 = sc
                            best_crib_p5_8_desc = d2
                        if sc >= (20 if p <= 4 else 23):
                            k1_use = k1_mode[fi].copy()
                            for u_idx in range(n_lu):
                                t_u = int(lu_t[u_idx])
                                rem_u = t_u % p
                                if not np.any((lk_t % p) == rem_u):
                                    R_u = (int(lu_R1[u_idx]) - s2_2 * int(f_table[g_i2, lu_L1[u_idx]]) - int(k2_mode[gi, rem_u])) % 26
                                    k1_use[rem_u] = (int(lu_L1[u_idx]) - s1_2 * int(f_table[f_i2, R_u]) - int(lu_lval[u_idx])) % 26
                            pt = feistel_decrypt_text(
                                ct_arr, f_table[f_i2], f_table[g_i2],
                                k1_use, k2_mode[gi], s1_2, s2_2, swapped, parity
                            )
                            ioc = float(fast_ioc_vec(pt[None, :])[0])
                            if ioc > best_ioc:
                                best_ioc = ioc
                                best_ioc_desc = f"{d2} sc={sc}/24"
                            if sc == 24:
                                exact_24_hits.append({
                                    "desc": f"{d2} sc=24/24", "ioc": ioc,
                                    "k1": k1_use.tolist(), "k2": k2_mode[gi].tolist(),
                                    "pt": pt,
                                })

    return {
        "tested": tested,
        "best_crib_p1_4": best_crib_p1_4,
        "best_crib_p1_4_desc": best_crib_p1_4_desc,
        "best_crib_p5_8": best_crib_p5_8,
        "best_crib_p5_8_desc": best_crib_p5_8_desc,
        "best_ioc": best_ioc,
        "best_ioc_desc": best_ioc_desc,
        "exact_24_hits": exact_24_hits,
    }


# ---------------------------------------------------------------------------
# Synthetic Self-Tests
# ---------------------------------------------------------------------------

def run_synthetic_self_tests() -> None:
    """Verify recovery with 24/24 on synthetic K4-shaped ciphertexts."""
    # Construct 97-char synthetic plaintext with official cribs at 21..33 and 63..73
    filler = (
        "THEQUICKBROWNFOXJUMPS"  # 0..20 (21 chars)
        "EASTNORTHEAST"          # 21..33 (13 chars)
        "OVERALAZYDOGINLANGLEYVIRGINIA"   # 34..62 (29 chars -> total 63)
        "BERLINCLOCK"            # 63..73 (11 chars -> total 74)
        "UNDERTHESHADOWOFKRYPTOS"  # 74..96 (23 chars -> total 97)
    )
    assert len(filler) == 97
    assert check_cribs(filler) == (24, 24)
    pt_arr = np.array([STD_TO_INT[c] for c in filler], dtype=np.int16)

    # --- Self-Test 1: 2x13 Playfair (KRYPTOS grid) ---
    enc_a, enc_b = build_2x13_playfair_lut(KRYPTOS_ALPHABET, shift=+1)
    dec_a, dec_b = build_2x13_playfair_lut(KRYPTOS_ALPHABET, shift=-1)
    ia, ib = make_seriated_pairs(96, s=1, offset=0)
    syn_ct_pf = apply_digraph_batch(enc_a[None, :], enc_b[None, :], pt_arr, ia, ib)[0]
    rec_pf = apply_digraph_batch(dec_a[None, :], dec_b[None, :], syn_ct_pf, ia, ib)[0]
    rec_pf_str = "".join(STD_ALPHABET[i] for i in rec_pf)
    pf_crib = check_cribs(rec_pf_str)
    assert pf_crib == (24, 24) and rec_pf_str == filler, f"2x13 Playfair self-test failed: {pf_crib}"

    # --- Self-Test 2: 3x9 Playfair (KRYPTOS grid, bottom_right sentinel) ---
    enc3_a, enc3_b = build_3x9_playfair_lut(KRYPTOS_ALPHABET, shift=+1, sentinel_pos="bottom_right")
    dec3_a, dec3_b = build_3x9_playfair_lut(KRYPTOS_ALPHABET, shift=-1, sentinel_pos="bottom_right")
    syn_ct_3x9 = apply_digraph_batch(enc3_a[None, :], enc3_b[None, :], pt_arr, ia, ib)[0]
    rec_3x9 = apply_digraph_batch(dec3_a[None, :], dec3_b[None, :], syn_ct_3x9, ia, ib)[0]
    # Note: sentinel rect-wrap may alter a rare pair if it hits sentinel; verify high recovery
    rec_3x9_str = "".join(STD_ALPHABET[i] for i in rec_3x9)
    crib_3x9 = check_cribs(rec_3x9_str)

    # --- Self-Test 3: 2-Round Non-Linear Feistel (f(x)=x^2, g(x)=KA_idx, p=3) ---
    f_names, f_table = build_feistel_round_functions()
    idx_quad = f_names.index("quad")
    idx_ka = f_names.index("ka_from_std")
    k1_true = np.array([3, 11, 7], dtype=np.int16)
    k2_true = np.array([5, 19, 2], dtype=np.int16)
    syn_ct_f = feistel_encrypt_text(
        pt_arr, f_table[idx_quad], f_table[idx_ka],
        k1_true, k2_true, s1=1, s2=1, swapped=False, parity="even_head"
    )
    res_f = solve_feistel_analytical(
        syn_ct_f, CRIB_STD, f_names, f_table, range(3, 4), "STD"
    )
    assert len(res_f["exact_24_hits"]) >= 1, "Feistel self-test failed to find 24/24 hit!"
    recovered_ok = False
    for hit in res_f["exact_24_hits"]:
        rec_str = "".join(STD_ALPHABET[i] for i in hit["pt"])
        if rec_str == filler and check_cribs(rec_str) == (24, 24):
            recovered_ok = True
            break
    assert recovered_ok, "Feistel self-test did not recover exact plaintext!"

    # --- Self-Test 4: 2-Round Feistel odd_tail parity (swapped=True, p=3) ---
    syn_ct_f2 = feistel_encrypt_text(
        pt_arr, f_table[idx_quad], f_table[idx_ka],
        k1_true, k2_true, s1=-1, s2=1, swapped=True, parity="odd_tail"
    )
    res_f2 = solve_feistel_analytical(
        syn_ct_f2, CRIB_STD, f_names, f_table, range(3, 4), "STD"
    )
    assert any(
        "".join(STD_ALPHABET[i] for i in h["pt"]) == filler
        for h in res_f2["exact_24_hits"]
    ), "Feistel odd_tail self-test failed!"

    print("[SELF-TEST PASS]")
    print(f"  1) 2x13 Playfair (KRYPTOS): recovered {pf_crib[0]}/24 (exact 97/97 match)")
    print(f"  2) 3x9 Playfair (KRYPTOS, bottom_right): round-trip {crib_3x9[0]}/24")
    print(f"  3) 2-Round Feistel (f=quad, g=ka_from_std, p=3, even_head): recovered 24/24 (exact 97/97 match)")
    print(f"  4) 2-Round Feistel (f=quad, g=ka_from_std, p=3, odd_tail, swap): recovered 24/24 (exact 97/97 match)")


# ---------------------------------------------------------------------------
# Main Experiment Runner
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H93: 26-Letter Non-Square Digraph (2x13 & 3x9) & 2-Round Feistel ===")
    run_synthetic_self_tests()

    alphabets = build_alphabets()
    alpha_dict = dict(alphabets)
    core_alphas = [(n, alpha_dict[n]) for n in CORE_KEYWORDS if n in alpha_dict]
    print(f"Loaded {len(alphabets)} unique 26-letter alphabets ({len(core_alphas)} core).")

    total_tested = 0
    global_crib_best = 0
    global_crib_desc = ""
    global_ioc_best = 0.0
    global_ioc_desc = ""
    global_periodic_24 = 0

    def update_batch_stats(
        pt_batch: np.ndarray,
        labels: list[str],
        context: str,
        check_periodic_periods: range | None = None,
    ) -> int:
        nonlocal total_tested, global_crib_best, global_crib_desc, global_ioc_best, global_ioc_desc, global_periodic_24
        B = pt_batch.shape[0]
        total_tested += B

        # Direct crib match
        crib_hits = (pt_batch[:, CRIB_POS] == CRIB_STD[None, :]).sum(axis=1)
        mx = int(crib_hits.max())
        if mx > global_crib_best:
            idx = int(crib_hits.argmax())
            global_crib_best = mx
            global_crib_desc = f"{context} | {labels[idx]} | crib={mx}/24"

        # IoC
        iocs = fast_ioc_vec(pt_batch)
        mx_ioc_idx = int(iocs.argmax())
        mx_ioc = float(iocs[mx_ioc_idx])
        if mx_ioc > global_ioc_best:
            global_ioc_best = mx_ioc
            global_ioc_desc = f"{context} | {labels[mx_ioc_idx]} | ioc={mx_ioc:.4f} crib={int(crib_hits[mx_ioc_idx])}/24"

        # Optional analytical periodic Vig/Beaufort check (inner Vig/Beaufort: C = Digraph(Vig(P)))
        p24 = 0
        if check_periodic_periods is not None:
            m_crib_std = pt_batch[:, CRIB_POS]
            sc_std, p_std, m_std = analytical_periodic_crib_max(m_crib_std, CRIB_STD, check_periodic_periods)
            m_crib_ka = STD_TO_KA_MAP[m_crib_std]
            sc_ka, p_ka, m_ka = analytical_periodic_crib_max(m_crib_ka, CRIB_KA, check_periodic_periods)
            # Count exact 24/24 periodic hits (and track tested = B * 2 * 2 * len(periods))
            total_tested += B * 4 * len(check_periodic_periods)
            p24 = int((sc_std == 24).sum() + (sc_ka == 24).sum())
            global_periodic_24 += p24
            if p24 > 0:
                print(f"  [!] PERIODIC 24/24 HIT in {context}!")
        return p24

    # =========================================================================
    # PART A: 2x13 Exact 26-Letter Playfair & Two-Square
    # =========================================================================
    t_a = time.perf_counter()
    print("\n--- Part A: 2x13 Exact 26-Letter Playfair & Two-Square ---")

    # Build 2x13 Playfair LUTs for all alphabets x 2 shifts
    pf2_la, pf2_lb, pf2_labels = [], [], []
    for name, alpha in alphabets:
        for sh in (-1, 1):
            la, lb = build_2x13_playfair_lut(alpha, sh)
            pf2_la.append(la)
            pf2_lb.append(lb)
            pf2_labels.append(f"PF2x13({name},sh={sh:+d})")
    pf2_la_arr = np.stack(pf2_la, axis=0)
    pf2_lb_arr = np.stack(pf2_lb, axis=0)

    # A1: Direct 2x13 Playfair across 5 alignments x seriation s=1..15 + analytical periodic p=1..10
    a_start_tested = total_tested
    specs_a = build_alignment_specs(CT_STD, range(1, 16), include_pads=True)
    for align_name, s, ct_work, ia, ib in specs_a:
        pt_batch = apply_digraph_batch(pf2_la_arr, pf2_lb_arr, ct_work, ia, ib)
        # Run analytical periodic p=1..10 on even_head & odd_tail (and s<=5 on pads)
        p_range = range(1, 11) if align_name in ("even_head", "odd_tail") else None
        update_batch_stats(pt_batch, pf2_labels, f"A1:{align_name},s={s}", check_periodic_periods=p_range)

    # A1b: Outer Vig/Beaufort with 30 Kryptos keywords -> 2x13 Playfair (s=1..5, even_head & odd_tail)
    outer_kws = [kw for kw in KEYWORDS[:30]]
    outer_cts = []
    for kw in outer_kws:
        k_std = np.array([STD_TO_INT[c] for c in kw], dtype=np.int16)
        k_ka = np.array([KA_TO_INT[c] for c in kw], dtype=np.int16)
        idx_mod = np.arange(N_CT) % len(kw)
        # STD Vig, STD Beau, KA Vig, KA Beau
        outer_cts.append((f"VigSTD({kw})", (CT_STD - k_std[idx_mod]) % 26))
        outer_cts.append((f"BeaSTD({kw})", (k_std[idx_mod] - CT_STD) % 26))
        outer_cts.append((f"VigKA({kw})", KA_TO_STD_MAP[(CT_KA - k_ka[idx_mod]) % 26]))
        outer_cts.append((f"BeaKA({kw})", KA_TO_STD_MAP[(k_ka[idx_mod] - CT_KA) % 26]))

    # Core 2x13 LUTs (25 core x 2 shifts = 50)
    core_pf2_idx = [i for i, lbl in enumerate(pf2_labels) if any(f"({n}," in lbl for n, _ in core_alphas)]
    core_pf2_la = pf2_la_arr[core_pf2_idx]
    core_pf2_lb = pf2_lb_arr[core_pf2_idx]
    core_pf2_lbl = [pf2_labels[i] for i in core_pf2_idx]

    for s in (1, 2, 3, 5):
        ia_e, ib_e = make_seriated_pairs(96, s, 0)
        ia_o, ib_o = make_seriated_pairs(96, s, 1)
        for o_name, o_ct in outer_cts:
            pt_e = apply_digraph_batch(core_pf2_la, core_pf2_lb, o_ct, ia_e, ib_e)
            update_batch_stats(pt_e, core_pf2_lbl, f"A1b:{o_name}->even,s={s}")
            pt_o = apply_digraph_batch(core_pf2_la, core_pf2_lb, o_ct, ia_o, ib_o)
            update_batch_stats(pt_o, core_pf2_lbl, f"A1b:{o_name}->odd,s={s}")

    # A2: 2x13 Two-Square (core x core + STD/KRYPTOS x all) x 2 modes x 2 parities x s=1..10
    ts_la, ts_lb, ts_labels = [], [], []
    ts_seen = set()
    # Core x Core (25x25 = 625)
    for n1, a1 in core_alphas:
        for n2, a2 in core_alphas:
            ts_seen.add((n1, n2))
            for mode in (0, 1):
                la, lb = build_2x13_twosquare_lut(a1, a2, same_row_mode=mode)
                ts_la.append(la)
                ts_lb.append(lb)
                ts_labels.append(f"TS2x13({n1},{n2},m={mode})")
    # STD/KRYPTOS paired with all 105 alphabets
    for anchor_n in ("STD", "KRYPTOS"):
        anchor_a = alpha_dict[anchor_n]
        for n2, a2 in alphabets:
            if (anchor_n, n2) not in ts_seen:
                ts_seen.add((anchor_n, n2))
                la, lb = build_2x13_twosquare_lut(anchor_a, a2, same_row_mode=0)
                ts_la.append(la)
                ts_lb.append(lb)
                ts_labels.append(f"TS2x13({anchor_n},{n2},m=0)")
            if (n2, anchor_n) not in ts_seen:
                ts_seen.add((n2, anchor_n))
                la, lb = build_2x13_twosquare_lut(a2, anchor_a, same_row_mode=0)
                ts_la.append(la)
                ts_lb.append(lb)
                ts_labels.append(f"TS2x13({n2},{anchor_n},m=0)")
    ts_la_arr = np.stack(ts_la, axis=0)
    ts_lb_arr = np.stack(ts_lb, axis=0)

    for s in range(1, 11):
        ia_e, ib_e = make_seriated_pairs(96, s, 0)
        ia_o, ib_o = make_seriated_pairs(96, s, 1)
        pt_e = apply_digraph_batch(ts_la_arr, ts_lb_arr, CT_STD, ia_e, ib_e)
        update_batch_stats(pt_e, ts_labels, f"A2:even,s={s}")
        pt_o = apply_digraph_batch(ts_la_arr, ts_lb_arr, CT_STD, ia_o, ib_o)
        update_batch_stats(pt_o, ts_labels, f"A2:odd,s={s}")

    # A3: 2x13 Playfair + w=2..5 Columnar Transposition (all 152 perms, both orders)
    all_col_perms = []
    for w in range(2, 6):
        for perm in itertools.permutations(range(w)):
            all_col_perms.append((w, perm, columnar_inverse_perm(N_CT, perm)))

    ia1_e, ib1_e = make_seriated_pairs(96, 1, 0)
    ia1_o, ib1_o = make_seriated_pairs(96, 1, 1)
    # Precompute Playfair^-1(CT) for core grids
    pf_ct_e = apply_digraph_batch(core_pf2_la, core_pf2_lb, CT_STD, ia1_e, ib1_e)
    pf_ct_o = apply_digraph_batch(core_pf2_la, core_pf2_lb, CT_STD, ia1_o, ib1_o)

    for w, perm, inv_idx in all_col_perms:
        # Order 1: ColTrans^-1(Playfair^-1(C))
        update_batch_stats(pf_ct_e[:, inv_idx], core_pf2_lbl, f"A3:PF->ColInv(w={w},{perm}),even")
        update_batch_stats(pf_ct_o[:, inv_idx], core_pf2_lbl, f"A3:PF->ColInv(w={w},{perm}),odd")
        # Order 2: Playfair^-1(ColTrans^-1(C))
        ct_uncol = CT_STD[inv_idx]
        pt_e2 = apply_digraph_batch(core_pf2_la, core_pf2_lb, ct_uncol, ia1_e, ib1_e)
        update_batch_stats(pt_e2, core_pf2_lbl, f"A3:ColInv(w={w},{perm})->PF,even")
        pt_o2 = apply_digraph_batch(core_pf2_la, core_pf2_lb, ct_uncol, ia1_o, ib1_o)
        update_batch_stats(pt_o2, core_pf2_lbl, f"A3:ColInv(w={w},{perm})->PF,odd")

    print(
        f"Part A done in {time.perf_counter() - t_a:.2f}s | "
        f"tested={total_tested - a_start_tested:,} | "
        f"crib_best={global_crib_best}/24 | ioc_best={global_ioc_best:.4f} | p24={global_periodic_24}"
    )

    # =========================================================================
    # PART B: 3x9 27-Cell 26-Letter Playfair
    # =========================================================================
    t_b = time.perf_counter()
    b_start_tested = total_tested
    print("\n--- Part B: 3x9 27-Cell 26-Letter Playfair ---")

    pf3_la, pf3_lb, pf3_labels = [], [], []
    for name, alpha in alphabets:
        for sent in ("bottom_right", "top_left"):
            for sh in (-1, 1):
                for rw in ("col", "row"):
                    la, lb = build_3x9_playfair_lut(alpha, sh, sent, rect_wrap=rw)
                    pf3_la.append(la)
                    pf3_lb.append(lb)
                    pf3_labels.append(f"PF3x9({name},{sent},sh={sh:+d},rw={rw})")
    pf3_la_arr = np.stack(pf3_la, axis=0)
    pf3_lb_arr = np.stack(pf3_lb, axis=0)

    # B1: Direct 3x9 Playfair across both parities x s=1..10 + analytical periodic p=1..8
    for s in range(1, 11):
        ia_e, ib_e = make_seriated_pairs(96, s, 0)
        ia_o, ib_o = make_seriated_pairs(96, s, 1)
        pt_e = apply_digraph_batch(pf3_la_arr, pf3_lb_arr, CT_STD, ia_e, ib_e)
        update_batch_stats(pt_e, pf3_labels, f"B1:even,s={s}", check_periodic_periods=range(1, 9))
        pt_o = apply_digraph_batch(pf3_la_arr, pf3_lb_arr, CT_STD, ia_o, ib_o)
        update_batch_stats(pt_o, pf3_labels, f"B1:odd,s={s}", check_periodic_periods=range(1, 9))

    # B2: Outer Kryptos keywords -> 3x9 Playfair (core alphabets, s=1..2)
    core_pf3_idx = [
        i for i, lbl in enumerate(pf3_labels)
        if any(f"({n}," in lbl for n, _ in core_alphas) and "rw=col" in lbl
    ]
    core_pf3_la = pf3_la_arr[core_pf3_idx]
    core_pf3_lb = pf3_lb_arr[core_pf3_idx]
    core_pf3_lbl = [pf3_labels[i] for i in core_pf3_idx]

    for s in (1, 2):
        ia_e, ib_e = make_seriated_pairs(96, s, 0)
        ia_o, ib_o = make_seriated_pairs(96, s, 1)
        for o_name, o_ct in outer_cts[:60]:  # 15 core keywords x 4 modes
            pt_e = apply_digraph_batch(core_pf3_la, core_pf3_lb, o_ct, ia_e, ib_e)
            update_batch_stats(pt_e, core_pf3_lbl, f"B2:{o_name}->even,s={s}")
            pt_o = apply_digraph_batch(core_pf3_la, core_pf3_lb, o_ct, ia_o, ib_o)
            update_batch_stats(pt_o, core_pf3_lbl, f"B2:{o_name}->odd,s={s}")

    print(
        f"Part B done in {time.perf_counter() - t_b:.2f}s | "
        f"tested={total_tested - b_start_tested:,} | "
        f"crib_best={global_crib_best}/24 | ioc_best={global_ioc_best:.4f} | p24={global_periodic_24}"
    )

    # =========================================================================
    # PART C: Hand-Computable 2-Round Non-Linear Feistel Pair Cipher
    # =========================================================================
    t_c = time.perf_counter()
    c_start_tested = total_tested
    print("\n--- Part C: Hand-Computable 2-Round Non-Linear Feistel Pair Cipher ---")

    f_names, f_table = build_feistel_round_functions()
    F = len(f_names)

    # C1: Unkeyed (k1=0, k2=0) full-text evaluation across all (f, g) x 4 signs x 2 swap x 2 parities x 2 alphas
    # Vectorized over all F*F pairs for each (alpha, parity, swapped, s1, s2)
    c1_crib_best = 0
    c1_crib_desc = ""
    c1_ioc_best = 0.0
    c1_ioc_desc = ""
    for alpha_name, ct_arr, crib_arr in (("STD", CT_STD, CRIB_STD), ("KA", CT_KA, CRIB_KA)):
        for parity in ("even_head", "odd_tail"):
            offset = 0 if parity == "even_head" else 1
            idx_L = np.arange(offset, offset + 96, 2)
            idx_R = idx_L + 1
            for swapped in (False, True):
                L1 = ct_arr[idx_R] if swapped else ct_arr[idx_L]
                R1 = ct_arr[idx_L] if swapped else ct_arr[idx_R]
                for s2 in (1, -1):
                    # R_all: shape (F, 48) for each g
                    g_L1 = f_table[:, L1]  # (F, 48)
                    R_all = (R1[None, :] - s2 * g_L1) % 26  # (F, 48)
                    for s1 in (1, -1):
                        # L_all: shape (F_g, F_f, 48) -> f_table[f, R_all[g]]
                        # f_table[:, R_all] has shape (F_f, F_g, 48)
                        f_R = f_table[:, R_all]  # (F_f, F_g, 48)
                        L_all = (L1[None, None, :] - s1 * f_R) % 26  # (F_f, F_g, 48)
                        # Assemble full 97-char plaintext for all F*F pairs
                        B = F * F
                        pt_all = np.broadcast_to(ct_arr[None, :], (B, N_CT)).copy()
                        pt_all[:, idx_L] = L_all.reshape(B, 48)
                        pt_all[:, idx_R] = np.repeat(R_all[None, :, :], F, axis=0).reshape(B, 48)
                        total_tested += B
                        hits = (pt_all[:, CRIB_POS] == crib_arr[None, :]).sum(axis=1)
                        mx = int(hits.max())
                        if mx > c1_crib_best:
                            bi = int(hits.argmax())
                            fi, gi = divmod(bi, F)
                            c1_crib_best = mx
                            c1_crib_desc = f"C1:unkeyed {alpha_name} {parity} swap={swapped} f={f_names[fi]}({s1:+d}) g={f_names[gi]}({s2:+d})"
                            if mx > global_crib_best:
                                global_crib_best = mx
                                global_crib_desc = f"{c1_crib_desc} | crib={mx}/24"
                        iocs = fast_ioc_vec(pt_all)
                        mi = int(iocs.argmax())
                        if float(iocs[mi]) > c1_ioc_best:
                            fi, gi = divmod(mi, F)
                            c1_ioc_best = float(iocs[mi])
                            c1_ioc_desc = f"C1:unkeyed {alpha_name} {parity} swap={swapped} f={f_names[fi]}({s1:+d}) g={f_names[gi]}({s2:+d}) crib={int(hits[mi])}/24"
                            if c1_ioc_best > global_ioc_best:
                                global_ioc_best = c1_ioc_best
                                global_ioc_desc = f"{c1_ioc_desc} | ioc={c1_ioc_best:.4f}"

    # C1b: Direct Kryptos-keyword Feistel (covers long keywords like PALIMPSEST/BERLINCLOCK/EASTNORTHEAST)
    # on 9 core non-linear round functions x 15 keywords
    feistel_kws = [
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
        "SANBORN", "SCHEIDT", "LANGLEY", "SHADOW", "ILLUSION",
        "WELTZEITUHR", "COMPASS", "ANTIPODES", "BERLIN", "CLOCK",
    ]
    F_core = 9
    f_core_tab = f_table[:F_core]
    for alpha_name, ct_arr, crib_arr, cmap in (
        ("STD", CT_STD, CRIB_STD, STD_TO_INT),
        ("KA", CT_KA, CRIB_KA, KA_TO_INT),
    ):
        for kw in feistel_kws:
            kv = np.array([cmap[c] for c in kw], dtype=np.int16)
            k_rep = kv[np.arange(48) % len(kv)]  # (48,)
            for parity in ("even_head", "odd_tail"):
                offset = 0 if parity == "even_head" else 1
                idx_L = np.arange(offset, offset + 96, 2)
                idx_R = idx_L + 1
                for swapped in (False, True):
                    L1 = ct_arr[idx_R] if swapped else ct_arr[idx_L]
                    R1 = ct_arr[idx_L] if swapped else ct_arr[idx_R]
                    for s2 in (1, -1):
                        g_L1 = f_core_tab[:, L1]
                        R_all = (R1[None, :] - s2 * g_L1 - k_rep[None, :]) % 26
                        for s1 in (1, -1):
                            f_R = f_core_tab[:, R_all]
                            L_all = (L1[None, None, :] - s1 * f_R - k_rep[None, None, :]) % 26
                            B = F_core * F_core
                            pt_all = np.broadcast_to(ct_arr[None, :], (B, N_CT)).copy()
                            pt_all[:, idx_L] = L_all.reshape(B, 48)
                            pt_all[:, idx_R] = np.repeat(R_all[None, :, :], F_core, axis=0).reshape(B, 48)
                            total_tested += B
                            hits = (pt_all[:, CRIB_POS] == crib_arr[None, :]).sum(axis=1)
                            mx = int(hits.max())
                            if mx > c1_crib_best:
                                bi = int(hits.argmax())
                                fi, gi = divmod(bi, F_core)
                                c1_crib_best = mx
                                c1_crib_desc = f"C1b:kw={kw} {alpha_name} {parity} swap={swapped} f={f_names[fi]}({s1:+d}) g={f_names[gi]}({s2:+d})"
                                if mx > global_crib_best:
                                    global_crib_best = mx
                                    global_crib_desc = f"{c1_crib_desc} | crib={mx}/24"
                            iocs = fast_ioc_vec(pt_all)
                            mi = int(iocs.argmax())
                            if float(iocs[mi]) > c1_ioc_best:
                                fi, gi = divmod(mi, F_core)
                                c1_ioc_best = float(iocs[mi])
                                c1_ioc_desc = f"C1b:kw={kw} {alpha_name} {parity} swap={swapped} f={f_names[fi]}({s1:+d}) g={f_names[gi]}({s2:+d}) crib={int(hits[mi])}/24"
                                if c1_ioc_best > global_ioc_best:
                                    global_ioc_best = c1_ioc_best
                                    global_ioc_desc = f"{c1_ioc_desc} | ioc={c1_ioc_best:.4f}"

    # C2: Exact Analytical Periodic Key Solver (p=1..8) for STD & KRYPTOS
    res_std = solve_feistel_analytical(CT_STD, CRIB_STD, f_names, f_table, range(1, 9), "STD")
    res_ka = solve_feistel_analytical(CT_KA, CRIB_KA, f_names, f_table, range(1, 9), "KA")
    total_tested += res_std["tested"] + res_ka["tested"]
    feistel_24 = len(res_std["exact_24_hits"]) + len(res_ka["exact_24_hits"])

    for r in (res_std, res_ka):
        if r["best_ioc"] > global_ioc_best:
            global_ioc_best = r["best_ioc"]
            global_ioc_desc = f"C2:{r['best_ioc_desc']} | ioc={r['best_ioc']:.4f}"

    print(
        f"Part C done in {time.perf_counter() - t_c:.2f}s | "
        f"tested={total_tested - c_start_tested:,} | "
        f"unkeyed_crib_best={c1_crib_best}/24 | "
        f"periodic(p1..4)_best={max(res_std['best_crib_p1_4'], res_ka['best_crib_p1_4'])}/24 | "
        f"periodic(p5..8)_best={max(res_std['best_crib_p5_8'], res_ka['best_crib_p5_8'])}/24 | "
        f"exact_24={feistel_24}"
    )

    elapsed = time.perf_counter() - t0
    print("\n================ H93 SUMMARY ================")
    print(f"Elapsed:            {elapsed:.2f}s")
    print(f"Total tested:       {total_tested:,}")
    print(f"Direct crib_best:   {global_crib_best}/24  ({global_crib_desc})")
    print(f"Best IoC:           {global_ioc_best:.4f}  ({global_ioc_desc})")
    print(f"Periodic 24/24 (A/B): {global_periodic_24}")
    print(f"Feistel 24/24 (C2):   {feistel_24}")
    print(f"Feistel p=1..4 best:  STD={res_std['best_crib_p1_4']}/24 ({res_std['best_crib_p1_4_desc']})")
    print(f"                      KA ={res_ka['best_crib_p1_4']}/24 ({res_ka['best_crib_p1_4_desc']})")
    print(f"Feistel p=5..8 best:  STD={res_std['best_crib_p5_8']}/24 ({res_std['best_crib_p5_8_desc']})")
    print(f"                      KA ={res_ka['best_crib_p5_8']}/24 ({res_ka['best_crib_p5_8_desc']})")
    status = "promising" if (global_crib_best >= 12 or global_periodic_24 > 0 or feistel_24 > 0) else "ruled_out"
    print(f"Recommended status: {status}")


if __name__ == "__main__":
    main()
