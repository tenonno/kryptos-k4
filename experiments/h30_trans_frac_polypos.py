"""Experiment H30: Transposition x Trifid/Bifid 2-Stage & Nonlinear Position-Function Shifts.

Tests two completely distinct, previously untested hypothesis spaces for Kryptos K4:

  Part A: Outer Transposition -> Inner Fractionation (27-char Trifid / 2x13 Bifid)
    - H24 tested Polyalphabetic outer layers + Trifid/Bifid, NOT Transposition outer layers.
    - Undoes:
        1. Exhaustive Columnar Transpositions w = 2..6 (all 872 perms, fwd + inv)
        2. Kryptos-themed Keyword Columnar Transpositions w = 7..14 (STD + KRYPTOS, fwd + inv)
        3. K3-style 98 (7x14, 14x7), 99 (9x11, 11x9), 100 (10x10) matrix routes (16 routes x
           pad-end/pad-start x fwd/inv) + K3-style double 90-degree rotations
    - On every unique peeled intermediate ciphertext, runs:
        * Exact Union-Find coordinate constraint solver for 27-char Trifid (p = 3..20, 97)
          covering ALL 27! cubes (bijection + pair capacity <= 3 + dim capacity <= 9).
        * Exact Union-Find coordinate constraint solver for 2x13 Bifid (p = 2..20, 97)
          covering ALL 26! grids (col capacity <= 2, row capacity <= 13, 13+13 subset-sum, bijection).
        * Fixed-cube / fixed-grid decryption sweep (STD, KRYPTOS) for concrete crib_best & IoC.

  Part B: Nonlinear Position-Function Shifts ({STD, KRYPTOS} x {Vig, Beau, Var})
    - B1. Exhaustive Quadratic Polynomial Shift:
          K[i] = (a*i^2 + b*i + c) mod 26
          All 26^3 = 17,576 (a, b, c) triples x 6 modes = 105,456 configs.
    - B2. Periodic Key + Nonlinear Position Mask:
          K[i] = (base[i % p] + c * f(i)) mod 26
          p = 1..15, c = 1..25, f(i) in {i^2, i*(i+1)//2, fib(i), prime(i), i^3, popcount(i)},
          analytically solved for optimal base[0..p-1] over ALL 26^p base keys across all 6 modes.
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
import random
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
)

N_LEN = len(K4_CIPHERTEXT)
CHAR_TO_ID = {ch: i for i, ch in enumerate(STD_ALPHABET)}
K4_IDS = [CHAR_TO_ID[ch] for ch in K4_CIPHERTEXT]
CRIB_ITEMS = sorted((pos, CHAR_TO_ID[ch]) for pos, ch in CRIB_CHARS.items())
CRIB_POS_ARR = np.array([pos for pos, _ in CRIB_ITEMS], dtype=np.int32)
TOTAL_CRIBS = len(CRIB_ITEMS)

EXTRA_CHAR = "#"
ALPHA27 = STD_ALPHABET + EXTRA_CHAR

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}

TRIFID_PERIODS = list(range(3, 21)) + [97]
BIFID_PERIODS = list(range(2, 21)) + [97]

# Kryptos keywords w = 7..14
KRYPTOS_KEYWORDS_7_14: list[str] = [
    # Length 7
    "KRYPTOS", "SANBORN", "SCHEIDT", "LANGLEY", "COMPASS", "SHADOWS",
    "BERLINS", "PHARAOH", "CHAMBER", "CIPHERS", "DELASTE", "TRIFIDS",
    "BIFIDSX", "QUAGMIR", "ENDYAHR", "DIGETAL", "SLOWLYX",
    # Length 8
    "ABSCISSA", "ILLUSION", "IQLUSION", "MAGNETIC", "VIRGINIA",
    "TREASURE", "POLYBIUS", "VIGENERE", "BEAUFORT", "QUESTION",
    "CHAMBERS", "LOCATION", "SHADOWED", "IDBYROWS",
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
    # Length 13
    "EASTNORTHEAST", "VALLEYOFKINGS", "MAGNETICFIELD", "WHATSTHEPOINT",
    # Length 14
    "ALEXANDERPLATZ", "KRYPTOSKRYPTOS", "BETWEENSHADOWS", "MENGENLEHREUHR",
]


# =============================================================================
# Transposition Generators (Columnar w=2..6, Keywords w=7..14, K3 Matrix Routes)
# =============================================================================
def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def columnar_pi(width: int, col_order: tuple[int, ...], length: int = N_LEN) -> list[int]:
    """Standard incomplete columnar gather permutation: Out[j] = In[pi[j]]."""
    q, r = divmod(length, width)
    pi: list[int] = []
    for col in col_order:
        col_len = q + (1 if col < r else 0)
        for row in range(col_len):
            pi.append(row * width + col)
    return pi


def keyword_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> tuple[int, ...]:
    idx = ALPHA_IDX["STD"] if alphabet == STD_ALPHABET else ALPHA_IDX["KRYPTOS"]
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
    length: int = N_LEN,
) -> list[int]:
    total = h * w
    pad = total - length
    cells = (
        list(range(length)) + [-1] * pad
        if pad_pos == "end"
        else [-1] * pad + list(range(length))
    )
    return [cells[r * w + c] for r, c in coords if cells[r * w + c] != -1]


def build_all_transpositions() -> tuple[list[tuple[str, list[int]]], dict[str, int]]:
    """Build deduplicated list of (desc, sigma) where mid[i] = K4[sigma[i]]."""
    items: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()
    counts = {"col_w2_6": 0, "kw_w7_14": 0, "matrix_98_100": 0, "raw_total": 0}

    def add(cat: str, desc: str, sigma: list[int]) -> None:
        counts["raw_total"] += 1
        t = tuple(sigma)
        if t not in seen:
            seen.add(t)
            items.append((desc, sigma))
            counts[cat] += 1

    # 1. Exhaustive Columnar w = 2..6 (872 perms x fwd/inv)
    for w in range(2, 7):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm)
            add("col_w2_6", f"col_w{w}_fwd_{perm}", invert_perm(pi))
            add("col_w2_6", f"col_w{w}_inv_{perm}", pi)

    # 2. Kryptos Keywords w = 7..14 (STD + KRYPTOS x fwd/inv)
    for kw in KRYPTOS_KEYWORDS_7_14:
        for aname, alpha in ALPHABETS.items():
            order = keyword_col_order(kw, alpha)
            pi = columnar_pi(len(kw), order)
            add("kw_w7_14", f"kw_{kw}_{aname}_fwd", invert_perm(pi))
            add("kw_w7_14", f"kw_{kw}_{aname}_inv", pi)

    # 3. K3-style 98/99/100 Matrix Rotations + Double 90-degree Rotations
    shapes = [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]
    for h, w in shapes:
        routes = grid_routes(h, w)
        for pad_pos in ("end", "start"):
            for rname, coords in routes.items():
                pi = route_pi(h, w, coords, pad_pos=pad_pos)
                add("matrix_98_100", f"grid_{h}x{w}_{pad_pos}_{rname}_fwd", invert_perm(pi))
                add("matrix_98_100", f"grid_{h}x{w}_{pad_pos}_{rname}_inv", pi)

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
                    comp = [pi1[idx] for idx in pi2]
                    add(
                        "matrix_98_100",
                        f"k3dbl_{h1}x{w1}_{d1}_{h2}x{w2}_{d2}_{pad_pos}_fwd",
                        invert_perm(comp),
                    )
                    add(
                        "matrix_98_100",
                        f"k3dbl_{h1}x{w1}_{d1}_{h2}x{w2}_{d2}_{pad_pos}_inv",
                        comp,
                    )

    return items, counts


# =============================================================================
# PART A1: Exact 27-Char Trifid Union-Find Solver (p = 3..20, 97)
# =============================================================================
def precompute_trifid_crib_schedules(
    periods: list[int],
) -> dict[int, list[tuple[int, int, int, int, int, int, int]]]:
    schedules: dict[int, list[tuple[int, int, int, int, int, int, int]]] = {}
    for p in periods:
        entries: list[tuple[int, int, int, int, int, int, int]] = []
        for pos, target_ch in CRIB_ITEMS:
            start = (pos // p) * p
            m = min(p, N_LEN - start)
            i = pos - start
            t0, t1, t2 = i, m + i, 2 * m + i
            entries.append(
                (
                    target_ch * 3,
                    start + (t0 // 3),
                    t0 % 3,
                    start + (t1 // 3),
                    t1 % 3,
                    start + (t2 // 3),
                    t2 % 3,
                )
            )
        schedules[p] = entries
    return schedules


def check_trifid_exact(
    mid_ids: list[int],
    sched: list[tuple[int, int, int, int, int, int, int]],
) -> tuple[bool, str]:
    """Exact Union-Find 3-trit coordinate constraint check over ALL 27! cubes."""
    parent = list(range(81))

    for tb, c0, d0, c1, d1, c2, d2 in sched:
        # L
        a = mid_ids[c0] * 3 + d0
        b = tb
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a != b:
            parent[a] = b
        # R
        a = mid_ids[c1] * 3 + d1
        b = tb + 1
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a != b:
            parent[a] = b
        # C
        a = mid_ids[c2] * 3 + d2
        b = tb + 2
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a != b:
            parent[a] = b

    seen_triple: set[tuple[int, int, int]] = set()
    lr_cnt: dict[tuple[int, int], int] = {}
    lc_cnt: dict[tuple[int, int], int] = {}
    rc_cnt: dict[tuple[int, int], int] = {}
    l_cnt: dict[int, int] = {}
    r_cnt: dict[int, int] = {}
    c_cnt: dict[int, int] = {}

    for ch in range(27):
        base = ch * 3
        rl = base
        while parent[rl] != rl:
            parent[rl] = parent[parent[rl]]
            rl = parent[rl]
        rr = base + 1
        while parent[rr] != rr:
            parent[rr] = parent[parent[rr]]
            rr = parent[rr]
        rc = base + 2
        while parent[rc] != rc:
            parent[rc] = parent[parent[rc]]
            rc = parent[rc]

        tri = (rl, rr, rc)
        if tri in seen_triple:
            return False, "bijection_collision"
        seen_triple.add(tri)

        p_lr = (rl, rr)
        n_lr = lr_cnt.get(p_lr, 0) + 1
        if n_lr > 3:
            return False, "pair_cap>3"
        lr_cnt[p_lr] = n_lr

        p_lc = (rl, rc)
        n_lc = lc_cnt.get(p_lc, 0) + 1
        if n_lc > 3:
            return False, "pair_cap>3"
        lc_cnt[p_lc] = n_lc

        p_rc = (rr, rc)
        n_rc = rc_cnt.get(p_rc, 0) + 1
        if n_rc > 3:
            return False, "pair_cap>3"
        rc_cnt[p_rc] = n_rc

        nl = l_cnt.get(rl, 0) + 1
        if nl > 9:
            return False, "dim_cap>9"
        l_cnt[rl] = nl

        nr = r_cnt.get(rr, 0) + 1
        if nr > 9:
            return False, "dim_cap>9"
        r_cnt[rr] = nr

        nc = c_cnt.get(rc, 0) + 1
        if nc > 9:
            return False, "dim_cap>9"
        c_cnt[rc] = nc

    return True, "ok"


def trifid_encrypt(plaintext: str, cube: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(cube)}
    out: list[str] = []
    n = len(plaintext)
    for start in range(0, n, period):
        block = plaintext[start : start + period]
        m = len(block)
        layers = [inv[ch] // 9 for ch in block]
        rows = [(inv[ch] // 3) % 3 for ch in block]
        cols = [inv[ch] % 3 for ch in block]
        seq = layers + rows + cols
        for k in range(m):
            out.append(cube[seq[3 * k] * 9 + seq[3 * k + 1] * 3 + seq[3 * k + 2]])
    return "".join(out)


def trifid_decrypt_str(mid_ids: list[int], cube_str: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(cube_str)}
    c_ids = [inv[ch] for ch in ALPHA27]
    out: list[str] = []
    for start in range(0, N_LEN, period):
        m = min(period, N_LEN - start)
        seq: list[int] = []
        for k in range(m):
            pos = c_ids[mid_ids[start + k]]
            seq.append(pos // 9)
            seq.append((pos // 3) % 3)
            seq.append(pos % 3)
        for i in range(m):
            out.append(cube_str[seq[i] * 9 + seq[m + i] * 3 + seq[2 * m + i]])
    return "".join(out)


# =============================================================================
# PART A2: Exact 2x13 Bifid Union-Find Solver (p = 2..20, 97)
# =============================================================================
def rect_bifid_crib_schedule(period: int, mode: str, shift: int) -> list[tuple[int, int, int]]:
    entries: list[tuple[int, int, int]] = []
    for pos, p_id in CRIB_ITEMS:
        start = (pos // period) * period
        m = min(period, N_LEN - start)
        i = pos - start
        if mode == "shift_col":
            s = shift % m
            entries.append((p_id, start + i, start + ((i - s) % m)))
        elif mode == "shift_row":
            s = shift % m
            entries.append((p_id, start + ((i - s) % m), start + i))
        elif mode == "rev_col":
            entries.append((p_id, start + i, start + (m - 1 - i)))
        elif mode == "rev_row":
            entries.append((p_id, start + (m - 1 - i), start + i))
        else:
            raise ValueError(mode)
    return entries


def check_rect_bifid_exact_2x13(
    mid_ids: list[int],
    sched: list[tuple[int, int, int]],
) -> tuple[bool, str]:
    """Fail-fast exact Union-Find constraint check for ANY 26! 2x13 grid."""
    pc = list(range(26))
    for p_id, _, c_idx in sched:
        a = p_id
        b = mid_ids[c_idx]
        while pc[a] != a:
            pc[a] = pc[pc[a]]
            a = pc[a]
        while pc[b] != b:
            pc[b] = pc[pc[b]]
            b = pc[b]
        if a != b:
            pc[a] = b

    col_sizes: dict[int, int] = {}
    col_roots = [0] * 26
    for ch in range(26):
        r = ch
        while pc[r] != r:
            pc[r] = pc[pc[r]]
            r = pc[r]
        col_roots[ch] = r
        ns = col_sizes.get(r, 0) + 1
        if ns > 2:
            return False, "col_size>2"
        col_sizes[r] = ns

    pr = list(range(26))
    for p_id, r_idx, _ in sched:
        a = p_id
        b = mid_ids[r_idx]
        while pr[a] != a:
            pr[a] = pr[pr[a]]
            a = pr[a]
        while pr[b] != b:
            pr[b] = pr[pr[b]]
            b = pr[b]
        if a != b:
            pr[a] = b

    row_sizes: dict[int, int] = {}
    row_roots = [0] * 26
    for ch in range(26):
        r = ch
        while pr[r] != r:
            pr[r] = pr[pr[r]]
            r = pr[r]
        row_roots[ch] = r
        ns = row_sizes.get(r, 0) + 1
        if ns > 13:
            return False, "row_size>13"
        row_sizes[r] = ns

    mask = 1
    for sz in row_sizes.values():
        mask |= mask << sz
    if not (mask & (1 << 13)):
        return False, "row_no_13_partition"

    seen: set[tuple[int, int]] = set()
    for ch in range(26):
        pair = (row_roots[ch], col_roots[ch])
        if pair in seen:
            return False, "bijection_collision"
        seen.add(pair)

    return True, "ok"


def rect_bifid_encrypt(pt: str, grid: str, period: int, mode: str, shift: int = 1) -> str:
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
            for k in range(m):
                out.append(grid[rows[k] * 13 + cols[(k + s) % m]])
        elif mode == "shift_row":
            s = shift % m
            for k in range(m):
                out.append(grid[rows[(k + s) % m] * 13 + cols[k]])
        elif mode == "rev_col":
            for k in range(m):
                out.append(grid[rows[k] * 13 + cols[m - 1 - k]])
        elif mode == "rev_row":
            for k in range(m):
                out.append(grid[rows[m - 1 - k] * 13 + cols[k]])
    return "".join(out)


def rect_bifid_decrypt_str(
    mid_ids: list[int],
    grid_str: str,
    period: int,
    mode: str,
    shift: int,
) -> str:
    g_ids = [CHAR_TO_ID[c] for c in grid_str]
    r_of = [0] * 26
    c_of = [0] * 26
    for idx, cid in enumerate(g_ids):
        r_of[cid] = idx // 13
        c_of[cid] = idx % 13
    out: list[int] = []
    for start in range(0, N_LEN, period):
        m = min(period, N_LEN - start)
        if mode == "shift_col":
            s = shift % m
            for i in range(m):
                out.append(g_ids[r_of[mid_ids[start + i]] * 13 + c_of[mid_ids[start + ((i - s) % m)]]])
        elif mode == "shift_row":
            s = shift % m
            for i in range(m):
                out.append(g_ids[r_of[mid_ids[start + ((i - s) % m)]] * 13 + c_of[mid_ids[start + i]]])
        elif mode == "rev_col":
            for i in range(m):
                out.append(g_ids[r_of[mid_ids[start + i]] * 13 + c_of[mid_ids[start + (m - 1 - i)]]])
        elif mode == "rev_row":
            for i in range(m):
                out.append(g_ids[r_of[mid_ids[start + (m - 1 - i)]] * 13 + c_of[mid_ids[start + i]]])
    return "".join(STD_ALPHABET[c] for c in out)


def run_part_a() -> dict:
    t0 = time.perf_counter()
    trans_items, trans_counts = build_all_transpositions()
    n_trans = len(trans_items)

    # Precompute all peeled intermediate integer arrays
    mid_list: list[list[int]] = [[K4_IDS[idx] for idx in sigma] for _, sigma in trans_items]
    mid_arr = np.array(mid_list, dtype=np.int16)  # (T, 97)

    # --- A1: Exact 27-char Trifid (p = 3..20, 97) ---
    trifid_scheds = precompute_trifid_crib_schedules(TRIFID_PERIODS)
    trifid_exact_tested = 0
    trifid_survivors: list[tuple[str, int]] = []
    trifid_reasons: dict[str, int] = {}

    for t_idx, (desc, _) in enumerate(trans_items):
        m_ids = mid_list[t_idx]
        for p in TRIFID_PERIODS:
            ok, reason = check_trifid_exact(m_ids, trifid_scheds[p])
            trifid_exact_tested += 1
            trifid_reasons[reason] = trifid_reasons.get(reason, 0) + 1
            if ok:
                trifid_survivors.append((desc, p))

    # Vectorized fixed-cube Trifid decryption sweep (STD+#, KRYPTOS+#) for concrete crib_best & IoC
    cubes = [("STD+#", STD_ALPHABET + EXTRA_CHAR), ("KRYPTOS+#", KRYPTOS_ALPHABET + EXTRA_CHAR)]
    alpha27_to_id = {ch: i for i, ch in enumerate(ALPHA27)}
    crib_target_arr = np.array([cid for _, cid in CRIB_ITEMS], dtype=np.int16)

    trifid_fixed_tested = 0
    trifid_best_crib = -1
    trifid_best_ioc = -1.0
    trifid_best_rec: dict | None = None

    for cname, cstr in cubes:
        c_ids = np.array([alpha27_to_id[ch] for ch in cstr], dtype=np.int16)
        coord = np.zeros((27, 3), dtype=np.int16)
        for pos, cid in enumerate(c_ids):
            coord[cid, 0] = pos // 9
            coord[cid, 1] = (pos // 3) % 3
            coord[cid, 2] = pos % 3

        for p in TRIFID_PERIODS:
            sched = trifid_scheds[p]
            c0 = np.array([e[1] for e in sched], dtype=np.int32)
            d0 = np.array([e[2] for e in sched], dtype=np.int32)
            c1 = np.array([e[3] for e in sched], dtype=np.int32)
            d1 = np.array([e[4] for e in sched], dtype=np.int32)
            c2 = np.array([e[5] for e in sched], dtype=np.int32)
            d2 = np.array([e[6] for e in sched], dtype=np.int32)

            v0 = coord[mid_arr[:, c0], d0]
            v1 = coord[mid_arr[:, c1], d1]
            v2 = coord[mid_arr[:, c2], d2]
            pt_crib = c_ids[v0 * 9 + v1 * 3 + v2]  # (T, 24)
            scores = (pt_crib == crib_target_arr[None, :]).sum(axis=1)
            trifid_fixed_tested += n_trans

            max_sc = int(scores.max())
            if max_sc >= trifid_best_crib:
                for idx in np.where(scores == max_sc)[0]:
                    ti = int(idx)
                    pt_str = trifid_decrypt_str(mid_list[ti], cstr, p)
                    alpha_only = "".join(c for c in pt_str if c != EXTRA_CHAR)
                    ioc = index_of_coincidence(alpha_only) if len(alpha_only) >= 2 else 0.0
                    if max_sc > trifid_best_crib or (max_sc == trifid_best_crib and ioc > trifid_best_ioc):
                        trifid_best_crib = max_sc
                        trifid_best_ioc = ioc
                        trifid_best_rec = {
                            "cipher": "Trifid27",
                            "trans": trans_items[ti][0],
                            "cube": cname,
                            "period": p,
                            "cribs": max_sc,
                            "ioc": ioc,
                            "pt": pt_str,
                        }

    # --- A2: Exact 2x13 Bifid (p = 2..20, 97) ---
    bifid_scheds: list[tuple[int, str, int, list[tuple[int, int, int]]]] = []
    for p in BIFID_PERIODS:
        modes: list[tuple[str, int]] = [
            ("shift_col", 1),
            ("shift_row", 1),
            ("rev_col", 0),
            ("rev_row", 0),
        ]
        if p > 2:
            modes.append(("shift_col", p - 1))
            modes.append(("shift_row", p - 1))
        for mode, s in modes:
            bifid_scheds.append((p, mode, s, rect_bifid_crib_schedule(p, mode, s)))

    bifid_exact_tested = 0
    bifid_survivors: list[tuple[str, int, str, int]] = []
    bifid_reasons: dict[str, int] = {}

    for t_idx, (desc, _) in enumerate(trans_items):
        m_ids = mid_list[t_idx]
        for p, mode, s, sched in bifid_scheds:
            ok, reason = check_rect_bifid_exact_2x13(m_ids, sched)
            bifid_exact_tested += 1
            bifid_reasons[reason] = bifid_reasons.get(reason, 0) + 1
            if ok:
                bifid_survivors.append((desc, p, mode, s))

    # Vectorized fixed-grid 2x13 Bifid sweep (STD, KRYPTOS)
    grids = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]
    bifid_fixed_tested = 0
    bifid_best_crib = -1
    bifid_best_ioc = -1.0
    bifid_best_rec: dict | None = None

    for gname, gstr in grids:
        g_ids = np.array([CHAR_TO_ID[c] for c in gstr], dtype=np.int16)
        r_of = np.zeros(26, dtype=np.int16)
        c_of = np.zeros(26, dtype=np.int16)
        for idx, cid in enumerate(g_ids):
            r_of[cid] = idx // 13
            c_of[cid] = idx % 13

        for p, mode, s, sched in bifid_scheds:
            r_idx = np.array([e[1] for e in sched], dtype=np.int32)
            c_idx = np.array([e[2] for e in sched], dtype=np.int32)
            pt_crib = g_ids[r_of[mid_arr[:, r_idx]] * 13 + c_of[mid_arr[:, c_idx]]]
            scores = (pt_crib == crib_target_arr[None, :]).sum(axis=1)
            bifid_fixed_tested += n_trans

            max_sc = int(scores.max())
            if max_sc >= bifid_best_crib:
                for idx in np.where(scores == max_sc)[0]:
                    ti = int(idx)
                    pt_str = rect_bifid_decrypt_str(mid_list[ti], gstr, p, mode, s)
                    ioc = index_of_coincidence(pt_str)
                    if max_sc > bifid_best_crib or (max_sc == bifid_best_crib and ioc > bifid_best_ioc):
                        bifid_best_crib = max_sc
                        bifid_best_ioc = ioc
                        bifid_best_rec = {
                            "cipher": "Bifid2x13",
                            "trans": trans_items[ti][0],
                            "grid": gname,
                            "period": p,
                            "mode": f"{mode}(s={s})",
                            "cribs": max_sc,
                            "ioc": ioc,
                            "pt": pt_str,
                        }

    elapsed = time.perf_counter() - t0
    return {
        "trans_unique": n_trans,
        "trans_counts": trans_counts,
        "trifid_exact_tested": trifid_exact_tested,
        "trifid_survivors": trifid_survivors,
        "trifid_reasons": trifid_reasons,
        "trifid_fixed_tested": trifid_fixed_tested,
        "trifid_best_crib": trifid_best_crib,
        "trifid_best_ioc": trifid_best_ioc,
        "trifid_best_rec": trifid_best_rec,
        "bifid_exact_tested": bifid_exact_tested,
        "bifid_survivors": bifid_survivors,
        "bifid_reasons": bifid_reasons,
        "bifid_fixed_tested": bifid_fixed_tested,
        "bifid_best_crib": bifid_best_crib,
        "bifid_best_ioc": bifid_best_ioc,
        "bifid_best_rec": bifid_best_rec,
        "elapsed": elapsed,
    }


# =============================================================================
# PART B: Nonlinear Position-Function Shifts ({STD, KRYPTOS} x {Vig, Beau, Var})
# =============================================================================
def _dec_stream(ct_vals: np.ndarray, k_stream: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (ct_vals - k_stream) % 26
    if mode == "beau":
        return (k_stream - ct_vals) % 26
    if mode == "var":
        return (ct_vals + k_stream) % 26
    raise ValueError(mode)


def _enc_stream(pt_vals: np.ndarray, k_stream: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (pt_vals + k_stream) % 26
    if mode == "beau":
        return (k_stream - pt_vals) % 26
    if mode == "var":
        return (pt_vals - k_stream) % 26
    raise ValueError(mode)


def _req_key_at_cribs(ct_vals: np.ndarray, pt_crib: np.ndarray, mode: str) -> np.ndarray:
    c_crib = ct_vals[CRIB_POS_ARR]
    if mode == "vig":
        return (c_crib - pt_crib) % 26
    if mode == "beau":
        return (c_crib + pt_crib) % 26
    if mode == "var":
        return (pt_crib - c_crib) % 26
    raise ValueError(mode)


def build_position_functions(length: int = N_LEN) -> dict[str, np.ndarray]:
    """Build f(i) mod 26 for i = 0..length-1 across the 6 nonlinear position functions."""
    idx = np.arange(length, dtype=np.int64)

    # Fibonacci F_0 = 0, F_1 = 1, F_2 = 1, ...
    fib = np.zeros(length, dtype=np.int64)
    if length > 1:
        fib[1] = 1
    for i in range(2, length):
        fib[i] = (fib[i - 1] + fib[i - 2]) % 26

    # First `length` primes: prime(0) = 2, prime(1) = 3, ...
    primes: list[int] = []
    cand = 2
    while len(primes) < length:
        is_p = True
        d = 2
        while d * d <= cand:
            if cand % d == 0:
                is_p = False
                break
            d += 1
        if is_p:
            primes.append(cand)
        cand += 1
    prime_arr = np.array(primes, dtype=np.int64)

    popcnt = np.array([int(i).bit_count() for i in range(length)], dtype=np.int64)

    return {
        "sq(i^2)": (idx * idx) % 26,
        "tri(i(i+1)/2)": ((idx * (idx + 1)) // 2) % 26,
        "fib(i)": fib % 26,
        "prime(i)": prime_arr % 26,
        "cube(i^3)": (idx * idx * idx) % 26,
        "popcount(i)": popcnt % 26,
    }


def run_part_b(ct_text: str = K4_CIPHERTEXT) -> dict:
    t0 = time.perf_counter()
    pos_all = np.arange(N_LEN, dtype=np.int64)
    i1_crib = CRIB_POS_ARR.astype(np.int64) % 26
    i2_crib = (CRIB_POS_ARR.astype(np.int64) ** 2) % 26

    # --- B1: Exhaustive Quadratic Shift K[i] = (a*i^2 + b*i + c) mod 26 ---
    a_vals = np.repeat(np.arange(26, dtype=np.int64), 26)  # (676,)
    b_vals = np.tile(np.arange(26, dtype=np.int64), 26)    # (676,)
    ab_term = (a_vals[:, None] * i2_crib[None, :] + b_vals[:, None] * i1_crib[None, :]) % 26  # (676, 24)
    c_grid = np.arange(26, dtype=np.int64)[None, :, None]  # (1, 26, 1)

    b1_tested = 0
    b1_best_crib = -1
    b1_best_ioc = -1.0
    b1_best_rec: dict | None = None
    b1_perfect: list[dict] = []

    for aname, alpha in ALPHABETS.items():
        amap = ALPHA_IDX[aname]
        ct_vals = np.array([amap[ch] for ch in ct_text], dtype=np.int64)
        pt_crib = np.array([amap[CRIB_CHARS[int(p)]] for p in CRIB_POS_ARR], dtype=np.int64)

        for mode in ("vig", "beau", "var"):
            k_req = _req_key_at_cribs(ct_vals, pt_crib, mode)  # (24,)
            c_needed = (k_req[None, :] - ab_term) % 26         # (676, 24)
            # Count matches for every (a, b, c) in (676, 26)
            scores = (c_needed[:, None, :] == c_grid).sum(axis=2)  # (676, 26)
            b1_tested += 26 * 26 * 26

            max_sc = int(scores.max())
            if max_sc >= b1_best_crib:
                ab_idxs, c_idxs = np.where(scores == max_sc)
                for ab_i, c_i in zip(ab_idxs, c_idxs):
                    a = int(a_vals[ab_i])
                    b = int(b_vals[ab_i])
                    c = int(c_i)
                    k_full = (a * (pos_all ** 2) + b * pos_all + c) % 26
                    pt_vals = _dec_stream(ct_vals, k_full, mode)
                    pt_str = "".join(alpha[int(v)] for v in pt_vals)
                    ioc = index_of_coincidence(pt_str)
                    rec = {
                        "alphabet": aname,
                        "mode": mode,
                        "a": a,
                        "b": b,
                        "c": c,
                        "cribs": max_sc,
                        "ioc": ioc,
                        "pt": pt_str,
                    }
                    if max_sc == TOTAL_CRIBS:
                        b1_perfect.append(rec)
                    if max_sc > b1_best_crib or (max_sc == b1_best_crib and ioc > b1_best_ioc):
                        b1_best_crib = max_sc
                        b1_best_ioc = ioc
                        b1_best_rec = rec

    # --- B2: Periodic Key + Nonlinear Position Mask ---
    # K[i] = (base[i % p] + c * f(i)) mod 26, p = 1..15, c = 1..25
    funcs = build_position_functions(N_LEN)
    c_mults = np.arange(1, 26, dtype=np.int64)  # (25,)

    # Precompute residue groupings for p = 1..15
    res_groups: dict[int, list[tuple[int, np.ndarray]]] = {}
    for p in range(1, 16):
        groups: list[tuple[int, np.ndarray]] = []
        for r in range(p):
            idxs = np.where((CRIB_POS_ARR % p) == r)[0]
            if len(idxs) > 0:
                groups.append((r, idxs))
        res_groups[p] = groups

    b2_families_tested = 0
    b2_best_crib = -1
    b2_best_excess = -100
    b2_best_ioc = -1.0
    b2_best_rec: dict | None = None
    b2_perfect: list[dict] = []
    b2_by_func: dict[str, dict] = {}

    for fname, f_full in funcs.items():
        f_crib = f_full[CRIB_POS_ARR]  # (24,)
        cf_crib = (c_mults[:, None] * f_crib[None, :]) % 26  # (25, 24)

        f_best_crib = -1
        f_best_excess = -100
        f_best_rec: dict | None = None

        for aname, alpha in ALPHABETS.items():
            amap = ALPHA_IDX[aname]
            ct_vals = np.array([amap[ch] for ch in ct_text], dtype=np.int64)
            pt_crib = np.array([amap[CRIB_CHARS[int(p)]] for p in CRIB_POS_ARR], dtype=np.int64)

            for mode in ("vig", "beau", "var"):
                k_req = _req_key_at_cribs(ct_vals, pt_crib, mode)  # (24,)
                base_req = (k_req[None, :] - cf_crib) % 26         # (25, 24)

                for p in range(1, 16):
                    groups = res_groups[p]
                    occ = len(groups)
                    total_sc = np.zeros(25, dtype=np.int32)
                    for _, g_idxs in groups:
                        k_len = len(g_idxs)
                        if k_len == 1:
                            total_sc += 1
                        elif k_len == 2:
                            total_sc += 1 + (base_req[:, g_idxs[0]] == base_req[:, g_idxs[1]])
                        else:
                            sub = base_req[:, g_idxs]  # (25, k)
                            eq = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
                            total_sc += eq.max(axis=1)

                    b2_families_tested += 25
                    max_sc = int(total_sc.max())
                    max_exc = max_sc - occ

                    if max_sc >= f_best_crib or max_sc == TOTAL_CRIBS:
                        for ci in np.where(total_sc == max_sc)[0]:
                            c_val = int(c_mults[ci])
                            # Reconstruct optimal base[0..p-1]
                            base_arr = np.zeros(p, dtype=np.int64)
                            for r, g_idxs in groups:
                                vals = base_req[ci, g_idxs]
                                counts = np.bincount(vals, minlength=26)
                                base_arr[r] = int(np.argmax(counts))
                            k_full = (base_arr[pos_all % p] + c_val * f_full) % 26
                            pt_vals = _dec_stream(ct_vals, k_full, mode)
                            pt_str = "".join(alpha[int(v)] for v in pt_vals)
                            ioc = index_of_coincidence(pt_str)
                            base_str = "".join(alpha[int(v)] for v in base_arr)
                            rec = {
                                "func": fname,
                                "alphabet": aname,
                                "mode": mode,
                                "p": p,
                                "c": c_val,
                                "base": base_str,
                                "cribs": max_sc,
                                "occ": occ,
                                "excess": max_exc,
                                "ioc": ioc,
                                "pt": pt_str,
                            }
                            if max_sc == TOTAL_CRIBS:
                                b2_perfect.append(rec)
                            if (max_sc, max_exc, ioc) > (
                                f_best_crib,
                                f_best_excess,
                                f_best_rec["ioc"] if f_best_rec else -1.0,
                            ):
                                f_best_crib = max_sc
                                f_best_excess = max_exc
                                f_best_rec = rec
                            if (max_sc, max_exc, ioc) > (b2_best_crib, b2_best_excess, b2_best_ioc):
                                b2_best_crib = max_sc
                                b2_best_excess = max_exc
                                b2_best_ioc = ioc
                                b2_best_rec = rec

        b2_by_func[fname] = f_best_rec if f_best_rec else {}

    elapsed = time.perf_counter() - t0
    return {
        "b1_tested": b1_tested,
        "b1_best_crib": b1_best_crib,
        "b1_best_ioc": b1_best_ioc,
        "b1_best_rec": b1_best_rec,
        "b1_perfect": b1_perfect,
        "b2_families_tested": b2_families_tested,
        "b2_best_crib": b2_best_crib,
        "b2_best_excess": b2_best_excess,
        "b2_best_ioc": b2_best_ioc,
        "b2_best_rec": b2_best_rec,
        "b2_perfect": b2_perfect,
        "b2_by_func": b2_by_func,
        "elapsed": elapsed,
    }


# =============================================================================
# Self-Verification on Synthetic Genuine Ciphertexts
# =============================================================================
def verify_implementation() -> None:
    rng = random.Random(2026)
    pt_chars = [STD_ALPHABET[rng.randrange(26)] for _ in range(N_LEN)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    pt = "".join(pt_chars)

    # 1. Verify Outer Columnar -> Inner Trifid
    cube = KRYPTOS_ALPHABET + EXTRA_CHAR
    mid_tri = trifid_encrypt(pt, cube, period=9)
    pi_col = columnar_pi(5, (2, 0, 4, 1, 3))
    ct_tri = "".join(mid_tri[i] for i in pi_col)
    inv_pi = invert_perm(pi_col)
    alpha27_map = {ch: i for i, ch in enumerate(ALPHA27)}
    peeled_tri = [alpha27_map[ct_tri[i]] for i in inv_pi]
    sched_tri = precompute_trifid_crib_schedules([9])[9]
    ok, reason = check_trifid_exact(peeled_tri, sched_tri)
    assert ok, f"Trifid+Columnar exact solver false negative: {reason}"
    assert trifid_decrypt_str(peeled_tri, cube, 9) == pt

    # 2. Verify Outer Matrix Rot -> Inner 2x13 Bifid
    mid_bi = rect_bifid_encrypt(pt, KRYPTOS_ALPHABET, period=11, mode="shift_col", shift=1)
    pi_rot = route_pi(7, 14, grid_routes(7, 14)["rot90_cw"], pad_pos="end")
    ct_bi = "".join(mid_bi[i] for i in pi_rot)
    peeled_bi = [CHAR_TO_ID[ct_bi[i]] for i in invert_perm(pi_rot)]
    sched_bi = rect_bifid_crib_schedule(11, "shift_col", 1)
    ok, reason = check_rect_bifid_exact_2x13(peeled_bi, sched_bi)
    assert ok, f"2x13 Bifid+Matrix exact solver false negative: {reason}"
    assert rect_bifid_decrypt_str(peeled_bi, KRYPTOS_ALPHABET, 11, "shift_col", 1) == pt

    # 3. Verify Part B1 (Quadratic shift) & B2 (Periodic + Fib mask)
    alpha = KRYPTOS_ALPHABET
    amap = ALPHA_IDX["KRYPTOS"]
    pt_vals = np.array([amap[c] for c in pt], dtype=np.int64)
    pos_all = np.arange(N_LEN, dtype=np.int64)

    # Quadratic
    k_quad = (7 * (pos_all ** 2) + 13 * pos_all + 5) % 26
    ct_quad = "".join(alpha[int(v)] for v in _enc_stream(pt_vals, k_quad, "beau"))
    res_q = run_part_b(ct_quad)
    assert res_q["b1_best_crib"] == TOTAL_CRIBS, f"B1 failed: {res_q['b1_best_crib']}"
    assert any(r["a"] == 7 and r["b"] == 13 and r["c"] == 5 and r["mode"] == "beau" and r["alphabet"] == "KRYPTOS" for r in res_q["b1_perfect"])

    # Periodic + Fib mask
    fib = build_position_functions(N_LEN)["fib(i)"]
    base_key = [amap[c] for c in "KRYPTOS"]
    k_fib = (np.array([base_key[i % 7] for i in range(N_LEN)]) + 11 * fib) % 26
    ct_fib = "".join(alpha[int(v)] for v in _enc_stream(pt_vals, k_fib, "vig"))
    res_f = run_part_b(ct_fib)
    assert res_f["b2_best_crib"] == TOTAL_CRIBS, f"B2 failed: {res_f['b2_best_crib']}"
    assert any(r["func"] == "fib(i)" and r["p"] == 7 and r["c"] == 11 and r["base"] == "KRYPTOS" and r["mode"] == "vig" for r in res_f["b2_perfect"])


def main() -> None:
    t_start = time.perf_counter()
    verify_implementation()
    print("[OK] Self-verification passed (Trifid+Col, 2x13Bifid+Matrix, Quadratic, Periodic+Fib).")

    print("\n=== PART A: Transposition x Trifid / 2x13 Bifid 2-Stage ===")
    res_a = run_part_a()
    print(
        f"Unique outer transpositions: {res_a['trans_unique']} "
        f"(col_w2_6={res_a['trans_counts']['col_w2_6']}, "
        f"kw_w7_14={res_a['trans_counts']['kw_w7_14']}, "
        f"matrix_98_100={res_a['trans_counts']['matrix_98_100']})"
    )
    print(
        f"A1. 27-char Trifid (p=3..20,97) exact 27! checks: {res_a['trifid_exact_tested']:,} | "
        f"survivors: {len(res_a['trifid_survivors'])} | reasons: {res_a['trifid_reasons']}"
    )
    if res_a["trifid_survivors"]:
        print(f"    Trifid survivors (first 10): {res_a['trifid_survivors'][:10]}")
    print(
        f"    Trifid fixed-cube sweep: {res_a['trifid_fixed_tested']:,} configs | "
        f"crib_best={res_a['trifid_best_crib']}/{TOTAL_CRIBS}, ioc={res_a['trifid_best_ioc']:.5f}"
    )
    if res_a["trifid_best_rec"]:
        r = res_a["trifid_best_rec"]
        print(f"    Best Trifid: {r['trans']} | {r['cube']} p={r['period']} | pt={r['pt'][:50]}...")

    print(
        f"A2. 2x13 Bifid (p=2..20,97) exact 26! checks: {res_a['bifid_exact_tested']:,} | "
        f"survivors: {len(res_a['bifid_survivors'])} | reasons: {res_a['bifid_reasons']}"
    )
    if res_a["bifid_survivors"]:
        print(f"    2x13 Bifid survivors (first 10): {res_a['bifid_survivors'][:10]}")
    print(
        f"    2x13 Bifid fixed-grid sweep: {res_a['bifid_fixed_tested']:,} configs | "
        f"crib_best={res_a['bifid_best_crib']}/{TOTAL_CRIBS}, ioc={res_a['bifid_best_ioc']:.5f}"
    )
    if res_a["bifid_best_rec"]:
        r = res_a["bifid_best_rec"]
        print(f"    Best 2x13 Bifid: {r['trans']} | {r['grid']} p={r['period']} {r['mode']} | pt={r['pt'][:50]}...")
    print(f"Part A elapsed: {res_a['elapsed']:.2f}s")

    print("\n=== PART B: Nonlinear Position-Function Shifts ===")
    res_b = run_part_b()
    print(
        f"B1. Quadratic K[i]=(a*i^2+b*i+c) mod 26: {res_b['b1_tested']:,} configs | "
        f"24/24 hits: {len(res_b['b1_perfect'])} | "
        f"crib_best={res_b['b1_best_crib']}/{TOTAL_CRIBS}, ioc={res_b['b1_best_ioc']:.5f}"
    )
    if res_b["b1_best_rec"]:
        r = res_b["b1_best_rec"]
        print(
            f"    Best Quadratic: {r['alphabet']} {r['mode']} (a={r['a']}, b={r['b']}, c={r['c']}) | "
            f"pt={r['pt']}"
        )

    print(
        f"B2. Periodic + Nonlinear Mask (p=1..15, c=1..25, 6 funcs x 6 modes): "
        f"{res_b['b2_families_tested']:,} families (exact opt over all 26^p bases) | "
        f"24/24 hits: {len(res_b['b2_perfect'])} | "
        f"crib_best={res_b['b2_best_crib']}/{TOTAL_CRIBS} (excess={res_b['b2_best_excess']}), "
        f"ioc={res_b['b2_best_ioc']:.5f}"
    )
    for fname, rec in res_b["b2_by_func"].items():
        if rec:
            print(
                f"    {fname:14s}: crib={rec['cribs']}/{TOTAL_CRIBS} (p={rec['p']}, occ={rec['occ']}, "
                f"exc={rec['excess']}, c={rec['c']}, {rec['alphabet']} {rec['mode']}, "
                f"base={rec['base']}, ioc={rec['ioc']:.5f})"
            )
    if res_b["b2_best_rec"]:
        r = res_b["b2_best_rec"]
        print(f"    Best B2 pt: {r['pt']}")
    print(f"Part B elapsed: {res_b['elapsed']:.2f}s")

    total_exact_and_configs = (
        res_a["trifid_exact_tested"]
        + res_a["trifid_fixed_tested"]
        + res_a["bifid_exact_tested"]
        + res_a["bifid_fixed_tested"]
        + res_b["b1_tested"]
        + res_b["b2_families_tested"]
    )
    print(f"\n=== SUMMARY ===")
    print(f"Total evaluations: {total_exact_and_configs:,}")
    print(f"Total elapsed: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
