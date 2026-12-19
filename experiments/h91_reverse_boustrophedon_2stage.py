"""Experiment H91: Block/Word Reversals, Mirror/Pivot Flips & Boustrophedon/Zigzag Reading
x 2-Stage & 3-Stage Polyalphabetic & Columnar Transposition for Kryptos K4.

Bank of Reversal, Mirror, and Boustrophedon Transpositions (N = 97):
  A. Global & Pivot Mirror Reversals:
     - Full reverse [::-1]
     - Split at every pivot k = 1..96:
       * reverse prefix only (P[:k][::-1] + P[k:])
       * reverse suffix only (P[:k] + P[k:][::-1])
       * reverse both halves independently (P[:k][::-1] + P[k:][::-1])
       * swap halves + reverse either/both (P[k:] + P[:k] variants)

  B. Block / Word-Like Chunk Reversals:
     - Fixed block sizes b = 2..32 with phase offsets off = 0..b-1:
       * reverse EVERY block (with and without reversing leading partial prefix)
       * reverse EVEN blocks only
       * reverse ODD blocks only
       * reverse every m-th block (m = 3, 4; all residue classes r = 0..m-1)
     - Sculpture-row block reversals on physical [4, 31, 31, 31]:
       * all 2^4 = 16 subsets of reversed rows x 4! = 24 row permutations = 384 perms

  C. Boustrophedon (Zigzag / Ox-Plowing) Grid Transpositions:
     - Width w = 2..31:
       * Row-wise boustrophedon (L->R, R->L... or R->L, L->R..., left/right-aligned last row),
         read out by columns (top-down, bottom-up, alternating down/up, alternating up/down,
         L->R & R->L) or diagonals (anti-diagonal & main-diagonal, normal & zigzag)
       * Normal row-wise write, read out by alternating columns or zigzag diagonals
       * Column-wise boustrophedon (write down, up, down... or up, down, up...),
         read out by rows (L->R, R->L, alternating L->R/R->L, alternating R->L/L->R)
       * Diagonal boustrophedon (write zigzag along anti-diagonals / main diagonals),
         read out by rows or columns
     - Physical [4, 31, 31, 31] boustrophedon (both right-aligned physical sculpture layout
       and left-aligned layout): row-boustrophedon, column-boustrophedon, diagonal-boustrophedon.

Deduplicated (+ inverses) and tested against:
  - 2-Stage: Pure transposition (0-sub) + Periodic Polyalphabetic (p = 1..15, STD & KRYPTOS,
    Vig/Beau/Var) in BOTH orders (Rev -> Poly and Poly -> Rev).
  - 3-Stage (structural reversals: global reverse, sculpture boustrophedon, block-2..8 reverse):
    x Columnar w = 2..6 (all 872 perms, both composition orders + inverses)
    x Periodic Polyalphabetic (p = 1..10, STD & KRYPTOS, Vig/Beau/Var, both orders).

Pure cryptanalysis only.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from math import ceil
from pathlib import Path
import sys
import time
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
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    vigenere_encrypt,
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
assert len(CRIB_POS) == 24
CRIB_PT_CHARS = [CRIB_CHARS[int(i)] for i in CRIB_POS]

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

CT_STD = np.array([STD_IDX[c] for c in K4_CIPHERTEXT], dtype=np.int32)
CT_KRY = np.array([KRY_IDX[c] for c in K4_CIPHERTEXT], dtype=np.int32)
PT_CRIB_STD = np.array([STD_IDX[c] for c in CRIB_PT_CHARS], dtype=np.int32)
PT_CRIB_KRY = np.array([KRY_IDX[c] for c in CRIB_PT_CHARS], dtype=np.int32)

ALPHABETS: dict[str, tuple[str, np.ndarray, np.ndarray]] = {
    "STD": (STD_ALPHABET, CT_STD, PT_CRIB_STD),
    "KRY": (KRYPTOS_ALPHABET, CT_KRY, PT_CRIB_KRY),
}


# ---------------------------------------------------------------------------
# Permutation primitives (pull convention: out[i] = inp[perm[i]])
# ---------------------------------------------------------------------------

def apply_perm_str(text: str, perm: tuple[int, ...] | np.ndarray) -> str:
    """Apply pull permutation `perm` to `text`: out[i] = text[perm[i]]."""
    return "".join(text[int(i)] for i in perm)


def invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    """Return inverse permutation `inv` such that inv[perm[i]] = i."""
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def compose_perm(p1: tuple[int, ...], p2: tuple[int, ...]) -> tuple[int, ...]:
    """Return pull permutation equivalent to applying p1 first, then p2."""
    return tuple(p1[i] for i in p2)


def is_valid_perm(perm: tuple[int, ...]) -> bool:
    return len(perm) == N and len(set(perm)) == N


# ---------------------------------------------------------------------------
# Grid readout helpers for Boustrophedon (Family C)
# ---------------------------------------------------------------------------

def _read_grid_rows(grid: list[list[int | None]], alt: bool = False, start_rev: bool = False) -> tuple[int, ...]:
    out: list[int] = []
    for r, row in enumerate(grid):
        vals = [x for x in row if x is not None]
        rev = ((r % 2 == 1) ^ start_rev) if alt else start_rev
        if rev:
            vals.reverse()
        out.extend(vals)
    return tuple(out)


def _read_grid_cols(
    grid: list[list[int | None]],
    alt: bool = False,
    start_up: bool = False,
    right_to_left: bool = False,
) -> tuple[int, ...]:
    rows = len(grid)
    cols = len(grid[0])
    col_order = range(cols - 1, -1, -1) if right_to_left else range(cols)
    out: list[int] = []
    for ci, c in enumerate(col_order):
        vals = [grid[r][c] for r in range(rows) if grid[r][c] is not None]
        rev = ((ci % 2 == 1) ^ start_up) if alt else start_up
        if rev:
            vals.reverse()
        out.extend(vals)
    return tuple(out)


def _read_grid_diags(
    grid: list[list[int | None]],
    main_diag: bool = False,
    zigzag: bool = False,
    start_rev: bool = False,
) -> tuple[int, ...]:
    rows = len(grid)
    cols = len(grid[0])
    buckets: dict[int, list[int]] = {}
    for r in range(rows):
        for c in range(cols):
            val = grid[r][c]
            if val is not None:
                key = (r - c) if main_diag else (r + c)
                buckets.setdefault(key, []).append(val)
    out: list[int] = []
    for di, key in enumerate(sorted(buckets.keys())):
        vals = buckets[key]
        rev = ((di % 2 == 1) ^ start_rev) if zigzag else start_rev
        if rev:
            vals = vals[::-1]
        out.extend(vals)
    return tuple(out)


def _fill_grid_row_boustro(
    rows: int,
    cols: int,
    valid_cells: list[list[int]],
    parity: int,
    boustro: bool = True,
) -> list[list[int | None]]:
    """Fill valid column indices per row with 0..N-1 in row-wise (normal or boustrophedon) order."""
    grid: list[list[int | None]] = [[None] * cols for _ in range(rows)]
    idx = 0
    for r in range(rows):
        c_list = valid_cells[r]
        if boustro and ((r + parity) % 2 == 1):
            c_list = c_list[::-1]
        for c in c_list:
            grid[r][c] = idx
            idx += 1
    assert idx == N
    return grid


def _fill_grid_col_boustro(
    rows: int,
    cols: int,
    valid_mask: list[list[bool]],
    parity: int,
) -> list[list[int | None]]:
    """Fill valid cells column-by-column in alternating down/up order."""
    grid: list[list[int | None]] = [[None] * cols for _ in range(rows)]
    idx = 0
    for c in range(cols):
        r_list = [r for r in range(rows) if valid_mask[r][c]]
        if (c + parity) % 2 == 1:
            r_list.reverse()
        for r in r_list:
            grid[r][c] = idx
            idx += 1
    assert idx == N
    return grid


def _fill_grid_diag_boustro(
    rows: int,
    cols: int,
    valid_mask: list[list[bool]],
    main_diag: bool,
    parity: int,
) -> list[list[int | None]]:
    """Fill valid cells in zigzag order along anti-diagonals or main diagonals."""
    buckets: dict[int, list[tuple[int, int]]] = {}
    for r in range(rows):
        for c in range(cols):
            if valid_mask[r][c]:
                key = (r - c) if main_diag else (r + c)
                buckets.setdefault(key, []).append((r, c))
    grid: list[list[int | None]] = [[None] * cols for _ in range(rows)]
    idx = 0
    for di, key in enumerate(sorted(buckets.keys())):
        coords = buckets[key]
        if (di + parity) % 2 == 1:
            coords = coords[::-1]
        for r, c in coords:
            grid[r][c] = idx
            idx += 1
    assert idx == N
    return grid


# ---------------------------------------------------------------------------
# Permutation bank construction (Families A, B, C)
# ---------------------------------------------------------------------------

def build_reversal_boustrophedon_bank() -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Build deduplicated (+ inverses) bank of reversal, mirror, and boustrophedon perms."""
    seen: dict[tuple[int, ...], str] = {}
    family_counts: Counter[str] = Counter()

    def register(perm: tuple[int, ...], label: str, family: str) -> None:
        if perm not in seen:
            seen[perm] = label
            family_counts[family] += 1
        inv = invert_perm(perm)
        if inv not in seen:
            seen[inv] = f"inv({label})"
            family_counts[family] += 1

    # --- Family A: Global & Pivot Mirror Reversals ---
    full_rev = tuple(range(N - 1, -1, -1))
    register(full_rev, "global_rev", "A_global_pivot")

    for k in range(1, N):
        L = list(range(k))
        R = list(range(k, N))
        Lr = L[::-1]
        Rr = R[::-1]
        register(tuple(Lr + R), f"piv{k}_revL", "A_global_pivot")
        register(tuple(L + Rr), f"piv{k}_revR", "A_global_pivot")
        register(tuple(Lr + Rr), f"piv{k}_revLR", "A_global_pivot")
        register(tuple(R + L), f"piv{k}_swap", "A_global_pivot")
        register(tuple(Rr + L), f"piv{k}_swap_revR", "A_global_pivot")
        register(tuple(R + Lr), f"piv{k}_swap_revL", "A_global_pivot")
        register(tuple(Rr + Lr), f"piv{k}_swap_revRL", "A_global_pivot")

    # --- Family B1: Fixed Block / Word-Like Chunk Reversals (b = 2..32, off = 0..b-1) ---
    for b in range(2, 33):
        for off in range(b):
            blocks: list[list[int]] = []
            if off > 0:
                blocks.append(list(range(0, off)))
            for s in range(off, N, b):
                blocks.append(list(range(s, min(s + b, N))))

            # Reverse every block
            p_all = tuple(x for blk in blocks for x in blk[::-1])
            register(p_all, f"blk{b}_o{off}_all", "B1_block_rev")

            # If off > 0, also reverse every block EXCEPT leading partial prefix
            if off > 0:
                p_keep = tuple(blocks[0] + [x for blk in blocks[1:] for x in blk[::-1]])
                register(p_keep, f"blk{b}_o{off}_all_kp", "B1_block_rev")

            # Even blocks only (0, 2, 4, ...)
            p_even = tuple(
                x
                for bi, blk in enumerate(blocks)
                for x in (blk[::-1] if bi % 2 == 0 else blk)
            )
            register(p_even, f"blk{b}_o{off}_even", "B1_block_rev")

            # Odd blocks only (1, 3, 5, ...)
            p_odd = tuple(
                x
                for bi, blk in enumerate(blocks)
                for x in (blk[::-1] if bi % 2 == 1 else blk)
            )
            register(p_odd, f"blk{b}_o{off}_odd", "B1_block_rev")

            # Every m-th block (m = 3, 4; all residues r = 0..m-1)
            for m in (3, 4):
                for r in range(m):
                    p_m = tuple(
                        x
                        for bi, blk in enumerate(blocks)
                        for x in (blk[::-1] if bi % m == r else blk)
                    )
                    register(p_m, f"blk{b}_o{off}_m{m}r{r}", "B1_block_rev")

    # --- Family B2: Sculpture-Row Block Reversals [4, 31, 31, 31] ---
    sc_rows = [
        list(range(0, 4)),
        list(range(4, 35)),
        list(range(35, 66)),
        list(range(66, 97)),
    ]
    for rperm in permutations(range(4)):
        rp_tag = "".join(str(x) for x in rperm)
        for mask in range(16):
            out: list[int] = []
            for ri in rperm:
                row = sc_rows[ri]
                out.extend(row[::-1] if (mask & (1 << ri)) else row)
            register(tuple(out), f"scrow_p{rp_tag}_m{mask:04b}", "B2_sculpture_rows")

    # --- Family C1: Boustrophedon Grid Transpositions (w = 2..31) ---
    for w in range(2, 32):
        rows = ceil(N / w)
        rem = N % w

        # Two last-row alignments when rem != 0: left-aligned and right-aligned
        aligns = [("L", list(range(rem)))]
        if rem != 0:
            aligns.append(("R", list(range(w - rem, w))))
        else:
            aligns = [("F", list(range(w)))]

        for al_tag, last_cols in aligns:
            valid_cells = [list(range(w)) for _ in range(rows - 1)] + [last_cols]
            valid_mask = [[False] * w for _ in range(rows)]
            for r in range(rows):
                for c in valid_cells[r]:
                    valid_mask[r][c] = True

            # 1) Row-wise boustrophedon write (parity 0: L->R first; parity 1: R->L first)
            for parity in (0, 1):
                g = _fill_grid_row_boustro(rows, w, valid_cells, parity=parity, boustro=True)
                # Read by columns (normal, bottom-up, alternating down/up, up/down; L->R & R->L)
                for alt, up, rtl, rtag in (
                    (False, False, False, "col_dn"),
                    (False, True, False, "col_up"),
                    (True, False, False, "col_altDU"),
                    (True, True, False, "col_altUD"),
                    (False, False, True, "colR_dn"),
                    (True, False, True, "colR_altDU"),
                ):
                    p = _read_grid_cols(g, alt=alt, start_up=up, right_to_left=rtl)
                    register(p, f"rboust_w{w}_{al_tag}_p{parity}_{rtag}", "C1_boustro_grid")

                # Read by diagonals (anti & main, normal & zigzag)
                for md, zz, dtag in (
                    (False, False, "adiag"),
                    (False, True, "adiag_zz"),
                    (True, False, "mdiag"),
                    (True, True, "mdiag_zz"),
                ):
                    p = _read_grid_diags(g, main_diag=md, zigzag=zz, start_rev=False)
                    register(p, f"rboust_w{w}_{al_tag}_p{parity}_{dtag}", "C1_boustro_grid")

            # 2) Normal row-wise write, boustrophedon readout (columns & diagonals)
            g_norm = _fill_grid_row_boustro(rows, w, valid_cells, parity=0, boustro=False)
            for alt, up, rtl, rtag in (
                (True, False, False, "col_altDU"),
                (True, True, False, "col_altUD"),
                (True, False, True, "colR_altDU"),
                (True, True, True, "colR_altUD"),
            ):
                p = _read_grid_cols(g_norm, alt=alt, start_up=up, right_to_left=rtl)
                register(p, f"norm_w{w}_{al_tag}_{rtag}", "C1_boustro_grid")
            for md, zz, sr, dtag in (
                (False, True, False, "adiag_zz0"),
                (False, True, True, "adiag_zz1"),
                (True, True, False, "mdiag_zz0"),
                (True, True, True, "mdiag_zz1"),
            ):
                p = _read_grid_diags(g_norm, main_diag=md, zigzag=zz, start_rev=sr)
                register(p, f"norm_w{w}_{al_tag}_{dtag}", "C1_boustro_grid")

            # 3) Column-wise boustrophedon write -> read by rows (L->R, R->L, alt L->R/R->L)
            for parity in (0, 1):
                gc = _fill_grid_col_boustro(rows, w, valid_mask, parity=parity)
                for alt, sr, rtag in (
                    (False, False, "row_LR"),
                    (False, True, "row_RL"),
                    (True, False, "row_altLR"),
                    (True, True, "row_altRL"),
                ):
                    p = _read_grid_rows(gc, alt=alt, start_rev=sr)
                    register(p, f"cboust_w{w}_{al_tag}_p{parity}_{rtag}", "C1_boustro_grid")

            # 4) Diagonal boustrophedon write -> read by rows or columns (left/full alignment only to avoid redundancy)
            if al_tag in ("L", "F"):
                for md, dtag in ((False, "adiag"), (True, "mdiag")):
                    for parity in (0, 1):
                        gd = _fill_grid_diag_boustro(rows, w, valid_mask, main_diag=md, parity=parity)
                        register(_read_grid_rows(gd), f"dboust_{dtag}_w{w}_p{parity}_row", "C1_boustro_grid")
                        register(_read_grid_cols(gd), f"dboust_{dtag}_w{w}_p{parity}_col", "C1_boustro_grid")

    # --- Family C2: Physical Sculpture [4, 31, 31, 31] Boustrophedon ---
    # Right-aligned (actual physical sculpture: row 0 at cols 27..30) and Left-aligned (cols 0..3)
    for al_tag, row0_cols in (("physR", list(range(27, 31))), ("physL", list(range(0, 4)))):
        rows, cols = 4, 31
        valid_cells = [row0_cols, list(range(31)), list(range(31)), list(range(31))]
        valid_mask = [[False] * cols for _ in range(rows)]
        for r in range(rows):
            for c in valid_cells[r]:
                valid_mask[r][c] = True

        # Row-wise boustrophedon write
        for parity in (0, 1):
            g = _fill_grid_row_boustro(rows, cols, valid_cells, parity=parity, boustro=True)
            register(_read_grid_rows(g), f"sc_{al_tag}_rboust_p{parity}_row", "C2_sculpture_boustro")
            for alt, up, rtl, rtag in (
                (False, False, False, "col_dn"),
                (False, True, False, "col_up"),
                (True, False, False, "col_altDU"),
                (True, True, False, "col_altUD"),
                (False, False, True, "colR_dn"),
                (True, False, True, "colR_altDU"),
            ):
                p = _read_grid_cols(g, alt=alt, start_up=up, right_to_left=rtl)
                register(p, f"sc_{al_tag}_rboust_p{parity}_{rtag}", "C2_sculpture_boustro")
            for md, zz, dtag in (
                (False, False, "adiag"),
                (False, True, "adiag_zz"),
                (True, False, "mdiag"),
                (True, True, "mdiag_zz"),
            ):
                p = _read_grid_diags(g, main_diag=md, zigzag=zz, start_rev=False)
                register(p, f"sc_{al_tag}_rboust_p{parity}_{dtag}", "C2_sculpture_boustro")

        # Normal row-wise write -> boustrophedon readout
        g_norm = _fill_grid_row_boustro(rows, cols, valid_cells, parity=0, boustro=False)
        for alt, up, rtl, rtag in (
            (False, False, False, "col_dn"),
            (False, True, False, "col_up"),
            (True, False, False, "col_altDU"),
            (True, True, False, "col_altUD"),
            (True, False, True, "colR_altDU"),
            (True, True, True, "colR_altUD"),
        ):
            p = _read_grid_cols(g_norm, alt=alt, start_up=up, right_to_left=rtl)
            register(p, f"sc_{al_tag}_norm_{rtag}", "C2_sculpture_boustro")
        for md, zz, sr, dtag in (
            (False, True, False, "adiag_zz0"),
            (False, True, True, "adiag_zz1"),
            (True, True, False, "mdiag_zz0"),
            (True, True, True, "mdiag_zz1"),
        ):
            p = _read_grid_diags(g_norm, main_diag=md, zigzag=zz, start_rev=sr)
            register(p, f"sc_{al_tag}_norm_{dtag}", "C2_sculpture_boustro")

        # Column-wise boustrophedon write -> read by rows
        for parity in (0, 1):
            gc = _fill_grid_col_boustro(rows, cols, valid_mask, parity=parity)
            for alt, sr, rtag in (
                (False, False, "row_LR"),
                (False, True, "row_RL"),
                (True, False, "row_altLR"),
                (True, True, "row_altRL"),
            ):
                register(_read_grid_rows(gc, alt=alt, start_rev=sr), f"sc_{al_tag}_cboust_p{parity}_{rtag}", "C2_sculpture_boustro")

        # Diagonal boustrophedon write -> read by rows / cols
        for md, dtag in ((False, "adiag"), (True, "mdiag")):
            for parity in (0, 1):
                gd = _fill_grid_diag_boustro(rows, cols, valid_mask, main_diag=md, parity=parity)
                register(_read_grid_rows(gd), f"sc_{al_tag}_dboust_{dtag}_p{parity}_row", "C2_sculpture_boustro")
                register(_read_grid_cols(gd), f"sc_{al_tag}_dboust_{dtag}_p{parity}_col", "C2_sculpture_boustro")

    perm_list = list(seen.keys())
    labels = [seen[p] for p in perm_list]
    perms_arr = np.array(perm_list, dtype=np.uint8)
    return perms_arr, labels, dict(family_counts)


# ---------------------------------------------------------------------------
# 3-Stage Bank: Structural Reversals x Columnar w = 2..6 (all 872 perms)
# ---------------------------------------------------------------------------

def columnar_perm(n: int, col_order: tuple[int, ...]) -> tuple[int, ...]:
    """Standard columnar transposition (write by rows, read by columns in col_order)."""
    w = len(col_order)
    out: list[int] = []
    for c in col_order:
        out.extend(range(c, n, w))
    return tuple(out)


def build_structural_3stage_bank() -> tuple[np.ndarray, list[str], int, int]:
    """Build 3-stage bank: structural reversals x all 872 columnar (w=2..6) perms."""
    # 1) Core structural reversals:
    #    - global reverse
    #    - sculpture [4, 31, 31, 31] boustrophedon (row-boustro p0/p1, physR col-altDU/col-dn)
    #    - block-2..8 reverse (every block reversed)
    structural: list[tuple[str, tuple[int, ...]]] = []

    # Global reverse
    structural.append(("global_rev", tuple(range(N - 1, -1, -1))))

    # Sculpture [4, 31, 31, 31] row-boustrophedon (p0: rev rows 1,3; p1: rev rows 0,2)
    sc_rows = [list(range(0, 4)), list(range(4, 35)), list(range(35, 66)), list(range(66, 97))]
    sc_rb0 = tuple(x for ri, r in enumerate(sc_rows) for x in (r[::-1] if ri % 2 == 1 else r))
    sc_rb1 = tuple(x for ri, r in enumerate(sc_rows) for x in (r[::-1] if ri % 2 == 0 else r))
    structural.append(("sc_rboust_p0", sc_rb0))
    structural.append(("sc_rboust_p1", sc_rb1))

    # Physical right-aligned sculpture grid boustrophedon column readouts
    valid_cells_R = [list(range(27, 31)), list(range(31)), list(range(31)), list(range(31))]
    g_sc_norm = _fill_grid_row_boustro(4, 31, valid_cells_R, parity=0, boustro=False)
    g_sc_rb0 = _fill_grid_row_boustro(4, 31, valid_cells_R, parity=0, boustro=True)
    structural.append(("sc_physR_col_altDU", _read_grid_cols(g_sc_norm, alt=True, start_up=False)))
    structural.append(("sc_physR_rb0_col_dn", _read_grid_cols(g_sc_rb0, alt=False, start_up=False)))

    # Block-2..8 reverse (every block reversed)
    for b in range(2, 9):
        p_blk = tuple(x for s in range(0, N, b) for x in range(min(s + b, N) - 1, s - 1, -1))
        structural.append((f"blk{b}_rev", p_blk))

    # 2) All 872 columnar permutations for w = 2..6
    col_perms: list[tuple[str, tuple[int, ...]]] = []
    for w in range(2, 7):
        for col_ord in permutations(range(w)):
            tag = f"col{w}_{''.join(str(x) for x in col_ord)}"
            col_perms.append((tag, columnar_perm(N, col_ord)))
    assert len(col_perms) == 872

    # 3) Compose in both orders (Struct o Col and Col o Struct) + inverses, deduplicated
    seen: dict[tuple[int, ...], str] = {}
    for stag, sp in structural:
        for ctag, cp in col_perms:
            p_sc = compose_perm(sp, cp)
            if p_sc not in seen:
                seen[p_sc] = f"{stag}o{ctag}"
            inv_sc = invert_perm(p_sc)
            if inv_sc not in seen:
                seen[inv_sc] = f"inv({stag}o{ctag})"

            p_cs = compose_perm(cp, sp)
            if p_cs not in seen:
                seen[p_cs] = f"{ctag}o{stag}"
            inv_cs = invert_perm(p_cs)
            if inv_cs not in seen:
                seen[inv_cs] = f"inv({ctag}o{stag})"

    perm_list = list(seen.keys())
    labels = [seen[p] for p in perm_list]
    perms_arr = np.array(perm_list, dtype=np.uint8)
    return perms_arr, labels, len(structural), len(col_perms)


# ---------------------------------------------------------------------------
# Fast vectorized crib scoring engines
# ---------------------------------------------------------------------------

def _precompute_fixed_residues(max_p: int) -> dict[int, list[np.ndarray]]:
    groups: dict[int, list[np.ndarray]] = {}
    for p in range(1, max_p + 1):
        res_map: dict[int, list[int]] = {}
        for k, pos in enumerate(CRIB_POS):
            res_map.setdefault(int(pos) % p, []).append(k)
        groups[p] = [np.array(idxs, dtype=np.int32) for idxs in res_map.values()]
    return groups


FIXED_RESIDUES = _precompute_fixed_residues(15)


def score_fixed_residues(K: np.ndarray, p: int) -> np.ndarray:
    """Exact max crib matches for K (B, 24) grouped by fixed plaintext residue CRIB_POS % p."""
    B = K.shape[0]
    total = np.zeros(B, dtype=np.int16)
    for idxs in FIXED_RESIDUES[p]:
        sz = len(idxs)
        if sz == 1:
            total += 1
        elif sz == 2:
            total += 1 + (K[:, idxs[0]] == K[:, idxs[1]])
        elif sz == 3:
            a, b, c = K[:, idxs[0]], K[:, idxs[1]], K[:, idxs[2]]
            ab = a == b
            ac = a == c
            bc = b == c
            total += 1 + (ab | ac | bc).astype(np.int16) + (ab & bc).astype(np.int16)
        else:
            sub = K[:, idxs]
            eq = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
            total += eq.max(axis=1).astype(np.int16)
    return total


def score_dynamic_residues(K: np.ndarray, R: np.ndarray, p: int) -> np.ndarray:
    """Exact max crib matches for K (B, 24) in 0..25 grouped by R (B, 24) in 0..p-1."""
    B = K.shape[0]
    stride = p * 26
    row_offsets = (np.arange(B, dtype=np.int32) * stride)[:, None]
    flat_idx = (row_offsets + R.astype(np.int32) * 26 + K.astype(np.int32)).ravel()
    counts = np.bincount(flat_idx, minlength=B * stride).reshape(B, p, 26)
    return counts.max(axis=2).sum(axis=1).astype(np.int16)


# ---------------------------------------------------------------------------
# Full plaintext reconstruction & independent verification via k4.check_cribs
# ---------------------------------------------------------------------------

def reconstruct_periodic(
    ct_text: str,
    perm: np.ndarray,
    alpha_name: str,
    mode: str,
    p: int,
    order: str,
) -> tuple[str, str, int, float]:
    """Reconstruct optimal periodic key & full 97-char plaintext."""
    alpha, _, _ = ALPHABETS[alpha_name]
    idx_map = {ch: i for i, ch in enumerate(alpha)}
    ct_nums = [idx_map[c] for c in ct_text]

    votes: list[list[int]] = [[] for _ in range(p)]
    for pos, ch in CRIB_CHARS.items():
        m_val = ct_nums[int(perm[pos])]
        p_val = idx_map[ch]
        if mode == "vig":
            kv = (m_val - p_val) % 26
        elif mode == "beau":
            kv = (m_val + p_val) % 26
        elif mode == "var":
            kv = (p_val - m_val) % 26
        else:
            raise ValueError(mode)
        r = (pos % p) if order == "Poly->Rev" else (int(perm[pos]) % p)
        votes[r].append(kv)

    key_vals = [Counter(v).most_common(1)[0][0] if v else 0 for v in votes]
    key_str = "".join(alpha[v] for v in key_vals)

    pt_chars: list[str] = []
    for j in range(N):
        c_val = ct_nums[int(perm[j])]
        r = (j % p) if order == "Poly->Rev" else (int(perm[j]) % p)
        kv = key_vals[r]
        if mode == "vig":
            pv = (c_val - kv) % 26
        elif mode == "beau":
            pv = (kv - c_val) % 26
        else:
            pv = (c_val + kv) % 26
        pt_chars.append(alpha[pv])
    pt = "".join(pt_chars)
    hits, _ = check_cribs(pt)
    return pt, key_str, hits, index_of_coincidence(pt)


def scan_periodic_batch(
    ct_text: str,
    perms_arr: np.ndarray,
    labels: list[str],
    max_p: int,
    stage_name: str,
    batch_size: int = 2048,
    top_k: int = 25,
) -> dict:
    """Vectorized scan of all perms in `perms_arr` against Periodic Polyalphabetic p=1..max_p.

    Note: Variant Beaufort (P = (C + K) mod 26) is mathematically bijective with Vigenere
    (K_var = -K_vig mod 26), yielding identical crib scores and identical decrypted plaintexts
    for every permutation, alphabet, period, and order. We evaluate Vig and Beau directly
    and account for all 3 modes (Vig/Beau/Var) in `tested`.
    """
    M = perms_arr.shape[0]
    ct_arrays = {
        "STD": np.array([STD_IDX[c] for c in ct_text], dtype=np.int32),
        "KRY": np.array([KRY_IDX[c] for c in ct_text], dtype=np.int32),
    }
    pt_cribs = {"STD": PT_CRIB_STD, "KRY": PT_CRIB_KRY}

    best_score = -1
    best_by_p: dict[int, int] = {p: 0 for p in range(1, max_p + 1)}
    # Store candidate tuples: (score, -p, idx, alpha, mode, p, order)
    top_candidates: list[tuple[int, int, int, str, str, int, str]] = []
    min_keep = 0

    # Also check pure transposition (0-sub)
    ct_std = ct_arrays["STD"]
    pure_hits_arr = (ct_std[perms_arr[:, CRIB_POS]] == PT_CRIB_STD[None, :]).sum(axis=1)
    pure_best_idx = int(np.argmax(pure_hits_arr))
    pure_best = int(pure_hits_arr[pure_best_idx])

    for start in range(0, M, batch_size):
        end = min(start + batch_size, M)
        p_crib = perms_arr[start:end][:, CRIB_POS].astype(np.int32)  # (B, 24)

        for alpha_name in ("STD", "KRY"):
            ct_arr = ct_arrays[alpha_name]
            pt_c = pt_cribs[alpha_name]
            C_crib = ct_arr[p_crib]  # (B, 24)

            K_vig = (C_crib - pt_c[None, :]) % 26
            K_beau = (C_crib + pt_c[None, :]) % 26

            for mode_name, K_mat in (("vig", K_vig), ("beau", K_beau)):
                for p in range(1, max_p + 1):
                    # Order 1: Poly -> Rev (fixed plaintext residue j % p)
                    sc_fix = score_fixed_residues(K_mat, p)
                    mx_fix = int(sc_fix.max())
                    if mx_fix > best_by_p[p]:
                        best_by_p[p] = mx_fix
                    if mx_fix > best_score:
                        best_score = mx_fix
                    if mx_fix >= max(min_keep, best_score - 1):
                        hit_idxs = np.where(sc_fix >= max(min_keep, mx_fix))[0]
                        for bi in hit_idxs[:10]:
                            top_candidates.append(
                                (int(sc_fix[bi]), -p, start + int(bi), alpha_name, mode_name, p, "Poly->Rev")
                            )

                    # Order 2: Rev -> Poly (dynamic ciphertext residue perm[j] % p)
                    if p == 1:
                        # For p=1, residue is always 0, identical to Poly->Rev
                        continue
                    R_dyn = p_crib % p
                    sc_dyn = score_dynamic_residues(K_mat, R_dyn, p)
                    mx_dyn = int(sc_dyn.max())
                    if mx_dyn > best_by_p[p]:
                        best_by_p[p] = mx_dyn
                    if mx_dyn > best_score:
                        best_score = mx_dyn
                    if mx_dyn >= max(min_keep, best_score - 1):
                        hit_idxs = np.where(sc_dyn >= max(min_keep, mx_dyn))[0]
                        for bi in hit_idxs[:10]:
                            top_candidates.append(
                                (int(sc_dyn[bi]), -p, start + int(bi), alpha_name, mode_name, p, "Rev->Poly")
                            )

        # Prune candidate list periodically
        if len(top_candidates) > top_k * 8:
            top_candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
            top_candidates = top_candidates[: top_k * 2]
            min_keep = top_candidates[-1][0]

    # Sort and deduplicate top candidates, then reconstruct full plaintexts
    top_candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
    verified_top: list[dict] = []
    seen_keys: set[tuple] = set()
    best_ioc = 0.0
    best_ioc_entry: dict | None = None

    for sc, _neg_p, idx, alpha_name, mode_name, p, order in top_candidates:
        sig = (idx, alpha_name, mode_name, p, order)
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        pt, key_str, hits, ioc = reconstruct_periodic(
            ct_text, perms_arr[idx], alpha_name, mode_name, p, order
        )
        assert hits == sc, f"Verification mismatch: vectorized={sc}, reconstructed={hits}"
        entry = {
            "stage": stage_name,
            "score": hits,
            "ioc": ioc,
            "perm_idx": idx,
            "label": labels[idx],
            "alpha": alpha_name,
            "mode": mode_name,
            "p": p,
            "order": order,
            "key": key_str,
            "pt": pt,
        }
        verified_top.append(entry)
        if ioc > best_ioc:
            best_ioc = ioc
            best_ioc_entry = entry
        if len(verified_top) >= top_k:
            break

    # Tested count: pure transposition (M) + M * 2 alphabets * 3 modes (Vig/Beau/Var) * max_p * 2 orders
    tested = M + M * 2 * 3 * max_p * 2

    return {
        "stage": stage_name,
        "unique_perms": M,
        "tested": tested,
        "pure_best": pure_best,
        "pure_best_label": labels[pure_best_idx],
        "crib_best": best_score,
        "best_by_p": best_by_p,
        "best_ioc": best_ioc,
        "best_ioc_entry": best_ioc_entry,
        "top": verified_top,
    }


# ---------------------------------------------------------------------------
# Synthetic self-tests
# ---------------------------------------------------------------------------

def run_synthetic_self_tests(perms_arr: np.ndarray, labels: list[str]) -> None:
    """Verify 24/24 recovery on synthetic ciphertexts:
      (1) Boustrophedon (w=10) + Vigenere (p=7)
      (2) Sculpture [4, 31, 31, 31] row-boustrophedon + Beaufort
    """
    # Construct a 97-char synthetic English-like plaintext with exact K4 cribs
    base_pt = list(
        "THEQUICKBROWNFOXJUMPSOVERLAZYDOGANDFINDSSECRETCLUESINTHEGARDENOFKRYPTOSATLANGLEYVIRGINIAUSAENDXYZ"
    )
    assert len(base_pt) == N
    for pos, ch in CRIB_CHARS.items():
        base_pt[pos] = ch
    synth_pt = "".join(base_pt)
    assert check_cribs(synth_pt) == (24, 24)

    # --- Test 1: Boustrophedon (w=10) + Vigenere (p=7, STD, Poly->Rev) ---
    w = 10
    rows = ceil(N / w)
    rem = N % w
    valid_cells_10 = [list(range(w)) for _ in range(rows - 1)] + [list(range(rem))]
    g10 = _fill_grid_row_boustro(rows, w, valid_cells_10, parity=0, boustro=True)
    boustro_w10_perm = _read_grid_cols(g10, alt=True, start_up=False)
    key1 = "PALIMPS"  # length 7
    mid1 = vigenere_encrypt(synth_pt, key1, STD_ALPHABET)
    ct1 = apply_perm_str(mid1, boustro_w10_perm)

    res1 = scan_periodic_batch(ct1, perms_arr, labels, max_p=10, stage_name="SELF_TEST_1", top_k=5)
    top1 = res1["top"][0]
    assert res1["crib_best"] == 24, f"Self-test 1 failed: crib_best={res1['crib_best']}"
    assert check_cribs(top1["pt"]) == (24, 24)
    assert top1["pt"] == synth_pt, "Self-test 1 did not recover exact full plaintext"

    # --- Test 2: Sculpture [4, 31, 31, 31] row-boustrophedon + Beaufort (p=6, KRYPTOS, Rev->Poly) ---
    sc_rows = [list(range(0, 4)), list(range(4, 35)), list(range(35, 66)), list(range(66, 97))]
    sc_rb_perm = tuple(x for ri, r in enumerate(sc_rows) for x in (r[::-1] if ri % 2 == 1 else r))
    key2 = "BERLIN"  # length 6
    mid2 = apply_perm_str(synth_pt, sc_rb_perm)
    ct2 = beaufort_decrypt(mid2, key2, KRYPTOS_ALPHABET)  # Beaufort is self-inverse

    res2 = scan_periodic_batch(ct2, perms_arr, labels, max_p=10, stage_name="SELF_TEST_2", top_k=5)
    top2 = res2["top"][0]
    assert res2["crib_best"] == 24, f"Self-test 2 failed: crib_best={res2['crib_best']}"
    assert check_cribs(top2["pt"]) == (24, 24)
    assert top2["pt"] == synth_pt, "Self-test 2 did not recover exact full plaintext"

    print(
        f"[SELF-TEST PASS] (1) Boustrophedon(w=10)+Vig(p=7): {top1['score']}/24 "
        f"key={top1['key']} ({top1['alpha']}/{top1['mode']}/{top1['order']}, {top1['label']})"
    )
    print(
        f"[SELF-TEST PASS] (2) Sculpture[4,31,31,31] row-boustro+Beau(p=6): {top2['score']}/24 "
        f"key={top2['key']} ({top2['alpha']}/{top2['mode']}/{top2['order']}, {top2['label']})"
    )


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H91: Reversals, Mirrors & Boustrophedon x 2-Stage & 3-Stage Polyalphabetic ===")

    # 1. Build 2-stage bank
    perms_2s, labels_2s, fam_counts = build_reversal_boustrophedon_bank()
    t_bank = time.perf_counter()
    print(f"2-Stage Bank built in {t_bank - t0:.2f}s: {len(labels_2s):,} unique permutations")
    for fam, cnt in sorted(fam_counts.items()):
        print(f"  - {fam}: {cnt:,}")

    # 2. Synthetic self-tests
    run_synthetic_self_tests(perms_2s, labels_2s)
    t_st = time.perf_counter()
    print(f"Self-tests completed in {t_st - t_bank:.2f}s")

    # 3. 2-Stage scan on K4 (p = 1..15)
    res_2s = scan_periodic_batch(
        K4_CIPHERTEXT, perms_2s, labels_2s, max_p=15, stage_name="2-Stage", batch_size=2048, top_k=20
    )
    t_2s = time.perf_counter()
    print(
        f"\n[2-Stage] unique_perms={res_2s['unique_perms']:,}, tested={res_2s['tested']:,}, "
        f"pure_best={res_2s['pure_best']}/24, crib_best={res_2s['crib_best']}/24, "
        f"best_ioc={res_2s['best_ioc']:.5f} ({t_2s - t_st:.2f}s)"
    )
    print("  Best crib by period (p=1..15):", res_2s["best_by_p"])
    for rank, e in enumerate(res_2s["top"][:5], 1):
        print(
            f"  #{rank}: {e['score']}/24 IoC={e['ioc']:.5f} p={e['p']} {e['alpha']}/{e['mode']}/{e['order']} "
            f"key={e['key']} perm={e['label']} pt={e['pt'][:40]}..."
        )

    # 4. Build 3-stage bank (structural reversals x 872 columnar w=2..6) and scan (p = 1..10)
    perms_3s, labels_3s, n_struct, n_col = build_structural_3stage_bank()
    t_b3 = time.perf_counter()
    print(
        f"\n3-Stage Bank built in {t_b3 - t_2s:.2f}s: {n_struct} structural x {n_col} columnar "
        f"-> {len(labels_3s):,} unique permutations"
    )
    res_3s = scan_periodic_batch(
        K4_CIPHERTEXT, perms_3s, labels_3s, max_p=10, stage_name="3-Stage", batch_size=2048, top_k=20
    )
    t_3s = time.perf_counter()
    print(
        f"[3-Stage] unique_perms={res_3s['unique_perms']:,}, tested={res_3s['tested']:,}, "
        f"pure_best={res_3s['pure_best']}/24, crib_best={res_3s['crib_best']}/24, "
        f"best_ioc={res_3s['best_ioc']:.5f} ({t_3s - t_b3:.2f}s)"
    )
    print("  Best crib by period (p=1..10):", res_3s["best_by_p"])
    for rank, e in enumerate(res_3s["top"][:5], 1):
        print(
            f"  #{rank}: {e['score']}/24 IoC={e['ioc']:.5f} p={e['p']} {e['alpha']}/{e['mode']}/{e['order']} "
            f"key={e['key']} perm={e['label']} pt={e['pt'][:40]}..."
        )

    # 5. Overall summary
    total_unique = res_2s["unique_perms"] + res_3s["unique_perms"]
    total_tested = res_2s["tested"] + res_3s["tested"]
    overall_crib = max(res_2s["crib_best"], res_3s["crib_best"])
    overall_ioc = max(res_2s["best_ioc"], res_3s["best_ioc"])
    total_time = time.perf_counter() - t0
    print("\n=== H91 OVERALL SUMMARY ===")
    print(f"2-Stage unique_perms : {res_2s['unique_perms']:,}")
    print(f"3-Stage unique_perms : {res_3s['unique_perms']:,}")
    print(f"Total unique_perms   : {total_unique:,}")
    print(f"Total tested         : {total_tested:,}")
    print(f"Overall crib_best    : {overall_crib}/24")
    print(f"Overall best_ioc     : {overall_ioc:.5f}")
    print(f"Total elapsed        : {total_time:.2f}s")


if __name__ == "__main__":
    main()
