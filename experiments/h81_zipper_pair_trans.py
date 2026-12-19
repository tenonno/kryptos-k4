"""Experiment H81: Front-Back Zipper & Multi-Char Chunk (Digram/Trigram) Transpositions
x Periodic Polyalphabetic & Autokey for Kryptos K4.

Two untouched transposition families operating on 97 characters:
  A. Front-Back Zipper / Center-Outward / Alternating-End Permutations:
     - zipper_fb: [0, 96, 1, 95, 2, 94, ...]
     - zipper_bf: [96, 0, 95, 1, 94, 2, ...]
     - center_out+: [48, 49, 47, 50, 46, ...]
     - center_out-: [48, 47, 49, 46, 50, ...]
     - k-block zippers: take m from front, m from back (m = 2..12, front/back-first x fwd/rev back block)
     - Every zipper iterated 1..48 times (both fwd and inv).

  B. Multi-Char Chunk Transpositions (moving 2-char pairs or 3-char trigrams as intact units):
     - Split 97 chars into 48 pairs + 1 (singleton at start or end) or 32 trigrams + 1 (at start or end).
     - Apply to the unit sequence (with optional internal chunk reversal, both fwd and inv):
       * Columnar Transposition: w = 2..6 (all w! perms) + Kryptos keywords w = 7..14
       * Rail Fence: rails = 2..12 (all cycle offsets)
       * Matrix Rotations / Dihedral Symmetries / Snakes / Spirals:
         U=48: 6x8, 8x6, 4x12, 12x4, 3x16, 16x3, 2x24, 24x2
         U=32: 4x8, 8x4, 2x16, 16x2

Every unique 97-char permutation is tested against:
  - Pure transposition (0-sub)
  - Periodic Polyalphabetic (p = 1..15, STD/KRYPTOS x Vig/Beau/Var, Sub->Trans & Trans->Sub)
  - Plaintext Autokey (L = 1..10, STD/KRYPTOS x Vig/Beau/Var, Sub->Trans & Trans->Sub)
  - Ciphertext Autokey (L = 1..10, STD/KRYPTOS x Vig/Beau/Var, Sub->Trans & Trans->Sub)

Pure cryptanalysis only.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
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
    check_cribs,
    index_of_coincidence,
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


def iterate_perm(base: tuple[int, ...], max_iter: int = 48) -> list[tuple[int, tuple[int, ...]]]:
    """Return [(t, base^t) for t in 1..max_iter], stopping early if identity is reached."""
    ident = tuple(range(len(base)))
    out: list[tuple[int, tuple[int, ...]]] = []
    cur = base
    for t in range(1, max_iter + 1):
        out.append((t, cur))
        if cur == ident:
            break
        cur = compose_perm(cur, base)
    return out


# ---------------------------------------------------------------------------
# Family A: Front-Back Zipper / Center-Outward / k-Block Zipper Permutations
# ---------------------------------------------------------------------------

def zipper_fb(n: int) -> tuple[int, ...]:
    """Front-back alternating zipper: [0, n-1, 1, n-2, 2, n-3, ...]."""
    lo, hi = 0, n - 1
    out: list[int] = []
    while lo < hi:
        out.append(lo)
        out.append(hi)
        lo += 1
        hi -= 1
    if lo == hi:
        out.append(lo)
    return tuple(out)


def zipper_bf(n: int) -> tuple[int, ...]:
    """Back-front alternating zipper: [n-1, 0, n-2, 1, n-3, 2, ...]."""
    lo, hi = 0, n - 1
    out: list[int] = []
    while lo < hi:
        out.append(hi)
        out.append(lo)
        lo += 1
        hi -= 1
    if lo == hi:
        out.append(lo)
    return tuple(out)


def center_out(n: int, right_first: bool = True) -> tuple[int, ...]:
    """Center-outward permutation on odd n: [mid, mid+1, mid-1, ...] or [mid, mid-1, mid+1, ...]."""
    mid = n // 2
    out: list[int] = [mid]
    for d in range(1, mid + 1):
        if right_first:
            if mid + d < n:
                out.append(mid + d)
            if mid - d >= 0:
                out.append(mid - d)
        else:
            if mid - d >= 0:
                out.append(mid - d)
            if mid + d < n:
                out.append(mid + d)
    return tuple(out)


def k_block_zipper(
    n: int,
    m: int,
    back_first: bool = False,
    reverse_back: bool = False,
) -> tuple[int, ...]:
    """Alternating-end k-block zipper: take m chars from front, m chars from back."""
    lo, hi = 0, n
    out: list[int] = []
    turn_back = back_first
    while lo < hi:
        take = min(m, hi - lo)
        if not turn_back:
            out.extend(range(lo, lo + take))
            lo += take
        else:
            block = list(range(hi - take, hi))
            if reverse_back:
                block.reverse()
            out.extend(block)
            hi -= take
        turn_back = not turn_back
    return tuple(out)


# ---------------------------------------------------------------------------
# Family B: Multi-Char Chunk Transpositions (48 pairs + 1, 32 trigrams + 1)
# ---------------------------------------------------------------------------

KRYPTOS_KEYWORDS_W7_14: list[str] = [
    # w = 7
    "KRYPTOS", "SANBORN", "SCHEIDT", "LANGLEY", "WEBSTER",
    "COMPASS", "SHADING", "ABSENCE", "CHAMBER", "DOORWAY",
    "PASSAGE", "MYSTERY", "CIPHERS", "DECRYPT", "CANDLES",
    # w = 8
    "ABSCISSA", "LAYERTWO", "IQLUSION", "MAGNETIC", "CYRILLIC",
    "POSITION", "VIGENERE", "BEAUFORT", "IDBYROWS", "TREASURE",
    # w = 9
    "LODESTONE", "ANTIPODES", "PROJECTOR", "INVISIBLE", "WONDERFUL",
    "CLOCKWORK", "TREMBLING", "ALEXANDER", "LONGITUDE", "NORTHEAST",
    # w = 10
    "PALIMPSEST", "DESPARATLY", "BERLINWALL", "WORLDCLOCK", "COORDINATE",
    # w = 11
    "BERLINCLOCK", "WELTZEITUHR", "UNDERGRUUND", "TUTANKHAMEN",
    "BRANDENBURG", "LUCIDMEMORY",
    # w = 12
    "SHADOWFORCES", "HOWARDCARTER", "INTELLIGENCE",
    # w = 13
    "EASTNORTHEAST", "CHECKPOINTCHA", "POTSDAMERPLAT",
    # w = 14
    "ALEXANDERPLATZ", "MENGENLEHREUHR", "KURFURSTENDAMM", "WILLIAMWEBSTER",
]


def keyword_to_col_order(keyword: str) -> tuple[int, ...]:
    """Convert keyword to standard columnar read order (column indices sorted by letter, ties L->R)."""
    indexed = sorted(enumerate(keyword.upper()), key=lambda x: (x[1], x[0]))
    return tuple(idx for idx, _ in indexed)


def columnar_unit_perm(num_units: int, col_order: tuple[int, ...]) -> tuple[int, ...]:
    """Columnar transposition pull-perm on `num_units` units."""
    w = len(col_order)
    out: list[int] = []
    for c in col_order:
        out.extend(range(c, num_units, w))
    return tuple(out)


def rail_fence_unit_perm(num_units: int, rails: int, offset: int = 0) -> tuple[int, ...]:
    """Rail fence pull-perm on `num_units` units with `rails` rails and cycle `offset`."""
    cycle = 2 * (rails - 1)
    rows: list[list[int]] = [[] for _ in range(rails)]
    for i in range(num_units):
        pos = (i + offset) % cycle
        r = pos if pos < rails else cycle - pos
        rows[r].append(i)
    out: list[int] = []
    for row in rows:
        out.extend(row)
    return tuple(out)


def spiral_indices(rows: int, cols: int, clockwise: bool = True) -> list[tuple[int, int]]:
    """Return (r, c) coordinates in spiral order from top-left."""
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    out: list[tuple[int, int]] = []
    if clockwise:
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                out.append((top, c))
            top += 1
            for r in range(top, bottom + 1):
                out.append((r, right))
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    out.append((bottom, c))
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    out.append((r, left))
                left += 1
    else:
        while top <= bottom and left <= right:
            for r in range(top, bottom + 1):
                out.append((r, left))
            left += 1
            for c in range(left, right + 1):
                out.append((bottom, c))
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    out.append((r, right))
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    out.append((top, c))
                top += 1
    return out


def matrix_unit_perms(num_units: int, shapes: list[tuple[int, int]]) -> list[tuple[str, tuple[int, ...]]]:
    """Generate matrix rotations, dihedral symmetries, snakes, and spirals on `num_units`."""
    results: list[tuple[str, tuple[int, ...]]] = []
    for R, C in shapes:
        assert R * C == num_units
        grid = np.arange(num_units, dtype=np.int32).reshape(R, C)

        # 8 dihedral variants (4 rotations x optional flip)
        dihedral: list[tuple[str, np.ndarray]] = []
        for k in range(4):
            g_rot = np.rot90(grid, k=k)
            dihedral.append((f"rot{k * 90}", g_rot))
            dihedral.append((f"rot{k * 90}_fliplr", np.fliplr(g_rot)))

        for tag, g in dihedral:
            results.append((f"mat{R}x{C}_{tag}_rmaj", tuple(int(x) for x in g.ravel(order="C"))))
            results.append((f"mat{R}x{C}_{tag}_cmaj", tuple(int(x) for x in g.ravel(order="F"))))

        # Boustrophedon (snake) reads
        row_snake = [int(grid[r, c]) for r in range(R) for c in (range(C) if r % 2 == 0 else range(C - 1, -1, -1))]
        results.append((f"mat{R}x{C}_rsnake", tuple(row_snake)))
        col_snake = [int(grid[r, c]) for c in range(C) for r in (range(R) if c % 2 == 0 else range(R - 1, -1, -1))]
        results.append((f"mat{R}x{C}_csnake", tuple(col_snake)))

        # Spirals (CW and CCW)
        cw = tuple(int(grid[r, c]) for r, c in spiral_indices(R, C, clockwise=True))
        ccw = tuple(int(grid[r, c]) for r, c in spiral_indices(R, C, clockwise=False))
        results.append((f"mat{R}x{C}_spiral_cw", cw))
        results.append((f"mat{R}x{C}_spiral_ccw", ccw))

    return results


def lift_unit_perm(
    unit_perm: tuple[int, ...],
    chunk_size: int,
    singleton_at_start: bool,
    rev_unit: bool,
) -> tuple[int, ...]:
    """Lift a unit-level permutation on U units (chunk_size * U + 1 == 97) to a 97-char perm."""
    out: list[int] = []
    if singleton_at_start:
        out.append(0)
        offset = 1
    else:
        offset = 0

    for u in unit_perm:
        base = offset + u * chunk_size
        if rev_unit:
            out.extend(range(base + chunk_size - 1, base - 1, -1))
        else:
            out.extend(range(base, base + chunk_size))

    if not singleton_at_start:
        out.append(N - 1)

    return tuple(out)


# ---------------------------------------------------------------------------
# Generate & deduplicate all H81 permutations
# ---------------------------------------------------------------------------

def generate_all_permutations(max_iter: int = 48) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Build and deduplicate all H81 permutations on N = 97."""
    seen: dict[tuple[int, ...], str] = {}
    family_counts: dict[str, int] = Counter()

    def register(perm: tuple[int, ...], label: str, family: str) -> None:
        if perm not in seen:
            seen[perm] = label
            family_counts[family] += 1
        inv = invert_perm(perm)
        if inv not in seen:
            seen[inv] = f"inv({label})"
            family_counts[family] += 1

    # --- Family A: Front-Back Zipper / Center-Outward / k-Block Zippers ---
    zipper_bases: list[tuple[str, tuple[int, ...], str]] = [
        ("zipper_fb", zipper_fb(N), "A_zipper_fb_bf"),
        ("zipper_bf", zipper_bf(N), "A_zipper_fb_bf"),
        ("center_out_R", center_out(N, right_first=True), "A_center_out"),
        ("center_out_L", center_out(N, right_first=False), "A_center_out"),
    ]
    for m in range(2, 13):
        for bf in (False, True):
            for rb in (False, True):
                tag = f"kzip_m{m}_{'bf' if bf else 'fb'}_{'rev' if rb else 'fwd'}"
                zipper_bases.append((tag, k_block_zipper(N, m, back_first=bf, reverse_back=rb), "A_kblock_zipper"))

    for tag, base, fam in zipper_bases:
        for t, p in iterate_perm(base, max_iter=max_iter):
            register(p, f"{tag}^{t}", fam)

    # --- Family B: Multi-Char Chunk Transpositions (pairs=2, trigrams=3) ---
    # Precompute unique keyword column orders for w = 7..14
    kw_col_orders: list[tuple[str, tuple[int, ...]]] = []
    seen_kw_orders: set[tuple[int, ...]] = set()
    for kw in KRYPTOS_KEYWORDS_W7_14:
        ord_fwd = keyword_to_col_order(kw)
        if ord_fwd not in seen_kw_orders:
            seen_kw_orders.add(ord_fwd)
            kw_col_orders.append((kw, ord_fwd))
        ord_rev = tuple(reversed(ord_fwd))
        if ord_rev not in seen_kw_orders:
            seen_kw_orders.add(ord_rev)
            kw_col_orders.append((f"{kw}_rev", ord_rev))

    chunk_specs = [
        (2, 48, "pair", [(6, 8), (8, 6), (4, 12), (12, 4), (3, 16), (16, 3), (2, 24), (24, 2)]),
        (3, 32, "trig", [(4, 8), (8, 4), (2, 16), (16, 2)]),
    ]

    for chunk_size, num_units, ctag, mat_shapes in chunk_specs:
        # Collect unique unit-level permutations for this chunk size
        unit_perms: dict[tuple[int, ...], tuple[str, str]] = {}

        def add_unit(up: tuple[int, ...], ulabel: str, ufam: str) -> None:
            if up not in unit_perms:
                unit_perms[up] = (ulabel, ufam)

        # B1. Columnar w = 2..6 (all w! perms)
        for w in range(2, 7):
            for col_ord in permutations(range(w)):
                ord_s = "".join(str(x) for x in col_ord)
                add_unit(columnar_unit_perm(num_units, col_ord), f"col{w}_{ord_s}", f"B_{ctag}_col_w2_6")

        # B2. Columnar w = 7..14 (Kryptos keywords)
        for kw_tag, col_ord in kw_col_orders:
            add_unit(columnar_unit_perm(num_units, col_ord), f"colkw_{kw_tag}", f"B_{ctag}_col_kw")

        # B3. Rail Fence (rails = 2..12, all offsets)
        for rails in range(2, 13):
            for off in range(2 * (rails - 1)):
                add_unit(rail_fence_unit_perm(num_units, rails, off), f"rf{rails}_o{off}", f"B_{ctag}_railfence")

        # B4. Matrix Rotations / Dihedral / Snakes / Spirals
        for mtag, mp in matrix_unit_perms(num_units, mat_shapes):
            add_unit(mp, mtag, f"B_{ctag}_matrix")

        # Lift each unique unit permutation with singleton_at_start in (False, True) and rev_unit in (False, True)
        for up, (ulabel, ufam) in unit_perms.items():
            for s_start in (False, True):
                s_tag = "S0" if s_start else "S96"
                for rev_u in (False, True):
                    r_tag = "rev" if rev_u else "dir"
                    p97 = lift_unit_perm(up, chunk_size, singleton_at_start=s_start, rev_unit=rev_u)
                    register(p97, f"{ctag}_{s_tag}_{r_tag}_{ulabel}", ufam)

    perm_list = list(seen.keys())
    labels = [seen[p] for p in perm_list]
    perms_arr = np.array(perm_list, dtype=np.uint8)
    return perms_arr, labels, dict(family_counts)


# ---------------------------------------------------------------------------
# Fast vectorized crib scoring engines
# ---------------------------------------------------------------------------

def _precompute_fixed_residues(max_p: int) -> dict[int, list[np.ndarray]]:
    """For each period p, group indices 0..23 by CRIB_POS[k] % p."""
    groups: dict[int, list[np.ndarray]] = {}
    for p in range(1, max_p + 1):
        res_map: dict[int, list[int]] = {}
        for k, pos in enumerate(CRIB_POS):
            res_map.setdefault(int(pos) % p, []).append(k)
        groups[p] = [np.array(idxs, dtype=np.int32) for idxs in res_map.values()]
    return groups


FIXED_RESIDUES = _precompute_fixed_residues(15)


def score_fixed_residues(K: np.ndarray, p: int) -> np.ndarray:
    """Exact max crib matches for key-requirement array K of shape (B, 24)
    grouped by fixed plaintext residue CRIB_POS % p.
    """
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


def _precompute_pt_autokey_matrices(max_L: int = 10) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Precompute linear sum matrices for Plaintext Autokey (Sub->Trans)."""
    W_alt: dict[int, np.ndarray] = {}
    W_cum: dict[int, np.ndarray] = {}
    sign_vig: dict[int, np.ndarray] = {}
    for L in range(1, max_L + 1):
        wa = np.zeros((N, 24), dtype=np.int32)
        wc = np.zeros((N, 24), dtype=np.int32)
        sv = np.zeros(24, dtype=np.int32)
        for col, pos in enumerate(CRIB_POS):
            j = int(pos)
            r = j % L
            k = j // L
            sv[col] = -1 if (k % 2 == 0) else 1
            for t in range(k + 1):
                idx = r + t * L
                wc[idx, col] = 1
                wa[idx, col] = 1 if ((k - t) % 2 == 0) else -1
        W_alt[L] = wa
        W_cum[L] = wc
        sign_vig[L] = sv
    return W_alt, W_cum, sign_vig


W_ALT, W_CUM, SIGN_VIG = _precompute_pt_autokey_matrices(10)


def _precompute_ct_fixed_autokey_arrays(ct_arr: np.ndarray, max_L: int = 10) -> dict[int, dict[str, np.ndarray]]:
    """Precompute Trans->Sub autokey arrays for a fixed ciphertext array `ct_arr`."""
    res: dict[int, dict[str, np.ndarray]] = {}
    for L in range(1, max_L + 1):
        alt_ct = np.zeros(N, dtype=np.int32)
        cum_ct = np.zeros(N, dtype=np.int32)
        sign_ct = np.zeros(N, dtype=np.int32)
        for j in range(N):
            k = j // L
            sign_ct[j] = -1 if (k % 2 == 0) else 1
            if j < L:
                alt_ct[j] = ct_arr[j]
                cum_ct[j] = ct_arr[j]
            else:
                alt_ct[j] = (ct_arr[j] - alt_ct[j - L]) % 26
                cum_ct[j] = (ct_arr[j] + cum_ct[j - L]) % 26

        ct_ak_vig = np.full(N, -1, dtype=np.int32)
        ct_ak_beau = np.full(N, -1, dtype=np.int32)
        ct_ak_var = np.full(N, -1, dtype=np.int32)
        ct_ak_vig[L:] = (ct_arr[L:] - ct_arr[:-L]) % 26
        ct_ak_beau[L:] = (ct_arr[:-L] - ct_arr[L:]) % 26
        ct_ak_var[L:] = (ct_arr[L:] + ct_arr[:-L]) % 26

        res[L] = {
            "alt_ct": alt_ct,
            "cum_ct": cum_ct,
            "sign_ct": sign_ct,
            "ct_ak_vig": ct_ak_vig,
            "ct_ak_beau": ct_ak_beau,
            "ct_ak_var": ct_ak_var,
        }
    return res


# ---------------------------------------------------------------------------
# Full plaintext reconstruction (independent verification via k4.check_cribs)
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
        r = (pos % p) if order == "Sub->Trans" else (int(perm[pos]) % p)
        votes[r].append(kv)

    key_vals = [Counter(v).most_common(1)[0][0] if v else 0 for v in votes]
    key_str = "".join(alpha[v] for v in key_vals)

    pt_chars: list[str] = []
    for j in range(N):
        c_val = ct_nums[int(perm[j])]
        r = (j % p) if order == "Sub->Trans" else (int(perm[j]) % p)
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


def reconstruct_autokey(
    ct_text: str,
    perm: np.ndarray,
    alpha_name: str,
    mode: str,
    L: int,
    order: str,
    ct_autokey: bool,
) -> tuple[str, str, int, float]:
    """Reconstruct optimal autokey primer & full 97-char plaintext."""
    alpha, _, _ = ALPHABETS[alpha_name]
    idx_map = {ch: i for i, ch in enumerate(alpha)}
    ct_nums = [idx_map[c] for c in ct_text]

    if order == "Sub->Trans":
        m_nums = [ct_nums[int(perm[j])] for j in range(N)]
        if ct_autokey:
            primer_vals = [0] * L
            pt_nums = [0] * N
            for j in range(N):
                kv = primer_vals[j] if j < L else m_nums[j - L]
                if mode == "vig":
                    pt_nums[j] = (m_nums[j] - kv) % 26
                elif mode == "beau":
                    pt_nums[j] = (kv - m_nums[j]) % 26
                else:
                    pt_nums[j] = (m_nums[j] + kv) % 26
        else:
            votes: list[list[int]] = [[] for _ in range(L)]
            alt_m = [0] * N
            cum_m = [0] * N
            for j in range(N):
                if j < L:
                    alt_m[j] = m_nums[j]
                    cum_m[j] = m_nums[j]
                else:
                    alt_m[j] = (m_nums[j] - alt_m[j - L]) % 26
                    cum_m[j] = (m_nums[j] + cum_m[j - L]) % 26
            for pos, ch in CRIB_CHARS.items():
                p_val = idx_map[ch]
                r = pos % L
                k = pos // L
                if mode == "vig":
                    sgn = -1 if (k % 2 == 0) else 1
                    pr = (sgn * (p_val - alt_m[pos])) % 26
                elif mode == "beau":
                    pr = (p_val + cum_m[pos]) % 26
                else:
                    pr = (p_val - cum_m[pos]) % 26
                votes[r].append(pr)
            primer_vals = [Counter(v).most_common(1)[0][0] if v else 0 for v in votes]
            pt_nums = [0] * N
            for j in range(N):
                kv = primer_vals[j] if j < L else pt_nums[j - L]
                if mode == "vig":
                    pt_nums[j] = (m_nums[j] - kv) % 26
                elif mode == "beau":
                    pt_nums[j] = (kv - m_nums[j]) % 26
                else:
                    pt_nums[j] = (m_nums[j] + kv) % 26
        pt = "".join(alpha[v] for v in pt_nums)
        primer_str = "".join(alpha[v] for v in primer_vals)
        hits, _ = check_cribs(pt)
        return pt, primer_str, hits, index_of_coincidence(pt)

    else:
        if ct_autokey:
            primer_vals = [0] * L
            for pos, ch in CRIB_CHARS.items():
                i = int(perm[pos])
                if i < L:
                    p_val = idx_map[ch]
                    c_val = ct_nums[i]
                    if mode == "vig":
                        primer_vals[i] = (c_val - p_val) % 26
                    elif mode == "beau":
                        primer_vals[i] = (c_val + p_val) % 26
                    else:
                        primer_vals[i] = (p_val - c_val) % 26
            u_nums = [0] * N
            for i in range(N):
                kv = primer_vals[i] if i < L else ct_nums[i - L]
                if mode == "vig":
                    u_nums[i] = (ct_nums[i] - kv) % 26
                elif mode == "beau":
                    u_nums[i] = (kv - ct_nums[i]) % 26
                else:
                    u_nums[i] = (ct_nums[i] + kv) % 26
        else:
            votes = [[] for _ in range(L)]
            alt_c = [0] * N
            cum_c = [0] * N
            for i in range(N):
                if i < L:
                    alt_c[i] = ct_nums[i]
                    cum_c[i] = ct_nums[i]
                else:
                    alt_c[i] = (ct_nums[i] - alt_c[i - L]) % 26
                    cum_c[i] = (ct_nums[i] + cum_c[i - L]) % 26
            for pos, ch in CRIB_CHARS.items():
                i = int(perm[pos])
                p_val = idx_map[ch]
                r = i % L
                k = i // L
                if mode == "vig":
                    sgn = -1 if (k % 2 == 0) else 1
                    pr = (sgn * (p_val - alt_c[i])) % 26
                elif mode == "beau":
                    pr = (p_val + cum_c[i]) % 26
                else:
                    pr = (p_val - cum_c[i]) % 26
                votes[r].append(pr)
            primer_vals = [Counter(v).most_common(1)[0][0] if v else 0 for v in votes]
            u_nums = [0] * N
            for i in range(N):
                kv = primer_vals[i] if i < L else u_nums[i - L]
                if mode == "vig":
                    u_nums[i] = (ct_nums[i] - kv) % 26
                elif mode == "beau":
                    u_nums[i] = (kv - ct_nums[i]) % 26
                else:
                    u_nums[i] = (ct_nums[i] + kv) % 26

        pt = "".join(alpha[u_nums[int(perm[j])]] for j in range(N))
        primer_str = "".join(alpha[v] for v in primer_vals)
        hits, _ = check_cribs(pt)
        return pt, primer_str, hits, index_of_coincidence(pt)


# ---------------------------------------------------------------------------
# Roundtrip self-tests (zipper + chunk bijections + planted-crib cryptanalysis)
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    """Verify exact definitions, roundtrips, and planted-crib recovery for all modes."""
    ident = tuple(range(N))
    sample = K4_CIPHERTEXT

    # 1. Exact prefix checks on zipper & center-out definitions
    z_fb = zipper_fb(N)
    assert z_fb[:6] == (0, 96, 1, 95, 2, 94) and z_fb[-1] == 48
    z_bf = zipper_bf(N)
    assert z_bf[:6] == (96, 0, 95, 1, 94, 2) and z_bf[-1] == 48
    c_r = center_out(N, right_first=True)
    assert c_r[:6] == (48, 49, 47, 50, 46, 51) and c_r[-2:] == (96, 0)
    c_l = center_out(N, right_first=False)
    assert c_l[:6] == (48, 47, 49, 46, 50, 45) and c_l[-2:] == (0, 96)

    # 2. Bijection & string roundtrip tests across Family A and Family B
    test_perms: list[tuple[str, tuple[int, ...]]] = [
        ("zipper_fb", z_fb),
        ("zipper_bf", z_bf),
        ("center_out_R", c_r),
        ("center_out_L", c_l),
        ("kzip_m3_fb_fwd", k_block_zipper(N, 3, False, False)),
        ("kzip_m5_bf_rev", k_block_zipper(N, 5, True, True)),
        ("kzip_m12_fb_rev", k_block_zipper(N, 12, False, True)),
        ("pair_S96_dir_col5", lift_unit_perm(columnar_unit_perm(48, (3, 1, 4, 0, 2)), 2, False, False)),
        ("pair_S0_rev_colkw", lift_unit_perm(columnar_unit_perm(48, keyword_to_col_order("KRYPTOS")), 2, True, True)),
        ("pair_S96_dir_rf5", lift_unit_perm(rail_fence_unit_perm(48, 5, 3), 2, False, False)),
        ("pair_S0_rev_mat6x8", lift_unit_perm(matrix_unit_perms(48, [(6, 8)])[2][1], 2, True, True)),
        ("trig_S96_dir_col4", lift_unit_perm(columnar_unit_perm(32, (2, 0, 3, 1)), 3, False, False)),
        ("trig_S0_rev_colkw", lift_unit_perm(columnar_unit_perm(32, keyword_to_col_order("BERLINCLOCK")), 3, True, True)),
        ("trig_S96_dir_rf7", lift_unit_perm(rail_fence_unit_perm(32, 7, 4), 3, False, False)),
        ("trig_S0_rev_mat4x8", lift_unit_perm(matrix_unit_perms(32, [(4, 8)])[-1][1], 3, True, True)),
    ]
    for name, p in test_perms:
        assert len(p) == N and sorted(p) == list(range(N)), f"Invalid perm: {name}"
        inv = invert_perm(p)
        assert compose_perm(p, inv) == ident, f"p*inv != id for {name}"
        assert compose_perm(inv, p) == ident, f"inv*p != id for {name}"
        rt = apply_perm_str(apply_perm_str(sample, p), inv)
        assert rt == sample, f"String roundtrip failed for {name}"

    # Verify chunk integrity: pairs stay adjacent in dir & rev lifts
    p_pair_dir = lift_unit_perm(columnar_unit_perm(48, (2, 0, 1)), 2, False, False)
    assert p_pair_dir[-1] == 96
    for i in range(0, 96, 2):
        assert p_pair_dir[i + 1] == p_pair_dir[i] + 1
    p_pair_rev = lift_unit_perm(columnar_unit_perm(48, (2, 0, 1)), 2, True, True)
    assert p_pair_rev[0] == 0
    for i in range(1, 97, 2):
        assert p_pair_rev[i + 1] == p_pair_rev[i] - 1

    # 3. Planted-crib cryptanalytic roundtrip tests (all modes + both orders)
    rng = np.random.default_rng(81)
    synth_list = [STD_ALPHABET[int(x)] for x in rng.integers(0, 26, size=N)]
    for pos, ch in CRIB_CHARS.items():
        synth_list[pos] = ch
    synth_pt = "".join(synth_list)
    assert check_cribs(synth_pt) == (24, 24)

    enc_perm = lift_unit_perm(columnar_unit_perm(48, (4, 1, 3, 0, 2)), 2, False, True)
    dec_perm = invert_perm(enc_perm)
    dec_arr = np.array([dec_perm], dtype=np.uint8)

    # Pure transposition
    ct_pure = apply_perm_str(synth_pt, enc_perm)
    ct_pure_std = np.array([STD_IDX[c] for c in ct_pure], dtype=np.int32)
    assert int((ct_pure_std[dec_arr[:, CRIB_POS]] == PT_CRIB_STD[None, :]).sum()) == 24

    def _enc_char(pv: int, kv: int, mode: str) -> int:
        if mode == "vig":
            return (pv + kv) % 26
        if mode == "beau":
            return (kv - pv) % 26
        return (pv - kv) % 26

    # Periodic Sub->Trans and Trans->Sub
    for alpha_name in ("STD", "KRY"):
        alpha, _, pt_crib_arr = ALPHABETS[alpha_name]
        amap = {c: i for i, c in enumerate(alpha)}
        pt_nums = [amap[c] for c in synth_pt]
        key_nums = [amap[c] for c in "KRYPTOS"]
        p = len(key_nums)

        for mode in ("vig", "beau", "var"):
            # Sub -> Trans
            mid = [alpha[_enc_char(pt_nums[j], key_nums[j % p], mode)] for j in range(N)]
            ct_ss = apply_perm_str("".join(mid), enc_perm)
            ct_ss_arr = np.array([amap[c] for c in ct_ss], dtype=np.int32)
            m_crib = ct_ss_arr[dec_arr[:, CRIB_POS]]
            if mode == "vig":
                k_req = (m_crib - pt_crib_arr[None, :]) % 26
            elif mode == "beau":
                k_req = (m_crib + pt_crib_arr[None, :]) % 26
            else:
                k_req = (pt_crib_arr[None, :] - m_crib) % 26
            assert int(score_fixed_residues(k_req, p)[0]) == 24
            pt_rec, _, hits, _ = reconstruct_periodic(ct_ss, dec_arr[0], alpha_name, mode, p, "Sub->Trans")
            assert hits == 24 and pt_rec == synth_pt

            # Trans -> Sub
            u_str = apply_perm_str(synth_pt, enc_perm)
            u_nums = [amap[c] for c in u_str]
            ct_ts = "".join(alpha[_enc_char(u_nums[i], key_nums[i % p], mode)] for i in range(N))
            ct_ts_arr = np.array([amap[c] for c in ct_ts], dtype=np.int32)
            m_crib = ct_ts_arr[dec_arr[:, CRIB_POS]]
            if mode == "vig":
                k_req = (m_crib - pt_crib_arr[None, :]) % 26
            elif mode == "beau":
                k_req = (m_crib + pt_crib_arr[None, :]) % 26
            else:
                k_req = (pt_crib_arr[None, :] - m_crib) % 26
            R = dec_arr[:, CRIB_POS].astype(np.int32) % p
            assert int(score_dynamic_residues(k_req, R, p)[0]) == 24
            pt_rec, _, hits, _ = reconstruct_periodic(ct_ts, dec_arr[0], alpha_name, mode, p, "Trans->Sub")
            assert hits == 24 and pt_rec == synth_pt

    # PT & CT Autokey (Sub->Trans and Trans->Sub)
    for alpha_name in ("STD", "KRY"):
        alpha, _, pt_crib_arr = ALPHABETS[alpha_name]
        amap = {c: i for i, c in enumerate(alpha)}
        pt_nums = [amap[c] for c in synth_pt]
        primer_nums = [amap[c] for c in "BERLIN"]
        L = len(primer_nums)

        for mode in ("vig", "beau", "var"):
            for ct_ak in (False, True):
                # Sub -> Trans
                c_mid = [0] * N
                for j in range(N):
                    kv = primer_nums[j] if j < L else (c_mid[j - L] if ct_ak else pt_nums[j - L])
                    c_mid[j] = _enc_char(pt_nums[j], kv, mode)
                ct_ss = apply_perm_str("".join(alpha[v] for v in c_mid), enc_perm)
                ct_ss_arr = np.array([amap[c] for c in ct_ss], dtype=np.int32)
                m_full = ct_ss_arr[dec_arr]
                if ct_ak:
                    m_j = m_full[:, CRIB_POS]
                    m_jl = m_full[:, CRIB_POS - L]
                    if mode == "vig":
                        p_pred = (m_j - m_jl) % 26
                    elif mode == "beau":
                        p_pred = (m_jl - m_j) % 26
                    else:
                        p_pred = (m_j + m_jl) % 26
                    sc = int((p_pred == pt_crib_arr[None, :]).sum())
                else:
                    if mode == "vig":
                        s_alt = (m_full @ W_ALT[L]) % 26
                        pr = (SIGN_VIG[L][None, :] * (pt_crib_arr[None, :] - s_alt)) % 26
                    elif mode == "beau":
                        s_cum = (m_full @ W_CUM[L]) % 26
                        pr = (pt_crib_arr[None, :] + s_cum) % 26
                    else:
                        s_cum = (m_full @ W_CUM[L]) % 26
                        pr = (pt_crib_arr[None, :] - s_cum) % 26
                    sc = int(score_fixed_residues(pr, L)[0])
                assert sc == 24
                _, _, hits, _ = reconstruct_autokey(ct_ss, dec_arr[0], alpha_name, mode, L, "Sub->Trans", ct_ak)
                assert hits == 24

                # Trans -> Sub
                u_str = apply_perm_str(synth_pt, enc_perm)
                u_nums = [amap[c] for c in u_str]
                c_out = [0] * N
                for i in range(N):
                    kv = primer_nums[i] if i < L else (c_out[i - L] if ct_ak else u_nums[i - L])
                    c_out[i] = _enc_char(u_nums[i], kv, mode)
                ct_ts = "".join(alpha[v] for v in c_out)
                ct_ts_arr = np.array([amap[c] for c in ct_ts], dtype=np.int32)
                ak_tables = _precompute_ct_fixed_autokey_arrays(ct_ts_arr, L)[L]
                idx_crib = dec_arr[:, CRIB_POS].astype(np.int32)
                if ct_ak:
                    u_pred = ak_tables[f"ct_ak_{mode}"][idx_crib]
                    sc = int(((idx_crib < L) | (u_pred == pt_crib_arr[None, :])).sum())
                else:
                    if mode == "vig":
                        pr = (ak_tables["sign_ct"][idx_crib] * (pt_crib_arr[None, :] - ak_tables["alt_ct"][idx_crib])) % 26
                    elif mode == "beau":
                        pr = (pt_crib_arr[None, :] + ak_tables["cum_ct"][idx_crib]) % 26
                    else:
                        pr = (pt_crib_arr[None, :] - ak_tables["cum_ct"][idx_crib]) % 26
                    sc = int(score_dynamic_residues(pr, idx_crib % L, L)[0])
                assert sc == 24
                _, _, hits, _ = reconstruct_autokey(ct_ts, dec_arr[0], alpha_name, mode, L, "Trans->Sub", ct_ak)
                assert hits == 24

    print("[SELF-TEST] All zipper, chunk-transposition, and planted-crib roundtrip tests PASSED.")


# ---------------------------------------------------------------------------
# Main H81 sweep
# ---------------------------------------------------------------------------

def run_h81() -> None:
    t0 = time.perf_counter()
    run_self_tests()
    t_self = time.perf_counter() - t0

    t_gen0 = time.perf_counter()
    perms, labels, fam_counts = generate_all_permutations(max_iter=48)
    M = perms.shape[0]
    t_gen = time.perf_counter() - t_gen0
    print(f"[GEN] Generated {M:,} unique 97-char permutations in {t_gen:.2f}s (self-tests: {t_self:.2f}s)")
    for fam, cnt in sorted(fam_counts.items()):
        print(f"      - {fam:20s}: {cnt:,}")

    best: dict[str, tuple[int, int, dict]] = {}
    tested_counts: dict[str, int] = Counter()

    def update_best(cat: str, scores: np.ndarray, batch_start: int, info: dict) -> None:
        mx = int(scores.max())
        prev = best.get(cat)
        if prev is None or mx > prev[0]:
            loc = int(np.argmax(scores))
            best[cat] = (mx, batch_start + loc, dict(info))

    # 1. Pure transposition (0-sub)
    ct_at_cribs_all = CT_STD[perms[:, CRIB_POS]]
    pure_scores = (ct_at_cribs_all == PT_CRIB_STD[None, :]).sum(axis=1)
    update_best("pure_trans", pure_scores, 0, {"kind": "pure"})
    tested_counts["pure_trans"] += M

    # Precompute Trans->Sub autokey tables on K4_CIPHERTEXT
    ak_fixed = {
        alpha_name: _precompute_ct_fixed_autokey_arrays(ct_arr, max_L=10)
        for alpha_name, (_, ct_arr, _) in ALPHABETS.items()
    }

    BATCH = 4096
    t_scan0 = time.perf_counter()

    for b0 in range(0, M, BATCH):
        b1 = min(b0 + BATCH, M)
        P = perms[b0:b1]
        P_crib = P[:, CRIB_POS].astype(np.int32)
        B = P.shape[0]

        R_dyn = {p: P_crib % p for p in range(1, 16)}

        for alpha_name, (_, ct_arr, pt_crib_arr) in ALPHABETS.items():
            M_full = ct_arr[P]
            M_crib = M_full[:, CRIB_POS]

            # --- A. Periodic Polyalphabetic (p = 1..15, Vig/Beau/Var, Sub->Trans & Trans->Sub) ---
            K_vig = (M_crib - pt_crib_arr[None, :]) % 26
            K_beau = (M_crib + pt_crib_arr[None, :]) % 26

            for p in range(1, 16):
                cat_p = "periodic_p1_10" if p <= 10 else "periodic_p11_15"

                sc_vig = score_fixed_residues(K_vig, p)
                update_best(cat_p, sc_vig, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "vig", "p": p, "order": "Sub->Trans"})
                sc_beau = score_fixed_residues(K_beau, p)
                update_best(cat_p, sc_beau, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "beau", "p": p, "order": "Sub->Trans"})

                Rp = R_dyn[p]
                sc_vig_s = score_dynamic_residues(K_vig, Rp, p)
                update_best(cat_p, sc_vig_s, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "vig", "p": p, "order": "Trans->Sub"})
                sc_beau_s = score_dynamic_residues(K_beau, Rp, p)
                update_best(cat_p, sc_beau_s, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "beau", "p": p, "order": "Trans->Sub"})

                # Vig + Beau + Var (Var has identical crib score to Vig) x 2 orders = 6
                tested_counts[cat_p] += B * 6

            # --- B. Plaintext & Ciphertext Autokey (L = 1..10, Vig/Beau/Var, both orders) ---
            ak_tab_alpha = ak_fixed[alpha_name]
            for L in range(1, 11):
                # B1. Sub -> Trans Plaintext Autokey
                s_alt = (M_full @ W_ALT[L]) % 26
                s_cum = (M_full @ W_CUM[L]) % 26
                pr_vig = (SIGN_VIG[L][None, :] * (pt_crib_arr[None, :] - s_alt)) % 26
                pr_beau = (pt_crib_arr[None, :] + s_cum) % 26
                pr_var = (pt_crib_arr[None, :] - s_cum) % 26

                for mode, pr in (("vig", pr_vig), ("beau", pr_beau), ("var", pr_var)):
                    sc = score_fixed_residues(pr, L)
                    update_best("pt_autokey", sc, b0, {"kind": "autokey", "ct_ak": False, "alpha": alpha_name, "mode": mode, "L": L, "order": "Sub->Trans"})

                # B2. Trans -> Sub Plaintext Autokey
                tab_L = ak_tab_alpha[L]
                RL = R_dyn[L]
                alt_c = tab_L["alt_ct"][P_crib]
                cum_c = tab_L["cum_ct"][P_crib]
                sgn_c = tab_L["sign_ct"][P_crib]
                pr_vig_s = (sgn_c * (pt_crib_arr[None, :] - alt_c)) % 26
                pr_beau_s = (pt_crib_arr[None, :] + cum_c) % 26
                pr_var_s = (pt_crib_arr[None, :] - cum_c) % 26

                for mode, pr in (("vig", pr_vig_s), ("beau", pr_beau_s), ("var", pr_var_s)):
                    sc = score_dynamic_residues(pr, RL, L)
                    update_best("pt_autokey", sc, b0, {"kind": "autokey", "ct_ak": False, "alpha": alpha_name, "mode": mode, "L": L, "order": "Trans->Sub"})

                tested_counts["pt_autokey"] += B * 6

                # B3. Sub -> Trans Ciphertext Autokey
                M_jl = M_full[:, CRIB_POS - L]
                for mode, p_pred in (
                    ("vig", (M_crib - M_jl) % 26),
                    ("beau", (M_jl - M_crib) % 26),
                    ("var", (M_crib + M_jl) % 26),
                ):
                    sc = (p_pred == pt_crib_arr[None, :]).sum(axis=1)
                    update_best("ct_autokey", sc, b0, {"kind": "autokey", "ct_ak": True, "alpha": alpha_name, "mode": mode, "L": L, "order": "Sub->Trans"})

                # B4. Trans -> Sub Ciphertext Autokey
                free_mask = P_crib < L
                for mode in ("vig", "beau", "var"):
                    u_pred = tab_L[f"ct_ak_{mode}"][P_crib]
                    sc = (free_mask | (u_pred == pt_crib_arr[None, :])).sum(axis=1)
                    update_best("ct_autokey", sc, b0, {"kind": "autokey", "ct_ak": True, "alpha": alpha_name, "mode": mode, "L": L, "order": "Trans->Sub"})

                tested_counts["ct_autokey"] += B * 6

    t_scan = time.perf_counter() - t_scan0
    t_total = time.perf_counter() - t0
    total_tested = sum(tested_counts.values())

    print(f"\n[SCAN] Completed {total_tested:,} cipher evaluations in {t_scan:.2f}s (total: {t_total:.2f}s)")
    print("=" * 92)
    print("CATEGORY SUMMARY (verified via independent k4.check_cribs & IoC):")
    print("=" * 92)

    overall_best_score = -1
    overall_best_ioc = 0.0
    overall_best_desc = ""

    for cat in ("pure_trans", "periodic_p1_10", "periodic_p11_15", "pt_autokey", "ct_autokey"):
        score, pidx, info = best[cat]
        perm = perms[pidx]
        lbl = labels[pidx]
        if info["kind"] == "pure":
            pt = apply_perm_str(K4_CIPHERTEXT, perm)
            hits, _ = check_cribs(pt)
            ioc = index_of_coincidence(pt)
            desc = f"pure_trans | perm={lbl}"
        elif info["kind"] == "periodic":
            pt, key_s, hits, ioc = reconstruct_periodic(
                K4_CIPHERTEXT, perm, info["alpha"], info["mode"], info["p"], info["order"]
            )
            desc = f"periodic p={info['p']} {info['alpha']} {info['mode']} {info['order']} key={key_s} | perm={lbl}"
        else:
            pt, key_s, hits, ioc = reconstruct_autokey(
                K4_CIPHERTEXT, perm, info["alpha"], info["mode"], info["L"], info["order"], info["ct_ak"]
            )
            ak_kind = "CT-AK" if info["ct_ak"] else "PT-AK"
            desc = f"{ak_kind} L={info['L']} {info['alpha']} {info['mode']} {info['order']} primer={key_s} | perm={lbl}"

        assert hits == score, f"Verification mismatch for {cat}: vectorized={score}, verified={hits}"
        print(f"  {cat:16s} | tested={tested_counts[cat]:11,} | best={hits:2d}/24 | IoC={ioc:.4f} | {desc}")
        print(f"                   | PT: {pt}")

        if hits > overall_best_score or (hits == overall_best_score and ioc > overall_best_ioc):
            overall_best_score = hits
            overall_best_ioc = ioc
            overall_best_desc = desc

    print("=" * 92)
    print(f"OVERALL: unique_perms={M:,} | total_tested={total_tested:,} | crib_best={overall_best_score}/24 | best_IoC={overall_best_ioc:.4f}")
    print(f"BEST HIT: {overall_best_desc}")
    status = "promising" if overall_best_score >= 22 else "ruled_out"
    print(f"RECOMMENDED STATUS: {status}")


if __name__ == "__main__":
    run_h81()
