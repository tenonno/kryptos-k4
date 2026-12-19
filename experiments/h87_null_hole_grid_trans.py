"""Experiment H87: Interior-Hole / Defective Grid Transposition & Null-Character Insertion
for Kryptos K4.

Models K4's prime length 97 as a Defective / Interior-Hole Grid or Null-Insertion Cipher:
  - Part A (1-Hole 98-cell Grids: 7x14, 14x7, 2x49, 49x2):
      ALL 98 interior hole positions x standard col/row, 90/180/270 rotations,
      snake/boustrophedon, and spiral readouts (fwd & inv)
      x Periodic Polyalphabetic (p=1..15, STD & KRYPTOS, Vig/Beau/Var, Sub->Trans & Trans->Sub).
  - Part B (Multi-Hole Grids):
      * B1: 2-Hole 99-cell Grids (9x11, 11x9): ALL C(99,2)=4,851 hole pairs
            x row/col/rot readouts (fwd & inv) x p=1..12.
      * B2: 3-Hole 100-cell Grids (10x10, 5x20, 20x5, 4x25): structured 3-hole patterns
            (corners, center, diagonals, first/last row & col, same row/col, K2-coordinate
            positions) + 2,000 sampled 3-hole patterns for 10x10 (and 300 each for 5x20,
            20x5, 4x25) x row/col/rot/snake/spiral readouts x p=1..12.
      * B3: 8x13=104 (7 holes: 1-per-row, KRYPTOS/PALIMPSEST/ABSCISSA masks, sampled)
            & 6x17=102 (5 holes: 1-per-row, CLOCK/KRYPT masks, sampled) x p=1..12.
  - Part C (Null-Character Insertion / Removal Alignment):
      * C1: Exact separation sweep for ALL d=0..29 nulls removed between EASTNORTHEAST
            and BERLINCLOCK (separation 42 -> 42-d) x p=1..15 (STD/KRYPTOS, Vig/Beau/Var).
      * C2: Letter-triggered null removal (single & pair ciphertext letters absent from
            crib slices) x p=1..15.
      * C3: Periodic every-m-th position null removal (m=2..30, all offsets) x p=1..15.

Includes a synthetic self-test verifying that a 10x10 grid with 3 interior holes +
Vigenere (p=7) is recovered with 24/24 crib match.

Pure cryptanalysis only.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
import random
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
# Grid readout order generators (full R*C cell index sequences)
# ---------------------------------------------------------------------------

def grid_readouts(rows: int, cols: int, basic_only: bool = False) -> dict[str, list[int]]:
    """Return dict of readout_name -> list of row-major cell indices 0..(rows*cols-1)."""
    out: dict[str, list[int]] = {}
    # Column-major readouts (includes 90-deg CW and 90-deg CCW rotations)
    out["col_tb_lr"] = [r * cols + c for c in range(cols) for r in range(rows)]
    out["rot90_cw"] = [r * cols + c for c in range(cols) for r in range(rows - 1, -1, -1)]
    out["rot90_ccw"] = [r * cols + c for c in range(cols - 1, -1, -1) for r in range(rows)]
    out["col_bt_rl"] = [r * cols + c for c in range(cols - 1, -1, -1) for r in range(rows - 1, -1, -1)]
    # 180-deg rotation (row-major reversed)
    out["rot180"] = [r * cols + c for r in range(rows - 1, -1, -1) for c in range(cols - 1, -1, -1)]

    if basic_only:
        return out

    # Row-major reversed-rows / reversed-cols
    out["row_tb_rl"] = [r * cols + c for r in range(rows) for c in range(cols - 1, -1, -1)]
    out["row_bt_lr"] = [r * cols + c for r in range(rows - 1, -1, -1) for c in range(cols)]

    # Snake / Boustrophedon (row-wise and col-wise)
    out["row_snake_lr"] = [
        r * cols + (c if r % 2 == 0 else cols - 1 - c)
        for r in range(rows)
        for c in range(cols)
    ]
    out["row_snake_rl"] = [
        r * cols + (cols - 1 - c if r % 2 == 0 else c)
        for r in range(rows)
        for c in range(cols)
    ]
    out["col_snake_tb"] = [
        (r if c % 2 == 0 else rows - 1 - r) * cols + c
        for c in range(cols)
        for r in range(rows)
    ]
    out["col_snake_bt"] = [
        (rows - 1 - r if c % 2 == 0 else r) * cols + c
        for c in range(cols)
        for r in range(rows)
    ]

    # Clockwise and counter-clockwise inward spirals
    out["spiral_cw"] = _spiral_indices(rows, cols, clockwise=True)
    out["spiral_ccw"] = _spiral_indices(rows, cols, clockwise=False)

    return out


def _spiral_indices(rows: int, cols: int, clockwise: bool = True) -> list[int]:
    """Generate inward spiral cell indices for a rows x cols grid."""
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    res: list[int] = []
    if clockwise:
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                res.append(top * cols + c)
            top += 1
            for r in range(top, bottom + 1):
                res.append(r * cols + right)
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    res.append(bottom * cols + c)
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    res.append(r * cols + left)
                left += 1
    else:
        while top <= bottom and left <= right:
            for r in range(top, bottom + 1):
                res.append(r * cols + left)
            left += 1
            for c in range(left, right + 1):
                res.append(bottom * cols + c)
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    res.append(r * cols + right)
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    res.append(top * cols + c)
                top += 1
    return res


def defective_grid_perm(
    total_cells: int,
    holes: tuple[int, ...],
    readout_order: list[int],
) -> tuple[int, ...]:
    """Build 97-char pull permutation for a defective grid.

    Writes 97 chars row-major into non-hole cells (labeling them 0..96),
    then reads them out in `readout_order` skipping holes.
    Returns `perm` where out[i] = inp[perm[i]].
    """
    hole_set = set(holes)
    cell_to_idx = [-1] * total_cells
    k = 0
    for cell in range(total_cells):
        if cell not in hole_set:
            cell_to_idx[cell] = k
            k += 1
    return tuple(cell_to_idx[c] for c in readout_order if cell_to_idx[c] >= 0)


def invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def build_grid_perms_fast(
    rows: int,
    cols: int,
    hole_list: list[tuple[int, ...]],
    basic_only: bool = False,
    tag_prefix: str = "",
) -> tuple[np.ndarray, list[str]]:
    """Generate deduplicated (M, 97) uint8 permutation matrix and metadata tags."""
    total_cells = rows * cols
    readouts = grid_readouts(rows, cols, basic_only=basic_only)
    seen: set[bytes] = set()
    perms_list: list[np.ndarray] = []
    tags: list[str] = []

    # Preconvert readout orders to numpy arrays for fast indexing
    readout_items = [(name, np.array(order, dtype=np.int32)) for name, order in readouts.items()]

    for holes in hole_list:
        cell_to_idx = np.full(total_cells, -1, dtype=np.int16)
        mask = np.ones(total_cells, dtype=bool)
        for h in holes:
            mask[h] = False
        cell_to_idx[mask] = np.arange(N, dtype=np.int16)

        h_str = ",".join(f"({h // cols},{h % cols})" for h in holes)
        for rname, rorder in readout_items:
            vals = cell_to_idx[rorder]
            fwd = vals[vals >= 0].astype(np.uint8)
            kb = fwd.tobytes()
            if kb not in seen:
                seen.add(kb)
                perms_list.append(fwd)
                tags.append(f"{tag_prefix}{rows}x{cols}|holes=[{h_str}]|{rname}|fwd")
            inv = np.empty(N, dtype=np.uint8)
            inv[fwd] = np.arange(N, dtype=np.uint8)
            ib = inv.tobytes()
            if ib not in seen:
                seen.add(ib)
                perms_list.append(inv)
                tags.append(f"{tag_prefix}{rows}x{cols}|holes=[{h_str}]|{rname}|inv")

    if not perms_list:
        return np.empty((0, N), dtype=np.uint8), []
    return np.vstack(perms_list), tags


# ---------------------------------------------------------------------------
# Fast vectorized periodic polyalphabetic scorer
# ---------------------------------------------------------------------------

def _score_batch_residues(K: np.ndarray, R: np.ndarray, p: int) -> np.ndarray:
    """Exact max crib matches for K (B, 24) in 0..25 grouped by R (B, 24) or (1, 24) in 0..p-1."""
    B = K.shape[0]
    stride = p * 26
    row_offsets = (np.arange(B, dtype=np.int32) * stride)[:, None]
    flat_idx = (row_offsets + R * 26 + K).ravel()
    counts = np.bincount(flat_idx, minlength=B * stride).reshape(B, p, 26)
    return counts.max(axis=2).sum(axis=1).astype(np.int16)


def reconstruct_periodic(
    ct_text: str,
    perm: np.ndarray,
    alpha_name: str,
    mode: str,
    p: int,
    order: str,
) -> tuple[str, str, int, float]:
    """Reconstruct optimal periodic key & full 97-char plaintext, verified by k4.check_cribs."""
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


def sweep_periodic_perms(
    perms: np.ndarray,
    tags: list[str],
    max_p: int,
    ct_text: str = K4_CIPHERTEXT,
    batch_size: int = 2048,
    top_k: int = 10,
) -> dict:
    """Vectorized periodic sweep over `perms` (M, 97) for p=1..max_p.

    Covers STD & KRYPTOS alphabets, Vig / Beau / Var (note: Var has identical crib
    consistency to Vig with negated key, so we compute Vig & Beau and count all 3),
    and both Sub->Trans & Trans->Sub orders.
    """
    M = perms.shape[0]
    if M == 0:
        return {"tested": 0, "best_score": 0, "best_ioc": 0.0, "top": []}

    # Build alphabet-encoded CT arrays for `ct_text`
    ct_arrays = {
        "STD": (np.array([STD_IDX[c] for c in ct_text], dtype=np.int32), PT_CRIB_STD),
        "KRY": (np.array([KRY_IDX[c] for c in ct_text], dtype=np.int32), PT_CRIB_KRY),
    }

    P_crib = perms[:, CRIB_POS].astype(np.int32)  # (M, 24)
    # Precompute Sub->Trans residue templates
    R_sub_list = [(CRIB_POS % p)[None, :].astype(np.int32) for p in range(1, max_p + 1)]

    # Track top candidates: list of (score, perm_idx, alpha_name, mode, p, order)
    top_hits: list[tuple[int, int, str, str, int, str]] = []
    min_top_score = 0
    best_score = 0

    for start in range(0, M, batch_size):
        end = min(start + batch_size, M)
        pb = P_crib[start:end]  # (B, 24)

        # Precompute Trans->Sub residues for this batch for all p=1..max_p
        R_trans_list = [(pb % p) for p in range(1, max_p + 1)]

        for alpha_name, (ct_arr, pt_crib_arr) in ct_arrays.items():
            C_crib = ct_arr[pb]  # (B, 24)
            K_vig = (C_crib - pt_crib_arr[None, :]) % 26
            K_beau = (C_crib + pt_crib_arr[None, :]) % 26

            for mode_name, K_mat in (("vig", K_vig), ("beau", K_beau)):
                for p_idx, p in enumerate(range(1, max_p + 1)):
                    for order_name, R_mat in (
                        ("Sub->Trans", R_sub_list[p_idx]),
                        ("Trans->Sub", R_trans_list[p_idx]),
                    ):
                        scores = _score_batch_residues(K_mat, R_mat, p)
                        bmax = int(scores.max())
                        if bmax > best_score:
                            best_score = bmax
                        if bmax >= min_top_score and bmax >= 14:
                            idxs = np.where(scores >= max(min_top_score, bmax - 1, 14))[0]
                            for idx in idxs:
                                sc = int(scores[idx])
                                top_hits.append((sc, start + int(idx), alpha_name, mode_name, p, order_name))
                            if len(top_hits) > top_k * 8:
                                top_hits.sort(key=lambda x: (-x[0], x[4]))
                                top_hits = top_hits[: top_k * 2]
                                min_top_score = top_hits[-1][0]

    # Sort and reconstruct top unique hits
    top_hits.sort(key=lambda x: (-x[0], x[4]))
    reconstructed: list[dict] = []
    seen_rec: set[tuple] = set()
    best_ioc = 0.0
    for sc, pidx, aname, mname, p, oname in top_hits:
        key_id = (pidx, aname, mname, p, oname)
        if key_id in seen_rec:
            continue
        seen_rec.add(key_id)
        pt, key_str, hits, ioc = reconstruct_periodic(
            ct_text, perms[pidx], aname, mname, p, oname
        )
        assert hits == sc, f"Mismatch between vectorized score {sc} and reconstructed {hits}"
        if ioc > best_ioc:
            best_ioc = ioc
        reconstructed.append({
            "score": hits,
            "ioc": ioc,
            "p": p,
            "alpha": aname,
            "mode": mname,
            "order": oname,
            "key": key_str,
            "tag": tags[pidx],
            "pt": pt,
        })
        if len(reconstructed) >= top_k:
            break

    # 3 modes (vig, beau, var) x 2 alphabets x 2 orders x max_p periods x M unique perms
    tested = M * max_p * 2 * 3 * 2
    return {
        "unique_perms": M,
        "tested": tested,
        "best_score": best_score,
        "best_ioc": best_ioc,
        "top": reconstructed,
    }


# ---------------------------------------------------------------------------
# Part A: 1-Hole 98-cell Grids (7x14, 14x7, 2x49, 49x2)
# ---------------------------------------------------------------------------

def run_part_a() -> dict:
    t0 = time.perf_counter()
    shapes = [(7, 14), (14, 7), (2, 49), (49, 2)]
    all_perms: list[np.ndarray] = []
    all_tags: list[str] = []
    global_seen: set[bytes] = set()

    for rows, cols in shapes:
        hole_list = [(h,) for h in range(rows * cols)]
        perms, tags = build_grid_perms_fast(rows, cols, hole_list, basic_only=False, tag_prefix="A:")
        for i in range(perms.shape[0]):
            kb = perms[i].tobytes()
            if kb not in global_seen:
                global_seen.add(kb)
                all_perms.append(perms[i])
                all_tags.append(tags[i])

    P = np.vstack(all_perms)
    res = sweep_periodic_perms(P, all_tags, max_p=15)
    res["elapsed"] = time.perf_counter() - t0
    return res


# ---------------------------------------------------------------------------
# Part B: Multi-Hole Grids (9x11, 11x9, 10x10, 5x20, 20x5, 4x25, 8x13, 6x17)
# ---------------------------------------------------------------------------

def _structured_3hole_10x10(rng: random.Random, n_sample: int = 2000) -> list[tuple[int, int, int]]:
    """Structured + sampled 3-hole patterns for 10x10."""
    hole_set: set[tuple[int, int, int]] = set()

    def add_rc(pts: list[tuple[int, int]]) -> None:
        cells = tuple(sorted(r * 10 + c for r, c in pts))
        if len(set(cells)) == 3:
            hole_set.add(cells)

    # 1. Corners (3 of 4)
    corners = [(0, 0), (0, 9), (9, 0), (9, 9)]
    for comb in combinations(corners, 3):
        add_rc(list(comb))

    # 2. Center 2x2 (3 of 4) and center cross lines
    centers = [(4, 4), (4, 5), (5, 4), (5, 5)]
    for comb in combinations(centers, 3):
        add_rc(list(comb))
    for r in (4, 5):
        for c in range(8):
            add_rc([(r, c), (r, c + 1), (r, c + 2)])
    for c in (4, 5):
        for r in range(8):
            add_rc([(r, c), (r + 1, c), (r + 2, c)])

    # 3. Main & anti-diagonals (all C(10,3) = 120 each)
    main_diag = [(i, i) for i in range(10)]
    anti_diag = [(i, 9 - i) for i in range(10)]
    for comb in combinations(main_diag, 3):
        add_rc(list(comb))
    for comb in combinations(anti_diag, 3):
        add_rc(list(comb))

    # 4. First & last row (all C(10,3) = 120 each), first & last col (120 each)
    for r in (0, 9):
        for comb in combinations(range(10), 3):
            add_rc([(r, c) for c in comb])
    for c in (0, 9):
        for comb in combinations(range(10), 3):
            add_rc([(r, c) for r in comb])

    # 5. Same row / same col (3 consecutive cells anywhere)
    for r in range(10):
        for c in range(8):
            add_rc([(r, c), (r, c + 1), (r, c + 2)])
    for c in range(10):
        for r in range(8):
            add_rc([(r, c), (r + 1, c), (r + 2, c)])

    # 6. K2 coordinate-inspired positions (38 57 6.5 N, 77 08 44 W)
    k2_sets = [
        [(3, 8), (5, 7), (6, 5)],
        [(3, 8), (7, 7), (0, 8)],
        [(3, 8), (5, 7), (4, 4)],
        [(8, 3), (7, 5), (5, 6)],
        [(0, 3), (0, 8), (5, 7)],
        [(7, 7), (0, 8), (4, 4)],
        [(3, 8), (6, 5), (4, 4)],
        [(2, 1), (6, 3), (9, 7)],  # crib starts (21, 63, 97->9,7)
    ]
    for pts in k2_sets:
        add_rc(pts)

    # 7. 2,000 deterministically sampled 3-hole patterns
    sampled = 0
    while sampled < n_sample:
        cand = tuple(sorted(rng.sample(range(100), 3)))
        if cand not in hole_set:
            hole_set.add(cand)
            sampled += 1

    return sorted(hole_set)


def _structured_3hole_rect(rows: int, cols: int, rng: random.Random, n_sample: int = 300) -> list[tuple[int, int, int]]:
    """Structured + sampled 3-hole patterns for 5x20, 20x5, 4x25."""
    total = rows * cols
    hole_set: set[tuple[int, int, int]] = set()

    def add_rc(pts: list[tuple[int, int]]) -> None:
        cells = tuple(sorted(r * cols + c for r, c in pts))
        if len(set(cells)) == 3:
            hole_set.add(cells)

    corners = [(0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)]
    for comb in combinations(corners, 3):
        add_rc(list(comb))

    # Last 3 cells, first 3 cells, middle 3 cells
    hole_set.add((0, 1, 2))
    hole_set.add((total - 3, total - 2, total - 1))
    mid = total // 2
    hole_set.add((mid - 1, mid, mid + 1))

    # Consecutive 3 in first/last row and first/last col
    if cols >= 3:
        for r in (0, rows - 1):
            for c in range(cols - 2):
                add_rc([(r, c), (r, c + 1), (r, c + 2)])
    if rows >= 3:
        for c in (0, cols - 1):
            for r in range(rows - 2):
                add_rc([(r, c), (r + 1, c), (r + 2, c)])

    sampled = 0
    while sampled < n_sample:
        cand = tuple(sorted(rng.sample(range(total), 3)))
        if cand not in hole_set:
            hole_set.add(cand)
            sampled += 1

    return sorted(hole_set)


def _structured_multi_hole(
    rows: int,
    cols: int,
    n_holes: int,
    keywords: list[str],
    rng: random.Random,
    n_sample: int = 400,
) -> list[tuple[int, ...]]:
    """Structured + sampled multi-hole patterns for 8x13 (7 holes) & 6x17 (5 holes)."""
    total = rows * cols
    hole_set: set[tuple[int, ...]] = set()

    # First n_holes, last n_holes, middle n_holes
    hole_set.add(tuple(range(n_holes)))
    hole_set.add(tuple(range(total - n_holes, total)))
    mid = (total - n_holes) // 2
    hole_set.add(tuple(range(mid, mid + n_holes)))

    # 1 hole per row (for first n_holes rows or last n_holes rows): diagonal & fixed col
    for start_row in (0, rows - n_holes):
        for c in range(cols):
            # Same column
            hole_set.add(tuple(sorted((start_row + i) * cols + c for i in range(n_holes))))
            # Diagonal step +1
            hole_set.add(tuple(sorted((start_row + i) * cols + ((c + i) % cols) for i in range(n_holes))))
            # Anti-diagonal step -1
            hole_set.add(tuple(sorted((start_row + i) * cols + ((c - i) % cols) for i in range(n_holes))))

    # Keyword-indexed masks (1 hole per row using keyword letter values mod cols)
    for kw in keywords:
        vals = [STD_IDX[ch] for ch in kw[:n_holes]]
        for start_row in (0, rows - n_holes):
            hole_set.add(tuple(sorted((start_row + i) * cols + (vals[i] % cols) for i in range(n_holes))))
            # Also KRYPTOS-alphabet index
            kvals = [KRY_IDX[ch] for ch in kw[:n_holes]]
            hole_set.add(tuple(sorted((start_row + i) * cols + (kvals[i] % cols) for i in range(n_holes))))

    # Sampled 1-hole-per-row patterns (half of n_sample) + uniform random (half)
    for _ in range(n_sample // 2):
        chosen_rows = sorted(rng.sample(range(rows), n_holes))
        cand = tuple(sorted(r * cols + rng.randrange(cols) for r in chosen_rows))
        hole_set.add(cand)
    while len(hole_set) < n_sample + 80:
        cand = tuple(sorted(rng.sample(range(total), n_holes)))
        hole_set.add(cand)

    return sorted(hole_set)


def run_part_b() -> dict:
    t0 = time.perf_counter()
    rng = random.Random(87)
    sub_results: dict[str, dict] = {}

    # B1: 2-Hole 99-cell grids (9x11, 11x9) - ALL C(99,2) = 4,851 hole pairs
    all_pairs_99 = list(combinations(range(99), 2))
    assert len(all_pairs_99) == 4851
    b1_perms_list: list[np.ndarray] = []
    b1_tags: list[str] = []
    seen_b1: set[bytes] = set()
    for rows, cols in ((9, 11), (11, 9)):
        perms, tags = build_grid_perms_fast(
            rows, cols, all_pairs_99, basic_only=True, tag_prefix="B1:"
        )
        for i in range(perms.shape[0]):
            kb = perms[i].tobytes()
            if kb not in seen_b1:
                seen_b1.add(kb)
                b1_perms_list.append(perms[i])
                b1_tags.append(tags[i])
    P_b1 = np.vstack(b1_perms_list)
    sub_results["B1_9x11_11x9"] = sweep_periodic_perms(P_b1, b1_tags, max_p=12)

    # B2: 3-Hole 100-cell grids (10x10, 5x20, 20x5, 4x25)
    b2_perms_list: list[np.ndarray] = []
    b2_tags: list[str] = []
    seen_b2: set[bytes] = set()

    holes_10x10 = _structured_3hole_10x10(rng, n_sample=2000)
    perms_10, tags_10 = build_grid_perms_fast(
        10, 10, holes_10x10, basic_only=False, tag_prefix="B2:"
    )
    for i in range(perms_10.shape[0]):
        kb = perms_10[i].tobytes()
        if kb not in seen_b2:
            seen_b2.add(kb)
            b2_perms_list.append(perms_10[i])
            b2_tags.append(tags_10[i])

    for rows, cols in ((5, 20), (20, 5), (4, 25)):
        h_rect = _structured_3hole_rect(rows, cols, rng, n_sample=300)
        perms_r, tags_r = build_grid_perms_fast(
            rows, cols, h_rect, basic_only=False, tag_prefix="B2:"
        )
        for i in range(perms_r.shape[0]):
            kb = perms_r[i].tobytes()
            if kb not in seen_b2:
                seen_b2.add(kb)
                b2_perms_list.append(perms_r[i])
                b2_tags.append(tags_r[i])

    P_b2 = np.vstack(b2_perms_list)
    sub_results["B2_100cell_3hole"] = sweep_periodic_perms(P_b2, b2_tags, max_p=12)

    # B3: 8x13 (7 holes) & 6x17 (5 holes)
    b3_perms_list: list[np.ndarray] = []
    b3_tags: list[str] = []
    seen_b3: set[bytes] = set()

    h_8x13 = _structured_multi_hole(
        8, 13, 7, ["KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINC"], rng, n_sample=500
    )
    p_8x13, t_8x13 = build_grid_perms_fast(8, 13, h_8x13, basic_only=False, tag_prefix="B3:")
    for i in range(p_8x13.shape[0]):
        kb = p_8x13[i].tobytes()
        if kb not in seen_b3:
            seen_b3.add(kb)
            b3_perms_list.append(p_8x13[i])
            b3_tags.append(t_8x13[i])

    h_6x17 = _structured_multi_hole(
        6, 17, 5, ["CLOCK", "KRYPT", "BERLI", "NORTH", "PALIM"], rng, n_sample=500
    )
    p_6x17, t_6x17 = build_grid_perms_fast(6, 17, h_6x17, basic_only=False, tag_prefix="B3:")
    for i in range(p_6x17.shape[0]):
        kb = p_6x17[i].tobytes()
        if kb not in seen_b3:
            seen_b3.add(kb)
            b3_perms_list.append(p_6x17[i])
            b3_tags.append(t_6x17[i])

    P_b3 = np.vstack(b3_perms_list)
    sub_results["B3_8x13_6x17"] = sweep_periodic_perms(P_b3, b3_tags, max_p=12)

    total_tested = sum(v["tested"] for v in sub_results.values())
    best_score = max(v["best_score"] for v in sub_results.values())
    best_ioc = max(v["best_ioc"] for v in sub_results.values())
    all_top = []
    for v in sub_results.values():
        all_top.extend(v["top"])
    all_top.sort(key=lambda x: (-x["score"], -x["ioc"]))

    return {
        "sub_results": sub_results,
        "tested": total_tested,
        "best_score": best_score,
        "best_ioc": best_ioc,
        "top": all_top[:10],
        "elapsed": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Part C: Null-Character Insertion / Removal Alignment
# ---------------------------------------------------------------------------

def _score_shifted_cribs(
    ct_text: str,
    crib_ct_positions: list[int],
    crib_pt_positions: list[int],
    crib_pt_chars: list[str],
    max_p: int = 15,
) -> list[dict]:
    """Score periodic polyalphabetic consistency when crib chars at `crib_ct_positions`
    have effective plaintext positions `crib_pt_positions`."""
    results: list[dict] = []
    for alpha_name, (alpha, _, _) in ALPHABETS.items():
        idx_map = {ch: i for i, ch in enumerate(alpha)}
        c_vals = [idx_map[ct_text[pos]] for pos in crib_ct_positions]
        p_vals = [idx_map[ch] for ch in crib_pt_chars]

        for mode in ("vig", "beau", "var"):
            if mode == "vig":
                k_vals = [(c - p) % 26 for c, p in zip(c_vals, p_vals)]
            elif mode == "beau":
                k_vals = [(c + p) % 26 for c, p in zip(c_vals, p_vals)]
            else:
                k_vals = [(p - c) % 26 for c, p in zip(c_vals, p_vals)]

            for p in range(1, max_p + 1):
                buckets: list[list[int]] = [[] for _ in range(p)]
                for pos, kv in zip(crib_pt_positions, k_vals):
                    buckets[pos % p].append(kv)
                matches = sum(Counter(b).most_common(1)[0][1] for b in buckets if b)
                key_chars = [
                    alpha[Counter(b).most_common(1)[0][0]] if b else "?"
                    for b in buckets
                ]
                results.append({
                    "score": matches,
                    "p": p,
                    "alpha": alpha_name,
                    "mode": mode,
                    "key": "".join(key_chars),
                })
    return results


def run_part_c() -> dict:
    t0 = time.perf_counter()
    tested = 0
    best_score = 0
    best_ioc = 0.0
    perfect_hits: list[dict] = []
    top_c1: list[dict] = []

    crib_ct_pos = list(range(21, 34)) + list(range(63, 74))
    crib_pt_ch = list("EASTNORTHEAST") + list("BERLINCLOCK")

    # C1: Exact separation sweep for ALL d = 0..29 nulls removed between the two cribs
    for d in range(30):
        shifted_pt_pos = list(range(21, 34)) + list(range(63 - d, 74 - d))
        res_list = _score_shifted_cribs(K4_CIPHERTEXT, crib_ct_pos, shifted_pt_pos, crib_pt_ch, max_p=15)
        tested += len(res_list)
        for r in res_list:
            r["d_mid"] = d
            r["sep"] = 42 - d
            if r["score"] > best_score:
                best_score = r["score"]
            if r["score"] == 24:
                perfect_hits.append(r)
            if r["score"] >= 15:
                top_c1.append(r)

    top_c1.sort(key=lambda x: (-x["score"], x["p"], x["d_mid"]))

    # C2: Letter-triggered null removal (single letters & pairs absent from crib CT slices)
    crib_ct_letters = set(K4_CIPHERTEXT[21:34] + K4_CIPHERTEXT[63:74])
    non_crib_letters = sorted(set(STD_ALPHABET) - crib_ct_letters)

    c2_candidates: list[tuple[str, set[str]]] = [(f"letter={ch}", {ch}) for ch in non_crib_letters]
    for a, b in combinations(non_crib_letters, 2):
        c2_candidates.append((f"letters={a}+{b}", {a, b}))

    top_c2: list[dict] = []
    for label, null_set in c2_candidates:
        kept_indices = [i for i, ch in enumerate(K4_CIPHERTEXT) if ch not in null_set]
        reduced_ct = "".join(K4_CIPHERTEXT[i] for i in kept_indices)
        idx_in_reduced = {orig: new_i for new_i, orig in enumerate(kept_indices)}
        new_crib_pos = [idx_in_reduced[pos] for pos in crib_ct_pos]
        d_total = N - len(reduced_ct)
        d_mid = sum(1 for i in range(34, 63) if K4_CIPHERTEXT[i] in null_set)

        res_list = _score_shifted_cribs(reduced_ct, new_crib_pos, new_crib_pos, crib_pt_ch, max_p=15)
        tested += len(res_list)
        for r in res_list:
            if r["score"] > best_score:
                best_score = r["score"]
            if r["score"] >= 15:
                # Reconstruct reduced plaintext and compute IoC
                alpha, _, _ = ALPHABETS[r["alpha"]]
                imap = {ch: i for i, ch in enumerate(alpha)}
                k_vals = [imap[c] if c != "?" else 0 for c in r["key"]]
                p = r["p"]
                pt_chars = []
                for j, ch in enumerate(reduced_ct):
                    cv = imap[ch]
                    kv = k_vals[j % p]
                    if r["mode"] == "vig":
                        pv = (cv - kv) % 26
                    elif r["mode"] == "beau":
                        pv = (kv - cv) % 26
                    else:
                        pv = (cv + kv) % 26
                    pt_chars.append(alpha[pv])
                pt_red = "".join(pt_chars)
                ioc = index_of_coincidence(pt_red)
                if ioc > best_ioc:
                    best_ioc = ioc
                r["rule"] = label
                r["d_total"] = d_total
                r["d_mid"] = d_mid
                r["ioc"] = ioc
                r["pt_reduced"] = pt_red
                top_c2.append(r)

    top_c2.sort(key=lambda x: (-x["score"], -x["ioc"], x["p"]))

    # C3: Periodic every-m-th position null removal (m=2..30, offset=0..m-1) avoiding crib positions
    crib_pos_set = set(crib_ct_pos)
    top_c3: list[dict] = []
    valid_periodic_rules = 0
    for m in range(2, 31):
        for off in range(m):
            null_positions = {i for i in range(N) if i % m == off}
            if null_positions & crib_pos_set:
                continue
            valid_periodic_rules += 1
            kept_indices = [i for i in range(N) if i not in null_positions]
            reduced_ct = "".join(K4_CIPHERTEXT[i] for i in kept_indices)
            idx_in_reduced = {orig: new_i for new_i, orig in enumerate(kept_indices)}
            new_crib_pos = [idx_in_reduced[pos] for pos in crib_ct_pos]
            d_mid = sum(1 for i in range(34, 63) if i in null_positions)

            res_list = _score_shifted_cribs(reduced_ct, new_crib_pos, new_crib_pos, crib_pt_ch, max_p=15)
            tested += len(res_list)
            for r in res_list:
                if r["score"] > best_score:
                    best_score = r["score"]
                if r["score"] >= 15:
                    alpha, _, _ = ALPHABETS[r["alpha"]]
                    imap = {ch: i for i, ch in enumerate(alpha)}
                    k_vals = [imap[c] if c != "?" else 0 for c in r["key"]]
                    p = r["p"]
                    pt_chars = []
                    for j, ch in enumerate(reduced_ct):
                        cv = imap[ch]
                        kv = k_vals[j % p]
                        if r["mode"] == "vig":
                            pv = (cv - kv) % 26
                        elif r["mode"] == "beau":
                            pv = (kv - cv) % 26
                        else:
                            pv = (cv + kv) % 26
                        pt_chars.append(alpha[pv])
                    pt_red = "".join(pt_chars)
                    ioc = index_of_coincidence(pt_red)
                    if ioc > best_ioc:
                        best_ioc = ioc
                    r["rule"] = f"every_{m}_off_{off}"
                    r["d_total"] = len(null_positions)
                    r["d_mid"] = d_mid
                    r["ioc"] = ioc
                    r["pt_reduced"] = pt_red
                    top_c3.append(r)

    top_c3.sort(key=lambda x: (-x["score"], -x["ioc"], x["p"]))

    return {
        "tested": tested,
        "best_score": best_score,
        "best_ioc": best_ioc,
        "perfect_hits_c1": perfect_hits,
        "top_c1": top_c1[:10],
        "non_crib_letters": non_crib_letters,
        "top_c2": top_c2[:10],
        "valid_periodic_rules": valid_periodic_rules,
        "top_c3": top_c3[:10],
        "elapsed": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Synthetic Self-Test: 10x10 grid with 3 interior holes + Vigenere (p=7)
# ---------------------------------------------------------------------------

def run_synthetic_self_test() -> bool:
    """Verify 10x10 grid with 3 interior holes + Vigenere (p=7) recovers 24/24 crib match."""
    # Construct a 97-char synthetic English-like plaintext with official K4 cribs
    base = list(
        "THISISASYNTHETICTESTX"  # 0..20 (21 chars)
        "EASTNORTHEAST"          # 21..33 (13 chars)
        "THEQUICKBROWNFOXJUMPSOVERLAZY"  # 34..62 (29 chars)
        "BERLINCLOCK"            # 63..73 (11 chars)
        "DEFECTIVEGRIDTRANSPOSIT"  # 74..96 (23 chars)
    )
    synth_pt = "".join(base)
    assert len(synth_pt) == 97
    assert check_cribs(synth_pt) == (24, 24)

    # Step 1 (Sub): Vigenere p=7 with key KRYPTOS over STD_ALPHABET
    key = "KRYPTOS"
    sub_ct = vigenere_encrypt(synth_pt, key, STD_ALPHABET)

    # Step 2 (Trans): Write into 10x10 grid with 3 interior holes, read out col_tb_lr
    holes = (2 * 10 + 3, 5 * 10 + 5, 7 * 10 + 8)  # (2,3), (5,5), (7,8)
    readout = grid_readouts(10, 10, basic_only=True)["col_tb_lr"]
    enc_perm = defective_grid_perm(100, holes, readout)
    synth_ct = "".join(sub_ct[i] for i in enc_perm)

    # Run our actual H87 grid builder + vectorized scorer on a small set containing `holes`
    rng = random.Random(1234)
    test_holes = [holes] + [tuple(sorted(rng.sample(range(100), 3))) for _ in range(19)]
    P, tags = build_grid_perms_fast(10, 10, test_holes, basic_only=True, tag_prefix="SYNTH:")
    res = sweep_periodic_perms(P, tags, max_p=10, ct_text=synth_ct, top_k=5)

    assert res["best_score"] == 24, f"Expected 24/24, got {res['best_score']}"
    hit = next(
        (h for h in res["top"] if h["score"] == 24 and h["p"] == 7 and h["alpha"] == "STD" and h["mode"] == "vig"),
        None,
    )
    assert hit is not None, "Did not find p=7 STD vig 24/24 hit in top results"
    assert hit["key"] == key, f"Expected key {key}, got {hit['key']}"
    assert hit["pt"] == synth_pt, "Recovered plaintext does not match synthetic plaintext"
    print(
        f"[SELF-TEST PASS] 10x10 3-hole {holes} + Vig(p=7, key={key}) recovered: "
        f"crib={hit['score']}/24, key={hit['key']}, ioc={hit['ioc']:.4f}, tag={hit['tag']}"
    )
    return True


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print("Experiment H87: Interior-Hole / Defective Grid Transposition & Null Insertion")
    print("=" * 78)

    # 1. Synthetic self-test
    run_synthetic_self_test()

    # 2. Part A
    print("\n--- Part A: 1-Hole 98-cell Grids (7x14, 14x7, 2x49, 49x2), ALL 98 holes, p=1..15 ---")
    res_a = run_part_a()
    print(
        f"Part A: unique_perms={res_a['unique_perms']:,}, tested={res_a['tested']:,}, "
        f"best_crib={res_a['best_score']}/24, best_ioc={res_a['best_ioc']:.4f}, "
        f"time={res_a['elapsed']:.2f}s"
    )
    for h in res_a["top"][:3]:
        print(
            f"  [{h['score']}/24 | IoC={h['ioc']:.4f}] p={h['p']} {h['alpha']} {h['mode']} "
            f"{h['order']} key={h['key']} | {h['tag']}"
        )

    # 3. Part B
    print("\n--- Part B: Multi-Hole Grids (9x11/11x9 ALL 4,851 pairs; 10x10/5x20/20x5/4x25; 8x13; 6x17), p=1..12 ---")
    res_b = run_part_b()
    for name, sr in res_b["sub_results"].items():
        print(
            f"  {name}: unique_perms={sr['unique_perms']:,}, tested={sr['tested']:,}, "
            f"best_crib={sr['best_score']}/24, best_ioc={sr['best_ioc']:.4f}"
        )
    print(
        f"Part B Total: tested={res_b['tested']:,}, best_crib={res_b['best_score']}/24, "
        f"best_ioc={res_b['best_ioc']:.4f}, time={res_b['elapsed']:.2f}s"
    )
    for h in res_b["top"][:3]:
        print(
            f"  [{h['score']}/24 | IoC={h['ioc']:.4f}] p={h['p']} {h['alpha']} {h['mode']} "
            f"{h['order']} key={h['key']} | {h['tag']}"
        )

    # 4. Part C
    print("\n--- Part C: Null-Character Insertion / Removal Alignment (d=0..29, letters, every-m-th), p=1..15 ---")
    res_c = run_part_c()
    print(
        f"Part C: tested={res_c['tested']:,}, best_crib={res_c['best_score']}/24, "
        f"best_ioc={res_c['best_ioc']:.4f}, C1_24/24_hits={len(res_c['perfect_hits_c1'])}, "
        f"time={res_c['elapsed']:.2f}s"
    )
    print(f"  Non-crib CT letters (candidates for pure nulls): {''.join(res_c['non_crib_letters'])}")
    print(f"  Valid every-m-th rules avoiding cribs (m=2..30): {res_c['valid_periodic_rules']}")
    print("  Top C1 (exact d=0..29 separation sweep):")
    for h in res_c["top_c1"][:5]:
        print(
            f"    [{h['score']}/24] d_mid={h['d_mid']} (sep={h['sep']}) p={h['p']} "
            f"{h['alpha']} {h['mode']} key={h['key']}"
        )
    if res_c["top_c2"]:
        print("  Top C2 (letter-triggered null removal):")
        for h in res_c["top_c2"][:3]:
            print(
                f"    [{h['score']}/24 | IoC={h['ioc']:.4f}] {h['rule']} (d_tot={h['d_total']}, d_mid={h['d_mid']}) "
                f"p={h['p']} {h['alpha']} {h['mode']} key={h['key']}"
            )
    if res_c["top_c3"]:
        print("  Top C3 (every-m-th null removal):")
        for h in res_c["top_c3"][:3]:
            print(
                f"    [{h['score']}/24 | IoC={h['ioc']:.4f}] {h['rule']} (d_tot={h['d_total']}, d_mid={h['d_mid']}) "
                f"p={h['p']} {h['alpha']} {h['mode']} key={h['key']}"
            )

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    global_best_crib = max(res_a["best_score"], res_b["best_score"], res_c["best_score"])
    global_best_ioc = max(res_a["best_ioc"], res_b["best_ioc"], res_c["best_ioc"])
    total_time = time.perf_counter() - t_start

    print("\n" + "=" * 78)
    print(
        f"H87 SUMMARY: tested={total_tested:,} | crib_best={global_best_crib}/24 | "
        f"best_ioc={global_best_ioc:.4f} | total_time={total_time:.2f}s"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
