"""Experiment H62: Physical Sculpture 2D Coordinate Function Keys & Knight's-Tour Transpositions.

Tests two previously unexplored geometric / 2D models against Kryptos K4:

  Part A — Physical Sculpture (row, col) 2D Function Keystreams:
    Using K4's exact physical panel coordinates from `k4.sculpture_layout`:
      Row 25 cols 28..31 ("OBKR") + Rows 26..28 cols 1..31 (4 + 31 + 31 + 31 = 97 chars).
      1. Exhaustive Linear:    K[r, c] = (a*r + b*c + d) mod 26               (26^3 x 6 modes)
      2. Exhaustive Bilinear:  K[r, c] = (a*r*c + b*r + e*c + d) mod 26       (26^4 x 6 modes)
      3. Exhaustive Quadratic: K[r, c] = (a*c^2 + b*r + e*c + d) mod 26       (26^4 x 6 modes)
      4. Exact Separable:      K[r, c] = (row_key[r] + col_key[c % p]) mod 26 (p = 2..16 x 6 modes)

  Part B — Knight's-Move / Chessboard / Irregular 2D Walk Transpositions x Non-Periodic & Periodic:
    Grids: 10x10 (100), 8x13 (104), 7x14 (98), 9x11 (99).
    Walks:
      - Genuine Knight's Tours via Warnsdorff's rule (all starting cells, multiple tie-breakers)
      - Modular Knight-Jump walks (r + dr) % R, (c + dc) % C (coprime & multi-orbit)
      - Generalized stride jumps & irregular 2D chessboard walks (diagonal zig-zag, spiral)
      - Both forward and inverse permutations
    Combined with:
      - Periodic substitution (p = 1..12) x 6 modes x {Sub->Trans, Trans->Sub}
      - Autokey substitution (L = 1..10) x 6 modes x {PT-Autokey, CT-Autokey (both orders)}
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly as `python experiments/h62_2d_coords_knight.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.sculpture_layout import build_sculpture_layout_payload
from k4.stats import chi_squared_english, index_of_coincidence

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES: tuple[str, ...] = ("vig", "beau", "var")

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_PT_CHARS = [CRIB_CHARS[int(i)] for i in CRIB_POS]
N_K4 = len(K4_CIPHERTEXT)


def _encode(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text], dtype=np.int16)


def _decode(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


def _recover_key_vec(c_vals: np.ndarray, p_vals: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c_vals - p_vals) % 26
    if mode == "beau":
        return (c_vals + p_vals) % 26
    if mode == "var":
        return (p_vals - c_vals) % 26
    raise ValueError(mode)


def _decrypt_vec(c_vals: np.ndarray, k_vals: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c_vals - k_vals) % 26
    if mode == "beau":
        return (k_vals - c_vals) % 26
    if mode == "var":
        return (c_vals + k_vals) % 26
    raise ValueError(mode)


def get_k4_physical_coords() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact physical (row, col) and relative (r, c) for K4 from sculpture_layout."""
    payload = build_sculpture_layout_payload()
    phys_rows: list[int] = []
    phys_cols: list[int] = []
    k4_chars: list[str] = []

    for row_obj in payload["rows"]:
        for cell in row_obj["cells"]:
            if cell["section"] == "K4":
                phys_rows.append(cell["row"])
                phys_cols.append(cell["col"])
                k4_chars.append(cell["char"])

    assert "".join(k4_chars) == K4_CIPHERTEXT, "Sculpture K4 extraction mismatch"
    r_phys = np.array(phys_rows, dtype=np.int16)
    c_phys = np.array(phys_cols, dtype=np.int16)
    r_rel = r_phys - 25
    c_rel = c_phys - 1
    return r_phys, c_phys, r_rel, c_rel


# ============================================================================
# Part A: Physical Sculpture (row, col) 2D Function Keystreams
# ============================================================================

def run_part_a() -> dict[str, Any]:
    r_phys, c_phys, r_rel, c_rel = get_k4_physical_coords()
    r_crib = r_phys[CRIB_POS] % 26
    c_crib = c_phys[CRIB_POS] % 26
    rc_crib = (r_crib * c_crib) % 26
    c2_crib = (c_crib * c_crib) % 26

    # Precompute all (b, e, d) in Z_26^3 -> shape (17576, 1)
    grid = np.mgrid[0:26, 0:26, 0:26].reshape(3, -1).astype(np.int16)
    b_all, e_all, d_all = grid[0][:, None], grid[1][:, None], grid[2][:, None]
    # Precompute linear base (b*r + e*c + d) mod 26 at the 24 crib positions -> (17576, 24)
    lin_base = (b_all * r_crib[None, :] + e_all * c_crib[None, :] + d_all) % 26
    lin_base_u8 = lin_base.astype(np.uint8)

    tested = 0
    best_linear: dict[str, Any] = {"score": -1}
    best_bilinear: dict[str, Any] = {"score": -1}
    best_quad: dict[str, Any] = {"score": -1}
    best_sep: dict[str, Any] = {"score": -1}
    sep_by_p: dict[int, dict[str, Any]] = {}

    for alpha_name, alphabet in ALPHABETS.items():
        ct_vec = _encode(K4_CIPHERTEXT, alphabet)
        pt_crib = _encode("".join(CRIB_PT_CHARS), alphabet)
        ct_crib = ct_vec[CRIB_POS]

        for mode in MODES:
            target_k = _recover_key_vec(ct_crib, pt_crib, mode).astype(np.uint8)

            # --- A1: Exhaustive Linear K[r, c] = (a*r + b*c + d) mod 26 ---
            scores_lin = (lin_base_u8 == target_k[None, :]).sum(axis=1)
            tested += len(scores_lin)
            idx_max = int(np.argmax(scores_lin))
            sc = int(scores_lin[idx_max])
            if sc > best_linear["score"]:
                a, b, d = int(grid[0, idx_max]), int(grid[1, idx_max]), int(grid[2, idx_max])
                k_full = (a * r_phys + b * c_phys + d) % 26
                pt = _decode(_decrypt_vec(ct_vec, k_full, mode), alphabet)
                best_linear = {
                    "score": sc,
                    "alpha": alpha_name,
                    "mode": mode,
                    "params": (a, b, d),
                    "ioc": index_of_coincidence(pt),
                    "chi2": chi_squared_english(pt),
                    "pt": pt,
                }

            # --- A2: Exhaustive Bilinear K[r, c] = (a*r*c + b*r + e*c + d) mod 26 ---
            for a in range(26):
                # target_adj = (target_k - a * r * c) mod 26
                t_adj = ((target_k.astype(np.int16) - a * rc_crib) % 26).astype(np.uint8)
                scores_bi = (lin_base_u8 == t_adj[None, :]).sum(axis=1)
                tested += len(scores_bi)
                idx_max = int(np.argmax(scores_bi))
                sc = int(scores_bi[idx_max])
                if sc > best_bilinear["score"]:
                    b, e, d = int(grid[0, idx_max]), int(grid[1, idx_max]), int(grid[2, idx_max])
                    k_full = (a * r_phys * c_phys + b * r_phys + e * c_phys + d) % 26
                    pt = _decode(_decrypt_vec(ct_vec, k_full, mode), alphabet)
                    best_bilinear = {
                        "score": sc,
                        "alpha": alpha_name,
                        "mode": mode,
                        "params": (a, b, e, d),
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                        "pt": pt,
                    }

            # --- A3: Exhaustive Quadratic-Col K[r, c] = (a*c^2 + b*r + e*c + d) mod 26 ---
            for a in range(26):
                t_adj = ((target_k.astype(np.int16) - a * c2_crib) % 26).astype(np.uint8)
                scores_q = (lin_base_u8 == t_adj[None, :]).sum(axis=1)
                tested += len(scores_q)
                idx_max = int(np.argmax(scores_q))
                sc = int(scores_q[idx_max])
                if sc > best_quad["score"]:
                    b, e, d = int(grid[0, idx_max]), int(grid[1, idx_max]), int(grid[2, idx_max])
                    k_full = (a * c_phys * c_phys + b * r_phys + e * c_phys + d) % 26
                    pt = _decode(_decrypt_vec(ct_vec, k_full, mode), alphabet)
                    best_quad = {
                        "score": sc,
                        "alpha": alpha_name,
                        "mode": mode,
                        "params": (a, b, e, d),
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                        "pt": pt,
                    }

            # --- A4: Exact Separable K[r, c] = (row_key[r] + col_key[c % p]) mod 26 (p=2..16) ---
            # Cribs lie on r_rel in {1, 2, 3}. Fix row_key[1] = 0 WLOG; exhaust (row_key[2], row_key[3]) in Z_26^2.
            r_crib_rel = r_rel[CRIB_POS]
            c_crib_raw = c_rel[CRIB_POS]
            mask_r2 = (r_crib_rel == 2)
            mask_r3 = (r_crib_rel == 3)

            rk2, rk3 = np.mgrid[0:26, 0:26].reshape(2, -1).astype(np.int16)
            # Required col_key[c % p] for each of the 676 (rk2, rk3) pairs and 24 crib positions:
            # shape (676, 24)
            req = np.broadcast_to(target_k.astype(np.int16)[None, :], (676, 24)).copy()
            req[:, mask_r2] = (req[:, mask_r2] - rk2[:, None]) % 26
            req[:, mask_r3] = (req[:, mask_r3] - rk3[:, None]) % 26

            for p in range(2, 17):
                tested += 676
                total_matches = np.zeros(676, dtype=np.int16)
                res_classes = c_crib_raw % p
                for m in range(p):
                    cols_m = np.where(res_classes == m)[0]
                    if len(cols_m) == 0:
                        continue
                    if len(cols_m) == 1:
                        total_matches += 1
                        continue
                    sub = req[:, cols_m]  # shape (676, k)
                    # Count max frequency per row
                    max_f = np.ones(676, dtype=np.int16)
                    for j in range(sub.shape[1]):
                        cnt = (sub == sub[:, j:j + 1]).sum(axis=1)
                        max_f = np.maximum(max_f, cnt)
                    total_matches += max_f

                idx_max = int(np.argmax(total_matches))
                sc = int(total_matches[idx_max])
                prev_p = sep_by_p.get(p)
                if prev_p is None or sc > prev_p["score"]:
                    # Reconstruct full keystream (fill unconstrained col_key with 0, row_key[0]=0)
                    rk = np.array([0, 0, int(rk2[idx_max]), int(rk3[idx_max])], dtype=np.int16)
                    ck = np.zeros(p, dtype=np.int16)
                    for m in range(p):
                        cols_m = np.where(res_classes == m)[0]
                        if len(cols_m) > 0:
                            vals = req[idx_max, cols_m]
                            uniq, counts = np.unique(vals, return_counts=True)
                            ck[m] = int(uniq[np.argmax(counts)])
                    k_full = (rk[r_rel] + ck[c_rel % p]) % 26
                    pt = _decode(_decrypt_vec(ct_vec, k_full, mode), alphabet)
                    entry = {
                        "score": sc,
                        "p": p,
                        "alpha": alpha_name,
                        "mode": mode,
                        "row_key": rk.tolist(),
                        "col_key": ck.tolist(),
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                        "pt": pt,
                    }
                    sep_by_p[p] = entry
                    if sc > best_sep["score"]:
                        best_sep = entry

    return {
        "tested": tested,
        "best_linear": best_linear,
        "best_bilinear": best_bilinear,
        "best_quad": best_quad,
        "best_sep": best_sep,
        "sep_by_p": sep_by_p,
    }


# ============================================================================
# Part B: Knight's-Move / Chessboard / Irregular 2D Walk Transpositions
# ============================================================================

KNIGHT_MOVES: tuple[tuple[int, int], ...] = (
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2), (1, 2), (2, -1), (2, 1),
)


def warnsdorff_tour(
    R: int,
    C: int,
    start_r: int,
    start_c: int,
    move_order: tuple[tuple[int, int], ...],
    prefer_edge: bool = False,
) -> list[int] | None:
    """Generate a genuine Hamiltonian knight's tour on R x C using Warnsdorff's rule."""
    total = R * C
    visited = [[False] * C for _ in range(R)]
    path: list[int] = [start_r * C + start_c]
    visited[start_r][start_c] = True
    r, c = start_r, start_c
    cr, cc = (R - 1) / 2.0, (C - 1) / 2.0

    for _ in range(total - 1):
        best_move = None
        best_key = None
        for idx, (dr, dc) in enumerate(move_order):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and not visited[nr][nc]:
                deg = 0
                for dr2, dc2 in KNIGHT_MOVES:
                    rr, cc2 = nr + dr2, nc + dc2
                    if 0 <= rr < R and 0 <= cc2 < C and not visited[rr][cc2]:
                        deg += 1
                if prefer_edge:
                    dist_center = -((nr - cr) ** 2 + (nc - cc) ** 2)
                    key = (deg, dist_center, idx)
                else:
                    key = (deg, idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_move = (nr, nc)
        if best_move is None:
            return None
        r, c = best_move
        visited[r][c] = True
        path.append(r * C + c)
    return path


def modular_jump_walk(
    R: int,
    C: int,
    start_r: int,
    start_c: int,
    dr: int,
    dc: int,
    orbit_shift: tuple[int, int] = (0, 1),
) -> list[int]:
    """Modular 2D jump walk (r+dr)%R, (c+dc)%C; if cycle closes early, shift to next unvisited."""
    total = R * C
    visited = [False] * total
    path: list[int] = []
    r, c = start_r % R, start_c % C
    sr, sc = orbit_shift

    while len(path) < total:
        idx = r * C + c
        if not visited[idx]:
            visited[idx] = True
            path.append(idx)
            r = (r + dr) % R
            c = (c + dc) % C
        else:
            # Shift until unvisited
            found = False
            for _ in range(total):
                r = (r + sr) % R
                c = (c + sc) % C
                if not visited[r * C + c]:
                    found = True
                    break
            if not found:
                # Fallback linear scan
                for idx2 in range(total):
                    if not visited[idx2]:
                        r, c = divmod(idx2, C)
                        break
    return path


def diagonal_zigzag_walk(R: int, C: int, reverse_diag: bool = False, flip_h: bool = False) -> list[int]:
    """Boustrophedon diagonal walk across an R x C grid."""
    path: list[int] = []
    for s in range(R + C - 1):
        diag: list[tuple[int, int]] = []
        r_start = max(0, s - (C - 1))
        r_end = min(R - 1, s)
        for r in range(r_start, r_end + 1):
            c = s - r
            if flip_h:
                c = C - 1 - c
            diag.append((r, c))
        if (s % 2 == 1) ^ reverse_diag:
            diag.reverse()
        for r, c in diag:
            path.append(r * C + c)
    return path


def spiral_walk(R: int, C: int, clockwise: bool = True, reverse: bool = False) -> list[int]:
    """Inward or outward spiral walk on an R x C grid."""
    top, bottom, left, right = 0, R - 1, 0, C - 1
    path: list[int] = []
    while top <= bottom and left <= right:
        if clockwise:
            for c in range(left, right + 1):
                path.append(top * C + c)
            top += 1
            for r in range(top, bottom + 1):
                path.append(r * C + right)
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    path.append(bottom * C + c)
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    path.append(r * C + left)
                left += 1
        else:
            for r in range(top, bottom + 1):
                path.append(r * C + left)
            left += 1
            for c in range(left, right + 1):
                path.append(bottom * C + c)
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    path.append(r * C + right)
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    path.append(top * C + c)
                top += 1
    if reverse:
        path.reverse()
    return path


def _path_to_perm97(path: list[int]) -> tuple[int, ...]:
    """Convert an R*C cell visit order into a 97-element permutation by skipping cells >= 97."""
    perm = tuple(idx for idx in path if idx < N_K4)
    assert len(perm) == N_K4
    return perm


def _invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def generate_2d_walk_permutations() -> tuple[np.ndarray, list[str]]:
    """Generate deduplicated 97-char permutations for 10x10, 8x13, 7x14, 9x11 grids."""
    grids = [(10, 10), (8, 13), (7, 14), (9, 11)]
    move_orders = [
        KNIGHT_MOVES,
        tuple(reversed(KNIGHT_MOVES)),
        ((2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)),
    ]

    seen: dict[tuple[int, ...], str] = {}

    def register(path: list[int], label: str) -> None:
        p_fwd = _path_to_perm97(path)
        if p_fwd not in seen:
            seen[p_fwd] = f"{label}:fwd"
        p_inv = _invert_perm(p_fwd)
        if p_inv not in seen:
            seen[p_inv] = f"{label}:inv"

    for R, C in grids:
        # 1. Genuine Knight's Tours (Warnsdorff) from every starting cell
        for sr in range(R):
            for sc in range(C):
                for mo_idx, mo in enumerate(move_orders):
                    for pref_edge in (False, True):
                        tour = warnsdorff_tour(R, C, sr, sc, mo, prefer_edge=pref_edge)
                        if tour is not None:
                            register(tour, f"{R}x{C}_knight_tour({sr},{sc},m{mo_idx},e{int(pref_edge)})")

        # 2. Modular Knight-Jump & Coprime Stride Walks
        starts = [(0, 0), (0, C - 1), (R - 1, 0), (R - 1, C - 1), (R // 2, C // 2)]
        strides = list(KNIGHT_MOVES) + [
            (1, 3), (3, 1), (-1, 3), (3, -1),
            (2, 3), (3, 2), (-2, 3), (3, -2),
        ]
        for dr, dc in strides:
            for sr, sc in starts:
                for shift in ((0, 1), (1, 0)):
                    walk = modular_jump_walk(R, C, sr, sc, dr, dc, orbit_shift=shift)
                    register(walk, f"{R}x{C}_modjump({dr},{dc},s{sr}_{sc})")
                    if math.gcd(dr, R) == 1 and math.gcd(dc, C) == 1 and math.gcd(R, C) == 1:
                        break  # Single full orbit; orbit_shift doesn't change anything

        # 3. Irregular 2D Chessboard Walks (diagonal zig-zag & spiral)
        for rev_d in (False, True):
            for flip_h in (False, True):
                register(
                    diagonal_zigzag_walk(R, C, reverse_diag=rev_d, flip_h=flip_h),
                    f"{R}x{C}_diag(r{int(rev_d)},f{int(flip_h)})",
                )
        for cw in (True, False):
            for rev_s in (False, True):
                register(
                    spiral_walk(R, C, clockwise=cw, reverse=rev_s),
                    f"{R}x{C}_spiral(cw{int(cw)},r{int(rev_s)})",
                )

    perms_list = list(seen.keys())
    labels = [seen[p] for p in perms_list]
    return np.array(perms_list, dtype=np.int16), labels


def run_part_b() -> dict[str, Any]:
    perms, labels = generate_2d_walk_permutations()
    M = len(perms)
    perms_crib = perms[:, CRIB_POS]  # shape (M, 24)

    tested = 0
    best_periodic: dict[str, Any] = {"score": -1}
    best_autokey_ct: dict[str, Any] = {"score": -1}
    best_autokey_pt: dict[str, Any] = {"score": -1, "possible": 24}

    # Precompute residue indices for Case 1 (Sub->Trans) periodic p=1..12
    crib_res_by_p: dict[int, list[np.ndarray]] = {}
    for p in range(1, 13):
        crib_res_by_p[p] = [np.where(CRIB_POS % p == m)[0] for m in range(p)]

    for alpha_name, alphabet in ALPHABETS.items():
        ct_vec = _encode(K4_CIPHERTEXT, alphabet)
        pt_crib = _encode("".join(CRIB_PT_CHARS), alphabet)

        # U[m, i] = ct_vec[perms[m, i]] -> shape (M, 97)
        U_all = ct_vec[perms]
        U_crib = U_all[:, CRIB_POS]  # shape (M, 24)

        for mode in MODES:
            # Required keys at crib positions for Sub->Trans: shape (M, 24)
            req_k = _recover_key_vec(U_crib, pt_crib[None, :], mode).astype(np.uint8)

            # --- B1a: Periodic p = 1..12 (Sub -> Trans) ---
            for p in range(1, 13):
                tested += M
                scores = np.zeros(M, dtype=np.int16)
                for cols_m in crib_res_by_p[p]:
                    if len(cols_m) == 0:
                        continue
                    if len(cols_m) == 1:
                        scores += 1
                        continue
                    sub = req_k[:, cols_m]
                    max_f = np.ones(M, dtype=np.int16)
                    for j in range(sub.shape[1]):
                        cnt = (sub == sub[:, j:j + 1]).sum(axis=1)
                        max_f = np.maximum(max_f, cnt)
                    scores += max_f

                idx_max = int(np.argmax(scores))
                sc = int(scores[idx_max])
                if sc > best_periodic["score"]:
                    # Reconstruct key & plaintext
                    k_per = np.zeros(p, dtype=np.int16)
                    for m_idx, cols_m in enumerate(crib_res_by_p[p]):
                        if len(cols_m) > 0:
                            vals = req_k[idx_max, cols_m]
                            uniq, counts = np.unique(vals, return_counts=True)
                            k_per[m_idx] = int(uniq[np.argmax(counts)])
                    k_full = np.array([k_per[i % p] for i in range(N_K4)], dtype=np.int16)
                    pt = _decode(_decrypt_vec(U_all[idx_max], k_full, mode), alphabet)
                    best_periodic = {
                        "score": sc,
                        "order": "Sub->Trans",
                        "p": p,
                        "alpha": alpha_name,
                        "mode": mode,
                        "walk": labels[idx_max],
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                        "pt": pt,
                    }

            # --- B1b: Periodic p = 1..12 (Trans -> Sub) ---
            # Crib i came from ciphertext pos j = perms_crib[m, i], with required key req_k[m, i]
            # and periodic residue class (perms_crib[m, i] % p).
            for p in range(1, 13):
                tested += M
                res_mat = perms_crib % p  # shape (M, 24)
                scores = np.zeros(M, dtype=np.int16)
                for r_val in range(p):
                    mask = (res_mat == r_val)  # shape (M, 24)
                    # For each row, find max count of any key value in 0..25 where mask is True
                    # Vectorized: count occurrences of each key value? Even faster: compare pairs
                    # Since average group size is ~24/p, check if any row has >1
                    row_counts = mask.sum(axis=1)
                    # Only rows with >=2 elements need frequency mode; rows with 1 contribute 1
                    scores += (row_counts == 1).astype(np.int16)
                    multi_rows = np.where(row_counts >= 2)[0]
                    if len(multi_rows) > 0:
                        sub_k = req_k[multi_rows]
                        sub_m = mask[multi_rows]
                        # For each key val 0..25, count matches where mask is True -> (len, 26)
                        # Or pairwise over 24: since len(multi_rows) <= M, (len, 24, 1) == (len, 1, 24)
                        # Let's do a clean 26-loop over key values (super fast in numpy!)
                        max_f = np.zeros(len(multi_rows), dtype=np.int16)
                        for kv in range(26):
                            cnt = ((sub_k == kv) & sub_m).sum(axis=1)
                            max_f = np.maximum(max_f, cnt)
                        scores[multi_rows] += max_f

                idx_max = int(np.argmax(scores))
                sc = int(scores[idx_max])
                if sc > best_periodic["score"]:
                    # Reconstruct key & plaintext for Trans -> Sub
                    k_per = np.zeros(p, dtype=np.int16)
                    j_positions = perms_crib[idx_max]
                    for r_val in range(p):
                        sel = np.where(j_positions % p == r_val)[0]
                        if len(sel) > 0:
                            vals = req_k[idx_max, sel]
                            uniq, counts = np.unique(vals, return_counts=True)
                            k_per[r_val] = int(uniq[np.argmax(counts)])
                    k_ct = np.array([k_per[j % p] for j in range(N_K4)], dtype=np.int16)
                    dec_ct = _decrypt_vec(ct_vec, k_ct, mode)
                    pt = _decode(dec_ct[perms[idx_max]], alphabet)
                    best_periodic = {
                        "score": sc,
                        "order": "Trans->Sub",
                        "p": p,
                        "alpha": alpha_name,
                        "mode": mode,
                        "walk": labels[idx_max],
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                        "pt": pt,
                    }

            # --- B2: Autokey L = 1..10 ---
            for L in range(1, 11):
                # B2a: Ciphertext-Autokey (Sub -> Trans): K[i] = U[i - L] for all 24 cribs
                tested += M
                k_ct_auto = U_all[:, CRIB_POS - L].astype(np.uint8)
                sc_ct = (req_k == k_ct_auto).sum(axis=1)
                idx_max = int(np.argmax(sc_ct))
                sc = int(sc_ct[idx_max])
                if sc > best_autokey_ct["score"]:
                    # Decrypt using primer = 0..0 (only affects first L chars, cribs start at 21)
                    u_row = U_all[idx_max]
                    k_full = np.zeros(N_K4, dtype=np.int16)
                    k_full[L:] = u_row[:-L]
                    pt = _decode(_decrypt_vec(u_row, k_full, mode), alphabet)
                    best_autokey_ct = {
                        "score": sc,
                        "order": "Sub->Trans (CT-Autokey)",
                        "L": L,
                        "alpha": alpha_name,
                        "mode": mode,
                        "walk": labels[idx_max],
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                        "pt": pt,
                    }

                # B2b: Ciphertext-Autokey (Trans -> Sub): K[j] = C[j - L] for j = perms_crib >= L
                tested += M
                valid_j = perms_crib >= L
                j_minus_L = np.maximum(perms_crib - L, 0)
                k_ct_ts = ct_vec[j_minus_L].astype(np.uint8)
                sc_ts = ((req_k == k_ct_ts) & valid_j).sum(axis=1)
                idx_max = int(np.argmax(sc_ts))
                sc = int(sc_ts[idx_max])
                if sc > best_autokey_ct["score"]:
                    k_full = np.zeros(N_K4, dtype=np.int16)
                    k_full[L:] = ct_vec[:-L]
                    dec_ct = _decrypt_vec(ct_vec, k_full, mode)
                    pt = _decode(dec_ct[perms[idx_max]], alphabet)
                    best_autokey_ct = {
                        "score": sc,
                        "order": "Trans->Sub (CT-Autokey)",
                        "L": L,
                        "alpha": alpha_name,
                        "mode": mode,
                        "walk": labels[idx_max],
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                        "pt": pt,
                    }

                # B2c: Plaintext-Autokey (Sub -> Trans): K[i] = P[i - L] inside cribs
                # Crib 1: indices 0..12 in CRIB_POS (pos 21..33) -> check offsets L..12
                # Crib 2: indices 13..23 in CRIB_POS (pos 63..73) -> check offsets 13+L..23
                tested += M
                idx_target = list(range(L, 13)) + list(range(13 + L, 24))
                idx_source = list(range(0, 13 - L)) + list(range(13, 24 - L))
                possible = len(idx_target)
                expected_k = pt_crib[idx_source].astype(np.uint8)
                sc_pt = (req_k[:, idx_target] == expected_k[None, :]).sum(axis=1)
                idx_max = int(np.argmax(sc_pt))
                sc = int(sc_pt[idx_max])
                # Track best by match ratio and absolute score (prioritize high L-adjusted significance)
                # Score normalized or absolute: report highest absolute AND check if any hits full `possible`
                if sc > best_autokey_pt["score"] or (
                    sc == best_autokey_pt["score"] and possible < best_autokey_pt["possible"]
                ):
                    best_autokey_pt = {
                        "score": sc,
                        "possible": possible,
                        "L": L,
                        "alpha": alpha_name,
                        "mode": mode,
                        "walk": labels[idx_max],
                        "ioc": index_of_coincidence(K4_CIPHERTEXT),
                    }

    return {
        "num_perms": M,
        "tested": tested,
        "best_periodic": best_periodic,
        "best_autokey_ct": best_autokey_ct,
        "best_autokey_pt": best_autokey_pt,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H62: 2D Coordinate Function Keys & Knight's-Tour Transpositions ===")

    t_a0 = time.perf_counter()
    res_a = run_part_a()
    t_a1 = time.perf_counter()

    print(f"\n[Part A: Physical Sculpture (row, col) 2D Function Keystreams] ({t_a1 - t_a0:.2f}s)")
    print(f"  Tested: {res_a['tested']:,}")
    bl = res_a["best_linear"]
    print(f"  A1 Linear (a*r + b*c + d):        best={bl['score']}/24  {bl['alpha']}/{bl['mode']} params={bl['params']} IoC={bl['ioc']:.4f} chi2={bl['chi2']:.1f}")
    bb = res_a["best_bilinear"]
    print(f"  A2 Bilinear (a*r*c+b*r+e*c+d):    best={bb['score']}/24  {bb['alpha']}/{bb['mode']} params={bb['params']} IoC={bb['ioc']:.4f} chi2={bb['chi2']:.1f}")
    bq = res_a["best_quad"]
    print(f"  A3 Quadratic (a*c^2+b*r+e*c+d):   best={bq['score']}/24  {bq['alpha']}/{bq['mode']} params={bq['params']} IoC={bq['ioc']:.4f} chi2={bq['chi2']:.1f}")
    bs = res_a["best_sep"]
    print(f"  A4 Separable row_key+col_key[c%p]: best={bs['score']}/24 (p={bs['p']}) {bs['alpha']}/{bs['mode']} IoC={bs['ioc']:.4f} chi2={bs['chi2']:.1f}")
    print("     Separable best by period p=2..16:")
    sep_summary = ", ".join(f"p={p}:{res_a['sep_by_p'][p]['score']}/24" for p in range(2, 17))
    print(f"     {sep_summary}")

    t_b0 = time.perf_counter()
    res_b = run_part_b()
    t_b1 = time.perf_counter()

    print(f"\n[Part B: Knight's-Tour / Chessboard 2D Walk Transpositions] ({t_b1 - t_b0:.2f}s)")
    print(f"  Unique 97-char walk permutations: {res_b['num_perms']:,}")
    print(f"  Tested: {res_b['tested']:,}")
    bp = res_b["best_periodic"]
    print(f"  B1 Periodic (p=1..12):            best={bp['score']}/24  {bp['order']} p={bp['p']} {bp['alpha']}/{bp['mode']} walk={bp['walk']} IoC={bp['ioc']:.4f} chi2={bp['chi2']:.1f}")
    bct = res_b["best_autokey_ct"]
    print(f"  B2a CT-Autokey (L=1..10):         best={bct['score']}/24  {bct['order']} L={bct['L']} {bct['alpha']}/{bct['mode']} walk={bct['walk']} IoC={bct['ioc']:.4f} chi2={bct['chi2']:.1f}")
    bpt = res_b["best_autokey_pt"]
    print(f"  B2b PT-Autokey (L=1..10):         best={bpt['score']}/{bpt['possible']}  L={bpt['L']} {bpt['alpha']}/{bpt['mode']} walk={bpt['walk']}")

    total_tested = res_a["tested"] + res_b["tested"]
    overall_best = max(
        bl["score"],
        bb["score"],
        bq["score"],
        bs["score"],
        bp["score"],
        bct["score"],
    )
    # Pick IoC of the highest-scoring full candidate
    candidates = [bl, bb, bq, bs, bp, bct]
    top_cand = max(candidates, key=lambda x: (x["score"], x["ioc"]))
    elapsed = time.perf_counter() - t0
    print(f"\n=== SUMMARY ===")
    print(f"  Total tested: {total_tested:,}")
    print(f"  Overall crib_best: {overall_best}/24 (IoC={top_cand['ioc']:.4f}, chi2={top_cand['chi2']:.1f})")
    print(f"  Elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
