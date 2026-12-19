"""Experiment H11: Masking Layer, Null Insertion, 98-char (?+K4) 7x14 Grid,
and Berlin Clock (Mengenlehreuhr) State-Driven Shift Models for Kryptos K4.

Tests three distinct structural/masking families motivated by Ed Scheidt's
"masking" testimony and Jim Sanborn's "Berlin Clock" clue:
  A. 98-character ("?" + K4) 7x14 and 14x7 matrix transpositions (rotations,
     flips, spirals, boustrophedon, diagonals, K3-style double rotations, and
     all 7! = 5,040 row/column permutations) + periodic polyalphabetic
     substitution (p = 1..15, STD & KRYPTOS, Vigenere/Beaufort/Variant).
  B. Null / Skip / Decimation masking:
     - All 96 * 97 = 9,312 affine/decimation bijections (a*i + b) mod 97 in
       both Sub->Transp and Transp->Sub orders + periodic substitution p=1..15.
     - Removal of 1..7 periodic, boundary, low-frequency-letter, and
       sculpture-row-boundary nulls + periodic substitution p=1..15.
  C. Berlin Clock (Mengenlehreuhr) state-driven shifts across all 1,440
     starting minutes of the 24-hour day (00:00..23:59), multiple step sizes
     and lamp-vector encodings, tested both directly and as a mask combined
     with a constant offset or short periodic key (p = 1..8).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations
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
    periodic_ioc,
)

CRIB_POSITIONS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
TOTAL_CRIBS = len(CRIB_POSITIONS)  # 24
N_K4 = len(K4_CIPHERTEXT)  # 97
S98 = "?" + K4_CIPHERTEXT
N_98 = len(S98)  # 98

ALPHABETS = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vigenere", "beaufort", "variant")

# Pre-encoded integer arrays for K4 (len 97) and S98 (len 98, '?' -> -1)
CT97_ARR: dict[str, np.ndarray] = {}
CT98_ARR: dict[str, np.ndarray] = {}
PT_CRIB_ARR: dict[str, np.ndarray] = {}
CRIB_KEY_DIRECT: dict[tuple[str, str], np.ndarray] = {}

for _aname, _alpha in ALPHABETS.items():
    _idx = {ch: i for i, ch in enumerate(_alpha)}
    CT97_ARR[_aname] = np.array([_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    CT98_ARR[_aname] = np.array(
        [-1 if ch == "?" else _idx[ch] for ch in S98], dtype=np.int16
    )
    PT_CRIB_ARR[_aname] = np.array(
        [_idx[CRIB_CHARS[int(p)]] for p in CRIB_POSITIONS], dtype=np.int16
    )
    _c_crib = CT97_ARR[_aname][CRIB_POSITIONS]
    _p_crib = PT_CRIB_ARR[_aname]
    CRIB_KEY_DIRECT[(_aname, "vigenere")] = (_c_crib - _p_crib) % 26
    CRIB_KEY_DIRECT[(_aname, "beaufort")] = (_c_crib + _p_crib) % 26
    CRIB_KEY_DIRECT[(_aname, "variant")] = (_p_crib - _c_crib) % 26

# Precompute fixed crib residue buckets for p = 1..15
FIXED_BUCKETS: dict[int, list[np.ndarray]] = {}
for _p in range(1, 16):
    _buckets: list[np.ndarray] = []
    for _r in range(_p):
        _idxs = np.where(CRIB_POSITIONS % _p == _r)[0]
        if len(_idxs) > 0:
            _buckets.append(_idxs)
    FIXED_BUCKETS[_p] = _buckets


def compute_keys(c_vals: np.ndarray, p_vals: np.ndarray, mode: str) -> np.ndarray:
    """Compute key values in 0..25 (preserving -1 for invalid/'?' positions)."""
    valid = c_vals >= 0
    if mode == "vigenere":
        k = (c_vals - p_vals) % 26
    elif mode == "beaufort":
        k = (c_vals + p_vals) % 26
    elif mode == "variant":
        k = (p_vals - c_vals) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return np.where(valid, k, -1)


def score_fixed_buckets(keys: np.ndarray, period: int) -> np.ndarray:
    """Exact max crib matches for batch of key arrays `keys` (shape N x 24)
    when crib positions are the fixed CRIB_POSITIONS (residues mod `period`).
    Entries with key == -1 do not contribute to matches.
    """
    n = keys.shape[0]
    total = np.zeros(n, dtype=np.int16)
    for idxs in FIXED_BUCKETS[period]:
        sub = keys[:, idxs]  # (N, m)
        m = sub.shape[1]
        if m == 1:
            total += (sub[:, 0] >= 0).astype(np.int16)
        else:
            eq = (sub[:, :, None] == sub[:, None, :]) & (sub[:, :, None] >= 0)
            total += eq.sum(axis=2).max(axis=1).astype(np.int16)
    return total


def score_dynamic_buckets(
    keys: np.ndarray, positions: np.ndarray, period: int
) -> np.ndarray:
    """Exact max crib matches for batch of `keys` (N x 24) and per-row
    `positions` (N x 24), where residue is `positions % period`.
    """
    res = positions % period  # (N, 24)
    valid = (keys >= 0) & (positions >= 0)
    # Process in chunks to keep peak memory small
    n = keys.shape[0]
    out = np.zeros(n, dtype=np.int16)
    chunk = 2048
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        k_c = keys[start:end]
        r_c = res[start:end]
        v_c = valid[start:end]
        same = (
            (r_c[:, :, None] == r_c[:, None, :])
            & (k_c[:, :, None] == k_c[:, None, :])
            & v_c[:, :, None]
        )
        counts = same.sum(axis=2)  # (B, 24)
        tot = np.zeros(end - start, dtype=np.int16)
        for r in range(period):
            mask_r = (r_c == r) & v_c
            # max count among items in residue r
            tot += np.where(mask_r, counts, 0).max(axis=1).astype(np.int16)
        out[start:end] = tot
    return out


# =============================================================================
# FAMILY A: 98-char ("?" + K4) 7x14 / 14x7 Matrix + Substitution
# =============================================================================

def _spiral_indices(rows: int, cols: int, clockwise: bool = True) -> list[tuple[int, int]]:
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    out: list[tuple[int, int]] = []
    while top <= bottom and left <= right:
        if clockwise:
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


def _diag_indices(rows: int, cols: int, anti: bool = False) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not anti:
        for s in range(rows + cols - 1):
            for r in range(rows):
                c = s - r
                if 0 <= c < cols:
                    out.append((r, c))
    else:
        for d in range(-(cols - 1), rows):
            for r in range(rows):
                c = r - d
                if 0 <= c < cols:
                    out.append((r, c))
    return out


def _read_routes(grid: np.ndarray) -> dict[str, np.ndarray]:
    rows, cols = grid.shape
    routes: dict[str, np.ndarray] = {}
    routes["row_LR"] = grid.reshape(-1)
    routes["row_RL"] = grid[:, ::-1].reshape(-1)
    routes["row_boustro"] = np.concatenate(
        [grid[r] if r % 2 == 0 else grid[r, ::-1] for r in range(rows)]
    )
    routes["col_TB"] = grid.T.reshape(-1)
    routes["col_BT"] = grid[::-1, :].T.reshape(-1)
    routes["col_boustro"] = np.concatenate(
        [grid[:, c] if c % 2 == 0 else grid[::-1, c] for c in range(cols)]
    )
    cw = _spiral_indices(rows, cols, clockwise=True)
    ccw = _spiral_indices(rows, cols, clockwise=False)
    routes["spiral_CW_in"] = np.array([grid[r, c] for r, c in cw], dtype=np.int32)
    routes["spiral_CW_out"] = routes["spiral_CW_in"][::-1]
    routes["spiral_CCW_in"] = np.array([grid[r, c] for r, c in ccw], dtype=np.int32)
    routes["spiral_CCW_out"] = routes["spiral_CCW_in"][::-1]
    d1 = _diag_indices(rows, cols, anti=False)
    d2 = _diag_indices(rows, cols, anti=True)
    routes["diag_main"] = np.array([grid[r, c] for r, c in d1], dtype=np.int32)
    routes["diag_anti"] = np.array([grid[r, c] for r, c in d2], dtype=np.int32)
    return routes


def build_geometric_98_perms() -> list[tuple[str, np.ndarray]]:
    """Build geometric/route/double-rotation permutations of length 98."""
    base = np.arange(N_98, dtype=np.int32)
    seen: set[bytes] = set()
    perms: list[tuple[str, np.ndarray]] = []

    def add(name: str, p: np.ndarray) -> None:
        p = np.asarray(p, dtype=np.int32)
        b = p.tobytes()
        if b not in seen:
            seen.add(b)
            perms.append((name, p))
        inv = np.empty_like(p)
        inv[p] = np.arange(N_98, dtype=np.int32)
        bi = inv.tobytes()
        if bi not in seen:
            seen.add(bi)
            perms.append((name + "_inv", inv))

    for shape_name, (R, C) in (("7x14", (7, 14)), ("14x7", (14, 7))):
        for write_mode in ("row", "col"):
            g0 = (
                base.reshape(R, C)
                if write_mode == "row"
                else base.reshape(C, R).T
            )
            transforms = {
                "id": g0,
                "rot90": np.rot90(g0, k=-1),
                "rot180": np.rot90(g0, k=2),
                "rot270": np.rot90(g0, k=1),
                "flipH": g0[:, ::-1],
                "flipV": g0[::-1, :],
                "rot90_flipH": np.rot90(g0, k=-1)[:, ::-1],
                "rot90_flipV": np.rot90(g0, k=-1)[::-1, :],
            }
            for tname, g in transforms.items():
                for rname, arr in _read_routes(g).items():
                    add(f"{shape_name}_{write_mode}_{tname}_{rname}", arr)

        # K3-style double rotations: write into R x C, rot90, rewrite into R2 x C2, rot90
        g_step1 = np.rot90(base.reshape(R, C), k=-1).reshape(-1)
        for s2_name, (R2, C2) in (("7x14", (7, 14)), ("14x7", (14, 7))):
            for k2 in (-1, 1, 2):
                g_step2 = np.rot90(g_step1.reshape(R2, C2), k=k2).reshape(-1)
                add(f"dblrot_{shape_name}_cw_{s2_name}_k{k2}", g_step2)

    return perms


def eval_98_perm_batch(
    perms: np.ndarray,
    names: list[str],
    periods: range,
    check_ioc: bool = False,
) -> dict:
    """Evaluate a batch of 98-char permutations under:
    - A1_stripQ: strip '?' from permuted S98 -> 97-char I, align at CRIB_POSITIONS
    - A2_off1: align permuted S98[pos + 1] with CRIB_CHARS[pos]
    """
    n = perms.shape[0]
    mask_nonq = perms != 0
    perms_97 = perms[mask_nonq].reshape(n, N_K4)  # values in 1..97
    c97_idx_for_cribs = perms_97[:, CRIB_POSITIONS]  # indices into S98 (1..97)
    c98_off1_for_cribs = perms[:, CRIB_POSITIONS + 1]  # indices into S98 (0..97)

    best_score = -1
    best_info: dict = {}
    best_p7_score = -1
    best_p7_info: dict = {}
    hits_24: list[dict] = []
    configs_tested = 0

    for align_name, crib_src_idx in (
        ("stripQ", c97_idx_for_cribs),
        ("off1", c98_off1_for_cribs),
    ):
        for aname in ALPHABETS:
            c_vals = CT98_ARR[aname][crib_src_idx]  # (N, 24)
            p_vals = PT_CRIB_ARR[aname][None, :]
            for mode in MODES:
                keys = compute_keys(c_vals, p_vals, mode)
                for p in periods:
                    scores = score_fixed_buckets(keys, p)
                    configs_tested += n
                    mx = int(scores.max())
                    if mx > best_score:
                        bi = int(scores.argmax())
                        best_score = mx
                        best_info = {
                            "perm": names[bi],
                            "align": align_name,
                            "alphabet": aname,
                            "mode": mode,
                            "period": p,
                            "score": mx,
                        }
                    if p <= 7 and mx > best_p7_score:
                        bi = int(scores.argmax())
                        best_p7_score = mx
                        best_p7_info = {
                            "perm": names[bi],
                            "align": align_name,
                            "alphabet": aname,
                            "mode": mode,
                            "period": p,
                            "score": mx,
                        }
                    if mx == TOTAL_CRIBS:
                        for idx24 in np.where(scores == TOTAL_CRIBS)[0]:
                            hits_24.append(
                                {
                                    "perm": names[int(idx24)],
                                    "align": align_name,
                                    "alphabet": aname,
                                    "mode": mode,
                                    "period": p,
                                }
                            )

    best_pioc = 0.0
    best_pioc_info: dict = {}
    if check_ioc:
        for i in range(n):
            text97 = "".join(S98[j] for j in perms_97[i])
            for p in periods:
                v = periodic_ioc(text97, p)
                if v > best_pioc:
                    best_pioc = v
                    best_pioc_info = {"perm": names[i], "period": p, "pioc": v}

    return {
        "best_score": best_score,
        "best_info": best_info,
        "best_p7_score": best_p7_score,
        "best_p7_info": best_p7_info,
        "hits_24": hits_24,
        "configs_tested": configs_tested,
        "best_pioc": best_pioc,
        "best_pioc_info": best_pioc_info,
    }


def _invert_perm_batch(perms: np.ndarray) -> np.ndarray:
    """Invert a batch of permutations of shape (N, M)."""
    n, m = perms.shape
    inv = np.empty_like(perms)
    rows = np.arange(n)[:, None]
    inv[rows, perms] = np.arange(m, dtype=perms.dtype)[None, :]
    return inv


def run_family_a() -> dict:
    t0 = time.perf_counter()
    periods = range(1, 16)

    # 1. Geometric / Route / Double-rotation permutations
    geo_list = build_geometric_98_perms()
    geo_names = [nm for nm, _ in geo_list]
    geo_perms = np.stack([p for _, p in geo_list], axis=0)
    res_geo = eval_98_perm_batch(geo_perms, geo_names, periods, check_ioc=True)

    # 2. Exhaustive 7! = 5,040 row permutations of 7x14 & col permutations of 14x7
    #    tested in BOTH forward and inverse directions (Sub->Transp and Transp->Sub)
    all_p7 = np.array(list(permutations(range(7))), dtype=np.int32)  # (5040, 7)
    p7_names = ["".join(str(x) for x in row) for row in all_p7]

    grid_7x14 = np.arange(N_98, dtype=np.int32).reshape(7, 14)
    grid_14x7 = np.arange(N_98, dtype=np.int32).reshape(14, 7)

    b_7x14_row = grid_7x14[all_p7].reshape(5040, N_98)
    b_7x14_col = np.transpose(grid_7x14[all_p7], (0, 2, 1)).reshape(5040, N_98)
    b_14x7_row = grid_14x7[:, all_p7].transpose(1, 0, 2).reshape(5040, N_98)
    b_14x7_col = grid_14x7[:, all_p7].transpose(1, 2, 0).reshape(5040, N_98)

    batch_specs = [
        ("7x14_rowperm_readRow", b_7x14_row),
        ("7x14_rowperm_readCol", b_7x14_col),
        ("7x14_rowperm_readCol_inv", _invert_perm_batch(b_7x14_col)),
        ("14x7_colperm_readRow", b_14x7_row),
        ("14x7_colperm_readCol", b_14x7_col),
        ("14x7_colperm_readCol_inv", _invert_perm_batch(b_14x7_col)),
    ]

    best_score = res_geo["best_score"]
    best_info = res_geo["best_info"]
    best_p7_score = res_geo["best_p7_score"]
    best_p7_info = res_geo["best_p7_info"]
    hits_24 = list(res_geo["hits_24"])
    total_configs = res_geo["configs_tested"]

    for bname, bperms in batch_specs:
        names = [f"{bname}:{pn}" for pn in p7_names]
        r = eval_98_perm_batch(bperms, names, periods, check_ioc=False)
        total_configs += r["configs_tested"]
        if r["best_score"] > best_score:
            best_score = r["best_score"]
            best_info = r["best_info"]
        if r["best_p7_score"] > best_p7_score:
            best_p7_score = r["best_p7_score"]
            best_p7_info = r["best_p7_info"]
        hits_24.extend(r["hits_24"])

    elapsed = time.perf_counter() - t0
    return {
        "geo_unique_perms": len(geo_list),
        "perm7_batches": len(batch_specs) * 5040,
        "total_configs": total_configs,
        "best_score": best_score,
        "best_info": best_info,
        "best_p7_score": best_p7_score,
        "best_p7_info": best_p7_info,
        "hits_24": hits_24,
        "best_geo_pioc": res_geo["best_pioc"],
        "best_geo_pioc_info": res_geo["best_pioc_info"],
        "elapsed": elapsed,
    }


# =============================================================================
# FAMILY B: Null / Skip / Decimation Masking
# =============================================================================

def run_family_b_affine() -> dict:
    """Test all 96 * 97 = 9,312 affine/decimation bijections (a*i + b) mod 97
    in both Sub->Transp and Transp->Sub orders for p = 1..15, STD & KRYPTOS,
    Vigenere/Beaufort/Variant.
    """
    t0 = time.perf_counter()
    periods = range(1, 16)

    a_vals = np.repeat(np.arange(1, N_K4, dtype=np.int32), N_K4)  # 9312
    b_vals = np.tile(np.arange(N_K4, dtype=np.int32), N_K4 - 1)   # 9312
    n_maps = len(a_vals)

    # Mapped crib indices: j[m, k] = (a[m] * CRIB_POSITIONS[k] + b[m]) % 97
    j_mat = (a_vals[:, None] * CRIB_POSITIONS[None, :] + b_vals[:, None]) % N_K4  # (9312, 24)

    best_score = -1
    best_info: dict = {}
    best_p7_score = -1
    best_p7_info: dict = {}
    hits_24: list[dict] = []
    total_configs = 0

    for aname in ALPHABETS:
        c_vals = CT97_ARR[aname][j_mat]  # (9312, 24)
        p_vals = PT_CRIB_ARR[aname][None, :]
        for mode in MODES:
            keys = compute_keys(c_vals, p_vals, mode)
            # Order B1: Sub -> Affine Transp (residue = CRIB_POSITIONS % p)
            for p in periods:
                scores = score_fixed_buckets(keys, p)
                total_configs += n_maps
                mx = int(scores.max())
                if mx > best_score:
                    bi = int(scores.argmax())
                    best_score = mx
                    best_info = {
                        "order": "Sub->Affine",
                        "a": int(a_vals[bi]),
                        "b": int(b_vals[bi]),
                        "alphabet": aname,
                        "mode": mode,
                        "period": p,
                        "score": mx,
                    }
                if p <= 7 and mx > best_p7_score:
                    bi = int(scores.argmax())
                    best_p7_score = mx
                    best_p7_info = {
                        "order": "Sub->Affine",
                        "a": int(a_vals[bi]),
                        "b": int(b_vals[bi]),
                        "alphabet": aname,
                        "mode": mode,
                        "period": p,
                        "score": mx,
                    }
                if mx == TOTAL_CRIBS:
                    for idx24 in np.where(scores == TOTAL_CRIBS)[0]:
                        hits_24.append(
                            {
                                "order": "Sub->Affine",
                                "a": int(a_vals[idx24]),
                                "b": int(b_vals[idx24]),
                                "alphabet": aname,
                                "mode": mode,
                                "period": p,
                            }
                        )

            # Order B2: Affine Transp -> Sub (residue = j_mat % p)
            for p in periods:
                scores = score_dynamic_buckets(keys, j_mat, p)
                total_configs += n_maps
                mx = int(scores.max())
                if mx > best_score:
                    bi = int(scores.argmax())
                    best_score = mx
                    best_info = {
                        "order": "Affine->Sub",
                        "a": int(a_vals[bi]),
                        "b": int(b_vals[bi]),
                        "alphabet": aname,
                        "mode": mode,
                        "period": p,
                        "score": mx,
                    }
                if p <= 7 and mx > best_p7_score:
                    bi = int(scores.argmax())
                    best_p7_score = mx
                    best_p7_info = {
                        "order": "Affine->Sub",
                        "a": int(a_vals[bi]),
                        "b": int(b_vals[bi]),
                        "alphabet": aname,
                        "mode": mode,
                        "period": p,
                        "score": mx,
                    }
                if mx == TOTAL_CRIBS:
                    for idx24 in np.where(scores == TOTAL_CRIBS)[0]:
                        hits_24.append(
                            {
                                "order": "Affine->Sub",
                                "a": int(a_vals[idx24]),
                                "b": int(b_vals[idx24]),
                                "alphabet": aname,
                                "mode": mode,
                                "period": p,
                            }
                        )

    # Periodic IoC across all 96 decimations (b only cyclically shifts cosets)
    best_pioc = 0.0
    best_pioc_info: dict = {}
    for a in range(1, N_K4):
        dec = "".join(K4_CIPHERTEXT[(a * i) % N_K4] for i in range(N_K4))
        for p in periods:
            v = periodic_ioc(dec, p)
            if v > best_pioc:
                best_pioc = v
                best_pioc_info = {"a": a, "period": p, "pioc": v}

    elapsed = time.perf_counter() - t0
    return {
        "n_bijections": n_maps,
        "total_configs": total_configs,
        "best_score": best_score,
        "best_info": best_info,
        "best_p7_score": best_p7_score,
        "best_p7_info": best_p7_info,
        "hits_24": hits_24,
        "best_pioc": best_pioc,
        "best_pioc_info": best_pioc_info,
        "elapsed": elapsed,
    }


def run_family_b_nulls() -> dict:
    """Test removing 1..7 periodic, boundary, low-frequency-letter, and
    sculpture-row-boundary nulls, followed by periodic Vigenere/Beaufort/Variant
    (p = 1..15, STD & KRYPTOS) under both mapped-crib and fixed-crib alignments.
    """
    t0 = time.perf_counter()
    periods = range(1, 16)

    null_sets: dict[tuple[int, ...], str] = {}

    # 1. Periodic nulls: pos = r + t * step with 1 <= count <= 7
    for step in range(13, N_K4 + 1):
        for r in range(step):
            pos = tuple(range(r, N_K4, step))
            if 1 <= len(pos) <= 7 and pos not in null_sets:
                null_sets[pos] = f"periodic(step={step},r={r},k={len(pos)})"

    # 2. Boundary nulls: k1 at start + k2 at end (1 <= k1 + k2 <= 7)
    for k1 in range(0, 8):
        for k2 in range(0, 8 - k1):
            if k1 + k2 == 0:
                continue
            pos = tuple(list(range(k1)) + list(range(N_K4 - k2, N_K4)))
            if pos not in null_sets:
                null_sets[pos] = f"boundary(head={k1},tail={k2})"

    # 3. Single-letter and two-letter removals where total count in 1..7
    char_pos: dict[str, list[int]] = {}
    for i, ch in enumerate(K4_CIPHERTEXT):
        char_pos.setdefault(ch, []).append(i)
    low_letters = [ch for ch, ps in sorted(char_pos.items()) if 1 <= len(ps) <= 7]
    for ch in low_letters:
        pos = tuple(char_pos[ch])
        if pos not in null_sets:
            null_sets[pos] = f"letter({ch},k={len(pos)})"
    for c1, c2 in combinations(low_letters, 2):
        if len(char_pos[c1]) + len(char_pos[c2]) <= 7:
            pos = tuple(sorted(char_pos[c1] + char_pos[c2]))
            if pos not in null_sets:
                null_sets[pos] = f"letters({c1}+{c2},k={len(pos)})"

    # 4. Sculpture 28x31 row boundaries for K4:
    # K4 spans: row 24 cols 27..30 (idx 0..3), row 25 cols 0..30 (idx 4..34),
    #           row 26 cols 0..30 (idx 35..65), row 27 cols 0..30 (idx 66..96)
    row_bounds = [0, 3, 4, 34, 35, 65, 66, 96]
    for k in range(1, 8):
        for comb in combinations(row_bounds, k):
            if comb not in null_sets:
                null_sets[comb] = f"sculpt_edge{comb}"

    items = list(null_sets.items())
    n_null_patterns = len(items)

    # Prepare batched crib-index and position matrices for:
    # - Align 1 (mapped): crib at pos -> removed if pos in N, else reduced index pos - (#nulls < pos)
    # - Align 2 (fixed_pt): reduced ciphertext C'[pos] aligned with CRIB_CHARS[pos]
    c_idx_mapped = np.full((n_null_patterns, TOTAL_CRIBS), -1, dtype=np.int32)
    pos_mapped = np.full((n_null_patterns, TOTAL_CRIBS), -1, dtype=np.int32)
    c_idx_fixed = np.full((n_null_patterns, TOTAL_CRIBS), -1, dtype=np.int32)

    best_ioc = 0.0
    best_ioc_info: dict = {}
    best_pioc = 0.0
    best_pioc_info: dict = {}

    for row_i, (nset, label) in enumerate(items):
        nset_s = set(nset)
        kept = [i for i in range(N_K4) if i not in nset_s]
        red_ct = "".join(K4_CIPHERTEXT[i] for i in kept)
        ioc_v = index_of_coincidence(red_ct)
        if ioc_v > best_ioc:
            best_ioc = ioc_v
            best_ioc_info = {"pattern": label, "k": len(nset), "ioc": ioc_v}
        for p in periods:
            pv = periodic_ioc(red_ct, p)
            if pv > best_pioc:
                best_pioc = pv
                best_pioc_info = {"pattern": label, "k": len(nset), "period": p, "pioc": pv}

        # Map original indices to reduced indices
        orig_to_red = {orig: r_i for r_i, orig in enumerate(kept)}
        for k_i, cp in enumerate(CRIB_POSITIONS):
            cp_int = int(cp)
            if cp_int in orig_to_red:
                c_idx_mapped[row_i, k_i] = cp_int
                pos_mapped[row_i, k_i] = orig_to_red[cp_int]
            # Fixed plaintext position in reduced ciphertext
            c_idx_fixed[row_i, k_i] = kept[cp_int]

    best_score = -1
    best_info: dict = {}
    hits_24: list[dict] = []
    total_configs = 0

    for aname in ALPHABETS:
        arr = CT97_ARR[aname]
        # Build c_vals with -1 where c_idx == -1
        c_map = np.where(c_idx_mapped >= 0, arr[np.maximum(c_idx_mapped, 0)], -1)
        c_fix = arr[c_idx_fixed]
        p_vals = PT_CRIB_ARR[aname][None, :]

        for mode in MODES:
            keys_map = compute_keys(c_map, p_vals, mode)
            keys_fix = compute_keys(c_fix, p_vals, mode)

            for p in periods:
                # Mapped alignment (dynamic residue pos_mapped % p)
                sc_m = score_dynamic_buckets(keys_map, pos_mapped, p)
                total_configs += n_null_patterns
                mx = int(sc_m.max())
                if mx > best_score:
                    bi = int(sc_m.argmax())
                    best_score = mx
                    best_info = {
                        "align": "mapped",
                        "pattern": items[bi][1],
                        "alphabet": aname,
                        "mode": mode,
                        "period": p,
                        "score": mx,
                    }
                if mx == TOTAL_CRIBS:
                    for idx24 in np.where(sc_m == TOTAL_CRIBS)[0]:
                        hits_24.append(
                            {
                                "align": "mapped",
                                "pattern": items[int(idx24)][1],
                                "alphabet": aname,
                                "mode": mode,
                                "period": p,
                            }
                        )

                # Fixed plaintext alignment (fixed residue CRIB_POSITIONS % p)
                sc_f = score_fixed_buckets(keys_fix, p)
                total_configs += n_null_patterns
                mx = int(sc_f.max())
                if mx > best_score:
                    bi = int(sc_f.argmax())
                    best_score = mx
                    best_info = {
                        "align": "fixed_pt",
                        "pattern": items[bi][1],
                        "alphabet": aname,
                        "mode": mode,
                        "period": p,
                        "score": mx,
                    }
                if mx == TOTAL_CRIBS:
                    for idx24 in np.where(sc_f == TOTAL_CRIBS)[0]:
                        hits_24.append(
                            {
                                "align": "fixed_pt",
                                "pattern": items[int(idx24)][1],
                                "alphabet": aname,
                                "mode": mode,
                                "period": p,
                            }
                        )

    elapsed = time.perf_counter() - t0
    return {
        "n_null_patterns": n_null_patterns,
        "total_configs": total_configs,
        "best_score": best_score,
        "best_info": best_info,
        "hits_24": hits_24,
        "best_ioc": best_ioc,
        "best_ioc_info": best_ioc_info,
        "best_pioc": best_pioc,
        "best_pioc_info": best_pioc_info,
        "elapsed": elapsed,
    }


# =============================================================================
# FAMILY C: Berlin Clock (Mengenlehreuhr) State-Driven Shifts
# =============================================================================

def build_berlin_clock_tables() -> dict[str, np.ndarray]:
    """Precompute Berlin Clock lamp counts for all 1,440 minutes of a 24h day."""
    t = np.arange(1440, dtype=np.int32)
    h = t // 60
    m = t % 60
    h5 = h // 5       # 0..4
    h1 = h % 5        # 0..4
    m5 = m // 5       # 0..11
    m1 = m % 5        # 0..4
    total = h5 + h1 + m5 + m1           # 0..23
    red = h5 + h1 + (m5 // 3)           # 0..11
    yellow = (m5 - (m5 // 3)) + m1      # 0..12
    hm_sum = (h + m) % 26
    weighted = (h5 * 1 + h1 * 2 + m5 * 3 + m1 * 4) % 26
    return {
        "h5": h5,
        "h1": h1,
        "m5": m5,
        "m1": m1,
        "total": total,
        "red": red,
        "yellow": yellow,
        "hm_sum": hm_sum,
        "weighted": weighted,
    }


def generate_clock_shift_matrix(
    tbl: dict[str, np.ndarray],
    model_name: str,
    step_min: int,
) -> np.ndarray:
    """Return shift matrix of shape (1440, 24) at CRIB_POSITIONS for all t0 in 0..1439."""
    t0 = np.arange(1440, dtype=np.int32)[:, None]  # (1440, 1)
    pos = CRIB_POSITIONS[None, :]                  # (1, 24)

    if model_name in ("total", "red", "yellow", "hm_sum", "weighted"):
        times = (t0 + pos * step_min) % 1440
        return (tbl[model_name][times] % 26).astype(np.int16)

    if model_name == "total_plus_sec_even":
        times = (t0 + pos * step_min) % 1440
        sec = (1 - (pos % 2))
        return ((tbl["total"][times] + sec) % 26).astype(np.int16)

    if model_name == "total_plus_sec_odd":
        times = (t0 + pos * step_min) % 1440
        sec = (pos % 2)
        return ((tbl["total"][times] + sec) % 26).astype(np.int16)

    if model_name == "row_cycle4_per_char":
        times = (t0 + pos * step_min) % 1440
        rows = np.stack([tbl["h5"], tbl["h1"], tbl["m5"], tbl["m1"]], axis=0)  # (4, 1440)
        r_idx = (pos % 4)  # (1, 24)
        return (rows[r_idx, times] % 26).astype(np.int16)

    if model_name == "row_cycle4_per_4":
        times = (t0 + (pos // 4) * step_min) % 1440
        rows = np.stack([tbl["h5"], tbl["h1"], tbl["m5"], tbl["m1"]], axis=0)
        r_idx = (pos % 4)
        return (rows[r_idx, times] % 26).astype(np.int16)

    if model_name == "row_cycle5_per_5":
        times = (t0 + (pos // 5) * step_min) % 1440
        sec_bit = ((pos // 5) % 2)
        rows4 = np.stack([tbl["h5"], tbl["h1"], tbl["m5"], tbl["m1"]], axis=0)
        r_idx = (pos % 5)
        out = np.empty((1440, TOTAL_CRIBS), dtype=np.int16)
        for k in range(TOTAL_CRIBS):
            rk = int(r_idx[0, k])
            if rk == 0:
                out[:, k] = int(sec_bit[0, k])
            else:
                out[:, k] = rows4[rk - 1, times[:, k]]
        return out % 26

    if model_name == "sec_step_1s":
        # 1 second per char starting at t0:00 (step_min encodes start_sec in 0..59)
        s0 = step_min
        times = (t0 + (s0 + pos) // 60) % 1440
        sec_lamp = (s0 + pos) % 2
        return ((tbl["total"][times] + sec_lamp) % 26).astype(np.int16)

    raise ValueError(f"Unknown clock model: {model_name}")


def run_family_c() -> dict:
    t0_wall = time.perf_counter()
    tbl = build_berlin_clock_tables()

    models_and_steps: list[tuple[str, list[int]]] = [
        ("total", [1, 5, 15, 60, -1]),
        ("total_plus_sec_even", [1, 5, 15, 60]),
        ("total_plus_sec_odd", [1, 5, 15, 60]),
        ("red", [1, 5, 15, 60]),
        ("yellow", [1, 5, 15, 60]),
        ("hm_sum", [1, 5, 15, 60]),
        ("weighted", [1, 5, 15, 60]),
        ("row_cycle4_per_char", [1, 5, 15, 60]),
        ("row_cycle4_per_4", [1, 5, 15, 60]),
        ("row_cycle5_per_5", [1, 5, 15, 60]),
        ("sec_step_1s", [0, 15, 30, 45]),
    ]

    best_direct = -1
    best_direct_info: dict = {}
    best_const = -1
    best_const_info: dict = {}
    best_periodic = -1
    best_periodic_info: dict = {}
    hits_24: list[dict] = []
    total_configs = 0

    for mname, steps in models_and_steps:
        for st in steps:
            shifts = generate_clock_shift_matrix(tbl, mname, st)  # (1440, 24)
            for aname in ALPHABETS:
                for mode in MODES:
                    target_k = CRIB_KEY_DIRECT[(aname, mode)][None, :]  # (1, 24)

                    # 1. Direct exact shift match (offset = 0)
                    sc_dir = (shifts == target_k).sum(axis=1)
                    total_configs += 1440
                    mx = int(sc_dir.max())
                    if mx > best_direct:
                        bi = int(sc_dir.argmax())
                        best_direct = mx
                        best_direct_info = {
                            "model": mname,
                            "step": st,
                            "start_time": f"{bi // 60:02d}:{bi % 60:02d}",
                            "alphabet": aname,
                            "mode": mode,
                            "score": mx,
                        }
                    if mx == TOTAL_CRIBS:
                        for idx24 in np.where(sc_dir == TOTAL_CRIBS)[0]:
                            hits_24.append(
                                {
                                    "kind": "direct",
                                    "model": mname,
                                    "step": st,
                                    "start_time": f"{int(idx24) // 60:02d}:{int(idx24) % 60:02d}",
                                    "alphabet": aname,
                                    "mode": mode,
                                }
                            )

                    # 2. Constant offset (p=1) and periodic key (p=2..8) + clock mask (both + and -)
                    for sign_name, residual in (
                        ("sub", (target_k - shifts) % 26),
                        ("add", (target_k + shifts) % 26),
                    ):
                        # p = 1 (constant offset 0..25)
                        sc_p1 = score_fixed_buckets(residual, 1)
                        total_configs += 1440 * 26
                        mx1 = int(sc_p1.max())
                        if mx1 > best_const:
                            bi = int(sc_p1.argmax())
                            best_const = mx1
                            best_const_info = {
                                "model": mname,
                                "step": st,
                                "sign": sign_name,
                                "start_time": f"{bi // 60:02d}:{bi % 60:02d}",
                                "alphabet": aname,
                                "mode": mode,
                                "score": mx1,
                            }
                        if mx1 == TOTAL_CRIBS:
                            for idx24 in np.where(sc_p1 == TOTAL_CRIBS)[0]:
                                hits_24.append(
                                    {
                                        "kind": "const_offset",
                                        "model": mname,
                                        "step": st,
                                        "sign": sign_name,
                                        "start_time": f"{int(idx24) // 60:02d}:{int(idx24) % 60:02d}",
                                        "alphabet": aname,
                                        "mode": mode,
                                    }
                                )

                        # p = 2..8 (short periodic keyword + clock mask)
                        for p in range(2, 9):
                            sc_p = score_fixed_buckets(residual, p)
                            total_configs += 1440
                            mxp = int(sc_p.max())
                            if mxp > best_periodic:
                                bi = int(sc_p.argmax())
                                best_periodic = mxp
                                best_periodic_info = {
                                    "model": mname,
                                    "step": st,
                                    "sign": sign_name,
                                    "start_time": f"{bi // 60:02d}:{bi % 60:02d}",
                                    "alphabet": aname,
                                    "mode": mode,
                                    "period": p,
                                    "score": mxp,
                                }
                            if mxp == TOTAL_CRIBS:
                                for idx24 in np.where(sc_p == TOTAL_CRIBS)[0]:
                                    hits_24.append(
                                        {
                                            "kind": f"periodic_p{p}",
                                            "model": mname,
                                            "step": st,
                                            "sign": sign_name,
                                            "start_time": f"{int(idx24) // 60:02d}:{int(idx24) % 60:02d}",
                                            "alphabet": aname,
                                            "mode": mode,
                                            "period": p,
                                        }
                                    )

    elapsed = time.perf_counter() - t0_wall
    return {
        "n_model_step_pairs": sum(len(s) for _, s in models_and_steps),
        "total_configs": total_configs,
        "best_direct": best_direct,
        "best_direct_info": best_direct_info,
        "best_const": best_const,
        "best_const_info": best_const_info,
        "best_periodic": best_periodic,
        "best_periodic_info": best_periodic_info,
        "hits_24": hits_24,
        "elapsed": elapsed,
    }


def main() -> None:
    t_all = time.perf_counter()
    base_ioc = index_of_coincidence(K4_CIPHERTEXT)
    print("=== Experiment H11: Masking Layer, 98-char (?+K4) Grid & Berlin Clock ===")
    print(f"Baseline K4 length={N_K4}, IoC={base_ioc:.5f}, cribs={TOTAL_CRIBS}\n")

    print("[A] Running 98-char ('?'+K4) 7x14 & 14x7 Matrix + Periodic Substitution...")
    res_a = run_family_a()
    print(
        f"  Unique geo/route/dblrot perms: {res_a['geo_unique_perms']}, "
        f"7! row/col batches: {res_a['perm7_batches']}"
    )
    print(f"  Total configs tested: {res_a['total_configs']:,} in {res_a['elapsed']:.2f}s")
    print(f"  Best crib score (p=1..15): {res_a['best_score']}/{TOTAL_CRIBS} -> {res_a['best_info']}")
    print(f"  Best crib score (p=1..7):  {res_a['best_p7_score']}/{TOTAL_CRIBS} -> {res_a['best_p7_info']}")
    print(f"  Best geo periodic IoC (p=1..15): {res_a['best_geo_pioc']:.5f} -> {res_a['best_geo_pioc_info']}")
    print(f"  Exact 24/24 hits: {len(res_a['hits_24'])}\n")

    print("[B1] Running Affine / Decimation Permutations (a*i + b) mod 97...")
    res_b1 = run_family_b_affine()
    print(
        f"  Bijections: {res_b1['n_bijections']:,}, "
        f"Total configs: {res_b1['total_configs']:,} in {res_b1['elapsed']:.2f}s"
    )
    print(f"  Best crib score (p=1..15): {res_b1['best_score']}/{TOTAL_CRIBS} -> {res_b1['best_info']}")
    print(f"  Best crib score (p=1..7):  {res_b1['best_p7_score']}/{TOTAL_CRIBS} -> {res_b1['best_p7_info']}")
    print(f"  Best decimation periodic IoC (p=1..15): {res_b1['best_pioc']:.5f} -> {res_b1['best_pioc_info']}")
    print(f"  Exact 24/24 hits: {len(res_b1['hits_24'])}\n")

    print("[B2] Running 1..7 Null / Skip Removal + Periodic Substitution...")
    res_b2 = run_family_b_nulls()
    print(
        f"  Unique null patterns (1..7): {res_b2['n_null_patterns']:,}, "
        f"Total configs: {res_b2['total_configs']:,} in {res_b2['elapsed']:.2f}s"
    )
    print(f"  Best crib score: {res_b2['best_score']}/{TOTAL_CRIBS} -> {res_b2['best_info']}")
    print(f"  Best reduced IoC: {res_b2['best_ioc']:.5f} -> {res_b2['best_ioc_info']}")
    print(f"  Best reduced periodic IoC: {res_b2['best_pioc']:.5f} -> {res_b2['best_pioc_info']}")
    print(f"  Exact 24/24 hits: {len(res_b2['hits_24'])}\n")

    print("[C] Running Berlin Clock (Mengenlehreuhr) State-Driven Shifts (00:00..23:59)...")
    res_c = run_family_c()
    print(
        f"  ModelxStep pairs: {res_c['n_model_step_pairs']}, "
        f"Total configs: {res_c['total_configs']:,} in {res_c['elapsed']:.2f}s"
    )
    print(f"  Best direct shift score:   {res_c['best_direct']}/{TOTAL_CRIBS} -> {res_c['best_direct_info']}")
    print(f"  Best const-offset score:   {res_c['best_const']}/{TOTAL_CRIBS} -> {res_c['best_const_info']}")
    print(f"  Best periodic(p=2..8)+clk: {res_c['best_periodic']}/{TOTAL_CRIBS} -> {res_c['best_periodic_info']}")
    print(f"  Exact 24/24 hits: {len(res_c['hits_24'])}\n")

    total_time = time.perf_counter() - t_all
    overall_best = max(
        res_a["best_score"],
        res_b1["best_score"],
        res_b2["best_score"],
        res_c["best_direct"],
        res_c["best_const"],
        res_c["best_periodic"],
    )
    total_hits = (
        len(res_a["hits_24"])
        + len(res_b1["hits_24"])
        + len(res_b2["hits_24"])
        + len(res_c["hits_24"])
    )
    print(f"=== SUMMARY (total {total_time:.2f}s) ===")
    print(f"Overall max crib score: {overall_best}/{TOTAL_CRIBS}, Exact 24/24 hits: {total_hits}")


if __name__ == "__main__":
    main()
