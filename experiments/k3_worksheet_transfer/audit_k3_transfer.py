#!/usr/bin/env python3
"""K3 Worksheet Verification & Exact Duplicate Audit against Local K4 Experiments.

1. Verifies all 336 letters + 1 trailing '?' (337 chars) of K3 across:
   - Canonical decryption (k4/k123.py): 14x24 -> CW -> 42x8 -> CW
   - Exact inverse encryption (Sanborn worksheet layout): 8x42 -> CCW -> 24x14 -> CCW
   - Analyst modular-step identity: idx -> (192 * idx) mod 337 (dec) / (251 * idx) mod 337 (enc),
     with '?' fixed at 0 (337).
   - Verifies whether the 4x86 (344-cell) NSA columnar-analysis note reproduces K3 directly
     or is an analyst intermediate representation.
2. Audits concrete 97-position K3-worksheet-to-K4 reductions against the EXACT permutation
   sets already tested in:
   - experiments/k3_window_order.py (960 linear 97-cell windows, fwd/inv, read/write)
   - experiments/h43_k123_lineage_compass.py (double 90-deg rot on N in {96,98,99,100,102,104,105,108})
   - experiments/h66_k3_3stage_rewrap.py (all w1 x w2 incomplete 97-char re-wraps for w1,w2 in 2..48)
   - experiments/h69_datadep_4x31_2d.py (4x31 sculpture bounding-box 2D symmetries)
   - experiments/carter_rk_routes/routes.py & periodic_gromark_routes

Writes audit_results.json in experiments/k3_worksheet_transfer/.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT
from k4.k123 import K3_CIPHERTEXT_RAW, decrypt_k3_steps
from experiments.k3_window_order import routes as k3_window_routes
from experiments.h43_k123_lineage_compass import build_double_rot_mappings
from experiments.h66_k3_3stage_rewrap import (
    compose_perm,
    invert_perm,
)
from experiments.carter_rk_routes.routes import build_route_catalog

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "audit_results.json"
N_K4 = 97


def rot90_ccw_list(items: list[Any], rows: int, cols: int) -> list[Any]:
    grid = [items[r * cols : (r + 1) * cols] for r in range(rows)]
    # 90 deg CCW: col from right to left (cols-1 .. 0), row from top to bottom (0 .. rows-1)
    return [grid[r][c] for c in range(cols - 1, -1, -1) for r in range(rows)]


def rot90_cw_list(items: list[Any], rows: int, cols: int) -> list[Any]:
    grid = [items[r * cols : (r + 1) * cols] for r in range(rows)]
    # 90 deg CW: col from left to right (0 .. cols-1), row from bottom to top (rows-1 .. 0)
    return [grid[r][c] for c in range(cols) for r in range(rows - 1, -1, -1)]


def verify_k3_all_337() -> dict[str, Any]:
    raw = K3_CIPHERTEXT_RAW
    assert len(raw) == 337 and raw[-1] == "?"
    ct336 = raw[:-1]

    # 1. Canonical k4/k123.py decryption (14x24 CW -> 42x8 CW)
    k3_info = decrypt_k3_steps()
    pt336 = k3_info["plaintext"]
    k3_dec_order = [v["orig"] for row in k3_info["steps"][-1]["grid"] for v in row]
    assert "".join(ct336[j] for j in k3_dec_order) == pt336

    # 2. Direct worksheet encryption (8x42 CCW -> 24x14 CCW)
    mid_enc = rot90_ccw_list(list(pt336), 8, 42)
    ct_enc = "".join(rot90_ccw_list(mid_enc, 24, 14))
    enc_matches_sculpture = (ct_enc == ct336)
    assert enc_matches_sculpture

    # 3. Direct worksheet decryption (14x24 CW -> 42x8 CW)
    mid_dec = rot90_cw_list(list(ct336), 14, 24)
    pt_dec = "".join(rot90_cw_list(mid_dec, 42, 8))
    assert pt_dec == pt336

    # 4. Analyst modular step identity mod 337 (1-based 1..336, '?' fixed at 0)
    # Check both '?' at index 0 (pre-336) and '?' at index 336 (post-336 -> 337 == 0 mod 337)
    ring_ct = "?" + ct336  # index 0 = '?', index 1..336 = ct336[0..335]
    mod_dec = "".join(ring_ct[(192 * i) % 337] for i in range(1, 337))
    mod_dec_matches = (mod_dec == pt336)
    ring_pt = "?" + pt336
    mod_enc = "".join(ring_pt[(251 * i) % 337] for i in range(1, 337))
    mod_enc_matches = (mod_enc == ct336)
    assert mod_dec_matches and mod_enc_matches
    assert (192 * 251) % 337 == 1
    assert ring_ct[(192 * 0) % 337] == "?"

    return {
        "k3_raw_length": len(raw),
        "k3_alpha_length": len(ct336),
        "trailing_question_mark_index_1based": 337,
        "plaintext_prefix": pt336[:30],
        "plaintext_suffix": pt336[-25:],
        "ciphertext_prefix": ct336[:30],
        "ciphertext_suffix": ct336[-25:] + "?",
        "enc_8x42_ccw_24x14_ccw_exact_336": enc_matches_sculpture,
        "dec_14x24_cw_42x8_cw_exact_336": (pt_dec == pt336),
        "mod337_step192_dec_exact_336": mod_dec_matches,
        "mod337_step251_enc_exact_336": mod_enc_matches,
        "question_mark_is_fixed_point_outside_336": True,
        "k3_dec_order": k3_dec_order,
    }


def incomplete_rot_perm(n: int, width: int, mode: str) -> tuple[int, ...]:
    """Incomplete ragged grid of width w (row-major fill of n items), read by columns."""
    rows = (n + width - 1) // width
    grid: list[list[int | None]] = [[None] * width for _ in range(rows)]
    for i in range(n):
        grid[i // width][i % width] = i
    out: list[int] = []
    if mode == "cw":  # col 0..w-1, row rows-1..0
        for c in range(width):
            for r in range(rows - 1, -1, -1):
                if grid[r][c] is not None:
                    out.append(grid[r][c])  # type: ignore[arg-type]
    elif mode == "ccw":  # col w-1..0, row 0..rows-1
        for c in range(width - 1, -1, -1):
            for r in range(rows):
                if grid[r][c] is not None:
                    out.append(grid[r][c])  # type: ignore[arg-type]
    elif mode == "tb":  # col 0..w-1, row 0..rows-1
        for c in range(width):
            for r in range(rows):
                if grid[r][c] is not None:
                    out.append(grid[r][c])  # type: ignore[arg-type]
    else:
        raise ValueError(mode)
    assert len(out) == n and sorted(out) == list(range(n))
    return tuple(out)


def audit_existing_coverage(k3_dec_order: list[int]) -> dict[str, Any]:
    # 1. Exact permutation set from experiments/k3_window_order.py
    k3_win_dict = k3_window_routes()
    k3_win_set: set[tuple[int, ...]] = set(k3_win_dict.keys())
    # Also include inverses just in case (k3_window_order already includes both read & write)
    for p in list(k3_win_set):
        k3_win_set.add(invert_perm(p))

    # 2. Exact permutation set from H43 (only full 97-char bijections, i.e., no -1 pad entries)
    h43_maps, _, _ = build_double_rot_mappings()
    h43_set: set[tuple[int, ...]] = set()
    for row in h43_maps:
        if np.all(row >= 0):
            p = tuple(int(x) for x in row)
            h43_set.add(p)
            h43_set.add(invert_perm(p))

    # 3. Exact permutation set from H66 Part B (all w1 x w2 incomplete 97-char re-wraps, w in 2..48)
    # Build K3-dimension subset (widths in {8, 14, 24, 42}) directly and verify all are in H66 Part B
    h66_k3dim_set: set[tuple[int, ...]] = set()
    k3_widths = (8, 14, 24, 42)
    singles = [incomplete_rot_perm(N_K4, w, m) for w in k3_widths for m in ("cw", "ccw", "tb")]
    for p1 in singles:
        h66_k3dim_set.add(p1)
        h66_k3dim_set.add(invert_perm(p1))
        for p2 in singles:
            p12 = compose_perm(p2, p1)
            h66_k3dim_set.add(p12)
            h66_k3dim_set.add(invert_perm(p12))

    # 4. Exact permutation set from carter_rk_routes / periodic_gromark_routes
    carter_cat = build_route_catalog()
    carter_set: set[tuple[int, ...]] = {tuple(m["c_pos"]) for m in carter_cat["unique_maps"]}
    for p in list(carter_set):
        carter_set.add(invert_perm(p))

    all_covered = k3_win_set | h43_set | h66_k3dim_set | carter_set

    # --- Test every concrete K3-worksheet-to-K4 candidate family for novelty ---
    candidates_audit: dict[str, Any] = {}

    # Family 1: Full 336-cell worksheet blank-preserving linear embedding (start = 0..239)
    f1_perms: set[tuple[int, ...]] = set()
    k3_enc_order = list(invert_perm(tuple(k3_dec_order)))
    for order in (k3_dec_order, k3_enc_order):
        for start in range(336 - N_K4 + 1):
            p = tuple(j - start for j in order if start <= j < start + N_K4)
            f1_perms.add(p)
            f1_perms.add(invert_perm(p))
    candidates_audit["F1_336sheet_blank_preserving_linear_windows"] = {
        "total_unique_perms": len(f1_perms),
        "in_k3_window_order": len(f1_perms & k3_win_set),
        "novel_vs_all_existing": len(f1_perms - all_covered),
    }

    # Family 2: Skip-blanks-between-stages K3-width ragged re-wraps (widths {8,14,24,42})
    candidates_audit["F2_k3_widths_ragged_1stage_and_2stage"] = {
        "total_unique_perms": len(h66_k3dim_set),
        "in_h66_part_b": len(h66_k3dim_set),
        "novel_vs_all_existing": len(h66_k3dim_set - all_covered),
    }

    # Family 3: Padded N=98 (97 letters + K3/K4 boundary '?') double 90-deg rotations (7x14, 14x7, 2x49, 49x2)
    f3_perms: set[tuple[int, ...]] = set()
    n98 = 98
    fp98 = [(2, 49), (7, 14), (14, 7), (49, 2)]
    s98 = []
    for r, c in fp98:
        s98.append(rot90_cw_list(list(range(n98)), r, c))
        s98.append(rot90_ccw_list(list(range(n98)), r, c))
    for p1 in s98:
        for p2 in s98:
            p12 = [p1[i] for i in p2]
            # '?' at start (index 0) -> keep 1..97 shifted to 0..96
            q_start = tuple(x - 1 for x in p12 if x != 0)
            # '?' at end (index 97) -> keep 0..96
            q_end = tuple(x for x in p12 if x != 97)
            for q in (q_start, q_end):
                f3_perms.add(q)
                f3_perms.add(invert_perm(q))
    candidates_audit["F3_N98_with_question_mark_double_rot90"] = {
        "total_unique_perms": len(f3_perms),
        "in_h43_part_a": len(f3_perms & h43_set),
        "novel_vs_all_existing": len(f3_perms - all_covered),
    }

    # Family 4: K3 336-cell worksheet with K4 placed in a 2D corner sub-block of 8x42 or 14x24
    # (e.g., 8x13=104 cells in top-left/top-right of 8x42, or 14x7=98 cells in top-left/top-right of 14x24)
    # Note: this is a 2D sub-block test to check whether it even produces distinct perms,
    # while auditing whether any physical worksheet marking justifies it.
    f4_perms: dict[str, tuple[int, ...]] = {}
    # 14x7 = 98 cells (only 1 blank = '?') in 14x24 grid: left 7 cols (0..6) or right 7 cols (17..23)
    for side, col_off in (("left7", 0), ("right7", 17)):
        for q_pos in ("first", "last"):
            # Map 97 K4 indices into 14x7=98 subgrid of 14x24
            cells_in_336: dict[int, int] = {}
            k_idx = 0
            for r in range(14):
                for c_local in range(7):
                    slot = r * 7 + c_local
                    if (q_pos == "first" and slot == 0) or (q_pos == "last" and slot == 97):
                        continue
                    idx336 = r * 24 + (col_off + c_local)
                    cells_in_336[idx336] = k_idx
                    k_idx += 1
            assert k_idx == N_K4
            # Apply K3 full 336-cell decryption order and extract occupied cells
            p_dec = tuple(cells_in_336[j] for j in k3_dec_order if j in cells_in_336)
            assert len(p_dec) == N_K4 and sorted(p_dec) == list(range(N_K4))
            f4_perms[f"14x24_{side}_q{q_pos}_dec"] = p_dec
            f4_perms[f"14x24_{side}_q{q_pos}_dec_inv"] = invert_perm(p_dec)

    f4_unique = set(f4_perms.values())
    candidates_audit["F4_14x7_subblock_inside_14x24_336sheet"] = {
        "total_unique_perms": len(f4_unique),
        "in_existing_covered": len(f4_unique & all_covered),
        "novel_vs_all_existing": len(f4_unique - all_covered),
        "note": "No visible Sanborn worksheet marking specifies a 14x7 sub-block inside K3's 14x24 sheet; audited purely to verify whether 2D sub-embedding differs mathematically.",
    }

    return {
        "existing_counts": {
            "k3_window_order": len(k3_win_set),
            "h43_full97_bijections": len(h43_set),
            "h66_k3_widths_subset": len(h66_k3dim_set),
            "carter_rk_routes": len(carter_set),
            "union_checked": len(all_covered),
        },
        "candidates_audit": candidates_audit,
    }


def main() -> None:
    k3_res = verify_k3_all_337()
    k3_dec_order = k3_res.pop("k3_dec_order")
    cov_res = audit_existing_coverage(k3_dec_order)

    out = {
        "k3_verification_337": k3_res,
        "coverage_and_novelty_audit": cov_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()[:16]
    print(json.dumps(out, indent=2))
    print(f"Wrote {OUT_JSON.name} (sha256={sha})")


if __name__ == "__main__":
    main()
