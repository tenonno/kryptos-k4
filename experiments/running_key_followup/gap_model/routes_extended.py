#!/usr/bin/env python3
"""Route catalog with gap-topology strata + deduplicated sculpture-grounded manual sparse layouts.

Reuses the exact 92 unique (c_pos, k_pos) maps from `experiments.carter_rk_routes.routes`
and adds a separate, predeclared set of sculpture-grounded manual sparse layouts
checked for zero duplicates against both `carter_rk_routes` and `H46` (columnar w=2..7).
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.carter_rk_routes.routes import (
    COLS,
    ROWS,
    SIZE,
    WIDTH,
    build_route_catalog,
    invert_perm,
)

BC_IDX = list(range(63, 74))
ENE_IDX = list(range(21, 34))


def annotate_map_topology(m: dict[str, Any]) -> dict[str, Any]:
    kp = m["k_pos"]
    bc_k = sorted(kp[p] for p in BC_IDX)
    ene_k = sorted(kp[p] for p in ENE_IDX)
    gaps_bc = [bc_k[i + 1] - bc_k[i] for i in range(len(bc_k) - 1)]
    gaps_ene = [ene_k[i + 1] - ene_k[i] for i in range(len(ene_k) - 1)]
    frac_adj_bc = sum(1 for g in gaps_bc if g == 1) / len(gaps_bc)
    frac_adj_ene = sum(1 for g in gaps_ene if g == 1) / len(gaps_ene)
    n_short_bc = sum(1 for g in gaps_bc if g in (2, 3))
    n_short_ene = sum(1 for g in gaps_ene if g in (2, 3))

    bc_arr = np.array(bc_k, dtype=np.int32)
    ene_dists = [int(np.min(np.abs(bc_arr - t))) for t in ene_k]
    n_ene_adj_bc = sum(1 for d in ene_dists if d == 1)
    n_ene_d2_bc = sum(1 for d in ene_dists if d <= 2)

    if frac_adj_bc == 0.0:
        adj_stratum = "adj_zero"
    elif frac_adj_bc < 0.8:
        adj_stratum = "adj_partial"
    else:
        adj_stratum = "adj_high"

    gap_stratum = "short_gaps_2_3" if n_short_bc > 0 else "no_short_gaps"

    out = dict(m)
    out["topology"] = {
        "frac_adj_bc": round(frac_adj_bc, 4),
        "frac_adj_ene": round(frac_adj_ene, 4),
        "n_short_gaps_bc": n_short_bc,
        "n_short_gaps_ene": n_short_ene,
        "mean_gap_bc": round(float(np.mean(gaps_bc)), 3),
        "max_gap_bc": int(max(gaps_bc)),
        "n_ene_adj_bc": n_ene_adj_bc,
        "n_ene_d2_bc": n_ene_d2_bc,
        "adj_stratum": adj_stratum,
        "gap_stratum": gap_stratum,
    }
    return out


def _h46_columnar_perms(n: int = SIZE) -> set[tuple[int, ...]]:
    """Build exact set of H46 columnar permutations (w=2..7, fwd & inv) for duplicate audit."""
    seen: set[tuple[int, ...]] = set()
    for w in range(2, 8):
        cols_list = [list(range(c, n, w)) for c in range(w)]
        for order in permutations(range(w)):
            p = tuple(idx for c in order for idx in cols_list[c])
            seen.add(p)
            seen.add(tuple(invert_perm(list(p))))
    return seen


def build_all_route_families() -> dict[str, Any]:
    base_cat = build_route_catalog()
    base_maps = [annotate_map_topology(m) for m in base_cat["unique_maps"]]
    base_perms = {tuple(m["c_pos"]) for m in base_maps}
    base_ck = {(tuple(m["c_pos"]), tuple(m["k_pos"])) for m in base_maps}
    h46_perms = _h46_columnar_perms(SIZE)

    # Sculpture-grounded manual sparse layouts (physical 4/31/31/31 panel diagonals & left-aligned)
    # Left-aligned 4/31/31/31 coordinates: row 0 cols 0..3 ("OBKR"), rows 1..3 cols 0..30
    l_rows = [0] * 4 + [1] * 31 + [2] * 31 + [3] * 31
    l_cols = list(range(4)) + list(range(31)) * 3

    manual_raw: list[tuple[str, list[int]]] = [
        ("phys_4x31_antidiag", sorted(range(SIZE), key=lambda i: (ROWS[i] + COLS[i], ROWS[i]))),
        ("phys_4x31_maindiag", sorted(range(SIZE), key=lambda i: (COLS[i] - ROWS[i], ROWS[i]))),
        ("phys_4x31_left_col_tb", sorted(range(SIZE), key=lambda i: (l_cols[i], l_rows[i]))),
        ("phys_4x31_left_col_snake", sorted(range(SIZE), key=lambda i: (l_cols[i], l_rows[i] if l_cols[i] % 2 == 0 else -l_rows[i]))),
    ]

    manual_maps: list[dict[str, Any]] = []
    seen_manual_ck: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    dup_audit: list[dict[str, Any]] = []

    for base_name, perm in manual_raw:
        for dir_name, r in (("fwd", perm), ("inv", invert_perm(perm))):
            rt = tuple(r)
            in_base = rt in base_perms
            in_h46 = rt in h46_perms
            if in_base or in_h46:
                dup_audit.append({"name": f"{base_name}/{dir_name}", "in_carter_routes": in_base, "in_h46": in_h46})
                continue
            for order in ("rk_then_trans", "trans_then_rk"):
                for orient in ("fwd", "rev"):
                    c_pos = rt
                    if order == "rk_then_trans":
                        k_pos = tuple(range(SIZE)) if orient == "fwd" else tuple(SIZE - 1 - i for i in range(SIZE))
                    else:
                        k_pos = rt if orient == "fwd" else tuple(SIZE - 1 - v for v in rt)
                    ck = (c_pos, k_pos)
                    if ck in base_ck or ck in seen_manual_ck:
                        dup_audit.append({"name": f"{base_name}/{dir_name}|{order}|{orient}", "reason": "ck_duplicate"})
                        continue
                    seen_manual_ck.add(ck)
                    m_obj = {
                        "family": "manual_sculpture_sparse",
                        "route": f"{base_name}/{dir_name}",
                        "order": order,
                        "key_orient": orient,
                        "label": f"{base_name}/{dir_name}|{order}|{orient}",
                        "c_pos": list(c_pos),
                        "k_pos": list(k_pos),
                    }
                    manual_maps.append(annotate_map_topology(m_obj))

    return {
        "physical_k3_92": base_maps,
        "manual_sculpture_sparse": manual_maps,
        "duplicate_audit": dup_audit,
    }


if __name__ == "__main__":
    fams = build_all_route_families()
    print(f"physical_k3_92: {len(fams['physical_k3_92'])} maps")
    print(f"manual_sculpture_sparse: {len(fams['manual_sculpture_sparse'])} unique non-duplicate maps "
          f"(dups skipped: {len(fams['duplicate_audit'])})")
    for m in fams["manual_sculpture_sparse"][:6]:
        print(" ", m["label"], m["topology"])
