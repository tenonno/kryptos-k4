#!/usr/bin/env python3
"""Measure exact graph structure, connected components, induced widths (upper bounds),
and elimination orders for all 44 `trans_then_rk` maps in the physical/K3 catalog.

Evaluates three clamping regimes distinctly:
  - `no_crib` (97 free nodes)
  - `bc_clamped` (86 free nodes; BERLINCLOCK 63..73 clamped)
  - `joint_clamped` (73 free nodes; BERLINCLOCK 63..73 + EASTNORTHEAST 21..33 clamped)

Induced widths are explicitly labeled as constructive upper bounds (from min-fill
and min-degree elimination heuristics), NOT claims of minimum treewidth without proof.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

from collections import deque
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GAP_DIR = ROOT / "experiments" / "running_key_followup" / "gap_model"
if str(GAP_DIR) not in sys.path:
    sys.path.insert(0, str(GAP_DIR))

from experiments.carter_rk_routes.routes import SIZE, build_route_catalog, invert_perm

JST = timezone(timedelta(hours=9))
SPARSE_DIR = Path(__file__).resolve().parent

BC_SET = set(range(63, 74))
ENE_SET = set(range(21, 34))
JOINT_SET = BC_SET | ENE_SET


def build_ttr_adj(k_pos: list[int], clamped: set[int]) -> dict[int, set[int]]:
    """Build undirected adjacency of merged pointwise variables X_p on free nodes.

    Edges:
      1. Plaintext chain: (p, p+1) for p = 0..N-2
      2. Key chain: (q[k], q[k+1]) where k_pos[q[k]] = k for k = 0..N-2
    Clamped nodes are removed (their factors become unary potentials on free neighbors).
    """
    n = len(k_pos)
    q = invert_perm(k_pos)
    free = [p for p in range(n) if p not in clamped]
    adj: dict[int, set[int]] = {p: set() for p in free}

    def add_edge(u: int, v: int) -> None:
        if u != v and u not in clamped and v not in clamped:
            adj[u].add(v)
            adj[v].add(u)

    for p in range(n - 1):
        add_edge(p, p + 1)
    for k in range(n - 1):
        add_edge(q[k], q[k + 1])
    return adj


def connected_components(adj: dict[int, set[int]]) -> list[list[int]]:
    visited: set[int] = set()
    comps: list[list[int]] = []
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        comp: list[int] = []
        dq = deque([node])
        visited.add(node)
        while dq:
            u = dq.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    dq.append(v)
        comps.append(sorted(comp))
    return comps


def eliminate_order(adj_sub: dict[int, set[int]], heuristic: str = "min_fill") -> tuple[int, list[int]]:
    """Compute elimination order and induced width upper bound on a single component."""
    g = {u: set(nbrs) for u, nbrs in adj_sub.items()}
    order: list[int] = []
    max_deg = 0

    while g:
        if heuristic == "min_degree":
            best_u = min(g.keys(), key=lambda u: (len(g[u]), u))
        else:
            # min_fill with tie-breaking by min_degree then node id
            best_u = None
            best_key = None
            for u, nbrs in g.items():
                d = len(nbrs)
                if d <= 1:
                    fill = 0
                else:
                    nl = list(nbrs)
                    fill = 0
                    for i in range(d):
                        ni = nl[i]
                        gni = g[ni]
                        for j in range(i + 1, d):
                            if nl[j] not in gni:
                                fill += 1
                key = (fill, d, u)
                if best_key is None or key < best_key:
                    best_key = key
                    best_u = u
            assert best_u is not None

        nbrs = g.pop(best_u)
        max_deg = max(max_deg, len(nbrs))
        order.append(best_u)
        # Connect clique among neighbors
        nl = list(nbrs)
        for u in nl:
            g[u].discard(best_u)
        for i in range(len(nl)):
            ui = nl[i]
            for j in range(i + 1, len(nl)):
                uj = nl[j]
                g[ui].add(uj)
                g[uj].add(ui)

    return max_deg, order


def analyze_regime(k_pos: list[int], clamped: set[int]) -> dict[str, Any]:
    adj = build_ttr_adj(k_pos, clamped)
    comps = connected_components(adj)
    comp_results: list[dict[str, Any]] = []
    overall_w = 0
    for comp in comps:
        cset = set(comp)
        sub = {u: (adj[u] & cset) for u in comp}
        w_mf, ord_mf = eliminate_order(sub, "min_fill")
        w_md, ord_md = eliminate_order(sub, "min_degree")
        if w_mf <= w_md:
            w_best, ord_best, heur = w_mf, ord_mf, "min_fill"
        else:
            w_best, ord_best, heur = w_md, ord_md, "min_degree"
        overall_w = max(overall_w, w_best)
        comp_results.append({
            "size": len(comp),
            "width_upper_bound": w_best,
            "heuristic": heur,
            "order": ord_best,
        })
    # Memory estimate for max clique factor (w+1 variables of size 26, float64)
    max_clique_entries = 26 ** (overall_w + 1)
    max_clique_mb = (max_clique_entries * 8) / (1024 * 1024)
    return {
        "n_free": len(adj),
        "n_components": len(comps),
        "component_sizes": [len(c) for c in comps],
        "induced_width_ub": overall_w,
        "max_clique_mb_f64": round(max_clique_mb, 4),
        "components": comp_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    cat = build_route_catalog()
    ttr_maps = [m for m in cat["unique_maps"] if m["order"] == "trans_then_rk"]
    assert len(ttr_maps) == 44

    # Deduplicate undirected graph topologies (fwd & rev share identical edge sets)
    topo_rows: list[dict[str, Any]] = []
    seen_route: set[str] = set()
    for m in ttr_maps:
        rname = m["label"].split("|")[0]
        is_canonical_topo = rname not in seen_route
        seen_route.add(rname)
        reg_no = analyze_regime(m["k_pos"], set())
        reg_bc = analyze_regime(m["k_pos"], BC_SET)
        reg_jt = analyze_regime(m["k_pos"], JOINT_SET)
        topo_rows.append({
            "label": m["label"],
            "route": rname,
            "family": m["family"],
            "key_orient": m["key_orient"],
            "canonical_undirected_topo": is_canonical_topo,
            "no_crib": reg_no,
            "bc_clamped": reg_bc,
            "joint_clamped": reg_jt,
        })

    # Summary by bc_clamped width
    w_hist: dict[int, int] = {}
    for row in topo_rows:
        w = row["bc_clamped"]["induced_width_ub"]
        w_hist[w] = w_hist.get(w, 0) + 1

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "n_ttr_maps": len(ttr_maps),
        "n_distinct_undirected_topologies": len(seen_route),
        "bc_clamped_width_ub_histogram_44_maps": {str(k): v for k, v in sorted(w_hist.items())},
        "routes": topo_rows,
    }
    out_path = SPARSE_DIR / "graph_complexity.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Graph complexity audit complete in {elapsed} s -> {out_path}")
    print(f"44 TTR maps ({len(seen_route)} distinct undirected topologies):")
    print(f"  BC-clamped width UB histogram (44 maps): {w_hist}")
    print("\nCanonical undirected topologies (22 routes x 2 key_orient = 44 maps):")
    for row in sorted([r for r in topo_rows if r["canonical_undirected_topo"]], key=lambda r: (r["bc_clamped"]["induced_width_ub"], r["route"])):
        nc = row["no_crib"]
        bc = row["bc_clamped"]
        jt = row["joint_clamped"]
        print(f"  {row['route']:34s} | no_crib w<={nc['induced_width_ub']:2d} | "
              f"bc w<={bc['induced_width_ub']:2d} (comps={bc['n_components']}, {bc['max_clique_mb_f64']:7.2f} MB) | "
              f"joint w<={jt['induced_width_ub']:2d} (comps={jt['n_components']})")


if __name__ == "__main__":
    main()
