"""Exact Bipartite-Graph Sandwich Solver (PolySub1 -> Route -> PolySub2) in Python.

Uses the 24 independently verified unique physical/K3 routes from
experiments/carter_rk_routes/routes.py (no Carter text, <= 2 cores).
Verifies 4 positive case families (incl. non-involutive inverse, p1 != p2, both alphabet
orders, and composite mapping proof), runs exact K4 sweeps for p1,p2 in 2..12 and 2..16,
and exports routes_24.json for the 2-thread Rust 499-shuffle calibration binary.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import deque
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import chi_squared_english, index_of_coincidence
from experiments.carter_rk_routes.routes import build_route_catalog, invert_perm
from experiments.h70_graph_exact.run_h70_graph_exact import (
    BC_POS,
    BC_PT_STD,
    CRIB_POS,
    CRIB_PT_STD,
    DoubleConfig,
    ENE_POS,
    ENE_PT_STD,
    STD_IDX,
    build_h70_canonical_configs,
)

OUT_DIR = Path(__file__).resolve().parent
N_LEN = len(K4_CIPHERTEXT)


def encrypt_sandwich_stage_by_stage(
    pt_vals: list[int],
    cfg: DoubleConfig,
    k1: list[int],
    route_r: list[int],
    k2: list[int],
) -> list[int]:
    """Independent stage-by-stage encryption: S1 (source u) -> route r -> S2 (target r[u])."""
    p1, p2 = len(k1), len(k2)
    e1, e2 = cfg.l1.enc, cfg.l2.enc
    # Stage 1: inner substitution on source index u
    mid = [e1[pt_vals[u]][k1[u % p1]] for u in range(N_LEN)]
    # Stage 2: intermediate permutation N[r[u]] = mid[u]
    trans = [0] * N_LEN
    for u, z in enumerate(route_r):
        trans[z] = mid[u]
    # Stage 3: outer substitution on target index z
    ct = [e2[trans[z]][k2[z % p2]] for z in range(N_LEN)]
    return ct


def decrypt_sandwich_stage_by_stage(
    ct_vals: list[int],
    cfg: DoubleConfig,
    k1: list[int],
    route_r: list[int],
    k2: list[int],
) -> list[int]:
    """Independent stage-by-stage decryption: inv(S2) -> read route r -> inv(S1)."""
    p1, p2 = len(k1), len(k2)
    d1, d2 = cfg.l1.dec, cfg.l2.dec
    # Peel Stage 3 on target index z
    trans = [d2[ct_vals[z]][k2[z % p2]] for z in range(N_LEN)]
    # Peel Stage 2 via decryption read-route r[u]
    mid = [trans[route_r[u]] for u in range(N_LEN)]
    # Peel Stage 1 on source index u
    pt = [d1[mid[u]][k1[u % p1]] for u in range(N_LEN)]
    return pt


def solve_sandwich_bipartite(
    cfg: DoubleConfig,
    route_r: list[int],
    p1: int,
    p2: int,
    crib_pos_pt: list[tuple[int, int]],
    ct_vals: list[int],
    need_components: bool = False,
) -> dict[str, Any]:
    """Exact bipartite-graph solver for PolySub1(p1) -> route_r -> PolySub2(p2)."""
    m = cfg.m
    n_nodes = p1 + p2
    adj: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n_nodes)]
    ef = cfg.edge_fwd
    ei = cfg.edge_inv

    for u_pos, pt_v in crib_pos_pt:
        z_pos = route_r[u_pos]
        ct_v = ct_vals[z_pos]
        u = u_pos % p1
        v = p1 + (z_pos % p2)
        adj[u].append((v, ef[pt_v][ct_v]))
        adj[v].append((u, ei[pt_v][ct_v]))

    visited = [False] * n_nodes
    free_vars = 0
    total_solutions = 1
    n_components = 0
    comp_id_of = [-1] * n_nodes
    comp_val_maps: list[dict[int, list[int]]] = []

    for start in range(n_nodes):
        if visited[start]:
            continue
        if not adj[start]:
            visited[start] = True
            free_vars += 1
            continue

        cid = n_components
        n_components += 1
        comp_nodes = [start]
        visited[start] = True
        comp_id_of[start] = cid
        q = deque([start])
        while q:
            cur = q.popleft()
            for nxt, _ in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    comp_id_of[nxt] = cid
                    comp_nodes.append(nxt)
                    q.append(nxt)

        permitted = 0
        vmap: dict[int, list[int]] = {nd: [] for nd in comp_nodes} if need_components else {}
        for r_val in range(m):
            assign = [-1] * n_nodes
            assign[start] = r_val
            stack = [start]
            ok = True
            while stack and ok:
                cur = stack.pop()
                cval = assign[cur]
                for nxt, fmap in adj[cur]:
                    exp = fmap[cval]
                    prev = assign[nxt]
                    if prev == -1:
                        assign[nxt] = exp
                        stack.append(nxt)
                    elif prev != exp:
                        ok = False
                        break
            if ok:
                permitted += 1
                if need_components:
                    for nd in comp_nodes:
                        vmap[nd].append(assign[nd])

        if permitted == 0:
            return {"feasible": False, "total_solutions": 0, "free_vars": free_vars, "n_components": n_components}
        total_solutions *= permitted
        if need_components:
            comp_val_maps.append(vmap)

    total_solutions *= m ** free_vars
    out: dict[str, Any] = {
        "feasible": True,
        "total_solutions": total_solutions,
        "free_vars": free_vars,
        "n_components": n_components,
        "cyclomatic_number": len(crib_pos_pt) - (n_nodes - free_vars) + n_components,
    }
    if need_components:
        out["comp_id_of"] = comp_id_of
        out["comp_val_maps"] = comp_val_maps
    return out


def verify_four_positive_families(routes: list[dict], cfgs: list[DoubleConfig]) -> dict[str, Any]:
    """Verify 4 positive case families incl. non-involutive inverse, p1!=p2, both alphabet orders, composite proof."""
    by_name = {r["name"]: r["perm"] for r in routes}
    by_cfg = {c.label: c for c in cfgs}
    rng = random.Random(20261207)

    # Check non-involutivity of col_tb_lr and k3_cipher_window/first97
    r_phys_fwd = by_name["ragged_4_31x3/col_tb_lr/fwd"]
    r_phys_inv = by_name["ragged_4_31x3/col_tb_lr/inv"]
    assert r_phys_fwd != r_phys_inv and invert_perm(r_phys_fwd) == r_phys_inv
    assert [r_phys_fwd[r_phys_fwd[i]] for i in range(N_LEN)] != list(range(N_LEN)), "Expected non-involution"

    r_k3_fwd = by_name["k3_cipher_window/first97/fwd"]
    r_k3_inv = by_name["k3_cipher_window/first97/inv"]
    assert r_k3_fwd != r_k3_inv and invert_perm(r_k3_fwd) == r_k3_inv
    assert [r_k3_fwd[r_k3_fwd[i]] for i in range(N_LEN)] != list(range(N_LEN)), "Expected non-involution"

    cases = [
        ("F1a_phys_noninv_fwd", "ragged_4_31x3/col_tb_lr/fwd", "STD(Vig)->KRY(Beau)", 5, 7),
        ("F1b_phys_noninv_inv", "ragged_4_31x3/col_tb_lr/inv", "STD(Vig)->KRY(Beau)", 5, 7),
        ("F2a_k3_noninv_fwd", "k3_cipher_window/first97/fwd", "KRY(Beau)->STD(Vig)", 6, 11),
        ("F2b_k3_noninv_inv", "k3_cipher_window/first97/inv", "KRY(Beau)->STD(Vig)", 6, 11),
        ("F3_snake_beau_beau", "ragged_4_31x3/col_snake_lr/fwd", "KRY(Beau)->STD(Beau)", 8, 5),
        ("F4_identity_h70", "ragged_4_31x3/identity/fwd", "STD(Vig)->KRY(Vig)", 9, 4),
    ]
    full_cribs = list(zip(CRIB_POS, CRIB_PT_STD))
    results = []

    for label, rname, cname, p1, p2 in cases:
        assert p1 != p2
        r = by_name[rname]
        cfg = by_cfg[cname]
        pt = [rng.randrange(26) for _ in range(N_LEN)]
        for pos, ch in CRIB_CHARS.items():
            pt[pos] = STD_IDX[ch]
        k1 = [rng.randrange(26) for _ in range(p1)]
        k2 = [rng.randrange(26) for _ in range(p2)]

        # 1. Stage-by-stage encryption & decryption
        ct = encrypt_sandwich_stage_by_stage(pt, cfg, k1, r, k2)
        assert decrypt_sandwich_stage_by_stage(ct, cfg, k1, r, k2) == pt

        # 2. Proof of composite pointwise mapping:
        #    ct[r[u]] == enc2(enc1(pt[u], k1[u%p1]), k2[r[u]%p2]) for all u in 0..96
        for u in range(N_LEN):
            z = r[u]
            assert ct[z] == cfg.l2.enc[cfg.l1.enc[pt[u]][k1[u % p1]]][k2[z % p2]]
            assert cfg.edge_fwd[pt[u]][ct[z]][k1[u % p1]] == k2[z % p2]

        # 3. Exact graph solver recovery
        sol = solve_sandwich_bipartite(cfg, r, p1, p2, full_cribs, ct, need_components=True)
        assert sol["feasible"] and sol["total_solutions"] >= 1
        rk1 = [0] * p1
        rk2 = [0] * p2
        for vmap in sol["comp_val_maps"]:
            for nd, vals in vmap.items():
                if nd < p1:
                    rk1[nd] = vals[0]
                else:
                    rk2[nd - p1] = vals[0]
        dec = decrypt_sandwich_stage_by_stage(ct, cfg, rk1, r, rk2)
        assert all(dec[pos] == pt[pos] for pos in CRIB_POS)
        assert encrypt_sandwich_stage_by_stage(dec, cfg, rk1, r, rk2) == ct

        results.append({
            "case": label,
            "route": rname,
            "cfg": cname,
            "p1": p1,
            "p2": p2,
            "solutions": sol["total_solutions"],
            "verified": True,
        })
    return {"passed": len(results), "total": len(cases), "cases": results}


def main() -> None:
    t0 = time.perf_counter()
    cat = build_route_catalog()
    routes = cat["unique_routes"]
    assert len(routes) == 24
    # Export exact 24 routes for Rust calibration binary
    (OUT_DIR / "routes_24.json").write_text(json.dumps(routes, indent=2) + "\n", encoding="utf-8")

    cfgs = build_h70_canonical_configs()

    print("=== 1. Verify 4 Positive Case Families + Composite Mapping Proof ===")
    pos_ver = verify_four_positive_families(routes, cfgs)
    print(f"Positive families verified: {pos_ver['passed']}/{pos_ver['total']} PASS")

    k4_vals = [STD_IDX[c] for c in K4_CIPHERTEXT]
    full_cribs = list(zip(CRIB_POS, CRIB_PT_STD))
    bc_cribs = list(zip(BC_POS, BC_PT_STD))

    print("\n=== 2. Exact K4 Primary Sweep: p1, p2 in 2..12 (24 routes x 8 canonical x 121 = 23,232) ===")
    t1 = time.perf_counter()
    p12_joint_can = 0
    p12_joint_18 = 0
    p12_bc_can = 0
    p12_survivors = []
    for r_idx, r_obj in enumerate(routes):
        r = r_obj["perm"]
        for cfg in cfgs:
            for p1 in range(2, 13):
                for p2 in range(2, 13):
                    sj = solve_sandwich_bipartite(cfg, r, p1, p2, full_cribs, k4_vals, need_components=False)
                    if sj["feasible"]:
                        p12_joint_can += 1
                        p12_joint_18 += cfg.mult
                        p12_survivors.append({
                            "route": r_obj["name"],
                            "cfg": cfg.label,
                            "mult_18": cfg.mult,
                            "p1": p1,
                            "p2": p2,
                            "p_sum": p1 + p2,
                            "total_solutions": sj["total_solutions"],
                            "free_vars": sj["free_vars"],
                            "cyclomatic_number": sj["cyclomatic_number"],
                        })
                    sb = solve_sandwich_bipartite(cfg, r, p1, p2, bc_cribs, k4_vals, need_components=False)
                    if sb["feasible"]:
                        p12_bc_can += 1
    p12_elapsed = round(time.perf_counter() - t1, 3)
    p12_survivors.sort(key=lambda x: (x["p_sum"], x["total_solutions"], x["route"]))
    print(
        f"Primary p=2..12 finished in {p12_elapsed}s: joint={p12_joint_can}/23232 canonical "
        f"({p12_joint_18}/52272 H70-mode) | BC-only={p12_bc_can}/23232"
    )
    for s in p12_survivors[:15]:
        print("  SURVIVOR (p<=12):", s)

    print("\n=== 3. Extended Exact K4 Sweep: p1, p2 in 2..16 (24 routes x 8 canonical x 225 = 43,200) ===")
    t2 = time.perf_counter()
    p16_joint_can = 0
    p16_joint_18 = 0
    p16_bc_can = 0
    p16_min_sum = 999
    p16_by_sum: dict[int, int] = {}
    for r_obj in routes:
        r = r_obj["perm"]
        for cfg in cfgs:
            for p1 in range(2, 17):
                for p2 in range(2, 17):
                    sj = solve_sandwich_bipartite(cfg, r, p1, p2, full_cribs, k4_vals, need_components=False)
                    if sj["feasible"]:
                        p16_joint_can += 1
                        p16_joint_18 += cfg.mult
                        sm = p1 + p2
                        p16_by_sum[sm] = p16_by_sum.get(sm, 0) + 1
                        if sm < p16_min_sum:
                            p16_min_sum = sm
                    sb = solve_sandwich_bipartite(cfg, r, p1, p2, bc_cribs, k4_vals, need_components=False)
                    if sb["feasible"]:
                        p16_bc_can += 1
    p16_elapsed = round(time.perf_counter() - t2, 3)
    print(
        f"Extended p=2..16 finished in {p16_elapsed}s: joint={p16_joint_can}/43200 canonical "
        f"({p16_joint_18}/97200 H70-mode), min_p_sum={p16_min_sum} | BC-only={p16_bc_can}/43200"
    )
    print("  Joint feasible canonical by p1+p2:", dict(sorted(p16_by_sum.items())))

    # Verify full 97-char forward re-encryption of tightest survivor in p<=12 (if any)
    rep_check = None
    if p12_survivors:
        top = p12_survivors[0]
        r_top = next(x["perm"] for x in routes if x["name"] == top["route"])
        cfg_top = next(c for c in cfgs if c.label == top["cfg"])
        sol_top = solve_sandwich_bipartite(cfg_top, r_top, top["p1"], top["p2"], full_cribs, k4_vals, need_components=True)
        rk1 = [0] * top["p1"]
        rk2 = [0] * top["p2"]
        for vmap in sol_top["comp_val_maps"]:
            for nd, vals in vmap.items():
                if nd < top["p1"]:
                    rk1[nd] = vals[0]
                else:
                    rk2[nd - top["p1"]] = vals[0]
        dec = decrypt_sandwich_stage_by_stage(k4_vals, cfg_top, rk1, r_top, rk2)
        assert encrypt_sandwich_stage_by_stage(dec, cfg_top, rk1, r_top, rk2) == k4_vals
        pt_s = "".join(STD_ALPHABET[v] for v in dec)
        rep_check = {
            **top,
            "k1_shifts": rk1,
            "k2_shifts": rk2,
            "plaintext_97": pt_s,
            "forward_reencryption_exact": True,
            "ioc": round(index_of_coincidence(pt_s), 5),
            "chi2_english": round(chi_squared_english(pt_s), 2),
        }
        print("\nTightest p<=12 survivor representative re-encryption:")
        print(json.dumps(rep_check, indent=2))

    payload = {
        "positive_families": pos_ver,
        "k4_p2_12": {
            "total_canonical": 23232,
            "total_h70_18": 52272,
            "joint_feasible_canonical": p12_joint_can,
            "joint_feasible_18": p12_joint_18,
            "bc_only_feasible_canonical": p12_bc_can,
            "min_p_sum_joint": p12_survivors[0]["p_sum"] if p12_survivors else 999,
            "survivors": p12_survivors,
            "elapsed_sec": p12_elapsed,
        },
        "k4_p2_16": {
            "total_canonical": 43200,
            "total_h70_18": 97200,
            "joint_feasible_canonical": p16_joint_can,
            "joint_feasible_18": p16_joint_18,
            "bc_only_feasible_canonical": p16_bc_can,
            "min_p_sum_joint": p16_min_sum,
            "joint_by_p_sum": dict(sorted(p16_by_sum.items())),
            "elapsed_sec": p16_elapsed,
        },
        "representative_p12": rep_check,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (OUT_DIR / "python_exact_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved experiments/h70_route_sandwich/python_exact_results.json ({payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
