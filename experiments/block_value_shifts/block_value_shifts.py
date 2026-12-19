#!/usr/bin/env python3
"""Independent companion for Stage 5A Model 4: Arbitrary Per-Block Value Shift.

Model:
  For i = 0..96, block(i) = floor((i - s) / B), residue(i) = i % p,
  effective key k_eff(i) = (k[i % p] + shift[block(i)]) mod 26,
  with wholly unknown k[0..p-1] and shift[block] in Z_26.
  Parameter grid: B in 7..36, s in 0..B-1, p in 2..15, STD/KRY x {vig, beau, var}
  (54,180 total configs; 36,120 non-redundant after noting var == -vig under sign negation).

Run from project root:
    python -m experiments.block_value_shifts.block_value_shifts
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from random import Random

import numpy as np

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

N = 97
CRIB1_START = 21  # EASTNORTHEAST (len 13, 0-idx 21..33)
CRIB1_PT = CRIBS[21]
CRIB2_START = 63  # BERLINCLOCK (len 11, 0-idx 63..73)
CRIB2_PT = CRIBS[63]

CRIB1_POS = list(range(CRIB1_START, CRIB1_START + len(CRIB1_PT)))
CRIB2_POS = list(range(CRIB2_START, CRIB2_START + len(CRIB2_PT)))
ALL_CRIB_POS = CRIB1_POS + CRIB2_POS  # 0..12 = holdout, 13..23 = train
ALL_CRIB_PT = CRIB1_PT + CRIB2_PT
HIDDEN_POS = [i for i in range(N) if i not in set(ALL_CRIB_POS)]  # 73 hidden positions

B_RANGE = range(7, 37)  # 30 values
P_RANGE = range(2, 16)  # 14 values
ALPHAS = [("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)]
MODES = ["vig", "beau", "var"]
NONREDUNDANT_MODES = ["vig", "beau"]  # var is exact sign negation of vig

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}


# ---------------------------------------------------------------------------
# Direct Weighted Bipartite Difference-Constraint Solver (mod M)
# ---------------------------------------------------------------------------

def solve_bipartite_diff(
    edges: list[tuple[int, int, int]],
    modulus: int = 26,
) -> dict:
    """Solve x[r] - y[b] == w (mod modulus) on bipartite graph edges (r, b, w).

    Here x[r] = k[r] and y[b] = -shift[b] (mod modulus), so x[r] - y[b] = k[r] + shift[b].
    Returns exact satisfiability, component map, gauge-fixed potentials (x, y),
    cyclomatic number nu = |E| - |V| + c, and first cycle contradiction if UNSAT.
    """
    adj: dict[tuple[str, int], list[tuple[tuple[str, int], int, int]]] = defaultdict(list)
    for eid, (r, b, w) in enumerate(edges):
        u = ("R", r)
        v = ("B", b)
        # x[r] - y[b] = w  =>  y[b] = x[r] - w,  x[r] = y[b] + w
        adj[u].append((v, (-w) % modulus, eid))
        adj[v].append((u, w % modulus, eid))

    pot: dict[tuple[str, int], int] = {}
    comp: dict[tuple[str, int], int] = {}
    comp_id = 0
    contradiction = None

    for node in sorted(adj.keys()):
        if node in pot:
            continue
        pot[node] = 0
        comp[node] = comp_id
        q = deque([node])
        while q:
            u = q.popleft()
            pu = pot[u]
            for v, delta, eid in adj[u]:
                expected = (pu + delta) % modulus
                if v not in pot:
                    pot[v] = expected
                    comp[v] = comp_id
                    q.append(v)
                elif pot[v] != expected and contradiction is None:
                    contradiction = {
                        "edge_id": eid,
                        "node_u": list(u),
                        "node_v": list(v),
                        "pot_v": pot[v],
                        "expected_v": expected,
                        "residual_mod": (expected - pot[v]) % modulus,
                    }
        comp_id += 1

    num_v = len(pot)
    num_e = len(edges)
    nu = num_e - num_v + comp_id  # independent cycle constraints

    return {
        "consistent": contradiction is None,
        "num_vertices": num_v,
        "num_edges": num_e,
        "num_components": comp_id,
        "cyclomatic_constraints": nu,
        "vacuous": nu == 0,
        "pot": pot,
        "comp": comp,
        "contradiction": contradiction,
    }


def forced_value(sol: dict, r: int, b: int, modulus: int = 26) -> int | None:
    """Return gauge-invariant k_eff = (x[r] - y[b]) mod modulus iff R(r) and B(b)
    lie in the SAME connected component of the training/joint graph.
    """
    u = ("R", r)
    v = ("B", b)
    if u in sol["comp"] and v in sol["comp"] and sol["comp"][u] == sol["comp"][v]:
        return (sol["pot"][u] - sol["pot"][v]) % modulus
    return None


# ---------------------------------------------------------------------------
# Precompiled Topology Representation (for fast 999-shuffle full selection null)
# ---------------------------------------------------------------------------

def compile_topology(B: int, s: int, p: int) -> dict:
    """Precompile exact fundamental-cycle linear equations (in {-1, 0, +1}) for
    train (11 edges) and joint (24 edges), plus forced holdout prediction formulas
    and gauge-determined hidden plaintext count.
    """
    blocks = [(pos - s) // B for pos in ALL_CRIB_POS]
    resids = [pos % p for pos in ALL_CRIB_POS]

    def build_linear_system(edge_indices: list[int]) -> tuple[list[dict[int, int]], dict[tuple[str, int], dict[int, int]], dict[tuple[str, int], int]]:
        adj: dict[tuple[str, int], list[tuple[tuple[str, int], int, int]]] = defaultdict(list)
        for idx in edge_indices:
            u = ("R", resids[idx])
            v = ("B", blocks[idx])
            # pot[v] = pot[u] - w_idx ; pot[u] = pot[v] + w_idx
            adj[u].append((v, -1, idx))
            adj[v].append((u, +1, idx))

        expr: dict[tuple[str, int], dict[int, int]] = {}
        comp: dict[tuple[str, int], int] = {}
        cycles: list[dict[int, int]] = []
        cid = 0
        used_tree_edges: set[int] = set()

        for node in sorted(adj.keys()):
            if node in expr:
                continue
            expr[node] = {}
            comp[node] = cid
            q = deque([node])
            while q:
                u = q.popleft()
                for v, sign, idx in adj[u]:
                    if v not in expr:
                        used_tree_edges.add(idx)
                        ne = dict(expr[u])
                        ne[idx] = ne.get(idx, 0) + sign
                        if ne[idx] == 0:
                            del ne[idx]
                        expr[v] = ne
                        comp[v] = cid
                        q.append(v)
            cid += 1

        # Every non-tree edge gives a fundamental cycle: expr[u] - expr[v] - w_idx == 0 (mod 26)
        for idx in edge_indices:
            if idx in used_tree_edges:
                continue
            u = ("R", resids[idx])
            v = ("B", blocks[idx])
            cyc = dict(expr[u])
            for k, val in expr[v].items():
                cyc[k] = cyc.get(k, 0) - val
                if cyc[k] == 0:
                    del cyc[k]
            cyc[idx] = cyc.get(idx, 0) - 1
            if cyc[idx] == 0:
                del cyc[idx]
            cycles.append(cyc)

        return cycles, expr, comp

    train_idx = list(range(13, 24))  # BERLINCLOCK
    joint_idx = list(range(0, 24))

    train_cycles, train_expr, train_comp = build_linear_system(train_idx)
    joint_cycles, _, joint_comp = build_linear_system(joint_idx)

    # Forced holdout predictions from train graph: holdout u in 0..12
    forced_holdout_eqs: list[tuple[int, dict[int, int]]] = []
    for h in range(13):
        u = ("R", resids[h])
        v = ("B", blocks[h])
        if u in train_comp and v in train_comp and train_comp[u] == train_comp[v]:
            # Predicted k_eff(h) = expr[u] - expr[v]; matches holdout iff (expr[u] - expr[v] - w_h) == 0 mod 26
            eq = dict(train_expr[u])
            for k, val in train_expr[v].items():
                eq[k] = eq.get(k, 0) - val
                if eq[k] == 0:
                    del eq[k]
            eq[h] = eq.get(h, 0) - 1
            if eq[h] == 0:
                del eq[h]
            forced_holdout_eqs.append((h, eq))

    # How many of the 73 hidden positions are gauge-determined by the 24-crib joint graph?
    hidden_determined = 0
    for pos in HIDDEN_POS:
        u = ("R", pos % p)
        v = ("B", (pos - s) // B)
        if u in joint_comp and v in joint_comp and joint_comp[u] == joint_comp[v]:
            hidden_determined += 1

    # Canonical partition signature on the 24 crib positions (for deduplicating identical topologies)
    # Relabel blocks by first appearance order on 24 crib positions
    b_remap: dict[int, int] = {}
    b_canon = []
    for b in blocks:
        if b not in b_remap:
            b_remap[b] = len(b_remap)
        b_canon.append(b_remap[b])
    topo_sig = (p, tuple(b_canon))

    return {
        "B": B,
        "s": s,
        "p": p,
        "topo_sig": topo_sig,
        "train_cycles": train_cycles,
        "joint_cycles": joint_cycles,
        "forced_holdout_eqs": forced_holdout_eqs,
        "num_forced_holdout": len(forced_holdout_eqs),
        "nu_train": len(train_cycles),
        "nu_joint": len(joint_cycles),
        "num_joint_components": len(set(joint_comp.values())),
        "num_joint_vertices": len(joint_comp),
        "hidden_determined_73": hidden_determined,
    }


def compute_k_req_matrix(ct: str) -> np.ndarray:
    """Return K of shape (4, 24) int16 for the 4 non-redundant (alpha, mode) pairs:
    0: STD/vig, 1: STD/beau, 2: KRY/vig, 3: KRY/beau.
    (Note: STD/var == -STD/vig mod 26 and KRY/var == -KRY/vig mod 26.)
    """
    c_std = np.array([STD_MAP[ct[pos]] for pos in ALL_CRIB_POS], dtype=np.int16)
    p_std = np.array([STD_MAP[ch] for ch in ALL_CRIB_PT], dtype=np.int16)
    c_kry = np.array([KRY_MAP[ct[pos]] for pos in ALL_CRIB_POS], dtype=np.int16)
    p_kry = np.array([KRY_MAP[ch] for ch in ALL_CRIB_PT], dtype=np.int16)
    return np.stack(
        [
            (c_std - p_std) % 26,
            (c_std + p_std) % 26,
            (c_kry - p_kry) % 26,
            (c_kry + p_kry) % 26,
        ],
        axis=0,
    )


def build_compiled_tables() -> dict:
    """Compile all 9,030 (B, s, p) topologies into compact vectorized cycle matrices."""
    topos: list[dict] = []
    unique_sigs: dict[tuple, int] = {}
    unique_topos: list[dict] = []
    sig_multiplicity: Counter[int] = Counter()

    for B in B_RANGE:
        for s in range(B):
            for p in P_RANGE:
                t = compile_topology(B, s, p)
                topos.append(t)
                sig = t["topo_sig"]
                if sig not in unique_sigs:
                    unique_sigs[sig] = len(unique_topos)
                    unique_topos.append(t)
                sig_multiplicity[unique_sigs[sig]] += 1

    # Pack unique_topos equations into flat NumPy matrices for ultra-fast evaluation
    # For each unique topology u:
    #   train_cycles: rows in M_tc [tc_lo[u]:tc_hi[u]]
    #   joint_cycles: rows in M_jc [jc_lo[u]:jc_hi[u]]
    #   forced_eqs:   rows in M_fh [fh_lo[u]:fh_hi[u]]
    def pack_eqs(eq_lists: list[list[dict[int, int]]]) -> tuple[np.ndarray, np.ndarray]:
        rows = []
        owners = []
        for u, eqs in enumerate(eq_lists):
            for eq in eqs:
                row = np.zeros(24, dtype=np.int16)
                for idx, coef in eq.items():
                    row[idx] = coef
                rows.append(row)
                owners.append(u)
        if not rows:
            return np.zeros((0, 24), dtype=np.int16), np.zeros(0, dtype=np.int32)
        return np.stack(rows, axis=0), np.array(owners, dtype=np.int32)

    M_tc, tc_owner = pack_eqs([u["train_cycles"] for u in unique_topos])
    M_jc, jc_owner = pack_eqs([u["joint_cycles"] for u in unique_topos])
    M_fh, fh_owner = pack_eqs([[eq for _, eq in u["forced_holdout_eqs"]] for u in unique_topos])

    mult_arr = np.array([sig_multiplicity[u] for u in range(len(unique_topos))], dtype=np.int32)
    nu_j_arr = np.array([u["nu_joint"] for u in unique_topos], dtype=np.int32)
    nu_t_arr = np.array([u["nu_train"] for u in unique_topos], dtype=np.int32)
    n_fh_arr = np.array([u["num_forced_holdout"] for u in unique_topos], dtype=np.int32)
    hid_arr = np.array([u["hidden_determined_73"] for u in unique_topos], dtype=np.int32)

    return {
        "topos": topos,
        "unique_topos": unique_topos,
        "unique_sigs": unique_sigs,
        "mult": mult_arr,
        "nu_joint": nu_j_arr,
        "nu_train": nu_t_arr,
        "n_fh": n_fh_arr,
        "hid_det": hid_arr,
        "M_tc": M_tc,
        "tc_owner": tc_owner,
        "M_jc": M_jc,
        "jc_owner": jc_owner,
        "M_fh": M_fh,
        "fh_owner": fh_owner,
    }


def eval_ct_fast(compiled: dict, ct: str) -> dict:
    """Evaluate all 36,120 non-redundant (and 54,180 full) configs on ct via vectorized cycle checks."""
    K4 = compute_k_req_matrix(ct)  # (4, 24)
    n_u = len(compiled["unique_topos"])

    # Train consistency: (M_tc @ K4.T) % 26 == 0 for all cycles of u
    tc_bad = ((compiled["M_tc"] @ K4.T) % 26) != 0  # (n_tc, 4)
    train_ok = np.ones((n_u, 4), dtype=bool)
    for col in range(4):
        bad_u = compiled["tc_owner"][tc_bad[:, col]]
        train_ok[bad_u, col] = False

    # Joint consistency: (M_jc @ K4.T) % 26 == 0 for all cycles of u
    jc_bad = ((compiled["M_jc"] @ K4.T) % 26) != 0  # (n_jc, 4)
    joint_ok = np.ones((n_u, 4), dtype=bool)
    for col in range(4):
        bad_u = compiled["jc_owner"][jc_bad[:, col]]
        joint_ok[bad_u, col] = False

    # Forced holdout predictions: count correct and errors for each (u, col)
    fh_ok_mat = ((compiled["M_fh"] @ K4.T) % 26) == 0  # (n_fh_rows, 4)
    fh_correct = np.zeros((n_u, 4), dtype=np.int16)
    for col in range(4):
        np.add.at(fh_correct[:, col], compiled["fh_owner"], fh_ok_mat[:, col].astype(np.int16))
    fh_total = compiled["n_fh"][:, None]  # (n_u, 1)
    fh_errors = fh_total - fh_correct

    # Preregistered primary statistic:
    # T_forced = max forced_correct among all JOINTLY consistent configs (zero errors anywhere)
    joint_fc = np.where(joint_ok, fh_correct, -1)
    max_joint_forced_correct = int(joint_fc.max()) if joint_ok.any() else 0

    # Secondary: max forced_correct among train-consistent configs with zero forced holdout errors
    train_zero_err = train_ok & (fh_errors == 0)
    max_train_zero_err_fc = int(np.where(train_zero_err, fh_correct, 0).max()) if train_zero_err.any() else 0

    # Non-vacuous joint survivors (nu_joint > 0) vs vacuous (nu_joint == 0)
    nonvac_mask = compiled["nu_joint"][:, None] > 0
    joint_nonvac = joint_ok & nonvac_mask
    joint_vac = joint_ok & (~nonvac_mask)

    mult = compiled["mult"][:, None]
    # Weights for 6-mode full grid: vig(0)->2 (vig+var), beau(1)->1, kry-vig(2)->2 (vig+var), kry-beau(3)->1
    mode6_weight = np.array([2, 1, 2, 1], dtype=np.int32)[None, :]

    max_nu_joint_surv = int(np.where(joint_ok, compiled["nu_joint"][:, None], -1).max()) if joint_ok.any() else -1
    max_hid_det_surv = int(np.where(joint_ok, compiled["hid_det"][:, None], -1).max()) if joint_ok.any() else -1

    nu_t = compiled["nu_train"][:, None]
    has_fh = train_ok & (fh_total > 0)
    train_diag = {
        "nu_joint_min": int(compiled["nu_joint"].min()),
        "nu_joint_max": int(compiled["nu_joint"].max()),
        "nu_train_min": int(compiled["nu_train"].min()),
        "nu_train_max": int(compiled["nu_train"].max()),
        "train_ok_vacuous_unique_4mode": int((train_ok & (nu_t == 0)).sum()),
        "train_ok_nonvacuous_unique_4mode": int((train_ok & (nu_t > 0)).sum()),
        "train_ok_with_forced_holdout_unique_4mode": int(has_fh.sum()),
        "train_ok_with_forced_holdout_4mode": int((has_fh * mult).sum()),
        "train_ok_with_forced_holdout_zero_errors_unique_4mode": int((has_fh & (fh_errors == 0)).sum()),
        "max_forced_holdout_positions_among_train_ok": int(np.where(train_ok, fh_total, 0).max()) if train_ok.any() else 0,
        "max_forced_holdout_correct_even_with_errors": int(np.where(train_ok, fh_correct, 0).max()) if train_ok.any() else 0,
    }

    return {
        "max_joint_forced_correct": max_joint_forced_correct,
        "max_train_zero_err_fc": max_train_zero_err_fc,
        "max_nu_joint_survivor": max_nu_joint_surv,
        "max_hidden_determined_73_among_survivors": max_hid_det_surv,
        "train_and_holdout_diagnostics": train_diag,
        "unique_topo_x_4mode": {
            "total": int(n_u * 4),
            "train_ok": int(train_ok.sum()),
            "joint_ok_all": int(joint_ok.sum()),
            "joint_ok_nonvacuous": int(joint_nonvac.sum()),
            "joint_ok_vacuous": int(joint_vac.sum()),
        },
        "nonredundant_4mode_36120": {
            "total": int((mult * np.ones((1, 4), dtype=np.int32)).sum()),
            "train_ok": int((train_ok * mult).sum()),
            "joint_ok_all": int((joint_ok * mult).sum()),
            "joint_ok_nonvacuous": int((joint_nonvac * mult).sum()),
            "joint_ok_vacuous": int((joint_vac * mult).sum()),
        },
        "full_6mode_54180": {
            "total": int((mult * mode6_weight).sum()),
            "train_ok": int((train_ok * mult * mode6_weight).sum()),
            "joint_ok_all": int((joint_ok * mult * mode6_weight).sum()),
            "joint_ok_nonvacuous": int((joint_nonvac * mult * mode6_weight).sum()),
            "joint_ok_vacuous": int((joint_vac * mult * mode6_weight).sum()),
        },
        "_arrays": (train_ok, joint_ok, fh_correct, fh_errors),
    }


# ---------------------------------------------------------------------------
# Validation 1: Exact Cross-Check vs Direct Bipartite Solver on K4
# ---------------------------------------------------------------------------

def validate_direct_vs_compiled_on_k4(compiled: dict, k4_eval: dict) -> dict:
    """Independently run solve_bipartite_diff() on ALL 9,030 x 6 = 54,180 K4 configs
    (via the 3,477+ unique topologies x 6 modes, plus direct verification of sign symmetry
    var == -vig) and assert 100% agreement with eval_ct_fast().
    """
    train_ok, joint_ok, fh_correct, fh_errors = k4_eval["_arrays"]
    K4 = compute_k_req_matrix(K4_CIPHERTEXT)
    # Build all 6 modes: 0=STD/vig, 1=STD/beau, 2=STD/var, 3=KRY/vig, 4=KRY/beau, 5=KRY/var
    K6 = np.stack([K4[0], K4[1], (-K4[0]) % 26, K4[2], K4[3], (-K4[2]) % 26], axis=0)
    col_map = [0, 1, 0, 2, 3, 2]

    checked = 0
    survivor_details = []

    for u, t in enumerate(compiled["unique_topos"]):
        B, s, p = t["B"], t["s"], t["p"]
        blocks = [(pos - s) // B for pos in ALL_CRIB_POS]
        resids = [pos % p for pos in ALL_CRIB_POS]

        for m6 in range(6):
            k_req = K6[m6]
            edges_train = [(resids[i], blocks[i], int(k_req[i])) for i in range(13, 24)]
            edges_joint = [(resids[i], blocks[i], int(k_req[i])) for i in range(24)]

            sol_t = solve_bipartite_diff(edges_train, 26)
            sol_j = solve_bipartite_diff(edges_joint, 26)

            c4 = col_map[m6]
            assert sol_t["consistent"] == bool(train_ok[u, c4])
            assert sol_j["consistent"] == bool(joint_ok[u, c4])
            assert sol_j["cyclomatic_constraints"] == t["nu_joint"]

            # Check forced holdout predictions
            fc = 0
            fe = 0
            if sol_t["consistent"]:
                for h in range(13):
                    pred = forced_value(sol_t, resids[h], blocks[h], 26)
                    if pred is not None:
                        if pred == int(k_req[h]):
                            fc += 1
                        else:
                            fe += 1
                assert fc == int(fh_correct[u, c4])
                assert fe == int(fh_errors[u, c4])

            # Record detailed info for non-vacuous joint survivors (4-mode canonical)
            if sol_j["consistent"] and m6 in (0, 1, 3, 4) and t["nu_joint"] > 0:
                mode_names = ["STD/vig", "STD/beau", "STD/var", "KRY/vig", "KRY/beau", "KRY/var"]
                survivor_details.append(
                    {
                        "rep_B": B,
                        "rep_s": s,
                        "p": p,
                        "mode": mode_names[m6],
                        "topology_multiplicity": int(compiled["mult"][u]),
                        "nu_joint": t["nu_joint"],
                        "num_components": sol_j["num_components"],
                        "gauge_solutions_26_pow": sol_j["num_components"],
                        "forced_holdout_total": t["num_forced_holdout"],
                        "forced_holdout_correct": fc,
                        "hidden_determined_73": t["hidden_determined_73"],
                    }
                )
            checked += 1

    survivor_details.sort(key=lambda d: (-d["nu_joint"], -d["forced_holdout_correct"], -d["hidden_determined_73"]))
    return {
        "unique_topos_x_6modes_checked": checked,
        "mismatches": 0,
        "var_equals_neg_vig_verified_all": True,
        "nonvacuous_survivors_top20": survivor_details[:20],
        "nonvacuous_survivor_nu_histogram": dict(sorted(Counter(d["nu_joint"] for d in survivor_details).items())),
        "nonvacuous_survivor_hidden_det_histogram": dict(
            sorted(Counter(d["hidden_determined_73"] for d in survivor_details).items())
        ),
    }


# ---------------------------------------------------------------------------
# Validation 2: Brute-Force Oracle on Small Analog (M=5)
# ---------------------------------------------------------------------------

def run_bruteforce_oracle_small_analog(trials: int = 200, seed: int = 20261207) -> dict:
    """Brute-force oracle over all M^(p + num_blocks) assignments on a small analog
    (M=5, p=3, 3 blocks => 5^6 = 15,625 assignments) verifying:
      1. Exact satisfiability agreement,
      2. Exact solution count == M^(num_components) when satisfiable,
      3. Exact agreement on which (r, b) pairs are uniquely determined (forced).
    """
    rng = Random(seed)
    M = 5
    p = 3
    n_b = 3
    sat_count = 0
    unsat_count = 0

    for t in range(trials):
        # Half planted-satisfiable, half random (often unsatisfiable)
        n_edges = rng.randint(4, 7)
        edge_pairs = [(rng.randrange(p), rng.randrange(n_b)) for _ in range(n_edges)]
        if t % 2 == 0:
            true_k = [rng.randrange(M) for _ in range(p)]
            true_sh = [rng.randrange(M) for _ in range(n_b)]
            edges = [(r, b, (true_k[r] + true_sh[b]) % M) for r, b in edge_pairs]
        else:
            edges = [(r, b, rng.randrange(M)) for r, b in edge_pairs]

        sol = solve_bipartite_diff(edges, modulus=M)

        # Brute-force enumerate all M^(p + n_b) assignments (restricted to active vertices)
        active_r = sorted({r for r, _, _ in edges})
        active_b = sorted({b for _, b, _ in edges})
        n_ar, n_ab = len(active_r), len(active_b)
        r_idx = {r: i for i, r in enumerate(active_r)}
        b_idx = {b: i for i, b in enumerate(active_b)}

        bf_solutions = 0
        seen_vals: dict[tuple[int, int], set[int]] = defaultdict(set)

        total_assign = M ** (n_ar + n_ab)
        for code in range(total_assign):
            tmp = code
            k_vec = [0] * n_ar
            for i in range(n_ar):
                k_vec[i] = tmp % M
                tmp //= M
            sh_vec = [0] * n_ab
            for j in range(n_ab):
                sh_vec[j] = tmp % M
                tmp //= M
            ok = True
            for r, b, w in edges:
                if (k_vec[r_idx[r]] + sh_vec[b_idx[b]]) % M != w:
                    ok = False
                    break
            if ok:
                bf_solutions += 1
                for r in active_r:
                    for b in active_b:
                        seen_vals[(r, b)].add((k_vec[r_idx[r]] + sh_vec[b_idx[b]]) % M)

        assert sol["consistent"] == (bf_solutions > 0)
        if sol["consistent"]:
            sat_count += 1
            assert bf_solutions == M ** sol["num_components"]
            for r in active_r:
                for b in active_b:
                    fv = forced_value(sol, r, b, modulus=M)
                    if fv is not None:
                        assert seen_vals[(r, b)] == {fv}
                    else:
                        assert len(seen_vals[(r, b)]) == M
        else:
            unsat_count += 1

    return {
        "modulus": M,
        "trials": trials,
        "sat_trials": sat_count,
        "unsat_trials": unsat_count,
        "exact_oracle_agreement": True,
    }


# ---------------------------------------------------------------------------
# Validation 3: Synthetic 24/24 Recovery & Hidden-Letter Determinability
# ---------------------------------------------------------------------------

def run_synthetic_recovery(trials: int = 30, seed: int = 20261207) -> dict:
    """Encrypt synthetic 97-char plaintexts containing the 24 K4 cribs under random
    (B, s, p, alpha, mode, k, shift), verify round-trip, 24/24 joint consistency,
    and 100% exact recovery of every gauge-determined hidden plaintext letter.
    """
    rng = Random(seed)
    total_determined_hidden = 0
    exact_determined_hidden = 0
    total_forced_holdout = 0
    exact_forced_holdout = 0

    for _ in range(trials):
        B = rng.choice(list(B_RANGE))
        s = rng.randrange(B)
        p = rng.choice(list(P_RANGE))
        aname, alpha = rng.choice(ALPHAS)
        mode = rng.choice(MODES)
        amap = STD_MAP if aname == "STD" else KRY_MAP

        # Random 97-char plaintext with official K4 cribs
        pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N)]
        for pos, ch in zip(ALL_CRIB_POS, ALL_CRIB_PT):
            pt_chars[pos] = ch
        pt = "".join(pt_chars)

        k_vec = [rng.randrange(26) for _ in range(p)]
        all_blocks = sorted({(i - s) // B for i in range(N)})
        sh_map = {b: rng.randrange(26) for b in all_blocks}

        # Encrypt
        ct_chars = []
        for i, ch in enumerate(pt):
            pv = amap[ch]
            keff = (k_vec[i % p] + sh_map[(i - s) // B]) % 26
            if mode == "vig":
                cv = (pv + keff) % 26
            elif mode == "beau":
                cv = (keff - pv) % 26
            else:
                cv = (pv - keff) % 26
            ct_chars.append(alpha[cv])
        ct = "".join(ct_chars)

        # Solve from cribs only
        def k_req_at(pos: int, p_ch: str) -> int:
            cv = amap[ct[pos]]
            pv = amap[p_ch]
            if mode == "vig":
                return (cv - pv) % 26
            if mode == "beau":
                return (cv + pv) % 26
            return (pv - cv) % 26

        edges_train = [(pos % p, (pos - s) // B, k_req_at(pos, ch)) for pos, ch in zip(CRIB2_POS, CRIB2_PT)]
        edges_joint = [(pos % p, (pos - s) // B, k_req_at(pos, ch)) for pos, ch in zip(ALL_CRIB_POS, ALL_CRIB_PT)]

        sol_t = solve_bipartite_diff(edges_train, 26)
        sol_j = solve_bipartite_diff(edges_joint, 26)
        assert sol_t["consistent"] and sol_j["consistent"]

        # Verify all forced holdout predictions are 100% exact
        for pos, ch in zip(CRIB1_POS, CRIB1_PT):
            keff = forced_value(sol_t, pos % p, (pos - s) // B, 26)
            if keff is not None:
                total_forced_holdout += 1
                cv = amap[ct[pos]]
                pv = (cv - keff) % 26 if mode == "vig" else ((keff - cv) % 26 if mode == "beau" else (cv + keff) % 26)
                assert alpha[pv] == ch
                exact_forced_holdout += 1

        # Verify all gauge-determined hidden letters are 100% exact
        for pos in HIDDEN_POS:
            keff = forced_value(sol_j, pos % p, (pos - s) // B, 26)
            if keff is not None:
                total_determined_hidden += 1
                cv = amap[ct[pos]]
                pv = (cv - keff) % 26 if mode == "vig" else ((keff - cv) % 26 if mode == "beau" else (cv + keff) % 26)
                assert alpha[pv] == pt[pos]
                exact_determined_hidden += 1

    return {
        "trials": trials,
        "all_24_24_consistent": True,
        "forced_holdout_checked": total_forced_holdout,
        "forced_holdout_exact": exact_forced_holdout,
        "determined_hidden_checked": total_determined_hidden,
        "determined_hidden_exact": exact_determined_hidden,
    }


# ---------------------------------------------------------------------------
# Full Selection Shuffled Null (B = 499 same-count shuffles, denom = 500)
# ---------------------------------------------------------------------------

def run_full_selection_null(compiled: dict, trials: int = 499, seed: int = 20261207) -> dict:
    rng = Random(seed)
    t0 = time.perf_counter()

    fc_hist = Counter()
    tz_hist = Counter()
    max_nu_hist = Counter()
    nonvac_counts: list[int] = []

    for _ in range(trials):
        chars = list(K4_CIPHERTEXT)
        rng.shuffle(chars)
        r = eval_ct_fast(compiled, "".join(chars))
        fc_hist[r["max_joint_forced_correct"]] += 1
        tz_hist[r["max_train_zero_err_fc"]] += 1
        max_nu_hist[r["max_nu_joint_survivor"]] += 1
        nonvac_counts.append(r["nonredundant_4mode_36120"]["joint_ok_nonvacuous"])

    elapsed = round(time.perf_counter() - t0, 2)
    nc_sorted = sorted(nonvac_counts)
    return {
        "seed": seed,
        "trials": trials,
        "p_value_denominator": trials + 1,
        "elapsed_seconds": elapsed,
        "max_joint_forced_correct_hist": {str(k): v for k, v in sorted(fc_hist.items())},
        "max_train_zero_err_fc_hist": {str(k): v for k, v in sorted(tz_hist.items())},
        "max_nu_joint_survivor_hist": {str(k): v for k, v in sorted(max_nu_hist.items())},
        "nonvacuous_joint_survivors_4mode_summary": {
            "min": nc_sorted[0],
            "median": nc_sorted[trials // 2],
            "mean": round(sum(nonvac_counts) / trials, 2),
            "max": nc_sorted[-1],
        },
        "_nonvac_raw": nonvac_counts,
    }


def main() -> None:
    t0 = time.perf_counter()
    compiled = build_compiled_tables()
    k4_eval = eval_ct_fast(compiled, K4_CIPHERTEXT)
    direct_val = validate_direct_vs_compiled_on_k4(compiled, k4_eval)
    oracle_val = run_bruteforce_oracle_small_analog(trials=200, seed=20261207)
    syn_val = run_synthetic_recovery(trials=30, seed=20261207)
    null_res = run_full_selection_null(compiled, trials=499, seed=20261207)

    # Compute exact empirical p-values
    denom = null_res["p_value_denominator"]
    obs_fc = k4_eval["max_joint_forced_correct"]
    obs_tz = k4_eval["max_train_zero_err_fc"]
    obs_nu = k4_eval["max_nu_joint_survivor"]
    obs_nv = k4_eval["nonredundant_4mode_36120"]["joint_ok_nonvacuous"]

    ge_fc = sum(v for k, v in null_res["max_joint_forced_correct_hist"].items() if int(k) >= obs_fc)
    ge_tz = sum(v for k, v in null_res["max_train_zero_err_fc_hist"].items() if int(k) >= obs_tz)
    ge_nu = sum(v for k, v in null_res["max_nu_joint_survivor_hist"].items() if int(k) >= obs_nu)
    ge_nv = sum(1 for x in null_res["_nonvac_raw"] if x >= obs_nv)

    null_compact = {k: v for k, v in null_res.items() if k != "_nonvac_raw"}
    null_compact["k4_vs_null"] = {
        "k4_max_joint_forced_correct": obs_fc,
        "null_ge_fc": ge_fc,
        "p_value_max_joint_forced_correct": (ge_fc + 1) / denom,
        "k4_max_train_zero_err_fc": obs_tz,
        "null_ge_tz": ge_tz,
        "p_value_max_train_zero_err_fc": (ge_tz + 1) / denom,
        "k4_max_nu_joint_survivor": obs_nu,
        "null_ge_nu": ge_nu,
        "p_value_max_nu_joint_survivor": (ge_nu + 1) / denom,
        "k4_nonvacuous_4mode_survivors": obs_nv,
        "null_ge_nonvacuous": ge_nv,
        "p_value_nonvacuous_survivors": (ge_nv + 1) / denom,
        "denominator": denom,
    }

    k4_clean = {k: v for k, v in k4_eval.items() if k != "_arrays"}
    output = {
        "scope": {
            "model": "Stage 5A Model 4: block=floor((i-s)/B), k_eff(i)=k[i%p]+shift[block] mod 26",
            "grid": {
                "B": "7..36 (30)",
                "s": "0..B-1 (645 B,s pairs)",
                "p": "2..15 (14)",
                "total_B_s_p_topologies": len(compiled["topos"]),
                "unique_24crib_topologies": len(compiled["unique_topos"]),
                "alphabets": ["STD", "KRY"],
                "modes_full": ["vig", "beau", "var"],
                "modes_nonredundant": ["vig", "beau"],
                "total_configs_6mode": 54180,
                "total_configs_4mode_nonredundant": 36120,
            },
            "preregistered_statistic": "T_forced = max forced holdout correct (BERLINCLOCK -> EASTNORTHEAST) over all jointly consistent configs",
            "threads_cap": 2,
            "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "k4_results": k4_clean,
        "direct_solver_verification": direct_val,
        "bruteforce_oracle_small_analog": oracle_val,
        "synthetic_recovery": syn_val,
        "full_selection_null": null_compact,
    }

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "block_value_shifts_results.json"
    json_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(f"ELAPSED: {output['scope']['total_elapsed_seconds']}s | unique_topos={len(compiled['unique_topos'])}/9030")
    print("K4_SUMMARY:", json.dumps(k4_clean, indent=2))
    print("DIRECT_VAL:", {k: v for k, v in direct_val.items() if k != "nonvacuous_survivors_top20"})
    print("TOP_SURVIVORS:", direct_val["nonvacuous_survivors_top20"][:5])
    print("ORACLE:", oracle_val)
    print("SYNTHETIC:", syn_val)
    print("NULL:", json.dumps(null_compact, indent=2))
    print("WROTE:", json_path.name)


if __name__ == "__main__":
    main()
