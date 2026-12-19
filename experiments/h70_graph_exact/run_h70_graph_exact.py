"""Exact Bipartite-Graph Algebraic Solver for H70 Non-Commutative Double Polyalphabetic Ciphers.

Follows experiments/h70_graph_exact/SPEC.md strictly (<= 2 cores, no registry edits).
Covers:
  1. Exact verification of H70 Rust sign/rank conventions & 18->8 mode equivalences.
  2. Small-modulus (m=6) exhaustive brute-force cross-check (cycles, acyclic, parallel, 0/many sols).
  3. Planted 97-char positive controls (24 cases) with full forward re-encryption checks.
  4. Exact K4 sweeps: H70 Part A+B (p1,p2 in 2..12 + Part A p1 in 13..14, p2 in 2..5)
     AND full extended grid p1,p2 in 2..26 (5,000 canonical = 11,250 H70-mode settings).
  5. BC-only forced ENE predictions including full permitted root domains (not just singletons).
  6. 999 whole-pipeline fixed-composition shuffled controls on H70 Part A+B (p1,p2 in 2..12).
  7. Representative forward re-encryption verification of a K4 survivor (if any).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import deque
from concurrent.futures import ProcessPoolExecutor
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

OUT_DIR = Path(__file__).resolve().parent
N_LEN = len(K4_CIPHERTEXT)
CRIB_POS: tuple[int, ...] = tuple(sorted(CRIB_CHARS.keys()))
ENE_POS: tuple[int, ...] = tuple(range(21, 34))
BC_POS: tuple[int, ...] = tuple(range(63, 74))

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
CRIB_PT_STD: tuple[int, ...] = tuple(STD_IDX[CRIB_CHARS[p]] for p in CRIB_POS)
ENE_PT_STD: tuple[int, ...] = tuple(STD_IDX[CRIB_CHARS[p]] for p in ENE_POS)
BC_PT_STD: tuple[int, ...] = tuple(STD_IDX[CRIB_CHARS[p]] for p in BC_POS)


# ---------------------------------------------------------------------------
# Generic Modulus-m Layer Tables (matches H70 Rust LayerTables identically)
# ---------------------------------------------------------------------------

class LayerTables:
    def __init__(self, alphabet: str, mode: str) -> None:
        self.alphabet = alphabet
        self.m = len(alphabet)
        self.mode = mode  # "Vig", "Beau", "Var"
        self.to_char = [ord(c) - 65 for c in alphabet]
        self.to_idx = [0] * self.m
        for i, c_val in enumerate(self.to_char):
            self.to_idx[c_val] = i

        m = self.m
        self.enc: list[list[int]] = [[0] * m for _ in range(m)]
        self.dec: list[list[int]] = [[0] * m for _ in range(m)]
        self.key_from_pair: list[list[int]] = [[0] * m for _ in range(m)]

        for p in range(m):
            pi = self.to_idx[p]
            for k in range(m):
                if mode == "Vig":
                    ci = (pi + k) % m
                elif mode == "Beau":
                    ci = (k - pi) % m
                elif mode == "Var":
                    ci = (pi - k) % m
                else:
                    raise ValueError(mode)
                self.enc[p][k] = self.to_char[ci]

        for c in range(m):
            ci = self.to_idx[c]
            for k in range(m):
                if mode == "Vig":
                    pi = (ci - k) % m
                elif mode == "Beau":
                    pi = (k - ci) % m
                elif mode == "Var":
                    pi = (ci + k) % m
                else:
                    raise ValueError(mode)
                self.dec[c][k] = self.to_char[pi]

        for p in range(m):
            pi = self.to_idx[p]
            for c in range(m):
                ci = self.to_idx[c]
                if mode == "Vig":
                    k = (ci - pi) % m
                elif mode == "Beau":
                    k = (ci + pi) % m
                elif mode == "Var":
                    k = (pi - ci) % m
                else:
                    raise ValueError(mode)
                self.key_from_pair[p][c] = k

        # Verify exact roundtrip and key_from_pair consistency
        for p in range(m):
            for k in range(m):
                c = self.enc[p][k]
                assert self.dec[c][k] == p
                assert self.key_from_pair[p][c] == k


class DoubleConfig:
    """One (a1(m1) -> a2(m2)) double-layer configuration with precomputed edge bijections."""

    def __init__(self, a1_name: str, a1_str: str, m1: str, a2_name: str, a2_str: str, m2: str, mult: int = 1) -> None:
        self.label = f"{a1_name}({m1})->{a2_name}({m2})"
        self.a1_name = a1_name
        self.a2_name = a2_name
        self.m1 = m1
        self.m2 = m2
        self.mult = mult  # multiplicity in the 18 frozen H70 configs
        self.l1 = LayerTables(a1_str, m1)
        self.l2 = LayerTables(a2_str, m2)
        m = self.l1.m
        self.m = m

        # Precompute edge bijections for every (pt, ct) pair:
        #   fwd[pt][ct][x] = y such that enc2(enc1(pt, x), y) == ct
        #   inv[pt][ct][y] = x such that enc2(enc1(pt, x), y) == ct
        self.edge_fwd: list[list[tuple[int, ...]]] = [[() for _ in range(m)] for _ in range(m)]
        self.edge_inv: list[list[tuple[int, ...]]] = [[() for _ in range(m)] for _ in range(m)]
        for pt in range(m):
            enc1_pt = self.l1.enc[pt]
            k1_pt = self.l1.key_from_pair[pt]
            for ct in range(m):
                dec2_ct = self.l2.dec[ct]
                fwd = [self.l2.key_from_pair[enc1_pt[x]][ct] for x in range(m)]
                inv = [k1_pt[dec2_ct[y]] for y in range(m)]
                # Verify bijectivity!
                for x in range(m):
                    assert inv[fwd[x]] == x
                self.edge_fwd[pt][ct] = tuple(fwd)
                self.edge_inv[pt][ct] = tuple(inv)

    def encrypt(self, pt_vals: list[int], k1: list[int], k2: list[int]) -> list[int]:
        p1, p2 = len(k1), len(k2)
        e1, e2 = self.l1.enc, self.l2.enc
        return [e2[e1[p][k1[i % p1]]][k2[i % p2]] for i, p in enumerate(pt_vals)]

    def decrypt(self, ct_vals: list[int], k1: list[int], k2: list[int]) -> list[int]:
        p1, p2 = len(k1), len(k2)
        d1, d2 = self.l1.dec, self.l2.dec
        return [d1[d2[c][k2[i % p2]]][k1[i % p1]] for i, c in enumerate(ct_vals)]


def build_h70_canonical_configs() -> list[DoubleConfig]:
    """Build the 8 canonical distinguishable configs covering all 18 H70 modes."""
    specs = [
        ("STD", STD_ALPHABET, "Vig", "KRY", KRYPTOS_ALPHABET, "Vig", 4),
        ("STD", STD_ALPHABET, "Vig", "KRY", KRYPTOS_ALPHABET, "Beau", 2),
        ("STD", STD_ALPHABET, "Beau", "KRY", KRYPTOS_ALPHABET, "Vig", 2),
        ("STD", STD_ALPHABET, "Beau", "KRY", KRYPTOS_ALPHABET, "Beau", 1),
        ("KRY", KRYPTOS_ALPHABET, "Vig", "STD", STD_ALPHABET, "Vig", 4),
        ("KRY", KRYPTOS_ALPHABET, "Vig", "STD", STD_ALPHABET, "Beau", 2),
        ("KRY", KRYPTOS_ALPHABET, "Beau", "STD", STD_ALPHABET, "Vig", 2),
        ("KRY", KRYPTOS_ALPHABET, "Beau", "STD", STD_ALPHABET, "Beau", 1),
    ]
    cfgs = [DoubleConfig(*s) for s in specs]
    assert sum(c.mult for c in cfgs) == 18
    return cfgs


# ---------------------------------------------------------------------------
# Exact Bipartite-Graph Solver (Handles Cycles, Acyclic, Parallel Edges, Free Vertices)
# ---------------------------------------------------------------------------

def solve_bipartite_exact(
    cfg: DoubleConfig,
    p1: int,
    p2: int,
    crib_entries: list[tuple[int, int, int]],  # (pos, pt_val, ct_val)
    need_components: bool = False,
) -> dict[str, Any]:
    """Exact solution counter & component-root solver for (cfg, p1, p2).

    Nodes 0..p1-1 are left vertices (x_u); nodes p1..p1+p2-1 are right vertices (y_v).
    Returns exact arbitrary-precision `total_solutions`, `free_vars`, `n_components`,
    `n_cycles`, and optionally full per-component permitted root domains + vertex maps.
    """
    m = cfg.m
    n_nodes = p1 + p2
    adj: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n_nodes)]
    ef = cfg.edge_fwd
    ei = cfg.edge_inv

    for pos, pt, ct in crib_entries:
        u = pos % p1
        v = p1 + (pos % p2)
        adj[u].append((v, ef[pt][ct]))
        adj[v].append((u, ei[pt][ct]))

    visited = [False] * n_nodes
    free_vars = 0
    total_solutions = 1
    n_components = 0
    n_edges_total = len(crib_entries)
    comp_id_of = [-1] * n_nodes
    comp_roots: list[list[int]] = []
    comp_val_maps: list[dict[int, list[int]]] = []  # comp_idx -> {node: [val_for_each_permitted_root]}

    for start in range(n_nodes):
        if visited[start]:
            continue
        if not adj[start]:
            visited[start] = True
            free_vars += 1
            continue

        # Discover connected component via BFS
        cid = n_components
        n_components += 1
        comp_nodes: list[int] = [start]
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

        # Test all m root values 0..m-1 at canonical root `start`
        permitted_roots: list[int] = []
        val_lists: dict[int, list[int]] = {nd: [] for nd in comp_nodes} if need_components else {}

        for r_val in range(m):
            assign = [-1] * n_nodes
            assign[start] = r_val
            stack = [start]
            ok = True
            while stack and ok:
                cur = stack.pop()
                cval = assign[cur]
                for nxt, fmap in adj[cur]:
                    expected = fmap[cval]
                    prev = assign[nxt]
                    if prev == -1:
                        assign[nxt] = expected
                        stack.append(nxt)
                    elif prev != expected:
                        ok = False
                        break
            if ok:
                permitted_roots.append(r_val)
                if need_components:
                    for nd in comp_nodes:
                        val_lists[nd].append(assign[nd])

        if not permitted_roots:
            total_solutions = 0
            if not need_components:
                return {
                    "feasible": False,
                    "total_solutions": 0,
                    "free_vars": free_vars,
                    "n_components": n_components,
                }
        else:
            total_solutions *= len(permitted_roots)

        if need_components:
            comp_roots.append(permitted_roots)
            comp_val_maps.append(val_lists)

    if total_solutions > 0:
        total_solutions *= m ** free_vars

    out: dict[str, Any] = {
        "feasible": total_solutions > 0,
        "total_solutions": total_solutions,
        "free_vars": free_vars,
        "n_components": n_components,
        "cyclomatic_number": n_edges_total - (n_nodes - free_vars) + n_components,
    }
    if need_components:
        out["comp_id_of"] = comp_id_of
        out["comp_roots"] = comp_roots
        out["comp_val_maps"] = comp_val_maps
    return out


def extract_representative_keys(sol: dict[str, Any], p1: int, p2: int) -> tuple[list[int], list[int]]:
    """Extract one concrete valid (k1, k2) from a feasible solve_bipartite_exact(need_components=True)."""
    assert sol["feasible"]
    k1 = [0] * p1
    k2 = [0] * p2
    for cid, vmap in enumerate(sol["comp_val_maps"]):
        for nd, vals in vmap.items():
            if nd < p1:
                k1[nd] = vals[0]
            else:
                k2[nd - p1] = vals[0]
    return k1, k2


# ---------------------------------------------------------------------------
# BC-Only Forced ENE Analysis (Including Full Permitted Root Domains)
# ---------------------------------------------------------------------------

def evaluate_bc_to_ene_root_domain(
    cfg: DoubleConfig,
    p1: int,
    p2: int,
    ct_vals: list[int],
) -> dict[str, Any]:
    """Train bipartite graph on BC (63..73) only; evaluate forced ENE (21..33) over full root domains."""
    bc_entries = [(pos, BC_PT_STD[idx], ct_vals[pos]) for idx, pos in enumerate(BC_POS)]
    bc_sol = solve_bipartite_exact(cfg, p1, p2, bc_entries, need_components=True)
    if not bc_sol["feasible"]:
        return {
            "bc_feasible": False,
            "bc_solutions": 0,
            "singleton_denom": 0,
            "singleton_hits": 0,
            "domain_denom": 0,
            "domain_hits": 0,
            "domain_info_gain_nats": 0.0,
        }

    comp_id_of = bc_sol["comp_id_of"]
    comp_val_maps = bc_sol["comp_val_maps"]
    d1 = cfg.l1.dec
    d2 = cfg.l2.dec
    m = cfg.m

    singleton_denom = 0
    singleton_hits = 0
    domain_denom = 0
    domain_hits = 0
    info_gain = 0.0

    for idx_e, pos in enumerate(ENE_POS):
        u = pos % p1
        v = p1 + (pos % p2)
        cu = comp_id_of[u]
        cv = comp_id_of[v]
        if cu == -1 or cv == -1:
            # At least one endpoint is free -> candidate set is all 26 letters
            continue
        c_val = ct_vals[pos]
        d2_c = d2[c_val]
        pt_true = ENE_PT_STD[idx_e]

        cand_set: set[int] = set()
        if cu == cv:
            # Coupled in the SAME BC component: iterate over shared permitted root index
            xs = comp_val_maps[cu][u]
            ys = comp_val_maps[cu][v]
            for x_val, y_val in zip(xs, ys):
                cand_set.add(d1[d2_c[y_val]][x_val])
        else:
            # Independent BC components: Cartesian product of permitted sets
            xs = set(comp_val_maps[cu][u])
            ys = set(comp_val_maps[cv][v])
            for y_val in ys:
                mid = d2_c[y_val]
                d1_mid = d1[mid]
                for x_val in xs:
                    cand_set.add(d1_mid[x_val])

        sz = len(cand_set)
        if sz < m:
            domain_denom += 1
            if pt_true in cand_set:
                domain_hits += 1
                info_gain += math.log(m / sz)
            if sz == 1:
                singleton_denom += 1
                if pt_true in cand_set:
                    singleton_hits += 1

    return {
        "bc_feasible": True,
        "bc_solutions": bc_sol["total_solutions"],
        "singleton_denom": singleton_denom,
        "singleton_hits": singleton_hits,
        "domain_denom": domain_denom,
        "domain_hits": domain_hits,
        "domain_info_gain_nats": round(info_gain, 6),
    }


# ---------------------------------------------------------------------------
# 1. Small-Modulus Exhaustive Cross-Check (m=6) & 18->8 Equivalence Check
# ---------------------------------------------------------------------------

def run_small_modulus_oracle() -> dict[str, Any]:
    """Exhaustively cross-check graph solver against brute-force 6^(p1+p2) on m=6."""
    a_std = "ABCDEF"
    a_kry = "CAFDBE"  # non-commuting 6-letter alphabet
    cfgs_6 = [
        DoubleConfig("A1", a_std, m1, "A2", a_kry, m2)
        for m1 in ("Vig", "Beau")
        for m2 in ("Vig", "Beau")
    ]
    rng = random.Random(20261207)
    checked = 0
    saw_zero = 0
    saw_one = 0
    saw_many = 0
    saw_cycle = 0
    saw_acyclic = 0
    saw_parallel = 0

    for cfg in cfgs_6:
        for p1 in (2, 3, 4):
            for p2 in (2, 3, 4):
                # Test 3 crib patterns: planted (guaranteed >=1), random (often 0), sparse (many/acyclic)
                for case_type in ("planted", "random", "sparse"):
                    n = 14
                    pt = [rng.randrange(6) for _ in range(n)]
                    if case_type == "planted":
                        k1 = [rng.randrange(6) for _ in range(p1)]
                        k2 = [rng.randrange(6) for _ in range(p2)]
                        ct = cfg.encrypt(pt, k1, k2)
                        positions = [0, 1, 2, 3, 4, 5, 8, 9]
                    elif case_type == "random":
                        ct = [rng.randrange(6) for _ in range(n)]
                        positions = [0, 1, 2, 3, 4, 5, 6, 7]
                    else:
                        k1 = [rng.randrange(6) for _ in range(p1)]
                        k2 = [rng.randrange(6) for _ in range(p2)]
                        ct = cfg.encrypt(pt, k1, k2)
                        positions = [0, 1, 5]  # sparse / acyclic

                    entries = [(pos, pt[pos], ct[pos]) for pos in positions]
                    sol = solve_bipartite_exact(cfg, p1, p2, entries, need_components=True)

                    # Independent brute-force count over all 6^(p1+p2) key pairs
                    brute = 0
                    for x_int in range(6 ** p1):
                        k1_t = [(x_int // (6 ** r)) % 6 for r in range(p1)]
                        for y_int in range(6 ** p2):
                            k2_t = [(y_int // (6 ** r)) % 6 for r in range(p2)]
                            ok = True
                            for pos, pv, cv in entries:
                                if cfg.l2.enc[cfg.l1.enc[pv][k1_t[pos % p1]]][k2_t[pos % p2]] != cv:
                                    ok = False
                                    break
                            if ok:
                                brute += 1

                    assert sol["total_solutions"] == brute, (
                        f"m=6 oracle mismatch on {cfg.label} p=({p1},{p2}) {case_type}: "
                        f"graph={sol['total_solutions']} vs brute={brute}"
                    )
                    if brute > 0:
                        rk1, rk2 = extract_representative_keys(sol, p1, p2)
                        for pos, pv, cv in entries:
                            assert cfg.l2.enc[cfg.l1.enc[pv][rk1[pos % p1]]][rk2[pos % p2]] == cv

                    checked += 1
                    if brute == 0: saw_zero += 1
                    elif brute == 1: saw_one += 1
                    else: saw_many += 1
                    if p1 == p2: saw_parallel += 1
                    if sol["cyclomatic_number"] > 0: saw_cycle += 1
                    else: saw_acyclic += 1

    # Also verify exact 18 -> 8 sign-equivalence on K4 for (p1=5, p2=7) and (p1=11, p2=12)
    k4_vals = [STD_IDX[c] for c in K4_CIPHERTEXT]
    k4_entries = [(pos, CRIB_PT_STD[i], k4_vals[pos]) for i, pos in enumerate(CRIB_POS)]
    for a1_n, a1_s, a2_n, a2_s in (("STD", STD_ALPHABET, "KRY", KRYPTOS_ALPHABET), ("KRY", KRYPTOS_ALPHABET, "STD", STD_ALPHABET)):
        for p1, p2 in ((5, 7), (11, 12)):
            c_vv = solve_bipartite_exact(DoubleConfig(a1_n, a1_s, "Vig", a2_n, a2_s, "Vig"), p1, p2, k4_entries)["total_solutions"]
            for m1, m2 in (("Vig", "Var"), ("Var", "Vig"), ("Var", "Var")):
                c_alt = solve_bipartite_exact(DoubleConfig(a1_n, a1_s, m1, a2_n, a2_s, m2), p1, p2, k4_entries)["total_solutions"]
                assert c_alt == c_vv
            c_vb = solve_bipartite_exact(DoubleConfig(a1_n, a1_s, "Vig", a2_n, a2_s, "Beau"), p1, p2, k4_entries)["total_solutions"]
            assert solve_bipartite_exact(DoubleConfig(a1_n, a1_s, "Var", a2_n, a2_s, "Beau"), p1, p2, k4_entries)["total_solutions"] == c_vb
            c_bv = solve_bipartite_exact(DoubleConfig(a1_n, a1_s, "Beau", a2_n, a2_s, "Vig"), p1, p2, k4_entries)["total_solutions"]
            assert solve_bipartite_exact(DoubleConfig(a1_n, a1_s, "Beau", a2_n, a2_s, "Var"), p1, p2, k4_entries)["total_solutions"] == c_bv

    return {
        "m6_checked": checked,
        "m6_all_exact": True,
        "saw_zero": saw_zero,
        "saw_one": saw_one,
        "saw_many": saw_many,
        "saw_cycle": saw_cycle,
        "saw_acyclic": saw_acyclic,
        "saw_parallel": saw_parallel,
        "equiv_18_to_8_verified": True,
    }


def run_planted_97_checks(cfgs: list[DoubleConfig]) -> dict[str, Any]:
    """24 planted 97-char K4-crib positives spanning cycles, acyclic, parallel edges, and all 8 modes."""
    rng = random.Random(19901103)
    period_pairs = [(5, 6), (7, 7), (11, 12)]  # cyclic, parallel, near-acyclic/long
    passed = 0
    for idx, cfg in enumerate(cfgs):
        for p1, p2 in period_pairs:
            pt = [rng.randrange(26) for _ in range(N_LEN)]
            for pos, ch in CRIB_CHARS.items():
                pt[pos] = STD_IDX[ch]
            k1 = [rng.randrange(26) for _ in range(p1)]
            k2 = [rng.randrange(26) for _ in range(p2)]
            ct = cfg.encrypt(pt, k1, k2)
            assert cfg.decrypt(ct, k1, k2) == pt

            entries = [(pos, pt[pos], ct[pos]) for pos in CRIB_POS]
            sol = solve_bipartite_exact(cfg, p1, p2, entries, need_components=True)
            assert sol["feasible"] and sol["total_solutions"] >= 1
            rk1, rk2 = extract_representative_keys(sol, p1, p2)
            dec = cfg.decrypt(ct, rk1, rk2)
            assert all(dec[pos] == pt[pos] for pos in CRIB_POS)
            assert cfg.encrypt(dec, rk1, rk2) == ct  # full 97-char forward re-encryption!
            passed += 1
    assert passed == 24
    return {"planted_97_passed": passed, "planted_97_total": 24}


# ---------------------------------------------------------------------------
# Full H70 Part A+B Pipeline Evaluator (used identically on K4 and 999 shuffles)
# ---------------------------------------------------------------------------

H70_AB_PAIRS: list[tuple[int, int]] = sorted(
    {(p1, p2) for p1 in range(2, 13) for p2 in range(2, 13)}
    | {(p1, p2) for p1 in range(13, 15) for p2 in range(2, 6)}
)
# 121 (Part A+B square 2..12) + 8 (Part A p1 in 13..14 x p2 in 2..5) = 129 period pairs!
assert len(H70_AB_PAIRS) == 129

_WORKER_CFGS: list[DoubleConfig] = []


def _init_worker() -> None:
    global _WORKER_CFGS
    _WORKER_CFGS = build_h70_canonical_configs()


def eval_h70_ab_summary(ct_vals: list[int], cfgs: list[DoubleConfig] | None = None) -> dict[str, Any]:
    """Run identical full-selection H70 Part A+B pipeline (129 period pairs x 8 canonical = 1,032 settings)."""
    if cfgs is None:
        cfgs = _WORKER_CFGS
    full_entries = [(pos, CRIB_PT_STD[i], ct_vals[pos]) for i, pos in enumerate(CRIB_POS)]

    n_joint_can = 0
    n_joint_18 = 0
    n_bc_can = 0
    min_p_sum = 999
    min_log26_sol = 999.0
    bc_s_hits = 0
    bc_s_denom = 0
    bc_d_hits = 0
    bc_d_denom = 0
    bc_info_gain = 0.0

    for cfg in cfgs:
        for p1, p2 in H70_AB_PAIRS:
            sol = solve_bipartite_exact(cfg, p1, p2, full_entries, need_components=False)
            if sol["feasible"]:
                n_joint_can += 1
                n_joint_18 += cfg.mult
                if p1 + p2 < min_p_sum:
                    min_p_sum = p1 + p2
                lg = math.log(sol["total_solutions"], 26)
                if lg < min_log26_sol:
                    min_log26_sol = lg

            bc_eval = evaluate_bc_to_ene_root_domain(cfg, p1, p2, ct_vals)
            if bc_eval["bc_feasible"]:
                n_bc_can += 1
                bc_s_hits += bc_eval["singleton_hits"]
                bc_s_denom += bc_eval["singleton_denom"]
                bc_d_hits += bc_eval["domain_hits"]
                bc_d_denom += bc_eval["domain_denom"]
                bc_info_gain += bc_eval["domain_info_gain_nats"]

    return {
        "n_joint_can": n_joint_can,
        "n_joint_18": n_joint_18,
        "n_bc_can": n_bc_can,
        "min_p_sum": min_p_sum if n_joint_can > 0 else 999,
        "min_log26_sol": round(min_log26_sol, 4) if n_joint_can > 0 else 999.0,
        "bc_s_hits": bc_s_hits,
        "bc_s_denom": bc_s_denom,
        "bc_d_hits": bc_d_hits,
        "bc_d_denom": bc_d_denom,
        "bc_info_gain": round(bc_info_gain, 4),
    }


def _eval_shuffle_batch(batch_cts: list[list[int]]) -> list[dict[str, Any]]:
    return [eval_h70_ab_summary(ct) for ct in batch_cts]


def main() -> None:
    t0 = time.perf_counter()
    cfgs = build_h70_canonical_configs()

    print("=== 1. Small-Modulus (m=6) Exhaustive Oracle & 18->8 Equivalence Verification ===")
    oracle = run_small_modulus_oracle()
    print(json.dumps(oracle, indent=2))

    print("\n=== 2. Planted 97-Char Positive Controls (24 cases) ===")
    planted = run_planted_97_checks(cfgs)
    print(json.dumps(planted, indent=2))

    k4_vals = [STD_IDX[c] for c in K4_CIPHERTEXT]
    k4_full_entries = [(pos, CRIB_PT_STD[i], k4_vals[pos]) for i, pos in enumerate(CRIB_POS)]
    k4_bc_entries = [(pos, BC_PT_STD[i], k4_vals[pos]) for i, pos in enumerate(BC_POS)]

    print("\n=== 3. Exact K4 Sweep: H70 Part A+B (129 period pairs x 8 canonical = 1,032 = 2,322 H70 modes) ===")
    t_ab = time.perf_counter()
    k4_ab_summary = eval_h70_ab_summary(k4_vals, cfgs)
    # Also collect detailed list of all K4 H70 Part A+B joint survivors
    ab_survivors: list[dict[str, Any]] = []
    for cfg in cfgs:
        for p1, p2 in H70_AB_PAIRS:
            sol = solve_bipartite_exact(cfg, p1, p2, k4_full_entries, need_components=True)
            if sol["feasible"]:
                bc_ev = evaluate_bc_to_ene_root_domain(cfg, p1, p2, k4_vals)
                ab_survivors.append({
                    "cfg": cfg.label,
                    "mult_18": cfg.mult,
                    "p1": p1,
                    "p2": p2,
                    "p_sum": p1 + p2,
                    "total_solutions_str": str(sol["total_solutions"]),
                    "log26_solutions": round(math.log(sol["total_solutions"], 26), 4),
                    "free_vars": sol["free_vars"],
                    "n_components": sol["n_components"],
                    "cyclomatic_number": sol["cyclomatic_number"],
                    "bc_to_ene": bc_ev,
                })
    ab_survivors.sort(key=lambda r: (r["p_sum"], r["log26_solutions"], r["p1"], r["p2"]))
    print(f"H70 Part A+B finished in {time.perf_counter() - t_ab:.3f}s")
    print(json.dumps(k4_ab_summary, indent=2))
    print(f"Joint survivors in H70 Part A+B: {len(ab_survivors)} canonical ({sum(s['mult_18'] for s in ab_survivors)} H70-mode)")
    for s in ab_survivors[:15]:
        print(
            f"  {s['cfg']:22s} p=({s['p1']:2d},{s['p2']:2d}) sum={s['p_sum']:2d} "
            f"sols=26^{s['log26_solutions']:.2f} free={s['free_vars']} cyc={s['cyclomatic_number']} "
            f"| BC->ENE sing={s['bc_to_ene']['singleton_hits']}/{s['bc_to_ene']['singleton_denom']} "
            f"dom={s['bc_to_ene']['domain_hits']}/{s['bc_to_ene']['domain_denom']}"
        )

    # Verify full 97-char forward re-encryption of the tightest (lowest p_sum / log26_solutions) K4 survivor
    rep_check: dict[str, Any] = {}
    if ab_survivors:
        top = ab_survivors[0]
        cfg_top = next(c for c in cfgs if c.label == top["cfg"])
        sol_top = solve_bipartite_exact(cfg_top, top["p1"], top["p2"], k4_full_entries, need_components=True)
        rk1, rk2 = extract_representative_keys(sol_top, top["p1"], top["p2"])
        dec_vals = cfg_top.decrypt(k4_vals, rk1, rk2)
        reenc_vals = cfg_top.encrypt(dec_vals, rk1, rk2)
        assert reenc_vals == k4_vals
        pt_str = "".join(STD_ALPHABET[v] for v in dec_vals)
        assert all(pt_str[pos] == ch for pos, ch in CRIB_CHARS.items())
        rep_check = {
            "cfg": top["cfg"],
            "p1": top["p1"],
            "p2": top["p2"],
            "k1_shifts": rk1,
            "k2_shifts": rk2,
            "plaintext_97": pt_str,
            "crib_matches": 24,
            "forward_reencryption_exact": True,
            "ioc": round(index_of_coincidence(pt_str), 5),
            "chi2_english": round(chi_squared_english(pt_str), 2),
        }
        print("\n=== Representative Survivor Forward Re-Encryption Check ===")
        print(json.dumps(rep_check, indent=2))

    print("\n=== 4. Full Extended Exact K4 Sweep: ALL p1, p2 in 2..26 (5,000 canonical = 11,250 H70 modes) ===")
    t_ext = time.perf_counter()
    ext_joint_can = 0
    ext_joint_18 = 0
    ext_bc_can = 0
    ext_bc_18 = 0
    ext_min_p_sum = 999
    ext_by_sum: dict[int, int] = {}
    for cfg in cfgs:
        for p1 in range(2, 27):
            for p2 in range(2, 27):
                sj = solve_bipartite_exact(cfg, p1, p2, k4_full_entries, need_components=False)
                if sj["feasible"]:
                    ext_joint_can += 1
                    ext_joint_18 += cfg.mult
                    s = p1 + p2
                    ext_by_sum[s] = ext_by_sum.get(s, 0) + 1
                    if s < ext_min_p_sum:
                        ext_min_p_sum = s
                sb = solve_bipartite_exact(cfg, p1, p2, k4_bc_entries, need_components=False)
                if sb["feasible"]:
                    ext_bc_can += 1
                    ext_bc_18 += cfg.mult
    ext_elapsed = round(time.perf_counter() - t_ext, 3)
    ext_summary = {
        "period_range": "2..26 x 2..26",
        "total_canonical": 5000,
        "total_h70_18_modes": 11250,
        "joint_feasible_canonical": ext_joint_can,
        "joint_feasible_18_modes": ext_joint_18,
        "bc_only_feasible_canonical": ext_bc_can,
        "bc_only_feasible_18_modes": ext_bc_18,
        "min_p_sum_joint_feasible": ext_min_p_sum,
        "joint_feasible_canonical_by_p_sum": dict(sorted(ext_by_sum.items())),
        "elapsed_sec": ext_elapsed,
    }
    print(f"Full p=2..26 sweep finished in {ext_elapsed}s:")
    print(
        f"  Joint feasible: {ext_joint_can}/5000 canonical ({ext_joint_18}/11250 H70-mode), min p1+p2={ext_min_p_sum} | "
        f"BC-only feasible: {ext_bc_can}/5000 canonical ({ext_bc_18}/11250 H70-mode)"
    )

    print("\n=== 5. 999 Whole-Pipeline Fixed-Composition Shuffled Controls (H70 Part A+B, <= 2 cores) ===")
    t_sh = time.perf_counter()
    n_shuf = 999
    rng = random.Random(20261207)
    shuf_cts: list[list[int]] = []
    for _ in range(n_shuf):
        s = k4_vals.copy()
        rng.shuffle(s)
        shuf_cts.append(s)

    # Split into 20 chunks across max_workers=2
    chunk_sz = 50
    chunks = [shuf_cts[i : i + chunk_sz] for i in range(0, n_shuf, chunk_sz)]
    ctrl_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2, initializer=_init_worker) as ex:
        for res_batch in ex.map(_eval_shuffle_batch, chunks):
            ctrl_rows.extend(res_batch)
    assert len(ctrl_rows) == n_shuf
    sh_elapsed = round(time.perf_counter() - t_sh, 3)

    # Compute empirical p-values for fixed preregistered diagnostics
    diag_specs = [
        ("n_joint_can", "ge"),
        ("n_joint_18", "ge"),
        ("min_p_sum", "le"),         # smaller period sum = tighter fit
        ("min_log26_sol", "le"),     # smaller solution count = tighter fit
        ("bc_s_hits", "ge"),
        ("bc_d_hits", "ge"),
        ("bc_info_gain", "ge"),
    ]
    null_metrics: dict[str, Any] = {}
    for mname, direction in diag_specs:
        arr = sorted(r[mname] for r in ctrl_rows)
        k4_v = k4_ab_summary[mname]
        if direction == "ge":
            ext_cnt = sum(1 for v in arr if v >= k4_v)
        else:
            ext_cnt = sum(1 for v in arr if v <= k4_v)
        p_val = (1 + ext_cnt) / (n_shuf + 1)
        null_metrics[mname] = {
            "direction": direction,
            "k4": k4_v,
            "ctrl_mean": round(sum(arr) / len(arr), 4),
            "ctrl_median": arr[len(arr) // 2],
            "ctrl_p05": arr[int(0.05 * len(arr))],
            "ctrl_p95": arr[int(0.95 * len(arr))],
            "ctrl_min": arr[0],
            "ctrl_max": arr[-1],
            "empirical_p": round(p_val, 5),
        }
        print(
            f"  {mname:15s} ({direction}): K4={k4_v} | ctrl mean={null_metrics[mname]['ctrl_mean']:.3f} "
            f"med={arr[len(arr)//2]} p05={arr[int(0.05*len(arr))]} p95={arr[int(0.95*len(arr))]} | p={p_val:.5f}"
        )

    payload = {
        "spec_file": "experiments/h70_graph_exact/SPEC.md",
        "max_workers": 2,
        "oracle_m6_and_equiv": oracle,
        "planted_97": planted,
        "k4_h70_ab_summary": k4_ab_summary,
        "k4_h70_ab_survivors": ab_survivors,
        "representative_reencryption": rep_check,
        "k4_extended_2_26": ext_summary,
        "shuffled_controls_999": {
            "n_shuffles": n_shuf,
            "seed": 20261207,
            "elapsed_sec": sh_elapsed,
            "metrics": null_metrics,
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results to {out_path} (total {payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
