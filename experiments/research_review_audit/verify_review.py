#!/usr/bin/env python3
"""Cold independent verification script for notes/nonclock_research_review.md.

Runs fresh, self-contained pure-Python computations (<= 1 CPU, no imports from the audited
experiment solvers) for every major claim in notes/nonclock_research_review.md:
  1. H70 non-commuting double polyalphabetic (pure-Python bipartite graph solver)
  2. Single-column frontier union arithmetic & witness-setting vs distinct-solution check
  3. Feedback local digraph ST -> RV / SS & 1-of-13 cross-crib bound
  4. Word-boundary operators (forced-start BC collision for all p>=2 + JSON coverage check)
  5. Top duplicates (sculpture_tableau_alignment winner == H15 Part A; carter_rk_routes count)
  6. Antipodes row-break disjointness & column_ioc_power_results.json exact miss-rate audit
  7. Block-value-shifts independent BFS cycle-contradiction check (representative slice)
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

STD_IDX = {c: i for i, c in enumerate(STD_ALPHABET)}
KRY_IDX = {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}
CRIB_ITEMS = sorted(CRIB_CHARS.items())  # 24 (0-idx pos, pt_char)


# ---------------------------------------------------------------------------
# 1. Independent pure-Python H70 bipartite graph solver
# ---------------------------------------------------------------------------
def h70_single_check(p1: int, p2: int, inner_kry: bool, inner_beau: bool, outer_beau: bool) -> int:
    """Count exact (k1, k2) solutions in Z_26^{p1} x Z_26^{p2} via component root propagation."""
    a1 = KRYPTOS_ALPHABET if inner_kry else STD_ALPHABET
    i1 = KRY_IDX if inner_kry else STD_IDX
    a2 = STD_ALPHABET if inner_kry else KRYPTOS_ALPHABET
    i2 = STD_IDX if inner_kry else KRY_IDX

    # Map letter -> index in a2
    a1_to_a2 = [i2[ch] for ch in a1]
    a2_to_a1 = [i1[ch] for ch in a2]

    # Build bipartite multigraph: left nodes 0..p1-1 (k1), right nodes p1..p1+p2-1 (k2)
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(p1 + p2)]
    for pos, p_ch in CRIB_ITEMS:
        u = pos % p1
        v = p1 + (pos % p2)
        p_val = i1[p_ch]
        c_val = i2[K4_CIPHERTEXT[pos]]
        adj[u].append((v, p_val, c_val))
        adj[v].append((u, p_val, c_val))

    def step_k1_to_k2(k1: int, p_val: int, c_val: int) -> int:
        mid1 = (k1 - p_val) % 26 if inner_beau else (p_val + k1) % 26
        mid2 = a1_to_a2[mid1]
        return (c_val + mid2) % 26 if outer_beau else (c_val - mid2) % 26

    def step_k2_to_k1(k2: int, p_val: int, c_val: int) -> int:
        mid2 = (k2 - c_val) % 26 if outer_beau else (c_val - k2) % 26
        mid1 = a2_to_a1[mid2]
        return (mid1 + p_val) % 26 if inner_beau else (mid1 - p_val) % 26

    visited = [False] * (p1 + p2)
    total_sols = 1
    for start in range(p1 + p2):
        if visited[start]:
            continue
        if not adj[start]:
            visited[start] = True
            total_sols *= 26
            continue
        # Collect component nodes
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        # Try all 26 root values at `start`
        comp_sols = 0
        for root_val in range(26):
            assign = {start: root_val}
            q2 = deque([start])
            ok = True
            while q2 and ok:
                u = q2.popleft()
                val_u = assign[u]
                for v, pv, cv in adj[u]:
                    val_v = step_k1_to_k2(val_u, pv, cv) if u < p1 else step_k2_to_k1(val_u, pv, cv)
                    if v in assign:
                        if assign[v] != val_v:
                            ok = False
                            break
                    else:
                        assign[v] = val_v
                        q2.append(v)
            if ok:
                comp_sols += 1
        if comp_sols == 0:
            return 0
        total_sols *= comp_sols
    return total_sols


def verify_h70() -> dict:
    part_ab_pairs = [(p1, p2) for p1 in range(2, 13) for p2 in range(2, 13)] + [
        (p1, p2) for p1 in (13, 14) for p2 in range(2, 6)
    ]
    assert len(part_ab_pairs) == 129
    sat_ab = 0
    for p1, p2 in part_ab_pairs:
        for ik in (False, True):
            for ib in (False, True):
                for ob in (False, True):
                    if h70_single_check(p1, p2, ik, ib, ob) > 0:
                        sat_ab += 1
    # Verify tightest long-period survivor STD(Vig)->KRY(Vig) p=(10,13)
    sols_10_13 = h70_single_check(10, 13, False, False, False)
    return {
        "part_ab_canonical_checked": len(part_ab_pairs) * 8,
        "part_ab_sat_count": sat_ab,
        "survivor_std_vig_kry_vig_10_13_exact_sols": sols_10_13,
    }


# ---------------------------------------------------------------------------
# 2. Single-column frontier union arithmetic check
# ---------------------------------------------------------------------------
def verify_single_column_union() -> dict:
    # Grid 0: w=9..14, p=2..12 -> 6 x 11 x 16 = 1056
    # Grid A: w=15..20, p=2..12 -> 6 x 11 x 16 = 1056
    # Grid B: w=9..16, p=13..16 -> 8 x 4 x 16 = 512
    g0 = {(w, p) for w in range(9, 15) for p in range(2, 13)}
    ga = {(w, p) for w in range(15, 21) for p in range(2, 13)}
    gb = {(w, p) for w in range(9, 17) for p in range(13, 17)}
    assert g0.isdisjoint(ga) and g0.isdisjoint(gb) and ga.isdisjoint(gb)
    union = g0 | ga | gb
    w9_15_p2_15 = {(w, p) for w in range(9, 16) for p in range(2, 16)}
    assert w9_15_p2_15.issubset(union)
    return {
        "g0_tuples": len(g0) * 16,
        "ga_tuples": len(ga) * 16,
        "gb_tuples": len(gb) * 16,
        "union_canonical_tuples": len(union) * 16,
        "union_with_variant_tuples": len(union) * 24,
        "w9_15_p2_15_subset_of_union": True,
    }


# ---------------------------------------------------------------------------
# 3. Feedback local digraph ST -> RV / SS & 1-of-13 direct lookup bound
# ---------------------------------------------------------------------------
def verify_feedback_digraph() -> dict:
    # 1-based 22..34 = 0-based 21..33
    ene_ct = K4_CIPHERTEXT[21:34]
    assert CRIBS[21] == "EASTNORTHEAST" and ene_ct == "FLRVQQPRNGKSS"
    # 1-based 24..25 -> 0-based 23..24; 1-based 33..34 -> 0-based 32..33
    st1_pt, st1_ct = CRIBS[21][2:4], ene_ct[2:4]
    st2_pt, st2_ct = CRIBS[21][11:13], ene_ct[11:13]
    prev1, prev2 = CRIBS[21][0:2], CRIBS[21][9:11]
    assert st1_pt == "ST" and st1_ct == "RV"
    assert st2_pt == "ST" and st2_ct == "SS"
    assert prev1 == "EA" and prev2 == "EA"

    # Cross-crib identical (P, C) pairs between ENE (21..33) and BC (63..73)
    matches = []
    for i in range(21, 34):
        for j in range(63, 74):
            if CRIB_CHARS[i] == CRIB_CHARS[j] and K4_CIPHERTEXT[i] == K4_CIPHERTEXT[j]:
                matches.append((i, j, CRIB_CHARS[i], K4_CIPHERTEXT[i]))
    return {
        "st_1based_24_25": f"{st1_pt}->{st1_ct}",
        "st_1based_33_34": f"{st2_pt}->{st2_ct}",
        "preceding_2grams": [prev1, prev2],
        "identical_cross_crib_pc_pairs": matches,
    }


# ---------------------------------------------------------------------------
# 4. Word-boundary forced-start BC collision check (all p>=2) & JSON scope check
# ---------------------------------------------------------------------------
def verify_word_boundary() -> dict:
    bc_ct = K4_CIPHERTEXT[63:74]
    bc_pt = CRIBS[63]
    # Under reset (ep_bounded, BERLIN|CLOCK): CLOCK[0..4] must equal BERLIN[0..4] for ALL p>=2
    reset_ok = 0
    rpw_ok = 0
    for alpha_name, idx in (("STD", STD_IDX), ("KRYPTOS", KRY_IDX)):
        for mode in ("vig", "beau", "var"):
            req = []
            for c, p in zip(bc_ct, bc_pt):
                cv, pv = idx[c], idx[p]
                req.append((cv - pv) % 26 if mode == "vig" else ((cv + pv) % 26 if mode == "beau" else (pv - cv) % 26))
            if req[0:5] == req[6:11]:
                reset_ok += 1
            if req[1:6] == req[6:11]:
                rpw_ok += 1
    wb_json = json.loads((REPO / "experiments/word_boundary_keys/results.json").read_text(encoding="utf-8"))
    return {
        "bounded_split_reset_bc_ok_any_p_of_6": reset_ok,
        "bounded_split_rpw_bc_ok_any_p_of_6": rpw_ok,
        "json_skip1_boundary_models_count": len(wb_json["part2_arbitrary_p_skip1"]),
        "json_wcaesar_boundary_models_count": len(wb_json["part2_arbitrary_p_word_caesar_inc"]),
        "json_reset_boundary_models_count": len(wb_json["part2_arbitrary_p_reset"]),
        "json_rpw_boundary_models_count": len(wb_json["part2_arbitrary_p_reset_plus_winc"]),
    }


# ---------------------------------------------------------------------------
# 5. Top duplicates & Carter route count check
# ---------------------------------------------------------------------------
def verify_duplicates_and_carter() -> dict:
    # Verify STA winner == H15 phys_label_31/flip_h/dr=0,dc=30
    ka, sa = KRYPTOS_ALPHABET, STD_ALPHABET
    # Build H15 phys_label_31
    t = [sa + sa[:5]]
    for r in range(26):
        rot = ka[r:] + ka[:r]
        t.append(sa[r] + (rot + rot[:4])[:30])
    t.append(sa + sa[:5])
    t_fliph = [row[::-1] for row in t]
    # K4 coords (0-based): row 24 cols 27..30, rows 25..27 cols 0..30
    k4_rc = [(24, 27 + i) for i in range(4)] + [(25 + (i // 31), i % 31) for i in range(93)]
    h15_key = "".join(t_fliph[r][(c + 30) % 31] for r, c in k4_rc)

    # STA A_slide_mirror_dc+1_blank_left_justify: c_tab = 1 + ((32 - c - 1 + 1) % 31) = 1 + ((32 - c) % 31)
    sta_rows = [
        " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",
        *[sa[r] + (ka[r:] + ka[:r] + (ka[r:] + ka[:r])[:4])[:30] for r in range(26)],
        "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDE",  # blank_left_justify on row 28
    ]
    sta_key = "".join(sta_rows[r][(31 - (c + 1) + 1) % 31] for r, c in k4_rc)
    assert h15_key == sta_key, "STA winner vs H15 mismatch!"

    carter_evals = 261584 * 92 * 6
    return {
        "sta_winner_equals_h15_full97": h15_key == sta_key,
        "carter_rk_routes_total_evals": carter_evals,
        "matches_review_144394368": carter_evals == 144394368,
    }


# ---------------------------------------------------------------------------
# 6. Antipodes row breaks & column_ioc_power_results.json exact arithmetic
# ---------------------------------------------------------------------------
def verify_antipodes_and_ioc() -> dict:
    k_breaks = {4, 35, 66}
    c1_breaks = {3, 37, 72}
    c2_breaks = {14, 48, 82}
    assert sum([4, 31, 31, 31]) == 97
    assert sum([3, 34, 35, 25]) == 97
    assert sum([14, 34, 34, 15]) == 97

    ioc = json.loads((REPO / "experiments/column_ioc_power_results.json").read_text(encoding="utf-8"))
    p26 = [x for x in ioc["planted"] if x["period"] == 26]
    assert len(p26) == 2
    missed_any_18 = sum(x["trials"] - x["any_period_hits"] for x in p26)
    missed_true_18 = sum(x["trials"] - x["true_period_hits"] for x in p26)
    missed_global_95 = sum(x["trials"] - x["above_global_cut"] for x in p26)
    return {
        "antipodes_zero_shared_breaks": len(k_breaks & c1_breaks) == 0 and len(k_breaks & c2_breaks) == 0 and len(c1_breaks & c2_breaks) == 0,
        "ioc_p26_missed_any_z18": missed_any_18,
        "ioc_p26_missed_true_period_z18": missed_true_18,
        "ioc_p26_missed_global_95_cut": missed_global_95,
        "ioc_null_hits_of_4000": ioc["null_hits"],
    }


# ---------------------------------------------------------------------------
# 7. Independent BFS cycle check for block_value_shifts (slice B=7..12, p=2..10)
# ---------------------------------------------------------------------------
def verify_block_shifts_slice() -> dict:
    checked = 0
    sat = 0
    for B in range(7, 13):
        for s in range(B):
            for p in range(2, 11):
                for idx in (STD_IDX, KRY_IDX):
                    for mode in ("vig", "beau"):
                        checked += 1
                        # Bipartite difference graph: x[r] - y[b] = w (mod 26)
                        adj: dict[tuple[str, int], list[tuple[tuple[str, int], int]]] = {}
                        for pos, pch in CRIB_ITEMS:
                            cv, pv = idx[K4_CIPHERTEXT[pos]], idx[pch]
                            w = (cv - pv) % 26 if mode == "vig" else (cv + pv) % 26
                            u = ("r", pos % p)
                            v = ("b", (pos - s) // B)
                            adj.setdefault(u, []).append((v, -w % 26))  # y = x - w
                            adj.setdefault(v, []).append((u, w))        # x = y + w
                        pot: dict[tuple[str, int], int] = {}
                        ok = True
                        for node in adj:
                            if node in pot:
                                continue
                            pot[node] = 0
                            q = deque([node])
                            while q and ok:
                                u = q.popleft()
                                for v, d in adj[u]:
                                    nv = (pot[u] + d) % 26
                                    if v in pot:
                                        if pot[v] != nv:
                                            ok = False
                                            break
                                    else:
                                        pot[v] = nv
                                        q.append(v)
                        if ok:
                            sat += 1
    return {"slice_configs_checked": checked, "slice_sat_count": sat}


def main() -> None:
    out = {
        "1_h70_independent": verify_h70(),
        "2_single_column_union": verify_single_column_union(),
        "3_feedback_digraph": verify_feedback_digraph(),
        "4_word_boundary": verify_word_boundary(),
        "5_duplicates_and_carter": verify_duplicates_and_carter(),
        "6_antipodes_and_ioc": verify_antipodes_and_ioc(),
        "7_block_shifts_slice": verify_block_shifts_slice(),
    }
    p = EXP_DIR / "audit_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
