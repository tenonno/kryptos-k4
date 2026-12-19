#!/usr/bin/env python3
"""Narrowly Defined K4 Transfer of Cyrillic Projector (Quagmire II) & Exact Constraint Solver.

Tests:
  1. Exploratory named output tables (KRYPTOS, PALIMPSEST, ABSCISSA, MEDUSA, SHADOW, STANDARD)
     under ordinary PT rank + ordinary periodic key rank (Quagmire II), no-slip & one-slip.
     (Explicitly labeled exploratory; NO 32->26 mapping invented.)
  2. EXACT algebraic constraint solver for ARBITRARY unknown output bijection pi in S_26:
       C_i = pi((p_i + k_{r(i)}) mod 26)   [add]
       C_i = pi((k_{r(i)} - p_i) mod 26)   [sub / Beaufort]
     Canonically fixes k_0 = 0 (exact phase-translation redundancy).
     Solves ALL valid key-residue tuples and counts/enumerates exact partial bijections:
       - No-slip:  p = 1..12
       - One-slip: Corr's primary (p=6, delta=3) + separately all p=4..10, delta in 1..p-1
         across ALL distinct break equivalence classes b in 1..96!
  3. Validation & Controls:
       - Synthetic positive unslipped (p=6) -> exact ground-truth recovery + witness re-encryption
       - Synthetic positive single-slipped (p=6, delta=3, b=45) -> no-slip=0, one-slip recovers truth
       - Matched null control (unigram-preserving shuffle of K4 CT) -> exact degeneracy boundary
       - BC-only predictive domain (11 clues -> predict untouched ENE with unknown-char abstention)
         vs joint 24-clue domain (ENE + BC).

Strictly <= 2 threads. Writes k4_transfer_results.json.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import hashlib
import json
import random
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import K4_CIPHERTEXT as K4_CT, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "k4_transfer_results.json"

ENE_START, ENE_WORD = 21, "EASTNORTHEAST"
BC_START, BC_WORD = 63, "BERLINCLOCK"

ALL_24_CRIBS: list[tuple[int, int]] = (
    [(ENE_START + i, ord(ch) - 65) for i, ch in enumerate(ENE_WORD)]
    + [(BC_START + i, ord(ch) - 65) for i, ch in enumerate(BC_WORD)]
)
BC_11_CRIBS: list[tuple[int, int]] = [
    (BC_START + i, ord(ch) - 65) for i, ch in enumerate(BC_WORD)
]


def distinct_break_classes(crib_positions: list[int]) -> list[tuple[int, int, str]]:
    """Return canonical break intervals (b_lo, b_hi, label) where r(i) is constant for all cribs."""
    spos = sorted(crib_positions)
    # Break b means i >= b gets shifted by +delta mod p.
    # b <= spos[0] shifts ALL cribs (equivalent to no-slip up to relabelling).
    # b > spos[-1] shifts NO cribs (equivalent to no-slip).
    # Non-trivial breaks split spos into non-empty prefix and non-empty suffix:
    classes: list[tuple[int, int, str]] = []
    for idx in range(len(spos) - 1):
        b_lo = spos[idx] + 1
        b_hi = spos[idx + 1]
        if b_lo <= b_hi:
            if b_hi == BC_START and b_lo == ENE_START + 13:
                lbl = "between_ENE_and_BC"
            elif b_hi <= ENE_START + 12:
                lbl = f"inside_ENE_at_{b_lo}"
            elif b_lo >= BC_START + 1:
                lbl = f"inside_BC_at_{b_lo}"
            else:
                lbl = f"break_{b_lo}_{b_hi}"
            classes.append((b_lo, b_hi, lbl))
    return classes


def solve_quagmire2_exact(
    ct_u8: list[int],
    cribs: list[tuple[int, int]],
    p: int,
    sign: int,
    break_pos: int | None = None,
    delta: int = 0,
    max_solutions: int = 5000,
) -> dict[str, Any]:
    """Exact algebraic solver for arbitrary unknown output bijection pi in S_26.

    Model: C_i = pi((k_{r(i)} + sign * p_i) mod 26), where sign in {+1, -1}.
    Fixes root of first connected component = 0 (exact phase-translation redundancy).
    """
    def res_of(pos: int) -> int:
        if break_pos is not None and pos >= break_pos:
            return (pos + delta) % p
        return pos % p

    # Map active residue classes to 0..R-1
    active_res = sorted({res_of(pos) for pos, _ in cribs})
    res_to_id = {r: idx for idx, r in enumerate(active_res)}
    R = len(active_res)
    inactive_count = p - R  # completely unconstrained residues -> factor of 26^inactive_count

    # 1. Instant within-residue contradiction check
    by_res: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for pos, pv in cribs:
        rid = res_to_id[res_of(pos)]
        cv = ct_u8[pos]
        for _, pv2, cv2 in by_res[rid]:
            if (cv == cv2) != (pv == pv2):
                return {
                    "exact_count": 0,
                    "capped": False,
                    "contradiction": "within_residue",
                    "witnesses": [],
                    "inactive_residues": inactive_count,
                }
        by_res[rid].append((pos, pv, cv))

    # 2. Cross-residue equality graph: C_i == C_j => k_a - k_b == sign*(p_j - p_i) mod 26
    adj: list[list[tuple[int, int]]] = [[] for _ in range(R)]
    diseqs: list[tuple[int, int, int]] = []  # (a, b, forbidden_diff): k_a - k_b != forbidden_diff

    n_c = len(cribs)
    for i in range(n_c):
        pos_i, pi = cribs[i]
        ci = ct_u8[pos_i]
        ra = res_to_id[res_of(pos_i)]
        for j in range(i + 1, n_c):
            pos_j, pj = cribs[j]
            cj = ct_u8[pos_j]
            rb = res_to_id[res_of(pos_j)]
            if ra == rb:
                continue
            diff_val = (sign * (pj - pi)) % 26
            if ci == cj:
                adj[ra].append((rb, diff_val))            # k_ra - k_rb == diff_val => k_rb = k_ra - diff_val
                adj[rb].append((ra, (-diff_val) % 26))    # k_rb - k_ra == -diff_val
            else:
                diseqs.append((ra, rb, diff_val))

    # BFS to find connected components and relative offsets: k_u = (comp_root[c] + offset[u]) mod 26
    comp_id = [-1] * R
    offset = [0] * R
    n_comp = 0
    for u in range(R):
        if comp_id[u] != -1:
            continue
        comp_id[u] = n_comp
        offset[u] = 0
        q = deque([u])
        while q:
            cur = q.popleft()
            for nxt, d_cur_minus_nxt in adj[cur]:
                # k_cur - k_nxt == d => offset[nxt] = offset[cur] - d
                exp_off = (offset[cur] - d_cur_minus_nxt) % 26
                if comp_id[nxt] == -1:
                    comp_id[nxt] = n_comp
                    offset[nxt] = exp_off
                    q.append(nxt)
                elif offset[nxt] != exp_off:
                    return {
                        "exact_count": 0,
                        "capped": False,
                        "contradiction": "equality_cycle",
                        "witnesses": [],
                        "inactive_residues": inactive_count,
                    }
        n_comp += 1

    # 3. Compile disequality constraints onto component root variables v_0..v_{n_comp-1} (with v_0 = 0)
    # k_a - k_b != f  <=>  (v_{ca} + off_a) - (v_{cb} + off_b) != f  <=>  v_{ca} - v_{cb} != (f - off_a + off_b) mod 26
    forb_between: dict[tuple[int, int], set[int]] = defaultdict(set)
    for ra, rb, f in diseqs:
        ca, cb = comp_id[ra], comp_id[rb]
        forb_v = (f - offset[ra] + offset[rb]) % 26
        if ca == cb:
            if forb_v == 0:
                return {
                    "exact_count": 0,
                    "capped": False,
                    "contradiction": "within_component_diseq",
                    "witnesses": [],
                    "inactive_residues": inactive_count,
                }
        else:
            if ca < cb:
                forb_between[(ca, cb)].add(forb_v)           # v_ca - v_cb != forb_v
            else:
                forb_between[(cb, ca)].add((-forb_v) % 26)   # v_cb - v_ca != -forb_v

    # Precompute constraints for each component c against earlier components < c
    back_constraints: list[list[tuple[int, frozenset[int]]]] = [[] for _ in range(n_comp)]
    for (ca, cb), fset in forb_between.items():
        # ca < cb: v_ca - v_cb != f  <=>  v_cb != (v_ca - f) mod 26
        back_constraints[cb].append((ca, frozenset(fset)))

    # 4. Exact backtracking over v_1 .. v_{n_comp-1} with v_0 = 0
    v_vals = [0] * n_comp
    solutions_k: list[list[int]] = []
    capped = False

    def backtrack(c: int) -> None:
        nonlocal capped
        if capped:
            return
        if c == n_comp:
            # Reconstruct full key residue vector (inactive residues = -1)
            k_vec = [-1] * p
            for rid, r_orig in enumerate(active_res):
                k_vec[r_orig] = (v_vals[comp_id[rid]] + offset[rid]) % 26
            solutions_k.append(k_vec)
            if len(solutions_k) >= max_solutions:
                capped = True
            return

        # Compute allowed values for v_c
        forbidden = set()
        for prev_c, fset in back_constraints[c]:
            vp = v_vals[prev_c]
            for f in fset:
                forbidden.add((vp - f) % 26)
        if len(forbidden) == 26:
            return
        for cand in range(26):
            if cand not in forbidden:
                v_vals[c] = cand
                backtrack(c + 1)
                if capped:
                    return

    backtrack(1)

    # Verify witness re-encryption & partial bijection for up to 3 witnesses
    witnesses = []
    for k_vec in solutions_k[:3]:
        slot_to_c: dict[int, int] = {}
        c_to_slot: dict[int, int] = {}
        for pos, pv in cribs:
            s = (k_vec[res_of(pos)] + sign * pv) % 26
            cv = ct_u8[pos]
            if s in slot_to_c:
                assert slot_to_c[s] == cv
            if cv in c_to_slot:
                assert c_to_slot[cv] == s
            slot_to_c[s] = cv
            c_to_slot[cv] = s
        # Witness re-encryption check
        reenc_ok = all(slot_to_c[(k_vec[res_of(pos)] + sign * pv) % 26] == ct_u8[pos] for pos, pv in cribs)
        assert reenc_ok
        witnesses.append({
            "k_residues_norm_k0_0": k_vec,
            "n_mapped_ct_symbols": len(slot_to_c),
            "free_bijection_completions": f"{26 - len(slot_to_c)}!",
            "reencrypt_verified": reenc_ok,
            "c_to_slot": c_to_slot,
        })

    return {
        "exact_count": len(solutions_k),
        "capped": capped,
        "n_components": n_comp,
        "contradiction": None if solutions_k else "backtrack_empty",
        "witnesses": witnesses,
        "inactive_residues": inactive_count,
    }


def decode_with_abstention(
    ct_u8: list[int],
    k_vec: list[int],
    c_to_slot: dict[int, int],
    p: int,
    sign: int,
    positions: list[int],
    break_pos: int | None = None,
    delta: int = 0,
) -> str:
    """Decode requested positions; abstain ('?') whenever CT symbol or key residue is unobserved."""
    out = []
    for pos in positions:
        r = ((pos + delta) % p) if (break_pos is not None and pos >= break_pos) else (pos % p)
        kr = k_vec[r]
        cv = ct_u8[pos]
        if kr < 0 or cv not in c_to_slot:
            out.append("?")
        else:
            slot = c_to_slot[cv]
            pv = (sign * (slot - kr)) % 26
            out.append(chr(pv + 65))
    return "".join(out)


def check_named_exploratory_tables(ct_u8: list[int]) -> list[dict[str, Any]]:
    """Exploratory check of Kryptos-panel & CP-transliteration output rows (Quagmire II)."""
    named = {
        "STANDARD": STD_ALPHABET,
        "KRYPTOS": make_keyed_alphabet("KRYPTOS"),
        "PALIMPSEST": make_keyed_alphabet("PALIMPSEST"),
        "ABSCISSA": make_keyed_alphabet("ABSCISSA"),
        "MEDUSA": make_keyed_alphabet("MEDUSA"),
        "SHADOW": make_keyed_alphabet("SHADOW"),
    }
    break_classes = distinct_break_classes([pos for pos, _ in ALL_24_CRIBS])
    results = []
    for name, alpha in named.items():
        c_to_slot = {ord(ch) - 65: idx for idx, ch in enumerate(alpha)}
        noslip_hits = 0
        oneslip_hits = 0
        for p in range(1, 13):
            for sign in (+1, -1):
                # No-slip: every crib determines k_{pos%p} = (c_to_slot[C_i] - sign * p_i) mod 26
                req: dict[int, int] = {}
                ok = True
                for pos, pv in ALL_24_CRIBS:
                    r = pos % p
                    kv = (c_to_slot[ct_u8[pos]] - sign * pv) % 26
                    if r in req and req[r] != kv:
                        ok = False
                        break
                    req[r] = kv
                if ok:
                    noslip_hits += 1

                # One-slip for p >= 4
                if 4 <= p <= 10:
                    for delta in range(1, p):
                        for b_lo, _, _ in break_classes:
                            req_s: dict[int, int] = {}
                            ok_s = True
                            for pos, pv in ALL_24_CRIBS:
                                r = ((pos + delta) % p) if pos >= b_lo else (pos % p)
                                kv = (c_to_slot[ct_u8[pos]] - sign * pv) % 26
                                if r in req_s and req_s[r] != kv:
                                    ok_s = False
                                    break
                                req_s[r] = kv
                            if ok_s:
                                oneslip_hits += 1
        results.append({
            "table_name": name,
            "alphabet": alpha,
            "noslip_p1_12_exact_24_hits": noslip_hits,
            "oneslip_p4_10_exact_24_hits": oneslip_hits,
        })
    return results


def encrypt_synth_q2(pt: str, key_shifts: list[int], pi_alpha: str, sign: int = +1, break_pos: int | None = None, delta: int = 0) -> list[int]:
    p = len(key_shifts)
    out = []
    for i, ch in enumerate(pt):
        r = ((i + delta) % p) if (break_pos is not None and i >= break_pos) else (i % p)
        pv = ord(ch) - 65
        slot = (key_shifts[r] + sign * pv) % 26
        out.append(ord(pi_alpha[slot]) - 65)
    return out


def run_suite_on_ct(ct_u8: list[int], label: str) -> dict[str, Any]:
    """Run exact no-slip (p=1..12) and one-slip (p=4..10) solvers on ct_u8 (24-clue & BC-only)."""
    break_24 = distinct_break_classes([pos for pos, _ in ALL_24_CRIBS])
    break_bc = distinct_break_classes([pos for pos, _ in BC_11_CRIBS])

    noslip_24: dict[str, Any] = {}
    for p in range(1, 17):
        res_add = solve_quagmire2_exact(ct_u8, ALL_24_CRIBS, p, +1, max_solutions=2000)
        res_sub = solve_quagmire2_exact(ct_u8, ALL_24_CRIBS, p, -1, max_solutions=2000)
        noslip_24[str(p)] = {
            "add_count": res_add["exact_count"],
            "add_capped": res_add["capped"],
            "add_contradiction": res_add["contradiction"],
            "sub_count": res_sub["exact_count"],
            "sub_capped": res_sub["capped"],
            "sub_contradiction": res_sub["contradiction"],
        }

    # One-slip: Corr primary (p=6, delta=3) + all p=4..12, delta=1..p-1
    oneslip_24: dict[str, Any] = {}
    for p in range(4, 13):
        p_summary = {"total_add": 0, "total_sub": 0, "any_capped": False, "corr_d3_add": None, "corr_d3_sub": None, "nonzero_breaks": []}
        for delta in range(1, p):
            d_add = 0
            d_sub = 0
            for b_lo, b_hi, blbl in break_24:
                ra = solve_quagmire2_exact(ct_u8, ALL_24_CRIBS, p, +1, break_pos=b_lo, delta=delta, max_solutions=2000)
                rs = solve_quagmire2_exact(ct_u8, ALL_24_CRIBS, p, -1, break_pos=b_lo, delta=delta, max_solutions=2000)
                d_add += ra["exact_count"]
                d_sub += rs["exact_count"]
                if ra["capped"] or rs["capped"]:
                    p_summary["any_capped"] = True
                if (ra["exact_count"] > 0 or rs["exact_count"] > 0) and len(p_summary["nonzero_breaks"]) < 8:
                    p_summary["nonzero_breaks"].append({
                        "delta": delta, "break": blbl, "add": ra["exact_count"], "sub": rs["exact_count"],
                    })
            p_summary["total_add"] += d_add
            p_summary["total_sub"] += d_sub
            if p == 6 and delta == 3:
                p_summary["corr_d3_add"] = d_add
                p_summary["corr_d3_sub"] = d_sub
        oneslip_24[str(p)] = p_summary

    # BC-only (11 clues) predictive domain for p=4..8 (no-slip): test unknown-character abstention on ENE!
    bc_only_pred: dict[str, Any] = {}
    ene_positions = list(range(ENE_START, ENE_START + 13))
    for p in (4, 5, 6, 7, 8):
        ra = solve_quagmire2_exact(ct_u8, BC_11_CRIBS, p, +1, max_solutions=2000)
        best_ene_hits = 0
        best_ene_pred = ""
        best_ene_known = 0
        if ra["witnesses"]:
            w0 = ra["witnesses"][0]
            pred_s = decode_with_abstention(ct_u8, w0["k_residues_norm_k0_0"], w0["c_to_slot"], p, +1, ene_positions)
            known = sum(1 for ch in pred_s if ch != "?")
            hits = sum(1 for a, b in zip(pred_s, ENE_WORD) if a == b)
            best_ene_pred, best_ene_known, best_ene_hits = pred_s, known, hits
        bc_only_pred[str(p)] = {
            "bc_add_count": ra["exact_count"],
            "bc_add_capped": ra["capped"],
            "sample_witness_ene_pred": best_ene_pred,
            "sample_witness_ene_non_abstained": best_ene_known,
            "sample_witness_ene_hits": best_ene_hits,
        }

    return {
        "label": label,
        "noslip_24": noslip_24,
        "oneslip_24": oneslip_24,
        "bc_only_pred": bc_only_pred,
    }


def main() -> None:
    t0 = time.perf_counter()
    k4_u8 = [ord(ch) - 65 for ch in K4_CT]

    # 1. Exploratory named tables on real K4
    exploratory_tables = check_named_exploratory_tables(k4_u8)

    # 2. Synthetic positive controls (unslipped p=6 & single-slipped p=6 delta=3)
    rng = random.Random(0x50524F4A4543544F)
    synth_pt_list = list(
        "ITWASTOTALLYINVISIBLE" + ENE_WORD + "SLOWLYDESPARATLYSLOWLYTHEREMA" + BC_WORD + "THEPASSAGEWAYWASBLOCKED"
    )
    assert len(synth_pt_list) == 97
    synth_pt = "".join(synth_pt_list)
    synth_pi = list(STD_ALPHABET)
    rng.shuffle(synth_pi)
    synth_pi_str = "".join(synth_pi)
    true_k6 = [0, 12, 5, 4, 19, 7]  # normalized k_0=0

    ct_synth_unslipped = encrypt_synth_q2(synth_pt, true_k6, synth_pi_str, sign=+1)
    ct_synth_slipped = encrypt_synth_q2(synth_pt, true_k6, synth_pi_str, sign=+1, break_pos=45, delta=3)

    # Verify exact recovery on synthetic unslipped
    rec_unslipped = solve_quagmire2_exact(ct_synth_unslipped, ALL_24_CRIBS, 6, +1)
    unslipped_recovered_truth = any(
        w["k_residues_norm_k0_0"] == true_k6 for w in rec_unslipped["witnesses"]
    )
    # Verify BC-only predictive accuracy on synthetic unslipped
    bc_unslipped = solve_quagmire2_exact(ct_synth_unslipped, BC_11_CRIBS, 6, +1, max_solutions=5000)
    # Check if true_k6 is among BC-only solutions and decode ENE with abstention
    c_to_slot_bc = {}
    for pos, pv in BC_11_CRIBS:
        s = (true_k6[pos % 6] + pv) % 26
        c_to_slot_bc[ct_synth_unslipped[pos]] = s
    synth_bc_ene_pred = decode_with_abstention(
        ct_synth_unslipped, true_k6, c_to_slot_bc, 6, +1, list(range(ENE_START, ENE_START + 13))
    )
    synth_bc_ene_known = sum(1 for ch in synth_bc_ene_pred if ch != "?")
    synth_bc_ene_hits = sum(1 for a, b in zip(synth_bc_ene_pred, ENE_WORD) if a == b)

    # Verify exact recovery on synthetic single-slipped (p=6, delta=3, b=45)
    rec_slipped_noslip = solve_quagmire2_exact(ct_synth_slipped, ALL_24_CRIBS, 6, +1)
    rec_slipped_d3 = solve_quagmire2_exact(ct_synth_slipped, ALL_24_CRIBS, 6, +1, break_pos=34, delta=3)
    slipped_recovered_truth = any(
        w["k_residues_norm_k0_0"] == true_k6 for w in rec_slipped_d3["witnesses"]
    )

    synth_controls = {
        "synth_unslipped_p6": {
            "true_k6": true_k6,
            "noslip_exact_count": rec_unslipped["exact_count"],
            "recovered_exact_truth": unslipped_recovered_truth,
            "reencrypt_verified": rec_unslipped["witnesses"][0]["reencrypt_verified"] if rec_unslipped["witnesses"] else False,
            "bc_only_exact_count": bc_unslipped["exact_count"],
            "bc_only_ene_pred_true_k": synth_bc_ene_pred,
            "bc_only_ene_non_abstained": synth_bc_ene_known,
            "bc_only_ene_hits_on_non_abstained": synth_bc_ene_hits,
        },
        "synth_slipped_p6_d3_b45": {
            "true_k6": true_k6,
            "noslip_exact_count": rec_slipped_noslip["exact_count"],
            "oneslip_between_ENE_BC_d3_count": rec_slipped_d3["exact_count"],
            "recovered_exact_truth": slipped_recovered_truth,
            "reencrypt_verified": rec_slipped_d3["witnesses"][0]["reencrypt_verified"] if rec_slipped_d3["witnesses"] else False,
        },
    }

    # 3. Real K4 vs Matched Null (unigram-preserving shuffle of K4)
    null_u8 = k4_u8[:]
    rng.shuffle(null_u8)

    k4_res = run_suite_on_ct(k4_u8, "real_K4")
    null_res = run_suite_on_ct(null_u8, "matched_null_K4_shuffle")

    out = {
        "exploratory_named_tables_K4": exploratory_tables,
        "synthetic_controls": synth_controls,
        "real_K4": k4_res,
        "matched_null": null_res,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    out_sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()

    print(f"[K4 Transfer Exact Solver] COMPLETE in {out['elapsed_seconds']}s (sha256={out_sha[:16]}...)")
    print("  Exploratory named tables (24/24 hits):", [(x["table_name"], x["noslip_p1_12_exact_24_hits"], x["oneslip_p4_10_exact_24_hits"]) for x in exploratory_tables])
    print("  Synth unslipped p=6:", synth_controls["synth_unslipped_p6"]["noslip_exact_count"], "recovered=", unslipped_recovered_truth, "BC->ENE=", synth_bc_ene_pred, f"({synth_bc_ene_hits}/{synth_bc_ene_known})")
    print("  Synth slipped p=6 d=3:", "noslip=", rec_slipped_noslip["exact_count"], "d3=", rec_slipped_d3["exact_count"], "recovered=", slipped_recovered_truth)
    print("\n  === REAL K4 vs MATCHED NULL: NO-SLIP (p=1..16, arbitrary pi in S_26) ===")
    for p in range(1, 17):
        k_n = k4_res["noslip_24"][str(p)]
        n_n = null_res["noslip_24"][str(p)]
        print(f"    p={p:2d} | K4 add={k_n['add_count']:4d}{'+' if k_n['add_capped'] else ' '} ({str(k_n['add_contradiction']):22s}) sub={k_n['sub_count']:4d}{'+' if k_n['sub_capped'] else ' '} | NULL add={n_n['add_count']:4d}{'+' if n_n['add_capped'] else ' '} sub={n_n['sub_count']:4d}{'+' if n_n['sub_capped'] else ' '}")
    print("\n  === REAL K4 vs MATCHED NULL: ONE-SLIP (p=4..12, all non-zero delta & breaks, arbitrary pi in S_26) ===")
    for p in range(4, 13):
        k_s = k4_res["oneslip_24"][str(p)]
        n_s = null_res["oneslip_24"][str(p)]
        extra = f" [Corr d=3: add={k_s['corr_d3_add']}, sub={k_s['corr_d3_sub']}]" if p == 6 else ""
        print(f"    p={p:2d} | K4 add={k_s['total_add']:6d} sub={k_s['total_sub']:6d}{extra} | NULL add={n_s['total_add']:6d} sub={n_s['total_sub']:6d}")


if __name__ == "__main__":
    main()
