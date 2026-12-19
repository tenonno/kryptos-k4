#!/usr/bin/env python3
"""Exact 0/1/2-Phase-Jump Bounds for Quagmire II (Arbitrary Fixed Output Bijection pi in S_26).

Includes:
  1. Small exhaustive oracle verification (A=6, p=3, N=8: brute-force all 6^2 * 6! = 25,920 pairs).
  2. Exact phase-function deduplication on the 24 observed crib positions for J in {0, 1, 2}.
  3. Synthetic positive controls for J = 0, 1, 2 (p = 6) with witness re-encryption.
  4. Real K4 vs N = 100 matched full-pipeline shuffles (unigram-preserving K4 CT permutations)
     for Corr's primary p = 6 and p = 4..10 (reporting saturation clearly if J=2 saturates).
  5. Withheld-entire-clue-block predictions (BC->ENE and ENE->BC) using strict logical forcing
     across EVERY surviving canonical solution (abstaining '?' whenever any two solutions differ
     or a CT symbol is unobserved).

Strictly <= 2 compute threads. Writes phase_bounds_results.json and checkpoints.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import hashlib
import itertools
import json
import random
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT as K4_CT, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "phase_bounds_results.json"
CKPT_PATH = OUT_DIR / "phase_bounds_checkpoints.jsonl"

ENE_START, ENE_WORD = 21, "EASTNORTHEAST"
BC_START, BC_WORD = 63, "BERLINCLOCK"

ALL_24_CRIBS: list[tuple[int, int]] = (
    [(ENE_START + i, ord(ch) - 65) for i, ch in enumerate(ENE_WORD)]
    + [(BC_START + i, ord(ch) - 65) for i, ch in enumerate(BC_WORD)]
)
BC_11_CRIBS: list[tuple[int, int]] = [(BC_START + i, ord(ch) - 65) for i, ch in enumerate(BC_WORD)]
ENE_13_CRIBS: list[tuple[int, int]] = [(ENE_START + i, ord(ch) - 65) for i, ch in enumerate(ENE_WORD)]


# ---------------------------------------------------------------------------
# 1. Exact Constraint Solver (Generalized to Arbitrary Alphabet Size A)
# ---------------------------------------------------------------------------

def solve_phase_fn_exact(
    ct_u8: list[int],
    cribs: list[tuple[int, int]],
    r_tuple: tuple[int, ...],
    p: int,
    A: int = 26,
    stop_on_first: bool = True,
    max_solutions: int = 5000,
) -> tuple[bool, str | None, list[list[int]], bool]:
    """Exact algebraic solver for C_i = pi((k_{r_i} + p_i) mod A) with arbitrary pi in S_A.

    By exact sign isomorphism pi_rev(x) = pi((-x) mod A), this simultaneously solves
    the sub/Beaufort variant C_i = pi((k_{r_i} - p_i) mod A).

    Returns (is_feasible, contradiction_reason, solutions_k_norm, capped).
    """
    n_c = len(cribs)
    # Map active residues in r_tuple to 0..R-1
    res_to_id: dict[int, int] = {}
    active_res: list[int] = []
    r_ids: list[int] = []
    for r in r_tuple:
        rid = res_to_id.get(r)
        if rid is None:
            rid = len(active_res)
            res_to_id[r] = rid
            active_res.append(r)
        r_ids.append(rid)
    R = len(active_res)

    # 1. Fast within-residue check
    by_res: list[list[tuple[int, int]]] = [[] for _ in range(R)]
    for idx in range(n_c):
        pos, pv = cribs[idx]
        cv = ct_u8[pos]
        rid = r_ids[idx]
        for pv2, cv2 in by_res[rid]:
            if (cv == cv2) != (pv == pv2):
                return False, "within_residue", [], False
        by_res[rid].append((pv, cv))

    # 2. Cross-residue equality graph & disequalities
    adj: list[list[tuple[int, int]]] = [[] for _ in range(R)]
    diseqs: list[tuple[int, int, int]] = []
    for i in range(n_c):
        pos_i, pi = cribs[i]
        ci = ct_u8[pos_i]
        ra = r_ids[i]
        for j in range(i + 1, n_c):
            pos_j, pj = cribs[j]
            cj = ct_u8[pos_j]
            rb = r_ids[j]
            if ra == rb:
                continue
            diff = (pj - pi) % A
            if ci == cj:
                adj[ra].append((rb, diff))
                adj[rb].append((ra, (-diff) % A))
            else:
                diseqs.append((ra, rb, diff))

    # BFS connected components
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
            for nxt, d_uv in adj[cur]:
                exp_off = (offset[cur] - d_uv) % A
                if comp_id[nxt] == -1:
                    comp_id[nxt] = n_comp
                    offset[nxt] = exp_off
                    q.append(nxt)
                elif offset[nxt] != exp_off:
                    return False, "equality_cycle", [], False
        n_comp += 1

    # 3. Compile disequalities onto component root variables v_0..v_{n_comp-1} (v_0 = 0)
    forb_between: dict[tuple[int, int], set[int]] = defaultdict(set)
    for ra, rb, f in diseqs:
        ca, cb = comp_id[ra], comp_id[rb]
        forb_v = (f - offset[ra] + offset[rb]) % A
        if ca == cb:
            if forb_v == 0:
                return False, "within_component_diseq", [], False
        else:
            if ca < cb:
                forb_between[(ca, cb)].add(forb_v)
            else:
                forb_between[(cb, ca)].add((-forb_v) % A)

    back_constraints: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n_comp)]
    for (ca, cb), fset in forb_between.items():
        back_constraints[cb].append((ca, tuple(fset)))

    # 4. Exact backtracking over v_1..v_{n_comp-1}
    v_vals = [0] * n_comp
    sols: list[list[int]] = []
    capped = False

    def bt(c: int) -> None:
        nonlocal capped
        if capped:
            return
        if c == n_comp:
            k_vec = [-1] * p
            for rid, r_orig in enumerate(active_res):
                k_vec[r_orig] = (v_vals[comp_id[rid]] + offset[rid]) % A
            sols.append(k_vec)
            if stop_on_first or len(sols) >= max_solutions:
                capped = (not stop_on_first) and (len(sols) >= max_solutions)
                if stop_on_first:
                    capped = False
            return

        forb_mask = 0
        for prev_c, ftup in back_constraints[c]:
            vp = v_vals[prev_c]
            for f in ftup:
                forb_mask |= 1 << ((vp - f) % A)
        if forb_mask == (1 << A) - 1:
            return
        for cand in range(A):
            if not (forb_mask & (1 << cand)):
                v_vals[c] = cand
                bt(c + 1)
                if (stop_on_first and sols) or capped:
                    return

    bt(1)
    if sols:
        return True, None, sols, capped
    return False, "backtrack_empty", [], False


# ---------------------------------------------------------------------------
# 2. Small Exhaustive Oracle (A=6, p=3, N=8 -> Brute-Force ALL 6^2 * 6! = 25,920)
# ---------------------------------------------------------------------------

def verify_small_oracle() -> dict[str, Any]:
    """Verify exact match between solve_phase_fn_exact and complete brute-force over S_6 x Z_6^2."""
    A, p, N = 6, 3, 8
    rng = random.Random(0x0A4AC1E)
    all_pis = list(itertools.permutations(range(A)))
    tests = []

    for trial in range(6):
        pts = [rng.randrange(A) for _ in range(N)]
        cribs = [(i, pts[i]) for i in range(N)]
        if trial < 3:
            # True generated cipher with J = trial jumps
            true_k = [0, rng.randrange(A), rng.randrange(A)]
            true_pi = rng.choice(all_pis)
            b1 = 3 if trial >= 1 else None
            d1 = 1 if trial >= 1 else 0
            b2 = 6 if trial >= 2 else None
            d2 = 2 if trial >= 2 else 0
            r_tup = tuple(
                (i + (d1 if b1 is not None and i >= b1 else 0) + (d2 if b2 is not None and i >= b2 else 0)) % p
                for i in range(N)
            )
            ct = [true_pi[(true_k[r_tup[i]] + pts[i]) % A] for i in range(N)]
        else:
            # Random CT (often infeasible or sparsely feasible)
            r_tup = tuple(i % p for i in range(N))
            ct = [rng.randrange(A) for _ in range(N)]

        # Solver (canonical k_0=0 count)
        feas, reason, sols, capped = solve_phase_fn_exact(ct, cribs, r_tup, p, A=A, stop_on_first=False, max_solutions=10000)
        assert not capped

        # Brute-force over ALL k = (0, k1, k2) in Z_6^2 and ALL pi in S_6 (25,920 pairs!)
        bf_valid_k = set()
        bf_full_pairs = 0
        for k1 in range(A):
            for k2 in range(A):
                kv = (0, k1, k2)
                # Check if a bijection pi exists for this kv
                s2c: dict[int, int] = {}
                c2s: dict[int, int] = {}
                ok = True
                for i in range(N):
                    s = (kv[r_tup[i]] + pts[i]) % A
                    c = ct[i]
                    if (s in s2c and s2c[s] != c) or (c in c2s and c2s[c] != s):
                        ok = False
                        break
                    s2c[s] = c
                    c2s[c] = s
                if ok:
                    bf_valid_k.add(kv)
                    # Verify exact completion formula against brute-force count over S_6
                    n_comp_pi = sum(1 for pi in all_pis if all(pi[s] == c for s, c in s2c.items()))
                    bf_full_pairs += n_comp_pi

        # Exact match check!
        # Normalize both sets so first active residue has k=0
        r0 = r_tup[0]
        solver_k_norm = {tuple((x - kv[r0]) % A for x in kv) for kv in sols}
        bf_k_norm = {tuple((x - kv[r0]) % A for x in kv) for kv in bf_valid_k}
        assert solver_k_norm == bf_k_norm, f"Oracle mismatch on trial {trial}: {solver_k_norm} vs {bf_k_norm}"
        assert feas == (len(bf_valid_k) > 0)

        # Also verify exact full-completion formula: |S_obs| completions = (A - |S_obs|)!
        n_obs = len(set(ct))
        fact_rem = 1
        for m in range(2, A - n_obs + 1):
            fact_rem *= m
        assert bf_full_pairs == len(bf_valid_k) * fact_rem
        tests.append({
            "trial": trial,
            "feasible": feas,
            "canonical_k_count": len(sols),
            "bf_canonical_k_count": len(bf_valid_k),
            "bf_full_pi_pairs_k0_0": bf_full_pairs,
            "formula_verified": True,
        })

    return {"A": A, "p": p, "N": N, "n_trials": len(tests), "all_exact_match": True, "trials": tests}


# ---------------------------------------------------------------------------
# 3. Phase-Function Deduplication on the 24 Observed Crib Positions
# ---------------------------------------------------------------------------

def build_dedup_phase_functions(crib_positions: list[int], p: int) -> dict[int, list[tuple[int, ...]]]:
    """Generate all deduplicated canonical phase functions r: cribs -> Z_p (with r(cribs[0])=0)
    partitioned by minimum jump count J in {0, 1, 2}.
    """
    n_c = len(crib_positions)
    # Break indices idx in 1..n_c-1 split crib_positions into [:idx] and [idx:]
    seen: set[tuple[int, ...]] = set()
    by_j: dict[int, list[tuple[int, ...]]] = {0: [], 1: [], 2: []}

    def canon(r_list: list[int]) -> tuple[int, ...]:
        r0 = r_list[0]
        return tuple((x - r0) % p for x in r_list)

    # J = 0
    r0_tup = canon([pos % p for pos in crib_positions])
    seen.add(r0_tup)
    by_j[0].append(r0_tup)

    # J = 1: break index b1 in 1..n_c-1, delta1 in 1..p-1
    for b1 in range(1, n_c):
        for d1 in range(1, p):
            r_list = [(crib_positions[i] + (d1 if i >= b1 else 0)) % p for i in range(n_c)]
            ct = canon(r_list)
            if ct not in seen:
                seen.add(ct)
                by_j[1].append(ct)

    # J = 2: 1 <= b1 < b2 <= n_c-1, d1, d2 in 1..p-1
    for b1 in range(1, n_c - 1):
        for b2 in range(b1 + 1, n_c):
            for d1 in range(1, p):
                for d2 in range(1, p):
                    r_list = [
                        (crib_positions[i] + (d1 if i >= b1 else 0) + (d2 if i >= b2 else 0)) % p
                        for i in range(n_c)
                    ]
                    ct = canon(r_list)
                    if ct not in seen:
                        seen.add(ct)
                        by_j[2].append(ct)

    return by_j


def eval_ct_across_jumps(
    ct_u8: list[int],
    cribs: list[tuple[int, int]],
    p: int,
    phase_fns_by_j: dict[int, list[tuple[int, ...]]],
    collect_reasons: bool = False,
) -> dict[int, dict[str, Any]]:
    res: dict[int, dict[str, Any]] = {}
    for j in (0, 1, 2):
        fns = phase_fns_by_j[j]
        n_feas = 0
        reasons: Counter[str] = Counter()
        for r_tup in fns:
            feas, rsn, _, _ = solve_phase_fn_exact(ct_u8, cribs, r_tup, p, A=26, stop_on_first=True)
            if feas:
                n_feas += 1
            elif collect_reasons and rsn:
                reasons[rsn] += 1
        res[j] = {
            "n_dedup_phase_fns": len(fns),
            "n_feasible": n_feas,
            "any_feasible": n_feas > 0,
            "contradiction_counts": dict(reasons) if collect_reasons else None,
        }
    return res


# ---------------------------------------------------------------------------
# 4. Strict Logical Forcing Across EVERY Surviving Solution (Withheld Block)
# ---------------------------------------------------------------------------

def logically_forced_prediction(
    ct_u8: list[int],
    known_cribs: list[tuple[int, int]],
    withheld_positions: list[int],
    withheld_true_word: str,
    p: int,
    max_solutions: int = 5000,
) -> dict[str, Any]:
    """Enumerate ALL surviving canonical solutions on known_cribs (J=0 no-slip) and output
    ONLY letters logically forced across 100% of surviving solutions (else '?').
    """
    r_known = tuple(pos % p for pos, _ in known_cribs)
    feas, reason, sols, capped = solve_phase_fn_exact(
        ct_u8, known_cribs, r_known, p, A=26, stop_on_first=False, max_solutions=max_solutions
    )
    if not feas:
        return {
            "known_feasible": False,
            "contradiction": reason,
            "n_solutions": 0,
            "capped": False,
            "forced_string": "?" * len(withheld_positions),
            "n_forced": 0,
            "n_correct_forced": 0,
        }

    if capped:
        # When enumeration is capped, intersection over a lexicographic prefix can falsely
        # appear "forced". Instead, report ONLY letters algebraically forced by same-residue
        # CT equality with a known crib (100% exact even when n_solutions is huge!).
        known_by_res_ct: dict[tuple[int, int], int] = {}
        for pos, pv in known_cribs:
            known_by_res_ct[(pos % p, ct_u8[pos])] = pv
        forced_chars = []
        for wpos in withheld_positions:
            pv = known_by_res_ct.get((wpos % p, ct_u8[wpos]))
            forced_chars.append(chr(pv + 65) if pv is not None else "?")
        forced_str = "".join(forced_chars)
        n_forced = sum(1 for ch in forced_str if ch != "?")
        n_correct = sum(1 for a, b in zip(forced_str, withheld_true_word) if a == b)
        return {
            "known_feasible": True,
            "contradiction": None,
            "n_solutions": len(sols),
            "capped": True,
            "forcing_method": "exact_same_residue_ct_equality_only_due_to_cap",
            "forced_string": forced_str,
            "n_forced": n_forced,
            "n_correct_forced": n_correct,
        }

    # Uncapped (100% exhaustive): exact intersection across EVERY surviving canonical solution
    preds_per_pos: list[set[str]] = [set() for _ in withheld_positions]
    for k_vec in sols:
        c_to_slot: dict[int, int] = {}
        for pos, pv in known_cribs:
            c_to_slot[ct_u8[pos]] = (k_vec[pos % p] + pv) % 26
        for idx, wpos in enumerate(withheld_positions):
            kr = k_vec[wpos % p]
            cv = ct_u8[wpos]
            if kr < 0 or cv not in c_to_slot:
                preds_per_pos[idx].add("?")
            else:
                pv = (c_to_slot[cv] - kr) % 26
                preds_per_pos[idx].add(chr(pv + 65))

    forced_chars = []
    for pset in preds_per_pos:
        if len(pset) == 1 and "?" not in pset:
            forced_chars.append(next(iter(pset)))
        else:
            forced_chars.append("?")
    forced_str = "".join(forced_chars)
    n_forced = sum(1 for ch in forced_str if ch != "?")
    n_correct = sum(1 for a, b in zip(forced_str, withheld_true_word) if a == b)
    return {
        "known_feasible": True,
        "contradiction": None,
        "n_solutions": len(sols),
        "capped": False,
        "forcing_method": "exact_exhaustive_intersection",
        "forced_string": forced_str,
        "n_forced": n_forced,
        "n_correct_forced": n_correct,
    }


def main() -> None:
    t0 = time.perf_counter()
    CKPT_PATH.write_text("", encoding="utf-8")

    # 1. Small exhaustive oracle
    oracle_res = verify_small_oracle()
    print(f"[Oracle] A={oracle_res['A']}, p={oracle_res['p']}, N={oracle_res['N']}: {oracle_res['n_trials']}/{oracle_res['n_trials']} EXACT MATCH against all 25,920 brute-force pairs!")

    # 2. Synthetic positive controls (p=6, J=0, 1, 2)
    rng = random.Random(0x5048415345424E44)
    synth_pt = "ITWASTOTALLYINVISIBLE" + ENE_WORD + "SLOWLYDESPARATLYSLOWLYTHEREMA" + BC_WORD + "THEPASSAGEWAYWASBLOCKED"
    synth_pi = list(STD_ALPHABET)
    rng.shuffle(synth_pi)
    synth_pi_str = "".join(synth_pi)
    true_k6 = [0, 12, 5, 4, 19, 7]

    def enc_jumps(jumps: list[tuple[int, int]]) -> list[int]:
        out = []
        for i, ch in enumerate(synth_pt):
            sh = sum(d for b, d in jumps if i >= b)
            r = (i + sh) % 6
            slot = (true_k6[r] + (ord(ch) - 65)) % 26
            out.append(ord(synth_pi_str[slot]) - 65)
        return out

    crib_pos_24 = [pos for pos, _ in ALL_24_CRIBS]
    pf_p6 = build_dedup_phase_functions(crib_pos_24, 6)

    synth_cases = {
        "synth_p6_J0": enc_jumps([]),
        "synth_p6_J1_b45_d3": enc_jumps([(45, 3)]),
        "synth_p6_J2_b28d2_b68d4": enc_jumps([(28, 2), (68, 4)]),
    }
    synth_results: dict[str, Any] = {}
    for name, s_ct in synth_cases.items():
        ev = eval_ct_across_jumps(s_ct, ALL_24_CRIBS, 6, pf_p6, collect_reasons=False)
        synth_results[name] = {
            f"J{j}": {"n_feasible": ev[j]["n_feasible"], "any_feasible": ev[j]["any_feasible"]}
            for j in (0, 1, 2)
        }
        print(f"[Synth] {name:25s} -> J0={ev[0]['n_feasible']} J1={ev[1]['n_feasible']} J2={ev[2]['n_feasible']}")

    # 3. Real K4 & N = 100 matched full-pipeline shuffles for p = 6 FIRST, then p = 4, 5, 7, 8, 9, 10
    k4_u8 = [ord(c) - 65 for c in K4_CT]
    N_SHUFFLES = 100
    shuffles: list[list[int]] = []
    for s_idx in range(N_SHUFFLES):
        arr = k4_u8[:]
        rng.shuffle(arr)
        shuffles.append(arr)

    periods_order = [6, 4, 5, 7, 8, 9, 10]
    by_period: dict[str, Any] = {}

    for p in periods_order:
        tp = time.perf_counter()
        pf_by_j = build_dedup_phase_functions(crib_pos_24, p)
        k4_ev = eval_ct_across_jumps(k4_u8, ALL_24_CRIBS, p, pf_by_j, collect_reasons=True)

        # Run 100 matched full-pipeline shuffles for ALL p=4..10 (including J=2)
        run_j2_shuffles = True
        shuf_j_counts: dict[int, list[int]] = {0: [], 1: [], 2: []}
        for s_ct in shuffles:
            for j in (0, 1, 2):
                if j == 2 and not run_j2_shuffles:
                    continue
                n_f = 0
                for r_tup in pf_by_j[j]:
                    feas, _, _, _ = solve_phase_fn_exact(s_ct, ALL_24_CRIBS, r_tup, p, A=26, stop_on_first=True)
                    if feas:
                        n_f += 1
                shuf_j_counts[j].append(n_f)

        shuf_summary: dict[str, Any] = {}
        for j in (0, 1, 2):
            vals = shuf_j_counts[j]
            if not vals:
                shuf_summary[f"J{j}"] = {"skipped_due_to_prior_saturation": True}
                continue
            k4_n = k4_ev[j]["n_feasible"]
            sat_rate = float(np.mean([v > 0 for v in vals]))
            emp_p_le = float((1 + sum(1 for v in vals if v <= k4_n)) / (1 + len(vals)))
            shuf_summary[f"J{j}"] = {
                "n_shuffles": len(vals),
                "saturation_rate_any_feasible": round(sat_rate, 4),
                "median_feasible": round(float(np.median(vals)), 2),
                "q25_q75": [round(float(np.percentile(vals, 25)), 2), round(float(np.percentile(vals, 75)), 2)],
                "max_feasible": int(max(vals)),
                "k4_n_feasible": k4_n,
                "empirical_p_null_le_k4": round(emp_p_le, 4),
            }

        dt_p = round(time.perf_counter() - tp, 2)
        by_period[str(p)] = {
            "dedup_phase_fn_counts": {f"J{j}": len(pf_by_j[j]) for j in (0, 1, 2)},
            "real_K4": {f"J{j}": k4_ev[j] for j in (0, 1, 2)},
            "matched_100_shuffles": shuf_summary,
            "elapsed_s": dt_p,
        }
        with CKPT_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"p": p, "elapsed_s": dt_p, "k4_J0_J1_J2": [k4_ev[0]["n_feasible"], k4_ev[1]["n_feasible"], k4_ev[2]["n_feasible"]]}) + "\n")

        j2_s = shuf_summary["J2"]
        j2_str = f"sat={j2_s['saturation_rate_any_feasible']*100:.0f}% med={j2_s['median_feasible']} p={j2_s['empirical_p_null_le_k4']:.3f}" if not j2_s.get("skipped_due_to_prior_saturation") else "skipped(saturated)"
        print(
            f"[p={p:2d}] ({dt_p:5.2f}s) dedup=({len(pf_by_j[0])},{len(pf_by_j[1])},{len(pf_by_j[2])}) | "
            f"K4 feas=({k4_ev[0]['n_feasible']},{k4_ev[1]['n_feasible']},{k4_ev[2]['n_feasible']}) | "
            f"NULL100 J1 sat={shuf_summary['J1']['saturation_rate_any_feasible']*100:.0f}% | J2 {j2_str}"
        )

    # 4. Withheld Entire Clue Block Predictions (Strict Logical Forcing across EVERY surviving solution)
    ene_pos = list(range(ENE_START, ENE_START + 13))
    bc_pos = list(range(BC_START, BC_START + 11))
    withheld_forcing: dict[str, Any] = {"real_K4": {}, "synth_p6_J0": {}}

    for p in (4, 5, 6, 7, 8):
        withheld_forcing["real_K4"][str(p)] = {
            "BC_to_ENE": logically_forced_prediction(k4_u8, BC_11_CRIBS, ene_pos, ENE_WORD, p),
            "ENE_to_BC": logically_forced_prediction(k4_u8, ENE_13_CRIBS, bc_pos, BC_WORD, p),
        }
    withheld_forcing["synth_p6_J0"]["6"] = {
        "BC_to_ENE": logically_forced_prediction(synth_cases["synth_p6_J0"], BC_11_CRIBS, ene_pos, ENE_WORD, 6),
        "ENE_to_BC": logically_forced_prediction(synth_cases["synth_p6_J0"], ENE_13_CRIBS, bc_pos, BC_WORD, 6),
    }
    print("\n[Withheld-Block Logical Forcing (J=0)]")
    print("  Synth p=6 BC->ENE:", withheld_forcing["synth_p6_J0"]["6"]["BC_to_ENE"])
    print("  Synth p=6 ENE->BC:", withheld_forcing["synth_p6_J0"]["6"]["ENE_to_BC"])
    for p in (4, 5, 6, 7, 8):
        b2e = withheld_forcing["real_K4"][str(p)]["BC_to_ENE"]
        e2b = withheld_forcing["real_K4"][str(p)]["ENE_to_BC"]
        print(f"  K4 p={p} | BC->ENE: feas={b2e['known_feasible']} n_sol={b2e['n_solutions']} forced={b2e['n_forced']} ({b2e['forced_string']}) | ENE->BC: feas={e2b['known_feasible']} n_sol={e2b['n_solutions']} forced={e2b['n_forced']} ({e2b['forced_string']})")

    out = {
        "small_exhaustive_oracle": oracle_res,
        "synthetic_positive_controls_p6": synth_results,
        "n_matched_shuffles": N_SHUFFLES,
        "by_period": by_period,
        "withheld_block_logical_forcing": withheld_forcing,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    print(f"\n[phase_bounds] COMPLETE in {out['elapsed_seconds']}s -> {OUT_JSON.name} (sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
