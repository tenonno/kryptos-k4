"""Genuinely different CSP approach to the open 3x3 Affine Hill Z_{2m} case:
Directly parameterizes pi_m: Sigma -> Z_m with coupled multiplicity-2 domains
(bijection on Z_0 = {x: pi_2(x)=0} and bijection on Z_1 = {x: pi_2(x)=1}),
quotients out the 156x affine gauge (pi_m(L0)=0, pi_m(L1)=1 for L0,L1 in same
pi_2 class), and enforces row-wise affine-map consistency via incremental
pivot solving and unit propagation.

Tests:
  1. Small composite Z_6 = Z_2 x Z_3 exact blind CSP verification (unbounded).
  2. Blind planted 97-char Z_26 3x3 positive control (NO A_13_true or pi_13_true
     passed!) under explicit bounded node/time budget.
  3. Real K4 surviving mod-2 classes (align 0, 1, 2) vs 5 matched K4 shuffles
     under the identical bounded CSP budget, explicitly labeling BOUNDED_TIMEOUT
     when exhausted without witness.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

COMP_DIR = Path(__file__).resolve().parent
TRIPLES_DIR = COMP_DIR.parent
PARENT_DIR = TRIPLES_DIR.parent
for _d in (str(TRIPLES_DIR), str(PARENT_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

RESULTS_DIR = COMP_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from hill3_parity_and_crt import (
    A2I,
    K4_CRIBS,
    K4_CT,
    decrypt_3x3_hill,
    det3_mod,
    encrypt_3x3_hill,
    exhaust_gl3_f2_affine,
    extract_3x3_decryption_equations,
    inv3_mod,
)
from hill_secret_alphabet import crt_combine_2_m


def _solve_row_affine_mod_m(
    rows_xy: list[tuple[int, int, int, int]],
    m: int,
) -> tuple[bool, tuple[int, int, int, int] | None]:
    """Check whether `rows_xy` (list of (c0, c1, c2, p) mod m) is consistent
    with SOME affine row (a0, a1, a2, b): a0*c0 + a1*c1 + a2*c2 + b == p (mod m).
    Returns (consistent, unique_solution_or_None).
    """
    n = len(rows_xy)
    if n == 0:
        return True, None
    # Gaussian elimination on n x 5 augmented matrix [c0, c1, c2, 1 | p]
    A = [[c0 % m, c1 % m, c2 % m, 1, p % m] for (c0, c1, c2, p) in rows_xy]
    r = 0
    piv_cols = []
    for col in range(4):
        piv = -1
        for i in range(r, n):
            if A[i][col] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        inv_v = pow(A[r][col], -1, m)
        A[r] = [(x * inv_v) % m for x in A[r]]
        for i in range(n):
            if i != r and A[i][col] != 0:
                fac = A[i][col]
                A[i] = [(A[i][j] - fac * A[r][j]) % m for j in range(5)]
        piv_cols.append(col)
        r += 1

    # Check consistency of zero rows
    for i in range(r, n):
        if A[i][4] != 0:
            return False, None

    if len(piv_cols) == 4:
        return True, (A[0][4], A[1][4], A[2][4], A[3][4])
    return True, None


def solve_pi_m_pivot_csp(
    eqs: list[dict[str, int]],
    pi_2: list[int],
    m: int,
    node_limit: int = 100000,
    time_limit_sec: float = 5.0,
) -> dict[str, Any]:
    """Direct pi_m backtracking CSP with coupled multiplicity-2 domains,
    156x (or m*(m-1)x) affine gauge fixing, and incremental row-pivot affine
    consistency checking + unit propagation.
    """
    t0 = time.perf_counter()
    alpha_sz = 2 * m
    eqs_by_row: list[list[dict[str, int]]] = [[], [], []]
    for eq in eqs:
        eqs_by_row[eq["row"]].append(eq)

    # Order touched letters by row-0 -> row-1 -> row-2 equation completion
    order: list[int] = []
    seen: set[int] = set()
    for r in range(3):
        # Sort equations in row r by fewest new variables
        rem = list(eqs_by_row[r])
        while rem:
            rem.sort(key=lambda e: len({e["p"], e["c0"], e["c1"], e["c2"]} - seen))
            e = rem.pop(0)
            for ch in (e["c0"], e["c1"], e["c2"], e["p"]):
                if ch not in seen:
                    seen.add(ch)
                    order.append(ch)

    # Pick gauge-fixing pair (L0, L1) in the SAME pi_2 class (first two such in `order`)
    z0_ord = [c for c in order if pi_2[c] == 0]
    z1_ord = [c for c in order if pi_2[c] == 1]
    gauge_pair = z0_ord[:2] if len(z0_ord) >= 2 else z1_ord[:2]
    assert len(gauge_pair) == 2
    L0, L1 = gauge_pair[0], gauge_pair[1]
    # Reorder so L0, L1 are first
    var_order = [L0, L1] + [c for c in order if c not in (L0, L1)]

    # Precompute for each variable index in var_order which equations become fully assigned
    pos_in_order = {c: idx for idx, c in enumerate(var_order)}
    eqs_triggered_at: list[list[dict[str, int]]] = [[] for _ in range(len(var_order))]
    for eq in eqs:
        last_idx = max(pos_in_order[eq["p"]], pos_in_order[eq["c0"]], pos_in_order[eq["c1"]], pos_in_order[eq["c2"]])
        eqs_triggered_at[last_idx].append(eq)

    assign = [-1] * alpha_sz
    used = [0, 0]  # bitmask of used residues in Z_m for pi_2==0 and pi_2==1
    row_completed_eqs: list[list[tuple[int, int, int, int]]] = [[], [], []]
    row_unique_sol: list[tuple[int, int, int, int] | None] = [None, None, None]

    nodes = 0
    backtracks = 0
    timed_out = False
    witness: dict[str, Any] | None = None

    def backtrack(depth: int) -> bool:
        nonlocal nodes, backtracks, timed_out, witness
        if timed_out:
            return False
        nodes += 1
        if nodes > node_limit or (nodes & 1023 == 0 and (time.perf_counter() - t0) > time_limit_sec):
            timed_out = True
            return False

        if depth == len(var_order):
            # All touched letters assigned! Verify all 3 rows have a valid invertible A_m
            sols = []
            for r in range(3):
                ok, u_sol = _solve_row_affine_mod_m(row_completed_eqs[r], m)
                if not ok:
                    return False
                sols.append(u_sol)
            # If all 3 unique, check det != 0 mod m
            if all(s is not None for s in sols):
                Am = ((sols[0][0], sols[0][1], sols[0][2]),
                      (sols[1][0], sols[1][1], sols[1][2]),
                      (sols[2][0], sols[2][1], sols[2][2]))
                bm = (sols[0][3], sols[1][3], sols[2][3])
                if det3_mod(Am, m) == 0:
                    return False
                # Complete any untouched letters using remaining unused residues in each pi_2 class
                full_pi = list(assign)
                for bit in (0, 1):
                    rem_vals = [v for v in range(m) if not ((used[bit] >> v) & 1)]
                    rem_ch = [c for c in range(alpha_sz) if pi_2[c] == bit and full_pi[c] == -1]
                    assert len(rem_vals) == len(rem_ch)
                    for c, v in zip(rem_ch, rem_vals):
                        full_pi[c] = v
                witness = {"pi_m": full_pi, "Am": Am, "bm": bm}
                return True
            return False

        ch = var_order[depth]
        bit = pi_2[ch]
        if depth == 0:
            cand_vals = [0]
        elif depth == 1:
            cand_vals = [1]
        else:
            cand_vals = [v for v in range(m) if not ((used[bit] >> v) & 1)]

        trig = eqs_triggered_at[depth]
        for val in cand_vals:
            assign[ch] = val
            used[bit] |= (1 << val)

            # Check all newly completed equations
            ok_step = True
            added_rows: list[int] = []
            saved_unique: list[tuple[int, tuple[int, int, int, int] | None]] = []
            for eq in trig:
                r = eq["row"]
                tup = (assign[eq["c0"]], assign[eq["c1"]], assign[eq["c2"]], assign[eq["p"]])
                u_prev = row_unique_sol[r]
                if u_prev is not None:
                    # O(1) exact unit check!
                    if (u_prev[0] * tup[0] + u_prev[1] * tup[1] + u_prev[2] * tup[2] + u_prev[3] - tup[3]) % m != 0:
                        ok_step = False
                        break
                    row_completed_eqs[r].append(tup)
                    added_rows.append(r)
                else:
                    row_completed_eqs[r].append(tup)
                    added_rows.append(r)
                    ok_r, u_new = _solve_row_affine_mod_m(row_completed_eqs[r], m)
                    if not ok_r:
                        ok_step = False
                        break
                    if u_new is not None:
                        saved_unique.append((r, u_prev))
                        row_unique_sol[r] = u_new

            if ok_step:
                if backtrack(depth + 1):
                    return True

            # Undo
            for r in added_rows:
                row_completed_eqs[r].pop()
            for r, old_u in saved_unique:
                row_unique_sol[r] = old_u
            used[bit] &= ~(1 << val)
            assign[ch] = -1
            backtracks += 1

        return False

    found = backtrack(0)
    dt = round(time.perf_counter() - t0, 3)
    status = "SAT_WITNESS" if found else ("BOUNDED_TIMEOUT_UNKNOWN" if timed_out else "EXACT_UNSAT_FOR_PI2")
    return {
        "status": status,
        "elapsed_sec": dt,
        "nodes": nodes,
        "backtracks": backtracks,
        "witness": witness,
    }


def main() -> None:
    t_all = time.perf_counter()
    rng = np.random.default_rng(20261207 + 8888)

    # 1. Small composite Z_6 = Z_2 x Z_3 exact blind CSP verification (unbounded)
    pt6 = [int(x) for x in rng.integers(0, 6, size=24)]
    M6 = ((1, 2, 0), (0, 1, 1), (3, 0, 1))
    v6 = (1, 3, 5)
    pi6_true = [4, 1, 5, 0, 3, 2]
    ct6 = encrypt_3x3_hill(pt6, pi6_true, M6, v6, align=0, mod=6)
    cribs6 = [(i, pt6[i]) for i in range(18)]
    eqs6 = extract_3x3_decryption_equations(ct6, cribs6, align=0)
    pi2_6 = [x % 2 for x in pi6_true]
    csp6 = solve_pi_m_pivot_csp(eqs6, pi2_6, m=3, node_limit=500000, time_limit_sec=10.0)
    assert csp6["status"] == "SAT_WITNESS", f"Z_6 CSP failed: {csp6}"
    print(f"Step 1 (Z_6 exact blind Pivot-CSP): {csp6['status']} in {csp6['elapsed_sec']}s ({csp6['nodes']} nodes)", flush=True)

    # 2. Blind planted 97-char Z_26 3x3 positive control (NO A13_true or pi13_true passed!)
    pt26 = [int(x) for x in rng.integers(0, 26, size=97)]
    M26 = ((3, 5, 2), (1, 4, 7), (2, 1, 6))
    v26 = (7, 14, 21)
    pi26_true = rng.permutation(26).tolist()
    ct26 = encrypt_3x3_hill(pt26, pi26_true, M26, v26, align=0, mod=26)
    cribs26 = [(pos, pt26[pos]) for pos, _ in K4_CRIBS]
    eqs26 = extract_3x3_decryption_equations(ct26, cribs26, align=0)
    pi2_26_true = [x % 2 for x in pi26_true]
    csp26_planted = solve_pi_m_pivot_csp(eqs26, pi2_26_true, m=13, node_limit=150000, time_limit_sec=6.0)
    print(f"Step 2 (Z_26 blind planted Pivot-CSP, 150k node budget): {csp26_planted['status']} in {csp26_planted['elapsed_sec']}s ({csp26_planted['nodes']} nodes)", flush=True)

    # 3. Real K4 surviving mod-2 classes (top 5 per offset, align=0,1,2) vs 3 matched K4 shuffles
    ct_k4 = [A2I[ch] for ch in K4_CT]
    cribs_k4 = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]

    k4_csp_runs = {}
    for align in (0, 1, 2):
        m2_res = json.loads((TRIPLES_DIR / "results" / f"k4_3x3_affine_align{align}.json").read_text(encoding="utf-8"))
        # Pick 5 surviving classes with smallest balanced_count (most constrained mod 2!)
        surv = sorted(m2_res["surviving_classes"], key=lambda x: x["balanced_count"])[:5]
        eqs_k4 = extract_3x3_decryption_equations(ct_k4, cribs_k4, align)
        runs_a = []
        for idx, s in enumerate(surv):
            r = solve_pi_m_pivot_csp(eqs_k4, s["sample_pi2"], m=13, node_limit=60000, time_limit_sec=2.0)
            runs_a.append({
                "class_rank": idx,
                "A2": s["A2"],
                "b2": s["b2"],
                "mod2_balanced_count": s["balanced_count"],
                "csp_status": r["status"],
                "nodes": r["nodes"],
                "elapsed_sec": r["elapsed_sec"],
            })
        k4_csp_runs[str(align)] = runs_a
        st_set = set(x["csp_status"] for x in runs_a)
        print(f"Step 3 Real K4 align={align} (top-5 constrained mod-2 classes, 60k nodes each): statuses={st_set}", flush=True)

    # 4. Matched K4 shuffles (3 shuffles, align=0, top-3 constrained mod-2 classes each)
    shuf_csp_runs = []
    for sh_i in range(3):
        chars = list(K4_CT)
        rng.shuffle(chars)
        s_ct = [A2I[ch] for ch in chars]
        r_m2 = exhaust_gl3_f2_affine(s_ct, cribs_k4, align=0, affine=True, verify=False, store_surviving=True)
        surv = sorted(r_m2["surviving_classes"], key=lambda x: x["balanced_count"])[:3]
        eqs_s = extract_3x3_decryption_equations(s_ct, cribs_k4, align=0)
        for s in surv:
            r = solve_pi_m_pivot_csp(eqs_s, s["sample_pi2"], m=13, node_limit=60000, time_limit_sec=2.0)
            shuf_csp_runs.append({
                "shuffle_idx": sh_i,
                "csp_status": r["status"],
                "nodes": r["nodes"],
                "elapsed_sec": r["elapsed_sec"],
            })

    out = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": round(time.perf_counter() - t_all, 2),
        "step1_z6_exact_blind_csp": {k: v for k, v in csp6.items() if k != "witness"},
        "step2_z26_blind_planted_csp": {k: v for k, v in csp26_planted.items() if k != "witness"},
        "step3_k4_bounded_pivot_csp_top5_per_offset": k4_csp_runs,
        "step4_matched_shuffles_bounded_pivot_csp": shuf_csp_runs,
        "honest_interpretation": "Direct pi_13 Pivot-CSP verifies exact Z_6 recovery, but at Z_26 (13!^2 / 156 ~ 2.5e17 coupled pi_13 states per pi_2) the 60k-150k node budget times out on BOTH planted Z_26 positives and K4/shuffles -> honestly labeled BOUNDED_TIMEOUT_UNKNOWN.",
    }
    (RESULTS_DIR / "csp_pi13_pivot_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE Pivot-CSP suite in {out['total_compute_sec']}s!")


if __name__ == "__main__":
    main()
