#!/usr/bin/env python3
"""Resolve the 1 remaining UNKNOWN setting (#01) and 20 timeout positions (#04: 19, #37: 1)
using exact 12x multiplicative symmetry breaking x[a0] in {0, 1, 13, 14} (mod 26).

Mathematical justification:
  Every congruence x[y] +/- x[m] +/- x[k] == 0 (mod 26) is homogeneous over Z_26.
  Multiplying any valid bijective ranking x by a unit u in Z_26^* (12 odd units) yields
  another valid bijective ranking x' = (u * x) mod 26 (and primer r' = u * r mod 26) that
  produces the EXACT SAME plaintext at every single one of the 97 positions.
  Since u mod 13 ranges over all 12 nonzero residues of F_13^*, for any fixed letter a0,
  every equivalence class of solutions has a representative with x[a0] in {0, 1, 13, 14}.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET
from experiments.q3_residual_forced_letters.solve_q3_residual import (
    SUMMARY_JSON,
    build_cpsat_model,
    load_needed_transpositions,
    prove_forced_unknown_letters,
    verify_witness_independent,
)


def solve_with_symbreak(
    ct_idx: list[int],
    cribs_idx: dict[int, int],
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
    time_limit_s: float = 45.0,
    num_workers: int = 2,
    forbid_at_pos: tuple[int, int] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, x, primer_rank = build_cpsat_model(
        ct_idx, cribs_idx, perm, direction, lag, mode, m_size=26, forbid_at_pos=forbid_at_pos
    )
    # Pick a letter that appears frequently in crib equations (letter 4 = 'E')
    # Without loss of generality, x[4] in {0, 1, 13, 14}
    model.AddAllowedAssignments([x[4]], [(0,), (1,), (13,), (14,)])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = num_workers
    solver.parameters.random_seed = 42
    status = solver.Solve(model)
    elapsed = round(time.perf_counter() - t0, 4)

    out: dict[str, Any] = {
        "status": "SAT" if status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
                  else ("UNSAT" if status == cp_model.INFEASIBLE else "UNKNOWN"),
        "raw_status": solver.StatusName(status),
        "elapsed_s": elapsed,
        "branches": solver.NumBranches(),
        "conflicts": solver.NumConflicts(),
    }
    if out["status"] == "SAT":
        ranks = [solver.Value(v) for v in x]
        inv_alpha = [0] * 26
        for ch_i, r in enumerate(ranks):
            inv_alpha[r] = ch_i
        pr_ranks = [solver.Value(v) for v in primer_rank]
        pr_letters = [inv_alpha[r] for r in pr_ranks]
        out["alphabet_idx"] = inv_alpha
        out["primer_idx"] = pr_letters
    return out


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    results = data["results"]
    needed = {r["trans"] for r in results}
    trans_map = load_needed_transpositions(needed)

    k4_ct_i = [STD_ALPHABET.index(c) for c in K4_CIPHERTEXT]
    k4_cr_i = {p: STD_ALPHABET.index(c) for p, c in CRIB_CHARS.items()}

    # 1. Resolve any UNKNOWN settings (#01)
    for entry in results:
        if entry["status"] == "UNKNOWN":
            print(f"Resolving UNKNOWN #{entry['prio']:02d}: {entry['setting_id']} (symbreak, 45s)...", flush=True)
            perm = trans_map[entry["trans"]]
            res = solve_with_symbreak(
                k4_ct_i, k4_cr_i, perm, entry["dir"], entry["lag"], entry["mode"],
                time_limit_s=45.0, num_workers=2,
            )
            entry["status"] = res["status"]
            entry["raw_status"] = res["raw_status"]
            entry["solve_elapsed_s"] = res["elapsed_s"]
            entry["branches"] = res["branches"]
            entry["conflicts"] = res["conflicts"]
            entry["used_symbreak"] = True
            print(f"  -> {res['status']} in {res['elapsed_s']}s (branches={res['branches']})", flush=True)
            if res["status"] == "SAT":
                w_al = "".join(STD_ALPHABET[i] for i in res["alphabet_idx"])
                w_pr = "".join(STD_ALPHABET[i] for i in res["primer_idx"])
                ok_v, pt_v = verify_witness_independent(
                    K4_CIPHERTEXT, CRIB_CHARS, w_al, w_pr, perm, entry["dir"], entry["lag"], entry["mode"]
                )
                assert ok_v
                fl = prove_forced_unknown_letters(
                    K4_CIPHERTEXT, CRIB_CHARS, perm, entry["dir"], entry["lag"], entry["mode"],
                    STD_ALPHABET, w_al, w_pr, per_pos_time_s=10.0, num_workers=2,
                )
                entry["witness_alphabet"] = w_al
                entry["witness_primer"] = w_pr
                entry["witness_pt"] = pt_v
                entry["reenc_97_verified"] = ok_v
                entry["forced_analysis"] = fl

    # 2. Resolve any timeout unknown positions in SAT settings (#04, #37)
    for entry in results:
        if entry["status"] != "SAT":
            continue
        fl = entry["forced_analysis"]
        if fl["n_unknown_timeout"] == 0:
            continue
        print(f"Resolving {fl['n_unknown_timeout']} timeout positions in #{entry['prio']:02d} {entry['setting_id']}...", flush=True)
        perm = trans_map[entry["trans"]]
        pt0 = fl["witness0_pt"]
        witnesses_pts = [pt0]
        for d in fl["details"]:
            if d["status"] != "UNKNOWN":
                continue
            pos = d["pos_1based"] - 1
            ch0 = d["witness_letter"]
            # Check newly cached witnesses first
            alt_cached = next((w[pos] for w in witnesses_pts[1:] if w[pos] != ch0), None)
            if alt_cached is not None:
                d["status"] = "NON_FORCED"
                d["alt_letter"] = alt_cached
                d["reason"] = "cached_witness_symbreak"
                continue
            res = solve_with_symbreak(
                k4_ct_i, k4_cr_i, perm, entry["dir"], entry["lag"], entry["mode"],
                time_limit_s=12.0, num_workers=2, forbid_at_pos=(pos, STD_ALPHABET.index(ch0)),
            )
            if res["status"] == "UNSAT":
                d["status"] = "FORCED"
                d["reason"] = "proven_unsat_symbreak"
                d["elapsed_s"] = res["elapsed_s"]
            elif res["status"] == "SAT":
                alt_al = "".join(STD_ALPHABET[i] for i in res["alphabet_idx"])
                alt_pr = "".join(STD_ALPHABET[i] for i in res["primer_idx"])
                ok_a, pt_a = verify_witness_independent(
                    K4_CIPHERTEXT, CRIB_CHARS, alt_al, alt_pr, perm, entry["dir"], entry["lag"], entry["mode"]
                )
                assert ok_a and pt_a[pos] != ch0
                witnesses_pts.append(pt_a)
                d["status"] = "NON_FORCED"
                d["alt_letter"] = pt_a[pos]
                d["reason"] = "cpsat_alt_witness_symbreak"
                d["elapsed_s"] = res["elapsed_s"]
            else:
                d["elapsed_s"] = res["elapsed_s"]
                d["reason"] = f"timeout_symbreak_{res['raw_status']}"

        # Recompute summary fields for fl
        forced_list = []
        timeout_list = []
        detail_by_pos = {d["pos_1based"] - 1: d for d in fl["details"]}
        partial = []
        for i in range(97):
            if i in CRIB_CHARS:
                partial.append(CRIB_CHARS[i])
            else:
                st = detail_by_pos[i]
                if st["status"] == "FORCED":
                    partial.append(st["witness_letter"])
                    forced_list.append([i + 1, st["witness_letter"]])
                else:
                    partial.append("?")
                    if st["status"] == "UNKNOWN":
                        timeout_list.append(i + 1)
        fl["n_forced"] = len(forced_list)
        fl["n_non_forced"] = sum(1 for d in fl["details"] if d["status"] == "NON_FORCED")
        fl["n_unknown_timeout"] = len(timeout_list)
        fl["forced_letters_1based"] = forced_list
        fl["timeout_positions_1based"] = timeout_list
        fl["partial_reading"] = "".join(partial)
        print(f"  -> updated: forced={fl['n_forced']}/73 non_forced={fl['n_non_forced']}/73 timeout={fl['n_unknown_timeout']}/73", flush=True)

    # Recompute global counts and forced_letters_across_sat_settings
    sat_entries = [r for r in results if r["status"] == "SAT"]
    unsat_entries = [r for r in results if r["status"] == "UNSAT"]
    unk_entries = [r for r in results if r["status"] == "UNKNOWN"]
    forced_by_pos: dict[int, Counter] = {}
    for e in sat_entries:
        for p1, ch in e["forced_analysis"]["forced_letters_1based"]:
            forced_by_pos.setdefault(int(p1), Counter())[ch] += 1

    data["counts"] = {
        "total": len(results),
        "SAT": len(sat_entries),
        "UNSAT": len(unsat_entries),
        "UNKNOWN": len(unk_entries),
    }
    data["forced_letters_across_sat_settings"] = {
        str(p1): dict(cnt) for p1, cnt in sorted(forced_by_pos.items())
    }
    SUMMARY_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    sha = hashlib.sha256(SUMMARY_JSON.read_bytes()).hexdigest()[:16]
    print(f"\nUpdated {SUMMARY_JSON.name} (sha256={sha}): SAT={len(sat_entries)} UNSAT={len(unsat_entries)} UNKNOWN={len(unk_entries)}")
    print("Top forced positions across SAT settings:")
    for p1, cnt in sorted(forced_by_pos.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))[:15]:
        print(f"  pos {p1:2d}: {dict(cnt)} (total {sum(cnt.values())}/{len(sat_entries)})")


if __name__ == "__main__":
    main()
