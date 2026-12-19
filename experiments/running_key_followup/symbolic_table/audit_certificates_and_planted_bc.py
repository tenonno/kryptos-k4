#!/usr/bin/env python3
"""Deep certificate audit, independent Z3 cross-check of surviving F1/F2/S Carter windows,
reversed Carter Vol. I scan, and planted N=26 BC-only ENE domain positive-control benchmark.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "symbolic_table_solver.exe"
CARTER_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/carter_vol1_clean.alpha"
SMITH_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/smith_1923_clean.alpha"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_symbolic_table_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

ENE_START = 21
ENE_PT = "EASTNORTHEAST"
BC_START = 63
BC_PT = "BERLINCLOCK"


def az(ch: str) -> int:
    return ord(ch) - ord("A")


def run_rust_batch(items: list[tuple[int, str, list[tuple[int, int, int]]]], max_nodes: int = 2_000_000) -> list[dict]:
    lines = []
    for p, mode, eqs in items:
        eq_str = ";".join(f"{c},{pt},{k}" for c, pt, k in eqs)
        lines.append(f"{p} {mode} {eq_str}")
    proc = subprocess.run(
        [str(SOLVER_BIN), "solve-batch", "--max-nodes", str(max_nodes), "--max-witnesses", "1"],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]


def solve_z3_exact(eqs: list[tuple[int, int, int]], mode: str = "vig", timeout_ms: int = 15000) -> str:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    r = [z3.Int(f"r_{i}") for i in range(26)]
    d = z3.Int("d")
    for x in r:
        s.add(x >= 0, x < 26)
    s.add(d >= 0, d < 26)
    s.add(z3.Distinct(r))
    for c, p, k in eqs:
        if mode == "vig":
            s.add((r[c] - r[p] - r[k] - d) % 26 == 0)
        elif mode == "beau":
            s.add((r[k] - r[c] - r[p] - d) % 26 == 0)
        elif mode == "var":
            s.add((r[p] - r[c] - r[k] - d) % 26 == 0)
    res = s.check()
    return "SAT" if res == z3.sat else ("UNSAT" if res == z3.unsat else "UNKNOWN")


def find_f0_survivors(text: str, mode: str = "vig") -> list[int]:
    """Find all offsets in `text` that pass F0 (direct equalities & pair collisions) in Python."""
    cribs = sorted(CRIB_CHARS.items())
    survivors = []
    n_win = len(text) - 96
    for off in range(n_win):
        forced_zero = None
        triples = []
        ok = True
        for pos, p_ch in cribs:
            c_ch = K4_CIPHERTEXT[pos]
            k_ch = text[off + pos]
            if mode == "vig":
                a, b, c = c_ch, p_ch, k_ch
            elif mode == "beau":
                a, b, c = k_ch, c_ch, p_ch
            else:
                a, b, c = p_ch, c_ch, k_ch
            if a == b:
                if forced_zero is not None and forced_zero != c:
                    ok = False
                    break
                forced_zero = c
            if a == c:
                if forced_zero is not None and forced_zero != b:
                    ok = False
                    break
                forced_zero = b
            blo, bhi = (b, c) if b <= c else (c, b)
            for a2, b2, c2 in triples:
                b2lo, b2hi = (b2, c2) if b2 <= c2 else (c2, b2)
                if blo == b2lo and bhi == b2hi and a != a2:
                    ok = False
                    break
                if a == a2:
                    if (b == b2 and c != c2) or (b == c2 and c != b2) or (c == b2 and b != c2) or (c == c2 and b != b2):
                        ok = False
                        break
            if not ok:
                break
            triples.append((a, b, c))
        if ok:
            survivors.append(off)
    return survivors


def main() -> None:
    t0 = time.time()
    carter = CARTER_PATH.read_text(encoding="ascii").strip()
    smith = SMITH_PATH.read_text(encoding="ascii").strip()
    cribs = sorted(CRIB_CHARS.items())

    out: dict = {}

    # 1. Analytical necessary conditions on Carter Vol. I (vig primary)
    n_win = len(carter) - 96
    c_k27_k65 = sum(1 for off in range(n_win) if carter[off + 27] == carter[off + 65])
    c_k32_k73 = sum(1 for off in range(n_win) if carter[off + 32] == carter[off + 73])
    c_both = sum(1 for off in range(n_win) if carter[off + 27] == carter[off + 65] and carter[off + 32] == carter[off + 73])
    out["k4_vig_necessary_conditions"] = {
        "total_windows": n_win,
        "pass_K27_eq_K65": c_k27_k65,
        "pass_K32_eq_K73": c_k32_k73,
        "pass_both_K27eqK65_and_K32eqK73": c_both,
    }
    print("[1] Necessary conditions on Carter Vol. I (vig):", out["k4_vig_necessary_conditions"], flush=True)

    # 2. Extract ALL F0-surviving windows of Carter Vol. I (vig: 14, var: 22) and cross-check with Z3!
    vig_f0_surv = find_f0_survivors(carter, "vig")
    assert len(vig_f0_surv) == 14, f"Expected 14 F0 survivors for vig, got {len(vig_f0_surv)}"
    vig_eqs_list = [
        (13, "vig", [(az(K4_CIPHERTEXT[pos]), az(p_ch), az(carter[off + pos])) for pos, p_ch in cribs])
        for off in vig_f0_surv
    ]
    rust_vig_14 = run_rust_batch(vig_eqs_list)
    vig_14_audit = []
    for off, (_, _, eqs), rres in zip(vig_f0_surv, vig_eqs_list, rust_vig_14):
        zres = solve_z3_exact(eqs, "vig", timeout_ms=10000)
        assert rres["status"] == "UNSAT"
        assert zres in ("UNSAT", "UNKNOWN"), f"Z3 found SAT on offset {off}!"
        vig_14_audit.append({
            "offset": off,
            "rust_status": rres["status"],
            "rust_reason": rres["reason"],
            "nullity_p": rres["nullity_p"],
            "active_vars": rres["active_vars"],
            "z3_status": zres,
            "key_ene": carter[off + 21 : off + 34],
            "key_bc": carter[off + 63 : off + 74],
        })
    z3_confirmed_vig = sum(1 for x in vig_14_audit if x["z3_status"] == "UNSAT")
    out["carter_vig_14_f0_survivors_audit"] = {
        "count": len(vig_14_audit),
        "rust_unsat": len(vig_14_audit),
        "z3_confirmed_unsat": z3_confirmed_vig,
        "z3_timeout": len(vig_14_audit) - z3_confirmed_vig,
        "windows": vig_14_audit,
    }
    print(f"[2] Carter vig 14 F0-survivors: Rust UNSAT=14/14, Z3 confirmed UNSAT={z3_confirmed_vig}/14", flush=True)

    # 3. Reversed Carter Vol. I full scan (all 261,584 windows, vig/beau/var)
    carter_rev = carter[::-1]
    rev_path = TMP_DIR / "carter_vol1_rev.alpha"
    rev_path.write_text(carter_rev, encoding="ascii")
    rev_results = {}
    for mode in ["vig", "beau", "var"]:
        proc = subprocess.run(
            [str(SOLVER_BIN), "scan-joint", "--text", str(rev_path), "--mode", mode, "--max-nodes", "2000000", "--threads", "2"],
            text=True,
            capture_output=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        rev_results[mode] = res
        print(f"[3] Reversed Carter [{mode:4s}]: win={res['windows']} SAT={res['sat']} UNSAT={res['unsat']} UNK={res['unknown']} ({res['elapsed_sec']:.2f}s)", flush=True)
    out["carter_vol1_reversed_joint"] = rev_results

    # 4. Planted N=26 BC-only ENE Domain Positive Control (20 planted random-alphabet cases)
    rng = random.Random(20261207)
    bc_positions = [(BC_START + i, az(ch)) for i, ch in enumerate(BC_PT)]
    ene_positions = [(ENE_START + i, az(ch)) for i, ch in enumerate(ENE_PT)]

    planted_bc_records = []
    tot_slots = 0
    tot_forced = 0
    tot_forced_ok = 0
    tot_true_feas = 0
    tot_true_excl = 0
    tot_true_unk = 0
    tot_feas_sum = 0
    tot_excl_sum = 0
    tot_unk_sum = 0
    all13_feas_cases = 0

    for idx in range(20):
        perm = list(range(26))
        rng.shuffle(perm)
        inv = [0] * 26
        for ch, rk in enumerate(perm):
            inv[rk] = ch
        d = (idx * 5 + 1) % 26
        off = 500 + idx * 2000
        win = smith[off : off + 97]

        # Build planted ciphertext at BC and ENE positions
        bc_eqs = []
        for pos, pv in bc_positions:
            kv = az(win[pos])
            cv = inv[(perm[pv] + perm[kv] + d) % 26]
            bc_eqs.append((cv, pv, kv))

        # Check BC-only SAT
        r_bc = run_rust_batch([(13, "vig", bc_eqs)], max_nodes=100_000)[0]
        assert r_bc["status"] == "SAT", f"Planted case {idx} BC-only not SAT!"

        # Build all 13*26 = 338 domain queries for ENE (without using ENE_PT!)
        queries = []
        ene_true_p = []
        for j, (pos, pv_true) in enumerate(ene_positions):
            kv = az(win[pos])
            cv = inv[(perm[pv_true] + perm[kv] + d) % 26]
            ene_true_p.append(pv_true)
            for p_cand in range(26):
                queries.append((13, "vig", bc_eqs + [(cv, p_cand, kv)]))

        q_res = run_rust_batch(queries, max_nodes=50_000)
        case_all13 = True
        case_forced = 0
        case_forced_ok = 0
        case_excl_sum = 0
        for j in range(13):
            tot_slots += 1
            feas = []
            excl = []
            unk = []
            for p_cand in range(26):
                st = q_res[j * 26 + p_cand]["status"]
                if st == "SAT":
                    feas.append(p_cand)
                elif st == "UNSAT":
                    excl.append(p_cand)
                else:
                    unk.append(p_cand)
            tot_feas_sum += len(feas)
            tot_excl_sum += len(excl)
            tot_unk_sum += len(unk)
            case_excl_sum += len(excl)

            tp = ene_true_p[j]
            if tp in feas:
                tot_true_feas += 1
            elif tp in excl:
                tot_true_excl += 1
                case_all13 = False
                raise AssertionError(f"SOUNDNESS BUG: true ENE letter excluded in planted case {idx} pos {j}!")
            else:
                tot_true_unk += 1
                case_all13 = False

            if len(feas) == 1 and len(unk) == 0:
                tot_forced += 1
                case_forced += 1
                if feas[0] == tp:
                    tot_forced_ok += 1
                    case_forced_ok += 1
        if case_all13:
            all13_feas_cases += 1
        planted_bc_records.append({
            "case": idx,
            "forced": case_forced,
            "forced_correct": case_forced_ok,
            "mean_excl_per_slot": round(case_excl_sum / 13.0, 2),
            "all13_true_feasible": case_all13,
        })

    out["planted_20_bc_ene_domains"] = {
        "cases": 20,
        "bc_sat": 20,
        "total_ene_slots": tot_slots,
        "forced_slots": tot_forced,
        "forced_correct": tot_forced_ok,
        "mean_feasible_domain": round(tot_feas_sum / tot_slots, 4),
        "mean_excluded_domain": round(tot_excl_sum / tot_slots, 4),
        "mean_unknown_domain": round(tot_unk_sum / tot_slots, 4),
        "true_ene_feasible": tot_true_feas,
        "true_ene_excluded": tot_true_excl,
        "true_ene_unknown": tot_true_unk,
        "windows_all13_true_ene_feasible": all13_feas_cases,
        "per_case": planted_bc_records,
    }
    print(
        f"[4] Planted 20 BC->ENE: all13_true_feas={all13_feas_cases}/20, true_excl={tot_true_excl}/260, "
        f"forced={tot_forced} (correct={tot_forced_ok}/{tot_forced}), mean_excl={tot_excl_sum/tot_slots:.2f}",
        flush=True,
    )

    out["elapsed_sec"] = round(time.time() - t0, 3)
    out_path = OUT_DIR / "certificate_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
