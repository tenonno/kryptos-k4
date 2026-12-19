"""Verify w=11 planted controls and summarize K4 w=8..11 exact AMSCO results."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.amsco_exact_recovery.verify_solver import (
    amsco_enc_perm,
    build_planted_english_pt,
    decrypt_amsco_periodic,
    encrypt_amsco_periodic,
    run_rust_solver,
)

DIR = ROOT / "experiments/amsco_exact_recovery"


def inspect_grid_geometry(w: int, start_size: int, is_chk: bool, n: int = 97) -> dict:
    cols = [[] for _ in range(w)]
    pos = 0
    r = 0
    seq_toggle = 0 if start_size == 1 else 1
    last_cap = 0
    last_take = 0
    last_rc = (0, 0)
    while pos < n:
        for c in range(w):
            if pos >= n:
                break
            if is_chk:
                cap = 1 if ((r + c + (0 if start_size == 1 else 1)) % 2 == 0) else 2
            else:
                cap = 1 if (seq_toggle == 0) else 2
                seq_toggle ^= 1
            take = min(cap, n - pos)
            last_cap = cap
            last_take = take
            last_rc = (r, c)
            for k in range(take):
                cols[c].append(pos + k)
            pos += take
        r += 1
    return {
        "w": w,
        "start_size": start_size,
        "grid_mode": "chk" if is_chk else "seq",
        "rows": r,
        "col_lens": [len(c) for c in cols],
        "last_cell_rc": list(last_rc),
        "last_cell_cap": last_cap,
        "last_cell_take": last_take,
        "truncated_odd_last_cell": last_take < last_cap,
    }


def main() -> None:
    # 1. Verify w=11 planted 97-char English controls
    w11_specs = [
        ("w11_s1_chk_fwd_ST_STD_Vig_p12", 15000, 11, [7, 2, 10, 4, 0, 8, 1, 9, 5, 3, 6], 1, True, "fwd", "Sub->Trans", "STD", "Vig", [4, 19, 2, 11, 25, 7, 14, 0, 18, 9, 6, 21]),
        ("w11_s2_chk_fwd_TS_KRY_Beau_p11", 16000, 11, [3, 9, 1, 6, 10, 0, 8, 2, 7, 4, 5], 2, True, "fwd", "Trans->Sub", "KRYPTOS", "Beau", [13, 5, 22, 1, 16, 8, 24, 3, 10, 17, 12]),
        ("w11_s1_chk_inv_ST_KRY_VarBeau_p10", 17000, 11, [9, 4, 1, 10, 2, 6, 0, 5, 8, 3, 7], 1, True, "inv", "Sub->Trans", "KRYPTOS", "VarBeau", [6, 15, 3, 20, 11, 0, 18, 9, 23, 7]),
        ("w11_s2_chk_inv_TS_STD_Beau_p12", 18000, 11, [2, 8, 5, 0, 10, 3, 9, 1, 6, 4, 7], 2, True, "inv", "Trans->Sub", "STD", "Beau", [11, 2, 17, 8, 25, 4, 13, 6, 20, 9, 1, 15]),
    ]

    w11_controls = []
    for name, off, w, perm, s, is_chk, direction, order, alpha, sub_fam, key in w11_specs:
        pt = build_planted_english_pt(off)
        ct = encrypt_amsco_periodic(pt, perm, s, is_chk, direction, order, alpha, sub_fam, key)
        p = len(key)
        expected_key_res = [(-k) % 26 for k in key] if sub_fam == "VarBeau" else list(key)
        expected_sub_mode = "Vig/VarBeau" if sub_fam in ("Vig", "VarBeau") else "Beau"

        rust_res = run_rust_solver(ct, [w], [p], max_store_sols=10000)
        matched = [
            r for r in rust_res["results"]
            if r["w"] == w
            and r["start_size"] == s
            and r["grid_mode"] == ("chk" if is_chk else "seq")
            and r["dir"] == direction
            and r["order"] == order
            and r["alphabet"] == alpha
            and r["sub_mode"] == expected_sub_mode
            and r["period"] == p
        ]
        assert len(matched) == 1
        r = matched[0]
        found_exact = False
        pt_exact = False
        regen_ok = False
        for sol in r["solutions"]:
            if sol["perm"] == perm:
                if all((kr is None) or (kr == expected_key_res[idx]) for idx, kr in enumerate(sol["key_res"])):
                    found_exact = True
                    full_key = [expected_key_res[idx] if kr is None else kr for idx, kr in enumerate(sol["key_res"])]
                    dec_pt = decrypt_amsco_periodic(ct, sol["perm"], s, is_chk, direction, order, alpha, expected_sub_mode, full_key)
                    pt_exact = dec_pt == pt
                    re_ct = encrypt_amsco_periodic(
                        dec_pt, sol["perm"], s, is_chk, direction, order, alpha,
                        "Vig" if expected_sub_mode == "Vig/VarBeau" else "Beau", full_key,
                    )
                    regen_ok = re_ct == ct
                    break
        rec = {
            "case": name,
            "w": w,
            "period": p,
            "status": r["status"],
            "solution_count": r["solution_count"],
            "nodes": r["nodes"],
            "elapsed_ms": r["elapsed_ms"],
            "found_exact_planted": found_exact,
            "pt_exact_97": pt_exact,
            "ct_regen_97": regen_ok,
            "pass": found_exact and pt_exact and regen_ok,
        }
        w11_controls.append(rec)
        print(f"[PLANTED w=11] {name}: status={r['status']} sols={r['solution_count']} nodes={r['nodes']} ms={r['elapsed_ms']:.1f} pass={rec['pass']}")
        assert rec["pass"], f"w=11 planted control failed: {name}"

    # 2. Grid geometries for w=8..11 on N=97
    geometries = []
    for w in (8, 9, 10, 11):
        modes = (True, False) if w % 2 == 0 else (True,)
        for s in (1, 2):
            for is_chk in modes:
                geometries.append(inspect_grid_geometry(w, s, is_chk, 97))

    # 3. Combine K4 results
    r8_10 = json.loads((DIR / "k4_w8_10_results.json").read_text(encoding="utf-8"))
    r11 = json.loads((DIR / "k4_w11_results.json").read_text(encoding="utf-8"))
    all_res = r8_10["results"] + r11["results"]

    by_w = {}
    for w in (8, 9, 10, 11):
        sub = [r for r in all_res if r["w"] == w]
        n_tuples = len(sub)
        n_sat = sum(1 for r in sub if r["status"] == "SAT")
        n_unsat = sum(1 for r in sub if r["status"] == "UNSAT")
        n_unk = sum(1 for r in sub if r["status"] == "UNKNOWN")
        nodes = sum(r["nodes"] for r in sub)
        ms = sum(r["elapsed_ms"] for r in sub)
        perms_covered = n_tuples * math.factorial(w)
        # Note: each Vig/VarBeau tuple covers BOTH Vigenere and Variant Beaufort (so 3 sub families across 2 checks)
        by_w[str(w)] = {
            "w": w,
            "w_factorial": math.factorial(w),
            "tuples": n_tuples,
            "sat": n_sat,
            "unsat": n_unsat,
            "unknown": n_unk,
            "total_nodes_visited": nodes,
            "sum_tuple_ms": round(ms, 2),
            "effective_perm_configs_ruled_out": perms_covered,
            "pruning_ratio": round(perms_covered / max(nodes, 1), 1),
        }

    summary = {
        "w11_planted_controls": w11_controls,
        "grid_geometries_n97": geometries,
        "k4_by_width": by_w,
        "k4_grand_total": {
            "total_tuples": len(all_res),
            "sat": sum(1 for r in all_res if r["status"] == "SAT"),
            "unsat": sum(1 for r in all_res if r["status"] == "UNSAT"),
            "unknown": sum(1 for r in all_res if r["status"] == "UNKNOWN"),
            "total_nodes_visited": sum(r["nodes"] for r in all_res),
            "wall_sec_w8_10": r8_10["summary"]["elapsed_sec"],
            "wall_sec_w11": r11["summary"]["elapsed_sec"],
            "total_wall_sec": round(r8_10["summary"]["elapsed_sec"] + r11["summary"]["elapsed_sec"], 3),
            "effective_perm_configs_ruled_out": sum(v["effective_perm_configs_ruled_out"] for v in by_w.values()),
        },
    }
    out_path = DIR / "k4_exact_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {out_path}")
    print(json.dumps(summary["k4_by_width"], indent=2))
    print(json.dumps(summary["k4_grand_total"], indent=2))


if __name__ == "__main__":
    main()
