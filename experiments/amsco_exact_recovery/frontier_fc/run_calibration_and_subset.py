"""Calibrate forward-checking (arc-consistency) AMSCO solver on previously-UNKNOWN
blind positives first; only if positive recovery succeeds, run the predeclared
tractable unresolved K4 fwd subset.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4 import K4_CIPHERTEXT
from experiments.amsco_exact_recovery.verify_solver import (
    build_planted_english_pt,
    encrypt_amsco_periodic,
)
from experiments.amsco_exact_recovery.frontier.analyze_frontier import (
    build_disjoint_quadgram_table,
    score_non_crib_quadgrams,
    verify_and_analyze_survivor,
)

FC_DIR = ROOT / "experiments/amsco_exact_recovery/frontier_fc"
FC_BIN = FC_DIR / "solver_rs/target/release/amsco_fc_solver.exe"


def run_fc(ct: str, widths: list[int], periods: list[int], max_nodes: int, max_ms: int) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cmd = [
            str(FC_BIN),
            "--ct", ct,
            "--widths", ",".join(str(w) for w in widths),
            "--periods", ",".join(str(p) for p in periods),
            "--threads", "2",
            "--stop-on-first-sat",
            "--max-nodes", str(max_nodes),
            "--max-ms", str(max_ms),
            "--max-store-sols", "5",
            "--out", str(tmp_path),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(tmp_path.read_text(encoding="utf-8"))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    qtable = build_disjoint_quadgram_table()

    # ------------------------------------------------------------------
    # Step 1: Calibrate on the 2 previously-UNKNOWN blind positives
    # ------------------------------------------------------------------
    prev_unk_positives = [
        ("pos_w16_fwd_ST_STD_Vig_p12", 24000, 16, [11, 4, 15, 6, 0, 13, 1, 14, 7, 2, 12, 3, 9, 5, 10, 8], 1, True, "Sub->Trans", "STD", "Vig", [7, 14, 2, 21, 9, 3, 18, 11, 0, 24, 5, 16], 25000000, 2000),
        ("pos_w15_fwd_TS_KRY_Beau_p14", 23000, 15, [10, 4, 14, 6, 0, 12, 1, 13, 7, 2, 11, 3, 9, 5, 8], 1, True, "Trans->Sub", "KRYPTOS", "Beau", [12, 5, 19, 8, 24, 1, 16, 3, 21, 9, 14, 2, 18, 7], 25000000, 2000),
    ]

    cal_results = []
    any_recovered = False
    for name, off, w, perm, s, is_chk, order, alpha, sub_fam, key, mn, mm in prev_unk_positives:
        pt = build_planted_english_pt(off)
        ct = encrypt_amsco_periodic(pt, perm, s, is_chk, "fwd", order, alpha, sub_fam, key)
        p = len(key)
        expected_sub_mode = "Vig/VarBeau" if sub_fam in ("Vig", "VarBeau") else "Beau"

        res = run_fc(ct, [w], [p], max_nodes=mn, max_ms=mm)
        matched = [
            r for r in res["results"]
            if r["w"] == w and r["start_size"] == s and r["grid_mode"] == ("chk" if is_chk else "seq")
            and r["order"] == order and r["alphabet"] == alpha and r["sub_mode"] == expected_sub_mode
            and r["period"] == p
        ]
        assert len(matched) == 1
        r = matched[0]
        rec = {
            "case": name,
            "prev_status": "UNKNOWN (25M nodes)",
            "fc_status": r["status"],
            "cap_reason": r["cap_reason"],
            "nodes": r["nodes"],
            "fc_prunes": r["fc_prunes"],
            "elapsed_ms": r["elapsed_ms"],
            "true_nc_q": score_non_crib_quadgrams(pt, qtable)["non_crib_q_per_char"],
        }
        if r["solutions"]:
            any_recovered = True
            an = verify_and_analyze_survivor(ct, r, r["solutions"][0], qtable)
            rec["exact_perm"] = (r["solutions"][0]["perm"] == perm)
            rec["recovered_nc_q"] = an["lm_best_unknown_fill"]["non_crib_q_per_char"]
            rec["ct_97_regen_verified"] = an["ct_97_regen_verified"]
            rec["recovered_segments"] = an["lm_best_unknown_fill"]["hidden_text_segments"]
        else:
            rec["exact_perm"] = False
        cal_results.append(rec)
        print(
            f"[FC CALIB] {name}: prev=UNKNOWN -> fc={r['status']} nodes={r['nodes']} "
            f"fc_prunes={r['fc_prunes']} ms={r['elapsed_ms']:.1f} exact_perm={rec['exact_perm']}"
        )

    out = {
        "blind_positive_calibration": cal_results,
        "calibration_passed": any_recovered,
        "k4_predeclared_subset": [],
        "k4_survivors": [],
    }

    if not any_recovered:
        print("STOP: Forward checking did NOT recover either previously-UNKNOWN blind positive. Preserving existing UNKNOWN.")
        (FC_DIR / "fc_checkpoint.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return

    # ------------------------------------------------------------------
    # Step 2: Run small predeclared tractable unresolved K4 fwd subset
    # ------------------------------------------------------------------
    # Selected strictly by computational difficulty (smallest w, smallest p with UNKNOWN fwd):
    # 1. w=13, fwd, p=16 (had 4 UNKNOWN)
    # 2. w=14, fwd, p=9,11,12 (had 1+16+32 = 49 UNKNOWN)
    # 3. w=15, fwd, p=9,10 (had 12+16 = 28 UNKNOWN)
    # 4. w=16, fwd, p=8 (had 19 UNKNOWN)
    subset_slices = [
        ("w13_fwd_p16", [13], [16], 25000000, 3000),
        ("w14_fwd_p9_11_12", [14], [9, 11, 12], 25000000, 3000),
        ("w15_fwd_p9_10", [15], [9, 10], 25000000, 3000),
        ("w16_fwd_p8", [16], [8], 25000000, 3000),
    ]

    for label, ws, ps, mn, mm in subset_slices:
        res = run_fc(K4_CIPHERTEXT, ws, ps, max_nodes=mn, max_ms=mm)
        s = res["summary"]
        slice_rec = {
            "slice": label,
            "widths": ws,
            "periods": ps,
            "total_tuples": s["total_jobs"],
            "sat": s["sat"],
            "unsat": s["unsat"],
            "unknown": s["unknown"],
            "total_nodes": s["total_nodes"],
            "total_fc_prunes": s["total_fc_prunes"],
            "elapsed_sec": s["elapsed_sec"],
        }
        out["k4_predeclared_subset"].append(slice_rec)
        print(
            f"[K4 FC SUBSET] {label}: tuples={s['total_jobs']} SAT={s['sat']} "
            f"UNSAT={s['unsat']} UNKNOWN={s['unknown']} nodes={s['total_nodes']} "
            f"fc_prunes={s['total_fc_prunes']} elapsed={s['elapsed_sec']}s"
        )
        for r in res["results"]:
            if r["status"] in ("SAT", "SAT_FIRST"):
                for sol in r["solutions"]:
                    out["k4_survivors"].append(verify_and_analyze_survivor(K4_CIPHERTEXT, r, sol, qtable))

    (FC_DIR / "fc_checkpoint.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {FC_DIR / 'fc_checkpoint.json'}")


if __name__ == "__main__":
    main()
