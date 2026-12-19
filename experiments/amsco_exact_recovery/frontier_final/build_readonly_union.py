"""Build strict read-only union across all AMSCO exact recovery stages with zero
double counting, verify any first witnesses on 97 chars, and keep every
unresolved entry explicit.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4 import K4_CIPHERTEXT
from experiments.amsco_exact_recovery.frontier.analyze_frontier import (
    build_disjoint_quadgram_table,
    verify_and_analyze_survivor,
)

BASE_DIR = ROOT / "experiments/amsco_exact_recovery"
FRONTIER_DIR = BASE_DIR / "frontier"
FC_DIR = BASE_DIR / "frontier_fc"
FINAL_DIR = BASE_DIR / "frontier_final"


def tuple_key(r: dict) -> tuple:
    return (
        r["w"],
        r["start_size"],
        r["grid_mode"],
        r["dir"],
        r["order"],
        r["alphabet"],
        r["sub_mode"],
        r["period"],
    )


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load Stage 0: w=8..11, p=2..12 (2,112 unique tuples)
    # ------------------------------------------------------------------
    union: dict[tuple, dict] = {}
    for fname in ("k4_w8_10_results.json", "k4_w11_results.json"):
        data = json.loads((BASE_DIR / fname).read_text(encoding="utf-8"))
        for r in data["results"]:
            k = tuple_key(r)
            assert k not in union, f"Duplicate key in Stage 0: {k}"
            union[k] = {
                "status": r["status"],
                "cap_reason": "none",
                "source": f"base/{fname}",
            }
    assert len(union) == 2112

    # ------------------------------------------------------------------
    # 2. Load Stage 1: frontier w=12..16, p=2..16 (3,840 unique tuples)
    # ------------------------------------------------------------------
    for w in (12, 13, 14, 15, 16):
        fname = f"k4_w{w}_p2_16.json"
        data = json.loads((FRONTIER_DIR / fname).read_text(encoding="utf-8"))
        for r in data["results"]:
            k = tuple_key(r)
            assert k not in union, f"Duplicate key in Stage 1: {k}"
            union[k] = {
                "status": r["status"],
                "cap_reason": r.get("cap_reason", "none"),
                "source": f"frontier/{fname}",
            }
    assert len(union) == 2112 + 3840

    # ------------------------------------------------------------------
    # 3. Overlay Stage 2: frontier_fc (176 fwd tuples, 100 newly UNSAT)
    # ------------------------------------------------------------------
    fc_slices = [(13, {16}), (14, {9, 11, 12}), (15, {9, 10}), (16, {8})]
    fc_ckpt = json.loads((FC_DIR / "fc_checkpoint.json").read_text(encoding="utf-8"))
    assert all(s["sat"] == 0 and s["unknown"] == 0 for s in fc_ckpt["k4_predeclared_subset"])
    stage2_newly_resolved = 0
    for k, v in list(union.items()):
        w, _, _, d, _, _, _, p = k
        if d == "fwd" and any(w == sw and p in sps for sw, sps in fc_slices):
            if v["status"] == "UNKNOWN":
                stage2_newly_resolved += 1
            union[k] = {
                "status": "UNSAT",
                "cap_reason": "none",
                "source": "frontier_fc/fc_checkpoint.json",
            }
    assert stage2_newly_resolved == 100

    # ------------------------------------------------------------------
    # 4. Overlay Stage 3: frontier_final/checkpoints.jsonl (457 still-UNKNOWN fwd)
    # ------------------------------------------------------------------
    ckpt_path = FINAL_DIR / "checkpoints.jsonl"
    stage3_records = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(stage3_records) == 457, f"Expected 457 checkpointed tuples, got {len(stage3_records)}"

    qtable = None
    verified_witnesses = []
    stage3_sat = 0
    stage3_unsat = 0
    stage3_unk = 0
    stage3_unk_reasons: dict[str, int] = {}
    stage3_nodes = 0
    stage3_fc_prunes = 0
    stage3_sum_ms = 0.0

    for r in stage3_records:
        k = tuple_key(r)
        assert k in union, f"Unknown tuple in Stage 3: {k}"
        assert union[k]["status"] == "UNKNOWN", f"Double-processed non-UNKNOWN tuple: {k}"
        st = r["status"]
        cr = r.get("cap_reason", "none")
        stage3_nodes += r["nodes"]
        stage3_fc_prunes += r["fc_prunes"]
        stage3_sum_ms += r["elapsed_ms"]

        if st == "SAT_FIRST":
            stage3_sat += 1
            if qtable is None:
                qtable = build_disjoint_quadgram_table()
            for sol in r["solutions"]:
                verified_witnesses.append(verify_and_analyze_survivor(K4_CIPHERTEXT, r, sol, qtable))
        elif st == "UNSAT":
            stage3_unsat += 1
        else:
            stage3_unk += 1
            stage3_unk_reasons[cr] = stage3_unk_reasons.get(cr, 0) + 1

        union[k] = {
            "status": st,
            "cap_reason": cr,
            "source": "frontier_final/checkpoints.jsonl",
        }

    # ------------------------------------------------------------------
    # 5. Aggregate strict no-double-counting union statistics
    # ------------------------------------------------------------------
    by_w_dir: dict[str, dict] = {}
    for w in range(8, 17):
        for d in ("fwd", "inv"):
            sub = [(k, v) for k, v in union.items() if k[0] == w and k[3] == d]
            if not sub:
                continue
            by_w_dir[f"w{w}_{d}"] = {
                "w": w,
                "dir": d,
                "total": len(sub),
                "sat": sum(1 for _, v in sub if v["status"] in ("SAT", "SAT_FIRST")),
                "unsat": sum(1 for _, v in sub if v["status"] == "UNSAT"),
                "unknown": sum(1 for _, v in sub if v["status"] == "UNKNOWN"),
            }

    # Stage 3 breakdown by (w, p)
    stage3_by_wp: dict[str, dict] = {}
    for r in stage3_records:
        lbl = f"w{r['w']}_p{r['period']}"
        if lbl not in stage3_by_wp:
            stage3_by_wp[lbl] = {"w": r["w"], "p": r["period"], "total": 0, "sat": 0, "unsat": 0, "unknown": 0}
        stage3_by_wp[lbl]["total"] += 1
        if r["status"] == "SAT_FIRST":
            stage3_by_wp[lbl]["sat"] += 1
        elif r["status"] == "UNSAT":
            stage3_by_wp[lbl]["unsat"] += 1
        else:
            stage3_by_wp[lbl]["unknown"] += 1

    # Explicit unresolved entries list (all remaining UNKNOWN across the entire union)
    unresolved_explicit = []
    for k, v in sorted(union.items()):
        if v["status"] == "UNKNOWN":
            w, s, gm, d, order, alpha, sm, p = k
            unresolved_explicit.append({
                "w": w, "start_size": s, "grid_mode": gm, "dir": d,
                "order": order, "alphabet": alpha, "sub_mode": sm, "period": p,
                "cap_reason": v["cap_reason"],
                "source": v["source"],
            })

    total_sat = sum(1 for v in union.values() if v["status"] in ("SAT", "SAT_FIRST"))
    total_unsat = sum(1 for v in union.values() if v["status"] == "UNSAT")
    total_unk = sum(1 for v in union.values() if v["status"] == "UNKNOWN")
    assert total_sat + total_unsat + total_unk == len(union) == 5952

    summary = {
        "stage3_final_fwd_pass": {
            "pending_fwd_input": 457,
            "sat_first": stage3_sat,
            "newly_resolved_unsat": stage3_unsat,
            "still_unknown": stage3_unk,
            "unknown_cap_reasons": stage3_unk_reasons,
            "total_nodes": stage3_nodes,
            "total_fc_prunes": stage3_fc_prunes,
            "sum_tuple_ms": round(stage3_sum_ms, 2),
            "by_wp": stage3_by_wp,
        },
        "verified_witnesses": verified_witnesses,
        "readonly_union_totals": {
            "unique_tuples": len(union),
            "sat": total_sat,
            "unsat": total_unsat,
            "unknown": total_unk,
            "unknown_fwd": sum(1 for x in unresolved_explicit if x["dir"] == "fwd"),
            "unknown_inv": sum(1 for x in unresolved_explicit if x["dir"] == "inv"),
        },
        "readonly_union_by_w_dir": by_w_dir,
    }

    (FINAL_DIR / "readonly_union_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (FINAL_DIR / "unresolved_explicit.json").write_text(json.dumps(unresolved_explicit, indent=2), encoding="utf-8")

    print("=== STAGE 3 FINAL FWD PASS ===")
    print(json.dumps(summary["stage3_final_fwd_pass"], indent=2))
    print("=== READ-ONLY UNION TOTALS (NO DOUBLE COUNTING) ===")
    print(json.dumps(summary["readonly_union_totals"], indent=2))
    print(f"Verified witnesses: {len(verified_witnesses)}")
    for w_rec in verified_witnesses:
        print(
            f"  WITNESS: {w_rec['tuple']} forced={w_rec['forced_key_slots']}/{w_rec['tuple']['period']} "
            f"nc_q={w_rec['lm_best_unknown_fill']['non_crib_q_per_char']} "
            f"ioc={w_rec['lm_best_unknown_fill']['non_crib_ioc']} "
            f"regen97={w_rec['ct_97_regen_verified']} "
            f"hidden={w_rec['lm_best_unknown_fill']['hidden_text_segments']}"
        )


if __name__ == "__main__":
    main()
