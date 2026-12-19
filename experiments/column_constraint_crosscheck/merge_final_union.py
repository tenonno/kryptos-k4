"""
Final Read-Only Union across ALL 512 canonical (768 full-grid) column_calibration schedules:
  1. experiments/exact_calibration_routes/results.json (read-only)
  2. experiments/exact_calibration_routes/checkpoints/*.jsonl (read-only, latest P=5,6 continuation)
  3. experiments/column_constraint_crosscheck/expansion_results.json (256 inv=0 + W1011_T2)
  4. experiments/column_constraint_crosscheck/p7_12_results.json ((10,11) inv=1 P=7..12)

Flags any SAT/UNSAT disagreement, preserves strict UNKNOWN semantics for partial shards,
and outputs exact remaining unresolved canonical/full counts.
"""

from __future__ import annotations

import glob
import json
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ECR_DIR = BASE_DIR.parent / "exact_calibration_routes"
WIDTH_PAIRS = [(7, 8), (8, 9), (9, 10), (10, 11)]


def col_cal_schedule_id(w_idx: int, use_kry: int, mode: int, period: int, sub_on_ct: int, invert: int) -> int:
    return ((((w_idx * 2 + use_kry) * 3 + mode) * 8 + (period - 5)) * 2 + sub_on_ct) * 2 + invert


def norm_ecr_status(s: str) -> str:
    if s == "exact_zero":
        return "UNSAT"
    if s == "witness_found":
        return "SAT"
    return "UNKNOWN"


def main():
    grid = {}
    for w_idx, (w1, w2) in enumerate(WIDTH_PAIRS):
        for use_kry, alpha in ((0, "STD"), (1, "KRYPTOS")):
            for mode, mname in ((0, "Vig"), (1, "Beau")):
                for period in range(5, 13):
                    for sub_on_ct in (False, True):
                        for invert in (False, True):
                            key = (w1, w2, invert, sub_on_ct, alpha, mname, period)
                            sid_p = col_cal_schedule_id(w_idx, use_kry, mode, period, int(sub_on_ct), int(invert))
                            covered = [sid_p]
                            if mode == 0:
                                covered.append(col_cal_schedule_id(w_idx, use_kry, 2, period, int(sub_on_ct), int(invert)))
                            grid[key] = {
                                "cal_w1": w1, "cal_w2": w2,
                                "invert": invert, "sub_on_ct": sub_on_ct,
                                "alphabet": alpha, "mode": mname, "period": period,
                                "covered_schedule_ids": covered,
                                "ecr_initial": "NOT_RUN",
                                "ecr_continuation": "NOT_RUN",
                                "ecr_cont_shards": None,
                                "ecr_combined": "UNKNOWN",
                                "cc_inv0_and_t2": "NOT_RUN",
                                "cc_p7_12": "NOT_RUN",
                                "cc_p7_12_shards": None,
                                "cc_combined": "UNKNOWN",
                                "merged_status": "UNKNOWN",
                                "disagreement": False,
                            }
    assert len(grid) == 512

    # 1. ECR initial + resolve_9_10_results.json (read-only)
    for ecr_file in ("results.json", "resolve_9_10_results.json"):
        fp_ecr = ECR_DIR / ecr_file
        if not fp_ecr.exists():
            continue
        ecr = json.loads(fp_ecr.read_text(encoding="utf-8"))
        for row in ecr.get("settings", []):
            if row.get("group") != "calibration_768_outer":
                continue
            if row["dir"] == "fwd_fwd":
                invert, cw1, cw2 = True, row["w1"], row["w2"]
            elif row["dir"] == "inv_inv":
                invert, cw1, cw2 = False, row["w2"], row["w1"]
            else:
                continue
            key = (cw1, cw2, invert, row["layer"] == "T1_T2_S", row["alpha"], row["mode"], row["p"])
            st = norm_ecr_status(row["status"])
            if st in ("SAT", "UNSAT") or grid[key]["ecr_initial"] == "NOT_RUN":
                grid[key]["ecr_initial"] = st

    # 2. ECR checkpoints (latest read-only)
    pat = re.compile(r"^(\d+)_(\d+)_(fwd_fwd|inv_inv)_(S_T1_T2|T1_T2_S)_(STD|KRYPTOS)_(Vig|Beau)_p(\d+)\.jsonl$")
    ckpt_files = sorted(glob.glob(str(ECR_DIR / "checkpoints" / "*.jsonl")))
    for fp in ckpt_files:
        m = pat.match(Path(fp).name)
        if not m:
            continue
        w1_f, w2_f = int(m.group(1)), int(m.group(2))
        d_f, lay_f, alph_f, mode_f, p_f = m.group(3), m.group(4), m.group(5), m.group(6), int(m.group(7))
        if d_f == "fwd_fwd":
            invert, cw1, cw2 = True, w1_f, w2_f
        else:
            invert, cw1, cw2 = False, w2_f, w1_f
        key = (cw1, cw2, invert, lay_f == "T1_T2_S", alph_f, mode_f, p_f)
        if key not in grid:
            continue
        expected_shards = cw1 * (cw1 - 1)
        seen = {}
        has_wit = False
        for line in Path(fp).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            seen[obj["shard"]] = obj["status"]
            if obj["status"] == "witness_found":
                has_wit = True
        if has_wit:
            cst = "SAT"
        elif len(seen) == expected_shards and all(v == "exact_zero" for v in seen.values()):
            cst = "UNSAT"
        else:
            cst = "UNKNOWN"
        grid[key]["ecr_continuation"] = cst
        grid[key]["ecr_cont_shards"] = f"{len(seen)}/{expected_shards}"

    # 3. Our earlier expansion_results.json (256 inv=0 + W1011_T2)
    exp = json.loads((BASE_DIR / "expansion_results.json").read_text(encoding="utf-8"))
    for row in exp["part_b_k4_inv0_256"]["results"]:
        mname = "Vig" if row["mode"] == 0 else "Beau"
        key = (row["w1"], row["w2"], False, row["sub_on_ct"], row["alphabet"], mname, row["period"])
        grid[key]["cc_inv0_and_t2"] = row["status"]
    t2_cfg = exp["part_c_w1011_t2_completion"]["config"]
    grid[(10, 11, True, t2_cfg["sub_on_ct"], t2_cfg["alphabet"], "Vig", t2_cfg["period"])]["cc_inv0_and_t2"] = (
        exp["part_c_w1011_t2_completion"]["runs"]["real_k4"]["status"]
    )

    # 4. Our new p7_12_results.json ((10,11) inv=1 P=7..12)
    p712 = json.loads((BASE_DIR / "p7_12_results.json").read_text(encoding="utf-8"))
    for ps in p712["periods"]:
        for s in ps["settings"]:
            key = (10, 11, True, s["sub_on_ct"], s["alphabet"], s["mode_name"], s["period"])
            grid[key]["cc_p7_12"] = s["status"]
            grid[key]["cc_p7_12_shards"] = f"{s['shards_completed']}/{s['total_shards']}"

    # Combine & check disagreements
    disagreements = []
    overlap_ecr_vs_cc = 0
    for entry in grid.values():
        ecr_s = [s for s in (entry["ecr_initial"], entry["ecr_continuation"]) if s in ("SAT", "UNSAT")]
        cc_s = [s for s in (entry["cc_inv0_and_t2"], entry["cc_p7_12"]) if s in ("SAT", "UNSAT")]

        entry["ecr_combined"] = "SAT" if "SAT" in ecr_s else ("UNSAT" if "UNSAT" in ecr_s else "UNKNOWN")
        entry["cc_combined"] = "SAT" if "SAT" in cc_s else ("UNSAT" if "UNSAT" in cc_s else "UNKNOWN")

        all_cert = set(ecr_s + cc_s)
        if len(all_cert) > 1:
            entry["disagreement"] = True
            entry["merged_status"] = "DISAGREEMENT"
            disagreements.append(entry)
        elif "SAT" in all_cert:
            entry["merged_status"] = "SAT"
        elif "UNSAT" in all_cert:
            entry["merged_status"] = "UNSAT"
        else:
            entry["merged_status"] = "UNKNOWN"

        if entry["ecr_combined"] in ("SAT", "UNSAT") and entry["cc_combined"] in ("SAT", "UNSAT"):
            overlap_ecr_vs_cc += 1

    all_rows = list(grid.values())

    def summarize(rows, field):
        cc = Counter(r[field] for r in rows)
        cf = Counter()
        for r in rows:
            cf[r[field]] += len(r["covered_schedule_ids"])
        return {
            "canonical": {"SAT": cc["SAT"], "UNSAT": cc["UNSAT"], "UNKNOWN": cc["UNKNOWN"]},
            "full": {"SAT": cf["SAT"], "UNSAT": cf["UNSAT"], "UNKNOWN": cf["UNKNOWN"]},
        }

    # Detailed (10,11) invert=True breakdown by period P=5..12
    w1011_inv1_by_p = {}
    for p in range(5, 13):
        sub = [r for r in all_rows if r["cal_w1"] == 10 and r["cal_w2"] == 11 and r["invert"] and r["period"] == p]
        w1011_inv1_by_p[str(p)] = {
            "ecr": summarize(sub, "ecr_combined"),
            "cc": summarize(sub, "cc_combined"),
            "merged": summarize(sub, "merged_status"),
            "ecr_shards_sample": sorted(set(r["ecr_cont_shards"] for r in sub if r["ecr_cont_shards"])),
            "cc_shards_sample": sorted(set(r["cc_p7_12_shards"] for r in sub if r["cc_p7_12_shards"])),
        }

    unresolved = [
        {
            "cal_w1": r["cal_w1"], "cal_w2": r["cal_w2"], "invert": r["invert"],
            "sub_on_ct": r["sub_on_ct"], "alphabet": r["alphabet"], "mode": r["mode"],
            "period": r["period"], "covered_schedule_ids": r["covered_schedule_ids"],
            "ecr_cont_shards": r["ecr_cont_shards"], "cc_p7_12_shards": r["cc_p7_12_shards"],
        }
        for r in all_rows if r["merged_status"] == "UNKNOWN"
    ]

    out = {
        "counts": {
            "total_canonical": 512,
            "total_full_768": 768,
            "ecr_ckpt_files_read": len(ckpt_files),
            "overlap_ecr_vs_cc_certified": overlap_ecr_vs_cc,
            "disagreements": len(disagreements),
        },
        "overall": {
            "ecr_combined": summarize(all_rows, "ecr_combined"),
            "cc_combined": summarize(all_rows, "cc_combined"),
            "merged_final": summarize(all_rows, "merged_status"),
        },
        "w1011_inv1_by_period": w1011_inv1_by_p,
        "remaining_unresolved_canonical": len(unresolved),
        "remaining_unresolved_full768": sum(len(r["covered_schedule_ids"]) for r in unresolved),
        "remaining_unresolved": unresolved,
    }

    out_path = BASE_DIR / "final_union_512.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== FINAL READ-ONLY UNION (512 CANONICAL / 768 FULL SCHEDULES) ===")
    print(f"  ECR ckpts read: {len(ckpt_files)} | Overlap certified: {overlap_ecr_vs_cc} | Disagreements: {len(disagreements)}")
    print(f"  ECR combined:  {out['overall']['ecr_combined']}")
    print(f"  CC combined:   {out['overall']['cc_combined']}")
    print(f"  MERGED FINAL:  {out['overall']['merged_final']}")
    print("\n  (10,11) invert=True by period (canonical /8 -> full /12):")
    for p_s, d in w1011_inv1_by_p.items():
        mc = d["merged"]["canonical"]
        mf = d["merged"]["full"]
        print(f"    P={int(p_s):2d}: UNSAT={mc['UNSAT']}/8 ({mf['UNSAT']:2d}/12) UNK={mc['UNKNOWN']}/8 ({mf['UNKNOWN']:2d}/12) | ecr_shards={d['ecr_shards_sample']} cc_shards={d['cc_shards_sample']}")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
