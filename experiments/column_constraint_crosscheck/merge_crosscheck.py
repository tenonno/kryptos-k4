"""
Read-only merge and disagreement audit between:
  1. experiments/exact_calibration_routes/results.json (initial run)
  2. experiments/exact_calibration_routes/checkpoints/*.jsonl (sharded continuation)
  3. experiments/column_constraint_crosscheck/expansion_results.json (this worker's expansion)

Maps all 512 canonical non-redundant settings (covering all 768 column_calibration schedules
without duplicate counting), flags any SAT/UNSAT disagreement, and lists every remaining
unresolved canonical setting. Strictly read-only on exact_calibration_routes/.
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
    # 1. Initialize all 512 canonical settings of the 768-schedule column_calibration grid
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
                                "crosscheck": "NOT_RUN",
                                "merged_status": "UNKNOWN",
                                "disagreement": False,
                            }
    assert len(grid) == 512

    # 2. Load exact_calibration_routes/results.json (read-only)
    ecr = json.loads((ECR_DIR / "results.json").read_text(encoding="utf-8"))
    ecr_loaded = 0
    for row in ecr["settings"]:
        if row.get("group") != "calibration_768_outer":
            continue
        # Operator mapping verified in operator_mapping_verification.json:
        # invert=True  -> dir=fwd_fwd, w1=cal_w1, w2=cal_w2
        # invert=False -> dir=inv_inv, w1=cal_w2, w2=cal_w1
        if row["dir"] == "fwd_fwd":
            invert = True
            cw1, cw2 = row["w1"], row["w2"]
        elif row["dir"] == "inv_inv":
            invert = False
            cw1, cw2 = row["w2"], row["w1"]
        else:
            continue
        sub_on_ct = (row["layer"] == "T1_T2_S")
        key = (cw1, cw2, invert, sub_on_ct, row["alpha"], row["mode"], row["p"])
        assert key in grid, f"Unmapped ECR setting: {key}"
        st = norm_ecr_status(row["status"])
        grid[key]["ecr_initial"] = st
        ecr_loaded += 1
    assert ecr_loaded == 512, f"Expected 512 calibration_768_outer entries, got {ecr_loaded}"

    # 3. Load exact_calibration_routes/checkpoints/*.jsonl (read-only)
    pat = re.compile(r"^(\d+)_(\d+)_(fwd_fwd|inv_inv)_(S_T1_T2|T1_T2_S)_(STD|KRYPTOS)_(Vig|Beau)_p(\d+)\.jsonl$")
    ckpt_files = sorted(glob.glob(str(ECR_DIR / "checkpoints" / "*.jsonl")))
    ckpt_loaded = 0
    for fp in ckpt_files:
        name = Path(fp).name
        m = pat.match(name)
        if not m:
            continue
        w1_f, w2_f = int(m.group(1)), int(m.group(2))
        d_f, lay_f, alph_f, mode_f, p_f = m.group(3), m.group(4), m.group(5), m.group(6), int(m.group(7))
        if d_f == "fwd_fwd":
            invert = True
            cw1, cw2 = w1_f, w2_f
        else:
            invert = False
            cw1, cw2 = w2_f, w1_f
        sub_on_ct = (lay_f == "T1_T2_S")
        key = (cw1, cw2, invert, sub_on_ct, alph_f, mode_f, p_f)
        if key not in grid:
            continue

        expected_shards = cw1 * (cw1 - 1)  # 72 for (9,10), 90 for (10,11)
        seen_shards = {}
        has_witness = False
        for line in Path(fp).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            seen_shards[obj["shard"]] = obj["status"]
            if obj["status"] == "witness_found":
                has_witness = True

        if has_witness:
            cst = "SAT"
        elif len(seen_shards) == expected_shards and all(v == "exact_zero" for v in seen_shards.values()):
            cst = "UNSAT"
        else:
            cst = "UNKNOWN"

        grid[key]["ecr_continuation"] = cst
        grid[key]["ecr_cont_shards"] = f"{len(seen_shards)}/{expected_shards}"
        ckpt_loaded += 1

    # Combine ECR initial + continuation
    for entry in grid.values():
        statuses = [s for s in (entry["ecr_initial"], entry["ecr_continuation"]) if s in ("SAT", "UNSAT")]
        if "SAT" in statuses and "UNSAT" in statuses:
            entry["disagreement"] = True
            entry["ecr_combined"] = "DISAGREEMENT"
        elif "SAT" in statuses:
            entry["ecr_combined"] = "SAT"
        elif "UNSAT" in statuses:
            entry["ecr_combined"] = "UNSAT"
        else:
            entry["ecr_combined"] = "UNKNOWN"

    # 4. Load our expansion_results.json
    exp = json.loads((BASE_DIR / "expansion_results.json").read_text(encoding="utf-8"))
    cc_loaded = 0
    for row in exp["part_b_k4_inv0_256"]["results"]:
        mname = "Vig" if row["mode"] == 0 else "Beau"
        key = (row["w1"], row["w2"], False, row["sub_on_ct"], row["alphabet"], mname, row["period"])
        grid[key]["crosscheck"] = row["status"]
        cc_loaded += 1

    # W1011_T2 completion
    t2 = exp["part_c_w1011_t2_completion"]
    t2_cfg = t2["config"]
    t2_key = (10, 11, True, t2_cfg["sub_on_ct"], t2_cfg["alphabet"], "Vig", t2_cfg["period"])
    grid[t2_key]["crosscheck"] = t2["runs"]["real_k4"]["status"]
    cc_loaded += 1

    # 4 higher-period invert=True (10,11) probes
    for row in exp["part_d_w1011_inv1_higher_period"]:
        mname = "Vig" if row["mode"] == 0 else "Beau"
        key = (10, 11, True, row["sub_on_ct"], row["alphabet"], mname, row["period"])
        grid[key]["crosscheck"] = row["status"]
        cc_loaded += 1

    # 5. Merge & check for disagreements
    disagreements = []
    overlap_both_certified = 0
    newly_certified_by_crosscheck = 0

    for key, entry in grid.items():
        e_st = entry["ecr_combined"]
        c_st = entry["crosscheck"]
        if e_st in ("SAT", "UNSAT") and c_st in ("SAT", "UNSAT"):
            overlap_both_certified += 1
            if e_st != c_st:
                entry["disagreement"] = True
                disagreements.append(entry)
                entry["merged_status"] = "DISAGREEMENT"
                continue
        if e_st == "SAT" or c_st == "SAT":
            entry["merged_status"] = "SAT"
        elif e_st == "UNSAT" or c_st == "UNSAT":
            entry["merged_status"] = "UNSAT"
        else:
            entry["merged_status"] = "UNKNOWN"

        if e_st == "UNKNOWN" and c_st in ("SAT", "UNSAT"):
            newly_certified_by_crosscheck += 1

    # Summaries
    def summarize(rows, field):
        c_canon = Counter(r[field] for r in rows)
        c_full = Counter()
        for r in rows:
            c_full[r[field]] += len(r["covered_schedule_ids"])
        return {
            "canonical_512": {"SAT": c_canon["SAT"], "UNSAT": c_canon["UNSAT"], "UNKNOWN": c_canon["UNKNOWN"]},
            "full_768": {"SAT": c_full["SAT"], "UNSAT": c_full["UNSAT"], "UNKNOWN": c_full["UNKNOWN"]},
        }

    all_rows = list(grid.values())
    by_width_inv = {}
    for w1, w2 in WIDTH_PAIRS:
        for inv in (False, True):
            sub = [r for r in all_rows if r["cal_w1"] == w1 and r["cal_w2"] == w2 and r["invert"] == inv]
            lbl = f"{w1}x{w2}_inv{int(inv)}"
            by_width_inv[lbl] = {
                "ecr_initial": summarize(sub, "ecr_initial"),
                "ecr_combined": summarize(sub, "ecr_combined"),
                "crosscheck": summarize(sub, "crosscheck"),
                "merged": summarize(sub, "merged_status"),
            }

    unresolved_rows = [
        {
            "cal_w1": r["cal_w1"], "cal_w2": r["cal_w2"], "invert": r["invert"],
            "sub_on_ct": r["sub_on_ct"], "alphabet": r["alphabet"], "mode": r["mode"],
            "period": r["period"], "covered_schedule_ids": r["covered_schedule_ids"],
            "ecr_cont_shards": r["ecr_cont_shards"],
            "crosscheck": r["crosscheck"],
        }
        for r in all_rows if r["merged_status"] == "UNKNOWN"
    ]

    out = {
        "counts": {
            "total_canonical_settings": 512,
            "total_full_schedules": 768,
            "ecr_checkpoints_loaded": ckpt_loaded,
            "crosscheck_entries_loaded": cc_loaded,
            "overlap_both_certified": overlap_both_certified,
            "disagreements": len(disagreements),
            "newly_certified_by_crosscheck": newly_certified_by_crosscheck,
        },
        "overall": {
            "ecr_initial": summarize(all_rows, "ecr_initial"),
            "ecr_combined_with_continuation": summarize(all_rows, "ecr_combined"),
            "merged_final": summarize(all_rows, "merged_status"),
        },
        "by_width_and_invert": by_width_inv,
        "disagreement_list": disagreements,
        "remaining_unresolved_count_canonical": len(unresolved_rows),
        "remaining_unresolved_count_full768": sum(len(r["covered_schedule_ids"]) for r in unresolved_rows),
        "remaining_unresolved": unresolved_rows,
    }

    out_path = BASE_DIR / "merged_512_crosscheck.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== READ-ONLY MERGE SUMMARY (512 CANONICAL / 768 FULL SCHEDULES) ===")
    print(f"  Overlap both certified: {overlap_both_certified} | Disagreements: {len(disagreements)}")
    print(f"  Newly certified by crosscheck (was UNKNOWN in ECR+cont): {newly_certified_by_crosscheck} canonical")
    print(f"  ECR initial:            {out['overall']['ecr_initial']}")
    print(f"  ECR + continuation:     {out['overall']['ecr_combined_with_continuation']}")
    print(f"  MERGED FINAL:           {out['overall']['merged_final']}")
    print("\n  Breakdown by width x invert (canonical /64 -> full /96):")
    for lbl, d in by_width_inv.items():
        ec = d["ecr_combined"]["canonical_512"]
        mg = d["merged"]["canonical_512"]
        mgf = d["merged"]["full_768"]
        print(f"    {lbl:12s}: ECR+cont UNSAT={ec['UNSAT']:2d} UNK={ec['UNKNOWN']:2d}  -->  MERGED UNSAT={mg['UNSAT']:2d}/64 ({mgf['UNSAT']:2d}/96) UNK={mg['UNKNOWN']:2d}/64 ({mgf['UNKNOWN']:2d}/96)")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
