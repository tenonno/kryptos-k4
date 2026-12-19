"""
Resume ONLY P=11 (62/90 -> 90/90) using the verified existing fast_inv1_p7_12.exe
on <= 2 threads with an 1100s (~18.3 min) ceiling.
Preserves all prior frozen/result artifacts untouched; writes distinct outputs:
  - p11_resume_results.json
  - final_union_512_after_p11.json
Does NOT rerun P=7..10 and does NOT launch P=12 (explicitly recorded as untested/UNKNOWN).
"""

from __future__ import annotations

import glob
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ECR_DIR = BASE_DIR.parent / "exact_calibration_routes"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR.parents[1]))

from k4.data import K4_CIPHERTEXT  # noqa: E402
from run_crosscheck import (  # noqa: E402
    ALPHABETS,
    STD_ALPHABET,
    build_double_col_route,
    decrypt_ref,
    encrypt_ref,
    verify_witness_independently,
)

FAST_EXE = BASE_DIR / "fast_inv1_p7_12.exe"
CKPT_P11 = BASE_DIR / "p7_12_checkpoints" / "p11.jsonl"
CRIB_POS = list(range(21, 34)) + list(range(63, 74))
K4_CRIB_PT = "EASTNORTHEASTBERLINCLOCK"
STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
WIDTH_PAIRS = [(7, 8), (8, 9), (9, 10), (10, 11)]


def col_cal_schedule_id(w_idx: int, use_kry: int, mode: int, period: int, sub_on_ct: int, invert: int) -> int:
    return ((((w_idx * 2 + use_kry) * 3 + mode) * 8 + (period - 5)) * 2 + sub_on_ct) * 2 + invert


def norm_ecr_status(s: str) -> str:
    if s == "exact_zero":
        return "UNSAT"
    if s == "witness_found":
        return "SAT"
    return "UNKNOWN"


def setting_meta(idx: int) -> dict:
    use_kry = bool((idx >> 2) & 1)
    mode = (idx >> 1) & 1
    sub_on_ct = bool(idx & 1)
    return {
        "idx": idx,
        "w1": 10,
        "w2": 11,
        "invert": True,
        "alphabet": "KRYPTOS" if use_kry else "STD",
        "mode": mode,
        "mode_name": "Vig" if mode == 0 else "Beau",
        "sub_on_ct": sub_on_ct,
        "period": 11,
    }


def main():
    assert FAST_EXE.exists(), f"Missing verified exe: {FAST_EXE}"
    assert CKPT_P11.exists(), f"Missing p11 checkpoint: {CKPT_P11}"

    pre_lines = [l for l in CKPT_P11.read_text(encoding="utf-8").splitlines() if l.strip()]
    pre_shards = sorted({json.loads(l)["shard"] for l in pre_lines})
    print(f"Pre-resume p11.jsonl: {len(pre_lines)} lines, {len(pre_shards)} unique shards", flush=True)

    ct_csv = ",".join(str(STD_IDX[ch]) for ch in K4_CIPHERTEXT)
    pt_csv = ",".join(str(STD_IDX[ch]) for ch in K4_CRIB_PT)

    t0 = time.time()
    cmd = [str(FAST_EXE), "run", "11", "2", "1100.0", str(CKPT_P11), ct_csv, pt_csv, "0"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    run_info = json.loads(res.stdout.strip())
    elapsed_sec = round(time.time() - t0, 2)
    print(f"Resume run finished in {elapsed_sec}s: {run_info}", flush=True)

    # Independently parse and audit shard IDs 0..89 exactly once
    raw_lines = [l for l in CKPT_P11.read_text(encoding="utf-8").splitlines() if l.strip()]
    shard_counts = Counter()
    shards_by_id = {}
    for line in raw_lines:
        obj = json.loads(line)
        sid = obj["shard"]
        shard_counts[sid] += 1
        if sid not in shards_by_id:
            shards_by_id[sid] = obj

    dup_shards = [sid for sid, cnt in shard_counts.items() if cnt > 1]
    missing_shards = [sid for sid in range(90) if sid not in shards_by_id]
    exact_0_to_89_once = (len(dup_shards) == 0 and len(missing_shards) == 0 and len(shards_by_id) == 90)

    settings_out = []
    for idx in range(8):
        meta = setting_meta(idx)
        tot_nodes = sum(shards_by_id[s]["nodes"][idx] for s in sorted(shards_by_id))
        tot_pruned0 = sum(shards_by_id[s]["pruned0"][idx] for s in sorted(shards_by_id))
        wits = [shards_by_id[s]["witnesses"][idx] for s in sorted(shards_by_id) if shards_by_id[s]["witnesses"][idx] is not None]
        if wits:
            w = wits[0]
            alph = ALPHABETS[meta["alphabet"]]
            ver = verify_witness_independently(
                K4_CIPHERTEXT, CRIB_POS, K4_CRIB_PT,
                10, 11, alph, meta["mode"], meta["sub_on_ct"], True, w
            )
            key_str = "".join(alph[v] for v in w["key_nums"])
            f_rec = build_double_col_route(97, 10, 11, w["order_a"], w["order_b"], True)
            pt_rec = decrypt_ref(K4_CIPHERTEXT, f_rec, alph, meta["mode"], key_str, meta["sub_on_ct"])
            ct_reenc = encrypt_ref(pt_rec, f_rec, alph, meta["mode"], key_str, meta["sub_on_ct"])
            w_rec = {
                **w,
                "key_str": key_str,
                "crib_24_verified": ver,
                "reenc_97_exact": (ct_reenc == K4_CIPHERTEXT),
            }
            status = "SAT"
        elif exact_0_to_89_once:
            w_rec = None
            status = "UNSAT"
        else:
            w_rec = None
            status = "UNKNOWN"

        settings_out.append({
            **meta,
            "status": status,
            "unique_shards": len(shards_by_id),
            "total_shards": 90,
            "nodes": tot_nodes,
            "pruned_zero_node": tot_pruned0,
            "witness": w_rec,
        })

    p11_payload = {
        "meta": {
            "exe_used": str(FAST_EXE),
            "threads": 2,
            "ceiling_sec": 1100.0,
            "resume_elapsed_sec": elapsed_sec,
            "pre_resume_unique_shards": len(pre_shards),
            "post_resume_raw_lines": len(raw_lines),
            "post_resume_unique_shards": len(shards_by_id),
            "duplicate_shard_ids": dup_shards,
            "missing_shard_ids": missing_shards,
            "exact_0_to_89_once": exact_0_to_89_once,
            "timed_out": run_info["timed_out"],
            "p12_policy": "NOT_LAUNCHED_UNTESTED_UNKNOWN",
        },
        "settings": settings_out,
    }
    p11_out_path = BASE_DIR / "p11_resume_results.json"
    p11_out_path.write_text(json.dumps(p11_payload, indent=2), encoding="utf-8")
    print(
        f"P=11 audit: unique_shards={len(shards_by_id)}/90, dups={len(dup_shards)}, missing={len(missing_shards)}, "
        f"exact_0_to_89_once={exact_0_to_89_once} -> "
        f"SAT={sum(1 for x in settings_out if x['status']=='SAT')} "
        f"UNSAT={sum(1 for x in settings_out if x['status']=='UNSAT')} "
        f"UNKNOWN={sum(1 for x in settings_out if x['status']=='UNKNOWN')}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Read-only final union into DISTINCT file final_union_512_after_p11.json
    # ------------------------------------------------------------------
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
                                "ecr_status": "UNKNOWN",
                                "cc_status": "UNKNOWN",
                                "cc_shards": None,
                                "merged_status": "UNKNOWN",
                                "disagreement": False,
                            }

    # Load ECR read-only (results.json + resolve_9_10_results.json + checkpoints/*.jsonl)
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
            if st in ("SAT", "UNSAT"):
                grid[key]["ecr_status"] = st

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
            grid[key]["ecr_status"] = "SAT"
        elif len(seen) == expected_shards and all(v == "exact_zero" for v in seen.values()):
            grid[key]["ecr_status"] = "UNSAT"

    # Load our prior expansion_results.json (256 inv=0 + W1011_T2)
    exp = json.loads((BASE_DIR / "expansion_results.json").read_text(encoding="utf-8"))
    for row in exp["part_b_k4_inv0_256"]["results"]:
        mname = "Vig" if row["mode"] == 0 else "Beau"
        key = (row["w1"], row["w2"], False, row["sub_on_ct"], row["alphabet"], mname, row["period"])
        grid[key]["cc_status"] = row["status"]

    # Load our prior p7_12_results.json (P=7..10 certified, P=12 untested)
    p712 = json.loads((BASE_DIR / "p7_12_results.json").read_text(encoding="utf-8"))
    for ps in p712["periods"]:
        if ps["period"] == 11:
            continue  # superseded by resumed p11_resume_results.json
        for s in ps["settings"]:
            key = (10, 11, True, s["sub_on_ct"], s["alphabet"], s["mode_name"], s["period"])
            grid[key]["cc_status"] = s["status"]
            grid[key]["cc_shards"] = f"{s['shards_completed']}/{s['total_shards']}"

    # Apply resumed P=11 results
    for s in settings_out:
        key = (10, 11, True, s["sub_on_ct"], s["alphabet"], s["mode_name"], 11)
        grid[key]["cc_status"] = s["status"]
        grid[key]["cc_shards"] = f"{s['unique_shards']}/90"

    # Merge
    disagreements = []
    overlap = 0
    for entry in grid.values():
        e_st = entry["ecr_status"]
        c_st = entry["cc_status"]
        if e_st in ("SAT", "UNSAT") and c_st in ("SAT", "UNSAT"):
            overlap += 1
            if e_st != c_st:
                entry["disagreement"] = True
                entry["merged_status"] = "DISAGREEMENT"
                disagreements.append(entry)
                continue
        if e_st == "SAT" or c_st == "SAT":
            entry["merged_status"] = "SAT"
        elif e_st == "UNSAT" or c_st == "UNSAT":
            entry["merged_status"] = "UNSAT"
        else:
            entry["merged_status"] = "UNKNOWN"

    all_rows = list(grid.values())
    c_canon = Counter(r["merged_status"] for r in all_rows)
    c_full = Counter()
    for r in all_rows:
        c_full[r["merged_status"]] += len(r["covered_schedule_ids"])

    unresolved = [
        {
            "cal_w1": r["cal_w1"], "cal_w2": r["cal_w2"], "invert": r["invert"],
            "sub_on_ct": r["sub_on_ct"], "alphabet": r["alphabet"], "mode": r["mode"],
            "period": r["period"], "covered_schedule_ids": r["covered_schedule_ids"],
            "cc_shards": r["cc_shards"],
        }
        for r in all_rows if r["merged_status"] == "UNKNOWN"
    ]

    union_payload = {
        "counts": {
            "total_canonical": 512,
            "total_full_768": 768,
            "ecr_ckpt_files_read": len(ckpt_files),
            "overlap_certified": overlap,
            "disagreements": len(disagreements),
        },
        "merged_final": {
            "canonical": {"SAT": c_canon["SAT"], "UNSAT": c_canon["UNSAT"], "UNKNOWN": c_canon["UNKNOWN"]},
            "full": {"SAT": c_full["SAT"], "UNSAT": c_full["UNSAT"], "UNKNOWN": c_full["UNKNOWN"]},
        },
        "remaining_unresolved_canonical": len(unresolved),
        "remaining_unresolved_full768": sum(len(r["covered_schedule_ids"]) for r in unresolved),
        "remaining_unresolved": unresolved,
    }
    union_out = BASE_DIR / "final_union_512_after_p11.json"
    union_out.write_text(json.dumps(union_payload, indent=2), encoding="utf-8")
    print(
        f"FINAL UNION AFTER P=11: canonical SAT={c_canon['SAT']} UNSAT={c_canon['UNSAT']}/512 UNKNOWN={c_canon['UNKNOWN']} | "
        f"full SAT={c_full['SAT']} UNSAT={c_full['UNSAT']}/768 UNKNOWN={c_full['UNKNOWN']} | "
        f"overlap={overlap} disagreements={len(disagreements)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
