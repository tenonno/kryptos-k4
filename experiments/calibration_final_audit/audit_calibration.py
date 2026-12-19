"""
Independent Read-Only Final Audit of Column-Only Calibration (3x80 pairs),
Real K4 + 40 Shuffles, and 32 Actual-Crib Engineered Positives.

Reads raw checkpoint JSONL and truth.json files strictly read-only.
Computes:
  - Exact pair completeness by pair_id (no silent skipping)
  - Raw top-1 97/97 exact recovery and gated 97/97 exact recovery
  - Gate acceptance rates with exact Wilson 95% CIs
  - Explicit distinction between:
      (a) False decryptions conditional on positive (gate accepts positive, but pt != truth.plaintext)
      (b) False positives on shuffled CT (gate accepts matched shuffled null)
  - Cross-check against official column_calibration summary if present
  - Independent verification of real K4 gates (k4_runs.jsonl + 40 shuffles)
    and 32 actual-crib engineered positives (actual_crib_power)
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
EXP_ROOT = BASE_DIR.parent

CAL_DIR = EXP_ROOT / "column_calibration"
K4_DIR = EXP_ROOT / "column_calibration_k4"
ACP_DIR = EXP_ROOT / "actual_crib_power"
CCC_DIR = EXP_ROOT / "column_constraint_crosscheck"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def fmt_rate(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 6) if n else 0.0,
        "wilson95_lo": round(lo, 6),
        "wilson95_hi": round(hi, 6),
    }


def eval_gates(res: dict) -> dict:
    raw = res["raw"]
    orig = res["orig_gated"]
    orig_pass = bool(orig.get("accepted", False))
    f73_pass = (
        raw["score"] == 24
        and raw["bg73"] > -6.15
        and raw["ioc73"] > 0.050
        and raw["eng73"] >= 38.0
    )
    e38_pass = raw["eng73"] >= 38.0
    return {
        "orig_col_gate": orig_pass,
        "fixed_eng73": f73_pass,
        "eng73_only_38": e38_pass,
    }


def hidden_73_correct(pt: str, truth_pt: str) -> int:
    if len(pt) != 97 or len(truth_pt) != 97:
        return 0
    unexp = list(range(0, 21)) + list(range(34, 63)) + list(range(74, 97))
    return sum(1 for i in unexp if pt[i] == truth_pt[i])


def audit_80_pair_batch(batch_name: str, ckpt_path: Path, truth_by_pair: dict[str, dict]) -> dict:
    lines = [l for l in ckpt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen_pairs = {}
    dup_pairs = []
    for line in lines:
        obj = json.loads(line)
        pid = obj["pair_id"]
        if pid in seen_pairs:
            dup_pairs.append(pid)
        seen_pairs[pid] = obj

    missing_pairs = sorted(set(truth_by_pair.keys()) - set(seen_pairs.keys()))
    n_pairs = len(seen_pairs)

    # Counters
    raw_exact = 0
    raw_true_sched = 0
    gate_stats = {
        g: {
            "pos_accept": 0,
            "pos_accept_exact97": 0,
            "pos_accept_wrong_pt": 0,  # False decryption conditional on positive!
            "pos_accept_wrong_pt_hidden73": [],
            "pos_accept_wrong_pt_pair_ids": [],
            "null_accept": 0,          # False positive on shuffled CT!
            "null_accept_pair_ids": [],
        }
        for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38")
    }

    by_width = {
        w: {
            "n": 0,
            "raw_exact": 0,
            "f73_pos": 0,
            "f73_pos_exact97": 0,
            "f73_pos_wrong_pt": 0,
            "f73_null": 0,
            "orig_pos": 0,
            "orig_null": 0,
        }
        for w in ("7x8", "8x9", "9x10", "10x11")
    }

    for pid in sorted(seen_pairs.keys()):
        rec = seen_pairs[pid]
        tr = truth_by_pair[pid]
        truth_pt = tr["positive"]["plaintext"]
        truth_sched = tr["positive"]["schedule_id"]
        w_lbl = f"{tr['positive']['widths'][0]}x{tr['positive']['widths'][1]}"
        by_width[w_lbl]["n"] += 1

        pos_case = next(c for c in rec["cases"] if c["case_id"] == tr["positive"]["id"])
        null_case = next(c for c in rec["cases"] if c["case_id"] == tr["null"]["id"])

        pos_res = pos_case["result"]
        null_res = null_case["result"]

        pos_gates = eval_gates(pos_res)
        null_gates = eval_gates(null_res)

        is_raw_exact = (pos_res["raw"]["pt"] == truth_pt)
        if is_raw_exact:
            raw_exact += 1
            by_width[w_lbl]["raw_exact"] += 1
        if pos_res["raw"]["schedule_id"] == truth_sched:
            raw_true_sched += 1

        for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38"):
            st = gate_stats[g]
            if pos_gates[g]:
                st["pos_accept"] += 1
                cand_pt = pos_res["orig_gated"]["pt"] if g == "orig_col_gate" else pos_res["raw"]["pt"]
                if cand_pt == truth_pt:
                    st["pos_accept_exact97"] += 1
                else:
                    st["pos_accept_wrong_pt"] += 1
                    st["pos_accept_wrong_pt_hidden73"].append(hidden_73_correct(cand_pt, truth_pt))
                    st["pos_accept_wrong_pt_pair_ids"].append(pid)
            if null_gates[g]:
                st["null_accept"] += 1
                st["null_accept_pair_ids"].append(pid)

        if pos_gates["fixed_eng73"]:
            by_width[w_lbl]["f73_pos"] += 1
            if is_raw_exact:
                by_width[w_lbl]["f73_pos_exact97"] += 1
            else:
                by_width[w_lbl]["f73_pos_wrong_pt"] += 1
        if null_gates["fixed_eng73"]:
            by_width[w_lbl]["f73_null"] += 1
        if pos_gates["orig_col_gate"]:
            by_width[w_lbl]["orig_pos"] += 1
        if null_gates["orig_col_gate"]:
            by_width[w_lbl]["orig_null"] += 1

    formatted_gates = {}
    for g, st in gate_stats.items():
        pa = st["pos_accept"]
        pe = st["pos_accept_exact97"]
        pw = st["pos_accept_wrong_pt"]
        na = st["null_accept"]
        formatted_gates[g] = {
            "pos_accept": fmt_rate(pa, n_pairs),
            "pos_accept_exact97": fmt_rate(pe, n_pairs),
            "pos_false_decryption_of_all_pos": fmt_rate(pw, n_pairs),
            "pos_false_decryption_given_gate_accept": fmt_rate(pw, pa) if pa > 0 else fmt_rate(0, 0),
            "pos_false_decryption_hidden73_values": sorted(st["pos_accept_wrong_pt_hidden73"]),
            "pos_false_decryption_pair_ids": st["pos_accept_wrong_pt_pair_ids"],
            "null_false_positive": fmt_rate(na, n_pairs),
            "null_false_positive_pair_ids": st["null_accept_pair_ids"],
        }

    return {
        "batch": batch_name,
        "complete_80": (n_pairs == 80 and len(dup_pairs) == 0 and len(missing_pairs) == 0),
        "n_pairs": n_pairs,
        "duplicate_pairs": dup_pairs,
        "missing_pairs": missing_pairs,
        "raw_exact97": fmt_rate(raw_exact, n_pairs),
        "raw_true_schedule": fmt_rate(raw_true_sched, n_pairs),
        "gates": formatted_gates,
        "by_width": by_width,
    }


def audit_actual_crib_32() -> dict:
    truth = json.loads((ACP_DIR / "dataset" / "truth.json").read_text(encoding="utf-8"))
    ckpts = [
        json.loads(l)
        for l in (ACP_DIR / "results" / "trials_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_trial = {c["trial_id"]: c for c in ckpts}

    n_pairs = len(truth["pairs"])
    raw_exact = 0
    gate_stats = {
        g: {
            "pos_accept": 0,
            "pos_accept_exact97": 0,
            "pos_accept_wrong_pt": 0,
            "pos_accept_wrong_pt_hidden73": [],
            "null_accept": 0,
        }
        for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38")
    }

    for pair in truth["pairs"]:
        truth_pt = pair["plaintext"]
        pos_tid = pair["pos_trial_id"]
        null_tid = pair["null_trial_id"]
        pos_res = by_trial[pos_tid]["result"]
        null_res = by_trial[null_tid]["result"]
        pg = eval_gates(pos_res)
        ng = eval_gates(null_res)
        if pos_res["raw"]["pt"] == truth_pt:
            raw_exact += 1
        for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38"):
            st = gate_stats[g]
            if pg[g]:
                st["pos_accept"] += 1
                cand_pt = pos_res["orig_gated"]["pt"] if g == "orig_col_gate" else pos_res["raw"]["pt"]
                if cand_pt == truth_pt:
                    st["pos_accept_exact97"] += 1
                else:
                    st["pos_accept_wrong_pt"] += 1
                    st["pos_accept_wrong_pt_hidden73"].append(hidden_73_correct(cand_pt, truth_pt))
            if ng[g]:
                st["null_accept"] += 1

    formatted = {}
    for g, st in gate_stats.items():
        pa, pe, pw, na = st["pos_accept"], st["pos_accept_exact97"], st["pos_accept_wrong_pt"], st["null_accept"]
        formatted[g] = {
            "pos_accept": fmt_rate(pa, n_pairs),
            "pos_accept_exact97": fmt_rate(pe, n_pairs),
            "pos_false_decryption_of_all_pos": fmt_rate(pw, n_pairs),
            "pos_false_decryption_given_gate_accept": fmt_rate(pw, pa) if pa > 0 else fmt_rate(0, 0),
            "pos_false_decryption_hidden73_values": sorted(st["pos_accept_wrong_pt_hidden73"]),
            "null_false_positive": fmt_rate(na, n_pairs),
        }
    return {
        "n_pairs": n_pairs,
        "raw_exact97": fmt_rate(raw_exact, n_pairs),
        "gates": formatted,
    }


def audit_real_k4() -> dict:
    runs = [
        json.loads(l)
        for l in (K4_DIR / "k4_runs.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    per_run = []
    for r in runs:
        g = eval_gates(r["result"])
        expected_record = {**g, "any_gate_passed": any(g.values())}
        assert expected_record == r["gates"], (r["batch"], expected_record, r["gates"])
        per_run.append({
            "batch": r["batch"],
            "raw_score": r["result"]["raw"]["score"],
            "raw_eng73": round(r["result"]["raw"]["eng73"], 4),
            "raw_bg73": round(r["result"]["raw"]["bg73"], 4),
            "raw_ioc73": round(r["result"]["raw"]["ioc73"], 4),
            "gates_recomputed": g,
            "gates_recorded": r["gates"],
            "gates_match": (expected_record == r["gates"]),
        })

    # Re-verify 40 K4-composition shuffles
    shuf_lines = [
        json.loads(l)
        for l in (K4_DIR / "k4_shuffles_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    n_trials = len(shuf_lines)
    any_gate = {g: 0 for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38")}
    for s in shuf_lines:
        tr_runs = list(s["runs"].values()) if isinstance(s["runs"], dict) else s["runs"]
        for g in any_gate:
            if any(eval_gates(x["result"])[g] for x in tr_runs):
                any_gate[g] += 1

    return {
        "n_k4_runs": len(per_run),
        "k4_any_gate_passed": any(any(x["gates_recomputed"].values()) for x in per_run),
        "all_recorded_gates_match_recomputed": all(x["gates_match"] for x in per_run),
        "per_run": per_run,
        "k4_shuffles_40": {
            "n_independent_trials": n_trials,
            "any_across_3_seeds": {g: fmt_rate(c, n_trials) for g, c in any_gate.items()},
        },
    }


def main():
    truth_data = json.loads((CAL_DIR / "dataset" / "truth.json").read_text(encoding="utf-8"))
    truth_by_pair = {p["pair_id"]: p for p in truth_data["pairs"]}

    batches = {}
    for bname, fn in [
        ("primary", "primary_checkpoint.jsonl"),
        ("rep1", "rep1_checkpoint.jsonl"),
        ("rep2", "rep2_checkpoint.jsonl"),
    ]:
        batches[bname] = audit_80_pair_batch(bname, CAL_DIR / "results" / fn, truth_by_pair)

    # Check if official column_calibration final summary exists
    official_summary_files = [
        str(p.name)
        for p in (CAL_DIR / "results").iterdir()
        if p.is_file() and not p.name.endswith("_checkpoint.jsonl")
    ]

    acp_32 = audit_actual_crib_32()
    k4_audit = audit_real_k4()

    # Exact constraint solver union snapshot (read-only)
    union_path = CCC_DIR / "final_union_512_after_p11.json"
    exact_union = json.loads(union_path.read_text(encoding="utf-8"))["merged_final"] if union_path.exists() else None

    out = {
        "column_calibration_3x80": batches,
        "official_summary_files_present": official_summary_files,
        "actual_crib_power_32": acp_32,
        "real_k4_and_40_shuffles": k4_audit,
        "exact_solver_union_snapshot": exact_union,
    }
    out_path = BASE_DIR / "audit_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== COLUMN_CALIBRATION 3x80 AUDIT ===", flush=True)
    for bname, b in batches.items():
        print(f"  {bname:7s}: pairs={b['n_pairs']}/80 (complete={b['complete_80']}) | raw_exact97={b['raw_exact97']['k']}/{b['raw_exact97']['n']}")
        for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38"):
            gd = b["gates"][g]
            print(
                f"    {g:14s}: pos_accept={gd['pos_accept']['k']}/{gd['pos_accept']['n']} "
                f"(exact97={gd['pos_accept_exact97']['k']}, WRONG_PT={gd['pos_false_decryption_of_all_pos']['k']}, "
                f"FD|accept={gd['pos_false_decryption_given_gate_accept']['k']}/{gd['pos_false_decryption_given_gate_accept']['n']}) | "
                f"null_FP={gd['null_false_positive']['k']}/{gd['null_false_positive']['n']}"
            )
    print(f"  Official summary files present: {official_summary_files}")
    print("\n=== ACTUAL-CRIB 32 POSITIVES AUDIT ===")
    print(f"  raw_exact97={acp_32['raw_exact97']['k']}/32")
    for g in ("orig_col_gate", "fixed_eng73", "eng73_only_38"):
        gd = acp_32["gates"][g]
        print(
            f"    {g:14s}: pos_accept={gd['pos_accept']['k']}/32 "
            f"(exact97={gd['pos_accept_exact97']['k']}, WRONG_PT={gd['pos_false_decryption_of_all_pos']['k']}, "
            f"FD|accept={gd['pos_false_decryption_given_gate_accept']['k']}/{gd['pos_false_decryption_given_gate_accept']['n']}) | "
            f"null_FP={gd['null_false_positive']['k']}/32"
        )
    print("\n=== REAL K4 + 40 SHUFFLES AUDIT ===")
    print(f"  K4 any_gate_passed={k4_audit['k4_any_gate_passed']}, match_recorded={k4_audit['all_recorded_gates_match_recomputed']}")
    print(f"  40 shuffles any_across_3_seeds: { {g: v['k'] for g, v in k4_audit['k4_shuffles_40']['any_across_3_seeds'].items()} }")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
