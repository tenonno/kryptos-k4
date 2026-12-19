"""Frozen runner for Direct 3x3 Linear & Affine Invertible Hill over Z_26 with
arbitrary shared secret letter numbering pi: Sigma -> Z_26:
  1. Verifies frozen SHA-256 hashes in `protocol_frozen.json`.
  2. Exhausts ALL 168 GL_3(F_2) x 8 affine shifts (1,344 classes/offset) on
     Real K4 for all 3 offsets align in {0, 1, 2} (linear & affine), with
     independent verification of every single class.
  3. Direct leave-one-block-out & EAST1/EAST2 parity ablation on Real K4.
  4. 20 matched K4 ciphertext-composition shuffles x 3 offsets = 60 exhaustive
     1,344-class parity scans for baseline calibration.
  5. Saves per-setting JSON checkpoints under `results/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

TRIPLES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRIPLES_DIR))
RESULTS_DIR = TRIPLES_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from hill3_parity_and_crt import (
    A2I,
    K4_CRIBS,
    K4_CT,
    exhaust_gl3_f2_affine,
    extract_3x3_decryption_equations,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_shuffle_task(args: tuple[int, str]) -> dict[str, Any]:
    sh_idx, sh_ct = args
    ct_nums = [A2I[ch] for ch in sh_ct]
    cribs_nums = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]
    out = {"shuffle_idx": sh_idx, "by_align": {}}
    for align in (0, 1, 2):
        r_aff = exhaust_gl3_f2_affine(ct_nums, cribs_nums, align, affine=True, verify=True, store_surviving=False)
        r_lin = exhaust_gl3_f2_affine(ct_nums, cribs_nums, align, affine=False, verify=True, store_surviving=False)
        out["by_align"][str(align)] = {
            "affine_sat": r_aff["n_sat_mod2"],
            "affine_unsat_linear": r_aff["n_unsat_linear"],
            "affine_unsat_balance": r_aff["n_unsat_balance"],
            "affine_total_balanced": r_aff["total_balanced_assignments_summed"],
            "linear_sat": r_lin["n_sat_mod2"],
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    proto = json.loads((TRIPLES_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    assert sha256_file(TRIPLES_DIR / "hill3_parity_and_crt.py") == proto["artifacts_sha256"]["hill3_parity_and_crt.py"]
    assert sha256_file(RESULTS_DIR / "oracle_3x3_verification.json") == proto["artifacts_sha256"]["oracle_3x3_verification.json"]

    ct_k4 = [A2I[ch] for ch in K4_CT]
    cribs_full = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]

    # 1. Real K4 exhaustive GL_3(F_2) x F_2^3 (all 3 offsets, linear & affine)
    k4_results: dict[str, Any] = {}
    for align in (0, 1, 2):
        for affine in (False, True):
            key = f"k4_3x3_{'affine' if affine else 'linear'}_align{align}"
            t1 = time.perf_counter()
            res = exhaust_gl3_f2_affine(ct_k4, cribs_full, align, affine=affine, verify=True, store_surviving=True)
            res["elapsed_sec"] = round(time.perf_counter() - t1, 3)
            k4_results[key] = res
            (RESULTS_DIR / f"{key}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(
                f"REAL K4 {key:25s}: SAT={res['n_sat_mod2']:4d}/{res['n_classes_tested']} "
                f"(lin_unsat={res['n_unsat_linear']:4d}, bal_unsat={res['n_unsat_balance']:4d}, "
                f"tot_bal={res['total_balanced_assignments_summed']}) [{res['elapsed_sec']}s]",
                flush=True,
            )

    # 2. Direct Leave-One-Block-Out & EAST1/EAST2 Parity Ablation on Real K4
    named_subsets = {
        "full_24": cribs_full,
        "leave_out_EAST1_21_24": [(p, c) for p, c in cribs_full if not (21 <= p <= 24)],
        "leave_out_EAST2_30_33": [(p, c) for p, c in cribs_full if not (30 <= p <= 33)],
        "leave_out_BOTH_EAST": [(p, c) for p, c in cribs_full if not (21 <= p <= 24 or 30 <= p <= 33)],
        "leave_out_NORTH_25_29": [(p, c) for p, c in cribs_full if not (25 <= p <= 29)],
        "leave_out_BC_63_73": [(p, c) for p, c in cribs_full if not (63 <= p <= 73)],
        "leave_out_ENE_21_33": [(p, c) for p, c in cribs_full if not (21 <= p <= 33)],
    }
    ablation_out: dict[str, Any] = {"named_ablations": {}, "leave_one_3letter_block_out": {}}
    for align in (0, 1, 2):
        ablation_out["named_ablations"][str(align)] = {}
        for name, sub_cribs in named_subsets.items():
            ra = exhaust_gl3_f2_affine(ct_k4, sub_cribs, align, affine=True, verify=True, store_surviving=False)
            rl = exhaust_gl3_f2_affine(ct_k4, sub_cribs, align, affine=False, verify=True, store_surviving=False)
            ablation_out["named_ablations"][str(align)][name] = {
                "n_cribs": len(sub_cribs),
                "affine_sat": ra["n_sat_mod2"],
                "affine_unsat_linear": ra["n_unsat_linear"],
                "affine_unsat_balance": ra["n_unsat_balance"],
                "affine_tot_bal": ra["total_balanced_assignments_summed"],
                "linear_sat": rl["n_sat_mod2"],
            }

        # Leave-one-3-letter-block-out
        eqs_all = extract_3x3_decryption_equations(ct_k4, cribs_full, align)
        blocks = sorted(set(e["block_idx"] for e in eqs_all))
        blk_rows = []
        for blk in blocks:
            i0 = align + 3 * blk
            blk_pos = {i0, i0 + 1, i0 + 2}
            dropped_pos = sorted(p for p, _ in cribs_full if p in blk_pos)
            dropped_str = "".join(ch for p, ch in K4_CRIBS if p in blk_pos)
            sub_cribs = [(p, c) for p, c in cribs_full if p not in blk_pos]
            ra = exhaust_gl3_f2_affine(ct_k4, sub_cribs, align, affine=True, verify=True, store_surviving=False)
            rl = exhaust_gl3_f2_affine(ct_k4, sub_cribs, align, affine=False, verify=True, store_surviving=False)
            blk_rows.append({
                "block_idx": blk,
                "block_range": [i0, i0 + 2],
                "dropped_crib_positions": dropped_pos,
                "dropped_crib_chars": dropped_str,
                "remaining_cribs": len(sub_cribs),
                "affine_sat": ra["n_sat_mod2"],
                "linear_sat": rl["n_sat_mod2"],
            })
        ablation_out["leave_one_3letter_block_out"][str(align)] = blk_rows
    (RESULTS_DIR / "k4_3x3_parity_ablation.json").write_text(json.dumps(ablation_out, indent=2), encoding="utf-8")
    print("Leave-one-block-out & EAST1/EAST2 parity ablation complete.", flush=True)

    # 3. 20 Matched K4 Ciphertext-Composition Shuffles on max_workers=2
    rng = np.random.default_rng(int(proto["matched_controls_shuffles"]["seed"]))
    n_shuf = int(proto["matched_controls_shuffles"]["n_shuffles"])
    sh_tasks = []
    for i in range(n_shuf):
        chars = list(K4_CT)
        rng.shuffle(chars)
        sh_tasks.append((i, "".join(chars)))

    shuf_results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_run_shuffle_task, t) for t in sh_tasks]
        for fut in as_completed(futs):
            shuf_results.append(fut.result())
    shuf_results.sort(key=lambda x: x["shuffle_idx"])

    shuf_summary: dict[str, Any] = {}
    for align in (0, 1, 2):
        aff_sats = [r["by_align"][str(align)]["affine_sat"] for r in shuf_results]
        lin_sats = [r["by_align"][str(align)]["linear_sat"] for r in shuf_results]
        shuf_summary[str(align)] = {
            "n_shuffles": n_shuf,
            "affine_sat_min": int(min(aff_sats)),
            "affine_sat_median": float(np.median(aff_sats)),
            "affine_sat_mean": round(float(np.mean(aff_sats)), 2),
            "affine_sat_max": int(max(aff_sats)),
            "affine_zero_sat_count": sum(1 for x in aff_sats if x == 0),
            "linear_sat_median": float(np.median(lin_sats)),
            "linear_zero_sat_count": sum(1 for x in lin_sats if x == 0),
            "k4_affine_sat": k4_results[f"k4_3x3_affine_align{align}"]["n_sat_mod2"],
            "k4_linear_sat": k4_results[f"k4_3x3_linear_align{align}"]["n_sat_mod2"],
        }

    total_sec = round(time.perf_counter() - t0, 2)
    full_out = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": total_sec,
        "k4_summary": {
            k: {
                "n_classes_tested": v["n_classes_tested"],
                "n_sat_mod2": v["n_sat_mod2"],
                "n_unsat_linear": v["n_unsat_linear"],
                "n_unsat_balance": v["n_unsat_balance"],
                "total_balanced_assignments_summed": v["total_balanced_assignments_summed"],
                "shortest_unsat_cert": v["shortest_unsat_cert"],
            }
            for k, v in k4_results.items()
        },
        "ablation_summary": ablation_out,
        "matched_shuffles_summary": shuf_summary,
        "matched_shuffles_detail": shuf_results,
    }
    (RESULTS_DIR / "k4_3x3_parity_and_controls_summary.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"DONE in {total_sec}s!")
    print("SHUFFLES vs K4:", json.dumps(shuf_summary, indent=2))


if __name__ == "__main__":
    main()
