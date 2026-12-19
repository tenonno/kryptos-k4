#!/usr/bin/env python3
"""Stage 1 (route_resolution): Freeze protocol and independently cross-check all 25
unresolved K4 models + 5 predeclared comparison rows using Tempered-AIS vs Spatial SMC.

For each of the 30 K4 models:
  - Estimates BOTH BC-clamped `log2 P(C, BC)` and joint `log2 P(C, BC, ENE)`
  - Computes conditional ratio `log2 P(ENE | C, BC)` with propagated error
    sqrt(MCSE_BC^2 + MCSE_joint^2)
  - Runs TWO independently structured estimators with independent seeds:
      1. Tempered-AIS Chain-Bridge (`Np=512, K=32, R=6`)
      2. High-budget Spatial SMC (`Np=2048, R=6`)
  - Reports unbiased probability-space estimate vs log-space mean (log-bias),
    linear rel_se_z, min_ESS, max_weight_share, cross-estimator discrepancy,
    and rank stability with confidence.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from ais_estimator import ais_estimate_log2_z
from exact_ve import build_two_text_factor_graph
from experiments.carter_rk_routes.routes import build_route_catalog
from markov_marginal import Order1MarkovModel
from rk_core import BC_PT, BC_START, ENE_PT, ENE_START, K4_CIPHERTEXT, load_split_texts, text_to_std
from smc_estimator import smc_estimate_log2_z
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
RES_DIR = Path(__file__).resolve().parent
SPARSE_DIR = RES_DIR.parent / "sparse_routes"


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    m1 = Order1MarkovModel(26, 0.5, 1.0, 96).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)

    gc = json.loads((SPARSE_DIR / "graph_complexity.json").read_text(encoding="utf-8"))
    width_by_label = {r["label"]: r["bc_clamped"]["induced_width_ub"] for r in gc["routes"]}
    cat = build_route_catalog()
    wide_maps = [
        m for m in cat["unique_maps"]
        if m["order"] == "trans_then_rk" and width_by_label[m["label"]] > 2
    ]
    map_by_label = {m["label"]: m for m in wide_maps}

    k4 = text_to_std(K4_CIPHERTEXT)
    bc_cl = {BC_START + i: int(v) for i, v in enumerate(text_to_std(BC_PT))}
    ene_cl = {ENE_START + i: int(v) for i, v in enumerate(text_to_std(ENE_PT))}
    both_cl = {**bc_cl, **ene_cl}

    # Deterministically recover exact 25 unresolved + top-5 comparison rows from prior sparse_routes
    s2 = json.loads((SPARSE_DIR / "stage2_wide_smc_results.json").read_text(encoding="utf-8"))
    comp_keys = [(r["route_label"], r["variant"]) for r in s2["k4_wide_288"]["top5_models"]]

    unres_keys: list[tuple[str, str]] = []
    for mi, m_info in enumerate(wide_maps):
        for vi, (a, mo) in enumerate(IDENTITY_MODELS):
            cb, ub, pb = build_two_text_factor_graph(k4, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, r_tabs[(a, mo)], bc_cl)
            est = smc_estimate_log2_z(cb, ub, pb, n_particles=1024, n_repeats=6, seed=700000 + (mi * 8 + vi) * 13)
            if not est["resolved"]:
                unres_keys.append((m_info["label"], f"{a}/{mo}"))
    assert len(unres_keys) == 25, f"Expected 25 unresolved, got {len(unres_keys)}"

    # Freeze protocol_frozen.json strictly BEFORE running the new AIS / high-budget SMC scores
    spec_sha = hashlib.sha256((RES_DIR / "SPEC.md").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    target_list = (
        [{"group": "comparison_top5", "route_label": rl, "variant": v, "width_ub": width_by_label[rl]} for rl, v in comp_keys]
        + [{"group": "unresolved_25", "route_label": rl, "variant": v, "width_ub": width_by_label[rl]} for rl, v in unres_keys]
    )
    proto = {
        "frozen_at_jst": datetime.now(JST).isoformat(),
        "spec_sha256": spec_sha,
        "compute_caps": {
            "ais": {"n_particles": 512, "n_betas": 32, "n_sweeps": 1, "n_repeats": 6},
            "smc": {"n_particles": 2048, "n_repeats": 6},
            "resolution_rule": {"mcse_max_bits": 1.0, "ess_min_req": 25.0, "max_weight_share": 0.50},
        },
        "stage1_targets_30": target_list,
        "hard4_maps": [
            "k3_plain_window/first97/fwd|trans_then_rk|fwd",
            "k3_plain_window/first97/fwd|trans_then_rk|rev",
            "k3_plain_window/last97/fwd|trans_then_rk|fwd",
            "k3_plain_window/last97/fwd|trans_then_rk|rev",
        ],
    }
    (RES_DIR / "protocol_frozen.json").write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Froze protocol_frozen.json with {len(target_list)} Stage-1 targets.")

    # Resumable JSONL checkpoint for the 30 targets
    ckpt_path = RES_DIR / "stage1_resolve_30_ckpt.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["row_id"]] = r

    rows: list[dict[str, Any]] = []
    with ckpt_path.open("a", encoding="utf-8") as fh:
        for idx, tinfo in enumerate(target_list):
            rl = tinfo["route_label"]
            var = tinfo["variant"]
            row_id = f"{tinfo['group']}:{idx:02d}:{rl}:{var}"
            if row_id in done:
                rows.append(done[row_id])
                continue

            m_info = map_by_label[rl]
            alpha, mode = var.split("/")
            R = r_tabs[(alpha, mode)]
            seed_ais_bc = 2026120800 + idx * 31
            seed_ais_jt = 2026120900 + idx * 31
            seed_smc_bc = 2026121000 + idx * 31
            seed_smc_jt = 2026121100 + idx * 31

            ais_bc = ais_estimate_log2_z(
                k4, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl,
                n_particles=512, n_betas=32, n_sweeps=1, n_repeats=6, seed=seed_ais_bc,
            )
            ais_jt = ais_estimate_log2_z(
                k4, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, both_cl,
                n_particles=512, n_betas=32, n_sweeps=1, n_repeats=6, seed=seed_ais_jt,
            )
            ais_ene_cond = ais_jt["log2_z_unbiased"] - ais_bc["log2_z_unbiased"]
            ais_ene_se = math.sqrt(ais_bc["mcse_log2_bits"] ** 2 + ais_jt["mcse_log2_bits"] ** 2)

            cb, ub, pb = build_two_text_factor_graph(k4, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
            cj, uj, pj = build_two_text_factor_graph(k4, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, both_cl)
            smc_bc = smc_estimate_log2_z(cb, ub, pb, n_particles=2048, n_repeats=6, seed=seed_smc_bc, mcse_max_bits=1.0, ess_min_req=25.0)
            smc_jt = smc_estimate_log2_z(cj, uj, pj, n_particles=2048, n_repeats=6, seed=seed_smc_jt, mcse_max_bits=1.0, ess_min_req=25.0)
            smc_ene_cond = smc_jt["log2_z_unbiased"] - smc_bc["log2_z_unbiased"]
            smc_ene_se = math.sqrt(smc_bc["mcse_bits"] ** 2 + smc_jt["mcse_bits"] ** 2)

            diff_bc = ais_bc["log2_z_unbiased"] - smc_bc["log2_z_unbiased"]
            diff_ene = ais_ene_cond - smc_ene_cond

            rec = {
                "row_id": row_id,
                **tinfo,
                "seeds": {"ais_bc": seed_ais_bc, "ais_jt": seed_ais_jt, "smc_bc": seed_smc_bc, "smc_jt": seed_smc_jt},
                "ais_bc": ais_bc,
                "ais_jt": ais_jt,
                "ais_ene_given_c_bc": round(ais_ene_cond, 5),
                "ais_ene_prop_se": round(ais_ene_se, 5),
                "smc_bc": smc_bc,
                "smc_jt": smc_jt,
                "smc_ene_given_c_bc": round(smc_ene_cond, 5),
                "smc_ene_prop_se": round(smc_ene_se, 5),
                "ais_minus_smc_bc": round(diff_bc, 5),
                "ais_minus_smc_ene": round(diff_ene, 5),
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[row_id] = rec
            rows.append(rec)

    # Summary & rank stability
    unres_rows = [r for r in rows if r["group"] == "unresolved_25"]
    comp_rows = [r for r in rows if r["group"] == "comparison_top5"]
    n_ais_res_unres = sum(1 for r in unres_rows if r["ais_bc"]["resolved"])
    n_smc_res_unres = sum(1 for r in unres_rows if r["smc_bc"]["resolved"])
    top_comp_ais = max(r["ais_bc"]["log2_z_unbiased"] for r in comp_rows)
    best_unres_ais = max(unres_rows, key=lambda r: r["ais_bc"]["log2_z_unbiased"])
    any_unres_beats_top = best_unres_ais["ais_bc"]["log2_z_unbiased"] > top_comp_ais

    abs_diffs = [abs(r["ais_minus_smc_bc"]) for r in rows]
    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "summary": {
            "n_unresolved_25_resolved_by_ais": n_ais_res_unres,
            "n_unresolved_25_resolved_by_smc2048": n_smc_res_unres,
            "n_comp5_resolved_by_ais": sum(1 for r in comp_rows if r["ais_bc"]["resolved"]),
            "median_abs_ais_minus_smc_bc_bits": round(float(np.median(abs_diffs)), 4),
            "max_abs_ais_minus_smc_bc_bits": round(float(np.max(abs_diffs)), 4),
            "top_comp5_ais_bc": round(top_comp_ais, 4),
            "best_of_25_unres_ais_bc": round(best_unres_ais["ais_bc"]["log2_z_unbiased"], 4),
            "best_of_25_unres_label": f"{best_unres_ais['route_label']} {best_unres_ais['variant']}",
            "best_of_25_unres_ene_cond": best_unres_ais["ais_ene_given_c_bc"],
            "any_unresolved_overtakes_top5": bool(any_unres_beats_top),
        },
        "rows": rows,
    }
    out_path = RES_DIR / "stage1_resolve_30_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 1 (30 K4 targets: 25 unresolved + 5 comparison) complete in {elapsed} s -> {out_path}")
    print(f"  Resolved of 25: AIS={n_ais_res_unres}/25, SMC2048={n_smc_res_unres}/25 | "
          f"median |AIS-SMC|={out['summary']['median_abs_ais_minus_smc_bc_bits']} bits (max={out['summary']['max_abs_ais_minus_smc_bc_bits']})")
    print(f"  Rank stability: top_comp5 AIS={top_comp_ais:.2f} vs best_of_25 AIS={best_unres_ais['ais_bc']['log2_z_unbiased']:.2f} "
          f"({out['summary']['best_of_25_unres_label']}, ENE|BC={best_unres_ais['ais_ene_given_c_bc']:.2f}, overtakes={any_unres_beats_top})")


if __name__ == "__main__":
    main()
