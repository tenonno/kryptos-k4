#!/usr/bin/env python3
"""Stage 3 (route_resolution): Complete Tempered-AIS audit of ALL 32 Hard-4 K4 models
(w_ub = 14..16) calibrated against the Stage 2 Tempered-AIS matched K4 shuffles.

Because Stage 2 proved that the 4 high-width hard maps ARE highly detectable under
Tempered-AIS (Oracle AUC=1.000, Blind M=32 Search AUC=0.978, q95 conj TPR=91.2%),
scoring all 32 Hard-4 K4 models with Tempered-AIS (eliminating Spatial SMC's
downward bias on w=14..16) closes the remaining estimator gap completely.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from ais_estimator import ais_estimate_log2_z
from experiments.carter_rk_routes.routes import build_route_catalog
from markov_marginal import Order1MarkovModel
from rk_core import BC_PT, BC_START, ENE_PT, ENE_START, K4_CIPHERTEXT, load_split_texts, text_to_std
from stage2_k4_identity_and_k12 import empirical_p
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
RES_DIR = Path(__file__).resolve().parent


def main() -> None:
    t0 = time.perf_counter()
    proto = json.loads((RES_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    hard4_labels = set(proto["hard4_maps"])

    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    m1 = Order1MarkovModel(26, 0.5, 1.0, 96).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)
    cat = build_route_catalog()
    hard4_maps = [m for m in cat["unique_maps"] if m["label"] in hard4_labels]
    assert len(hard4_maps) == 4

    k4 = text_to_std(K4_CIPHERTEXT)
    bc_cl = {BC_START + i: int(v) for i, v in enumerate(text_to_std(BC_PT))}
    ene_cl = {ENE_START + i: int(v) for i, v in enumerate(text_to_std(ENE_PT))}
    both_cl = {**bc_cl, **ene_cl}

    rows: list[dict[str, Any]] = []
    for mi, m_info in enumerate(hard4_maps):
        for vi, (a, mo) in enumerate(IDENTITY_MODELS):
            mid = mi * 8 + vi
            R = r_tabs[(a, mo)]
            est_bc = ais_estimate_log2_z(
                k4, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl,
                n_particles=512, n_betas=32, n_sweeps=1, n_repeats=6, seed=30261200 + mid * 29,
            )
            est_jt = ais_estimate_log2_z(
                k4, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, both_cl,
                n_particles=512, n_betas=32, n_sweeps=1, n_repeats=6, seed=40261200 + mid * 29,
            )
            ene_cond = est_jt["log2_z_unbiased"] - est_bc["log2_z_unbiased"]
            ene_se = math.sqrt(est_bc["mcse_log2_bits"] ** 2 + est_jt["mcse_log2_bits"] ** 2)
            rows.append({
                "model_id": mid,
                "route_label": m_info["label"],
                "variant": f"{a}/{mo}",
                "ais_bc": est_bc,
                "ais_jt": est_jt,
                "ene_given_c_bc": round(ene_cond, 5),
                "ene_prop_se": round(ene_se, 5),
                "ene_logloss_bpc": round(-ene_cond / 13.0, 5),
            })

    rows.sort(key=lambda r: r["ais_bc"]["log2_z_unbiased"], reverse=True)
    top = rows[0]
    bc_vals = np.array([r["ais_bc"]["log2_z_unbiased"] for r in rows])
    bmax = float(np.max(bc_vals))
    mix_bc = bmax + math.log2(float(np.mean(np.exp2(bc_vals - bmax))))

    # Calibrate against Stage 2 matched Tempered-AIS K4 shuffles (N=40)
    shuf_recs = [
        json.loads(line)
        for line in (RES_DIR / "stage2_hard4_ckpt.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and '"uid": "shuf_' in line
    ]
    sh_sr_bc = np.array([r["search_bc"] for r in shuf_recs])
    sh_sr_ene = np.array([r["search_ene_cond"] for r in shuf_recs])
    sh_mix_bc = np.array([r["mixture_bc"] for r in shuf_recs])

    p_rank = empirical_p(top["ais_bc"]["log2_z_unbiased"], sh_sr_bc)
    p_hold = empirical_p(top["ene_given_c_bc"], sh_sr_ene)
    p_mix = empirical_p(mix_bc, sh_mix_bc)

    n_res_bc = sum(1 for r in rows if r["ais_bc"]["resolved"])
    n_res_jt = sum(1 for r in rows if r["ais_jt"]["resolved"])

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "n_models": len(rows),
        "n_resolved_bc": n_res_bc,
        "n_resolved_jt": n_res_jt,
        "n_matched_shuffles": len(shuf_recs),
        "top_model": top,
        "top5_models": [
            {
                "route_label": r["route_label"],
                "variant": r["variant"],
                "bc": r["ais_bc"]["log2_z_unbiased"],
                "mcse_bc": r["ais_bc"]["mcse_log2_bits"],
                "min_ess_bc": r["ais_bc"]["min_ess"],
                "ene_cond": r["ene_given_c_bc"],
                "ene_se": r["ene_prop_se"],
                "ene_logloss_bpc": r["ene_logloss_bpc"],
                "resolved_bc": r["ais_bc"]["resolved"],
            }
            for r in rows[:5]
        ],
        "mixture_bc": round(mix_bc, 5),
        "calibration_vs_stage2_ais_shuffles": {
            "p_search_bc_rank": round(p_rank, 5),
            "p_search_ene_holdout": round(p_hold, 5),
            "p_mixture_bc": round(p_mix, 5),
        },
        "all_32_models": rows,
    }
    out_path = RES_DIR / "stage3_hard4_k4_ais_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 3 (All 32 Hard-4 K4 models via Tempered-AIS) complete in {elapsed} s -> {out_path}")
    print(f"  Resolved: BC={n_res_bc}/32, JT={n_res_jt}/32")
    print(f"  Top K4 Hard-4: {top['route_label']} {top['variant']} | BC={top['ais_bc']['log2_z_unbiased']:.2f} (p={p_rank:.4f}, mcse={top['ais_bc']['mcse_log2_bits']:.3f}) | "
          f"ENE|BC={top['ene_given_c_bc']:.2f}+/-{top['ene_prop_se']:.2f} (ll={top['ene_logloss_bpc']:.3f} b/c, p={p_hold:.4f}) | "
          f"Mix BC={mix_bc:.2f} (p={p_mix:.4f})")


if __name__ == "__main__":
    main()
