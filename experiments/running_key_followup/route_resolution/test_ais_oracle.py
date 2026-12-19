#!/usr/bin/env python3
"""Independent verification of AIS chain-bridge estimator (`ais_estimator.py`).

Tests:
  1. Hard small-alphabet toy graph of width >= 4 (A=3, N=12, exact VE oracle):
       - Budget doubling (K=16/Np=128 -> K=32/Np=256 -> K=64/Np=512)
       - Cross-check AIS vs SMC vs Exact VE
  2. Nominal 95% confidence interval coverage across 20 random normalized inference
     oracles (A=3, N=10, w>=3) + outlier diagnostics.
  3. Cross-check AIS vs Exact VE on exact 97-letter `w <= 2` K4 routes.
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
from exact_ve import build_two_text_factor_graph, exact_ve_log2_z
from experiments.carter_rk_routes.routes import build_route_catalog
from graph_complexity import build_ttr_adj, connected_components, eliminate_order
from markov_marginal import Order1MarkovModel
from rk_core import BC_PT, BC_START, K4_CIPHERTEXT, load_split_texts, text_to_std
from smc_estimator import smc_estimate_log2_z
from two_text_dp import SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
RES_DIR = Path(__file__).resolve().parent


def test_w4_toy_budget_doubling() -> dict[str, Any]:
    rng = np.random.default_rng(20261207101)
    A, N = 3, 12
    # 3x4 columnar + twist permutation -> verified induced width UB >= 4
    perm = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    adj = build_ttr_adj(perm, {10, 11})
    w_ub = max(eliminate_order({u: adj[u] & set(c) for u in c}, "min_fill")[0] for c in connected_components(adj))
    assert w_ub >= 4, f"Expected w_ub >= 4, got {w_ub}"

    raw_p = rng.uniform(0.1, 4.0, size=(A, A))
    raw_k = rng.uniform(0.1, 4.0, size=(A, A))
    o1p = Order1MarkovModel(A, max_gap=16).fit_from_transition(raw_p / raw_p.sum(axis=-1, keepdims=True))
    o1k = Order1MarkovModel(A, max_gap=16).fit_from_transition(raw_k / raw_k.sum(axis=-1, keepdims=True))
    R = build_recover_tables(A)[("STD", "vig")]
    ct = rng.integers(0, A, size=N, dtype=np.int32)
    clamps = {10: 1, 11: 2}

    c0, u0, p0 = build_two_text_factor_graph(ct, perm, perm, o1p.pi, o1p.T, o1k.pi, o1k.T, R, clamps)
    z_ex, w_seen = exact_ve_log2_z(u0, p0, A, max_width=6)
    exact_log2_z = c0 + z_ex

    # Budget doubling for AIS and SMC
    ais_ladder = []
    for n_b, n_p in ((16, 128), (32, 256), (64, 512)):
        est = ais_estimate_log2_z(ct, perm, perm, o1p.pi, o1p.T, o1k.pi, o1k.T, R, clamps, n_particles=n_p, n_betas=n_b, n_sweeps=1, n_repeats=6, seed=100 + n_p)
        ais_ladder.append({
            "n_betas": n_b, "n_particles": n_p,
            "abs_err_unbiased": round(abs(est["log2_z_unbiased"] - exact_log2_z), 5),
            "abs_err_mean": round(abs(est["log2_z_mean"] - exact_log2_z), 5),
            "mcse_log2_bits": est["mcse_log2_bits"],
            "log_bias_gap": est["log_bias_gap_bits"],
            "min_ess": est["min_ess"],
            "worst_share": est["worst_max_weight_share"],
        })

    smc_ladder = []
    for n_p in (128, 256, 512):
        est = smc_estimate_log2_z(c0, u0, p0, n_particles=n_p, n_repeats=6, seed=200 + n_p)
        smc_ladder.append({
            "n_particles": n_p,
            "abs_err_unbiased": round(abs(est["log2_z_unbiased"] - exact_log2_z), 5),
            "mcse_bits": est["mcse_bits"],
            "min_ess": est["min_ess"],
        })

    return {
        "alphabet_size": A,
        "length": N,
        "width_ub": w_ub,
        "ve_width_seen": w_seen,
        "exact_log2_z": round(exact_log2_z, 5),
        "ais_budget_doubling": ais_ladder,
        "smc_budget_doubling": smc_ladder,
    }


def test_nominal_coverage_oracles() -> dict[str, Any]:
    """20 random normalized inference oracles (A=3, N=10, w=3..4): check 95% CI coverage & outliers."""
    rng = np.random.default_rng(20261207102)
    A, N = 3, 10
    perm = [0, 3, 6, 9, 1, 4, 7, 2, 5, 8]
    R = build_recover_tables(A)[("STD", "vig")]
    clamps = {8: 0, 9: 1}
    # t_{0.975, df=5} = 2.5706 for R=6 repeats
    t_crit = 2.5706
    ais_cov = 0
    smc_cov = 0
    ais_max_zscore = 0.0
    smc_max_zscore = 0.0
    n_oracles = 20

    for i in range(n_oracles):
        rp = rng.uniform(0.15, 4.0, size=(A, A))
        rk = rng.uniform(0.15, 4.0, size=(A, A))
        o1p = Order1MarkovModel(A, max_gap=16).fit_from_transition(rp / rp.sum(axis=-1, keepdims=True))
        o1k = Order1MarkovModel(A, max_gap=16).fit_from_transition(rk / rk.sum(axis=-1, keepdims=True))
        ct = rng.integers(0, A, size=N, dtype=np.int32)
        c0, u0, p0 = build_two_text_factor_graph(ct, perm, perm, o1p.pi, o1p.T, o1k.pi, o1k.T, R, clamps)
        z_ex, _ = exact_ve_log2_z(u0, p0, A, max_width=5)
        truth = c0 + z_ex

        ea = ais_estimate_log2_z(ct, perm, perm, o1p.pi, o1p.T, o1k.pi, o1k.T, R, clamps, n_particles=256, n_betas=24, n_sweeps=1, n_repeats=6, seed=3000 + i)
        es = smc_estimate_log2_z(c0, u0, p0, n_particles=256, n_repeats=6, seed=4000 + i)

        za = abs(ea["log2_z_mean"] - truth) / max(ea["mcse_log2_bits"], 1e-9)
        zs = abs(es["log2_z_mean"] - truth) / max(es["mcse_bits"], 1e-9)
        ais_cov += int(za <= t_crit)
        smc_cov += int(zs <= t_crit)
        ais_max_zscore = max(ais_max_zscore, za)
        smc_max_zscore = max(smc_max_zscore, zs)

    return {
        "n_oracles": n_oracles,
        "nominal_target": 0.95,
        "ais_95ci_covered": ais_cov,
        "ais_95ci_rate": round(ais_cov / n_oracles, 4),
        "ais_max_zscore": round(ais_max_zscore, 3),
        "smc_95ci_covered": smc_cov,
        "smc_95ci_rate": round(smc_cov / n_oracles, 4),
        "smc_max_zscore": round(smc_max_zscore, 3),
    }


def test_exact_97_w2_routes() -> dict[str, Any]:
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    m1 = Order1MarkovModel(26, 0.5, 1.0, 96).fit_texts(train_texts)
    R = build_recover_tables(26)[("STD", "vig")]
    k4 = text_to_std(K4_CIPHERTEXT)
    bc_cl = {BC_START + i: int(v) for i, v in enumerate(text_to_std(BC_PT))}

    cat = build_route_catalog()
    w2_maps = [
        m for m in cat["unique_maps"]
        if m["order"] == "trans_then_rk" and m["label"].split("|")[0] in {
            "ragged_4_31x3/row_lr_bt/fwd",
            "ragged_4_31x3/row_rl_tb/fwd",
            "ragged_4_31x3/row_snake_tb/fwd",
        } and m["key_orient"] == "fwd"
    ]
    rows = []
    for i, m in enumerate(w2_maps):
        cb, ub, pb = build_two_text_factor_graph(k4, m["c_pos"], m["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
        z_ex, _ = exact_ve_log2_z(ub, pb, 26, max_width=2)
        truth = cb + z_ex
        ea = ais_estimate_log2_z(k4, m["c_pos"], m["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl, n_particles=256, n_betas=32, n_sweeps=1, n_repeats=4, seed=5000 + i)
        rows.append({
            "label": m["label"],
            "exact": round(truth, 4),
            "ais_unbiased": ea["log2_z_unbiased"],
            "ais_mean": ea["log2_z_mean"],
            "abs_err_unbiased": round(abs(ea["log2_z_unbiased"] - truth), 4),
            "mcse_bits": ea["mcse_log2_bits"],
            "log_bias_gap": ea["log_bias_gap_bits"],
            "min_ess": ea["min_ess"],
            "worst_share": ea["worst_max_weight_share"],
            "resolved": ea["resolved"],
        })
    return {"routes": rows}


def main() -> None:
    t0 = time.perf_counter()
    w4 = test_w4_toy_budget_doubling()
    cov = test_nominal_coverage_oracles()
    w2 = test_exact_97_w2_routes()
    elapsed = round(time.perf_counter() - t0, 3)

    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "w4_toy_budget_doubling": w4,
        "nominal_95ci_coverage": cov,
        "exact_97_w2_cross_check": w2,
    }
    out_path = RES_DIR / "ais_oracle_verification.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"AIS ORACLE VERIFICATION complete in {elapsed} s -> {out_path}")
    print(f"  w>=4 toy (exact={w4['exact_log2_z']}): AIS err {[r['abs_err_unbiased'] for r in w4['ais_budget_doubling']]} | "
          f"SMC err {[r['abs_err_unbiased'] for r in w4['smc_budget_doubling']]}")
    print(f"  95% CI coverage (20 random oracles): AIS={cov['ais_95ci_covered']}/20 ({cov['ais_95ci_rate']}), "
          f"SMC={cov['smc_95ci_covered']}/20 ({cov['smc_95ci_rate']})")
    for r in w2["routes"]:
        print(f"  97-char {r['label']:48s} exact={r['exact']:.2f} ais={r['ais_unbiased']:.2f} "
              f"err={r['abs_err_unbiased']:.3f} mcse={r['mcse_bits']:.3f} ESS={r['min_ess']:.1f} share={r['worst_share']:.3f} res={r['resolved']}")


if __name__ == "__main__":
    main()
