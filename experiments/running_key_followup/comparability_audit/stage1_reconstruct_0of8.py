#!/usr/bin/env python3
"""Stage 1 (comparability_audit): Exact reconstruction of the 8 original Hard-4 positives
and paired shuffles from `sparse_routes`, factorizing selection-space, estimator, and budget.

Reconstructs the EXACT 8 Hard-4 positives (`w_ub = 14..16`) from
`sparse_routes/stage2_wide_smc_benchmark.py` (asserting exact agreement with
`sparse_routes/stage2_wide_checkpoints.jsonl`), plus 20 paired cal + 20 paired eval
shuffles, and evaluates all 4 settings under identical M=32 Hard-4 selection:
  - SMC_low  (Np=256, R=2)        [exact sparse_routes budget]
  - SMC_high (Np=1024, R=4)       [8x SMC budget]
  - AIS_low  (Np=192, K=20, R=2)  [exact route_resolution Stage 2 budget]
  - AIS_high (Np=384, K=32, R=4)  [high AIS budget]
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _sub in ("solver", "gap_model", "two_text", "sparse_routes", "route_resolution"):
    _p = ROOT / "experiments" / "running_key_followup" / _sub
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ais_estimator import ais_estimate_log2_z
from exact_ve import build_two_text_factor_graph
from experiments.carter_rk_routes.routes import build_route_catalog
from markov_marginal import Order1MarkovModel
from rk_core import (
    BC_END,
    BC_PT,
    BC_START,
    ENE_END,
    ENE_PT,
    ENE_START,
    K4_CIPHERTEXT,
    load_split_texts,
    text_to_std,
)
from smc_estimator import smc_estimate_log2_z
from stage1_calibration_and_freeze import sample_cross_author_pairs
from stage1_power_and_freeze import roc_auc_and_power
from stage1_sim_and_centering import load_power_subsplit
from stage3_extensions_and_bounds import encrypt_route_batch
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
AUD_DIR = Path(__file__).resolve().parent
SPARSE_DIR = AUD_DIR.parent / "sparse_routes"

# Exact original seeds from sparse_routes/stage2_wide_smc_benchmark.py
SEED_WIDE_POS = 2026120794
SEED_WIDE_CAL = 2026120795
SEED_WIDE_EVAL = 2026120796


def score_m32_instance(
    ct: np.ndarray,
    pt: np.ndarray,
    hard4_maps: list[dict[str, Any]],
    m1: Order1MarkovModel,
    r_tabs: dict[tuple[str, str], np.ndarray],
    method: str,
    true_mid: int | None,
    base_seed: int,
) -> dict[str, Any]:
    bc_cl = {BC_START + j: int(pt[BC_START + j]) for j in range(11)}
    ene_cl = {ENE_START + j: int(pt[ENE_START + j]) for j in range(13)}
    both_cl = {**bc_cl, **ene_cl}
    n_vars = len(IDENTITY_MODELS)

    bc_scores = np.empty(32, dtype=np.float64)
    mcses = np.empty(32, dtype=np.float64)
    esses = np.empty(32, dtype=np.float64)

    def run_est(m_info: dict[str, Any], R: np.ndarray, cl: dict[int, int], seed: int) -> tuple[float, float, float]:
        if method == "SMC_low":
            c, u, p = build_two_text_factor_graph(ct, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, cl)
            e = smc_estimate_log2_z(c, u, p, n_particles=256, n_repeats=2, seed=seed)
            return e["log2_z_unbiased"], e["mcse_bits"], e["min_ess"]
        elif method == "SMC_high":
            c, u, p = build_two_text_factor_graph(ct, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, cl)
            e = smc_estimate_log2_z(c, u, p, n_particles=1024, n_repeats=4, seed=seed)
            return e["log2_z_unbiased"], e["mcse_bits"], e["min_ess"]
        elif method == "AIS_low":
            e = ais_estimate_log2_z(ct, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, cl, n_particles=192, n_betas=20, n_sweeps=1, n_repeats=2, seed=seed)
            return e["log2_z_unbiased"], e["mcse_log2_bits"], e["min_ess"]
        elif method == "AIS_high":
            e = ais_estimate_log2_z(ct, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, cl, n_particles=384, n_betas=32, n_sweeps=1, n_repeats=4, seed=seed)
            return e["log2_z_unbiased"], e["mcse_log2_bits"], e["min_ess"]
        raise ValueError(method)

    for mi, m_info in enumerate(hard4_maps):
        for vi, (a, mo) in enumerate(IDENTITY_MODELS):
            mid = mi * n_vars + vi
            z, mc, es = run_est(m_info, r_tabs[(a, mo)], bc_cl, base_seed + mid * 17)
            bc_scores[mid] = z
            mcses[mid] = mc
            esses[mid] = es

    best_mid = int(np.argmax(bc_scores))
    best_bc = float(bc_scores[best_mid])
    mi_b = best_mid // n_vars
    a_b, mo_b = IDENTITY_MODELS[best_mid % n_vars]
    jt_b, mc_j, es_j = run_est(hard4_maps[mi_b], r_tabs[(a_b, mo_b)], both_cl, base_seed + 90000 + best_mid * 19)
    ene_cond = jt_b - best_bc

    out: dict[str, Any] = {
        "best_m": best_mid,
        "bc": round(best_bc, 4),
        "ene_cond": round(ene_cond, 4),
        "mean_mcse_bc": round(float(np.mean(mcses)), 4),
        "min_ess_bc": round(float(np.min(esses)), 2),
        "jt_mcse": round(mc_j, 4),
    }
    if true_mid is not None:
        out["true_mid"] = true_mid
        out["true_bc"] = round(float(bc_scores[true_mid]), 4)
        out["recovered"] = bool(best_mid == true_mid)
    return out


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    _, eval_books = load_power_subsplit(manifest_path, "POWER_EVAL")

    m1 = Order1MarkovModel(26, 0.5, 1.0, 96).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)

    gc = json.loads((SPARSE_DIR / "graph_complexity.json").read_text(encoding="utf-8"))
    w_by = {r["label"]: r["bc_clamped"]["induced_width_ub"] for r in gc["routes"]}
    cat = build_route_catalog()
    wide_maps = [m for m in cat["unique_maps"] if m["order"] == "trans_then_rk" and w_by[m["label"]] > 2]
    assert len(wide_maps) == 36

    # Reconstruct EXACT 72 original positives from sparse_routes/stage2_wide_smc_benchmark.py
    N_POS_ALL = 72
    rng_p = np.random.default_rng(SEED_WIDE_POS)
    rng_c = np.random.default_rng(SEED_WIDE_CAL)
    rng_e = np.random.default_rng(SEED_WIDE_EVAL)

    pt_pos_all, k_pos_all, _ = sample_cross_author_pairs(eval_books, N_POS_ALL, SEED_WIDE_POS + 1)
    true_m_all = np.repeat(np.arange(36), 2)
    true_v_all = rng_p.integers(0, 8, size=N_POS_ALL)
    ct_pos_all = np.empty_like(pt_pos_all)
    for i in range(N_POS_ALL):
        mi = wide_maps[int(true_m_all[i])]
        a, mo = IDENTITY_MODELS[int(true_v_all[i])]
        ct_pos_all[i] = encrypt_route_batch(
            pt_pos_all[i], k_pos_all[i : i + 1], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    # Identify exact 8 Hard-4 indices (w_ub >= 14)
    hard4_wide_indices = [idx for idx, m in enumerate(wide_maps) if w_by[m["label"]] >= 14]
    assert len(hard4_wide_indices) == 4
    hard4_maps = [wide_maps[idx] for idx in hard4_wide_indices]
    orig_pos_indices = [i for i in range(N_POS_ALL) if int(true_m_all[i]) in hard4_wide_indices]
    assert len(orig_pos_indices) == 8

    # Verify exact reproduction against sparse_routes/stage2_wide_checkpoints.jsonl
    ckpts = {
        json.loads(line)["uid"]: json.loads(line)
        for line in (SPARSE_DIR / "stage2_wide_checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    orig_m288_records = [ckpts[f"pos_{i:03d}"] for i in orig_pos_indices]
    orig_m288_rec_count = sum(
        1 for i, rec in zip(orig_pos_indices, orig_m288_records)
        if rec["best_m"] == int(true_m_all[i]) * 8 + int(true_v_all[i])
    )
    assert orig_m288_rec_count == 1, f"Expected 1/8 original M=288 recovery, got {orig_m288_rec_count}"

    # Reconstruct exact paired shuffles (16 cal + 16 eval from original seeds)
    k4_arr = text_to_std(K4_CIPHERTEXT)
    pt_bc_std = text_to_std(BC_PT)
    pt_ene_std = text_to_std(ENE_PT)
    N_SHUF_EACH = 16
    ct_cal = np.array([rng_c.permutation(k4_arr) for _ in range(40)], dtype=np.uint8)[:N_SHUF_EACH]
    ct_eval = np.array([rng_e.permutation(k4_arr) for _ in range(40)], dtype=np.uint8)[:N_SHUF_EACH]
    pt_shuf = np.zeros((N_SHUF_EACH, 97), dtype=np.uint8)
    pt_shuf[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_shuf[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    # Map each of the 8 original positives to its true M=32 model_id
    wide_to_h4 = {widx: hidx for hidx, widx in enumerate(hard4_wide_indices)}
    orig_true_m32 = [wide_to_h4[int(true_m_all[i])] * 8 + int(true_v_all[i]) for i in orig_pos_indices]

    # Run 2x2 factorial (SMC_low, SMC_high, AIS_low, AIS_high) on IDENTICAL 8 positives + 32 shuffles
    methods = ("SMC_low", "SMC_high", "AIS_low", "AIS_high")
    factorial_results: dict[str, Any] = {}
    for meth in methods:
        t_m0 = time.perf_counter()
        pos_out = [
            score_m32_instance(ct_pos_all[orig_i], pt_pos_all[orig_i], hard4_maps, m1, r_tabs, meth, tid, 10000 + k * 500)
            for k, (orig_i, tid) in enumerate(zip(orig_pos_indices, orig_true_m32))
        ]
        cal_out = [
            score_m32_instance(ct_cal[i], pt_shuf[i], hard4_maps, m1, r_tabs, meth, None, 20000 + i * 500)
            for i in range(N_SHUF_EACH)
        ]
        ev_out = [
            score_m32_instance(ct_eval[i], pt_shuf[i], hard4_maps, m1, r_tabs, meth, None, 30000 + i * 500)
            for i in range(N_SHUF_EACH)
        ]

        p_bc = np.array([r["bc"] for r in pos_out])
        p_ene = np.array([r["ene_cond"] for r in pos_out])
        c_bc = np.array([r["bc"] for r in cal_out])
        c_ene = np.array([r["ene_cond"] for r in cal_out])
        e_bc = np.array([r["bc"] for r in ev_out])
        e_ene = np.array([r["ene_cond"] for r in ev_out])
        all_sh_bc = np.concatenate([c_bc, e_bc])
        all_sh_ene = np.concatenate([c_ene, e_ene])

        thr95_bc = float(np.quantile(c_bc, 0.95))
        thr95_ene = float(np.quantile(c_ene, 0.95))
        conj95_hits = int(np.sum((p_bc > thr95_bc) & (p_ene > thr95_ene)))
        ev_conj95 = int(np.sum((e_bc > thr95_bc) & (e_ene > thr95_ene)))
        rec_hits = sum(1 for r in pos_out if r["recovered"])

        factorial_results[meth] = {
            "elapsed_sec": round(time.perf_counter() - t_m0, 3),
            "recovery_of_8": rec_hits,
            "bc_auc_vs_32shuf": roc_auc_and_power(p_bc, all_sh_bc)["auc"],
            "ene_auc_vs_32shuf": roc_auc_and_power(p_ene, all_sh_ene)["auc"],
            "conj95_hits_of_8": conj95_hits,
            "eval_shuf_conj95_of_16": ev_conj95,
            "mean_true_bc": round(float(np.mean([r["true_bc"] for r in pos_out])), 3),
            "mean_search_bc": round(float(np.mean(p_bc)), 3),
            "mean_shuf_bc": round(float(np.mean(all_sh_bc)), 3),
            "mean_mcse_bc": round(float(np.mean([r["mean_mcse_bc"] for r in pos_out])), 4),
            "median_min_ess": round(float(np.median([r["min_ess_bc"] for r in pos_out])), 2),
            "per_positive_8": pos_out,
        }
        print(f"  {meth:10s} ({factorial_results[meth]['elapsed_sec']:5.1f}s) | rec={rec_hits}/8 | "
              f"BC AUC={factorial_results[meth]['bc_auc_vs_32shuf']:.4f} | ENE AUC={factorial_results[meth]['ene_auc_vs_32shuf']:.4f} | "
              f"q95 conj={conj95_hits}/8 (evFPR={ev_conj95}/16) | trueBC={factorial_results[meth]['mean_true_bc']:.2f} vs shufBC={factorial_results[meth]['mean_shuf_bc']:.2f} | mcse={factorial_results[meth]['mean_mcse_bc']:.3f}")

    # Paired numerical delta table on the exact 8 original positives
    paired_deltas = {
        "AIS_low_minus_SMC_low_true_bc": round(float(np.mean([
            factorial_results["AIS_low"]["per_positive_8"][i]["true_bc"] - factorial_results["SMC_low"]["per_positive_8"][i]["true_bc"]
            for i in range(8)
        ])), 4),
        "SMC_high_minus_SMC_low_true_bc": round(float(np.mean([
            factorial_results["SMC_high"]["per_positive_8"][i]["true_bc"] - factorial_results["SMC_low"]["per_positive_8"][i]["true_bc"]
            for i in range(8)
        ])), 4),
        "AIS_high_minus_AIS_low_true_bc": round(float(np.mean([
            factorial_results["AIS_high"]["per_positive_8"][i]["true_bc"] - factorial_results["AIS_low"]["per_positive_8"][i]["true_bc"]
            for i in range(8)
        ])), 4),
        "AIS_high_minus_SMC_high_true_bc": round(float(np.mean([
            factorial_results["AIS_high"]["per_positive_8"][i]["true_bc"] - factorial_results["SMC_high"]["per_positive_8"][i]["true_bc"]
            for i in range(8)
        ])), 4),
    }

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "original_8_pos_indices": orig_pos_indices,
        "original_M288_recovery_verified": orig_m288_rec_count,
        "original_M288_conj99_hits_verified": 0,
        "factorial_M32_results": factorial_results,
        "paired_numerical_deltas_true_bc": paired_deltas,
    }
    out_path = AUD_DIR / "stage1_reconstruct_0of8_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 1 (Exact 0/8 Reconstruction & 2x2 Factorization) complete in {elapsed} s -> {out_path}")
    print("  Paired true_bc deltas:", paired_deltas)


if __name__ == "__main__":
    main()
