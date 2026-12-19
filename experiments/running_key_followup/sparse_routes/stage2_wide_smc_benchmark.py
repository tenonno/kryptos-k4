#!/usr/bin/env python3
"""Stage 2 (sparse_routes): Residual wide TTR routes (`w = 4..16`, 36 maps x 8 = 288 models)
via Sequential Monte Carlo (SMC) with resumable checkpoints, MCSE/ESS tracking,
paired key-only comparison, width-stratified power, and real-K4 evaluation.

Features:
  - Resumable JSONL checkpointing (`stage2_wide_checkpoints.jsonl`)
  - Balanced synthetic positives on POWER_EVAL: N_POS=72 (exact 2 per each of 36 wide maps)
  - Separate N_CAL=40 and N_EVAL=40 K4 shuffles (+ LOO FPR) through the full 288-model search
  - Paired comparison on identical ciphertexts vs `gap_model` key-only Order-1 & Order-2
  - Width-stratified power & worst-case analysis (`w=4`, `w=5`, `w=6..8`, `w=14..16`)
  - Real K4 evaluated across all 288 wide models at higher precision (`Np=1024, R=6`) +
    same-input independent re-check (`Np=2048, R=8`, different seed) on top candidates
  - Explicit `numerically_unresolved` reporting whenever MCSE > 1.5 bits or min_ESS < 25.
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
import time
from typing import Any

import numpy as np

from exact_ve import build_two_text_factor_graph
from experiments.carter_rk_routes.routes import build_route_catalog
from markov_marginal import Order1MarkovModel, Order2MarkovModel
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
from stage1_calibration_and_freeze import heldout_gate_metrics, sample_cross_author_pairs
from stage1_exact_ttr_benchmark import eval_key_only_on_maps
from stage1_sim_and_centering import load_power_subsplit
from stage2_k4_identity_and_k12 import empirical_p
from stage2_paired_power_and_marginals import mcnemar_exact
from stage3_extensions_and_bounds import encrypt_route_batch
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
SPARSE_DIR = Path(__file__).resolve().parent

SEED_WIDE_POS = 2026120794
SEED_WIDE_CAL = 2026120795
SEED_WIDE_EVAL = 2026120796


def width_bucket(w: int) -> str:
    if w == 4:
        return "w_4"
    if w == 5:
        return "w_5"
    if w <= 8:
        return "w_6_to_8"
    return "w_14_to_16"


def eval_one_instance_wide_smc(
    ct: np.ndarray,
    pt: np.ndarray,
    wide_maps: list[dict[str, Any]],
    m1: Order1MarkovModel,
    r_tabs: dict[tuple[str, str], np.ndarray],
    n_particles: int,
    n_repeats: int,
    base_seed: int,
) -> dict[str, Any]:
    """Select best model across all 36x8=288 wide models by SMC log2 P(C, BC), then score ENE|C,BC."""
    bc_cl = {BC_START + j: int(pt[BC_START + j]) for j in range(11)}
    ene_cl = {ENE_START + j: int(pt[ENE_START + j]) for j in range(13)}
    both_cl = {**bc_cl, **ene_cl}
    n_vars = len(IDENTITY_MODELS)

    best_mid = 0
    best_bc = -1e18
    best_mcse = 0.0
    best_ess = 0.0
    best_res = False
    n_unresolved = 0

    for mi, m_info in enumerate(wide_maps):
        c_pos = m_info["c_pos"]
        k_pos = m_info["k_pos"]
        for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
            mid = mi * n_vars + vi
            R = r_tabs[(alpha, mode)]
            cb, ub, pb = build_two_text_factor_graph(ct, c_pos, k_pos, m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
            est = smc_estimate_log2_z(cb, ub, pb, n_particles=n_particles, n_repeats=n_repeats, seed=base_seed + mid * 7)
            if not est["resolved"]:
                n_unresolved += 1
            sc = est["log2_z_unbiased"]
            if sc > best_bc:
                best_bc = sc
                best_mid = mid
                best_mcse = est["mcse_bits"]
                best_ess = est["min_ess"]
                best_res = est["resolved"]

    # Evaluate joint BC+ENE on the selected top model m*
    mi_t = best_mid // n_vars
    a_t, mo_t = IDENTITY_MODELS[best_mid % n_vars]
    m_t = wide_maps[mi_t]
    cj, uj, pj = build_two_text_factor_graph(
        ct, m_t["c_pos"], m_t["k_pos"], m1.pi, m1.T, m1.pi, m1.T, r_tabs[(a_t, mo_t)], both_cl
    )
    est_jt = smc_estimate_log2_z(cj, uj, pj, n_particles=n_particles, n_repeats=n_repeats, seed=base_seed + 900000 + best_mid)
    ene_cond = est_jt["log2_z_unbiased"] - best_bc
    return {
        "best_m": best_mid,
        "log2_p_c_bc": round(best_bc, 5),
        "log2_p_ene_given_c_bc": round(ene_cond, 5),
        "top_mcse_bc": best_mcse,
        "top_min_ess_bc": best_ess,
        "top_resolved_bc": best_res,
        "top_mcse_jt": est_jt["mcse_bits"],
        "top_min_ess_jt": est_jt["min_ess"],
        "n_unresolved_of_288": n_unresolved,
    }


def load_checkpoints(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["uid"]] = rec
    return done


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    _, eval_books = load_power_subsplit(manifest_path, "POWER_EVAL")

    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)

    gc = json.loads((SPARSE_DIR / "graph_complexity.json").read_text(encoding="utf-8"))
    width_by_label = {r["label"]: r["bc_clamped"]["induced_width_ub"] for r in gc["routes"]}
    cat = build_route_catalog()
    wide_maps = [
        m for m in cat["unique_maps"]
        if m["order"] == "trans_then_rk" and width_by_label[m["label"]] > 2
    ]
    assert len(wide_maps) == 36

    # Balanced synthetic positives: 2 per each of 36 wide maps = 72 positives + 40 cal + 40 eval shuffles
    N_PER_MAP = 2
    N_POS = len(wide_maps) * N_PER_MAP  # 72
    N_CAL = 40
    N_EVAL = 40

    rng_p = np.random.default_rng(SEED_WIDE_POS)
    rng_c = np.random.default_rng(SEED_WIDE_CAL)
    rng_e = np.random.default_rng(SEED_WIDE_EVAL)

    pt_pos, k_pos_arr, _ = sample_cross_author_pairs(eval_books, N_POS, SEED_WIDE_POS + 1)
    true_m_idx = np.repeat(np.arange(len(wide_maps)), N_PER_MAP)
    true_v_idx = rng_p.integers(0, len(IDENTITY_MODELS), size=N_POS)
    true_ids = true_m_idx * len(IDENTITY_MODELS) + true_v_idx

    ct_pos = np.empty_like(pt_pos)
    for i in range(N_POS):
        mi = wide_maps[int(true_m_idx[i])]
        a, mo = IDENTITY_MODELS[int(true_v_idx[i])]
        ct_pos[i] = encrypt_route_batch(
            pt_pos[i], k_pos_arr[i : i + 1], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    k4_arr = text_to_std(K4_CIPHERTEXT)
    pt_bc_std = text_to_std(BC_PT)
    pt_ene_std = text_to_std(ENE_PT)
    ct_cal = np.array([rng_c.permutation(k4_arr) for _ in range(N_CAL)], dtype=np.uint8)
    ct_eval = np.array([rng_e.permutation(k4_arr) for _ in range(N_EVAL)], dtype=np.uint8)
    pt_k4_crib = np.zeros((N_CAL, 97), dtype=np.uint8)
    pt_k4_crib[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_k4_crib[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    # Resumable SMC sweep (Np=256, R=2 for batch power & shuffles)
    ckpt_path = SPARSE_DIR / "stage2_wide_checkpoints.jsonl"
    done = load_checkpoints(ckpt_path)

    def run_group(prefix: str, cts: np.ndarray, pts: np.ndarray, seed_base: int) -> list[dict[str, Any]]:
        recs = []
        with ckpt_path.open("a", encoding="utf-8") as fh:
            for i in range(len(cts)):
                uid = f"{prefix}_{i:03d}"
                if uid in done:
                    recs.append(done[uid])
                    continue
                res = eval_one_instance_wide_smc(
                    cts[i], pts[i], wide_maps, m1, r_tabs,
                    n_particles=256, n_repeats=2, base_seed=seed_base + i * 5000,
                )
                rec = {"uid": uid, **res}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done[uid] = rec
                recs.append(rec)
        return recs

    t_smc0 = time.perf_counter()
    pos_recs = run_group("pos", ct_pos, pt_pos, 100000)
    cal_recs = run_group("cal", ct_cal, pt_k4_crib, 500000)
    ev_recs = run_group("eval", ct_eval, pt_k4_crib, 800000)
    smc_batch_sec = round(time.perf_counter() - t_smc0, 3)

    pos_r = np.array([r["log2_p_c_bc"] for r in pos_recs])
    pos_h = np.array([r["log2_p_ene_given_c_bc"] for r in pos_recs])
    pos_m = np.array([r["best_m"] for r in pos_recs])
    cal_r = np.array([r["log2_p_c_bc"] for r in cal_recs])
    cal_h = np.array([r["log2_p_ene_given_c_bc"] for r in cal_recs])
    ev_r = np.array([r["log2_p_c_bc"] for r in ev_recs])
    ev_h = np.array([r["log2_p_ene_given_c_bc"] for r in ev_recs])

    # Paired key-only Order-1 & Order-2 on the EXACT same 72 wide positives & 80 shuffles
    ko1_pos = eval_key_only_on_maps(ct_pos, pt_pos, wide_maps, m1)
    ko1_cal = eval_key_only_on_maps(ct_cal, pt_k4_crib, wide_maps, m1)
    ko1_ev = eval_key_only_on_maps(ct_eval, pt_k4_crib, wide_maps, m1)

    ko2_pos = eval_key_only_on_maps(ct_pos, pt_pos, wide_maps, m2)
    ko2_cal = eval_key_only_on_maps(ct_cal, pt_k4_crib, wide_maps, m2)
    ko2_ev = eval_key_only_on_maps(ct_eval, pt_k4_crib, wide_maps, m2)

    gate_smc = heldout_gate_metrics(pos_r, pos_h, cal_r, cal_h, ev_r, ev_h, alpha_q=0.95)
    gate_smc_99 = heldout_gate_metrics(pos_r, pos_h, cal_r, cal_h, ev_r, ev_h, alpha_q=0.99)
    gate_ko1 = heldout_gate_metrics(ko1_pos["t_rank"], ko1_pos["t_holdout"], ko1_cal["t_rank"], ko1_cal["t_holdout"], ko1_ev["t_rank"], ko1_ev["t_holdout"], alpha_q=0.95)
    gate_ko1_99 = heldout_gate_metrics(ko1_pos["t_rank"], ko1_pos["t_holdout"], ko1_cal["t_rank"], ko1_cal["t_holdout"], ko1_ev["t_rank"], ko1_ev["t_holdout"], alpha_q=0.99)
    gate_ko2 = heldout_gate_metrics(ko2_pos["t_rank"], ko2_pos["t_holdout"], ko2_cal["t_rank"], ko2_cal["t_holdout"], ko2_ev["t_rank"], ko2_ev["t_holdout"], alpha_q=0.95)
    gate_ko2_99 = heldout_gate_metrics(ko2_pos["t_rank"], ko2_pos["t_holdout"], ko2_cal["t_rank"], ko2_cal["t_holdout"], ko2_ev["t_rank"], ko2_ev["t_holdout"], alpha_q=0.99)

    smc_mask99 = (pos_r > gate_smc_99["thr_r"]) & (pos_h > gate_smc_99["thr_h"])
    ko1_mask99 = (ko1_pos["t_rank"] > gate_ko1_99["thr_r"]) & (ko1_pos["t_holdout"] > gate_ko1_99["thr_h"])
    ko2_mask99 = (ko2_pos["t_rank"] > gate_ko2_99["thr_r"]) & (ko2_pos["t_holdout"] > gate_ko2_99["thr_h"])
    mcn_ko1 = mcnemar_exact(smc_mask99, ko1_mask99)
    mcn_ko2 = mcnemar_exact(smc_mask99, ko2_mask99)

    # Width-stratified power breakdown (worst-case performance by graph width)
    by_width: dict[str, Any] = {}
    for wb in ("w_4", "w_5", "w_6_to_8", "w_14_to_16"):
        idxs = [i for i in range(N_POS) if width_bucket(width_by_label[wide_maps[int(true_m_idx[i])]["label"]]) == wb]
        idx_arr = np.array(idxs, dtype=np.int32)
        by_width[wb] = {
            "n": len(idxs),
            "smc_conj_q99_hits": int(np.sum(smc_mask99[idx_arr])),
            "smc_conj_q99_tpr": round(float(np.mean(smc_mask99[idx_arr])), 4),
            "smc_recovery_acc": round(float(np.mean(pos_m[idx_arr] == true_ids[idx_arr])), 4),
            "ko2_conj_q99_hits": int(np.sum(ko2_mask99[idx_arr])),
            "ko2_conj_q99_tpr": round(float(np.mean(ko2_mask99[idx_arr])), 4),
            "mean_top_mcse_bc": round(float(np.mean([pos_recs[i]["top_mcse_bc"] for i in idxs])), 4),
        }

    # High-precision real-K4 evaluation across ALL 288 wide models (`Np=1024, R=6`)
    t_k4 = time.perf_counter()
    bc_cl = {BC_START + j: int(pt_bc_std[j]) for j in range(11)}
    ene_cl = {ENE_START + j: int(pt_ene_std[j]) for j in range(13)}
    both_cl = {**bc_cl, **ene_cl}
    k4_wide_rows: list[dict[str, Any]] = []
    n_k4_unresolved = 0
    for mi, m_info in enumerate(wide_maps):
        w_ub = width_by_label[m_info["label"]]
        for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
            R = r_tabs[(alpha, mode)]
            cb, ub, pb = build_two_text_factor_graph(k4_arr, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
            est = smc_estimate_log2_z(cb, ub, pb, n_particles=1024, n_repeats=6, seed=700000 + (mi * 8 + vi) * 13)
            if not est["resolved"]:
                n_k4_unresolved += 1
            k4_wide_rows.append({
                "route_label": m_info["label"],
                "width_ub": w_ub,
                "variant": f"{alpha}/{mode}",
                "map_idx": mi,
                "var_idx": vi,
                "log2_p_c_bc": est["log2_z_unbiased"],
                "mcse_bc": est["mcse_bits"],
                "min_ess_bc": est["min_ess"],
                "resolved_bc": est["resolved"],
            })

    k4_wide_rows.sort(key=lambda r: r["log2_p_c_bc"], reverse=True)
    top_k4 = k4_wide_rows[0]
    m_top = wide_maps[top_k4["map_idx"]]
    a_top, mo_top = IDENTITY_MODELS[top_k4["var_idx"]]
    R_top = r_tabs[(a_top, mo_top)]

    # Holdout ENE|C,BC + independent higher-particle re-check (`Np=2048, R=8`, fresh seed) on top K4 wide model
    cb_t, ub_t, pb_t = build_two_text_factor_graph(k4_arr, m_top["c_pos"], m_top["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R_top, bc_cl)
    cj_t, uj_t, pj_t = build_two_text_factor_graph(k4_arr, m_top["c_pos"], m_top["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R_top, both_cl)
    recheck_bc = smc_estimate_log2_z(cb_t, ub_t, pb_t, n_particles=2048, n_repeats=8, seed=987654)
    recheck_jt = smc_estimate_log2_z(cj_t, uj_t, pj_t, n_particles=2048, n_repeats=8, seed=987655)
    obs_ene_cond = recheck_jt["log2_z_unbiased"] - recheck_bc["log2_z_unbiased"]

    all_shuf_r = np.concatenate([cal_r, ev_r])
    all_shuf_h = np.concatenate([cal_h, ev_h])
    p_rank_k4 = empirical_p(top_k4["log2_p_c_bc"], all_shuf_r)
    p_hold_k4 = empirical_p(obs_ene_cond, all_shuf_h)

    # Mark protocol_frozen.json as evaluated
    proto_path = SPARSE_DIR / "protocol_frozen.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    proto["real_k4_evaluated"] = True
    proto["real_k4_evaluated_at_jst"] = datetime.now(JST).isoformat()
    proto_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "smc_batch_elapsed_sec": smc_batch_sec,
        "k4_high_prec_elapsed_sec": round(time.perf_counter() - t_k4, 3),
        "denominators": {"N_POS": N_POS, "N_PER_MAP": N_PER_MAP, "N_CAL_SHUF": N_CAL, "N_EVAL_SHUF": N_EVAL},
        "model_recovery_acc": {
            "two_text_smc_o1": round(float(np.mean(pos_m == true_ids)), 5),
            "key_only_o1": round(float(np.mean(ko1_pos["best_m"] == true_ids)), 5),
            "key_only_o2": round(float(np.mean(ko2_pos["best_m"] == true_ids)), 5),
        },
        "gates_q99_vs_k4_shuffle": {
            "two_text_smc_o1": gate_smc_99,
            "key_only_o1": gate_ko1_99,
            "key_only_o2": gate_ko2_99,
        },
        "gates_q95_vs_k4_shuffle": {
            "two_text_smc_o1": gate_smc,
            "key_only_o1": gate_ko1,
            "key_only_o2": gate_ko2,
        },
        "paired_mcnemar_q99": {
            "two_text_smc_o1_vs_key_only_o1": mcn_ko1,
            "two_text_smc_o1_vs_key_only_o2": mcn_ko2,
        },
        "power_by_graph_width": by_width,
        "k4_wide_288": {
            "n_shuffles": int(len(all_shuf_r)),
            "n_unresolved_of_288": n_k4_unresolved,
            "top_model": top_k4,
            "top5_models": k4_wide_rows[:5],
            "independent_recheck_2048x8_bc": recheck_bc,
            "independent_recheck_2048x8_jt": recheck_jt,
            "obs_ene_given_c_bc": round(obs_ene_cond, 5),
            "p_rank": round(p_rank_k4, 5),
            "p_holdout": round(p_hold_k4, 5),
            "survived_global_01": bool((p_rank_k4 <= 0.01) and (p_hold_k4 <= 0.01)),
        },
    }
    out_path = SPARSE_DIR / "stage2_wide_smc_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 2 (Wide SMC w=4..16, 288 models) complete in {elapsed} s -> {out_path}")
    print(f"  Power (N=72, 2/map, q99): TwoText SMC O1={gate_smc_99['conj_tpr']:.3f} ({gate_smc_99['conj_hits']}/72, rec={out['model_recovery_acc']['two_text_smc_o1']:.3f}) "
          f"| KeyOnly O1={gate_ko1_99['conj_tpr']:.3f} (McNemar p={mcn_ko1['mcnemar_exact_p']:.4g}) "
          f"| KeyOnly O2={gate_ko2_99['conj_tpr']:.3f} (McNemar p={mcn_ko2['mcnemar_exact_p']:.4g})")
    for wb, v in by_width.items():
        print(f"    {wb:10s} (n={v['n']:2d}): SMC={v['smc_conj_q99_hits']}/{v['n']} ({v['smc_conj_q99_tpr']:.3f}, rec={v['smc_recovery_acc']:.3f}, mcse={v['mean_top_mcse_bc']:.2f}) | KO2={v['ko2_conj_q99_hits']}/{v['n']} ({v['ko2_conj_q99_tpr']:.3f})")
    print(f"  K4 Wide 288: top={top_k4['route_label']} {top_k4['variant']} (w<={top_k4['width_ub']}) "
          f"BC={top_k4['log2_p_c_bc']:.2f} (p={p_rank_k4:.4f}) ENE|C,BC={obs_ene_cond:.2f} (p={p_hold_k4:.4f}) "
          f"unresolved={n_k4_unresolved}/288 | recheck2048 BC={recheck_bc['log2_z_unbiased']:.2f}(mcse={recheck_bc['mcse_bits']:.3f}, ESS={recheck_bc['min_ess']:.0f})")


if __name__ == "__main__":
    main()
