#!/usr/bin/env python3
"""Stage 1 (sparse_routes): Freeze protocol + Exact VE Tier (`w <= 2`, 64 models)
balanced power benchmark, paired key-only comparison, and real-K4 evaluation.

Evaluates all 8 `w <= 2` TTR maps x 8 variants = 64 models EXACTLY using `exact_ve.py`:
  1. Writes `protocol_frozen.json` strictly BEFORE real-K4 evaluation.
  2. Balanced synthetic positives on POWER_EVAL (N=160: 20 per each of the 8 maps)
     vs separate N_CAL=160 and N_EVAL=160 K4 shuffles (+ LOO FPR).
  3. Paired comparison on the EXACT same 160 positives & 320 shuffles against:
       - Key-only Order-1 exact marginalizer (`gap_model`)
       - Key-only Order-2 exact marginalizer (`gap_model`)
     with exact two-sided McNemar test.
  4. Real-K4 exact evaluation (no_crib, BC, joint, per-letter ENE marginals) +
     same-input independent check via SMC (`Np=1024, R=6`).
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
from pathlib import Path
import time
from typing import Any

import numpy as np

from exact_ve import (
    build_two_text_factor_graph,
    exact_ve_log2_z,
    score_route_exact_ve,
)
from experiments.carter_rk_routes.routes import build_route_catalog
from graph_complexity import connected_components, eliminate_order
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
    recover_key_signed,
    text_to_std,
)
from smc_estimator import smc_estimate_log2_z
from stage1_calibration_and_freeze import heldout_gate_metrics, sample_cross_author_pairs
from stage1_power_and_freeze import summary_stats
from stage1_sim_and_centering import evaluate_family_batch, load_power_subsplit
from stage2_k4_identity_and_k12 import empirical_p
from stage2_paired_power_and_marginals import mcnemar_exact
from stage3_extensions_and_bounds import encrypt_route_batch
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
SPARSE_DIR = Path(__file__).resolve().parent

SEED_EXACT_POS = 2026120791
SEED_EXACT_CAL = 2026120792
SEED_EXACT_EVAL = 2026120793


def precompute_orders_for_map(
    k_pos: list[int],
    clamps: set[int],
) -> list[tuple[list[int], list[int]]]:
    from graph_complexity import build_ttr_adj
    adj = build_ttr_adj(k_pos, clamps)
    comps = connected_components(adj)
    out = []
    for comp in comps:
        cset = set(comp)
        sub = {u: (adj[u] & cset) for u in comp}
        w_mf, ord_mf = eliminate_order(sub, "min_fill")
        w_md, ord_md = eliminate_order(sub, "min_degree")
        out.append((comp, ord_mf if w_mf <= w_md else ord_md))
    return out


def eval_exact_w2_batch(
    cts: np.ndarray,
    pts_for_cribs: np.ndarray,
    w2_maps: list[dict[str, Any]],
    m1: Order1MarkovModel,
    r_tabs: dict[tuple[str, str], np.ndarray],
    orders_bc: list[list[tuple[list[int], list[int]]]],
    orders_jt: list[list[tuple[list[int], list[int]]]],
) -> dict[str, np.ndarray]:
    B = len(cts)
    n_vars = len(IDENTITY_MODELS)
    best_m = np.zeros(B, dtype=np.int32)
    best_p_c_bc = np.full(B, -1e18, dtype=np.float64)
    best_ene_cond = np.full(B, -1e18, dtype=np.float64)

    for i in range(B):
        ct = cts[i]
        pt = pts_for_cribs[i]
        bc_cl = {BC_START + j: int(pt[BC_START + j]) for j in range(11)}
        ene_cl = {ENE_START + j: int(pt[ENE_START + j]) for j in range(13)}
        both_cl = {**bc_cl, **ene_cl}

        for mi, m_info in enumerate(w2_maps):
            c_pos = m_info["c_pos"]
            k_pos = m_info["k_pos"]
            for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
                R = r_tabs[(alpha, mode)]
                cb, ub, pb = build_two_text_factor_graph(ct, c_pos, k_pos, m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
                zb, _ = exact_ve_log2_z(ub, pb, 26, max_width=2, precomputed_orders=orders_bc[mi])
                sc_bc = cb + zb
                if sc_bc > best_p_c_bc[i]:
                    best_p_c_bc[i] = sc_bc
                    best_m[i] = mi * n_vars + vi

        top_mid = int(best_m[i])
        mi_t = top_mid // n_vars
        a_t, mo_t = IDENTITY_MODELS[top_mid % n_vars]
        m_t = w2_maps[mi_t]
        cj, uj, pj = build_two_text_factor_graph(
            ct, m_t["c_pos"], m_t["k_pos"], m1.pi, m1.T, m1.pi, m1.T, r_tabs[(a_t, mo_t)], both_cl
        )
        zj, _ = exact_ve_log2_z(uj, pj, 26, max_width=2, precomputed_orders=orders_jt[mi_t])
        best_ene_cond[i] = (cj + zj) - best_p_c_bc[i]

    return {"best_m": best_m, "log2_p_c_bc": best_p_c_bc, "log2_p_ene_given_c_bc": best_ene_cond}


def eval_key_only_on_maps(
    cts: np.ndarray,
    pts_for_cribs: np.ndarray,
    maps: list[dict[str, Any]],
    model: Order1MarkovModel | Order2MarkovModel,
) -> dict[str, np.ndarray]:
    """Key-only exact gap marginalizer on identical maps & per-instance cribs."""
    B = len(cts)
    n_vars = len(IDENTITY_MODELS)
    best_m = np.zeros(B, dtype=np.int32)
    best_r = np.full(B, -1e18, dtype=np.float64)
    best_h = np.full(B, -1e18, dtype=np.float64)

    for mi, m_info in enumerate(maps):
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        c_bc = cts[:, c_pos[BC_START:BC_END]]
        c_ene = cts[:, c_pos[ENE_START:ENE_END]]
        p_bc = pts_for_cribs[:, BC_START:BC_END]
        p_ene = pts_for_cribs[:, ENE_START:ENE_END]
        kp_bc = k_pos[BC_START:BC_END]
        kp_ene = k_pos[ENE_START:ENE_END]
        for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
            k_bc = recover_key_signed(c_bc, p_bc, alpha, mode, 0)
            s_bc = model.log_prob_marginal_batch(k_bc, kp_bc)
            better = s_bc > best_r
            if np.any(better):
                idx = np.where(better)[0]
                k_ene = recover_key_signed(c_ene[idx], p_ene[idx], alpha, mode, 0)
                s_h = model.conditional_holdout_batch(k_bc[idx], kp_bc, k_ene, kp_ene, mode="marginal")
                best_r[idx] = s_bc[idx]
                best_m[idx] = mi * n_vars + vi
                best_h[idx] = s_h
    return {"best_m": best_m, "t_rank": best_r, "t_holdout": best_h}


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
    ttr_maps = [m for m in cat["unique_maps"] if m["order"] == "trans_then_rk"]
    w2_maps = [m for m in ttr_maps if width_by_label[m["label"]] <= 2]
    wide_maps = [m for m in ttr_maps if width_by_label[m["label"]] > 2]
    assert len(w2_maps) == 8 and len(wide_maps) == 36

    # Freeze protocol_frozen.json BEFORE any real K4 evaluation
    spec_sha = hashlib.sha256((SPARSE_DIR / "SPEC.md").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    proto = {
        "frozen_at_jst": datetime.now(JST).isoformat(),
        "spec_sha256": spec_sha,
        "exact_w2_tier": {"maps": len(w2_maps), "models": len(w2_maps) * 8, "labels": [m["label"] for m in w2_maps]},
        "wide_smc_tier": {"maps": len(wide_maps), "models": len(wide_maps) * 8},
        "smc_resolution_policy": {"mcse_max_bits": 1.5, "ess_min_req": 25.0},
        "real_k4_evaluated": False,
    }
    proto_path = SPARSE_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")

    # Precompute exact elimination orders for all 8 w<=2 maps
    bc_set = set(range(BC_START, BC_END))
    jt_set = bc_set | set(range(ENE_START, ENE_END))
    orders_bc = [precompute_orders_for_map(m["k_pos"], bc_set) for m in w2_maps]
    orders_jt = [precompute_orders_for_map(m["k_pos"], jt_set) for m in w2_maps]

    # Balanced synthetic positives (N=160: 20 per each of the 8 w<=2 maps) + N_CAL=160 + N_EVAL=160 shuffles
    N_PER_MAP = 20
    N_POS = len(w2_maps) * N_PER_MAP  # 160
    N_CAL = 160
    N_EVAL = 160

    rng_p = np.random.default_rng(SEED_EXACT_POS)
    rng_c = np.random.default_rng(SEED_EXACT_CAL)
    rng_e = np.random.default_rng(SEED_EXACT_EVAL)

    pt_pos, k_pos_arr, _ = sample_cross_author_pairs(eval_books, N_POS, SEED_EXACT_POS + 1)
    true_m_idx = np.repeat(np.arange(len(w2_maps)), N_PER_MAP)
    true_v_idx = rng_p.integers(0, len(IDENTITY_MODELS), size=N_POS)
    true_ids = true_m_idx * len(IDENTITY_MODELS) + true_v_idx

    ct_pos = np.empty_like(pt_pos)
    for i in range(N_POS):
        mi = w2_maps[int(true_m_idx[i])]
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

    # Run Exact VE Two-Text (Order-1) on positives, cal shuffles, eval shuffles
    t_ve0 = time.perf_counter()
    ve_pos = eval_exact_w2_batch(ct_pos, pt_pos, w2_maps, m1, r_tabs, orders_bc, orders_jt)
    ve_cal = eval_exact_w2_batch(ct_cal, pt_k4_crib, w2_maps, m1, r_tabs, orders_bc, orders_jt)
    ve_ev = eval_exact_w2_batch(ct_eval, pt_k4_crib, w2_maps, m1, r_tabs, orders_bc, orders_jt)
    ve_time = round(time.perf_counter() - t_ve0, 3)

    # Paired key-only Order-1 & Order-2 on the EXACT same ciphertexts
    ko1_pos = eval_key_only_on_maps(ct_pos, pt_pos, w2_maps, m1)
    ko1_cal = eval_key_only_on_maps(ct_cal, pt_k4_crib, w2_maps, m1)
    ko1_ev = eval_key_only_on_maps(ct_eval, pt_k4_crib, w2_maps, m1)

    ko2_pos = eval_key_only_on_maps(ct_pos, pt_pos, w2_maps, m2)
    ko2_cal = eval_key_only_on_maps(ct_cal, pt_k4_crib, w2_maps, m2)
    ko2_ev = eval_key_only_on_maps(ct_eval, pt_k4_crib, w2_maps, m2)

    gate_ve = heldout_gate_metrics(ve_pos["log2_p_c_bc"], ve_pos["log2_p_ene_given_c_bc"], ve_cal["log2_p_c_bc"], ve_cal["log2_p_ene_given_c_bc"], ve_ev["log2_p_c_bc"], ve_ev["log2_p_ene_given_c_bc"])
    gate_ko1 = heldout_gate_metrics(ko1_pos["t_rank"], ko1_pos["t_holdout"], ko1_cal["t_rank"], ko1_cal["t_holdout"], ko1_ev["t_rank"], ko1_ev["t_holdout"])
    gate_ko2 = heldout_gate_metrics(ko2_pos["t_rank"], ko2_pos["t_holdout"], ko2_cal["t_rank"], ko2_cal["t_holdout"], ko2_ev["t_rank"], ko2_ev["t_holdout"])

    # Paired McNemar (Two-Text VE O1 vs Key-Only O1 and Key-Only O2)
    ve_mask = (ve_pos["log2_p_c_bc"] > gate_ve["thr_r"]) & (ve_pos["log2_p_ene_given_c_bc"] > gate_ve["thr_h"])
    ko1_mask = (ko1_pos["t_rank"] > gate_ko1["thr_r"]) & (ko1_pos["t_holdout"] > gate_ko1["thr_h"])
    ko2_mask = (ko2_pos["t_rank"] > gate_ko2["thr_r"]) & (ko2_pos["t_holdout"] > gate_ko2["thr_h"])
    mcn_vs_ko1 = mcnemar_exact(ve_mask, ko1_mask)
    mcn_vs_ko2 = mcnemar_exact(ve_mask, ko2_mask)

    # Real K4 Exact VE evaluation across all 64 w<=2 models
    bc_cl = {BC_START + i: int(v) for i, v in enumerate(pt_bc_std)}
    ene_cl = {ENE_START + i: int(v) for i, v in enumerate(pt_ene_std)}
    k4_rows = []
    for mi, m_info in enumerate(w2_maps):
        for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
            dec = score_route_exact_ve(
                k4_arr, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T,
                r_tabs[(alpha, mode)], bc_cl, ene_cl, max_width=2, compute_marginals=False
            )
            k4_rows.append({"route_label": m_info["label"], "variant": f"{alpha}/{mode}", "map_idx": mi, "var_idx": vi, **dec})
    k4_rows.sort(key=lambda r: r["log2_p_c_bc"], reverse=True)
    top_k4 = k4_rows[0]

    # Full marginals + same-input independent SMC check on top_k4
    m_top = w2_maps[top_k4["map_idx"]]
    a_top, mo_top = IDENTITY_MODELS[top_k4["var_idx"]]
    top_k4_full = score_route_exact_ve(
        k4_arr, m_top["c_pos"], m_top["k_pos"], m1.pi, m1.T, m1.pi, m1.T,
        r_tabs[(a_top, mo_top)], bc_cl, ene_cl, max_width=2, compute_marginals=True
    )
    cb_t, ub_t, pb_t = build_two_text_factor_graph(
        k4_arr, m_top["c_pos"], m_top["k_pos"], m1.pi, m1.T, m1.pi, m1.T, r_tabs[(a_top, mo_top)], bc_cl
    )
    indep_smc_check = smc_estimate_log2_z(cb_t, ub_t, pb_t, n_particles=1024, n_repeats=6, seed=99999)

    all_shuf_r = np.concatenate([ve_cal["log2_p_c_bc"], ve_ev["log2_p_c_bc"]])
    all_shuf_h = np.concatenate([ve_cal["log2_p_ene_given_c_bc"], ve_ev["log2_p_ene_given_c_bc"]])
    p_rank_k4 = empirical_p(top_k4["log2_p_c_bc"], all_shuf_r)
    p_hold_k4 = empirical_p(top_k4["log2_p_ene_given_c_bc"], all_shuf_h)

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "ve_batch_elapsed_sec": ve_time,
        "denominators": {"N_POS": N_POS, "N_PER_MAP": N_PER_MAP, "N_CAL_SHUF": N_CAL, "N_EVAL_SHUF": N_EVAL},
        "model_recovery_acc": {
            "two_text_ve_o1": round(float(np.mean(ve_pos["best_m"] == true_ids)), 5),
            "key_only_o1": round(float(np.mean(ko1_pos["best_m"] == true_ids)), 5),
            "key_only_o2": round(float(np.mean(ko2_pos["best_m"] == true_ids)), 5),
        },
        "gates_vs_k4_shuffle": {
            "two_text_ve_o1": gate_ve,
            "key_only_o1": gate_ko1,
            "key_only_o2": gate_ko2,
        },
        "paired_mcnemar": {
            "two_text_ve_o1_vs_key_only_o1": mcn_vs_ko1,
            "two_text_ve_o1_vs_key_only_o2": mcn_vs_ko2,
        },
        "k4_exact_w2": {
            "n_shuffles": int(len(all_shuf_r)),
            "top_model": top_k4["route_label"] + " " + top_k4["variant"],
            "top_full_decomposition": top_k4_full,
            "top5_models": [{k: r[k] for k in ("route_label", "variant", "log2_p_c", "log2_p_c_bc", "log2_p_ene_given_c_bc")} for r in k4_rows[:5]],
            "p_rank": round(p_rank_k4, 5),
            "p_holdout": round(p_hold_k4, 5),
            "survived_global_01": bool((p_rank_k4 <= 0.01) and (p_hold_k4 <= 0.01)),
            "same_input_independent_smc_check": indep_smc_check,
        },
    }
    out_path = SPARSE_DIR / "stage1_exact_w2_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 1 (Exact VE w<=2, 64 models) complete in {elapsed} s -> {out_path}")
    print(f"  Power (N=160, 20/map): TwoText VE O1={gate_ve['conj_tpr']:.3f} ({gate_ve['conj_hits']}/160, rec={out['model_recovery_acc']['two_text_ve_o1']:.3f}) "
          f"| KeyOnly O1={gate_ko1['conj_tpr']:.3f} (McNemar p={mcn_vs_ko1['mcnemar_exact_p']:.4g}) "
          f"| KeyOnly O2={gate_ko2['conj_tpr']:.3f} (McNemar p={mcn_vs_ko2['mcnemar_exact_p']:.4g})")
    print(f"  K4 Exact w<=2: top={out['k4_exact_w2']['top_model']} log2P(C,BC)={top_k4['log2_p_c_bc']:.2f} (p={p_rank_k4:.4f}) "
          f"ENE|C,BC={top_k4['log2_p_ene_given_c_bc']:.2f} (p={p_hold_k4:.4f}) "
          f"marg={top_k4_full['heldout_marginals_ene13']['top1_hits']}/13 ({top_k4_full['heldout_marginals_ene13']['mean_log_loss_bits']:.3f} b/c)")
    print(f"  Same-input independent SMC check: exact={top_k4['log2_p_c_bc']:.2f} vs smc={indep_smc_check['log2_z_unbiased']:.2f} (mcse={indep_smc_check['mcse_bits']:.3f})")


if __name__ == "__main__":
    main()
