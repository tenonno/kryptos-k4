#!/usr/bin/env python3
"""Stage 3 (gap_model): Single frozen real-K4 evaluation + synthetic extra-crib power curves.

1. Evaluates real K4 ONCE (treated as previously seen) under the frozen protocol
   from `protocol_frozen.json` across:
     - `physical_k3_92` (736 models; plus stratified RTT-only 384 and TTR-only 352)
     - `manual_sculpture_sparse` (256 models, only after Stage 2 synthetic power check)
   for BOTH Order-1 and Order-2 (exact marginalization and identical fragment-reset),
   calibrated against N=1,000 exact whole-selection K4 shuffles.
   Outputs conditional joint holdout scores AND held-out plaintext letter marginal
   predictions P(P_p | O_BC(m*), C_p) using ZERO holdout plaintext input.
2. Runs purely synthetic extra-crib power curves on POWER_EVAL for TTR-only (352 models)
   with k_extra in {0, 4, 8, 12, 16, 24, 36}, comparing:
     - `contiguous_extra` (extra crib letters in a contiguous plaintext block)
     - `scattered_extra` (extra crib letters scattered uniformly over unknown positions)
   for BOTH Order-2 exact marginalization and identical fragment-reset.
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

from markov_marginal import (
    Order1MarkovModel,
    Order2MarkovModel,
    SOLVER_DIR,
    predict_holdout_marginals,
)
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
    sample_disjoint_passages,
    std_to_text,
    text_to_std,
)
from routes_extended import build_all_route_families
from stage1_power_and_freeze import IDENTITY_MODELS, summary_stats
from stage1_sim_and_centering import (
    compute_null_route_means,
    evaluate_family_batch,
    load_power_subsplit,
    loo_and_heldout_gate_eval,
)
from stage2_k4_identity_and_k12 import empirical_p
from stage3_extensions_and_bounds import encrypt_route_batch

JST = timezone(timedelta(hours=9))
GAP_DIR = Path(__file__).resolve().parent

SEED_K4_SHUF = 2026120741
SEED_EXTRA_POS = 2026120742
SEED_EXTRA_CAL = 2026120743
SEED_EXTRA_EVAL = 2026120744


def eval_k4_family(
    k4_arr: np.ndarray,
    ct_shuf: np.ndarray,
    maps: list[dict[str, Any]],
    model: Order1MarkovModel | Order2MarkovModel,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
    score_mode: str,
    use_centering: bool,
) -> dict[str, Any]:
    offsets = compute_null_route_means(maps, model, score_mode, n_mc=4000) if use_centering else None
    k4_res = evaluate_family_batch(k4_arr[None, :], maps, model, pt_bc, pt_ene, score_mode, offsets)
    shuf_res = evaluate_family_batch(ct_shuf, maps, model, pt_bc, pt_ene, score_mode, offsets)

    n_vars = len(IDENTITY_MODELS)
    top_mid = int(k4_res["best_m"][0])
    m_info = maps[top_mid // n_vars]
    alpha, cmode = IDENTITY_MODELS[top_mid % n_vars]
    c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
    k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)

    c_bc = k4_arr[c_pos[BC_START:BC_END]]
    c_ene = k4_arr[c_pos[ENE_START:ENE_END]]
    kp_bc = k_pos[BC_START:BC_END]
    kp_ene = k_pos[ENE_START:ENE_END]
    obs_k_bc = recover_key_signed(c_bc, pt_bc, alpha, cmode, 0)
    obs_k_ene = recover_key_signed(c_ene, pt_ene, alpha, cmode, 0)

    obs_rank = float(k4_res["t_rank"][0])
    obs_hold = float(k4_res["t_holdout"][0])
    p_rank = empirical_p(obs_rank, shuf_res["t_rank"])
    p_hold = empirical_p(obs_hold, shuf_res["t_holdout"])

    # Held-out plaintext letter marginal predictions (ZERO holdout plaintext input)
    marg_pred = predict_holdout_marginals(
        model, obs_k_bc, kp_bc, c_ene, kp_ene, pt_ene, alpha, cmode
    )

    return {
        "num_models": len(maps) * n_vars,
        "score_mode": score_mode,
        "top_model": {
            "route_label": m_info["label"],
            "order": m_info["order"],
            "variant": f"{alpha}/{cmode}",
            "topology": m_info["topology"],
            "implied_key_bc_sorted": std_to_text(obs_k_bc[np.argsort(kp_bc)]),
            "implied_key_ene_sorted": std_to_text(obs_k_ene[np.argsort(kp_ene)]),
        },
        "obs_t_rank_log2p": round(obs_rank, 5),
        "obs_t_holdout_cond_log2p": round(obs_hold, 5),
        "n_shuffles": int(len(ct_shuf)),
        "p_rank": round(p_rank, 5),
        "p_holdout": round(p_hold, 5),
        "survived_global_01": bool((p_rank <= 0.01) and (p_hold <= 0.01)),
        "shuf_t_rank_stats": summary_stats(shuf_res["t_rank"]),
        "shuf_t_holdout_stats": summary_stats(shuf_res["t_holdout"]),
        "heldout_plaintext_marginals": marg_pred,
    }


def evaluate_extra_crib_batch(
    ct_batch: np.ndarray,
    maps: list[dict[str, Any]],
    model: Order2MarkovModel,
    rank_idx: np.ndarray,
    pt_rank: np.ndarray,
    ene_idx: np.ndarray,
    pt_ene: np.ndarray,
    score_mode: str,
) -> dict[str, np.ndarray]:
    B = ct_batch.shape[0]
    n_vars = len(IDENTITY_MODELS)
    best_rank = np.full(B, -1e18, dtype=np.float64)
    best_m = np.zeros(B, dtype=np.int32)
    best_hold = np.full(B, -1e18, dtype=np.float64)
    fn_r = model.log_prob_marginal_batch if score_mode == "marginal" else model.log_prob_reset_batch

    for map_i, m_info in enumerate(maps):
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        c_r = ct_batch[:, c_pos[rank_idx]]
        c_e = ct_batch[:, c_pos[ene_idx]]
        kp_r = k_pos[rank_idx]
        kp_e = k_pos[ene_idx]
        for vi, (alpha, cmode) in enumerate(IDENTITY_MODELS):
            mid = map_i * n_vars + vi
            k_r = recover_key_signed(c_r, pt_rank[None, :], alpha, cmode, 0)
            s_r = fn_r(k_r, kp_r)
            better = s_r > best_rank
            if np.any(better):
                idx = np.where(better)[0]
                k_e = recover_key_signed(c_e[idx], pt_ene[None, :], alpha, cmode, 0)
                s_h = model.conditional_holdout_batch(k_r[idx], kp_r, k_e, kp_e, mode=score_mode)
                best_rank[idx] = s_r[idx]
                best_m[idx] = mid
                best_hold[idx] = s_h
    return {"best_m": best_m, "t_rank": best_rank, "t_holdout": best_hold}


def run_extra_crib_curves(
    m2: Order2MarkovModel,
    ttr_maps: list[dict[str, Any]],
    eval_texts: list[str],
) -> dict[str, Any]:
    """Synthetic-only extra-crib power curves on TTR (352 models): contiguous vs scattered."""
    t0 = time.perf_counter()
    N_POS = 250
    N_CAL = 250
    N_EVAL = 250
    rng_p = np.random.default_rng(SEED_EXTRA_POS)
    rng_c = np.random.default_rng(SEED_EXTRA_CAL)
    rng_e = np.random.default_rng(SEED_EXTRA_EVAL)

    pt_template = rng_p.integers(0, 26, size=97, dtype=np.uint8)
    pt_bc = text_to_std(BC_PT)
    pt_ene = text_to_std(ENE_PT)
    pt_template[BC_START:BC_END] = pt_bc
    pt_template[ENE_START:ENE_END] = pt_ene
    k4_arr = text_to_std(K4_CIPHERTEXT)

    # Disjoint synthetic passages from POWER_EVAL (offset stride=130)
    keys = sample_disjoint_passages(eval_texts, N_POS, 97, seed=SEED_EXTRA_POS, stride=130)
    m_idx = rng_p.integers(0, len(ttr_maps), size=N_POS)
    v_idx = rng_p.integers(0, len(IDENTITY_MODELS), size=N_POS)
    ct_pos = np.empty((N_POS, 97), dtype=np.uint8)
    for i in range(N_POS):
        m_info = ttr_maps[int(m_idx[i])]
        alpha, cmode = IDENTITY_MODELS[int(v_idx[i])]
        ct_pos[i] = encrypt_route_batch(
            pt_template,
            keys[i : i + 1],
            np.asarray(m_info["c_pos"], dtype=np.int32),
            np.asarray(m_info["k_pos"], dtype=np.int32),
            alpha,
            cmode,
        )[0]

    ct_cal = np.array([rng_c.permutation(k4_arr) for _ in range(N_CAL)], dtype=np.uint8)
    ct_ev = np.array([rng_e.permutation(k4_arr) for _ in range(N_EVAL)], dtype=np.uint8)

    bc_base = list(range(BC_START, BC_END))
    ene_idx = np.arange(ENE_START, ENE_END, dtype=np.int32)
    unknown_pool = [i for i in range(97) if not (ENE_START <= i < ENE_END) and not (BC_START <= i < BC_END)]
    # Contiguous extra order: extend rightward from 74..96 (23 chars), then leftward from 62..34 (29 chars)
    contig_order = list(range(74, 97)) + list(range(62, 33, -1))
    # Scattered extra order: deterministic uniform permutation of unknown_pool
    scattered_order = list(rng_p.permutation(unknown_pool))

    extra_counts = [0, 4, 8, 12, 16, 24, 36]
    curves: dict[str, list[dict[str, Any]]] = {"contiguous_extra": [], "scattered_extra": []}

    for geom_name, pool_order in (("contiguous_extra", contig_order), ("scattered_extra", scattered_order)):
        for k_ext in extra_counts:
            rank_idx = np.array(sorted(bc_base + pool_order[:k_ext]), dtype=np.int32)
            pt_rank = pt_template[rank_idx]

            row: dict[str, Any] = {
                "k_extra": k_ext,
                "total_rank_crib_len": int(len(rank_idx)),
                "total_known_len": int(len(rank_idx) + len(ene_idx)),
            }
            for smode in ("marginal", "reset"):
                p_res = evaluate_extra_crib_batch(ct_pos, ttr_maps, m2, rank_idx, pt_rank, ene_idx, pt_ene, smode)
                c_res = evaluate_extra_crib_batch(ct_cal, ttr_maps, m2, rank_idx, pt_rank, ene_idx, pt_ene, smode)
                e_res = evaluate_extra_crib_batch(ct_ev, ttr_maps, m2, rank_idx, pt_rank, ene_idx, pt_ene, smode)
                gate = loo_and_heldout_gate_eval(p_res, c_res, e_res, alpha_q=0.99)
                gate.pop("_pos_conj_mask")
                gate.pop("_pos_rank_mask")
                row[smode] = {
                    "single_rank_tpr": gate["single_rank_gate"]["pos_tpr"],
                    "single_rank_auc": gate["single_rank_gate"]["auc_vs_eval_shuf"],
                    "conj_tpr": gate["conjunction_gate"]["pos_tpr"],
                    "conj_eval_fpr": gate["conjunction_gate"]["eval_shuf_fpr"],
                }
            curves[geom_name].append(row)
            print(f"  ExtraCribs {geom_name:16s} +{k_ext:2d} (rank={len(rank_idx):2d}, tot={len(rank_idx)+13:2d}) | "
                  f"marg conj={row['marginal']['conj_tpr']:.3f} (rank={row['marginal']['single_rank_tpr']:.3f}) | "
                  f"reset conj={row['reset']['conj_tpr']:.3f} (rank={row['reset']['single_rank_tpr']:.3f})")

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "denominators": {"N_POS": N_POS, "N_CAL_SHUF": N_CAL, "N_EVAL_SHUF": N_EVAL},
        "curves": curves,
    }


def main() -> None:
    t0 = time.perf_counter()
    proto_path = GAP_DIR / "protocol_frozen.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    use_centering = proto["chosen_centering_rule"] == "null_centered"

    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    eval_texts, _ = load_power_subsplit(manifest_path, "POWER_EVAL")

    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)

    fams = build_all_route_families()
    maps_92 = fams["physical_k3_92"]
    rtt_maps = [m for m in maps_92 if m["order"] == "rk_then_trans"]
    ttr_maps = [m for m in maps_92 if m["order"] == "trans_then_rk"]
    manual_maps = fams["manual_sculpture_sparse"]

    k4_arr = text_to_std(K4_CIPHERTEXT)
    pt_bc = text_to_std(BC_PT)
    pt_ene = text_to_std(ENE_PT)

    N_K4_SHUF = 1000
    rng_s = np.random.default_rng(SEED_K4_SHUF)
    ct_shuf = np.array([rng_s.permutation(k4_arr) for _ in range(N_K4_SHUF)], dtype=np.uint8)

    k4_eval: dict[str, Any] = {}
    for ord_name, model in (("order1", m1), ("order2", m2)):
        k4_eval[ord_name] = {}
        for fam_name, mpool in (
            ("mixed_736", maps_92),
            ("rtt_only_384", rtt_maps),
            ("ttr_only_352", ttr_maps),
            ("manual_sculpture_sparse_256", manual_maps),
        ):
            k4_eval[ord_name][fam_name] = {
                "marginal": eval_k4_family(k4_arr, ct_shuf, mpool, model, pt_bc, pt_ene, "marginal", use_centering),
                "reset": eval_k4_family(k4_arr, ct_shuf, mpool, model, pt_bc, pt_ene, "reset", use_centering),
            }
            rm = k4_eval[ord_name][fam_name]["marginal"]
            print(f"  K4 {ord_name} {fam_name:28s} (marg): top={rm['top_model']['route_label']} {rm['top_model']['variant']} "
                  f"p_rank={rm['p_rank']:.4f} p_hold={rm['p_holdout']:.4f} "
                  f"marg_top1={rm['heldout_plaintext_marginals']['marginal_top1_hits']}/13 "
                  f"logloss={rm['heldout_plaintext_marginals']['mean_log_loss_bits']:.3f}")

    # Run synthetic-only extra-crib power curves
    print("=== SYNTHETIC EXTRA-CRIB POWER CURVES (TTR-only 352, Order-2) ===")
    extra_curves = run_extra_crib_curves(m2, ttr_maps, eval_texts)

    # Update protocol_frozen.json with real_k4_evaluated=True (preserving original freeze timestamp)
    proto["real_k4_evaluated"] = True
    proto["real_k4_evaluated_at_jst"] = datetime.now(JST).isoformat()
    proto_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "chosen_centering_rule": proto["chosen_centering_rule"],
        "n_k4_shuffles": N_K4_SHUF,
        "k4_evaluation_previously_seen": k4_eval,
        "extra_crib_power_curves_synthetic": extra_curves,
    }
    out_path = GAP_DIR / "stage3_k4_and_extra_cribs_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 3 complete in {elapsed} s -> {out_path}")


if __name__ == "__main__":
    main()
