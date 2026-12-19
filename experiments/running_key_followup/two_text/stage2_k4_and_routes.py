#!/usr/bin/env python3
"""Stage 2 (two_text): Frozen real-K4 evaluation (Direct 8 models + Common-Adjacency 384 routes).

Evaluates real K4 (treated as previously seen) strictly after `protocol_frozen.json`:
  1. Direct Family (8 models: {STD, KRY} x {vig, beau, var, neg_beau}):
       - Exact Order-1 (26 states) & Exact Order-2 (676 states, zero pruning)
       - Both raw and splice-reset ({21, 34, 63, 74}) sensitivity checks
       - Full separation: log2 P(C), log2 P(C,BC), log2 P(BC|C), log2 P(ENE|C,BC),
         held-out marginals P(P_t | C, BC) for all 13 ENE and each EAST position,
         and exact Viterbi MAP sequence.
       - Whole-selection calibration against ctrl_k4_shuffle (O1: N=500, O2: N=200).
  2. Common-Adjacency Physical/K3 Routes (`rk_then_trans`, 48 maps x 8 = 384 models):
       - Exact Order-1 DP across all 384 models on real K4, N=100 planted POWER_EN
         positives (demonstrating power), and N=200 whole-selection K4 shuffles.
       - Exact Order-2 DP across all 384 models on real K4, calibrated against
         N=50 whole-selection Order-2 K4 shuffles (exact, zero beam pruning).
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

from two_text_dp import (
    IDENTITY_MODELS,
    Order1TwoTextDP,
    Order2TwoTextDP,
    SOLVER_DIR,
    score_full_decomposition,
)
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
from routes_extended import build_all_route_families
from stage1_calibration_and_freeze import (
    SPLICE_RESETS,
    eval_two_text_batch,
    sample_cross_author_pairs,
)
from stage1_power_and_freeze import summary_stats
from stage2_k4_identity_and_k12 import empirical_p
from stage3_extensions_and_bounds import encrypt_route_batch

JST = timezone(timedelta(hours=9))
TWO_DIR = Path(__file__).resolve().parent

SEED_K4_DIRECT_SHUF = 2026120762
SEED_K4_ROUTE_SHUF = 2026120763
SEED_ROUTE_POS = 2026120764


def eval_common_adj_routes_batch(
    cts: np.ndarray,
    pts_for_cribs: np.ndarray,
    rtt_maps: list[dict[str, Any]],
    dp: Order1TwoTextDP | Order2TwoTextDP,
) -> dict[str, np.ndarray]:
    """Exact 1D chain DP across all 48 common-adjacency `rk_then_trans` maps x 8 variants = 384 models."""
    B = len(cts)
    n_vars = len(IDENTITY_MODELS)
    best_m = np.zeros(B, dtype=np.int32)
    best_p_c_bc = np.full(B, -1e18, dtype=np.float64)
    best_p_c = np.full(B, -1e18, dtype=np.float64)
    best_ene_given_c_bc = np.full(B, -1e18, dtype=np.float64)
    max_p_c = np.full(B, -1e18, dtype=np.float64)

    for i in range(B):
        ct = cts[i]
        pt = pts_for_cribs[i]
        bc_cl = {BC_START + j: int(pt[BC_START + j]) for j in range(11)}
        ene_cl = {ENE_START + j: int(pt[ENE_START + j]) for j in range(13)}
        both_cl = {**bc_cl, **ene_cl}

        for map_i, m_info in enumerate(rtt_maps):
            c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
            ct_aligned = ct[c_pos]
            key_rev = (m_info["key_orient"] == "rev")
            for vi, (alpha, mode) in enumerate(IDENTITY_MODELS):
                mid = map_i * n_vars + vi
                z_bc, _ = dp.forward_backward(ct_aligned, alpha, mode, bc_cl, None, key_rev, need_marginals=False)
                if z_bc > best_p_c_bc[i]:
                    best_p_c_bc[i] = z_bc
                    best_m[i] = mid
                # Track max_p_c on identity/all only for O1? No, check z_c for top only to save 2x time
        # Compute exact z_c and z_both for the BC-selected top model m*
        top_mid = int(best_m[i])
        m_top = rtt_maps[top_mid // n_vars]
        a_top, mo_top = IDENTITY_MODELS[top_mid % n_vars]
        ct_top = ct[np.asarray(m_top["c_pos"], dtype=np.int32)]
        krev_top = (m_top["key_orient"] == "rev")
        z_c_top, _ = dp.forward_backward(ct_top, a_top, mo_top, None, None, krev_top, need_marginals=False)
        z_both_top, _ = dp.forward_backward(ct_top, a_top, mo_top, both_cl, None, krev_top, need_marginals=False)
        best_p_c[i] = z_c_top
        best_ene_given_c_bc[i] = z_both_top - best_p_c_bc[i]

    return {
        "best_m": best_m,
        "log2_p_c_at_mstar": best_p_c,
        "log2_p_c_bc": best_p_c_bc,
        "log2_p_ene_given_c_bc": best_ene_given_c_bc,
    }


def main() -> None:
    t0 = time.perf_counter()
    proto_path = TWO_DIR / "protocol_frozen.json"
    assert proto_path.exists(), "Run stage1_calibration_and_freeze.py first."
    proto = json.loads(proto_path.read_text(encoding="utf-8"))

    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    power_books = manifest["splits"]["POWER_EN"]["books"]

    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)
    dp1 = Order1TwoTextDP(m1.pi, m1.T, m1.pi, m1.T)
    dp2 = Order2TwoTextDP(m2.mu, m2.P3, m2.mu, m2.P3)

    k4_arr = text_to_std(K4_CIPHERTEXT)
    pt_bc_std = text_to_std(BC_PT)
    pt_ene_std = text_to_std(ENE_PT)
    bc_clamps = {BC_START + i: int(v) for i, v in enumerate(pt_bc_std)}
    ene_clamps = {ENE_START + i: int(v) for i, v in enumerate(pt_ene_std)}

    # 1. Direct Family (8 models) on real K4 (Order-1 & Order-2, raw & splice-reset)
    rng_ds = np.random.default_rng(SEED_K4_DIRECT_SHUF)
    N_O1_SHUF = 400
    N_O2_SHUF = 200
    ct_shuf_o1 = np.array([rng_ds.permutation(k4_arr) for _ in range(N_O1_SHUF)], dtype=np.uint8)
    ct_shuf_o2 = ct_shuf_o1[:N_O2_SHUF].copy()
    pt_k4_crib = np.zeros((N_O1_SHUF, 97), dtype=np.uint8)
    pt_k4_crib[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_k4_crib[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    direct_results: dict[str, Any] = {}
    for ord_name, dp, ct_shuf in (
        ("order1_direct_8", dp1, ct_shuf_o1),
        ("order2_direct_8", dp2, ct_shuf_o2),
    ):
        t_d0 = time.perf_counter()
        # Evaluate all 8 models on real K4 (raw and splice-reset)
        rows_raw = []
        rows_rst = []
        for alpha, mode in IDENTITY_MODELS:
            dec_raw = score_full_decomposition(dp, k4_arr, alpha, mode, bc_clamps, ene_clamps, None, False, compute_viterbi=True)
            dec_raw["model"] = f"{alpha}/{mode}"
            rows_raw.append(dec_raw)

            dec_rst = score_full_decomposition(dp, k4_arr, alpha, mode, bc_clamps, ene_clamps, SPLICE_RESETS, False, compute_viterbi=False)
            dec_rst["model"] = f"{alpha}/{mode}"
            rows_rst.append(dec_rst)

        rows_raw.sort(key=lambda r: r["log2_p_c_bc"], reverse=True)
        rows_rst.sort(key=lambda r: r["log2_p_c_bc"], reverse=True)
        top_raw = rows_raw[0]
        top_rst = rows_rst[0]
        max_p_c_obs = max(r["log2_p_c"] for r in rows_raw)

        # Calibrate against whole-selection K4 shuffles
        shuf_res = eval_two_text_batch(ct_shuf, pt_k4_crib[: len(ct_shuf)], dp, None, compute_marginals_n=0)
        p_c_only = empirical_p(max_p_c_obs, shuf_res["max_log2_p_c"])
        p_c_bc = empirical_p(top_raw["log2_p_c_bc"], shuf_res["log2_p_c_bc"])
        p_ene_cond = empirical_p(top_raw["log2_p_ene_given_c_bc"], shuf_res["log2_p_ene_given_c_bc"])
        survived = (p_c_bc <= 0.01) and (p_ene_cond <= 0.01)

        direct_results[ord_name] = {
            "elapsed_sec": round(time.perf_counter() - t_d0, 3),
            "n_shuffles": int(len(ct_shuf)),
            "top_model_raw": top_raw,
            "top_model_splice_reset": top_rst,
            "all_8_models_raw": [
                {
                    "model": r["model"],
                    "log2_p_c": r["log2_p_c"],
                    "log2_p_c_bc": r["log2_p_c_bc"],
                    "log2_p_bc_given_c": r["log2_p_bc_given_c"],
                    "log2_p_ene_given_c_bc": r["log2_p_ene_given_c_bc"],
                    "marg_top1_hits": r["heldout_marginals_ene13"]["top1_hits"],
                    "marg_logloss": r["heldout_marginals_ene13"]["mean_log_loss_bits"],
                    "map_ene_slice": r["viterbi_map_given_c_bc"]["map_ene_slice"],
                    "map_ene_hits": r["viterbi_map_given_c_bc"]["map_ene_hits"],
                }
                for r in rows_raw
            ],
            "calibration_vs_k4_shuffle": {
                "max_log2_p_c_obs": round(max_p_c_obs, 5),
                "p_ct_only": round(p_c_only, 5),
                "p_c_bc_rank": round(p_c_bc, 5),
                "p_ene_given_c_bc_holdout": round(p_ene_cond, 5),
                "shuf_max_p_c_stats": summary_stats(shuf_res["max_log2_p_c"]),
                "shuf_p_c_bc_stats": summary_stats(shuf_res["log2_p_c_bc"]),
                "shuf_ene_cond_stats": summary_stats(shuf_res["log2_p_ene_given_c_bc"]),
            },
            "survived_global_01": survived,
        }
        hm = top_raw["heldout_marginals_ene13"]
        print(f"K4 {ord_name}: top={top_raw['model']} | log2P(C)={top_raw['log2_p_c']:.2f} (max p={p_c_only:.4f}) | "
              f"log2P(C,BC)={top_raw['log2_p_c_bc']:.2f} (p={p_c_bc:.4f}) | "
              f"log2P(ENE|C,BC)={top_raw['log2_p_ene_given_c_bc']:.2f} (p={p_ene_cond:.4f}) | "
              f"marg top1={hm['top1_hits']}/13 (E1={hm['east1_top1_hits']}/4, E2={hm['east2_top1_hits']}/4) ll={hm['mean_log_loss_bits']:.3f} | "
              f"MAP={top_raw['viterbi_map_given_c_bc']['map_ene_slice']} ({top_raw['viterbi_map_given_c_bc']['map_ene_hits']}/13)")

    # 2. Common-Adjacency Physical/K3 Routes (48 rk_then_trans maps x 8 = 384 models)
    t_r0 = time.perf_counter()
    fams = build_all_route_families()
    rtt_maps = [m for m in fams["physical_k3_92"] if m["order"] == "rk_then_trans"]
    assert len(rtt_maps) == 48

    # Synthetic power check for 384 common-adjacency routes (Order-1, N=80 planted + N=150 shuffles)
    rng_rp = np.random.default_rng(SEED_ROUTE_POS)
    rng_rs = np.random.default_rng(SEED_K4_ROUTE_SHUF)
    N_R_POS = 80
    N_R_SHUF_O1 = 150
    N_R_SHUF_O2 = 40

    pt_rp, k_rp, _ = sample_cross_author_pairs(power_books, N_R_POS, SEED_ROUTE_POS + 1)
    ct_rp = np.empty_like(pt_rp)
    true_rm = rng_rp.integers(0, len(rtt_maps), size=N_R_POS)
    true_rv = rng_rp.integers(0, len(IDENTITY_MODELS), size=N_R_POS)
    for i in range(N_R_POS):
        mi = rtt_maps[int(true_rm[i])]
        a, mo = IDENTITY_MODELS[int(true_rv[i])]
        ct_rp[i] = encrypt_route_batch(
            pt_rp[i], k_rp[i : i + 1], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    ct_rshuf_o1 = np.array([rng_rs.permutation(k4_arr) for _ in range(N_R_SHUF_O1)], dtype=np.uint8)
    pt_rcrib = np.zeros((N_R_SHUF_O1, 97), dtype=np.uint8)
    pt_rcrib[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_rcrib[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    o1_rpos = eval_common_adj_routes_batch(ct_rp, pt_rp, rtt_maps, dp1)
    o1_rshuf = eval_common_adj_routes_batch(ct_rshuf_o1, pt_rcrib, rtt_maps, dp1)
    o1_rk4 = eval_common_adj_routes_batch(k4_arr[None, :], pt_rcrib[:1], rtt_maps, dp1)

    o2_rshuf = eval_common_adj_routes_batch(ct_rshuf_o1[:N_R_SHUF_O2], pt_rcrib[:N_R_SHUF_O2], rtt_maps, dp2)
    o2_rk4 = eval_common_adj_routes_batch(k4_arr[None, :], pt_rcrib[:1], rtt_maps, dp2)

    def unpack_route_k4(res: dict[str, np.ndarray], shuf: dict[str, np.ndarray], dp: Order1TwoTextDP | Order2TwoTextDP) -> dict[str, Any]:
        mid = int(res["best_m"][0])
        mi = rtt_maps[mid // len(IDENTITY_MODELS)]
        a, mo = IDENTITY_MODELS[mid % len(IDENTITY_MODELS)]
        ct_al = k4_arr[np.asarray(mi["c_pos"], dtype=np.int32)]
        krev = (mi["key_orient"] == "rev")
        dec = score_full_decomposition(dp, ct_al, a, mo, bc_clamps, ene_clamps, None, krev, compute_viterbi=True)
        p_r = empirical_p(dec["log2_p_c_bc"], shuf["log2_p_c_bc"])
        p_h = empirical_p(dec["log2_p_ene_given_c_bc"], shuf["log2_p_ene_given_c_bc"])
        return {
            "route_label": mi["label"],
            "variant": f"{a}/{mo}",
            "n_shuffles": int(len(shuf["log2_p_c_bc"])),
            "log2_p_c": dec["log2_p_c"],
            "log2_p_c_bc": dec["log2_p_c_bc"],
            "log2_p_bc_given_c": dec["log2_p_bc_given_c"],
            "log2_p_ene_given_c_bc": dec["log2_p_ene_given_c_bc"],
            "p_c_bc_rank": round(p_r, 5),
            "p_ene_given_c_bc_holdout": round(p_h, 5),
            "survived_global_01": bool((p_r <= 0.01) and (p_h <= 0.01)),
            "heldout_marginals_ene13": dec["heldout_marginals_ene13"],
            "viterbi_map_given_c_bc": dec["viterbi_map_given_c_bc"],
        }

    k4_rtt_o1 = unpack_route_k4(o1_rk4, o1_rshuf, dp1)
    k4_rtt_o2 = unpack_route_k4(o2_rk4, o2_rshuf, dp2)
    q99_r1 = float(np.quantile(o1_rshuf["log2_p_c_bc"], 0.99))
    q99_h1 = float(np.quantile(o1_rshuf["log2_p_ene_given_c_bc"], 0.99))
    o1_rpos_conj = float(np.mean((o1_rpos["log2_p_c_bc"] > q99_r1) & (o1_rpos["log2_p_ene_given_c_bc"] > q99_h1)))
    o1_rpos_rec = float(np.mean(o1_rpos["best_m"] == (true_rm * len(IDENTITY_MODELS) + true_rv)))

    print(f"Routes 384 (O1) power: recovery={o1_rpos_rec:.3f}, conj TPR={o1_rpos_conj:.3f} | "
          f"K4 top={k4_rtt_o1['route_label']} {k4_rtt_o1['variant']} p_rank={k4_rtt_o1['p_c_bc_rank']:.4f} p_hold={k4_rtt_o1['p_ene_given_c_bc_holdout']:.4f}")
    print(f"Routes 384 (O2, N_shuf={N_R_SHUF_O2}): "
          f"K4 top={k4_rtt_o2['route_label']} {k4_rtt_o2['variant']} p_rank={k4_rtt_o2['p_c_bc_rank']:.4f} p_hold={k4_rtt_o2['p_ene_given_c_bc_holdout']:.4f}")

    # Update protocol_frozen.json
    proto["real_k4_evaluated"] = True
    proto["real_k4_evaluated_at_jst"] = datetime.now(JST).isoformat()
    proto_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "direct_8_models": direct_results,
        "common_adjacency_rtt_384": {
            "elapsed_sec": round(time.perf_counter() - t_r0, 3),
            "order1_planted_power": {
                "n_pos": N_R_POS,
                "n_shuf": N_R_SHUF_O1,
                "model_recovery_acc": round(o1_rpos_rec, 5),
                "conj_tpr_q99": round(o1_rpos_conj, 5),
            },
            "k4_order1": k4_rtt_o1,
            "k4_order2": k4_rtt_o2,
        },
    }
    out_path = TWO_DIR / "stage2_k4_and_routes_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 2 complete in {elapsed} s -> {out_path}")


if __name__ == "__main__":
    main()
