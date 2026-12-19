#!/usr/bin/env python3
"""Stage 2 (gap_model): Out-of-sample paired power (exact marginalization vs fragment-reset)
and held-out plaintext letter marginal prediction on strictly disjoint POWER_EVAL books.

Does NOT evaluate real K4.
Computes on POWER_EVAL (Bronte, Conrad, Thoreau; strictly disjoint from TRAIN_EN & POWER_CAL):
  1. Paired power difference (exact marginalization minus identical-order fragment-reset)
     with exact two-sided McNemar test across:
       - Combined 736 physical/K3 models (RTT + TTR)
       - Stratified RTT-only (384 models) and TTR-only (352 models)
       - TTR sub-strata by `frac_adj_bc` (`adj_zero`, `adj_partial`, `adj_high`)
         and `gap_stratum` (`short_gaps_2_3` vs `no_short_gaps`)
       - Sculpture-grounded manual sparse family (`manual_sculpture_sparse`, 256 models)
     for BOTH Order-1 and Order-2 stationary Markov chains.
  2. Strict separation of threshold-calibration shuffles (N=500) vs held-out evaluation
     shuffles (N=500) + LOO FPR verification.
  3. Held-out plaintext letter marginal prediction P(P_p | O_BC, C_p) using ONLY BC and
     held-out ciphertext (ZERO holdout plaintext input), reporting log-loss, top-1,
     coverage & selective accuracy at tau in {0.15, 0.25, 0.40, 0.50}, broken down by
     distance to BC (dist==1 vs dist>=4).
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
from scipy.stats import binomtest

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
    text_to_std,
)
from routes_extended import build_all_route_families
from stage1_power_and_freeze import IDENTITY_MODELS
from stage1_sim_and_centering import (
    compute_null_route_means,
    evaluate_family_batch,
    load_power_subsplit,
    loo_and_heldout_gate_eval,
)
from stage3_extensions_and_bounds import encrypt_route_batch

JST = timezone(timedelta(hours=9))
GAP_DIR = Path(__file__).resolve().parent

SEED_EVAL_POS = 2026120731
SEED_EVAL_CAL_SHUF = 2026120732
SEED_EVAL_TEST_SHUF = 2026120733


def mcnemar_exact(mask_a: np.ndarray, mask_b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing paired binary detections mask_a vs mask_b."""
    a_only = int(np.sum(mask_a & (~mask_b)))
    b_only = int(np.sum((~mask_a) & mask_b))
    n_disc = a_only + b_only
    pval = float(binomtest(a_only, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    delta = float(np.mean(mask_a) - np.mean(mask_b))
    return {
        "n_total": int(len(mask_a)),
        "marg_hits": int(np.sum(mask_a)),
        "reset_hits": int(np.sum(mask_b)),
        "marg_only": a_only,
        "reset_only": b_only,
        "delta_tpr": round(delta, 5),
        "mcnemar_exact_p": round(pval, 6),
    }


def compare_paired(
    ct_pos: np.ndarray,
    ct_cal_shuf: np.ndarray,
    ct_eval_shuf: np.ndarray,
    maps: list[dict[str, Any]],
    model: Order1MarkovModel | Order2MarkovModel,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
    use_centering: bool,
    true_map_indices: np.ndarray | None = None,
    true_model_ids: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    off_m = compute_null_route_means(maps, model, "marginal", n_mc=4000) if use_centering else None
    off_r = compute_null_route_means(maps, model, "reset", n_mc=4000) if use_centering else None

    pos_m = evaluate_family_batch(ct_pos, maps, model, pt_bc, pt_ene, "marginal", off_m)
    cal_m = evaluate_family_batch(ct_cal_shuf, maps, model, pt_bc, pt_ene, "marginal", off_m)
    ev_m = evaluate_family_batch(ct_eval_shuf, maps, model, pt_bc, pt_ene, "marginal", off_m)
    gate_m = loo_and_heldout_gate_eval(pos_m, cal_m, ev_m, alpha_q=0.99)

    pos_r = evaluate_family_batch(ct_pos, maps, model, pt_bc, pt_ene, "reset", off_r)
    cal_r = evaluate_family_batch(ct_cal_shuf, maps, model, pt_bc, pt_ene, "reset", off_r)
    ev_r = evaluate_family_batch(ct_eval_shuf, maps, model, pt_bc, pt_ene, "reset", off_r)
    gate_r = loo_and_heldout_gate_eval(pos_r, cal_r, ev_r, alpha_q=0.99)

    mask_m_conj = gate_m.pop("_pos_conj_mask")
    mask_m_rank = gate_m.pop("_pos_rank_mask")
    mask_r_conj = gate_r.pop("_pos_conj_mask")
    mask_r_rank = gate_r.pop("_pos_rank_mask")

    paired_conj = mcnemar_exact(mask_m_conj, mask_r_conj)
    paired_rank = mcnemar_exact(mask_m_rank, mask_r_rank)
    delta_auc_rank = round(
        gate_m["single_rank_gate"]["auc_vs_eval_shuf"] - gate_r["single_rank_gate"]["auc_vs_eval_shuf"], 5
    )
    delta_auc_hold = round(
        gate_m["single_holdout_gate"]["auc_vs_eval_shuf"] - gate_r["single_holdout_gate"]["auc_vs_eval_shuf"], 5
    )

    out: dict[str, Any] = {
        "marginal": gate_m,
        "reset": gate_r,
        "paired_diff": {
            "conjunction_gate": paired_conj,
            "single_rank_gate": paired_rank,
            "delta_auc_rank": delta_auc_rank,
            "delta_auc_holdout": delta_auc_hold,
        },
    }

    if true_model_ids is not None:
        out["model_recovery_acc"] = {
            "marginal": round(float(np.mean(pos_m["best_m"] == true_model_ids)), 5),
            "reset": round(float(np.mean(pos_r["best_m"] == true_model_ids)), 5),
        }

    # Stratified breakdown by topology if true_map_indices provided
    if true_map_indices is not None:
        strata: dict[str, Any] = {}
        for field in ("adj_stratum", "gap_stratum"):
            vals = sorted({maps[int(mi)]["topology"][field] for mi in true_map_indices})
            strata[field] = {}
            for v in vals:
                idx = np.array([maps[int(mi)]["topology"][field] == v for mi in true_map_indices], dtype=bool)
                if int(np.sum(idx)) == 0:
                    continue
                strata[field][v] = {
                    "n": int(np.sum(idx)),
                    "conjunction": mcnemar_exact(mask_m_conj[idx], mask_r_conj[idx]),
                    "single_rank": mcnemar_exact(mask_m_rank[idx], mask_r_rank[idx]),
                }
        out["strata"] = strata

    return out, pos_m, pos_r


def benchmark_marginal_prediction(
    ct_batch: np.ndarray,
    best_m: np.ndarray,
    maps: list[dict[str, Any]],
    model: Order2MarkovModel,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
    n_eval: int = 200,
) -> dict[str, Any]:
    """Evaluate held-out ENE plaintext letter marginals using ONLY BC + held-out CT."""
    n_vars = len(IDENTITY_MODELS)
    N = min(n_eval, len(ct_batch))
    log_losses = []
    top1_hits_all = 0
    total_letters = 0
    adj_hits, adj_total = 0, 0
    far_hits, far_total = 0, 0
    taus = (0.15, 0.25, 0.40, 0.50)
    cov_counts = {t: 0 for t in taus}
    cov_hits = {t: 0 for t in taus}

    for i in range(N):
        mid = int(best_m[i])
        map_i = mid // n_vars
        vi = mid % n_vars
        m_info = maps[map_i]
        alpha, cmode = IDENTITY_MODELS[vi]
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        c_bc = ct_batch[i, c_pos[BC_START:BC_END]]
        c_ene = ct_batch[i, c_pos[ENE_START:ENE_END]]
        kp_bc = k_pos[BC_START:BC_END]
        kp_ene = k_pos[ENE_START:ENE_END]

        obs_k_bc = recover_key_signed(c_bc, pt_bc, alpha, cmode, 0)
        res = predict_holdout_marginals(
            model, obs_k_bc, kp_bc, c_ene, kp_ene, pt_ene, alpha, cmode, taus=taus
        )
        log_losses.append(res["mean_log_loss_bits"])
        top1_hits_all += res["marginal_top1_hits"]
        total_letters += res["n_letters"]
        for t in taus:
            s = res["selective"][f"tau_{t:.2f}"]
            cov_counts[t] += s["covered"]
            cov_hits[t] += s["correct"]
        # Re-check per-letter adjacency split (dist==1 vs dist>=4)
        # Recompute quickly via distances from res
        for j, d in enumerate(res["min_dist_to_bc"]):
            if d == 1:
                adj_total += 1
            elif d >= 4:
                far_total += 1

    # Also compute exact top-1 hit rate specifically on dist==1 vs dist>=4 letters
    adj_hits_exact, adj_tot_exact = 0, 0
    far_hits_exact, far_tot_exact = 0, 0
    all_keys = np.arange(model.A, dtype=np.uint8)
    for i in range(N):
        mid = int(best_m[i])
        m_info = maps[mid // n_vars]
        alpha, cmode = IDENTITY_MODELS[mid % n_vars]
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        obs_k_bc = recover_key_signed(ct_batch[i, c_pos[BC_START:BC_END]], pt_bc, alpha, cmode, 0)
        kp_bc = k_pos[BC_START:BC_END]
        kp_ene = k_pos[ENE_START:ENE_END]
        c_ene = ct_batch[i, c_pos[ENE_START:ENE_END]]
        for j in range(len(kp_ene)):
            d = int(np.min(np.abs(kp_bc - int(kp_ene[j]))))
            if d == 1 or d >= 4:
                k_post = model.key_posterior_single(obs_k_bc, kp_bc, int(kp_ene[j]))
                from rk_core import decrypt_signed
                p_for_k = decrypt_signed(np.full(26, int(c_ene[j]), dtype=np.uint8), all_keys, alpha, cmode, 0)
                p_post = np.zeros(26, dtype=np.float64)
                p_post[p_for_k] = k_post
                hit = int(int(np.argmax(p_post)) == int(pt_ene[j]))
                if d == 1:
                    adj_tot_exact += 1
                    adj_hits_exact += hit
                else:
                    far_tot_exact += 1
                    far_hits_exact += hit

    return {
        "n_instances": N,
        "total_letters": total_letters,
        "mean_log_loss_bits": round(float(np.mean(log_losses)), 5),
        "marginal_top1_hits": top1_hits_all,
        "marginal_top1_rate": round(top1_hits_all / total_letters, 5),
        "by_distance_to_bc": {
            "dist_1_adjacent": {
                "hits": adj_hits_exact,
                "total": adj_tot_exact,
                "top1_rate": round(adj_hits_exact / adj_tot_exact, 5) if adj_tot_exact else None,
            },
            "dist_ge_4_far": {
                "hits": far_hits_exact,
                "total": far_tot_exact,
                "top1_rate": round(far_hits_exact / far_tot_exact, 5) if far_tot_exact else None,
            },
        },
        "selective": {
            f"tau_{t:.2f}": {
                "covered": cov_counts[t],
                "total": total_letters,
                "coverage": round(cov_counts[t] / total_letters, 5),
                "correct": cov_hits[t],
                "selective_accuracy": round(cov_hits[t] / cov_counts[t], 5) if cov_counts[t] else None,
            }
            for t in taus
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    proto = json.loads((GAP_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    use_centering = proto["chosen_centering_rule"] == "null_centered"
    print(f"Loaded frozen protocol: chosen_centering_rule={proto['chosen_centering_rule']}")

    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    eval_texts, eval_books = load_power_subsplit(manifest_path, "POWER_EVAL")

    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)

    fams = build_all_route_families()
    maps_92 = fams["physical_k3_92"]
    rtt_maps = [m for m in maps_92 if m["order"] == "rk_then_trans"]
    ttr_maps = [m for m in maps_92 if m["order"] == "trans_then_rk"]
    manual_maps = fams["manual_sculpture_sparse"]

    N_RTT = 400
    N_TTR = 400
    N_MANUAL = 300
    N_CAL_SHUF = 500
    N_EVAL_SHUF = 500

    rng_p = np.random.default_rng(SEED_EVAL_POS)
    rng_sc = np.random.default_rng(SEED_EVAL_CAL_SHUF)
    rng_se = np.random.default_rng(SEED_EVAL_TEST_SHUF)

    pt_template = rng_p.integers(0, 26, size=97, dtype=np.uint8)
    pt_bc = text_to_std(BC_PT)
    pt_ene = text_to_std(ENE_PT)
    pt_template[BC_START:BC_END] = pt_bc
    pt_template[ENE_START:ENE_END] = pt_ene
    k4_arr = text_to_std(K4_CIPHERTEXT)

    eval_keys = sample_disjoint_passages(eval_texts, N_RTT + N_TTR + N_MANUAL, 97, seed=SEED_EVAL_POS, stride=110)
    keys_rtt = eval_keys[:N_RTT]
    keys_ttr = eval_keys[N_RTT : N_RTT + N_TTR]
    keys_man = eval_keys[N_RTT + N_TTR :]

    def plant_pool(keys: np.ndarray, pool: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        B = len(keys)
        cts = np.empty((B, 97), dtype=np.uint8)
        m_idx = rng_p.integers(0, len(pool), size=B)
        v_idx = rng_p.integers(0, len(IDENTITY_MODELS), size=B)
        for i in range(B):
            m_info = pool[int(m_idx[i])]
            alpha, cmode = IDENTITY_MODELS[int(v_idx[i])]
            cts[i] = encrypt_route_batch(
                pt_template,
                keys[i : i + 1],
                np.asarray(m_info["c_pos"], dtype=np.int32),
                np.asarray(m_info["k_pos"], dtype=np.int32),
                alpha,
                cmode,
            )[0]
        true_ids = m_idx * len(IDENTITY_MODELS) + v_idx
        return cts, m_idx, true_ids

    ct_rtt, rtt_midx, rtt_ids = plant_pool(keys_rtt, rtt_maps)
    ct_ttr, ttr_midx, ttr_ids = plant_pool(keys_ttr, ttr_maps)
    ct_man, man_midx, man_ids = plant_pool(keys_man, manual_maps)
    ct_cal_shuf = np.array([rng_sc.permutation(k4_arr) for _ in range(N_CAL_SHUF)], dtype=np.uint8)
    ct_eval_shuf = np.array([rng_se.permutation(k4_arr) for _ in range(N_EVAL_SHUF)], dtype=np.uint8)

    paired_results: dict[str, Any] = {}
    o2_ttr_pos_m: dict[str, np.ndarray] | None = None
    o2_rtt_pos_m: dict[str, np.ndarray] | None = None
    o2_shuf_ttr_m: dict[str, np.ndarray] | None = None

    for ord_name, model in (("order1", m1), ("order2", m2)):
        res_rtt, pm_rtt, _ = compare_paired(
            ct_rtt, ct_cal_shuf, ct_eval_shuf, rtt_maps, model, pt_bc, pt_ene, use_centering, rtt_midx, rtt_ids
        )
        res_ttr, pm_ttr, _ = compare_paired(
            ct_ttr, ct_cal_shuf, ct_eval_shuf, ttr_maps, model, pt_bc, pt_ene, use_centering, ttr_midx, ttr_ids
        )
        res_mix, _, _ = compare_paired(
            np.concatenate([ct_rtt, ct_ttr], axis=0), ct_cal_shuf, ct_eval_shuf, maps_92, model, pt_bc, pt_ene, use_centering
        )
        res_man, _, _ = compare_paired(
            ct_man, ct_cal_shuf, ct_eval_shuf, manual_maps, model, pt_bc, pt_ene, use_centering, man_midx, man_ids
        )
        paired_results[ord_name] = {
            "rtt_only_384": res_rtt,
            "ttr_only_352": res_ttr,
            "mixed_736": res_mix,
            "manual_sculpture_sparse_256": res_man,
        }
        if ord_name == "order2":
            o2_ttr_pos_m = pm_ttr
            o2_rtt_pos_m = pm_rtt
            off_m_ttr = compute_null_route_means(ttr_maps, m2, "marginal", n_mc=4000) if use_centering else None
            o2_shuf_ttr_m = evaluate_family_batch(ct_eval_shuf[:200], ttr_maps, m2, pt_bc, pt_ene, "marginal", off_m_ttr)

        print(f"=== {ord_name.upper()} PAIRED POWER (POWER_EVAL, centering={use_centering}) ===")
        for fname, r in paired_results[ord_name].items():
            pc = r["paired_diff"]["conjunction_gate"]
            pr = r["paired_diff"]["single_rank_gate"]
            print(f"  {fname:28s} | Conj: marg={pc['marg_hits']}/{pc['n_total']} vs reset={pc['reset_hits']}/{pc['n_total']} "
                  f"(delta={pc['delta_tpr']:+.4f}, McNemar p={pc['mcnemar_exact_p']:.4g}) | "
                  f"Rank dAUC={r['paired_diff']['delta_auc_rank']:+.4f} Hold dAUC={r['paired_diff']['delta_auc_holdout']:+.4f}")

    # Held-out plaintext letter marginal prediction (Order-2 exact marginalizer, ZERO holdout PT input)
    assert o2_ttr_pos_m is not None and o2_rtt_pos_m is not None and o2_shuf_ttr_m is not None
    marg_pred = {
        "ttr_planted_power_eval": benchmark_marginal_prediction(ct_ttr, o2_ttr_pos_m["best_m"], ttr_maps, m2, pt_bc, pt_ene, n_eval=200),
        "rtt_planted_power_eval": benchmark_marginal_prediction(ct_rtt, o2_rtt_pos_m["best_m"], rtt_maps, m2, pt_bc, pt_ene, n_eval=200),
        "ttr_k4_shuffle_null": benchmark_marginal_prediction(ct_eval_shuf[:200], o2_shuf_ttr_m["best_m"], ttr_maps, m2, pt_bc, pt_ene, n_eval=200),
    }
    print("=== HELD-OUT PLAINTEXT LETTER MARGINALS (Order-2, ZERO holdout PT input) ===")
    for k, v in marg_pred.items():
        print(f"  {k:24s} | logloss={v['mean_log_loss_bits']:.4f} b/c | top1={v['marginal_top1_rate']:.4f} "
              f"| dist1={v['by_distance_to_bc']['dist_1_adjacent']} | tau0.25={v['selective']['tau_0.25']}")

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "chosen_centering_rule": proto["chosen_centering_rule"],
        "eval_books": [b["title"] for b in eval_books],
        "denominators": {
            "N_RTT": N_RTT,
            "N_TTR": N_TTR,
            "N_MANUAL": N_MANUAL,
            "N_CAL_SHUF": N_CAL_SHUF,
            "N_EVAL_SHUF": N_EVAL_SHUF,
        },
        "paired_power": paired_results,
        "heldout_plaintext_marginals_order2": marg_pred,
    }
    out_path = GAP_DIR / "stage2_paired_power_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 2 complete in {elapsed} s -> {out_path}")


if __name__ == "__main__":
    main()
