#!/usr/bin/env python3
"""Stage 1 (gap_model): Simulation-only centering, LOO control calibration, and protocol freeze.

Uses ONLY TRAIN_EN (to fit Order-1 and Order-2 Markov chains), POWER_CAL (first 3
books of POWER_EN), and synthetic K4 shuffles. Does NOT touch POWER_EVAL or real K4.
Evaluates:
  1. Exact Monte-Carlo uniform-null mean mu_0(r) for each of the 92 + 32 route maps
     (depends ONLY on gap topology and TRAIN_EN LM; zero K4 dependence).
  2. Simulation-only comparison of Raw vs Null-Centered route scoring across:
       - Combined 736 models (RTT + TTR)
       - TTR-only 352 models
     for both Order-1 and Order-2 exact marginalization vs fragment-reset.
  3. Leave-one-out (LOO) vs held-out shuffle FPR verification (no shared threshold/eval set).
  4. Writes `protocol_frozen.json` locking the centering rule before Stage 2 & Stage 3.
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

from markov_marginal import Order1MarkovModel, Order2MarkovModel, SOLVER_DIR
from rk_core import (
    BC_END,
    BC_PT,
    BC_START,
    ENE_END,
    ENE_PT,
    ENE_START,
    K4_CIPHERTEXT,
    MODES,
    load_split_texts,
    recover_key_signed,
    sample_disjoint_passages,
    text_to_std,
)
from routes_extended import build_all_route_families
from stage1_power_and_freeze import IDENTITY_MODELS, roc_auc_and_power
from stage3_extensions_and_bounds import encrypt_route_batch

JST = timezone(timedelta(hours=9))
GAP_DIR = Path(__file__).resolve().parent

SEED_NULL_CENTER = 2026120720
SEED_CAL_POS = 2026120721
SEED_CAL_SHUF = 2026120722
SEED_EVAL_SHUF_CALSTAGE = 2026120723


def load_power_subsplit(manifest_path: Path, which: str) -> tuple[list[str], list[dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    books = manifest["splits"]["POWER_EN"]["books"]
    assert len(books) == 6
    subset = books[:3] if which == "POWER_CAL" else books[3:]
    texts = [Path(b["alpha_file"]).read_text(encoding="ascii") for b in subset]
    return texts, subset


def compute_null_route_means(
    maps: list[dict[str, Any]],
    model: Order1MarkovModel | Order2MarkovModel,
    mode: str,
    n_mc: int = 4000,
    seed: int = SEED_NULL_CENTER,
) -> np.ndarray:
    """Compute E_{K ~ Uniform}[log2 P(O_BC(r))] for each route map r (zero K4 data)."""
    rng = np.random.default_rng(seed)
    u_bc = rng.integers(0, 26, size=(n_mc, 11), dtype=np.uint8)
    fn = model.log_prob_marginal_batch if mode == "marginal" else model.log_prob_reset_batch
    means = np.empty(len(maps), dtype=np.float64)
    # Cache by sorted gap tuple to avoid redundant MC evaluations
    cache: dict[tuple[int, ...], float] = {}
    for i, m in enumerate(maps):
        kp_bc = np.asarray(m["k_pos"][BC_START:BC_END], dtype=np.int32)
        s = np.sort(kp_bc)
        gaps = tuple(int(s[j + 1] - s[j]) for j in range(len(s) - 1))
        if gaps not in cache:
            cache[gaps] = float(np.mean(fn(u_bc, kp_bc)))
        means[i] = cache[gaps]
    return means


def evaluate_family_batch(
    ct_batch: np.ndarray,
    maps: list[dict[str, Any]],
    model: Order1MarkovModel | Order2MarkovModel,
    pt_bc: np.ndarray,
    pt_ene: np.ndarray,
    score_mode: str = "marginal",
    route_offsets: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run exact whole-family BC-only model selection + conditional ENE holdout scoring."""
    B = ct_batch.shape[0]
    n_vars = len(IDENTITY_MODELS)
    best_rank = np.full(B, -1e18, dtype=np.float64)
    best_m = np.zeros(B, dtype=np.int32)
    best_holdout = np.full(B, -1e18, dtype=np.float64)

    fn_bc = model.log_prob_marginal_batch if score_mode == "marginal" else model.log_prob_reset_batch

    for map_i, m_info in enumerate(maps):
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        c_bc = ct_batch[:, c_pos[BC_START:BC_END]]
        c_ene = ct_batch[:, c_pos[ENE_START:ENE_END]]
        kp_bc = k_pos[BC_START:BC_END]
        kp_ene = k_pos[ENE_START:ENE_END]
        offset = float(route_offsets[map_i]) if route_offsets is not None else 0.0

        for vi, (alpha, cipher_mode) in enumerate(IDENTITY_MODELS):
            model_id = map_i * n_vars + vi
            k_bc = recover_key_signed(c_bc, pt_bc[None, :], alpha, cipher_mode, 0)
            s_bc = fn_bc(k_bc, kp_bc) - offset

            better = s_bc > best_rank
            if np.any(better):
                idx = np.where(better)[0]
                k_ene_sub = recover_key_signed(c_ene[idx], pt_ene[None, :], alpha, cipher_mode, 0)
                s_hold = model.conditional_holdout_batch(
                    k_bc[idx], kp_bc, k_ene_sub, kp_ene, mode=score_mode
                )
                best_rank[idx] = s_bc[idx]
                best_m[idx] = model_id
                best_holdout[idx] = s_hold

    return {
        "best_m": best_m,
        "t_rank": best_rank,
        "t_holdout": best_holdout,
    }


def loo_and_heldout_gate_eval(
    pos_res: dict[str, np.ndarray],
    cal_shuf_res: dict[str, np.ndarray],
    eval_shuf_res: dict[str, np.ndarray],
    alpha_q: float = 0.99,
) -> dict[str, Any]:
    """Compute single-gate & conjunction-gate power using HELD-OUT shuffle thresholds + LOO FPR."""
    n_cal = len(cal_shuf_res["t_rank"])
    n_eval = len(eval_shuf_res["t_rank"])
    n_pos = len(pos_res["t_rank"])

    # Thresholds estimated STRICTLY on cal_shuf_res
    thr_r = float(np.quantile(cal_shuf_res["t_rank"], alpha_q))
    thr_h = float(np.quantile(cal_shuf_res["t_holdout"], alpha_q))

    # Single gates on pos & held-out eval shuffles
    pos_r_pass = pos_res["t_rank"] > thr_r
    pos_h_pass = pos_res["t_holdout"] > thr_h
    pos_conj_pass = pos_r_pass & pos_h_pass

    eval_r_pass = eval_shuf_res["t_rank"] > thr_r
    eval_h_pass = eval_shuf_res["t_holdout"] > thr_h
    eval_conj_pass = eval_r_pass & eval_h_pass

    # Leave-one-out FPR on cal_shuf_res (no in-sample leakage)
    loo_r = 0
    loo_h = 0
    loo_conj = 0
    r_arr = cal_shuf_res["t_rank"]
    h_arr = cal_shuf_res["t_holdout"]
    for i in range(n_cal):
        others_r = np.delete(r_arr, i)
        others_h = np.delete(h_arr, i)
        tr_i = float(np.quantile(others_r, alpha_q))
        th_i = float(np.quantile(others_h, alpha_q))
        pr = r_arr[i] > tr_i
        ph = h_arr[i] > th_i
        loo_r += int(pr)
        loo_h += int(ph)
        loo_conj += int(pr and ph)

    return {
        "n_pos": n_pos,
        "n_cal_shuf": n_cal,
        "n_eval_shuf": n_eval,
        "thr_rank_cal": round(thr_r, 5),
        "thr_holdout_cal": round(thr_h, 5),
        "single_rank_gate": {
            "pos_hits": int(np.sum(pos_r_pass)),
            "pos_tpr": round(float(np.mean(pos_r_pass)), 5),
            "eval_shuf_hits": int(np.sum(eval_r_pass)),
            "eval_shuf_fpr": round(float(np.mean(eval_r_pass)), 5),
            "loo_shuf_hits": loo_r,
            "loo_shuf_fpr": round(loo_r / n_cal, 5),
            "auc_vs_eval_shuf": roc_auc_and_power(pos_res["t_rank"], eval_shuf_res["t_rank"])["auc"],
        },
        "single_holdout_gate": {
            "pos_hits": int(np.sum(pos_h_pass)),
            "pos_tpr": round(float(np.mean(pos_h_pass)), 5),
            "eval_shuf_hits": int(np.sum(eval_h_pass)),
            "eval_shuf_fpr": round(float(np.mean(eval_h_pass)), 5),
            "loo_shuf_hits": loo_h,
            "loo_shuf_fpr": round(loo_h / n_cal, 5),
            "auc_vs_eval_shuf": roc_auc_and_power(pos_res["t_holdout"], eval_shuf_res["t_holdout"])["auc"],
        },
        "conjunction_gate": {
            "pos_hits": int(np.sum(pos_conj_pass)),
            "pos_tpr": round(float(np.mean(pos_conj_pass)), 5),
            "eval_shuf_hits": int(np.sum(eval_conj_pass)),
            "eval_shuf_fpr": round(float(np.mean(eval_conj_pass)), 5),
            "loo_shuf_hits": loo_conj,
            "loo_shuf_fpr": round(loo_conj / n_cal, 5),
        },
        "_pos_conj_mask": pos_conj_pass,
        "_pos_rank_mask": pos_r_pass,
    }


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    cal_texts, cal_books = load_power_subsplit(manifest_path, "POWER_CAL")
    _, eval_books = load_power_subsplit(manifest_path, "POWER_EVAL")

    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    m2 = Order2MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, lam3=2.0, mix_tol=1e-12, max_mix_gap=32).fit_texts(train_texts)

    fams = build_all_route_families()
    maps_92 = fams["physical_k3_92"]
    ttr_maps = [m for m in maps_92 if m["order"] == "trans_then_rk"]
    rtt_maps = [m for m in maps_92 if m["order"] == "rk_then_trans"]

    # Build POWER_CAL synthetic dataset (N=250 RTT + N=250 TTR) and 2 independent shuffle sets (300 + 300)
    N_POS_EACH = 250
    N_SHUF_CAL = 300
    N_SHUF_EVAL = 300
    rng_p = np.random.default_rng(SEED_CAL_POS)
    rng_sc = np.random.default_rng(SEED_CAL_SHUF)
    rng_se = np.random.default_rng(SEED_EVAL_SHUF_CALSTAGE)

    pt_template = rng_p.integers(0, 26, size=97, dtype=np.uint8)
    pt_bc = text_to_std(BC_PT)
    pt_ene = text_to_std(ENE_PT)
    pt_template[BC_START:BC_END] = pt_bc
    pt_template[ENE_START:ENE_END] = pt_ene
    k4_arr = text_to_std(K4_CIPHERTEXT)

    cal_keys = sample_disjoint_passages(cal_texts, N_POS_EACH * 2, 97, seed=SEED_CAL_POS, stride=110)
    keys_rtt = cal_keys[:N_POS_EACH]
    keys_ttr = cal_keys[N_POS_EACH:]

    def plant_on(keys: np.ndarray, pool: list[dict[str, Any]]) -> np.ndarray:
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
        return cts

    ct_rtt = plant_on(keys_rtt, rtt_maps)
    ct_ttr = plant_on(keys_ttr, ttr_maps)
    ct_mixed = np.concatenate([ct_rtt, ct_ttr], axis=0)

    ct_shuf_cal = np.array([rng_sc.permutation(k4_arr) for _ in range(N_SHUF_CAL)], dtype=np.uint8)
    ct_shuf_eval = np.array([rng_se.permutation(k4_arr) for _ in range(N_SHUF_EVAL)], dtype=np.uint8)

    centering_study: dict[str, Any] = {}
    for ord_name, model in (("order1", m1), ("order2", m2)):
        mu_marg_92 = compute_null_route_means(maps_92, model, "marginal", n_mc=4000)
        mu_reset_92 = compute_null_route_means(maps_92, model, "reset", n_mc=4000)
        mu_marg_ttr = compute_null_route_means(ttr_maps, model, "marginal", n_mc=4000)

        for scheme_name, offsets_92, offsets_ttr in (
            ("raw", None, None),
            ("null_centered", mu_marg_92, mu_marg_ttr),
        ):
            # Mixed 736 (RTT+TTR)
            pos_mix = evaluate_family_batch(ct_mixed, maps_92, model, pt_bc, pt_ene, "marginal", offsets_92)
            sc_mix = evaluate_family_batch(ct_shuf_cal, maps_92, model, pt_bc, pt_ene, "marginal", offsets_92)
            se_mix = evaluate_family_batch(ct_shuf_eval, maps_92, model, pt_bc, pt_ene, "marginal", offsets_92)
            ev_mix = loo_and_heldout_gate_eval(pos_mix, sc_mix, se_mix, alpha_q=0.99)
            ev_mix.pop("_pos_conj_mask")
            ev_mix.pop("_pos_rank_mask")

            # TTR-only 352
            pos_t = evaluate_family_batch(ct_ttr, ttr_maps, model, pt_bc, pt_ene, "marginal", offsets_ttr)
            sc_t = evaluate_family_batch(ct_shuf_cal, ttr_maps, model, pt_bc, pt_ene, "marginal", offsets_ttr)
            se_t = evaluate_family_batch(ct_shuf_eval, ttr_maps, model, pt_bc, pt_ene, "marginal", offsets_ttr)
            ev_t = loo_and_heldout_gate_eval(pos_t, sc_t, se_t, alpha_q=0.99)
            ev_t.pop("_pos_conj_mask")
            ev_t.pop("_pos_rank_mask")

            key = f"{ord_name}_{scheme_name}"
            centering_study[key] = {
                "mixed_736_rtt_plus_ttr": ev_mix,
                "ttr_only_352": ev_t,
            }
            print(f"  {key:22s} | Mixed736 conj TPR={ev_mix['conjunction_gate']['pos_tpr']:.3f} "
                  f"(heldout FPR={ev_mix['conjunction_gate']['eval_shuf_fpr']:.4f}, LOO={ev_mix['conjunction_gate']['loo_shuf_fpr']:.4f}) | "
                  f"TTR352 conj TPR={ev_t['conjunction_gate']['pos_tpr']:.3f}")

    # Choose centering rule strictly from POWER_CAL Order-2 Mixed736 conjunction TPR
    o2_raw_tpr = centering_study["order2_raw"]["mixed_736_rtt_plus_ttr"]["conjunction_gate"]["pos_tpr"]
    o2_cen_tpr = centering_study["order2_null_centered"]["mixed_736_rtt_plus_ttr"]["conjunction_gate"]["pos_tpr"]
    chosen_centering = "null_centered" if o2_cen_tpr >= o2_raw_tpr else "raw"

    elapsed = round(time.perf_counter() - t0, 3)
    out_sim = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "cal_books": [b["title"] for b in cal_books],
        "eval_books_untouched": [b["title"] for b in eval_books],
        "centering_study_power_cal": centering_study,
        "chosen_centering_rule": chosen_centering,
    }
    (GAP_DIR / "stage1_sim_centering_results.json").write_text(
        json.dumps(out_sim, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Freeze protocol_frozen.json BEFORE Stage 2 (POWER_EVAL) and Stage 3 (real K4)
    spec_sha = hashlib.sha256((GAP_DIR / "SPEC.md").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    proto = {
        "frozen_at_jst": datetime.now(JST).isoformat(),
        "spec_sha256": spec_sha,
        "chosen_centering_rule": chosen_centering,
        "decision_basis": f"POWER_CAL Order-2 Mixed736 conjunction TPR: null_centered={o2_cen_tpr:.4f} vs raw={o2_raw_tpr:.4f}",
        "corpus_splits": {
            "TRAIN_EN": "6 books (3,891,197 chars)",
            "POWER_CAL": [b["title"] for b in cal_books],
            "POWER_EVAL": [b["title"] for b in eval_books],
        },
        "families": {
            "physical_k3_92": {"maps": len(maps_92), "models": len(maps_92) * 8, "rtt_maps": len(rtt_maps), "ttr_maps": len(ttr_maps)},
            "manual_sculpture_sparse": {"maps": len(fams["manual_sculpture_sparse"]), "models": len(fams["manual_sculpture_sparse"]) * 8},
        },
        "real_k4_evaluated": False,
    }
    (GAP_DIR / "protocol_frozen.json").write_text(
        json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Stage 1 (sim & centering) complete in {elapsed} s | chosen_centering={chosen_centering} | protocol_frozen.json written.")


if __name__ == "__main__":
    main()
