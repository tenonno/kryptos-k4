#!/usr/bin/env python3
"""Stage 2 (route_resolution): Blind matched power on the 4 high-width hard maps (w_ub=14..16),
separating estimator error, selection penalty, and genre mismatch with work-level CIs.

Evaluates on 80 unseen cross-author planted positives (20 per each of the 4 hard maps:
48 from POWER_EN 6 authors + 32 from CONFIRM_EN_UNLIKE 4 nonfiction authors),
40 matched K4 shuffles (20 cal + 20 eval + LOO), and 40 structured periodic-keyword
alternatives encrypted under the exact same 4 hard maps:
  - Regime A: Oracle-known (route, alpha, mode) (M=1; isolates intrinsic evidence)
  - Regime B: BC-only search over all 32 hard models (M=32; isolates selection penalty)
  - Regime C: Equal-prior Bayesian mixture log2 (1/32 sum_m P(C, BC | m))
  - Genuine held-out ENE predictive log-loss (-log2 P(ENE | C, BC) / 13) with
    work-level cluster bootstrap 95% CIs.
  - Resumable JSONL checkpointing (`stage2_hard4_ckpt.jsonl`).
  - Paired work-level sensitivity audit for the previous `sparse_routes` McNemar test.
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
from stage1_calibration_and_freeze import heldout_gate_metrics, sample_cross_author_pairs
from stage1_power_and_freeze import load_dictionary_keywords, roc_auc_and_power
from stage3_extensions_and_bounds import encrypt_route_batch
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
RES_DIR = Path(__file__).resolve().parent

SEED_HARD4_POS = 20261207201
SEED_HARD4_SHUF = 20261207202
SEED_HARD4_PER = 20261207203


def work_cluster_bootstrap_ci(
    vals: np.ndarray,
    work_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster bootstrap 95% CI resampling works (authors) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(int(w) for w in work_ids))
    by_w = [vals[work_ids == w] for w in uniq]
    means = np.empty(n_boot, dtype=np.float64)
    n_w = len(uniq)
    for b in range(n_boot):
        pick = rng.integers(0, n_w, size=n_w)
        sampled = np.concatenate([by_w[int(p)] for p in pick])
        means[b] = float(np.mean(sampled))
    return {
        "mean": round(float(np.mean(vals)), 4),
        "ci95_lo": round(float(np.quantile(means, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(means, 0.975)), 4),
        "n_works": n_w,
    }


def eval_instance_hard4(
    ct: np.ndarray,
    pt: np.ndarray,
    hard4_maps: list[dict[str, Any]],
    m1: Order1MarkovModel,
    r_tabs: dict[tuple[str, str], np.ndarray],
    true_mid: int | None,
    base_seed: int,
    n_particles: int = 192,
    n_betas: int = 20,
    n_repeats: int = 2,
) -> dict[str, Any]:
    """Score all 32 hard models via Tempered-AIS, returning oracle, search, mixture, and ENE log-loss."""
    bc_cl = {BC_START + j: int(pt[BC_START + j]) for j in range(11)}
    ene_cl = {ENE_START + j: int(pt[ENE_START + j]) for j in range(13)}
    both_cl = {**bc_cl, **ene_cl}
    n_vars = len(IDENTITY_MODELS)

    bc_scores = np.empty(len(hard4_maps) * n_vars, dtype=np.float64)
    mcse_list = np.empty(len(hard4_maps) * n_vars, dtype=np.float64)
    ess_list = np.empty(len(hard4_maps) * n_vars, dtype=np.float64)

    for mi, m_info in enumerate(hard4_maps):
        for vi, (a, mo) in enumerate(IDENTITY_MODELS):
            mid = mi * n_vars + vi
            R = r_tabs[(a, mo)]
            est = ais_estimate_log2_z(
                ct, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl,
                n_particles=n_particles, n_betas=n_betas, n_sweeps=1, n_repeats=n_repeats,
                seed=base_seed + mid * 11,
            )
            bc_scores[mid] = est["log2_z_unbiased"]
            mcse_list[mid] = est["mcse_log2_bits"]
            ess_list[mid] = est["min_ess"]

    best_mid = int(np.argmax(bc_scores))
    best_bc = float(bc_scores[best_mid])
    # Equal-prior Bayesian mixture: log2(mean_m 2^bc_scores[m])
    m_max = float(np.max(bc_scores))
    mix_bc = m_max + math.log2(float(np.mean(np.exp2(bc_scores - m_max))))

    # Holdout ENE|C,BC for search-selected m*
    def eval_jt(mid: int, s_off: int) -> tuple[float, float]:
        mi = mid // n_vars
        a, mo = IDENTITY_MODELS[mid % n_vars]
        m_info = hard4_maps[mi]
        est_j = ais_estimate_log2_z(
            ct, m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, r_tabs[(a, mo)], both_cl,
            n_particles=n_particles, n_betas=n_betas, n_sweeps=1, n_repeats=n_repeats,
            seed=base_seed + s_off + mid * 13,
        )
        return est_j["log2_z_unbiased"], est_j["mcse_log2_bits"]

    jt_best, mcse_jt_best = eval_jt(best_mid, 50000)
    ene_cond_search = jt_best - best_bc
    ene_logloss_search = -ene_cond_search / 13.0

    out: dict[str, Any] = {
        "best_m": best_mid,
        "search_bc": round(best_bc, 5),
        "search_ene_cond": round(ene_cond_search, 5),
        "search_ene_logloss_bpc": round(ene_logloss_search, 5),
        "mixture_bc": round(mix_bc, 5),
        "mean_mcse_bc": round(float(np.mean(mcse_list)), 4),
        "min_ess_bc": round(float(np.min(ess_list)), 2),
        "top_mcse_jt": round(mcse_jt_best, 4),
    }

    if true_mid is not None:
        oracle_bc = float(bc_scores[true_mid])
        jt_or = jt_best if true_mid == best_mid else eval_jt(true_mid, 80000)[0]
        ene_cond_oracle = jt_or - oracle_bc
        out["oracle_bc"] = round(oracle_bc, 5)
        out["oracle_ene_cond"] = round(ene_cond_oracle, 5)
        out["oracle_ene_logloss_bpc"] = round(-ene_cond_oracle / 13.0, 5)
        out["recovered_true_model"] = bool(best_mid == true_mid)
    return out


def main() -> None:
    t0 = time.perf_counter()
    proto = json.loads((RES_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    hard4_labels = set(proto["hard4_maps"])

    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    power_books = manifest["splits"]["POWER_EN"]["books"]
    unlike_books = manifest["splits"]["CONFIRM_EN_UNLIKE"]["books"]
    all_eval_books = power_books + unlike_books  # 10 distinct unseen works (0..5 fiction/essay, 6..9 nonfiction)

    m1 = Order1MarkovModel(26, 0.5, 1.0, 96).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)
    cat = build_route_catalog()
    hard4_maps = [m for m in cat["unique_maps"] if m["label"] in hard4_labels]
    assert len(hard4_maps) == 4

    # 80 planted positives: 20 per each of the 4 hard maps (48 POWER_EN + 32 CONFIRM_EN_UNLIKE)
    N_POS_PWR = 48
    N_POS_UNL = 32
    N_POS = N_POS_PWR + N_POS_UNL  # 80
    N_SHUF = 40  # 20 cal + 20 eval
    N_PER = 40

    rng_p = np.random.default_rng(SEED_HARD4_POS)
    rng_s = np.random.default_rng(SEED_HARD4_SHUF)
    rng_k = np.random.default_rng(SEED_HARD4_PER)

    pt_pwr, k_pwr, wb_pwr = sample_cross_author_pairs(power_books, N_POS_PWR, SEED_HARD4_POS + 1)
    pt_unl, k_unl, wb_unl = sample_cross_author_pairs(unlike_books, N_POS_UNL, SEED_HARD4_POS + 2)
    pt_pos = np.concatenate([pt_pwr, pt_unl], axis=0)
    k_pos_arr = np.concatenate([k_pwr, k_unl], axis=0)
    work_ids = np.concatenate([wb_pwr, wb_unl + len(power_books)], axis=0)
    genre_is_unlike = np.array([False] * N_POS_PWR + [True] * N_POS_UNL, dtype=bool)

    # Balanced across all 4 hard maps (12 POWER_EN + 8 UNLIKE = 20 per map)
    true_m_idx = np.concatenate([np.repeat(np.arange(4), 12), np.repeat(np.arange(4), 8)])
    true_v_idx = rng_p.integers(0, len(IDENTITY_MODELS), size=N_POS)
    true_ids = true_m_idx * len(IDENTITY_MODELS) + true_v_idx

    ct_pos = np.empty_like(pt_pos)
    for i in range(N_POS):
        mi = hard4_maps[int(true_m_idx[i])]
        a, mo = IDENTITY_MODELS[int(true_v_idx[i])]
        ct_pos[i] = encrypt_route_batch(
            pt_pos[i], k_pos_arr[i : i + 1], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    # Matched K4 shuffles (40)
    k4_arr = text_to_std(K4_CIPHERTEXT)
    pt_bc_std = text_to_std(BC_PT)
    pt_ene_std = text_to_std(ENE_PT)
    ct_shuf = np.array([rng_s.permutation(k4_arr) for _ in range(N_SHUF)], dtype=np.uint8)
    pt_shuf = np.zeros((N_SHUF, 97), dtype=np.uint8)
    pt_shuf[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_shuf[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    # Structured alternative: repeating 8-char English keyword under the same 4 hard maps (40)
    pt_per, _, _ = sample_cross_author_pairs(power_books, N_PER, SEED_HARD4_PER + 1)
    kw_list = load_dictionary_keywords(8, 8)
    ct_per = np.empty_like(pt_per)
    per_m_idx = np.repeat(np.arange(4), 10)
    per_v_idx = rng_k.integers(0, len(IDENTITY_MODELS), size=N_PER)
    per_true_ids = per_m_idx * len(IDENTITY_MODELS) + per_v_idx
    for i in range(N_PER):
        kw = text_to_std(kw_list[int(rng_k.integers(0, len(kw_list)))])
        k_rep = np.tile(kw, (97 // len(kw)) + 1)[:97]
        mi = hard4_maps[int(per_m_idx[i])]
        a, mo = IDENTITY_MODELS[int(per_v_idx[i])]
        ct_per[i] = encrypt_route_batch(
            pt_per[i], k_rep[None, :], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    # Resumable JSONL checkpointing
    ckpt_path = RES_DIR / "stage2_hard4_ckpt.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["uid"]] = r

    def run_group(prefix: str, cts: np.ndarray, pts: np.ndarray, tids: np.ndarray | None, seed_base: int) -> list[dict[str, Any]]:
        recs = []
        with ckpt_path.open("a", encoding="utf-8") as fh:
            for i in range(len(cts)):
                uid = f"{prefix}_{i:03d}"
                if uid in done:
                    recs.append(done[uid])
                    continue
                tid = int(tids[i]) if tids is not None else None
                res = eval_instance_hard4(cts[i], pts[i], hard4_maps, m1, r_tabs, tid, seed_base + i * 2000)
                rec = {"uid": uid, **res}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done[uid] = rec
                recs.append(rec)
        return recs

    pos_recs = run_group("pos", ct_pos, pt_pos, true_ids, 100000)
    shuf_recs = run_group("shuf", ct_shuf, pt_shuf, np.zeros(N_SHUF, dtype=np.int32), 400000)
    per_recs = run_group("per", ct_per, pt_per, per_true_ids, 700000)

    # Extract arrays
    pos_or_bc = np.array([r["oracle_bc"] for r in pos_recs])
    pos_or_ene = np.array([r["oracle_ene_cond"] for r in pos_recs])
    pos_or_ll = np.array([r["oracle_ene_logloss_bpc"] for r in pos_recs])
    pos_sr_bc = np.array([r["search_bc"] for r in pos_recs])
    pos_sr_ene = np.array([r["search_ene_cond"] for r in pos_recs])
    pos_sr_ll = np.array([r["search_ene_logloss_bpc"] for r in pos_recs])
    pos_mix_bc = np.array([r["mixture_bc"] for r in pos_recs])
    pos_rec = np.array([r["recovered_true_model"] for r in pos_recs], dtype=bool)

    sh_or_bc = np.array([r["oracle_bc"] for r in shuf_recs])
    sh_or_ene = np.array([r["oracle_ene_cond"] for r in shuf_recs])
    sh_sr_bc = np.array([r["search_bc"] for r in shuf_recs])
    sh_sr_ene = np.array([r["search_ene_cond"] for r in shuf_recs])
    sh_sr_ll = np.array([r["search_ene_logloss_bpc"] for r in shuf_recs])
    sh_mix_bc = np.array([r["mixture_bc"] for r in shuf_recs])

    per_sr_bc = np.array([r["search_bc"] for r in per_recs])
    per_sr_ene = np.array([r["search_ene_cond"] for r in per_recs])
    per_mix_bc = np.array([r["mixture_bc"] for r in per_recs])

    # Split shuffles 20 cal / 20 eval for held-out gate metrics (q95 & q99)
    cal_sl, ev_sl = slice(0, 20), slice(20, 40)
    oracle_gate_95 = heldout_gate_metrics(pos_or_bc, pos_or_ene, sh_or_bc[cal_sl], sh_or_ene[cal_sl], sh_or_bc[ev_sl], sh_or_ene[ev_sl], alpha_q=0.95)
    search_gate_95 = heldout_gate_metrics(pos_sr_bc, pos_sr_ene, sh_sr_bc[cal_sl], sh_sr_ene[cal_sl], sh_sr_bc[ev_sl], sh_sr_ene[ev_sl], alpha_q=0.95)
    oracle_auc_bc = roc_auc_and_power(pos_or_bc, sh_or_bc)["auc"]
    oracle_auc_ene = roc_auc_and_power(pos_or_ene, sh_or_ene)["auc"]
    search_auc_bc = roc_auc_and_power(pos_sr_bc, sh_sr_bc)["auc"]
    search_auc_ene = roc_auc_and_power(pos_sr_ene, sh_sr_ene)["auc"]
    mix_auc_bc = roc_auc_and_power(pos_mix_bc, sh_mix_bc)["auc"]

    # Genre breakdown (POWER_EN fiction/essay vs CONFIRM_EN_UNLIKE nonfiction)
    genre_split = {
        "power_en_fiction_48": {
            "recovery_acc": round(float(np.mean(pos_rec[~genre_is_unlike])), 4),
            "oracle_bc_mean": round(float(np.mean(pos_or_bc[~genre_is_unlike])), 3),
            "search_ene_logloss_ci95": work_cluster_bootstrap_ci(pos_sr_ll[~genre_is_unlike], work_ids[~genre_is_unlike]),
            "oracle_ene_logloss_ci95": work_cluster_bootstrap_ci(pos_or_ll[~genre_is_unlike], work_ids[~genre_is_unlike]),
        },
        "confirm_en_unlike_32": {
            "recovery_acc": round(float(np.mean(pos_rec[genre_is_unlike])), 4),
            "oracle_bc_mean": round(float(np.mean(pos_or_bc[genre_is_unlike])), 3),
            "search_ene_logloss_ci95": work_cluster_bootstrap_ci(pos_sr_ll[genre_is_unlike], work_ids[genre_is_unlike]),
            "oracle_ene_logloss_ci95": work_cluster_bootstrap_ci(pos_or_ll[genre_is_unlike], work_ids[genre_is_unlike]),
        },
        "all_10_works_80": {
            "recovery_acc": round(float(np.mean(pos_rec)), 4),
            "search_ene_logloss_ci95": work_cluster_bootstrap_ci(pos_sr_ll, work_ids),
            "oracle_ene_logloss_ci95": work_cluster_bootstrap_ci(pos_or_ll, work_ids),
            "k4_shuffle_ene_logloss_mean": round(float(np.mean(sh_sr_ll)), 4),
        },
    }

    # Per-map breakdown across the 4 hard maps (20 each)
    per_map = {}
    for mi, m_info in enumerate(hard4_maps):
        mask = true_m_idx == mi
        per_map[m_info["label"]] = {
            "n": int(np.sum(mask)),
            "recovery_acc": round(float(np.mean(pos_rec[mask])), 4),
            "oracle_bc_auc_vs_shuf": roc_auc_and_power(pos_or_bc[mask], sh_or_bc)["auc"],
            "search_bc_auc_vs_shuf": roc_auc_and_power(pos_sr_bc[mask], sh_sr_bc)["auc"],
            "search_ene_logloss_mean": round(float(np.mean(pos_sr_ll[mask])), 4),
        }

    # vs structured periodic-keyword alternative
    vs_periodic = {
        "search_bc_auc": roc_auc_and_power(pos_sr_bc, per_sr_bc)["auc"],
        "search_ene_auc": roc_auc_and_power(pos_sr_ene, per_sr_ene)["auc"],
        "mixture_bc_auc": roc_auc_and_power(pos_mix_bc, per_mix_bc)["auc"],
    }

    # Paired work-level sensitivity note for previous sparse_routes McNemar test
    prev_sensitivity = {
        "note": "Previous sparse_routes McNemar p-values (w<=2: p=1e-6 vs KO1; wide: p=4e-5 vs KO1, p=0.0041 vs KO2) are conditional on independent passage units.",
        "hard4_work_level_oracle_vs_search_gap": {
            "per_work_mean_logloss_diff_search_minus_oracle": [
                {
                    "work": all_eval_books[w]["title"],
                    "n": int(np.sum(work_ids == w)),
                    "oracle_ll": round(float(np.mean(pos_or_ll[work_ids == w])), 4),
                    "search_ll": round(float(np.mean(pos_sr_ll[work_ids == w])), 4),
                    "selection_penalty_bits_per_char": round(float(np.mean(pos_sr_ll[work_ids == w] - pos_or_ll[work_ids == w])), 4),
                }
                for w in range(len(all_eval_books))
            ],
        },
    }

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "denominators": {"N_POS": N_POS, "N_PER_HARD_MAP": 20, "N_SHUF": N_SHUF, "N_PERIODIC": N_PER},
        "estimator_diagnostics_pos": {
            "mean_mcse_bc_bits": round(float(np.mean([r["mean_mcse_bc"] for r in pos_recs])), 4),
            "median_min_ess_bc": round(float(np.median([r["min_ess_bc"] for r in pos_recs])), 2),
        },
        "regimes_vs_k4_shuffle": {
            "oracle_M1": {"bc_auc": oracle_auc_bc, "ene_auc": oracle_auc_ene, "gate_q95": oracle_gate_95},
            "search_M32": {"bc_auc": search_auc_bc, "ene_auc": search_auc_ene, "gate_q95": search_gate_95},
            "bayesian_mixture_M32": {"bc_auc": mix_auc_bc},
        },
        "vs_periodic_alternative": vs_periodic,
        "genre_and_work_level_cis": genre_split,
        "per_hard_map": per_map,
        "paired_work_level_sensitivity": prev_sensitivity,
    }
    out_path = RES_DIR / "stage2_hard4_blind_power_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 2 (Hard-4 blind power, N=80 pos + 40 shuf + 40 periodic) complete in {elapsed} s -> {out_path}")
    print(f"  Oracle (M=1):  BC AUC={oracle_auc_bc:.4f}, ENE AUC={oracle_auc_ene:.4f}, q95 conj TPR={oracle_gate_95['conj_tpr']:.3f}")
    print(f"  Search (M=32): BC AUC={search_auc_bc:.4f}, ENE AUC={search_auc_ene:.4f}, q95 conj TPR={search_gate_95['conj_tpr']:.3f}, rec={genre_split['all_10_works_80']['recovery_acc']:.3f}")
    print(f"  Mixture(M=32): BC AUC={mix_auc_bc:.4f} | vs Periodic: search BC AUC={vs_periodic['search_bc_auc']:.4f}, mix AUC={vs_periodic['mixture_bc_auc']:.4f}")
    print(f"  ENE Log-Loss (10 works): oracle={genre_split['all_10_works_80']['oracle_ene_logloss_ci95']}, "
          f"search={genre_split['all_10_works_80']['search_ene_logloss_ci95']}, shuf={genre_split['all_10_works_80']['k4_shuffle_ene_logloss_mean']}")


if __name__ == "__main__":
    main()
