#!/usr/bin/env python3
"""Stage 3 (route_resolution): Synthetic-only additional clue placement on the 4 hard maps (w_ub=14..16).

Separates plaintext-known help (route unknown across M=32 hard models) from
route-known help (oracle route M=1) for k_extra in {0, 6, 12, 24} extra plaintext
characters (contiguous vs scattered), using Tempered-AIS on unseen POWER_EVAL works.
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
from stage1_calibration_and_freeze import sample_cross_author_pairs
from stage1_power_and_freeze import roc_auc_and_power
from stage1_sim_and_centering import load_power_subsplit
from stage3_extensions_and_bounds import encrypt_route_batch
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
RES_DIR = Path(__file__).resolve().parent

SEED_CLUE = 20261207301


def main() -> None:
    t0 = time.perf_counter()
    proto = json.loads((RES_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    hard4_labels = set(proto["hard4_maps"])

    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    _, eval_books = load_power_subsplit(manifest_path, "POWER_EVAL")

    m1 = Order1MarkovModel(26, 0.5, 1.0, 96).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)
    cat = build_route_catalog()
    hard4_maps = [m for m in cat["unique_maps"] if m["label"] in hard4_labels]
    assert len(hard4_maps) == 4

    N_POS = 24  # 6 per hard map
    N_SHUF = 24
    rng = np.random.default_rng(SEED_CLUE)

    pt_pos, k_pos_arr, _ = sample_cross_author_pairs(eval_books, N_POS, SEED_CLUE + 1)
    true_m = np.repeat(np.arange(4), N_POS // 4)
    true_v = rng.integers(0, len(IDENTITY_MODELS), size=N_POS)
    true_ids = true_m * len(IDENTITY_MODELS) + true_v

    ct_pos = np.empty_like(pt_pos)
    for i in range(N_POS):
        mi = hard4_maps[int(true_m[i])]
        a, mo = IDENTITY_MODELS[int(true_v[i])]
        ct_pos[i] = encrypt_route_batch(
            pt_pos[i], k_pos_arr[i : i + 1], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    k4_arr = text_to_std(K4_CIPHERTEXT)
    ct_shuf = np.array([rng.permutation(k4_arr) for _ in range(N_SHUF)], dtype=np.uint8)
    pt_shuf = pt_pos.copy()  # matched plaintext crib realizations for fair synthetic null

    bc_base = list(range(BC_START, BC_END))
    unknown_pool = [i for i in range(97) if not (ENE_START <= i < ENE_END) and not (BC_START <= i < BC_END)]
    contig_order = list(range(74, 97)) + list(range(62, 33, -1))
    scattered_order = list(rng.permutation(unknown_pool))

    extra_counts = [0, 6, 12, 24]
    results: dict[str, list[dict[str, Any]]] = {"contiguous_extra": [], "scattered_extra": []}
    n_vars = len(IDENTITY_MODELS)

    for geom_name, pool_ord in (("contiguous_extra", contig_order), ("scattered_extra", scattered_order)):
        for k_ext in extra_counts:
            rank_positions = sorted(bc_base + pool_ord[:k_ext])
            or_pos_sc, or_sh_sc = [], []
            sr_pos_sc, sr_sh_sc = [], []
            rec_hits = 0

            for i in range(N_POS):
                cl_p = {p: int(pt_pos[i, p]) for p in rank_positions}
                cl_s = {p: int(pt_shuf[i, p]) for p in rank_positions}
                sc_p = np.empty(4 * n_vars, dtype=np.float64)
                sc_s = np.empty(4 * n_vars, dtype=np.float64)
                for mi, m_info in enumerate(hard4_maps):
                    for vi, (a, mo) in enumerate(IDENTITY_MODELS):
                        mid = mi * n_vars + vi
                        R = r_tabs[(a, mo)]
                        ep = ais_estimate_log2_z(ct_pos[i], m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, cl_p, n_particles=128, n_betas=16, n_sweeps=1, n_repeats=2, seed=10000 + k_ext * 1000 + i * 40 + mid)
                        es = ais_estimate_log2_z(ct_shuf[i], m_info["c_pos"], m_info["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, cl_s, n_particles=128, n_betas=16, n_sweeps=1, n_repeats=2, seed=50000 + k_ext * 1000 + i * 40 + mid)
                        sc_p[mid] = ep["log2_z_unbiased"]
                        sc_s[mid] = es["log2_z_unbiased"]

                tid = int(true_ids[i])
                or_pos_sc.append(float(sc_p[tid]))
                or_sh_sc.append(float(sc_s[tid]))
                best_p = int(np.argmax(sc_p))
                rec_hits += int(best_p == tid)
                sr_pos_sc.append(float(sc_p[best_p]))
                sr_sh_sc.append(float(np.max(sc_s)))

            or_auc = roc_auc_and_power(np.array(or_pos_sc), np.array(or_sh_sc))["auc"]
            sr_auc = roc_auc_and_power(np.array(sr_pos_sc), np.array(sr_sh_sc))["auc"]
            row = {
                "k_extra": k_ext,
                "rank_crib_len": len(rank_positions),
                "oracle_route_known_auc": or_auc,
                "search_route_unknown_M32_auc": sr_auc,
                "route_selection_auc_gap": round(or_auc - sr_auc, 5),
                "model_recovery_acc_M32": round(rec_hits / N_POS, 4),
            }
            results[geom_name].append(row)
            print(f"  CluePlacement {geom_name:16s} +{k_ext:2d} (len={len(rank_positions):2d}) | "
                  f"Route-Known AUC={or_auc:.4f} | Route-Unknown(M32) AUC={sr_auc:.4f} | rec={row['model_recovery_acc_M32']:.3f}")

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "denominators": {"N_POS": N_POS, "N_SHUF": N_SHUF},
        "clue_placement_curves": results,
    }
    out_path = RES_DIR / "stage3_clue_placement_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 3 (Synthetic clue placement on Hard-4) complete in {elapsed} s -> {out_path}")


if __name__ == "__main__":
    main()
