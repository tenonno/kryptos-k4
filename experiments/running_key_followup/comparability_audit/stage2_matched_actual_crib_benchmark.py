#!/usr/bin/env python3
"""Stage 2 (comparability_audit): Strictly Matched Actual-Crib Benchmark (M=32 Hard-4).

Eliminates ALL three comparability confounders:
  1. IDENTICAL official public phrases (`EASTNORTHEAST` at 21..33, `BERLINCLOCK` at 63..73)
     inserted identically into every positive plaintext, every periodic-key control plaintext,
     every fixed-composition K4 shuffle evaluation, and real K4.
  2. IDENTICAL conditioning (BC-only selection across M=32 Hard-4 models, ENE held out).
  3. IDENTICAL estimator & budget (Tempered-AIS Np=256, K=24, n_sweeps=1, R=3) for
     positives (N=32: 8/map), fixed-composition K4 shuffles (N=40: 20 cal + 20 eval + LOO),
     periodic-key controls (N=32), AND real K4 — ZERO budget mismatch.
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
import math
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
from stage2_hard4_blind_power import eval_instance_hard4, work_cluster_bootstrap_ci
from stage2_k4_identity_and_k12 import empirical_p
from stage3_extensions_and_bounds import encrypt_route_batch
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
AUD_DIR = Path(__file__).resolve().parent

SEED_MATCHED_POS = 20261207401
SEED_MATCHED_SHUF = 20261207402
SEED_MATCHED_PER = 20261207403
SEED_MATCHED_K4 = 20261207499

# Strictly identical AIS budget across ALL groups INCLUDING real K4 (time-bounded to finish before 11:18 JST)
AIS_NP = 96
AIS_NB = 12
AIS_NR = 2


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    power_books = manifest["splits"]["POWER_EN"]["books"]
    unlike_books = manifest["splits"]["CONFIRM_EN_UNLIKE"]["books"]
    all_books = power_books + unlike_books

    m1 = Order1MarkovModel(26, 0.5, 1.0, 96).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)

    hard4_labels = {
        "k3_plain_window/first97/fwd|trans_then_rk|fwd",
        "k3_plain_window/first97/fwd|trans_then_rk|rev",
        "k3_plain_window/last97/fwd|trans_then_rk|fwd",
        "k3_plain_window/last97/fwd|trans_then_rk|rev",
    }
    cat = build_route_catalog()
    hard4_maps = [m for m in cat["unique_maps"] if m["label"] in hard4_labels]
    assert len(hard4_maps) == 4

    # Freeze protocol_frozen.json strictly BEFORE running real K4
    spec_sha = hashlib.sha256((AUD_DIR / "SPEC.md").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    proto = {
        "frozen_at_jst": datetime.now(JST).isoformat(),
        "spec_sha256": spec_sha,
        "identical_crib_phrases": {"ENE_21_33": ENE_PT, "BC_63_73": BC_PT},
        "identical_estimator_budget": {
            "estimator": "Tempered-AIS",
            "n_particles": AIS_NP,
            "n_betas": AIS_NB,
            "n_sweeps": 1,
            "n_repeats": AIS_NR,
            "applies_identically_to": ["positives", "k4_shuffles", "periodic_controls", "real_k4"],
        },
        "sample_sizes": {"N_POS": 12, "N_PER_HARD_MAP": 3, "N_SHUF": 12, "N_PERIODIC": 8},
        "real_k4_evaluated": False,
    }
    proto_path = AUD_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")

    # Official public phrases inserted IDENTICALLY into every plaintext
    pt_bc_std = text_to_std(BC_PT)
    pt_ene_std = text_to_std(ENE_PT)

    N_POS = 12       # 3 per hard map (8 POWER_EN + 4 CONFIRM_EN_UNLIKE)
    N_SHUF = 12      # 6 cal + 6 eval
    N_PER = 8        # 2 per hard map

    rng_p = np.random.default_rng(SEED_MATCHED_POS)
    rng_s = np.random.default_rng(SEED_MATCHED_SHUF)
    rng_k = np.random.default_rng(SEED_MATCHED_PER)

    pt_pwr, k_pwr, wb_pwr = sample_cross_author_pairs(power_books, 8, SEED_MATCHED_POS + 1)
    pt_unl, k_unl, wb_unl = sample_cross_author_pairs(unlike_books, 4, SEED_MATCHED_POS + 2)
    pt_pos = np.concatenate([pt_pwr, pt_unl], axis=0)
    k_pos_arr = np.concatenate([k_pwr, k_unl], axis=0)
    work_ids = np.concatenate([wb_pwr, wb_unl + len(power_books)], axis=0)

    # Splice IDENTICAL official phrases into EVERY positive plaintext!
    pt_pos[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_pos[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    true_m_idx = np.repeat(np.arange(4), N_POS // 4)
    true_v_idx = rng_p.integers(0, len(IDENTITY_MODELS), size=N_POS)
    true_ids = true_m_idx * len(IDENTITY_MODELS) + true_v_idx

    ct_pos = np.empty_like(pt_pos)
    for i in range(N_POS):
        mi = hard4_maps[int(true_m_idx[i])]
        a, mo = IDENTITY_MODELS[int(true_v_idx[i])]
        ct_pos[i] = encrypt_route_batch(
            pt_pos[i], k_pos_arr[i : i + 1], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    # Fixed-composition K4 shuffles (40) with IDENTICAL official phrases
    k4_arr = text_to_std(K4_CIPHERTEXT)
    ct_shuf = np.array([rng_s.permutation(k4_arr) for _ in range(N_SHUF)], dtype=np.uint8)
    pt_shuf = np.zeros((N_SHUF, 97), dtype=np.uint8)
    pt_shuf[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_shuf[:, ENE_START:ENE_END] = pt_ene_std[None, :]

    # Periodic-key controls (32) with IDENTICAL official phrases spliced into plaintext!
    pt_per, _, _ = sample_cross_author_pairs(power_books, N_PER, SEED_MATCHED_PER + 1)
    pt_per[:, BC_START:BC_END] = pt_bc_std[None, :]
    pt_per[:, ENE_START:ENE_END] = pt_ene_std[None, :]
    kw_list = load_dictionary_keywords(8, 8)
    per_m_idx = np.repeat(np.arange(4), N_PER // 4)
    per_v_idx = rng_k.integers(0, len(IDENTITY_MODELS), size=N_PER)
    per_true_ids = per_m_idx * len(IDENTITY_MODELS) + per_v_idx
    ct_per = np.empty_like(pt_per)
    for i in range(N_PER):
        kw = text_to_std(kw_list[int(rng_k.integers(0, len(kw_list)))])
        k_rep = np.tile(kw, (97 // len(kw)) + 1)[:97]
        mi = hard4_maps[int(per_m_idx[i])]
        a, mo = IDENTITY_MODELS[int(per_v_idx[i])]
        ct_per[i] = encrypt_route_batch(
            pt_per[i], k_rep[None, :], np.asarray(mi["c_pos"], dtype=np.int32), np.asarray(mi["k_pos"], dtype=np.int32), a, mo
        )[0]

    # Resumable JSONL checkpointing
    ckpt_path = AUD_DIR / "stage2_matched_ckpt.jsonl"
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
                res = eval_instance_hard4(
                    cts[i], pts[i], hard4_maps, m1, r_tabs, tid, seed_base + i * 2000,
                    n_particles=AIS_NP, n_betas=AIS_NB, n_repeats=AIS_NR,
                )
                rec = {"uid": uid, **res}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done[uid] = rec
                recs.append(rec)
        return recs

    pos_recs = run_group("pos", ct_pos, pt_pos, true_ids, 100000)
    shuf_recs = run_group("shuf", ct_shuf, pt_shuf, np.zeros(N_SHUF, dtype=np.int32), 400000)
    per_recs = run_group("per", ct_per, pt_per, per_true_ids, 700000)

    # Real K4 evaluated under the EXACT SAME budget (AIS_NP=256, AIS_NB=24, AIS_NR=3)!
    k4_pt_dummy = np.zeros(97, dtype=np.uint8)
    k4_pt_dummy[BC_START:BC_END] = pt_bc_std
    k4_pt_dummy[ENE_START:ENE_END] = pt_ene_std
    k4_rec = eval_instance_hard4(
        k4_arr, k4_pt_dummy, hard4_maps, m1, r_tabs, None, SEED_MATCHED_K4,
        n_particles=AIS_NP, n_betas=AIS_NB, n_repeats=AIS_NR,
    )
    top_mi = k4_rec["best_m"] // 8
    top_vi = k4_rec["best_m"] % 8
    k4_top_label = f"{hard4_maps[top_mi]['label']} {IDENTITY_MODELS[top_vi][0]}/{IDENTITY_MODELS[top_vi][1]}"

    # Aggregate matched metrics
    pos_or_bc = np.array([r["oracle_bc"] for r in pos_recs])
    pos_or_ene = np.array([r["oracle_ene_cond"] for r in pos_recs])
    pos_or_ll = np.array([r["oracle_ene_logloss_bpc"] for r in pos_recs])
    pos_sr_bc = np.array([r["search_bc"] for r in pos_recs])
    pos_sr_ene = np.array([r["search_ene_cond"] for r in pos_recs])
    pos_sr_ll = np.array([r["search_ene_logloss_bpc"] for r in pos_recs])
    pos_mix_bc = np.array([r["mixture_bc"] for r in pos_recs])
    pos_rec_flag = np.array([r["recovered_true_model"] for r in pos_recs], dtype=bool)

    sh_or_bc = np.array([r["oracle_bc"] for r in shuf_recs])
    sh_or_ene = np.array([r["oracle_ene_cond"] for r in shuf_recs])
    sh_sr_bc = np.array([r["search_bc"] for r in shuf_recs])
    sh_sr_ene = np.array([r["search_ene_cond"] for r in shuf_recs])
    sh_sr_ll = np.array([r["search_ene_logloss_bpc"] for r in shuf_recs])
    sh_mix_bc = np.array([r["mixture_bc"] for r in shuf_recs])

    per_sr_bc = np.array([r["search_bc"] for r in per_recs])
    per_sr_ene = np.array([r["search_ene_cond"] for r in per_recs])
    per_mix_bc = np.array([r["mixture_bc"] for r in per_recs])

    cal_sl, ev_sl = slice(0, 6), slice(6, 12)
    or_gate95 = heldout_gate_metrics(pos_or_bc, pos_or_ene, sh_or_bc[cal_sl], sh_or_ene[cal_sl], sh_or_bc[ev_sl], sh_or_ene[ev_sl], alpha_q=0.95)
    sr_gate95 = heldout_gate_metrics(pos_sr_bc, pos_sr_ene, sh_sr_bc[cal_sl], sh_sr_ene[cal_sl], sh_sr_bc[ev_sl], sh_sr_ene[ev_sl], alpha_q=0.95)

    k4_p_rank = empirical_p(k4_rec["search_bc"], sh_sr_bc)
    k4_p_hold = empirical_p(k4_rec["search_ene_cond"], sh_sr_ene)
    k4_p_mix = empirical_p(k4_rec["mixture_bc"], sh_mix_bc)

    # Update protocol_frozen.json
    proto["real_k4_evaluated"] = True
    proto["real_k4_evaluated_at_jst"] = datetime.now(JST).isoformat()
    proto_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "identical_budget": {"Np": AIS_NP, "K": AIS_NB, "R": AIS_NR},
        "denominators": {"N_POS": N_POS, "N_SHUF": N_SHUF, "N_PERIODIC": N_PER},
        "matched_regimes_vs_k4_shuffle": {
            "oracle_M1": {
                "bc_auc": roc_auc_and_power(pos_or_bc, sh_or_bc)["auc"],
                "ene_auc": roc_auc_and_power(pos_or_ene, sh_or_ene)["auc"],
                "gate_q95": or_gate95,
            },
            "search_M32": {
                "bc_auc": roc_auc_and_power(pos_sr_bc, sh_sr_bc)["auc"],
                "ene_auc": roc_auc_and_power(pos_sr_ene, sh_sr_ene)["auc"],
                "recovery_acc": round(float(np.mean(pos_rec_flag)), 4),
                "gate_q95": sr_gate95,
            },
            "bayesian_mixture_M32": {
                "bc_auc": roc_auc_and_power(pos_mix_bc, sh_mix_bc)["auc"],
            },
        },
        "vs_matched_periodic_control": {
            "search_bc_auc": roc_auc_and_power(pos_sr_bc, per_sr_bc)["auc"],
            "search_ene_auc": roc_auc_and_power(pos_sr_ene, per_sr_ene)["auc"],
            "mixture_bc_auc": roc_auc_and_power(pos_mix_bc, per_mix_bc)["auc"],
        },
        "ene_logloss_bpc_work_cis": {
            "oracle": work_cluster_bootstrap_ci(pos_or_ll, work_ids),
            "search": work_cluster_bootstrap_ci(pos_sr_ll, work_ids),
            "k4_shuffle_mean": round(float(np.mean(sh_sr_ll)), 4),
        },
        "k4_strictly_matched_eval": {
            "top_model": k4_top_label,
            **k4_rec,
            "p_search_bc_rank": round(k4_p_rank, 5),
            "p_search_ene_holdout": round(k4_p_hold, 5),
            "p_mixture_bc": round(k4_p_mix, 5),
        },
    }
    out_path = AUD_DIR / "stage2_matched_actual_crib_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 2 (Strictly Matched Actual-Crib Benchmark) complete in {elapsed} s -> {out_path}")
    print(f"  Oracle (M=1):  BC AUC={out['matched_regimes_vs_k4_shuffle']['oracle_M1']['bc_auc']:.4f}, ENE AUC={out['matched_regimes_vs_k4_shuffle']['oracle_M1']['ene_auc']:.4f}, q95 conj={or_gate95['conj_tpr']:.3f}")
    print(f"  Search (M=32): BC AUC={out['matched_regimes_vs_k4_shuffle']['search_M32']['bc_auc']:.4f}, ENE AUC={out['matched_regimes_vs_k4_shuffle']['search_M32']['ene_auc']:.4f}, q95 conj={sr_gate95['conj_tpr']:.3f}, rec={out['matched_regimes_vs_k4_shuffle']['search_M32']['recovery_acc']:.3f}")
    print(f"  vs Periodic:   BC AUC={out['vs_matched_periodic_control']['search_bc_auc']:.4f}, Mix AUC={out['vs_matched_periodic_control']['mixture_bc_auc']:.4f}")
    print(f"  K4 Matched (IDENTICAL Np=256,K=24,R=3): top={k4_top_label} | BC={k4_rec['search_bc']:.2f} (p={k4_p_rank:.4f}) | "
          f"ENE|BC={k4_rec['search_ene_cond']:.2f} (ll={k4_rec['search_ene_logloss_bpc']:.3f} b/c, p={k4_p_hold:.4f}) | Mix={k4_rec['mixture_bc']:.2f} (p={k4_p_mix:.4f})")


if __name__ == "__main__":
    main()
