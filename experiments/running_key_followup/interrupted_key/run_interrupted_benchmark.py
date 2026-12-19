"""Strictly blinded inference runner for experiments/running_key_followup/interrupted_key/.

Reads ONLY dataset/public_bc_only.tsv and identification/lm_bigram.npz.
NEVER touches dataset/truth.json or EASTNORTHEAST (21..33).
Also runs K1/K2 restart-semantics trace, 30 matched whole-pipeline K4 shuffles,
and the single frozen Real-K4 replay.

Max threads: 2 (ProcessPoolExecutor(max_workers=2), OMP_NUM_THREADS=1 per worker).
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
ID_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "identification"
PER_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "periodic_control"
INT_DIR = Path(__file__).resolve().parent
DATASET_DIR = INT_DIR / "dataset"
RESULTS_DIR = INT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(ID_DIR), str(PER_DIR), str(INT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import K1_CIPHERTEXT, K2_CIPHERTEXT_RAW, decrypt_k1, decrypt_k2
from exact_models import exact_rk_inference, logsumexp_1d
from periodic_models import exact_periodic_inference
from interrupted_models import exact_multireset_hmm, exact_physical_row_model

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
P_RANGE = list(range(5, 12))      # p = 5..11
P_PHYS_RANGE = list(range(5, 9))  # p = 5..8 (guaranteed pinned by 66..73)
BC_START = 63
ENE_SLICE = slice(21, 34)


def _load_lms():
    lm = np.load(ID_DIR / "lm_bigram.npz")
    lpi_s, lT_s = lm["log_pi"], lm["log_T"]
    out = {}
    for name, alpha in ALPHABETS.items():
        perm = np.array([ord(c) - ord("A") for c in alpha], dtype=np.int64)
        inv = np.empty(26, dtype=np.int64)
        inv[perm] = np.arange(26, dtype=np.int64)
        out[name] = (lpi_s[perm], lT_s[np.ix_(perm, perm)], inv)
    return out


def _enc(s: str, alpha: str) -> np.ndarray:
    idx = {c: i for i, c in enumerate(alpha)}
    return np.array([idx[c] for c in s], dtype=np.int64)


def score_trial(args: tuple[str, str, str, int, bool]) -> dict[str, Any]:
    tid, ct_str, bc_str, bc_start, need_post = args
    lms = _load_lms()
    N = len(ct_str)
    log_p_null = -N * math.log(26.0)

    # 1. H_RK
    rk_lps, rk_enes = [], []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, inv = lms[a_name]
        r = exact_rk_inference(_enc(ct_str, alpha), bc_start, _enc(bc_str, alpha), mode, lpi, lT)
        rk_lps.append(r["log_p_c_given_bc"])
        if need_post and N == 97:
            rk_enes.append(r["posterior_marginals"][ENE_SLICE][:, inv])
    rk_arr = np.array(rk_lps)
    lp_rk = logsumexp_1d(rk_arr) - math.log(6)

    # 2. H_PER_clean (p=5..11), H_MULTIRESET_anchored, H_MULTIRESET_free, H_PHYS_ROW (p=5..8)
    pc_lps, mra_lps, mrf_lps, pr_lps = [], [], [], []
    tags = []
    mra_rc_list, mra_rp_list, mra_ene_list = [], [], []

    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, inv = lms[a_name]
        ct_a, bc_a = _enc(ct_str, alpha), _enc(bc_str, alpha)
        for p in P_RANGE:
            tags.append((f"{a_name}/{mode}", p))
            rc = exact_periodic_inference(ct_a, bc_start, bc_a, mode, p, lpi, lT, "english", False)
            pc_lps.append(rc["log_p_c_given_bc"] if rc["feasible"] else -math.inf)

            ra = exact_multireset_hmm(ct_a, bc_start, bc_a, mode, p, lpi, lT, 0.04, 4, True, "english", need_post)
            if ra["feasible"]:
                mra_lps.append(ra["log_p_c_given_bc"])
                if need_post:
                    mra_rc_list.append(ra["restart_count_post"])
                    mra_rp_list.append(ra["restart_pos_post"])
                    if N == 97:
                        mra_ene_list.append(ra["posterior_marginals"][ENE_SLICE][:, inv])
            else:
                mra_lps.append(-math.inf)
                if need_post:
                    mra_rc_list.append(np.zeros(5))
                    mra_rp_list.append(np.zeros(N))
                    if N == 97:
                        mra_ene_list.append(np.full((13, 26), 1.0 / 26.0))

            rf = exact_multireset_hmm(ct_a, bc_start, bc_a, mode, p, lpi, lT, 0.04, 4, False, "english", False)
            mrf_lps.append(rf["log_p_c_given_bc"] if rf["feasible"] else -math.inf)

            if p in P_PHYS_RANGE and N == 97:
                rp = exact_physical_row_model(ct_a, bc_start, bc_a, mode, p, lpi, lT)
                pr_lps.append(rp["log_p_c_given_bc"] if rp["feasible"] else -math.inf)

    n_m = len(tags)
    pc_arr, mra_arr, mrf_arr = np.array(pc_lps), np.array(mra_lps), np.array(mrf_lps)
    lse_pc, lse_mra, lse_mrf = logsumexp_1d(pc_arr), logsumexp_1d(mra_arr), logsumexp_1d(mrf_arr)
    lp_pc = lse_pc - math.log(n_m) if math.isfinite(lse_pc) else -math.inf
    lp_mra = lse_mra - math.log(n_m) if math.isfinite(lse_mra) else -math.inf
    lp_mrf = lse_mrf - math.log(n_m) if math.isfinite(lse_mrf) else -math.inf
    lp_pr = (logsumexp_1d(np.array(pr_lps)) - math.log(len(pr_lps))) if (pr_lps and math.isfinite(logsumexp_1d(np.array(pr_lps)))) else -math.inf

    rc_post_out, rp_post_out, ene_bma_out = None, None, None
    best_mra_cfg_p = list(tags[int(np.argmax(mra_arr))]) if math.isfinite(lse_mra) else [None, -1]

    # 4-way equal-prior posterior [H_RK, H_PER_clean, H_MULTIRESET_anchored, H_NULL]
    m4 = np.array([lp_rk, lp_pc, lp_mra, log_p_null], dtype=np.float64)
    p4 = np.exp(m4 - logsumexp_1d(m4))

    if need_post and math.isfinite(lse_mra):
        w_mra = np.exp(mra_arr - lse_mra)
        rc_post_out = np.round(np.sum(w_mra[:, None] * np.stack(mra_rc_list, axis=0), axis=0), 6).tolist()
        rp_post_out = np.round(np.sum(w_mra[:, None] * np.stack(mra_rp_list, axis=0), axis=0), 6).tolist()
        if N == 97:
            ene_mra = np.sum(w_mra[:, None, None] * np.stack(mra_ene_list, axis=0), axis=0)
            w_rk = np.exp(rk_arr - logsumexp_1d(rk_arr))
            ene_rk = np.sum(w_rk[:, None, None] * np.stack(rk_enes, axis=0), axis=0)
            ene_null = np.full((13, 26), 1.0 / 26.0)
            # BMA combining RK, MULTIRESET (which includes r=0!), NULL
            m3 = np.array([lp_rk, lp_mra, log_p_null], dtype=np.float64)
            p3 = np.exp(m3 - logsumexp_1d(m3))
            ene_bma_out = np.round(p3[0] * ene_rk + p3[1] * ene_mra + p3[2] * ene_null, 6).tolist()
    elif need_post and N == 97:
        w_rk = np.exp(rk_arr - logsumexp_1d(rk_arr))
        ene_rk = np.sum(w_rk[:, None, None] * np.stack(rk_enes, axis=0), axis=0)
        ene_null = np.full((13, 26), 1.0 / 26.0)
        m2 = np.array([lp_rk, log_p_null], dtype=np.float64)
        p2 = np.exp(m2 - logsumexp_1d(m2))
        ene_bma_out = np.round(p2[0] * ene_rk + p2[1] * ene_null, 6).tolist()

    return {
        "trial_id": tid,
        "ln_bf_rk_vs_null": round(lp_rk - log_p_null, 6),
        "ln_bf_per_clean_vs_null": round(lp_pc - log_p_null, 6) if math.isfinite(lp_pc) else None,
        "ln_bf_multireset_anch_vs_null": round(lp_mra - log_p_null, 6) if math.isfinite(lp_mra) else None,
        "ln_bf_multireset_free_vs_null": round(lp_mrf - log_p_null, 6) if math.isfinite(lp_mrf) else None,
        "ln_bf_phys_row_vs_null": round(lp_pr - log_p_null, 6) if math.isfinite(lp_pr) else None,
        "best_multireset_anch_cfg_p": best_mra_cfg_p,
        "posterior_4way_rk_pc_mra_null": [round(float(x), 6) for x in p4],
        "restart_count_post_0to4": rc_post_out,
        "restart_pos_post": rp_post_out,
        "ene_pred_bma": ene_bma_out,
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. 168 main blind trials
    lines = (DATASET_DIR / "public_bc_only.tsv").read_text(encoding="utf-8").strip().splitlines()
    tasks = [(*line.split("\t"), BC_START, True) for line in lines[1:]]
    pred_path = RESULTS_DIR / "predictions.jsonl"
    done = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(score_trial, t) for t in tasks]
        with pred_path.open("w", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                fout.write(json.dumps(fut.result()) + "\n")
                fout.flush()
                done += 1
                if done % 56 == 0:
                    print(f"  [interrupted] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. K1/K2 restart-semantics trace (confirming P(R=0) ~ 1.0, NO false restart hallucination!)
    k1_ct, k1_pt = K1_CIPHERTEXT, decrypt_k1()
    k2_ct, k2_pt = K2_CIPHERTEXT_RAW.replace("?", ""), decrypt_k2()
    k12_trace = [
        score_trial(("K1_semantics_trace", k1_ct, k1_pt[25:36], 25, True)),
        score_trial(("K2_win0_semantics_trace", k2_ct[0:97], k2_pt[63:74], 63, True)),
    ]

    # 3. 30 matched whole-pipeline K4 shuffles + Single frozen Real-K4 replay
    rng = random.Random(0x4B34107E)
    shuf_tasks = []
    for i in range(30):
        arr = list(K4_CIPHERTEXT)
        rng.shuffle(arr)
        shuf_tasks.append((f"k4_shuf_{i:02d}", "".join(arr), CRIBS[63], BC_START, False))
    with ProcessPoolExecutor(max_workers=2) as ex:
        shuf_res = list(ex.map(score_trial, shuf_tasks))

    k4_rec = score_trial(("REAL_K4_REPLAY", K4_CIPHERTEXT, CRIBS[63], BC_START, True))

    k4_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "wall_elapsed_sec": round(time.perf_counter() - t0, 2),
        "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
        "k12_semantics_trace": k12_trace,
        "k4_replay": k4_rec,
        "k4_matched_shuffles_30": shuf_res,
    }
    k4_path = RESULTS_DIR / "k4_interrupted_replay.json"
    k4_path.write_text(json.dumps(k4_payload, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {k4_path}")
    for tr in k12_trace:
        print(f"  {tr['trial_id']:26s}: per_clean={tr['ln_bf_per_clean_vs_null']} mra={tr['ln_bf_multireset_anch_vs_null']} P(R=0..4)={tr['restart_count_post_0to4']}")
    print(
        f"K4 replay: RK={k4_rec['ln_bf_rk_vs_null']:.3f}, PER_clean={k4_rec['ln_bf_per_clean_vs_null']}, "
        f"MRA={k4_rec['ln_bf_multireset_anch_vs_null']}, MRF={k4_rec['ln_bf_multireset_free_vs_null']}, "
        f"PHYS_ROW={k4_rec['ln_bf_phys_row_vs_null']}"
    )


if __name__ == "__main__":
    main()
