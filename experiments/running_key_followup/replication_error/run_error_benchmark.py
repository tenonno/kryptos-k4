"""Strictly blinded runner for experiments/running_key_followup/replication_error/.

Reads ONLY public_sub_bc_only.tsv, public_del_bc_only.tsv, and identification/lm_bigram.npz.
NEVER touches truth_sub.json, truth_del.json, or EASTNORTHEAST (21..33).

Strictly <= 2 compute threads (ProcessPoolExecutor(max_workers=2), OMP_NUM_THREADS=1 per worker).
Checkpoints every trial to results/sub_predictions.jsonl and results/del_predictions.jsonl.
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
REPL_DIR = Path(__file__).resolve().parent
DATASET_DIR = REPL_DIR / "dataset"
RESULTS_DIR = REPL_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(ID_DIR), str(REPL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from exact_models import exact_autokey_inference, exact_rk_inference, logsumexp_1d
from error_models import exact_autokey_1del, exact_autokey_1sub, exact_rk_1del, exact_rk_1sub

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
PRIMER_RANGE_SUB = list(range(5, 21))  # 16 predeclared lengths
PRIMER_RANGE_DEL = [8, 11, 13]         # 3 predeclared lengths for secondary 98->97 family
BC_START = 63
ENE_SLICE = slice(21, 34)


def _load_alpha_lms() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lm = np.load(ID_DIR / "lm_bigram.npz")
    log_pi_std, log_T_std = lm["log_pi"], lm["log_T"]
    out = {}
    for name, alpha in ALPHABETS.items():
        perm = np.array([ord(ch) - ord("A") for ch in alpha], dtype=np.int64)
        inv_perm = np.empty(26, dtype=np.int64)
        inv_perm[perm] = np.arange(26, dtype=np.int64)
        out[name] = (log_pi_std[perm], log_T_std[np.ix_(perm, perm)], inv_perm)
    return out


def _encode(s: str, alpha: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alpha)}
    return np.array([idx[ch] for ch in s], dtype=np.int64)


def score_sub_trial(args: tuple[str, str, str, bool]) -> dict[str, Any]:
    """Run exact clean + 1-CT-sub marginal inference on a single anonymous trial."""
    tid, ct97, bc11, need_ene = args
    alpha_lms = _load_alpha_lms()
    log_p_null = -97.0 * math.log(26.0)

    # 1. H_RK_clean & H_RK_1sub across 6 tableaux
    rk_clean_lps, rk_sub_lps = [], []
    rk_sub_locs = []
    rk_clean_enes, rk_sub_enes = [], []
    cfg_names = []

    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, inv_p = alpha_lms[a_name]
        ct_a = _encode(ct97, alpha)
        bc_a = _encode(bc11, alpha)
        cfg_names.append(f"{a_name}/{mode}")

        rc = exact_rk_inference(ct_a, BC_START, bc_a, mode, lpi, lT)
        rk_clean_lps.append(rc["log_p_c_given_bc"])
        if need_ene:
            rk_clean_enes.append(rc["posterior_marginals"][ENE_SLICE][:, inv_p])

        rs = exact_rk_1sub(ct_a, BC_START, bc_a, mode, lpi, lT, ene_slice=ENE_SLICE if need_ene else None, max_ene_components=24)
        rk_sub_lps.append(rs["log_p_c_given_bc"])
        rk_sub_locs.append(rs["error_loc_posterior"])
        if need_ene:
            rk_sub_enes.append(rs["ene_posterior"][:, inv_p])

    rk_c_arr = np.array(rk_clean_lps)
    rk_s_arr = np.array(rk_sub_lps)
    lp_rk_clean = logsumexp_1d(rk_c_arr) - math.log(6)
    lp_rk_sub = logsumexp_1d(rk_s_arr) - math.log(6)
    w_rk_s = np.exp(rk_s_arr - logsumexp_1d(rk_s_arr))
    loc_post_rk = np.sum(w_rk_s[:, None] * np.stack(rk_sub_locs, axis=0), axis=0)

    # 2. H_AK_clean & H_AK_1sub across 6 tableaux x 16 primer lengths L in 5..20
    ak_c_lps, ak_s_lps = [], []
    ak_tags: list[tuple[str, int]] = []
    ak_s_locs: list[np.ndarray] = []

    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, inv_p = alpha_lms[a_name]
        ct_a = _encode(ct97, alpha)
        bc_a = _encode(bc11, alpha)
        for L in PRIMER_RANGE_SUB:
            ak_tags.append((f"{a_name}/{mode}", L))
            rc = exact_autokey_inference(ct_a, BC_START, bc_a, mode, L, lpi, lT, "english")
            ak_c_lps.append(rc["log_p_c_given_bc"] if rc["feasible"] else -math.inf)

            rs = exact_autokey_1sub(ct_a, BC_START, bc_a, mode, L, lpi, lT, "english", ene_slice=None)
            if rs["feasible"]:
                ak_s_lps.append(rs["log_p_c_given_bc"])
                ak_s_locs.append(rs["error_loc_posterior"])
            else:
                ak_s_lps.append(-math.inf)
                ak_s_locs.append(np.full(97, 1.0 / 97.0))

    ak_c_arr = np.array(ak_c_lps)
    ak_s_arr = np.array(ak_s_lps)
    n_ak = len(ak_tags)
    lse_ak_c = logsumexp_1d(ak_c_arr)
    lse_ak_s = logsumexp_1d(ak_s_arr)
    lp_ak_clean = lse_ak_c - math.log(n_ak) if math.isfinite(lse_ak_c) else -math.inf
    lp_ak_sub = lse_ak_s - math.log(n_ak) if math.isfinite(lse_ak_s) else -math.inf

    if math.isfinite(lse_ak_s):
        w_ak_s = np.exp(ak_s_arr - lse_ak_s)
        loc_post_ak = np.sum(w_ak_s[:, None] * np.stack(ak_s_locs, axis=0), axis=0)
        best_ak_s_idx = int(np.argmax(ak_s_arr))
        best_ak_s_cfg, best_ak_s_L = ak_tags[best_ak_s_idx]
    else:
        loc_post_ak = np.full(97, 1.0 / 97.0)
        best_ak_s_cfg, best_ak_s_L = None, -1

    # Compute blinded ENE posterior ONLY for the top-weight AK_clean / AK_1sub models (>1e-4 weight)
    ene_bma_out = None
    ene_ak_sub_out = None
    if need_ene:
        w_rk_c = np.exp(rk_c_arr - logsumexp_1d(rk_c_arr))
        ene_rk_c = np.sum(w_rk_c[:, None, None] * np.stack(rk_clean_enes, axis=0), axis=0)
        ene_rk_s = np.sum(w_rk_s[:, None, None] * np.stack(rk_sub_enes, axis=0), axis=0)

        # Top-weight AK_clean ENE
        ene_ak_c = np.full((13, 26), 1.0 / 26.0)
        if math.isfinite(lse_ak_c):
            w_c = np.exp(ak_c_arr - lse_ak_c)
            acc = np.zeros((13, 26), dtype=np.float64)
            ws = 0.0
            for idx_m in np.argsort(w_c)[::-1][:12]:
                if w_c[idx_m] < 1e-4:
                    break
                cfg_s, L_m = ak_tags[idx_m]
                a_name, mode = cfg_s.split("/")
                alpha = ALPHABETS[a_name]
                lpi, lT, inv_p = alpha_lms[a_name]
                r_m = exact_autokey_inference(_encode(ct97, alpha), BC_START, _encode(bc11, alpha), mode, L_m, lpi, lT, "english")
                acc += float(w_c[idx_m]) * r_m["posterior_marginals"][ENE_SLICE][:, inv_p]
                ws += float(w_c[idx_m])
            if ws > 0:
                ene_ak_c = acc / ws

        # Top-weight AK_1sub ENE
        ene_ak_s = np.full((13, 26), 1.0 / 26.0)
        if math.isfinite(lse_ak_s):
            w_s = np.exp(ak_s_arr - lse_ak_s)
            acc = np.zeros((13, 26), dtype=np.float64)
            ws = 0.0
            for idx_m in np.argsort(w_s)[::-1][:6]:
                if w_s[idx_m] < 1e-4:
                    break
                cfg_s, L_m = ak_tags[idx_m]
                a_name, mode = cfg_s.split("/")
                alpha = ALPHABETS[a_name]
                lpi, lT, inv_p = alpha_lms[a_name]
                r_m = exact_autokey_1sub(
                    _encode(ct97, alpha), BC_START, _encode(bc11, alpha), mode, L_m, lpi, lT, "english",
                    ene_slice=ENE_SLICE, max_ene_components=24,
                )
                acc += float(w_s[idx_m]) * r_m["ene_posterior"][:, inv_p]
                ws += float(w_s[idx_m])
            if ws > 0:
                ene_ak_s = acc / ws

        # 5-model equal-prior posterior: [RK_clean, RK_1sub, AK_clean, AK_1sub, NULL]
        m5 = np.array([lp_rk_clean, lp_rk_sub, lp_ak_clean, lp_ak_sub, log_p_null], dtype=np.float64)
        p5 = np.exp(m5 - logsumexp_1d(m5))
        ene_null = np.full((13, 26), 1.0 / 26.0)
        ene_bma = p5[0] * ene_rk_c + p5[1] * ene_rk_s + p5[2] * ene_ak_c + p5[3] * ene_ak_s + p5[4] * ene_null
        ene_bma_out = np.round(ene_bma, 6).tolist()
        ene_ak_sub_out = np.round(ene_ak_s, 6).tolist()
    else:
        m5 = np.array([lp_rk_clean, lp_rk_sub, lp_ak_clean, lp_ak_sub, log_p_null], dtype=np.float64)
        p5 = np.exp(m5 - logsumexp_1d(m5))

    return {
        "trial_id": tid,
        "ln_bf_rk_clean_vs_null": round(lp_rk_clean - log_p_null, 6),
        "ln_bf_rk_1sub_vs_null": round(lp_rk_sub - log_p_null, 6),
        "ln_bf_ak_clean_vs_null": round(lp_ak_clean - log_p_null, 6) if math.isfinite(lp_ak_clean) else None,
        "ln_bf_ak_1sub_vs_null": round(lp_ak_sub - log_p_null, 6) if math.isfinite(lp_ak_sub) else None,
        "ln_bf_ak_1sub_vs_rk_1sub": round(lp_ak_sub - lp_rk_sub, 6) if math.isfinite(lp_ak_sub) else None,
        "ln_bf_ak_1sub_vs_ak_clean": round(lp_ak_sub - lp_ak_clean, 6) if (math.isfinite(lp_ak_sub) and math.isfinite(lp_ak_clean)) else None,
        "ln_bf_rk_1sub_vs_rk_clean": round(lp_rk_sub - lp_rk_clean, 6),
        "best_ak_1sub_cfg_L": [best_ak_s_cfg, best_ak_s_L],
        "posterior_5model_rkC_rkS_akC_akS_null": [round(float(x), 6) for x in p5],
        "loc_post_rk_1sub": np.round(loc_post_rk, 6).tolist(),
        "loc_post_ak_1sub": np.round(loc_post_ak, 6).tolist(),
        "ene_pred_bma5": ene_bma_out,
        "ene_pred_ak_1sub": ene_ak_sub_out,
    }


def score_del_trial(args: tuple[str, str, str]) -> dict[str, Any]:
    """Run exact clean + 98->97 deletion inference for secondary family."""
    tid, ct97, bc11 = args
    alpha_lms = _load_alpha_lms()
    log_p_null = -97.0 * math.log(26.0)

    rk_c_lps, rk_d_lps = [], []
    rk_d_locs = []
    ak_d_lps = []
    ak_d_locs = []
    ak_tags = []

    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, _ = alpha_lms[a_name]
        ct_a = _encode(ct97, alpha)
        bc_a = _encode(bc11, alpha)

        rk_c_lps.append(exact_rk_inference(ct_a, BC_START, bc_a, mode, lpi, lT)["log_p_c_given_bc"])
        rd = exact_rk_1del(ct_a, BC_START, bc_a, mode, lpi, lT)
        rk_d_lps.append(rd["log_p_c_given_bc"])
        rk_d_locs.append(rd["del_loc_posterior"])

        for L in PRIMER_RANGE_DEL:
            ak_tags.append((f"{a_name}/{mode}", L))
            ad = exact_autokey_1del(ct_a, BC_START, bc_a, mode, L, lpi, lT, "english")
            if ad["feasible"]:
                ak_d_lps.append(ad["log_p_c_given_bc"])
                ak_d_locs.append(ad["del_loc_posterior"])
            else:
                ak_d_lps.append(-math.inf)
                ak_d_locs.append(np.full(88, 1.0 / 88.0))

    lp_rk_c = logsumexp_1d(np.array(rk_c_lps)) - math.log(6)
    rk_d_arr = np.array(rk_d_lps)
    lp_rk_d = logsumexp_1d(rk_d_arr) - math.log(6)
    w_rk_d = np.exp(rk_d_arr - logsumexp_1d(rk_d_arr))
    loc_rk_d = np.sum(w_rk_d[:, None] * np.stack(rk_d_locs, axis=0), axis=0)

    ak_d_arr = np.array(ak_d_lps)
    lse_ak_d = logsumexp_1d(ak_d_arr)
    lp_ak_d = lse_ak_d - math.log(len(ak_tags)) if math.isfinite(lse_ak_d) else -math.inf
    if math.isfinite(lse_ak_d):
        w_ak_d = np.exp(ak_d_arr - lse_ak_d)
        loc_ak_d = np.sum(w_ak_d[:, None] * np.stack(ak_d_locs, axis=0), axis=0)
        best_idx = int(np.argmax(ak_d_arr))
        best_ak_d = list(ak_tags[best_idx])
    else:
        loc_ak_d = np.full(88, 1.0 / 88.0)
        best_ak_d = [None, -1]

    return {
        "trial_id": tid,
        "ln_bf_rk_clean_vs_null": round(lp_rk_c - log_p_null, 6),
        "ln_bf_rk_1del_vs_null": round(lp_rk_d - log_p_null, 6),
        "ln_bf_ak_1del_vs_null": round(lp_ak_d - log_p_null, 6) if math.isfinite(lp_ak_d) else None,
        "ln_bf_ak_1del_vs_rk_1del": round(lp_ak_d - lp_rk_d, 6) if math.isfinite(lp_ak_d) else None,
        "best_ak_1del_cfg_L": best_ak_d,
        "del_loc_post_rk": np.round(loc_rk_d, 6).tolist(),
        "del_loc_post_ak": np.round(loc_ak_d, 6).tolist(),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Primary 1-sub benchmark (144 trials, max_workers=2)
    sub_lines = (DATASET_DIR / "public_sub_bc_only.tsv").read_text(encoding="utf-8").strip().splitlines()
    sub_tasks = [(*line.split("\t"), True) for line in sub_lines[1:]]

    sub_out_path = RESULTS_DIR / "sub_predictions.jsonl"
    sub_done: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(score_sub_trial, task) for task in sub_tasks]
        with sub_out_path.open("w", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                rec = fut.result()
                sub_done.append(rec)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if len(sub_done) % 36 == 0:
                    print(f"  [E1_ct_sub] {len(sub_done)}/{len(sub_tasks)} trials ({time.perf_counter() - t0:.1f}s)", flush=True)

    t1 = time.perf_counter()

    # 2. Matched whole-pipeline K4 shuffles (20 multiplicity-preserving K4 shuffles through exact same clean+1sub pipeline)
    rng = random.Random(0x4B34580F)
    k4_shuf_tasks = []
    for i in range(20):
        arr = list(K4_CIPHERTEXT)
        rng.shuffle(arr)
        k4_shuf_tasks.append((f"k4_shuf_{i:02d}", "".join(arr), CRIBS[63], False))

    k4_shuf_res = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for rec in ex.map(score_sub_trial, k4_shuf_tasks):
            k4_shuf_res.append(rec)
    print(f"  [K4 shuffles] 20/20 done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 3. Secondary 98->97 deletion benchmark (first 36 trials = 12 per condition across unseen clusters, max_workers=2)
    # Wait: run ALL 72 trials if fast! Let's run all 72 trials with max_workers=2.
    del_lines = (DATASET_DIR / "public_del_bc_only.tsv").read_text(encoding="utf-8").strip().splitlines()
    del_tasks = [tuple(line.split("\t")) for line in del_lines[1:]]
    del_out_path = RESULTS_DIR / "del_predictions.jsonl"
    del_done: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(score_del_trial, task) for task in del_tasks]
        with del_out_path.open("w", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                rec = fut.result()
                del_done.append(rec)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if len(del_done) % 24 == 0:
                    print(f"  [E1_ct_del] {len(del_done)}/{len(del_tasks)} trials ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. Frozen single Real-K4 replay (both 1-sub and 98->97 1-del, BC-only input)
    k4_sub_rec = score_sub_trial(("REAL_K4_REPLAY_SUB", K4_CIPHERTEXT, CRIBS[63], True))
    k4_del_rec = score_del_trial(("REAL_K4_REPLAY_DEL", K4_CIPHERTEXT, CRIBS[63]))

    k4_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "wall_elapsed_sec": round(time.perf_counter() - t0, 2),
        "sub_elapsed_sec": round(t1 - t0, 2),
        "sub_predictions_sha256": hashlib.sha256(sub_out_path.read_bytes()).hexdigest(),
        "del_predictions_sha256": hashlib.sha256(del_out_path.read_bytes()).hexdigest(),
        "k4_sub_replay": k4_sub_rec,
        "k4_del_replay": k4_del_rec,
        "k4_matched_shuffles_20": k4_shuf_res,
    }
    k4_path = RESULTS_DIR / "k4_error_replay.json"
    k4_path.write_text(json.dumps(k4_payload, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.perf_counter() - t0:.1f}s! Saved {k4_path}", flush=True)
    print(
        f"K4 1-sub replay: lnBF(RK_c)={k4_sub_rec['ln_bf_rk_clean_vs_null']:.3f}, "
        f"lnBF(RK_1sub)={k4_sub_rec['ln_bf_rk_1sub_vs_null']:.3f}, "
        f"lnBF(AK_c)={k4_sub_rec['ln_bf_ak_clean_vs_null']}, "
        f"lnBF(AK_1sub)={k4_sub_rec['ln_bf_ak_1sub_vs_null']}, "
        f"post5={k4_sub_rec['posterior_5model_rkC_rkS_akC_akS_null']}"
    )
    print(
        f"K4 1-del replay: lnBF(RK_1del)={k4_del_rec['ln_bf_rk_1del_vs_null']:.3f}, "
        f"lnBF(AK_1del)={k4_del_rec['ln_bf_ak_1del_vs_null']}"
    )


if __name__ == "__main__":
    main()
