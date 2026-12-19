"""Strictly blinded 4-way + phase-reset inference runner under
experiments/running_key_followup/periodic_control/.

Reads ONLY public_main.tsv, public_decay.tsv, public_reset.tsv, and identification/lm_bigram.npz.
NEVER touches truth_*.json or EASTNORTHEAST (21..33).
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
PER_DIR = Path(__file__).resolve().parent
DATASET_DIR = PER_DIR / "dataset"
RESULTS_DIR = PER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(ID_DIR), str(PER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from exact_models import exact_autokey_inference, exact_rk_inference, logsumexp_1d
from periodic_models import exact_periodic_1reset, exact_periodic_inference

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
P_RANGE = list(range(5, 21))
P_RESET_RANGE = list(range(5, 12))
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


def score_4way_trial(args: tuple[str, str, str, bool, bool]) -> dict[str, Any]:
    tid, ct97, bc11, need_ene, do_reset = args
    lms = _load_lms()
    log_p_null = -97.0 * math.log(26.0)

    # 1. H_RK
    rk_lps, rk_enes = [], []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, inv = lms[a_name]
        r = exact_rk_inference(_enc(ct97, alpha), BC_START, _enc(bc11, alpha), mode, lpi, lT)
        rk_lps.append(r["log_p_c_given_bc"])
        if need_ene:
            rk_enes.append(r["posterior_marginals"][ENE_SLICE][:, inv])
    rk_arr = np.array(rk_lps)
    lp_rk = logsumexp_1d(rk_arr) - math.log(6)

    # 2. H_PER (english & uniform, p=5..20)
    pe_lps, pu_lps, per_tags = [], [], []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, _ = lms[a_name]
        ct_a, bc_a = _enc(ct97, alpha), _enc(bc11, alpha)
        for p in P_RANGE:
            per_tags.append((f"{a_name}/{mode}", p))
            re = exact_periodic_inference(ct_a, BC_START, bc_a, mode, p, lpi, lT, "english", False)
            ru = exact_periodic_inference(ct_a, BC_START, bc_a, mode, p, lpi, lT, "uniform", False)
            pe_lps.append(re["log_p_c_given_bc"] if re["feasible"] else -math.inf)
            pu_lps.append(ru["log_p_c_given_bc"] if ru["feasible"] else -math.inf)
    pe_arr, pu_arr = np.array(pe_lps), np.array(pu_lps)
    lse_pe, lse_pu = logsumexp_1d(pe_arr), logsumexp_1d(pu_arr)
    lp_pe = lse_pe - math.log(len(per_tags)) if math.isfinite(lse_pe) else -math.inf
    lp_pu = lse_pu - math.log(len(per_tags)) if math.isfinite(lse_pu) else -math.inf
    best_pe_cfg, best_pe_p = per_tags[int(np.argmax(pe_arr))] if math.isfinite(lse_pe) else (None, -1)
    best_pu_cfg, best_pu_p = per_tags[int(np.argmax(pu_arr))] if math.isfinite(lse_pu) else (None, -1)

    # 3. H_AK (english, L=5..20)
    ak_lps, ak_tags = [], []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, _ = lms[a_name]
        ct_a, bc_a = _enc(ct97, alpha), _enc(bc11, alpha)
        for L in P_RANGE:
            ak_tags.append((f"{a_name}/{mode}", L))
            ra = exact_autokey_inference(ct_a, BC_START, bc_a, mode, L, lpi, lT, "english")
            ak_lps.append(ra["log_p_c_given_bc"] if ra["feasible"] else -math.inf)
    ak_arr = np.array(ak_lps)
    lse_ak = logsumexp_1d(ak_arr)
    lp_ak = lse_ak - math.log(len(ak_tags)) if math.isfinite(lse_ak) else -math.inf
    best_ak_cfg, best_ak_L = ak_tags[int(np.argmax(ak_arr))] if math.isfinite(lse_ak) else (None, -1)

    # 4. Optional Extension: H_PER_RESET (1 breakpoint, p=5..11)
    lp_res = None
    if do_reset:
        res_lps = []
        for a_name, mode in BASE_CONFIGS:
            alpha = ALPHABETS[a_name]
            lpi, lT, _ = lms[a_name]
            ct_a, bc_a = _enc(ct97, alpha), _enc(bc11, alpha)
            for p in P_RESET_RANGE:
                rr = exact_periodic_1reset(ct_a, BC_START, bc_a, mode, p, lpi, lT, "english")
                res_lps.append(rr["log_p_c_given_bc"] if rr["feasible"] else -math.inf)
        lse_r = logsumexp_1d(np.array(res_lps))
        lp_res = round(float(lse_r - math.log(len(res_lps)) - log_p_null), 6) if math.isfinite(lse_r) else None

    # 4-way equal-prior posterior [H_RK, H_PER_eng, H_AK, H_NULL]
    m4 = np.array([lp_rk, lp_pe, lp_ak, log_p_null], dtype=np.float64)
    p4 = np.exp(m4 - logsumexp_1d(m4))

    ene_bma4 = None
    if need_ene:
        w_rk = np.exp(rk_arr - logsumexp_1d(rk_arr))
        ene_rk = np.sum(w_rk[:, None, None] * np.stack(rk_enes, axis=0), axis=0)
        ene_pe = np.full((13, 26), 1.0 / 26.0)
        if math.isfinite(lse_pe):
            w_p = np.exp(pe_arr - lse_pe)
            acc, ws = np.zeros((13, 26)), 0.0
            for idx_m in np.argsort(w_p)[::-1][:8]:
                if w_p[idx_m] < 1e-4:
                    break
                cfg_s, pm = per_tags[idx_m]
                a_n, md = cfg_s.split("/")
                lpi, lT, inv = lms[a_n]
                rm = exact_periodic_inference(_enc(ct97, ALPHABETS[a_n]), BC_START, _enc(bc11, ALPHABETS[a_n]), md, pm, lpi, lT, "english", True)
                acc += float(w_p[idx_m]) * rm["posterior_marginals"][ENE_SLICE][:, inv]
                ws += float(w_p[idx_m])
            if ws > 0:
                ene_pe = acc / ws
        ene_ak = np.full((13, 26), 1.0 / 26.0)
        if math.isfinite(lse_ak):
            w_a = np.exp(ak_arr - lse_ak)
            acc, ws = np.zeros((13, 26)), 0.0
            for idx_m in np.argsort(w_a)[::-1][:8]:
                if w_a[idx_m] < 1e-4:
                    break
                cfg_s, lm_v = ak_tags[idx_m]
                a_n, md = cfg_s.split("/")
                lpi, lT, inv = lms[a_n]
                rm = exact_autokey_inference(_enc(ct97, ALPHABETS[a_n]), BC_START, _enc(bc11, ALPHABETS[a_n]), md, lm_v, lpi, lT, "english")
                acc += float(w_a[idx_m]) * rm["posterior_marginals"][ENE_SLICE][:, inv]
                ws += float(w_a[idx_m])
            if ws > 0:
                ene_ak = acc / ws
        ene_null = np.full((13, 26), 1.0 / 26.0)
        ene_bma4 = np.round(p4[0] * ene_rk + p4[1] * ene_pe + p4[2] * ene_ak + p4[3] * ene_null, 6).tolist()

    return {
        "trial_id": tid,
        "ln_bf_rk_vs_null": round(lp_rk - log_p_null, 6),
        "ln_bf_per_eng_vs_null": round(lp_pe - log_p_null, 6) if math.isfinite(lp_pe) else None,
        "ln_bf_per_uni_vs_null": round(lp_pu - log_p_null, 6) if math.isfinite(lp_pu) else None,
        "ln_bf_ak_vs_null": round(lp_ak - log_p_null, 6) if math.isfinite(lp_ak) else None,
        "ln_bf_per_reset_vs_null": lp_res,
        "best_per_eng": [best_pe_cfg, best_pe_p],
        "best_per_uni": [best_pu_cfg, best_pu_p],
        "best_ak": [best_ak_cfg, best_ak_L],
        "posterior_4way_rk_per_ak_null": [round(float(x), 6) for x in p4],
        "ene_pred_bma4": ene_bma4,
    }


def score_decay_trial(args: tuple[str, str, str, int]) -> dict[str, Any]:
    """Compare exact H_PER(p_true) vs H_RK on decay-curve trial (all 6 tableaux)."""
    tid, ct97, bc11, p_eval = args
    lms = _load_lms()
    rk_lps, pe_lps, pu_lps = [], [], []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, _ = lms[a_name]
        ct_a, bc_a = _enc(ct97, alpha), _enc(bc11, alpha)
        rk_lps.append(exact_rk_inference(ct_a, BC_START, bc_a, mode, lpi, lT)["log_p_c_given_bc"])
        re = exact_periodic_inference(ct_a, BC_START, bc_a, mode, p_eval, lpi, lT, "english", False)
        ru = exact_periodic_inference(ct_a, BC_START, bc_a, mode, p_eval, lpi, lT, "uniform", False)
        pe_lps.append(re["log_p_c_given_bc"] if re["feasible"] else -math.inf)
        pu_lps.append(ru["log_p_c_given_bc"] if ru["feasible"] else -math.inf)
    lp_rk = logsumexp_1d(np.array(rk_lps)) - math.log(6)
    lp_pe = logsumexp_1d(np.array(pe_lps)) - math.log(6)
    lp_pu = logsumexp_1d(np.array(pu_lps)) - math.log(6)
    return {
        "trial_id": tid,
        "p_eval": p_eval,
        "ln_bf_per_eng_vs_rk": round(float(lp_pe - lp_rk), 6),
        "ln_bf_per_uni_vs_rk": round(float(lp_pu - lp_rk), 6),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Main 144 4-way trials
    main_lines = (DATASET_DIR / "public_main.tsv").read_text(encoding="utf-8").strip().splitlines()
    main_tasks = [(*line.split("\t"), True, False) for line in main_lines[1:]]
    p_main_out = RESULTS_DIR / "main_predictions.jsonl"
    done = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(score_4way_trial, t) for t in main_tasks]
        with p_main_out.open("w", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                fout.write(json.dumps(fut.result()) + "\n")
                fout.flush()
                done += 1
                if done % 48 == 0:
                    print(f"  [main 4-way] {done}/{len(main_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Reset extension 96 trials
    res_lines = (DATASET_DIR / "public_reset.tsv").read_text(encoding="utf-8").strip().splitlines()
    res_tasks = [(*line.split("\t"), False, True) for line in res_lines[1:]]
    p_res_out = RESULTS_DIR / "reset_predictions.jsonl"
    with ProcessPoolExecutor(max_workers=2) as ex:
        with p_res_out.open("w", encoding="utf-8") as fout:
            for rec in ex.map(score_4way_trial, res_tasks):
                fout.write(json.dumps(rec) + "\n")
    print(f"  [reset ext] {len(res_tasks)}/{len(res_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Decay curve 240 trials (evaluating exact p_true vs H_RK)
    dec_truth = json.loads((DATASET_DIR / "truth_decay.json").read_text(encoding="utf-8"))
    dec_tasks = [(t["trial_id"], t["ciphertext_97"], t["bc_11"], t["period"]) for t in dec_truth]
    p_dec_out = RESULTS_DIR / "decay_predictions.jsonl"
    with ProcessPoolExecutor(max_workers=2) as ex:
        with p_dec_out.open("w", encoding="utf-8") as fout:
            for rec in ex.map(score_decay_trial, dec_tasks):
                fout.write(json.dumps(rec) + "\n")
    print(f"  [decay curve] {len(dec_tasks)}/{len(dec_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. 30 matched whole-pipeline K4 shuffles + Single frozen Real-K4 replay
    rng = random.Random(0x4B349E21)
    shuf_tasks = []
    for i in range(30):
        arr = list(K4_CIPHERTEXT)
        rng.shuffle(arr)
        shuf_tasks.append((f"k4_shuf_{i:02d}", "".join(arr), CRIBS[63], False, True))
    with ProcessPoolExecutor(max_workers=2) as ex:
        shuf_res = list(ex.map(score_4way_trial, shuf_tasks))

    k4_rec = score_4way_trial(("REAL_K4_REPLAY", K4_CIPHERTEXT, CRIBS[63], True, True))
    k4_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "wall_elapsed_sec": round(time.perf_counter() - t0, 2),
        "main_predictions_sha256": hashlib.sha256(p_main_out.read_bytes()).hexdigest(),
        "k4_replay": k4_rec,
        "k4_matched_shuffles_30": shuf_res,
    }
    k4_path = RESULTS_DIR / "k4_4way_replay.json"
    k4_path.write_text(json.dumps(k4_payload, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {k4_path}")
    print(
        f"K4 4-way replay: RK={k4_rec['ln_bf_rk_vs_null']:.3f}, PER_eng={k4_rec['ln_bf_per_eng_vs_null']}, "
        f"PER_uni={k4_rec['ln_bf_per_uni_vs_null']}, AK={k4_rec['ln_bf_ak_vs_null']}, "
        f"PER_RESET={k4_rec['ln_bf_per_reset_vs_null']}"
    )


if __name__ == "__main__":
    main()
