"""Strictly blinded full-97-char cross-register factorial inference runner.

Reads ONLY dataset/public_bc_only.tsv and lm_registers.npz.
NEVER touches dataset/truth.json or EASTNORTHEAST (21..33).

Evaluates all 9 (LM_P, LM_K) register pairs x 6 K1/K2 tableaux = 54 exact HMMs
per trial (plus splice-reset sensitivity on {21, 34, 63, 74}), plus 30 matched
whole-pipeline K4 shuffles and a single frozen Real-K4 replay.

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
REG_DIR = Path(__file__).resolve().parent
DATASET_DIR = REG_DIR / "dataset"
RESULTS_DIR = REG_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(ID_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from exact_models import key_from_cp, log_prob_crib_block, logsumexp_1d, logsumexp_axis

REGISTERS = ("literary", "expedition_nav", "technical_inst")
REG_PAIRS = [(rp, rk) for rp in REGISTERS for rk in REGISTERS]  # 9 pairs
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
BC_START = 63
ENE_SLICE = slice(21, 34)
SPLICE_RESETS = {21, 34, 63, 74}


def exact_rk_with_resets(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    log_pi_p: np.ndarray,
    log_T_p: np.ndarray,
    log_pi_k: np.ndarray,
    log_T_k: np.ndarray,
    pt_resets: set[int] | None = None,
    need_marginals: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Exact 26-state HMM returning (log_p_c_given_bc [nats], optional posterior_marginals[97, 26])."""
    N = len(ct)
    A = 26
    rs = pt_resets or set()
    p_grid = np.arange(A, dtype=np.int64)
    k_of_p = np.empty((N, A), dtype=np.int64)
    for i in range(N):
        k_of_p[i] = key_from_cp(int(ct[i]), p_grid, mode, A)

    clamped = np.zeros((N, A), dtype=np.float64)
    for idx, val in enumerate(bc_vals):
        pos = bc_start + idx
        clamped[pos, :] = -np.inf
        clamped[pos, int(val)] = 0.0

    alpha = np.full((N, A), -np.inf, dtype=np.float64)
    alpha[0] = log_pi_p + log_pi_k[k_of_p[0]] + clamped[0]
    log_M = np.empty((N - 1, A, A), dtype=np.float64) if need_marginals else None

    for i in range(1, N):
        tp = np.broadcast_to(log_pi_p[None, :], (A, A)) if i in rs else log_T_p
        M_i = tp + log_T_k[k_of_p[i - 1][:, None], k_of_p[i][None, :]] + clamped[i][None, :]
        if log_M is not None:
            log_M[i - 1] = M_i
        alpha[i] = logsumexp_axis(alpha[i - 1][:, None] + M_i, axis=0)

    log_joint = logsumexp_1d(alpha[N - 1])
    log_p_bc = log_prob_crib_block(bc_start, bc_vals, log_pi_p, log_T_p)
    log_cond = log_joint - log_p_bc

    if not need_marginals:
        return float(log_cond), None

    assert log_M is not None
    beta = np.zeros((N, A), dtype=np.float64)
    for i in range(N - 2, -1, -1):
        beta[i] = logsumexp_axis(log_M[i] + beta[i + 1][None, :], axis=1)
    post = np.exp(alpha + beta - log_joint)
    post /= post.sum(axis=1, keepdims=True)
    return float(log_cond), post


def _load_lms() -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    data = np.load(REG_DIR / "lm_registers.npz")
    out = {}
    for a_name, alpha in ALPHABETS.items():
        perm = np.array([ord(c) - ord("A") for c in alpha], dtype=np.int64)
        inv_perm = np.empty(26, dtype=np.int64)
        inv_perm[perm] = np.arange(26, dtype=np.int64)
        for reg in REGISTERS:
            lpi = data[f"{reg}_log_pi"][perm]
            lT = data[f"{reg}_log_T"][np.ix_(perm, perm)]
            out[(a_name, reg)] = (lpi, lT, inv_perm)
    return out


def _encode(s: str, alpha: str) -> np.ndarray:
    idx = {c: i for i, c in enumerate(alpha)}
    return np.array([idx[c] for c in s], dtype=np.int64)


def score_trial(args: tuple[str, str, str, bool, bool]) -> dict[str, Any]:
    tid, ct97, bc11, need_ene, do_reset = args
    lms = _load_lms()
    log_p_null = -97.0 * math.log(26.0)

    pair_ln_bf: dict[str, float] = {}
    pair_ln_bf_reset: dict[str, float] = {}
    pair_ene_preds: dict[str, np.ndarray] = {}

    for rp, rk in REG_PAIRS:
        key_name = f"{rp}__{rk}"
        lps = []
        lps_r = []
        enes = []
        for a_name, mode in BASE_CONFIGS:
            alpha = ALPHABETS[a_name]
            lpi_p, lT_p, inv_p = lms[(a_name, rp)]
            lpi_k, lT_k, _ = lms[(a_name, rk)]
            ct_a = _encode(ct97, alpha)
            bc_a = _encode(bc11, alpha)

            lp, post = exact_rk_with_resets(ct_a, BC_START, bc_a, mode, lpi_p, lT_p, lpi_k, lT_k, None, need_ene)
            lps.append(lp)
            if need_ene and post is not None:
                enes.append(post[ENE_SLICE][:, inv_p])
            if do_reset:
                lpr, _ = exact_rk_with_resets(ct_a, BC_START, bc_a, mode, lpi_p, lT_p, lpi_k, lT_k, SPLICE_RESETS, False)
                lps_r.append(lpr)

        arr = np.array(lps, dtype=np.float64)
        lse = logsumexp_1d(arr)
        pair_ln_bf[key_name] = round(float(lse - math.log(6) - log_p_null), 6)
        if do_reset:
            pair_ln_bf_reset[key_name] = round(float(logsumexp_1d(np.array(lps_r)) - math.log(6) - log_p_null), 6)
        if need_ene:
            w = np.exp(arr - lse)
            pair_ene_preds[key_name] = np.sum(w[:, None, None] * np.stack(enes, axis=0), axis=0)

    # Predetermined uniform 1/9 mixture over all 9 (P_reg, K_reg) pairs
    all_bfs = np.array([pair_ln_bf[f"{rp}__{rk}"] for rp, rk in REG_PAIRS], dtype=np.float64)
    lse_mix = logsumexp_1d(all_bfs)
    ln_bf_mix = float(lse_mix - math.log(len(REG_PAIRS)))

    # BC-only selected top register pair
    best_idx = int(np.argmax(all_bfs))
    best_pair_name = f"{REG_PAIRS[best_idx][0]}__{REG_PAIRS[best_idx][1]}"
    ln_bf_bc_sel = float(all_bfs[best_idx])

    ene_lit_out = None
    ene_mix_out = None
    if need_ene:
        w_mix = np.exp(all_bfs - lse_mix)
        ene_mix = np.sum(
            w_mix[:, None, None] * np.stack([pair_ene_preds[f"{rp}__{rk}"] for rp, rk in REG_PAIRS], axis=0),
            axis=0,
        )
        ene_lit_out = np.round(pair_ene_preds["literary__literary"], 6).tolist()
        ene_mix_out = np.round(ene_mix, 6).tolist()

    return {
        "trial_id": tid,
        "ln_bf_lit_only": pair_ln_bf["literary__literary"],
        "ln_bf_predet_mix": round(ln_bf_mix, 6),
        "ln_bf_bc_selected": round(ln_bf_bc_sel, 6),
        "bc_selected_pair": best_pair_name,
        "per_pair_ln_bf": pair_ln_bf,
        "per_pair_ln_bf_reset": pair_ln_bf_reset if do_reset else None,
        "ene_pred_lit_only": ene_lit_out,
        "ene_pred_predet_mix": ene_mix_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    lines = (DATASET_DIR / "public_bc_only.tsv").read_text(encoding="utf-8").strip().splitlines()
    tasks = [(*line.split("\t"), True, True) for line in lines[1:]]

    pred_path = RESULTS_DIR / "predictions.jsonl"
    done = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(score_trial, t) for t in tasks]
        with pred_path.open("w", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                rec = fut.result()
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done += 1
                if done % 84 == 0:
                    print(f"  [register] {done}/{len(tasks)} trials ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 30 matched whole-pipeline K4 shuffles
    rng = random.Random(0x4B34AE61)
    shuf_tasks = []
    for i in range(30):
        arr = list(K4_CIPHERTEXT)
        rng.shuffle(arr)
        shuf_tasks.append((f"k4_shuf_{i:02d}", "".join(arr), CRIBS[63], False, True))

    shuf_res = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for rec in ex.map(score_trial, shuf_tasks):
            shuf_res.append(rec)

    # Single frozen Real-K4 replay
    k4_rec = score_trial(("REAL_K4_REPLAY", K4_CIPHERTEXT, CRIBS[63], True, True))
    k4_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "wall_elapsed_sec": round(time.perf_counter() - t0, 2),
        "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
        "k4_replay": k4_rec,
        "k4_matched_shuffles_30": shuf_res,
    }
    k4_path = RESULTS_DIR / "k4_register_replay.json"
    k4_path.write_text(json.dumps(k4_payload, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.perf_counter() - t0:.1f}s! Saved {k4_path}")
    print(
        f"K4 replay: lit_only={k4_rec['ln_bf_lit_only']:.3f}, "
        f"predet_mix={k4_rec['ln_bf_predet_mix']:.3f}, "
        f"bc_sel={k4_rec['ln_bf_bc_selected']:.3f} ({k4_rec['bc_selected_pair']})"
    )


if __name__ == "__main__":
    main()
