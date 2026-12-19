#!/usr/bin/env python3
"""Phase 2: Fully Blinded Candidate Generation & Clue-Placement Pipeline.

STRICT BLINDING GUARANTEE:
  - This script NEVER reads or imports sealed_labels.json.
  - Extra plaintext letters (outside BC 63..73 and ENE 21..33) are queried ONLY via
    ClueOracle.reveal_letter(), which logs every query to clue_oracle_audit.jsonl.
  - Candidate lists L_blind (M=40), posterior masses, queried positions, abstention flags,
    and untouched ENE prediction vectors (13x26) are frozen to frozen_blind_outputs.json
    and cryptographically hashed (SHA-256) into audit_hashes.json BEFORE Phase 3 opens
    sealed_labels.json.

Strictly <= 2 compute threads. NO actual K4 ciphertext is used.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    ENE_START,
    N_K4,
)
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    train_disjoint_english_trigram,
)
from experiments.running_key_followup.table_neighborhood.stage2_full97_hmm_rerank import (
    BC_CRIB_DICT,
)
from experiments.running_key_followup.open_alphabet.stage1_mcmc_screen import (
    batched_full97_forward_hmm as eval_batch_hmm97,
    log_prefix_prior,
    prefix_to_canon_arrays,
    propose_prefix_move,
)
from experiments.running_key_followup.clue_blind.clue_oracle import (
    ALLOWED_QUERY_POS,
    ClueOracle,
)

OUT_DIR = Path(__file__).resolve().parent
PUBLIC_PATH = OUT_DIR / "public_benchmark.json"
SEALED_PATH = OUT_DIR / "sealed_labels.json"  # Passed ONLY to ClueOracle & SHA-256 hasher!
NULL_CAL_PATH = OUT_DIR / "null_calibration.json"
AUDIT_LOG_PATH = OUT_DIR / "clue_oracle_audit.jsonl"
CHECKPOINT_PATH = OUT_DIR / "blind_checkpoints.jsonl"
FROZEN_OUT_PATH = OUT_DIR / "frozen_blind_outputs.json"
HASHES_PATH = OUT_DIR / "audit_hashes.json"

POOL_M = 40
CLUE_BUDGETS = (0, 4, 8, 12)
POLICIES = ("contiguous", "random", "mi_table", "neg_control")
ABSTAIN_MASS_THRESH = 0.80


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ca_from_inv(inv_u8: np.ndarray) -> str:
    return "".join(chr(int(x) + 65) for x in inv_u8)


def arrays_from_ca(ca: str) -> tuple[np.ndarray, np.ndarray]:
    inv = np.frombuffer(ca.encode("ascii"), dtype=np.uint8) - 65
    pos = np.empty(26, dtype=np.uint8)
    pos[inv] = np.arange(26, dtype=np.uint8)
    return pos, inv


def eval_batch_hmm97_fb(
    ct_u8: np.ndarray,
    pos_batch: np.ndarray,   # (B, 26)
    inv_batch: np.ndarray,   # (B, 26)
    modes_b: np.ndarray,     # (B,) int32
    deltas_b: np.ndarray,    # (B,) int32
    p1: np.ndarray,          # (26,)
    p2: np.ndarray,          # (26, 26)
    crib_dict: dict[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact 26-state Full-97 Two-Text Order-1 HMM forward-backward.

    Returns:
      log_marg: (B,) exact log P(C_0..96, crib_dict | h_b)
      post:     (B, 97, 26) exact posterior P(P_t = p | C_0..96, crib_dict, h_b)
    """
    B = pos_batch.shape[0]
    N = len(ct_u8)
    all_p = np.arange(26, dtype=np.int16)
    row_b = np.arange(B, dtype=np.int32)[:, None, None]

    c_ranks = pos_batch[:, ct_u8].astype(np.int16)  # (B, 97)
    p_ranks = pos_batch[:, all_p].astype(np.int16)  # (B, 26)
    d_b = deltas_b[:, None, None].astype(np.int16)  # (B, 1, 1)

    k_ranks = np.empty((B, N, 26), dtype=np.int16)
    m0 = (modes_b == 0)
    m1 = (modes_b == 1)
    m2 = (modes_b == 2)
    if np.any(m0):
        k_ranks[m0] = (c_ranks[m0, :, None] - p_ranks[m0, None, :] - d_b[m0]) % 26
    if np.any(m1):
        k_ranks[m1] = (c_ranks[m1, :, None] + p_ranks[m1, None, :] - d_b[m1]) % 26
    if np.any(m2):
        k_ranks[m2] = (p_ranks[m2, None, :] - c_ranks[m2, :, None] + d_b[m2]) % 26

    k_az = inv_batch[row_b, k_ranks]  # (B, 97, 26)

    alphas = np.empty((B, N, 26), dtype=np.float64)
    alpha = p1[None, :] * p1[k_az[:, 0, :]]
    if 0 in crib_dict:
        v = alpha[:, crib_dict[0]].copy()
        alpha[:] = 0.0
        alpha[:, crib_dict[0]] = v
    s = np.maximum(alpha.sum(axis=1), 1e-300)
    alpha /= s[:, None]
    alphas[:, 0, :] = alpha
    log_marg = np.log(s)

    for t in range(1, N):
        T_t = p2[None, :, :] * p2[k_az[:, t - 1, :, None], k_az[:, t, None, :]]
        alpha = np.einsum("bi,bij->bj", alpha, T_t)
        if t in crib_dict:
            v = alpha[:, crib_dict[t]].copy()
            alpha[:] = 0.0
            alpha[:, crib_dict[t]] = v
        s = np.maximum(alpha.sum(axis=1), 1e-300)
        alpha /= s[:, None]
        alphas[:, t, :] = alpha
        log_marg += np.log(s)

    betas = np.empty((B, N, 26), dtype=np.float64)
    beta = np.ones((B, 26), dtype=np.float64)
    betas[:, N - 1, :] = beta
    for t in range(N - 2, -1, -1):
        T_next = p2[None, :, :] * p2[k_az[:, t, :, None], k_az[:, t + 1, None, :]]
        if (t + 1) in crib_dict:
            p_fix = crib_dict[t + 1]
            beta = T_next[:, :, p_fix] * beta[:, p_fix : p_fix + 1]
        else:
            beta = np.einsum("bij,bj->bi", T_next, beta)
        s = np.maximum(beta.sum(axis=1), 1e-300)
        beta /= s[:, None]
        betas[:, t, :] = beta

    post = alphas * betas
    post /= np.maximum(post.sum(axis=2, keepdims=True), 1e-300)
    return log_marg, post


def blind_mcmc_generate_pool(
    ct_u8: np.ndarray,
    crib_dict: dict[int, int],
    p1: np.ndarray,
    p2: np.ndarray,
    q_letter: np.ndarray,
    p_len: dict[int, float],
    *,
    n_chains: int,
    n_steps: int,
    seed: int,
    pool_m: int = POOL_M,
) -> tuple[list[dict[str, Any]], int]:
    """Fully blinded parallel-tempered MCMC over open prefix-alphabet space.

    Returns (top_M_candidates, n_unique_visited).
    """
    rng = random.Random(seed)
    betas = np.array(
        [1.0, 1.0, 1.0, 1.0] + list(np.geomspace(0.85, 0.15, n_chains - 4)),
        dtype=np.float64,
    )
    max_len = max(p_len.keys())
    lens_list = sorted(p_len.keys())
    len_w = [p_len[x] for x in lens_list]

    prefs: list[list[int]] = []
    modes = np.zeros(n_chains, dtype=np.int32)
    deltas = np.zeros(n_chains, dtype=np.int32)
    pos_b = np.empty((n_chains, 26), dtype=np.uint8)
    inv_b = np.empty((n_chains, 26), dtype=np.uint8)
    cur_lprior = np.empty(n_chains, dtype=np.float64)

    for b in range(n_chains):
        L = int(rng.choices(lens_list, weights=len_w, k=1)[0])
        rem_idx = list(range(26))
        rem_w = list(q_letter)
        pref: list[int] = []
        for _ in range(L):
            pick = int(rng.choices(range(len(rem_idx)), weights=rem_w, k=1)[0])
            pref.append(rem_idx.pop(pick))
            rem_w.pop(pick)
        prefs.append(pref)
        modes[b] = rng.randrange(3)
        deltas[b] = rng.randrange(26)
        pm, im = prefix_to_canon_arrays(pref, 26)
        pos_b[b] = pm
        inv_b[b] = im
        cur_lprior[b] = log_prefix_prior(pref, q_letter, p_len)

    cur_ll = eval_batch_hmm97(ct_u8, pos_b, inv_b, modes, deltas, p1, p2, crib_dict)

    visited: dict[tuple[str, int, int], float] = {}
    for b in range(n_chains):
        key = (ca_from_inv(inv_b[b]), int(modes[b]), int(deltas[b]))
        llv = float(cur_ll[b])
        if key not in visited or llv > visited[key]:
            visited[key] = llv

    prop_pos = np.empty((n_chains, 26), dtype=np.uint8)
    prop_inv = np.empty((n_chains, 26), dtype=np.uint8)
    prop_modes = np.empty(n_chains, dtype=np.int32)
    prop_deltas = np.empty(n_chains, dtype=np.int32)
    prop_lprior = np.empty(n_chains, dtype=np.float64)
    prop_lhr = np.empty(n_chains, dtype=np.float64)

    for step in range(n_steps):
        prop_prefs: list[list[int]] = []
        for b in range(n_chains):
            npref, nm, nd, lhr = propose_prefix_move(
                prefs[b], int(modes[b]), int(deltas[b]), 26, max_len, q_letter, True, rng
            )
            prop_prefs.append(npref)
            prop_modes[b] = nm
            prop_deltas[b] = nd
            prop_lhr[b] = lhr
            pm, im = prefix_to_canon_arrays(npref, 26)
            prop_pos[b] = pm
            prop_inv[b] = im
            prop_lprior[b] = log_prefix_prior(npref, q_letter, p_len)

        prop_ll = eval_batch_hmm97(ct_u8, prop_pos, prop_inv, prop_modes, prop_deltas, p1, p2, crib_dict)

        for b in range(n_chains):
            key = (ca_from_inv(prop_inv[b]), int(prop_modes[b]), int(prop_deltas[b]))
            llv = float(prop_ll[b])
            if key not in visited or llv > visited[key]:
                visited[key] = llv

            beta = float(betas[b])
            log_alpha = beta * (llv - float(cur_ll[b])) + (float(prop_lprior[b]) - float(cur_lprior[b])) + float(prop_lhr[b])
            if log_alpha >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_alpha:
                prefs[b] = prop_prefs[b]
                modes[b] = prop_modes[b]
                deltas[b] = prop_deltas[b]
                pos_b[b] = prop_pos[b]
                inv_b[b] = prop_inv[b]
                cur_ll[b] = llv
                cur_lprior[b] = prop_lprior[b]

        # Adjacent replica-exchange swaps
        if step % 2 == 0:
            parity = (step // 2) % 2
            for b in range(parity, n_chains - 1, 2):
                log_sw = (float(betas[b]) - float(betas[b + 1])) * (float(cur_ll[b + 1]) - float(cur_ll[b]))
                if log_sw >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_sw:
                    prefs[b], prefs[b + 1] = prefs[b + 1], prefs[b]
                    modes[b], modes[b + 1] = modes[b + 1], modes[b]
                    deltas[b], deltas[b + 1] = deltas[b + 1], deltas[b]
                    tmp_p = pos_b[b].copy(); pos_b[b] = pos_b[b + 1]; pos_b[b + 1] = tmp_p
                    tmp_i = inv_b[b].copy(); inv_b[b] = inv_b[b + 1]; inv_b[b + 1] = tmp_i
                    cur_ll[b], cur_ll[b + 1] = cur_ll[b + 1], cur_ll[b]
                    cur_lprior[b], cur_lprior[b + 1] = cur_lprior[b + 1], cur_lprior[b]

    ranked = sorted(visited.items(), key=lambda kv: -kv[1])[:pool_m]
    cands = [{"ca": k[0], "m": k[1], "d": k[2], "ll97": v} for k, v in ranked]
    return cands, len(visited)


def summarize_blind_pool(
    ct_u8: np.ndarray,
    cands: list[dict[str, Any]],
    crib_dict: dict[int, int],
    p1: np.ndarray,
    p2: np.ndarray,
    tau_null: float,
    n_unique_visited: int,
    queried_positions: list[int],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute exact HMM posteriors on L_blind, ENE predictions, and abstention decision."""
    M = len(cands)
    pos_b = np.empty((M, 26), dtype=np.uint8)
    inv_b = np.empty((M, 26), dtype=np.uint8)
    modes_b = np.empty(M, dtype=np.int32)
    deltas_b = np.empty(M, dtype=np.int32)
    for i, c in enumerate(cands):
        pm, im = arrays_from_ca(c["ca"])
        pos_b[i] = pm
        inv_b[i] = im
        modes_b[i] = c["m"]
        deltas_b[i] = c["d"]

    log_m, post = eval_batch_hmm97_fb(ct_u8, pos_b, inv_b, modes_b, deltas_b, p1, p2, crib_dict)
    ml = float(log_m.max())
    w = np.exp(log_m - ml)
    w /= float(w.sum())

    order = np.argsort(-log_m)
    top_idx = int(order[0])
    best_ll97_per_char = float(log_m[top_idx]) / float(N_K4)
    top1_mass = float(w[top_idx])
    abstained = bool((best_ll97_per_char <= tau_null) or (top1_mass < ABSTAIN_MASS_THRESH))

    # Model-averaged ENE predictive distribution (13 x 26)
    q_all = np.tensordot(w, post, axes=([0], [0]))  # (97, 26)
    q_all /= np.maximum(q_all.sum(axis=1, keepdims=True), 1e-15)
    q_ene = q_all[ENE_START : ENE_START + 13]

    cand_records = []
    for idx in order:
        i = int(idx)
        cand_records.append({
            "ca": cands[i]["ca"],
            "m": int(cands[i]["m"]),
            "d": int(cands[i]["d"]),
            "ll97": round(float(log_m[i]), 5),
            "w": round(float(w[i]), 6),
        })

    summary = {
        "queried_positions": list(queried_positions),
        "n_unique_visited": int(n_unique_visited),
        "best_ll97_per_char": round(best_ll97_per_char, 6),
        "top1_mass": round(top1_mass, 6),
        "abstained": abstained,
        "claimed_table": None if abstained else {
            "ca": cand_records[0]["ca"],
            "m": cand_records[0]["m"],
            "d": cand_records[0]["d"],
        },
        "candidates": cand_records,
        "ene_pred_probs": [[round(float(x), 4) for x in row] for row in q_ene],
    }
    return summary, w, post


def select_next_mi_position(
    w: np.ndarray,          # (M,)
    post: np.ndarray,       # (M, 97, 26)
    already_obs: set[int],
) -> int:
    """Select allowed position maximizing mutual information I(T; P_i | C, obs) = H(E_T[P_i]) - E_T[H(P_i)]."""
    best_pos = -1
    best_mi = -1.0
    for pos in ALLOWED_QUERY_POS:
        if pos in already_obs:
            continue
        p_t = np.maximum(post[:, pos, :], 1e-15)  # (M, 26)
        p_bar = np.maximum(np.dot(w, p_t), 1e-15)  # (26,)
        h_bar = -float(np.sum(p_bar * np.log2(p_bar)))
        h_cond = -float(np.dot(w, np.sum(p_t * np.log2(p_t), axis=1)))
        mi = h_bar - h_cond
        if mi > best_mi:
            best_mi = mi
            best_pos = pos
    assert best_pos >= 0
    return best_pos


def main() -> None:
    t0 = time.perf_counter()
    lp1, lp2, _, _ = train_disjoint_english_trigram()
    p1, p2 = np.exp(lp1), np.exp(lp2)
    q_letter = p1 / float(p1.sum())
    p_len = {L: 1.0 / 13.0 for L in range(0, 13)}  # uniform prefix length 0..12

    pub = json.loads(PUBLIC_PATH.read_text(encoding="utf-8"))
    cases = pub["cases"]
    null_cal = json.loads(NULL_CAL_PATH.read_text(encoding="utf-8"))["cases"]

    oracle = ClueOracle(SEALED_PATH, AUDIT_LOG_PATH, max_queries=12)

    # Step A: Calibrate tau_null strictly on independent 16-case null calibration set (2 seeds = 32 runs)
    print("[Phase 2] Calibrating tau_null on 16 independent synthetic null CTs (2 seeds)...")
    null_scores: list[float] = []
    for nc_idx, nc in enumerate(null_cal):
        ct_u8 = np.frombuffer(nc["ct"].encode("ascii"), dtype=np.uint8) - 65
        for s_idx in (0, 1):
            cands, _ = blind_mcmc_generate_pool(
                ct_u8, BC_CRIB_DICT, p1, p2, q_letter, p_len,
                n_chains=16, n_steps=30, seed=10000 + nc_idx * 10 + s_idx,
            )
            null_scores.append(cands[0]["ll97"] / float(N_K4))
    tau_null = float(np.percentile(null_scores, 95))
    print(f"  tau_null (95th pct of 32 null runs) = {tau_null:.6f} nats/char (max={max(null_scores):.6f})")

    # Predeclared compute-sensitivity 32-case balanced subset: j in {0, 1, 4, 6} per author (32 in-family)
    # Wait: include controls too so we check null/periodic sensitivity! j in {0, 4, 6, 8} -> 24 in-family + 8 controls = 32 cases
    SENSITIVITY_J = {0, 4, 6, 8}

    # Storage structure: outputs[budget][seed_str][case_id][policy][k_str]
    outputs: dict[str, Any] = {
        "tau_null": round(tau_null, 6),
        "abstain_mass_thresh": ABSTAIN_MASS_THRESH,
        "null_cal_scores": [round(x, 6) for x in null_scores],
        "runs": {"budget_1x": {"0": {}, "1": {}}, "budget_2x": {"0": {}}},
    }

    CHECKPOINT_PATH.write_text("", encoding="utf-8")

    # Run schedule: (budget_name, seed_list, n_steps, case_filter)
    schedule = [
        ("budget_1x", [0, 1], 30, lambda c: True),
        ("budget_2x", [0], 60, lambda c: (c["case_idx"] % 10) in SENSITIVITY_J),
    ]

    for budget_name, seeds, n_steps, case_filter in schedule:
        selected_cases = [c for c in cases if case_filter(c)]
        for seed in seeds:
            seed_str = str(seed)
            print(f"[Phase 2] Running {budget_name} seed={seed} on {len(selected_cases)} cases (n_chains=16, n_steps={n_steps})...")
            # Pass 1: run k=0, contiguous, random, and mi_table (recording mi_table query orders for neg_control!)
            mi_orders_by_idx: dict[int, list[int]] = {}
            base_k0_by_id: dict[str, dict[str, Any]] = {}

            for c_pos, case in enumerate(selected_cases):
                cid = case["case_id"]
                cidx = int(case["case_idx"])
                ct_u8 = np.frombuffer(case["ct"].encode("ascii"), dtype=np.uint8) - 65
                outputs["runs"][budget_name][seed_str][cid] = {pol: {} for pol in POLICIES}

                # 1) Shared k=0 run
                base_seed = (100000 if budget_name == "budget_1x" else 200000) + seed * 10000 + cidx * 17
                cands0, n_uniq0 = blind_mcmc_generate_pool(
                    ct_u8, BC_CRIB_DICT, p1, p2, q_letter, p_len,
                    n_chains=16, n_steps=n_steps, seed=base_seed,
                )
                sum0, w0, post0 = summarize_blind_pool(
                    ct_u8, cands0, BC_CRIB_DICT, p1, p2, tau_null, n_uniq0, []
                )
                base_k0_by_id[cid] = sum0
                for pol in POLICIES:
                    outputs["runs"][budget_name][seed_str][cid][pol]["0"] = sum0

                # 2) Policy: contiguous (leftward extension of BC: 62, 61, ..., 51)
                contig_order = [BC_START - 1 - t for t in range(12)]
                crib_c = dict(BC_CRIB_DICT)
                for step_i, pos_q in enumerate(contig_order, start=1):
                    crib_c[pos_q] = oracle.reveal_letter(cid, "contiguous", budget_name, seed, step_i, pos_q)
                    if step_i in (4, 8, 12):
                        ck, nu = blind_mcmc_generate_pool(
                            ct_u8, crib_c, p1, p2, q_letter, p_len,
                            n_chains=16, n_steps=n_steps, seed=base_seed + 100 + step_i,
                        )
                        sk, _, _ = summarize_blind_pool(
                            ct_u8, ck, crib_c, p1, p2, tau_null, nu, contig_order[:step_i]
                        )
                        outputs["runs"][budget_name][seed_str][cid]["contiguous"][str(step_i)] = sk

                # 3) Policy: random (uniform permutation of ALLOWED_QUERY_POS)
                rng_r = random.Random(base_seed + 555)
                rand_order = list(ALLOWED_QUERY_POS)
                rng_r.shuffle(rand_order)
                rand_order = rand_order[:12]
                crib_r = dict(BC_CRIB_DICT)
                for step_i, pos_q in enumerate(rand_order, start=1):
                    crib_r[pos_q] = oracle.reveal_letter(cid, "random", budget_name, seed, step_i, pos_q)
                    if step_i in (4, 8, 12):
                        ck, nu = blind_mcmc_generate_pool(
                            ct_u8, crib_r, p1, p2, q_letter, p_len,
                            n_chains=16, n_steps=n_steps, seed=base_seed + 200 + step_i,
                        )
                        sk, _, _ = summarize_blind_pool(
                            ct_u8, ck, crib_r, p1, p2, tau_null, nu, rand_order[:step_i]
                        )
                        outputs["runs"][budget_name][seed_str][cid]["random"][str(step_i)] = sk

                # 4) Policy: mi_table (sequential mutual information I(T; P_i) under L_blind)
                crib_m = dict(BC_CRIB_DICT)
                mi_order: list[int] = []
                cur_cands, cur_w, cur_post = cands0, w0, post0
                for step_i in range(1, 13):
                    pos_q = select_next_mi_position(cur_w, cur_post, set(crib_m.keys()))
                    mi_order.append(pos_q)
                    crib_m[pos_q] = oracle.reveal_letter(cid, "mi_table", budget_name, seed, step_i, pos_q)
                    if step_i in (4, 8, 12):
                        ck, nu = blind_mcmc_generate_pool(
                            ct_u8, crib_m, p1, p2, q_letter, p_len,
                            n_chains=16, n_steps=n_steps, seed=base_seed + 300 + step_i,
                        )
                        sk, cur_w, cur_post = summarize_blind_pool(
                            ct_u8, ck, crib_m, p1, p2, tau_null, nu, mi_order[:step_i]
                        )
                        cur_cands = ck
                        outputs["runs"][budget_name][seed_str][cid]["mi_table"][str(step_i)] = sk
                    else:
                        # Update exact posterior over cur_cands with the newly revealed letter
                        _, cur_w, cur_post = summarize_blind_pool(
                            ct_u8, cur_cands, crib_m, p1, p2, tau_null, len(cur_cands), mi_order
                        )

                mi_orders_by_idx[c_pos] = mi_order
                if (c_pos + 1) % 10 == 0 or (c_pos + 1) == len(selected_cases):
                    el = time.perf_counter() - t0
                    print(f"  [{budget_name} s={seed}] Pass 1 progress: {c_pos + 1}/{len(selected_cases)} cases ({el:.1f}s)")
                    with CHECKPOINT_PATH.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "budget": budget_name, "seed": seed, "pass": 1,
                            "done": c_pos + 1, "total": len(selected_cases), "elapsed_s": round(el, 1),
                        }) + "\n")

            # Pass 2: Policy neg_control (uses mi_table positions from an independent author cluster!)
            shift = max(1, len(selected_cases) // 8)  # shifts by 1 full author cluster!
            for c_pos, case in enumerate(selected_cases):
                cid = case["case_id"]
                cidx = int(case["case_idx"])
                ct_u8 = np.frombuffer(case["ct"].encode("ascii"), dtype=np.uint8) - 65
                base_seed = (100000 if budget_name == "budget_1x" else 200000) + seed * 10000 + cidx * 17
                donor_pos = (c_pos + shift) % len(selected_cases)
                neg_order = mi_orders_by_idx[donor_pos]
                crib_n = dict(BC_CRIB_DICT)
                for step_i, pos_q in enumerate(neg_order, start=1):
                    crib_n[pos_q] = oracle.reveal_letter(cid, "neg_control", budget_name, seed, step_i, pos_q)
                    if step_i in (4, 8, 12):
                        ck, nu = blind_mcmc_generate_pool(
                            ct_u8, crib_n, p1, p2, q_letter, p_len,
                            n_chains=16, n_steps=n_steps, seed=base_seed + 400 + step_i,
                        )
                        sk, _, _ = summarize_blind_pool(
                            ct_u8, ck, crib_n, p1, p2, tau_null, nu, neg_order[:step_i]
                        )
                        outputs["runs"][budget_name][seed_str][cid]["neg_control"][str(step_i)] = sk

            el = time.perf_counter() - t0
            print(f"  [{budget_name} s={seed}] Pass 2 (neg_control) complete ({el:.1f}s)")

    # Freeze blind outputs BEFORE recording cryptographic hashes
    outputs["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    FROZEN_OUT_PATH.write_text(json.dumps(outputs), encoding="utf-8")

    # Record cryptographic SHA-256 hashes before Phase 3 opens sealed_labels.json
    hashes = {
        "frozen_at_unix": round(time.time(), 3),
        "public_benchmark_sha256": sha256_file(PUBLIC_PATH),
        "sealed_labels_sha256": sha256_file(SEALED_PATH),
        "null_calibration_sha256": sha256_file(NULL_CAL_PATH),
        "frozen_blind_outputs_sha256": sha256_file(FROZEN_OUT_PATH),
        "clue_oracle_audit_sha256": sha256_file(AUDIT_LOG_PATH),
    }
    HASHES_PATH.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"[Phase 2] COMPLETE in {outputs['elapsed_seconds']}s. Recorded cryptographic audit hashes:")
    for k, v in hashes.items():
        if k.endswith("sha256"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
