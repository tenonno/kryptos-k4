#!/usr/bin/env python3
"""Stage 2: Predeclared Synthetic Clue-Placement Value-of-Information Study.

Triggered by Stage 1 Simulation Decision Gate (gate_passed=False).
Strictly synthetic natural-prose ciphers (NEVER K4; NEVER queries or trains on ENE!).

Varies k in {0, 4, 8, 12} extra revealed plaintext positions outside BERLINCLOCK (63..73)
and EASTNORTHEAST (21..33), comparing 3 placement strategies:
  1. random           : uniform random positions outside BC and ENE
  2. contiguous       : contiguous block extending BC leftward (63-k .. 62)
  3. adaptive_entropy : sequentially queries the unrevealed position (outside BC and ENE)
                        with highest per-letter posterior entropy H(P_i | C, BC, revealed)
                        under the exact 26-state Full-97 Two-Text Order-1 HMM!

Evaluated across 4 held-out author clusters (Smith, Wells, Stevenson, Buchan; 8 trials/author = 32 trials),
distinguishing:
  - Unknown table identification (top-1 exact table ID & posterior mass on true table)
  - Untouched ENE (21..33) predictive cross-entropy (bits/letter) & MAP accuracy (/13)

Strictly <= 2 compute threads. Writes stage2_clue_placement_results.json under open_alphabet/.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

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

from k4.ciphers import make_keyed_alphabet
from k4.data import STD_ALPHABET
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
)
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    DELTAS_26,
    DICT_PATH,
    MODE_NAMES,
    build_dedup_catalog,
    canon_alphabet,
    ct_to_crib_u8,
    encrypt_keyed_tableau,
    score_seq_trigram_batch,
    train_disjoint_english_trigram,
)
from experiments.running_key_followup.alphabet_generalization.route1_distance_bins import wilson_ci_95
from experiments.running_key_followup.table_neighborhood.stage2_full97_hmm_rerank import (
    BC_CRIB_DICT,
    ENE_POS_LIST,
    ENE_PT_U8,
    exact_twotext_hmm_forward_backward,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "stage2_clue_placement_results.json"

ALLOWED_QUERY_POS = [
    i for i in range(N_K4) if not (BC_START <= i < BC_START + 11) and not (ENE_START <= i < ENE_START + 13)
]
assert len(ALLOWED_QUERY_POS) == 73


def eval_pool_exact_hmm(
    ct_u8: np.ndarray,
    pool_pos: np.ndarray,    # (P, 26)
    pool_inv: np.ndarray,    # (P, 26)
    pool_modes: list[int],
    pool_deltas: list[int],
    p1: np.ndarray,
    p2: np.ndarray,
    crib_dict: dict[int, int],
    all_positions: bool = False,
) -> dict[str, Any]:
    """Exact 26-state Full-97 HMM posterior over the P-hypothesis candidate pool (index 0 = true!)."""
    P = len(pool_modes)
    eval_pos = list(range(N_K4)) if all_positions else ENE_POS_LIST
    log_margs = np.empty(P, dtype=np.float64)
    posts = np.empty((P, len(eval_pos), 26), dtype=np.float64)

    for i in range(P):
        lm, post_e = exact_twotext_hmm_forward_backward(
            ct_u8, pool_pos[i], pool_inv[i], pool_modes[i], pool_deltas[i], p1, p2, crib_dict, eval_positions=eval_pos
        )
        log_margs[i] = lm
        posts[i] = post_e if post_e is not None else (1.0 / 26.0)

    ml = float(log_margs.max())
    w = np.exp(log_margs - ml)
    w /= float(w.sum())

    # Model-averaged marginal plaintext distributions
    q_all = np.tensordot(w, posts, axes=([0], [0]))  # (len(eval_pos), 26)
    q_all /= np.maximum(q_all.sum(axis=1, keepdims=True), 1e-15)

    q_ene = q_all[ENE_START : ENE_START + 13] if all_positions else q_all
    ene_bits = -sum(math.log2(max(float(q_ene[j, int(ENE_PT_U8[j])]), 1e-12)) for j in range(13)) / 13.0
    ene_map_hits = int(np.sum(np.argmax(q_ene, axis=1) == ENE_PT_U8))

    # Per-position entropy (only if all_positions)
    pos_ent = None
    if all_positions:
        pos_ent = -np.sum(q_all * np.log2(np.maximum(q_all, 1e-12)), axis=1)

    return {
        "true_post_mass": float(w[0]),
        "top1_is_true": bool(int(np.argmax(w)) == 0),
        "table_post_entropy_nats": float(-np.sum(w * np.log(np.maximum(w, 1e-15)))),
        "ene_bits": float(ene_bits),
        "ene_map_hits": ene_map_hits,
        "pos_ent": pos_ent,
    }


def main() -> None:
    t0 = time.perf_counter()
    lp1, lp2, lp3, eval_contig = train_disjoint_english_trigram()
    p1, p2 = np.exp(lp1), np.exp(lp2)

    all_dict = [w.strip().upper() for w in DICT_PATH.read_text().splitlines() if w.strip()]
    _, full_can, full_pos, full_inv = build_dedup_catalog(all_dict)
    rng = random.Random(0x434C5545504C4143)

    # Pre-sample 1,000 unseen keywords for building hard BC-confusable distractor pools
    pool_src_idx = rng.sample(range(len(full_can)), 1200)
    dist_pos = full_pos[pool_src_idx[:1000]]
    dist_inv = full_inv[pool_src_idx[:1000]]
    true_kw_indices = pool_src_idx[1000:1032]  # 32 completely disjoint true unseen keywords!

    eval_authors = ["smith_tut", "wells_worlds", "stevenson_treasure", "buchan_39steps"]
    CLUE_BUDGETS = (0, 4, 8, 12)
    STRATEGIES = ("random", "contiguous", "adaptive_entropy")
    POOL_SIZE = 40  # 1 true + 39 hardest BC-confusable distractors (exact 26-state HMM on all 40!)

    # Storage: results[strategy][k] = list of per-trial dicts
    raw_trials: dict[str, dict[int, list[dict[str, Any]]]] = {
        st: {k: [] for k in CLUE_BUDGETS} for st in STRATEGIES
    }

    print(f"[CluePlacement] Running 32 trials (4 authors x 8) x 3 strategies x k in {CLUE_BUDGETS} (pool={POOL_SIZE})...")
    for a_idx, author in enumerate(eval_authors):
        pt_src = eval_contig[eval_authors[(a_idx + 1) % 4]]
        rk_src = eval_contig[author]
        for j in range(8):
            trial_id = a_idx * 8 + j
            pt_base = list(pt_src[5000 + trial_id * 220 : 5000 + trial_id * 220 + N_K4])
            pt_base[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_base[BC_START : BC_START + 11] = list(BC_WORD)
            pt_str = "".join(pt_base)
            pt_u8 = np.frombuffer(pt_str.encode("ascii"), dtype=np.uint8) - 65
            rk_str = rk_src[5000 + trial_id * 220 : 5000 + trial_id * 220 + N_K4]

            t_idx = true_kw_indices[trial_id]
            true_ca = full_can[t_idx]
            true_m = trial_id % 3
            true_d = (trial_id * 7) % 26
            ct_str = encrypt_keyed_tableau(pt_str, rk_str, true_ca, MODE_NAMES[true_m], true_d)
            ct_u8 = np.frombuffer(ct_str.encode("ascii"), dtype=np.uint8) - 65

            # Build hard 39 BC-confusable distractors from dist_pos (1,000 disjoint keywords)
            cb, pb, _, _ = ct_to_crib_u8(ct_str)
            row_d = np.arange(len(dist_pos), dtype=np.int32)[:, None, None]
            c_bc = dist_pos[:, cb].astype(np.int16)
            p_bc = dist_pos[:, pb].astype(np.int16)
            best_d_scores = []
            for m_i in range(3):
                kb = (c_bc - p_bc)[:, None, :] - DELTAS_26 if m_i == 0 else (
                    (c_bc + p_bc)[:, None, :] - DELTAS_26 if m_i == 1 else (p_bc - c_bc)[:, None, :] + DELTAS_26
                )
                lpb = score_seq_trigram_batch(dist_inv[row_d, kb % 26], lp1, lp2, lp3)  # (1000, 26)
                best_d_per_a = np.argmax(lpb, axis=1)
                best_s_per_a = lpb[np.arange(len(dist_pos)), best_d_per_a]
                for ai in range(len(dist_pos)):
                    best_d_scores.append((float(best_s_per_a[ai]), ai, m_i, int(best_d_per_a[ai])))
            best_d_scores.sort(key=lambda x: -x[0])
            top39 = best_d_scores[: POOL_SIZE - 1]

            pool_pos = np.empty((POOL_SIZE, 26), dtype=np.uint8)
            pool_inv = np.empty((POOL_SIZE, 26), dtype=np.uint8)
            pool_modes = [true_m]
            pool_deltas = [true_d]
            pool_pos[0] = full_pos[t_idx]
            pool_inv[0] = full_inv[t_idx]
            for pi, (_sc, ai, mi, di) in enumerate(top39, start=1):
                pool_pos[pi] = dist_pos[ai]
                pool_inv[pi] = dist_inv[ai]
                pool_modes.append(mi)
                pool_deltas.append(di)

            # k = 0 baseline (identical across all 3 strategies!)
            ev0 = eval_pool_exact_hmm(ct_u8, pool_pos, pool_inv, pool_modes, pool_deltas, p1, p2, BC_CRIB_DICT, all_positions=True)
            base_rec = {
                "author": author,
                "true_post_mass": round(ev0["true_post_mass"], 5),
                "top1_is_true": ev0["top1_is_true"],
                "ene_bits": round(ev0["ene_bits"], 4),
                "ene_map_hits": ev0["ene_map_hits"],
            }
            for st in STRATEGIES:
                raw_trials[st][0].append(base_rec)

            # Strategy 1: random (nested 4 -> 8 -> 12)
            rand_order = ALLOWED_QUERY_POS.copy()
            rng.shuffle(rand_order)
            for k in (4, 8, 12):
                crib_k = dict(BC_CRIB_DICT)
                for pos_q in rand_order[:k]:
                    crib_k[pos_q] = int(pt_u8[pos_q])
                ev = eval_pool_exact_hmm(ct_u8, pool_pos, pool_inv, pool_modes, pool_deltas, p1, p2, crib_k, all_positions=False)
                raw_trials["random"][k].append({
                    "author": author,
                    "true_post_mass": round(ev["true_post_mass"], 5),
                    "top1_is_true": ev["top1_is_true"],
                    "ene_bits": round(ev["ene_bits"], 4),
                    "ene_map_hits": ev["ene_map_hits"],
                })

            # Strategy 2: contiguous (extending BC leftward: 62, 61, ..., 51)
            for k in (4, 8, 12):
                crib_k = dict(BC_CRIB_DICT)
                for pos_q in range(BC_START - k, BC_START):
                    crib_k[pos_q] = int(pt_u8[pos_q])
                ev = eval_pool_exact_hmm(ct_u8, pool_pos, pool_inv, pool_modes, pool_deltas, p1, p2, crib_k, all_positions=False)
                raw_trials["contiguous"][k].append({
                    "author": author,
                    "true_post_mass": round(ev["true_post_mass"], 5),
                    "top1_is_true": ev["top1_is_true"],
                    "ene_bits": round(ev["ene_bits"], 4),
                    "ene_map_hits": ev["ene_map_hits"],
                })

            # Strategy 3: adaptive_entropy (batch-4 greedy adaptive queries using exact HMM entropy!)
            crib_ad = dict(BC_CRIB_DICT)
            queried: set[int] = set()
            cur_ent = ev0["pos_ent"]
            for k in (4, 8, 12):
                # Pick top 4 unrevealed allowed positions by current HMM posterior entropy
                avail = [pos_q for pos_q in ALLOWED_QUERY_POS if pos_q not in queried]
                avail.sort(key=lambda p: -float(cur_ent[p]))
                for pos_q in avail[:4]:
                    queried.add(pos_q)
                    crib_ad[pos_q] = int(pt_u8[pos_q])
                ev = eval_pool_exact_hmm(
                    ct_u8, pool_pos, pool_inv, pool_modes, pool_deltas, p1, p2, crib_ad, all_positions=(k < 12)
                )
                cur_ent = ev["pos_ent"]
                raw_trials["adaptive_entropy"][k].append({
                    "author": author,
                    "true_post_mass": round(ev["true_post_mass"], 5),
                    "top1_is_true": ev["top1_is_true"],
                    "ene_bits": round(ev["ene_bits"], 4),
                    "ene_map_hits": ev["ene_map_hits"],
                })

    # Summarize across 32 trials + per-author cluster range
    summary: dict[str, Any] = {}
    for st in STRATEGIES:
        summary[st] = {}
        for k in CLUE_BUDGETS:
            rows = raw_trials[st][k]
            n = len(rows)
            n_top1 = sum(1 for r in rows if r["top1_is_true"])
            per_auth_id = {
                a: round(sum(1 for r in rows if r["author"] == a and r["top1_is_true"]) / 8.0, 4)
                for a in eval_authors
            }
            summary[st][str(k)] = {
                "n_trials": n,
                "table_top1_id_rate": round(n_top1 / n, 4),
                "table_top1_id_ci95": wilson_ci_95(n_top1, n),
                "per_author_table_id": per_auth_id,
                "mean_true_post_mass": round(float(np.mean([r["true_post_mass"] for r in rows])), 4),
                "mean_untouched_ene_bits": round(float(np.mean([r["ene_bits"] for r in rows])), 4),
                "mean_untouched_ene_map_hits": round(float(np.mean([r["ene_map_hits"] for r in rows])), 2),
            }
            s = summary[st][str(k)]
            print(
                f"   [{st:16s} k={k:2d}] table_ID={s['table_top1_id_rate']*100:5.1f}% "
                f"(mass={s['mean_true_post_mass']:.3f}) | "
                f"untouched_ENE_bits={s['mean_untouched_ene_bits']:.3f} "
                f"(MAP={s['mean_untouched_ene_map_hits']:.2f}/13)"
            )

    out = {
        "protocol_ref": "experiments/running_key_followup/open_alphabet/PROTOCOL.md",
        "pool_size": POOL_SIZE,
        "n_trials": 32,
        "eval_authors": eval_authors,
        "summary": summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
