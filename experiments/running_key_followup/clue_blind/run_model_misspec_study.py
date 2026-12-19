#!/usr/bin/env python3
"""Phase 4: Independent Model-Misspecification Study (Order-1 vs Order-2 vs Word-Aware).

Strictly Evaluator-only (NEVER feeds back into blind candidate selection).
Trains held-out Character Order-2 (trigram) and Word-Segmentation models strictly on
the 6 token_prior training books (Austen, Doyle, Darwin, Melville, Poe, Federalist) —
100% disjoint from all 8 fresh evaluation authors (Carroll, Shelley, Stoker, Wilde,
Dickens, Verne, Twain, Conrad).

Evaluates on 32 in-family natural-prose cases (4 per fresh author cluster) + all 16
no-in-family controls (8 null + 8 periodic) at k=0 and k=4 (contiguous), comparing
T_true (Evaluator only) against the top-3 independently frozen Order-1 false contenders
from L_blind (budget_1x, seed=0).

Strictly <= 2 compute threads. Writes model_misspec_results.json.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.running_key_followup.sources.run_experiments import N_K4
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    train_disjoint_english_trigram,
)
from experiments.running_key_followup.table_neighborhood.stage2_full97_hmm_rerank import (
    BC_CRIB_DICT,
)
from experiments.running_key_followup.open_alphabet.stage1_mcmc_screen import (
    batched_full97_forward_hmm,
)
from experiments.running_key_followup.clue_blind.run_blind_pipeline import arrays_from_ca
from experiments.running_key_followup.clue_blind.evaluate_sealed import cluster_bootstrap_ci

OUT_DIR = Path(__file__).resolve().parent
PUBLIC_PATH = OUT_DIR / "public_benchmark.json"
SEALED_PATH = OUT_DIR / "sealed_labels.json"
FROZEN_OUT_PATH = OUT_DIR / "frozen_blind_outputs.json"
MISSPEC_OUT_PATH = OUT_DIR / "model_misspec_results.json"
TOKEN_PRIOR_MANIFEST = ROOT / "experiments" / "running_key_followup" / "token_prior" / "corpus_manifest.json"

BEAM_WIDTH = 64
MAX_WORD_LEN = 14


def train_heldout_word_model() -> tuple[dict[str, float], float]:
    """Train unigram word log-probability model strictly on the 6 token_prior train books."""
    manifest = json.loads(TOKEN_PRIOR_MANIFEST.read_text(encoding="utf-8"))
    cache_dir = Path(manifest["cache_dir"])
    counts: Counter[str] = Counter()
    total_words = 0

    for b in manifest["books"]:
        if b["split"] != "train":
            continue
        p = cache_dir / f"pg{b['pg_id']}.txt"
        raw = p.read_text(encoding="utf-8", errors="replace")
        start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.IGNORECASE)
        end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", raw, re.IGNORECASE)
        body = raw[start_m.end() if start_m else 0 : end_m.start() if end_m else len(raw)]
        words = re.findall(r"[A-Za-z]+", body.upper())
        for w in words:
            if 1 <= len(w) <= MAX_WORD_LEN:
                counts[w] += 1
                total_words += 1

    # Keep words with count >= 2 (avoid OCR/proper-noun singletons), add-smoothing
    vocab = {w: c for w, c in counts.items() if c >= 2}
    denom = float(sum(vocab.values()) + len(vocab))
    word_lp = {w: math.log(float(c) / denom) for w, c in vocab.items()}
    # Penalty per character for unmatched OOV single letters
    oov_char_lp = math.log(1.0 / denom) - 1.5
    return word_lp, oov_char_lp


def word_segmentation_ll(text: str, word_lp: dict[str, float], oov_char_lp: float) -> float:
    """Exact Viterbi DP maximum log-probability word segmentation of a 97-char string."""
    n = len(text)
    dp = [-1e18] * (n + 1)
    dp[0] = 0.0
    for i in range(n):
        base = dp[i]
        # Single-char OOV fallback
        cand_oov = base + oov_char_lp
        if cand_oov > dp[i + 1]:
            dp[i + 1] = cand_oov
        max_j = min(n, i + MAX_WORD_LEN)
        for j in range(i + 1, max_j + 1):
            w = text[i:j]
            lp = word_lp.get(w)
            if lp is not None:
                v = base + lp
                if v > dp[j]:
                    dp[j] = v
    return dp[n]


def beam_decode_order2_twotext(
    ct_u8: np.ndarray,
    pos_map: np.ndarray,
    inv_map: np.ndarray,
    mode: int,
    delta: int,
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    crib_dict: dict[int, int],
    beam_w: int = BEAM_WIDTH,
) -> tuple[float, list[tuple[float, str, str]]]:
    """Vectorized Order-2 (character trigram) two-text beam decoder over joint (P, K).

    Returns (best_trigram_ll, top_16_list of (ll, pt_str, rk_str)).
    """
    N = len(ct_u8)
    all_p = np.arange(26, dtype=np.int16)
    c_ranks = pos_map[ct_u8].astype(np.int16)
    p_ranks = pos_map[all_p].astype(np.int16)

    if mode == 0:
        k_ranks = (c_ranks[:, None] - p_ranks[None, :] - delta) % 26
    elif mode == 1:
        k_ranks = (c_ranks[:, None] + p_ranks[None, :] - delta) % 26
    else:
        k_ranks = (p_ranks[None, :] - c_ranks[:, None] + delta) % 26
    k_az = inv_map[k_ranks]  # (97, 26)

    # t = 0
    if 0 in crib_dict:
        p0_list = np.array([crib_dict[0]], dtype=np.int16)
    else:
        p0_list = all_p
    k0_list = k_az[0, p0_list]
    scores = lp1[p0_list] + lp1[k0_list]
    paths_p = p0_list[:, None].astype(np.uint8)
    paths_k = k0_list[:, None].astype(np.uint8)

    # t = 1 (Order-1 bigram)
    W = len(scores)
    if 1 in crib_dict:
        p1_opts = np.array([crib_dict[1]], dtype=np.int16)
    else:
        p1_opts = all_p
    k1_opts = k_az[1, p1_opts]
    add_s = lp2[paths_p[:, -1, None], p1_opts[None, :]] + lp2[paths_k[:, -1, None], k1_opts[None, :]]
    tot = (scores[:, None] + add_s).ravel()
    k_keep = min(beam_w, len(tot))
    top_idx = np.argpartition(-tot, k_keep - 1)[:k_keep]
    top_idx = top_idx[np.argsort(-tot[top_idx])]
    parent = top_idx // len(p1_opts)
    choice = top_idx % len(p1_opts)
    scores = tot[top_idx]
    paths_p = np.concatenate([paths_p[parent], p1_opts[choice, None].astype(np.uint8)], axis=1)
    paths_k = np.concatenate([paths_k[parent], k1_opts[choice, None].astype(np.uint8)], axis=1)

    # t = 2 .. N-1 (Order-2 trigram)
    for t in range(2, N):
        if t in crib_dict:
            pt_opts = np.array([crib_dict[t]], dtype=np.int16)
        else:
            pt_opts = all_p
        kt_opts = k_az[t, pt_opts]
        p_prev2 = paths_p[:, -2]
        p_prev1 = paths_p[:, -1]
        k_prev2 = paths_k[:, -2]
        k_prev1 = paths_k[:, -1]
        add_s = (
            lp3[p_prev2[:, None], p_prev1[:, None], pt_opts[None, :]]
            + lp3[k_prev2[:, None], k_prev1[:, None], kt_opts[None, :]]
        )
        tot = (scores[:, None] + add_s).ravel()
        k_keep = min(beam_w, len(tot))
        top_idx = np.argpartition(-tot, k_keep - 1)[:k_keep]
        top_idx = top_idx[np.argsort(-tot[top_idx])]
        parent = top_idx // len(pt_opts)
        choice = top_idx % len(pt_opts)
        scores = tot[top_idx]
        paths_p = np.concatenate([paths_p[parent], pt_opts[choice, None].astype(np.uint8)], axis=1)
        paths_k = np.concatenate([paths_k[parent], kt_opts[choice, None].astype(np.uint8)], axis=1)

    top_hyps = []
    for i in range(min(16, len(scores))):
        ps = (paths_p[i] + 65).tobytes().decode("ascii")
        ks = (paths_k[i] + 65).tobytes().decode("ascii")
        top_hyps.append((float(scores[i]), ps, ks))
    return float(scores[0]), top_hyps


def score_table_all_models(
    ct_u8: np.ndarray,
    ca: str,
    mode: int,
    delta: int,
    crib_dict: dict[int, int],
    p1: np.ndarray,
    p2: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    word_lp: dict[str, float],
    oov_char_lp: float,
) -> dict[str, float]:
    pos_m, inv_m = arrays_from_ca(ca)
    ll1 = float(
        batched_full97_forward_hmm(
            ct_u8,
            pos_m[None, :],
            inv_m[None, :],
            np.array([mode], dtype=np.int32),
            np.array([delta], dtype=np.int32),
            p1,
            p2,
            crib_dict,
        )[0]
    ) / float(N_K4)

    best_o2, top16 = beam_decode_order2_twotext(
        ct_u8, pos_m, inv_m, mode, delta, lp1, lp2, lp3, crib_dict, beam_w=BEAM_WIDTH
    )
    o2_per_char = best_o2 / float(N_K4)

    best_word_comb = -1e18
    for o2_ll, ps, ks in top16:
        w_ll = word_segmentation_ll(ps, word_lp, oov_char_lp) + word_segmentation_ll(ks, word_lp, oov_char_lp)
        comb = (0.5 * o2_ll + 0.5 * w_ll) / float(N_K4)
        if comb > best_word_comb:
            best_word_comb = comb

    return {
        "order1_hmm": ll1,
        "order2_beam": o2_per_char,
        "order2_word": best_word_comb,
    }


def auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    wins = 0.0
    tot = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(tot, 1)


def main() -> None:
    t0 = time.perf_counter()
    print("[Phase 4] Training held-out Order-2 trigram + Word-Segmentation models on 6 train books...")
    lp1, lp2, lp3, _ = train_disjoint_english_trigram()
    p1, p2 = np.exp(lp1), np.exp(lp2)
    word_lp, oov_char_lp = train_heldout_word_model()
    print(f"  Word model vocab size = {len(word_lp)} (oov_char_lp={oov_char_lp:.3f})")

    pub = json.loads(PUBLIC_PATH.read_text(encoding="utf-8"))
    sealed = json.loads(SEALED_PATH.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_OUT_PATH.read_text(encoding="utf-8"))

    pub_by_id = {c["case_id"]: c for c in pub["cases"]}
    sealed_by_id = {c["case_id"]: c for c in sealed["cases"]}

    # 32 in-family cases (4 per fresh author cluster: j in {0, 1, 4, 6}) + all 16 controls (j in {8, 9})
    SUBSET_IN_J = {0, 1, 4, 6}
    CTRL_J = {8, 9}

    results_by_k: dict[str, Any] = {}
    for k_str in ("0", "4"):
        pol = "contiguous"
        in_records = []
        null_scores: dict[str, list[float]] = {"order1_hmm": [], "order2_beam": [], "order2_word": []}
        per_scores: dict[str, list[float]] = {"order1_hmm": [], "order2_beam": [], "order2_word": []}
        true_scores: dict[str, list[float]] = {"order1_hmm": [], "order2_beam": [], "order2_word": []}

        gap_by_cluster: dict[str, dict[str, list[float]]] = {
            m: defaultdict(list) for m in ("order1_hmm", "order2_beam", "order2_word")
        }
        win_by_cluster: dict[str, dict[str, list[float]]] = {
            m: defaultdict(list) for m in ("order1_hmm", "order2_beam", "order2_word")
        }

        o1_wrong_count = 0
        rev_o2_count = 0
        rev_o2w_count = 0

        for case in sealed["cases"]:
            j = int(case["case_idx"]) % 10
            if j not in SUBSET_IN_J and j not in CTRL_J:
                continue
            cid = case["case_id"]
            cluster = case["author_cluster"]
            ct_u8 = np.frombuffer(pub_by_id[cid]["ct"].encode("ascii"), dtype=np.uint8) - 65
            pt_u8 = np.frombuffer(case["full_pt"].encode("ascii"), dtype=np.uint8) - 65
            frec = frozen["runs"]["budget_1x"]["0"][cid][pol][k_str]

            crib_k = dict(BC_CRIB_DICT)
            for qpos in frec["queried_positions"]:
                crib_k[int(qpos)] = int(pt_u8[int(qpos)])

            if j in CTRL_J:
                top1 = frec["candidates"][0]
                sc = score_table_all_models(
                    ct_u8, top1["ca"], int(top1["m"]), int(top1["d"]), crib_k,
                    p1, p2, lp1, lp2, lp3, word_lp, oov_char_lp,
                )
                target = null_scores if case["family"] == "ctrl_null_shuffle" else per_scores
                for m in target:
                    target[m].append(sc[m])
                continue

            # In-family case: score T_true vs top-3 independently frozen Order-1 false contenders
            t_ca = case["true_ca"]
            t_m = int(case["true_mode"])
            t_d = int(case["true_delta"])
            sc_true = score_table_all_models(
                ct_u8, t_ca, t_m, t_d, crib_k,
                p1, p2, lp1, lp2, lp3, word_lp, oov_char_lp,
            )
            false_cands = [
                c for c in frec["candidates"]
                if not (c["ca"] == t_ca and int(c["m"]) == t_m and int(c["d"]) == t_d)
            ][:3]
            sc_falses = [
                score_table_all_models(
                    ct_u8, fc["ca"], int(fc["m"]), int(fc["d"]), crib_k,
                    p1, p2, lp1, lp2, lp3, word_lp, oov_char_lp,
                )
                for fc in false_cands
            ]

            best_false = {m: max(sf[m] for sf in sc_falses) for m in ("order1_hmm", "order2_beam", "order2_word")}
            gaps = {m: sc_true[m] - best_false[m] for m in ("order1_hmm", "order2_beam", "order2_word")}

            for m in ("order1_hmm", "order2_beam", "order2_word"):
                true_scores[m].append(sc_true[m])
                gap_by_cluster[m][cluster].append(gaps[m])
                win_by_cluster[m][cluster].append(1.0 if gaps[m] > 0.0 else 0.0)

            if gaps["order1_hmm"] <= 0.0:
                o1_wrong_count += 1
                if gaps["order2_beam"] > 0.0:
                    rev_o2_count += 1
                if gaps["order2_word"] > 0.0:
                    rev_o2w_count += 1

            in_records.append({
                "case_id": cid, "cluster": cluster, "family": case["family"],
                "gaps": {m: round(gaps[m], 5) for m in gaps},
            })

        # Summarize metrics for k_str
        model_stats: dict[str, Any] = {}
        for m in ("order1_hmm", "order2_beam", "order2_word"):
            null_max = max(null_scores[m])
            model_stats[m] = {
                "true_beats_top3_false_rate": cluster_bootstrap_ci(win_by_cluster[m]),
                "gap_true_minus_best_false_per_char": cluster_bootstrap_ci(gap_by_cluster[m]),
                "true_mean_score": round(float(np.mean(true_scores[m])), 5),
                "null_mean_score": round(float(np.mean(null_scores[m])), 5),
                "null_max_score": round(float(null_max), 5),
                "periodic_mean_score": round(float(np.mean(per_scores[m])), 5),
                "true_det_above_null_max": round(float(np.mean([x > null_max for x in true_scores[m]])), 5),
                "periodic_fp_above_null_max": round(float(np.mean([x > null_max for x in per_scores[m]])), 5),
                "auroc_true_vs_null": round(auroc(true_scores[m], null_scores[m]), 5),
                "auroc_true_vs_periodic": round(auroc(true_scores[m], per_scores[m]), 5),
            }

        results_by_k[k_str] = {
            "n_in_family": len(in_records),
            "n_null": len(null_scores["order1_hmm"]),
            "n_periodic": len(per_scores["order1_hmm"]),
            "order1_wrong_winner_count": o1_wrong_count,
            "reversed_by_order2_beam_count": rev_o2_count,
            "reversed_by_order2_beam_rate": round(rev_o2_count / max(o1_wrong_count, 1), 5),
            "reversed_by_order2_word_count": rev_o2w_count,
            "reversed_by_order2_word_rate": round(rev_o2w_count / max(o1_wrong_count, 1), 5),
            "models": model_stats,
        }
        print(
            f"  [k={k_str}] O1 wrong winners={o1_wrong_count}/32 | "
            f"Reversed by O2={rev_o2_count}/{o1_wrong_count} | "
            f"Reversed by O2+Word={rev_o2w_count}/{o1_wrong_count}"
        )

    out = {
        "beam_width": BEAM_WIDTH,
        "train_books": ["austen_pride", "doyle_holmes", "darwin_origin", "melville_moby", "poe_works1", "federalist"],
        "eval_authors": "8_fresh_gutenberg_authors",
        "by_k": results_by_k,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    MISSPEC_OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Phase 4] Model-misspecification study COMPLETE in {out['elapsed_seconds']}s -> {MISSPEC_OUT_PATH.name}")


if __name__ == "__main__":
    main()
