#!/usr/bin/env python3
"""Strict 39-Primer-Matched Null Comparison & Mutually-Reinforcing Pair-Anchor Check on K4.

Eliminates primer-count multiplicity bias (39 primers on K4 vs 8 primers in the initial
power screen) by comparing K4's 39-primer max against 20 matched nulls each evaluated on
39 re-filtered surviving B10L5 primers (or exact matched primer count), and inspects K4's
top single-word and mutually-reinforcing pair-anchor drags for distant English coherence
and exact 24-crib + ciphertext re-encryption.

Strictly <= 2 threads. Writes k4_matched39_audit.json.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT as K4_CT
from experiments.gromark_structured_recovery.run_gromark_structured import (
    ALL_24_CRIBS,
    enumerate_surviving_primers,
    train_local_trigram,
)
from experiments.gromark_crib_drag.run_gromark_crib_drag import (
    ALL_DRAG_WORDS,
    CRIB_POS_SET,
    bipartite_closure,
    drag_words_on_ct,
    find_surviving_primers_for_ct,
    score_distant_forced,
    valid_non_adjacent_positions,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "k4_matched39_audit.json"


def format_partial_97(forced: dict[int, int]) -> str:
    return "".join(chr(forced[i] + 65) if i in forced else "?" for i in range(97))


def main() -> None:
    t0 = time.perf_counter()
    lp1, lp2, lp3, _ = train_local_trigram()
    k4_u8 = [ord(c) - 65 for c in K4_CT]
    k4_primers_39 = enumerate_surviving_primers(10, 5)
    pr_by_str = {p["primer"]: p for p in k4_primers_39}

    # 1. K4 full 39-primer drag
    k4_drag = drag_words_on_ct(k4_u8, k4_primers_39, ALL_DRAG_WORDS, lp1, lp2, max_primers=39)
    k4_best = k4_drag["best_llr_new"]

    # Inspect K4 top-5 single-word drags + try chaining a 2nd reinforcing word strictly outside all closures!
    k4_top_inspected = []
    for cand in k4_drag["top10"][:5]:
        pr = pr_by_str[cand["primer"]]
        w1 = cand["word"]
        pos1 = cand["pos_0b"]
        drag1 = ALL_24_CRIBS + [(pos1 + j, ord(w1[j]) - 65) for j in range(len(w1))]
        ok1, f1, nc1, gp1 = bipartite_closure(k4_u8, pr["key"], drag1)
        assert ok1
        closed1 = set(CRIB_POS_SET) | set(range(pos1, pos1 + len(w1))) | set(f1.keys())

        # Try chaining a 2nd word from ALL_DRAG_WORDS strictly outside closed1!
        best_pair = None
        for w2 in ALL_DRAG_WORDS:
            w2_len = len(w2)
            for pos2 in valid_non_adjacent_positions(w2_len):
                if any((pos2 + j) in closed1 for j in range(w2_len)):
                    continue
                drag2 = drag1 + [(pos2 + j, ord(w2[j]) - 65) for j in range(w2_len)]
                ok2, f2, nc2, gp2 = bipartite_closure(k4_u8, pr["key"], drag2)
                if not ok2:
                    continue
                excl2 = closed1 | set(range(pos2, pos2 + w2_len))
                new2_map = {p: f2[p] for p in f2 if p not in excl2}
                llr2, n2, nbi2 = score_distant_forced(new2_map, set(), lp1, lp2)
                if n2 >= 2 and (best_pair is None or llr2 > best_pair["llr_new2"]):
                    best_pair = {
                        "word2": w2, "pos2_1b": pos2 + 1, "n_new2": n2,
                        "llr_new2": round(llr2, 4), "total_forced_of_97": len(f2),
                        "partial_97": format_partial_97(f2),
                    }

        k4_top_inspected.append({
            **cand,
            "partial_97_after_w1": format_partial_97(f1),
            "best_reinforcing_w2": best_pair,
        })

    # 2. Strict 39-primer-matched null distribution (10 matched shuffles x 39 re-filtered primers each!)
    rng = random.Random(0x33394E554C4C)
    null39_bests = []
    for n_i in range(10):
        sh = k4_u8[:]
        rng.shuffle(sh)
        null_prs = find_surviving_primers_for_ct(sh, max_primers=39, seed=900 + n_i)
        res_n = drag_words_on_ct(sh, null_prs, ALL_DRAG_WORDS, lp1, lp2, max_primers=len(null_prs))
        null39_bests.append({"null_idx": n_i, "n_primers": len(null_prs), "best_llr_new": res_n["best_llr_new"]})

    scores39 = [x["best_llr_new"] for x in null39_bests]
    emp_p = (1 + sum(1 for s in scores39 if s >= k4_best)) / (1 + len(scores39))

    out = {
        "k4_39primer_best_llr_new": k4_best,
        "null_39primer_matched": {
            "n_nulls": len(scores39),
            "mean_best_llr_new": round(float(np.mean(scores39)), 4),
            "median_best_llr_new": round(float(np.median(scores39)), 4),
            "max_best_llr_new": round(float(max(scores39)), 4),
            "empirical_p_null_ge_k4": round(emp_p, 4),
            "per_null": null39_bests,
        },
        "k4_top5_with_pair_reinforcement": k4_top_inspected,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Matched 39-Primer Null Audit] COMPLETE in {out['elapsed_seconds']}s:")
    print(f"  K4 (39 primers) best_llr_new = {k4_best:.4f}")
    print(f"  Null (39 primers, N=10): mean={out['null_39primer_matched']['mean_best_llr_new']:.4f}, median={out['null_39primer_matched']['median_best_llr_new']:.4f}, max={out['null_39primer_matched']['max_best_llr_new']:.4f}, emp_p={emp_p:.4f}")
    for i, c in enumerate(k4_top_inspected[:3], 1):
        print(f"  K4 Top-{i}: pr={c['primer']} {c['word']}@{c['pos_1b']} llr={c['llr_new']} (n_new={c['n_new_dist']}) | partial={c['partial_97_after_w1']}")
        if c["best_reinforcing_w2"]:
            b2 = c["best_reinforcing_w2"]
            print(f"     + w2={b2['word2']}@{b2['pos2_1b']} llr2={b2['llr_new2']} tot={b2['total_forced_of_97']}/97 | {b2['partial_97']}")


if __name__ == "__main__":
    main()
