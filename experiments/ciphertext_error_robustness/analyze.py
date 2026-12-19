"""Re-check K4 solutions with reference.py, score them, and compare with shuffle controls.

Writes results.json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from reference import check_solution  # noqa: E402
from shuffle_controls import shuffled  # noqa: E402
from k4.data import K4_CIPHERTEXT  # noqa: E402
from k4.k123 import decrypt_k2, decrypt_k3_steps  # noqa: E402

LM = np.load(ROOT / "experiments" / "running_key_followup" / "identification" / "lm_bigram.npz")
LOG_T = LM["log_T"]


def bigram_score(text: str, skip: set[int]) -> float | None:
    """Mean log P(b|a) over adjacent pairs where both letters are known and outside skip."""
    vals = [LOG_T[ord(a) - 65, ord(b) - 65] for i, (a, b) in enumerate(zip(text, text[1:]))
            if a != "?" and b != "?" and i not in skip and i + 1 not in skip]
    return float(np.mean(vals)) if len(vals) >= 20 else None


def english_reference() -> dict:
    text = "".join(c for c in decrypt_k2() + decrypt_k3_steps()["plaintext"] if c.isalpha()).upper()
    scores = [bigram_score(text[s:s + 97], set()) for s in range(0, len(text) - 97, 10)]
    return {"windows": len(scores), "min": min(scores), "mean": float(np.mean(scores))}


def load_run(prefix: Path) -> tuple[dict, list[dict]]:
    summary = json.load(open(f"{prefix}_summary.json", encoding="utf-8"))
    sols = [json.loads(l) for l in open(f"{prefix}_solutions.jsonl", encoding="utf-8")]
    return summary, sols


def crib_positions(sol: dict) -> set[int]:
    out = set()
    for (s0, n), sh in zip([(21, 13), (63, 11)], sol["shifts"]):
        out.update(range(s0 + sh, s0 + sh + n))
    return out


def cell_counts(summary: dict) -> dict:
    return {(c["kind"], c["w"], c["p"]): c for c in summary["cells"]}


def main() -> None:
    trans = sys.argv[1] if len(sys.argv) > 1 else "col"
    pre = "" if trans == "col" else f"{trans}_"
    k4_summary, k4_sols = load_run(HERE / "runs" / f"{pre}k4_all")
    import re
    shuffle_runs = sorted(q for q in HERE.glob(f"runs/{pre}shuffle_*_summary.json")
                          if re.fullmatch(rf"{pre}shuffle_\d+_summary\.json", q.name))
    shuffle_ids = [int(p.name[len(pre):].split("_")[1]) for p in shuffle_runs]

    # 1. re-check and score K4 solutions
    checked = []
    for sol in k4_sols:
        chk = check_solution(sol)
        sc = bigram_score(chk["plaintext"], crib_positions(sol))
        checked.append({**sol, **chk, "bigram_noncrib": sc})
    failures = [c for c in checked if c["crib_mismatches"]]

    # 2. null: per (kind, w, p) mean solutions-bearing jobs across shuffles, and best shuffle score
    null_jobs = defaultdict(list)
    null_best = []
    for sid in shuffle_ids:
        s_summary, s_sols = load_run(HERE / "runs" / f"{pre}shuffle_{sid}")
        for key, c in cell_counts(s_summary).items():
            null_jobs[key].append(c["jobs_with_solution"])
        best = None
        for sol in s_sols:
            chk = check_solution(sol, carved=shuffled(sid))
            sc = bigram_score(chk["plaintext"], crib_positions(sol))
            if sc is not None and (best is None or sc > best):
                best = sc
        null_best.append(best)

    cells = []
    for key, c in sorted(cell_counts(k4_summary).items()):
        nj = null_jobs.get(key, [])
        cells.append({"kind": key[0], "w": key[1], "p": key[2], "k4_jobs_with_solution": c["jobs_with_solution"],
                      "k4_solutions": c["solutions"], "k4_capped": c["capped_jobs"],
                      "null_mean_jobs_with_solution": float(np.mean(nj)) if nj else None,
                      "decidable": bool(nj) and float(np.mean(nj)) < 0.1})

    by_kind = defaultdict(lambda: {"jobs": 0, "jobs_with_solution": 0, "capped": 0})
    for c in k4_summary["cells"]:
        b = by_kind[c["kind"]]
        b["jobs"] += c["jobs"]
        b["jobs_with_solution"] += c["jobs_with_solution"]
        b["capped"] += c["capped_jobs"]

    k4_scores = [c["bigram_noncrib"] for c in checked if c["bigram_noncrib"] is not None]
    out = {
        "trans": trans,
        "k4_run": {k: k4_summary[k] for k in ["variants", "total_jobs", "total_solutions", "total_capped",
                                               "total_nodes", "elapsed_sec"]},
        "k4_by_kind": by_kind,
        "k4_solutions_checked": len(checked),
        "k4_reference_failures": len(failures),
        "k4_best_bigram_noncrib": max(k4_scores) if k4_scores else None,
        "shuffles": shuffle_ids,
        "shuffle_best_bigram_noncrib": null_best,
        "english_reference_bigram": english_reference(),
        "k4_solutions": [{k: c[k] for k in ["kind", "x", "shifts", "drop", "w", "p", "alphabet", "mode", "order",
                                             "direction", "read_order", "key", "plaintext", "bigram_noncrib",
                                             "job_solutions"]} for c in checked],
        "cells": cells,
    }
    (HERE / ("results.json" if trans == "col" else f"results_{trans}.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["k4_run", "k4_by_kind", "k4_solutions_checked", "k4_reference_failures",
                                         "k4_best_bigram_noncrib", "shuffles", "shuffle_best_bigram_noncrib",
                                         "english_reference_bigram"]}, indent=1, default=dict))


if __name__ == "__main__":
    main()
