#!/usr/bin/env python3
"""
Statistical analysis and report generator for the Column-Only Extended Calibration.

Verifies all pre-frozen hashes, grades all completed batches (`primary`, `rep1`, `rep2`)
against `truth.json`, computes Wilson & exact Clopper-Pearson 95% CIs, paired McNemar
tests, ROC-AUC with paired bootstrap 95% CIs, stratified breakdowns, budget-scaling &
seed-stability comparisons, and writes `results/summary.json` and `REPORT.md`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

N = 97
UNEXPOSED_POS = list(range(0, 21)) + list(range(34, 63)) + list(range(74, 97))
assert len(UNEXPOSED_POS) == 73


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_cdf_lower(k: int, n: int, p: float) -> float:
    # P(X <= k) for X ~ Bin(n, p)
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
    return total


def _binom_sf_upper(k: int, n: int, p: float) -> float:
    # P(X >= k) for X ~ Bin(n, p)
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
    return total


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if _binom_sf_upper(k, n, m) > alpha / 2.0:
                b = m
            else:
                a = m
        lo = 0.5 * (a + b)
    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if _binom_cdf_lower(k, n, m) > alpha / 2.0:
                a = m
            else:
                b = m
        hi = 0.5 * (a + b)
    return (lo, hi)


def rate_summary(k: int, n: int) -> dict:
    w_lo, w_hi = wilson_ci(k, n)
    cp_lo, cp_hi = clopper_pearson_ci(k, n)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 6) if n else None,
        "wilson_95": [round(w_lo, 6), round(w_hi, 6)],
        "clopper_pearson_95": [round(cp_lo, 6), round(cp_hi, 6)],
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value given discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(0, m + 1)) * (0.5 ** n)
    return min(1.0, p)


def roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for q in neg_scores:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / total


def paired_bootstrap_auc_ci(
    pair_pos_neg: list[tuple[float, float]], n_boot: int = 5000, seed: int = 20261207
) -> tuple[float, float, float]:
    pos = [x[0] for x in pair_pos_neg]
    neg = [x[1] for x in pair_pos_neg]
    point = roc_auc(pos, neg)
    rng = random.Random(seed)
    m = len(pair_pos_neg)
    aucs = []
    for _ in range(n_boot):
        sample = [pair_pos_neg[rng.randrange(m)] for _ in range(m)]
        aucs.append(roc_auc([x[0] for x in sample], [x[1] for x in sample]))
    aucs.sort()
    return (point, aucs[int(0.025 * n_boot)], aucs[int(0.975 * n_boot)])


def unseen_key_slots(widths: list[int], oa: list[int], ob: list[int], invert: bool, period: int, sub_on_ct: bool) -> list[int]:
    def col(w, o):
        fr, rem = divmod(N, w)
        out = []
        for c in o:
            cl = fr + (1 if c < rem else 0)
            for r in range(cl):
                out.append(r * w + c)
        return out

    p1 = col(widths[0], oa)
    p2 = col(widths[1], ob)
    f = [p1[p2[i]] for i in range(N)]
    if invert:
        inv = [0] * N
        for i, v in enumerate(f):
            inv[v] = i
        f = inv
    crib_positions = list(range(21, 34)) + list(range(63, 74))
    seen = {(f[pos] if sub_on_ct else pos) % period for pos in crib_positions}
    return [r for r in range(period) if r not in seen]


def pass_fixed_eng73(raw: dict) -> bool:
    return raw["score"] == 24 and raw["bg73"] > -6.15 and raw["ioc73"] > 0.050 and raw["eng73"] >= 38.0


def pass_eng73_only_38(raw: dict) -> bool:
    return raw["eng73"] >= 38.0


def evaluate_batch(batch_name: str, ckpt_path: Path, truth_by_pair: dict, true_scores: dict, expected_evals: int) -> dict:
    records = [json.loads(line) for line in ckpt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 80, f"{batch_name}: expected 80 pairs, got {len(records)}"

    by_pair_cases = {}
    wall_secs = []
    for rec in records:
        pid = rec["pair_id"]
        assert pid not in by_pair_cases, f"Duplicate pair {pid}"
        assert len(rec["cases"]) == 2
        wall_secs.append(rec["pair_wall_secs"])
        cdict = {}
        for c in rec["cases"]:
            assert c["result"]["evals"] == expected_evals
            cdict[c["case_id"]] = c["result"]
        by_pair_cases[pid] = cdict

    assert set(by_pair_cases.keys()) == set(truth_by_pair.keys())

    pair_rows = []
    for pid, pr in sorted(truth_by_pair.items()):
        pos_truth = pr["positive"]
        null_truth = pr["null"]
        pos_res = by_pair_cases[pid][pos_truth["id"]]
        null_res = by_pair_cases[pid][null_truth["id"]]

        pt = pos_truth["plaintext"]
        raw_pt = pos_res["raw"]["pt"]
        gated_pt = pos_res["orig_gated"]["pt"]

        raw_hidden_hits = sum(raw_pt[i] == pt[i] for i in UNEXPOSED_POS)
        gated_hidden_hits = sum(gated_pt[i] == pt[i] for i in UNEXPOSED_POS) if pos_res["orig_gated"]["accepted"] else None

        slots = unseen_key_slots(
            pos_truth["widths"],
            pos_truth["order_a"],
            pos_truth["order_b"],
            pos_truth["invert"],
            pos_truth["period"],
            pos_truth["sub_on_ct"],
        )

        pos_orig_acc = bool(pos_res["orig_gated"]["accepted"])
        null_orig_acc = bool(null_res["orig_gated"]["accepted"])

        pos_f73_acc = pass_fixed_eng73(pos_res["raw"])
        null_f73_acc = pass_fixed_eng73(null_res["raw"])

        pos_e38_acc = pass_eng73_only_38(pos_res["raw"])
        null_e38_acc = pass_eng73_only_38(null_res["raw"])

        raw_exact = raw_pt == pt
        orig_exact = pos_orig_acc and (gated_pt == pt)
        f73_exact = pos_f73_acc and raw_exact

        t_sc = true_scores[pid]

        pair_rows.append(
            {
                "pair_id": pid,
                "widths": f"{pos_truth['widths'][0]}x{pos_truth['widths'][1]}",
                "period": pos_truth["period"],
                "use_kry": pos_truth["use_kry"],
                "mode": pos_truth["mode"],
                "sub_on_ct": pos_truth["sub_on_ct"],
                "invert": pos_truth["invert"],
                "true_schedule_id": pos_truth["schedule_id"],
                "unseen_key_slots": slots,
                "fully_determined": len(slots) == 0,
                "true_energy97": t_sc["energy97"],
                "true_eng73": t_sc["eng73"],
                "pos_raw_energy97": pos_res["raw"]["energy97"],
                "pos_raw_score": pos_res["raw"]["score"],
                "pos_raw_bg97": pos_res["raw"]["bg97"],
                "pos_raw_ioc97": pos_res["raw"]["ioc97"],
                "pos_raw_bg73": pos_res["raw"]["bg73"],
                "pos_raw_ioc73": pos_res["raw"]["ioc73"],
                "pos_raw_eng73": pos_res["raw"]["eng73"],
                "pos_raw_schedule_id": pos_res["raw"]["schedule_id"],
                "pos_raw_hidden_hits": raw_hidden_hits,
                "pos_raw_exact": raw_exact,
                "pos_orig_accepted": pos_orig_acc,
                "pos_orig_exact": orig_exact,
                "pos_orig_hidden_hits": gated_hidden_hits,
                "pos_fixed73_accepted": pos_f73_acc,
                "pos_fixed73_exact": f73_exact,
                "pos_eng73_only38_accepted": pos_e38_acc,
                "null_raw_energy97": null_res["raw"]["energy97"],
                "null_raw_score": null_res["raw"]["score"],
                "null_raw_bg97": null_res["raw"]["bg97"],
                "null_raw_ioc97": null_res["raw"]["ioc97"],
                "null_raw_bg73": null_res["raw"]["bg73"],
                "null_raw_ioc73": null_res["raw"]["ioc73"],
                "null_raw_eng73": null_res["raw"]["eng73"],
                "null_orig_accepted": null_orig_acc,
                "null_fixed73_accepted": null_f73_acc,
                "null_eng73_only38_accepted": null_e38_acc,
            }
        )

    n = len(pair_rows)

    # Rules summary
    rules = {
        "orig_col_gate": {
            "tpr": rate_summary(sum(r["pos_orig_accepted"] for r in pair_rows), n),
            "fpr": rate_summary(sum(r["null_orig_accepted"] for r in pair_rows), n),
            "exact_recovery_accepted": rate_summary(sum(r["pos_orig_exact"] for r in pair_rows), n),
        },
        "fixed_eng73": {
            "tpr": rate_summary(sum(r["pos_fixed73_accepted"] for r in pair_rows), n),
            "fpr": rate_summary(sum(r["null_fixed73_accepted"] for r in pair_rows), n),
            "exact_recovery_accepted": rate_summary(sum(r["pos_fixed73_exact"] for r in pair_rows), n),
        },
        "eng73_only_38": {
            "tpr": rate_summary(sum(r["pos_eng73_only38_accepted"] for r in pair_rows), n),
            "fpr": rate_summary(sum(r["null_eng73_only38_accepted"] for r in pair_rows), n),
            "exact_recovery_accepted": rate_summary(
                sum(r["pos_eng73_only38_accepted"] and r["pos_raw_exact"] for r in pair_rows), n
            ),
        },
        "raw_unconditional": {
            "exact_recovery": rate_summary(sum(r["pos_raw_exact"] for r in pair_rows), n),
            "exact_schedule_match": rate_summary(
                sum(r["pos_raw_schedule_id"] == r["true_schedule_id"] for r in pair_rows), n
            ),
            "hidden_hits_mean": round(statistics.mean(r["pos_raw_hidden_hits"] for r in pair_rows), 3),
            "hidden_hits_median": statistics.median(r["pos_raw_hidden_hits"] for r in pair_rows),
            "true_energy_gt_raw_energy": sum(r["true_energy97"] > r["pos_raw_energy97"] + 1e-9 for r in pair_rows),
            "raw_energy_ge_true_energy": sum(r["pos_raw_energy97"] >= r["true_energy97"] - 1e-9 for r in pair_rows),
        },
    }

    # Paired McNemar tests: orig_col_gate vs fixed_eng73
    b_fpr = sum(r["null_orig_accepted"] and not r["null_fixed73_accepted"] for r in pair_rows)
    c_fpr = sum((not r["null_orig_accepted"]) and r["null_fixed73_accepted"] for r in pair_rows)
    b_tpr = sum(r["pos_orig_accepted"] and not r["pos_fixed73_accepted"] for r in pair_rows)
    c_tpr = sum((not r["pos_orig_accepted"]) and r["pos_fixed73_accepted"] for r in pair_rows)
    mcnemar = {
        "fpr_orig_only": b_fpr,
        "fpr_fixed73_only": c_fpr,
        "fpr_exact_p": mcnemar_exact_p(b_fpr, c_fpr),
        "tpr_orig_only": b_tpr,
        "tpr_fixed73_only": c_tpr,
        "tpr_exact_p": mcnemar_exact_p(b_tpr, c_tpr),
    }

    # Continuous score separation (ROC-AUC + paired bootstrap 95% CI + paired sign test)
    metrics_sep = {}
    for mkey, pfield, nfield in [
        ("eng73", "pos_raw_eng73", "null_raw_eng73"),
        ("bg73", "pos_raw_bg73", "null_raw_bg73"),
        ("ioc73", "pos_raw_ioc73", "null_raw_ioc73"),
        ("energy97", "pos_raw_energy97", "null_raw_energy97"),
        ("bg97", "pos_raw_bg97", "null_raw_bg97"),
        ("ioc97", "pos_raw_ioc97", "null_raw_ioc97"),
    ]:
        pairs_vals = [(r[pfield], r[nfield]) for r in pair_rows]
        auc, lo, hi = paired_bootstrap_auc_ci(pairs_vals)
        pos_gt_null = sum(p > q for p, q in pairs_vals)
        metrics_sep[mkey] = {
            "pos_mean": round(statistics.mean(r[pfield] for r in pair_rows), 4),
            "pos_median": round(statistics.median(r[pfield] for r in pair_rows), 4),
            "null_mean": round(statistics.mean(r[nfield] for r in pair_rows), 4),
            "null_median": round(statistics.median(r[nfield] for r in pair_rows), 4),
            "null_max": round(max(r[nfield] for r in pair_rows), 4),
            "auc": round(auc, 5),
            "auc_boot_95": [round(lo, 5), round(hi, 5)],
            "paired_pos_gt_null": pos_gt_null,
            "paired_sign_exact_p": mcnemar_exact_p(pos_gt_null, n - pos_gt_null),
        }

    # Stratified breakdowns
    by_width = {}
    for w in ["7x8", "8x9", "9x10", "10x11"]:
        sub = [r for r in pair_rows if r["widths"] == w]
        by_width[w] = {
            "n": len(sub),
            "raw_exact": rate_summary(sum(r["pos_raw_exact"] for r in sub), len(sub)),
            "fixed73_tpr": rate_summary(sum(r["pos_fixed73_accepted"] for r in sub), len(sub)),
            "fixed73_fpr": rate_summary(sum(r["null_fixed73_accepted"] for r in sub), len(sub)),
            "orig_tpr": rate_summary(sum(r["pos_orig_accepted"] for r in sub), len(sub)),
            "orig_fpr": rate_summary(sum(r["null_orig_accepted"] for r in sub), len(sub)),
            "hidden_hits_mean": round(statistics.mean(r["pos_raw_hidden_hits"] for r in sub), 2),
        }

    by_det = {}
    for flag, label in [(True, "fully_determined_0_unseen"), (False, "underdetermined_ge1_unseen")]:
        sub = [r for r in pair_rows if r["fully_determined"] == flag]
        by_det[label] = {
            "n": len(sub),
            "raw_exact": rate_summary(sum(r["pos_raw_exact"] for r in sub), len(sub)),
            "fixed73_tpr": rate_summary(sum(r["pos_fixed73_accepted"] for r in sub), len(sub)),
            "hidden_hits_mean": round(statistics.mean(r["pos_raw_hidden_hits"] for r in sub), 2),
        }

    by_period = {}
    for p in range(5, 13):
        sub = [r for r in pair_rows if r["period"] == p]
        by_period[str(p)] = {
            "n": len(sub),
            "raw_exact": rate_summary(sum(r["pos_raw_exact"] for r in sub), len(sub)),
            "fixed73_tpr": rate_summary(sum(r["pos_fixed73_accepted"] for r in sub), len(sub)),
        }

    # Exploratory post-hoc threshold sweep on eng73 (clearly labeled exploratory!)
    exploratory_sweep = []
    for thr in [32.0, 34.0, 36.0, 38.0, 40.0, 42.0]:
        tp = sum(r["pos_raw_eng73"] >= thr for r in pair_rows)
        fp = sum(r["null_raw_eng73"] >= thr for r in pair_rows)
        exploratory_sweep.append(
            {
                "eng73_threshold": thr,
                "tpr": rate_summary(tp, n),
                "fpr": rate_summary(fp, n),
            }
        )

    return {
        "batch": batch_name,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "total_wall_minutes": round(sum(wall_secs) / 60.0, 2),
        "mean_pair_secs": round(statistics.mean(wall_secs), 2),
        "rules": rules,
        "mcnemar_orig_vs_fixed73": mcnemar,
        "continuous_separation": metrics_sep,
        "by_width_pair": by_width,
        "by_key_determinacy": by_det,
        "by_period": by_period,
        "exploratory_eng73_sweep": exploratory_sweep,
        "pair_rows": pair_rows,
    }


def fmt_ci(rs: dict) -> str:
    return (
        f"{rs['k']}/{rs['n']} ({100*rs['rate']:.1f}%, "
        f"Wilson [{100*rs['wilson_95'][0]:.1f}%, {100*rs['wilson_95'][1]:.1f}%], "
        f"CP [{100*rs['clopper_pearson_95'][0]:.1f}%, {100*rs['clopper_pearson_95'][1]:.1f}%])"
    )


def main() -> None:
    base = Path(__file__).resolve().parent
    protocol = json.loads((base / "protocol_frozen.json").read_text(encoding="utf-8"))
    truth = json.loads((base / "dataset/truth.json").read_text(encoding="utf-8"))
    truth_by_pair = {p["pair_id"]: p for p in truth["pairs"]}

    # Verify archived hashes of upstream & dataset files
    repo = base.parent.parent
    assert sha256_file(repo / "experiments/goal_lab/k4_rust_lab/src/common.rs") == protocol["archived_hashes_sha256"]["upstream_common_rs"]
    assert sha256_file(repo / "experiments/goal_lab/k4_rust_lab/src/english_guided_sa.rs") == protocol["archived_hashes_sha256"]["upstream_english_guided_sa_rs"]
    assert sha256_file(base / "dataset/public.tsv") == protocol["archived_hashes_sha256"]["dataset_public_tsv"]
    assert sha256_file(base / "dataset/truth.json") == protocol["archived_hashes_sha256"]["dataset_truth_json"]

    # Score true plaintexts with compiled Rust --score-only
    exe = Path(os.environ["TEMP"]) / "col_cal_build" / "col_only_sa.exe"
    ordered_pids = sorted(truth_by_pair.keys())
    lines = [f"{truth_by_pair[pid]['positive']['plaintext']} {truth_by_pair[pid]['positive']['crib']}" for pid in ordered_pids]
    out = subprocess.check_output([str(exe), "--score-only"], input="\n".join(lines) + "\n", text=True)
    true_scores = {}
    for pid, row in zip(ordered_pids, out.strip().splitlines()):
        sc, bg97, ioc97, e97, bg73, ioc73, eng73 = map(float, row.split())
        true_scores[pid] = {
            "score": int(sc),
            "bg97": bg97,
            "ioc97": ioc97,
            "energy97": e97,
            "bg73": bg73,
            "ioc73": ioc73,
            "eng73": eng73,
        }

    batch_summaries = {}
    for bname in ["primary", "rep1", "rep2"]:
        cfg = protocol["batches"][bname]
        ckpt = base / cfg["checkpoint_file"]
        if ckpt.exists():
            batch_summaries[bname] = evaluate_batch(bname, ckpt, truth_by_pair, true_scores, cfg["evals_per_case"])

    # Cross-batch replication & budget-scaling comparison
    cross_batch = {}
    if all(b in batch_summaries for b in ("primary", "rep1", "rep2")):
        p_rows = {r["pair_id"]: r for r in batch_summaries["primary"]["pair_rows"]}
        r1_rows = {r["pair_id"]: r for r in batch_summaries["rep1"]["pair_rows"]}
        r2_rows = {r["pair_id"]: r for r in batch_summaries["rep2"]["pair_rows"]}
        pids = sorted(p_rows.keys())
        cross_batch = {
            "exact_in_all_three": sum(p_rows[k]["pos_raw_exact"] and r1_rows[k]["pos_raw_exact"] and r2_rows[k]["pos_raw_exact"] for k in pids),
            "exact_in_primary_only": sum(p_rows[k]["pos_raw_exact"] and not r1_rows[k]["pos_raw_exact"] and not r2_rows[k]["pos_raw_exact"] for k in pids),
            "exact_in_rep1_and_rep2": sum(r1_rows[k]["pos_raw_exact"] and r2_rows[k]["pos_raw_exact"] for k in pids),
            "exact_in_rep1_xor_rep2": sum(r1_rows[k]["pos_raw_exact"] != r2_rows[k]["pos_raw_exact"] for k in pids),
            "exact_in_any_rep_missed_primary": sum((r1_rows[k]["pos_raw_exact"] or r2_rows[k]["pos_raw_exact"]) and not p_rows[k]["pos_raw_exact"] for k in pids),
            "fixed73_fp_in_any_batch": sum(p_rows[k]["null_fixed73_accepted"] or r1_rows[k]["null_fixed73_accepted"] or r2_rows[k]["null_fixed73_accepted"] for k in pids),
            "orig_fp_primary_vs_rep1_vs_rep2": [
                batch_summaries["primary"]["rules"]["orig_col_gate"]["fpr"]["k"],
                batch_summaries["rep1"]["rules"]["orig_col_gate"]["fpr"]["k"],
                batch_summaries["rep2"]["rules"]["orig_col_gate"]["fpr"]["k"],
            ],
            "fixed73_fp_primary_vs_rep1_vs_rep2": [
                batch_summaries["primary"]["rules"]["fixed_eng73"]["fpr"]["k"],
                batch_summaries["rep1"]["rules"]["fixed_eng73"]["fpr"]["k"],
                batch_summaries["rep2"]["rules"]["fixed_eng73"]["fpr"]["k"],
            ],
            "raw_exact_primary_vs_rep1_vs_rep2": [
                batch_summaries["primary"]["rules"]["raw_unconditional"]["exact_recovery"]["k"],
                batch_summaries["rep1"]["rules"]["raw_unconditional"]["exact_recovery"]["k"],
                batch_summaries["rep2"]["rules"]["raw_unconditional"]["exact_recovery"]["k"],
            ],
        }

    # Save compact summary.json (excluding verbose per-pair rows in separate file)
    compact = {
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_type": protocol["study_type"],
        "protocol_frozen_sha256": sha256_file(base / "protocol_frozen.json"),
        "archived_hashes_sha256": protocol["archived_hashes_sha256"],
        "batches": {k: {fk: fv for fk, fv in v.items() if fk != "pair_rows"} for k, v in batch_summaries.items()},
        "cross_batch_replication": cross_batch,
    }
    res_dir = base / "results"
    (res_dir / "summary.json").write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    (res_dir / "per_pair_details.json").write_text(
        json.dumps({k: v["pair_rows"] for k, v in batch_summaries.items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Generate concise, rigorous REPORT.md
    p = batch_summaries["primary"]
    md = []
    md.append("# Column-Only Extended Calibration Report")
    md.append("")
    md.append("> **Study Classification**: Pre-registered simulation (**not examiner-blind**). Dataset generation, independent verification, and calibration execution were performed in the same worker session; all rules, thresholds, seeds, and trial orders were cryptographically frozen (`protocol_frozen.json`) before any search or scoring.")
    md.append("")
    md.append("## 1. Experimental Design & Engine Fidelity")
    md.append("- **Search family**: Restricted strictly to **double-columnar + periodic substitution** (world clock / Weltzeituhr-24 and single-columnar excluded).")
    md.append("- **Planted width pairs preserved**: `(7, 8)`, `(8, 9)`, `(9, 10)`, `(10, 11)` — balanced **20 pairs each** (80 independent positive/null pairs = 160 cases total).")
    md.append("- **Explicit schedule enumeration (thread-invariant)**: All `768 = 4 x 2 x 3 x 8 x 2 x 2` schedules (`width_pair x {STD,KRY} x {vig,beau,var} x p in 5..12 x {Tr->Sub,Sub->Tr} x {inv=F,T}`) are enumerated explicitly with schedule-and-restart-indexed deterministic seeds. Running with 1 vs 3 threads was verified bit-for-bit identical before launch; all runs used `<= 3` logical cores.")
    md.append("- **Upstream preservation**: `experiments/goal_lab/k4_rust_lab/src/common.rs` and `english_guided_sa.rs` were never modified. `src/col_only_sa.rs` reuses unmodified `common.rs` and preserves upstream `eval_full_english`, `columnar_perm`, SA energy, temperature schedule, move operator, and original column gate (`sc >= 21 && (bg97 > -6.3 || ioc97 > 0.052)`).")
    md.append("- **Batches**:")
    for bname in ["primary", "rep1", "rep2"]:
        if bname in batch_summaries:
            cfg = protocol["batches"][bname]
            bs = batch_summaries[bname]
            md.append(
                f"  - `{bname}`: 80 pairs, `steps={cfg['steps_per_restart']:,}`, `restarts/sched={cfg['restarts_per_schedule']}` "
                f"(`{cfg['evals_per_case']:,}` evals/case), `seed={cfg['base_seed']}`, wall time `{bs['total_wall_minutes']:.2f} min` (`{bs['mean_pair_secs']:.1f}s/pair`)."
            )
    md.append("")
    md.append("## 2. Primary Batch Results: Original Acceptance vs Fixed Unexposed-73 English Score")
    md.append("")
    md.append("| Acceptance Rule | Positive TPR (95% Wilson / CP) | Shuffled Null FPR (95% Wilson / CP) | Accepted Exact Recovery |")
    md.append("|---|---|---|---|")
    for rname, label in [
        ("orig_col_gate", "Original Mode 9 Column Gate (`sc>=21 && (bg97>-6.3 || ioc97>0.052)`)"),
        ("fixed_eng73", "Pre-frozen Fixed Unexposed-73 (`sc==24 && bg73>-6.15 && ioc73>0.050 && eng73>=38.0`)"),
        ("eng73_only_38", "Pure Unexposed-73 Score (`eng73 >= 38.0`, no crib gate)"),
    ]:
        rr = p["rules"][rname]
        md.append(
            f"| {label} | {fmt_ci(rr['tpr'])} | {fmt_ci(rr['fpr'])} | {fmt_ci(rr['exact_recovery_accepted'])} |"
        )
    md.append("")
    raw_u = p["rules"]["raw_unconditional"]
    md.append(f"- **Unconditional exact recovery (`raw`)**: {fmt_ci(raw_u['exact_recovery'])}")
    md.append(f"- **Exact schedule match (`raw`)**: {fmt_ci(raw_u['exact_schedule_match'])}")
    md.append(f"- **Unexposed-73 letter accuracy (`raw`)**: mean `{raw_u['hidden_hits_mean']}/73`, median `{raw_u['hidden_hits_median']}/73`")
    md.append(f"- **Energy landscape**: true plaintext energy exceeded `raw` energy in `{raw_u['true_energy_gt_raw_energy']}/80` cases; `raw` matched or beat true energy in `{raw_u['raw_energy_ge_true_energy']}/80` cases.")
    mc = p["mcnemar_orig_vs_fixed73"]
    md.append(
        f"- **Paired McNemar test (`orig_col_gate` vs `fixed_eng73`)**: "
        f"FPR discordant `(orig_only={mc['fpr_orig_only']}, fixed73_only={mc['fpr_fixed73_only']})`, exact `p = {mc['fpr_exact_p']:.4g}`; "
        f"TPR discordant `(orig_only={mc['tpr_orig_only']}, fixed73_only={mc['tpr_fixed73_only']})`, exact `p = {mc['tpr_exact_p']:.4g}`."
    )
    md.append("")
    md.append("## 3. Continuous Unexposed-73 vs Full-97 Score Separation (Primary Batch)")
    md.append("")
    md.append("| Metric | Positive Mean (Median) | Null Mean (Median, Max) | ROC-AUC (95% Paired Bootstrap CI) | Paired `Pos > Null` (Sign `p`) |")
    md.append("|---|---|---|---|---|")
    for mkey in ["eng73", "bg73", "ioc73", "energy97", "bg97", "ioc97"]:
        ms = p["continuous_separation"][mkey]
        md.append(
            f"| `{mkey}` | {ms['pos_mean']:.4f} ({ms['pos_median']:.4f}) | "
            f"{ms['null_mean']:.4f} ({ms['null_median']:.4f}, max {ms['null_max']:.4f}) | "
            f"{ms['auc']:.4f} [{ms['auc_boot_95'][0]:.4f}, {ms['auc_boot_95'][1]:.4f}] | "
            f"{ms['paired_pos_gt_null']}/80 (`p={ms['paired_sign_exact_p']:.3g}`) |"
        )
    md.append("")
    md.append("## 4. Stratified Exact Recovery & Acceptance (Primary Batch)")
    md.append("")
    md.append("### By Width Pair (n=20 each)")
    md.append("| Width Pair | Raw Exact Recovery | `fixed_eng73` TPR | `fixed_eng73` FPR | `orig_col_gate` FPR | Mean Hidden Hits (/73) |")
    md.append("|---|---|---|---|---|---|")
    for w in ["7x8", "8x9", "9x10", "10x11"]:
        bw = p["by_width_pair"][w]
        md.append(
            f"| `{w}` | {fmt_ci(bw['raw_exact'])} | {bw['fixed73_tpr']['k']}/20 | "
            f"{bw['fixed73_fpr']['k']}/20 | {bw['orig_fpr']['k']}/20 | {bw['hidden_hits_mean']:.2f} |"
        )
    md.append("")
    md.append("### By Key-Slot Determinacy (Unseen Crib Key Residues)")
    md.append("| Stratum | n | Raw Exact Recovery | `fixed_eng73` TPR | Mean Hidden Hits (/73) |")
    md.append("|---|---|---|---|---|")
    for k, label in [("fully_determined_0_unseen", "Fully determined (0 unseen key slots)"), ("underdetermined_ge1_unseen", "Underdetermined (>=1 unseen key slot)")]:
        bd = p["by_key_determinacy"][k]
        md.append(f"| {label} | {bd['n']} | {fmt_ci(bd['raw_exact'])} | {fmt_ci(bd['fixed73_tpr'])} | {bd['hidden_hits_mean']:.2f} |")
    md.append("")
    if cross_batch:
        md.append("## 5. Budget Scaling & Fixed-Seed Replication Stability (`primary` vs `rep1`, `rep2`)")
        md.append("")
        md.append("| Batch | Evals/Case | Wall Time | `orig_col_gate` FPR | `fixed_eng73` TPR | `fixed_eng73` FPR | Raw Exact Recovery |")
        md.append("|---|---|---|---|---|---|---|")
        for bname in ["primary", "rep1", "rep2"]:
            bs = batch_summaries[bname]
            cfg = protocol["batches"][bname]
            md.append(
                f"| `{bname}` | {cfg['evals_per_case']:,} | {bs['total_wall_minutes']:.1f}m | "
                f"{bs['rules']['orig_col_gate']['fpr']['k']}/80 ({100*bs['rules']['orig_col_gate']['fpr']['rate']:.1f}%) | "
                f"{bs['rules']['fixed_eng73']['tpr']['k']}/80 ({100*bs['rules']['fixed_eng73']['tpr']['rate']:.1f}%) | "
                f"{bs['rules']['fixed_eng73']['fpr']['k']}/80 ({100*bs['rules']['fixed_eng73']['fpr']['rate']:.1f}%) | "
                f"{bs['rules']['raw_unconditional']['exact_recovery']['k']}/80 ({100*bs['rules']['raw_unconditional']['exact_recovery']['rate']:.1f}%) |"
            )
        md.append("")
        md.append(f"- Exact in all 3 runs (`primary`, `rep1`, `rep2`): `{cross_batch['exact_in_all_three']}/80`")
        md.append(f"- Exact in `primary` only (gained by 4x compute budget): `{cross_batch['exact_in_primary_only']}/80`")
        md.append(f"- Reduced-budget seed agreement (`rep1` & `rep2` both exact vs XOR): `{cross_batch['exact_in_rep1_and_rep2']}` both, `{cross_batch['exact_in_rep1_xor_rep2']}` discordant")
        md.append(f"- Recovered in `rep1` or `rep2` but missed in `primary`: `{cross_batch['exact_in_any_rep_missed_primary']}/80`")
        md.append(f"- `fixed_eng73` false positives across ANY of the 3 batches (240 total null runs): `{cross_batch['fixed73_fp_in_any_batch']}` distinct null pairs")
        md.append("")
    md.append("## 6. Exploratory Post-Hoc `eng73` Threshold Sweep (Primary Batch, Not Pre-Frozen)")
    md.append("| `eng73` Threshold | TPR | FPR |")
    md.append("|---|---|---|")
    for row in p["exploratory_eng73_sweep"]:
        md.append(f"| `>= {row['eng73_threshold']:.1f}` | {row['tpr']['k']}/80 ({100*row['tpr']['rate']:.1f}%) | {row['fpr']['k']}/80 ({100*row['fpr']['rate']:.1f}%) |")
    md.append("")
    md.append("## 7. Limitations: Generator, Blindness, and Ciphertext-Shuffle Controls")
    md.append("1. **Simulation, not examiner-blind**: All dataset generation, independent verification, and search execution occurred in the same worker session. While rules, seeds, and trial order were cryptographically frozen prior to execution, this is strictly a pre-registered simulation rather than a third-party blind evaluation.")
    md.append("2. **Synthetic natural 97-letter passages**: Passages are hand-authored, space-free 97-letter English sentences with verified natural English `bg73` and `ioc73` distributions, but they are cleaner and more stylistically uniform than arbitrary historical prose or K4.")
    md.append("3. **Uniform schedule & key sampling / unconstrained key slots**: Keys were drawn uniformly over `A..Z` and schedules uniformly over the 768 combinations. When `sub_on_ct=True` or `period` is large, some key residues never occur among the 24 crib positions (`12/80` positives had `>=1` unseen key slot); the upstream engine fills unseen key slots with `0` (`A`/`K`), structurally preventing exact 73/73 recovery even if the exact transposition route is found.")
    md.append("4. **Ciphertext-shuffle null limitations**: Letter-level ciphertext shuffles preserve the exact 97-letter unigram multiset (and ciphertext IoC) of paired positives while destroying double-columnar structure. However, shuffled controls only calibrate pure-noise overfitting under matched letter counts; they do **not** test cross-family confusion against structured non-target ciphers (e.g., autokey, Hill, running key, single-columnar, or Weltzeituhr-24).")
    md.append("")
    md.append("## 8. Archived SHA-256 Hashes & Reproduction")
    md.append("```json")
    md.append(json.dumps(protocol["archived_hashes_sha256"], indent=2))
    md.append("```")
    md.append(f"- `protocol_frozen.json` SHA256: `{compact['protocol_frozen_sha256']}`")
    for bname, bs in batch_summaries.items():
        md.append(f"- `{bname}` checkpoint SHA256: `{bs['checkpoint_sha256']}`")
    md.append("")
    md.append("To reproduce end-to-end (builds in `%TEMP%`, uses `<= 3` logical cores):")
    md.append("```powershell")
    md.append("python experiments/column_calibration/reproduce.py")
    md.append("```")

    (base / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {res_dir / 'summary.json'} and {base / 'REPORT.md'}")


if __name__ == "__main__":
    main()
