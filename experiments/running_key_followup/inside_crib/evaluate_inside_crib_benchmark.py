"""Evaluator for the unconditioned inside-crib multi-restart benchmark and
frozen Real-K4 replay.

Verifies frozen SHA-256 hashes of `public_bc_only.tsv` and `truth.json` before
unblinding, then computes all stratified metrics and writes
`results/evaluation_summary.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {ch: i for i, ch in enumerate(ALPHA)}
BC_START, BC_END = 63, 74


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ene_metrics_from_margs(margs_list: list[np.ndarray], truths: list[str]) -> dict[str, Any]:
    if not margs_list:
        return {"n_trials": 0, "top1": None, "top5": None, "nll_nats": None, "ece_10bin": None}
    top1_hits = 0
    top5_hits = 0
    nlls: list[float] = []
    confs: list[float] = []
    accs: list[float] = []
    total_chars = 0

    for marg, truth_s in zip(margs_list, truths):
        for j, ch in enumerate(truth_s):
            t_idx = A2I[ch]
            probs = np.asarray(marg[j], dtype=np.float64)
            s = float(np.sum(probs))
            if s > 0:
                probs = probs / s
            else:
                probs = np.full(26, 1.0 / 26.0)
            pred = int(np.argmax(probs))
            top5 = set(np.argsort(probs)[-5:].tolist())
            p_true = max(float(probs[t_idx]), 1e-15)
            top1_hits += int(pred == t_idx)
            top5_hits += int(t_idx in top5)
            nlls.append(-math.log(p_true))
            confs.append(float(probs[pred]))
            accs.append(1.0 if pred == t_idx else 0.0)
            total_chars += 1

    # 10-bin ECE
    confs_a = np.array(confs, dtype=np.float64)
    accs_a = np.array(accs, dtype=np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        lo, hi = bins[b], bins[b + 1]
        mask = (confs_a >= lo) & (confs_a <= hi if b == 9 else confs_a < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / total_chars) * abs(float(np.mean(accs_a[mask])) - float(np.mean(confs_a[mask])))

    return {
        "n_trials": len(margs_list),
        "n_chars": total_chars,
        "top1": round(top1_hits / total_chars, 4),
        "top5": round(top5_hits / total_chars, 4),
        "nll_nats": round(float(np.mean(nlls)), 4),
        "ece_10bin": round(ece, 4),
    }


def classify_3way(lp_per: float | None, lp_rk: float, lp_null: float) -> str:
    scores = {
        "H_PER": lp_per if (lp_per is not None and math.isfinite(lp_per)) else -math.inf,
        "H_RK": lp_rk,
        "H_NULL": lp_null,
    }
    return max(scores, key=lambda k: scores[k])


def change_location_stats(records: list[tuple[dict, dict]], model_key: str) -> dict[str, Any]:
    """Compute exact vs +-1 change-location detection for inside-BC and outside-BC restarts."""
    stats = {
        "inside_bc": {"n_true": 0, "hit_exact_ge05": 0, "hit_pm1_ge05": 0, "mass_exact": [], "mass_pm1": []},
        "outside_bc": {"n_true": 0, "hit_exact_ge05": 0, "hit_pm1_ge05": 0, "mass_exact": [], "mass_pm1": []},
        "false_alarms_ge05_gt1_away": 0,
        "n_trials_with_post": 0,
    }
    for truth, pred in records:
        rpos = pred[model_key].get("rpos_post")
        if rpos is None:
            continue
        stats["n_trials_with_post"] += 1
        rpos_a = np.asarray(rpos, dtype=np.float64)
        N = len(rpos_a)
        true_all = set(truth["restarts_all"])

        for pos in truth["restarts_inside_bc"]:
            b = stats["inside_bc"]
            b["n_true"] += 1
            m0 = float(rpos_a[pos])
            m1 = float(np.sum(rpos_a[max(1, pos - 1) : min(N, pos + 2)]))
            b["mass_exact"].append(m0)
            b["mass_pm1"].append(m1)
            if m0 >= 0.5:
                b["hit_exact_ge05"] += 1
            if m1 >= 0.5:
                b["hit_pm1_ge05"] += 1

        for pos in truth["restarts_outside_bc"]:
            b = stats["outside_bc"]
            b["n_true"] += 1
            m0 = float(rpos_a[pos])
            m1 = float(np.sum(rpos_a[max(1, pos - 1) : min(N, pos + 2)]))
            b["mass_exact"].append(m0)
            b["mass_pm1"].append(m1)
            if m0 >= 0.5:
                b["hit_exact_ge05"] += 1
            if m1 >= 0.5:
                b["hit_pm1_ge05"] += 1

        for i in range(1, N):
            if rpos_a[i] >= 0.5 and all(abs(i - t) > 1 for t in true_all):
                stats["false_alarms_ge05_gt1_away"] += 1

    out = {"n_trials_with_post": stats["n_trials_with_post"], "false_alarms_ge05_gt1_away": stats["false_alarms_ge05_gt1_away"]}
    for key in ("inside_bc", "outside_bc"):
        b = stats[key]
        n = b["n_true"]
        out[key] = {
            "n_true": n,
            "recall_exact_ge05": round(b["hit_exact_ge05"] / n, 4) if n else None,
            "recall_pm1_ge05": round(b["hit_pm1_ge05"] / n, 4) if n else None,
            "mean_mass_exact": round(float(np.mean(b["mass_exact"])), 4) if n else None,
            "mean_mass_pm1": round(float(np.mean(b["mass_pm1"])), 4) if n else None,
        }
    return out


def summarize_subset(pairs: list[tuple[dict, dict]], primary_key: str = "uncond_anch_eng") -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"n": 0}

    feas_clean = sum(1 for _, p in pairs if p["clean_bc_mra"]["feasible"])
    feas_uncond_ae = sum(1 for _, p in pairs if p["uncond_anch_eng"]["feasible"])
    feas_uncond_au = sum(1 for _, p in pairs if p["uncond_anch_uni"]["feasible"])
    feas_uncond_fe = sum(1 for _, p in pairs if p["uncond_free_eng"]["feasible"])

    exact_trials_ae = sum(1 for _, p in pairs if p["uncond_anch_eng"]["skipped_high_u_trajectories"] == 0)
    tot_skip_ae = sum(int(p["uncond_anch_eng"]["skipped_high_u_trajectories"]) for _, p in pairs)

    bf_rk = [p["log_p_rk"] - p["log_p_null"] for _, p in pairs]
    bf_clean = [p["clean_bc_mra"]["log_p"] - p["log_p_null"] for _, p in pairs if p["clean_bc_mra"]["log_p"] is not None]
    bf_ae = [p["uncond_anch_eng"]["log_p"] - p["log_p_null"] for _, p in pairs if p["uncond_anch_eng"]["log_p"] is not None]
    bf_au = [p["uncond_anch_uni"]["log_p"] - p["log_p_null"] for _, p in pairs if p["uncond_anch_uni"]["log_p"] is not None]
    bf_fe = [p["uncond_free_eng"]["log_p"] - p["log_p_null"] for _, p in pairs if p["uncond_free_eng"]["log_p"] is not None]

    # Direct Occam delta on jointly feasible trials: ln BF(UNCOND_anch_eng vs CLEAN_BC_MRA)
    occam_deltas = [
        p["uncond_anch_eng"]["log_p"] - p["clean_bc_mra"]["log_p"]
        for _, p in pairs
        if p["clean_bc_mra"]["log_p"] is not None and p["uncond_anch_eng"]["log_p"] is not None
    ]

    # 3-way classification counts for each model menu
    cls_clean = defaultdict(int)
    cls_ae = defaultdict(int)
    cls_au = defaultdict(int)
    cls_fe = defaultdict(int)
    for _, p in pairs:
        cls_clean[classify_3way(p["clean_bc_mra"]["log_p"], p["log_p_rk"], p["log_p_null"])] += 1
        cls_ae[classify_3way(p["uncond_anch_eng"]["log_p"], p["log_p_rk"], p["log_p_null"])] += 1
        cls_au[classify_3way(p["uncond_anch_uni"]["log_p"], p["log_p_rk"], p["log_p_null"])] += 1
        cls_fe[classify_3way(p["uncond_free_eng"]["log_p"], p["log_p_rk"], p["log_p_null"])] += 1

    # Inside-BC restart posterior P(R_in >= 1)
    p_rin_ge1 = [
        1.0 - float(p["uncond_anch_eng"]["rin_post"][0])
        for _, p in pairs
        if p["uncond_anch_eng"].get("rin_post") is not None
    ]

    # ENE metrics (only for trials with ground-truth ENE)
    ene_res = {}
    for label, getter in [
        ("H_UNCOND_anch_eng", lambda p: p["uncond_anch_eng"].get("ene_marg")),
        ("H_UNCOND_free_eng", lambda p: p["uncond_free_eng"].get("ene_marg")),
        ("H_CLEAN_BC_MRA", lambda p: p["clean_bc_mra"].get("ene_marg")),
        ("H_RK", lambda p: p.get("rk_ene_marg")),
    ]:
        ms, ts = [], []
        for t, p in pairs:
            if t["ene_truth"] is None:
                continue
            m = getter(p)
            if m is not None:
                ms.append(np.asarray(m, dtype=np.float64))
                ts.append(t["ene_truth"])
        ene_res[label] = ene_metrics_from_margs(ms, ts)

    # Also compute "best-model-selected" ENE accuracy for UNCOND vs CLEAN_BC_MRA menus
    for menu_name, per_key in [("menu_UNCOND_anch_eng", "uncond_anch_eng"), ("menu_UNCOND_free_eng", "uncond_free_eng"), ("menu_CLEAN_BC_MRA", "clean_bc_mra")]:
        ms, ts = [], []
        for t, p in pairs:
            if t["ene_truth"] is None:
                continue
            win = classify_3way(p[per_key]["log_p"], p["log_p_rk"], p["log_p_null"])
            if win == "H_PER" and p[per_key].get("ene_marg") is not None:
                m = np.asarray(p[per_key]["ene_marg"], dtype=np.float64)
            elif win == "H_RK":
                m = np.asarray(p["rk_ene_marg"], dtype=np.float64)
            else:
                m = np.full((13, 26), 1.0 / 26.0, dtype=np.float64)
            ms.append(m)
            ts.append(t["ene_truth"])
        ene_res[menu_name] = ene_metrics_from_margs(ms, ts)

    return {
        "n": n,
        "feasible": {
            "H_CLEAN_BC_MRA": feas_clean,
            "H_UNCOND_anch_eng": feas_uncond_ae,
            "H_UNCOND_anch_uni": feas_uncond_au,
            "H_UNCOND_free_eng": feas_uncond_fe,
        },
        "exactness_uncond_anch_eng": {
            "strictly_no_skipped_u_trials": exact_trials_ae,
            "total_skipped_high_u_trajectories": tot_skip_ae,
        },
        "mean_ln_bf_vs_null": {
            "H_RK": round(float(np.mean(bf_rk)), 3),
            "H_CLEAN_BC_MRA_if_feas": round(float(np.mean(bf_clean)), 3) if bf_clean else None,
            "H_UNCOND_anch_eng_if_feas": round(float(np.mean(bf_ae)), 3) if bf_ae else None,
            "H_UNCOND_anch_uni_if_feas": round(float(np.mean(bf_au)), 3) if bf_au else None,
            "H_UNCOND_free_eng_if_feas": round(float(np.mean(bf_fe)), 3) if bf_fe else None,
        },
        "occam_delta_uncond_minus_clean_if_both_feas": {
            "n_both_feas": len(occam_deltas),
            "mean_nats": round(float(np.mean(occam_deltas)), 3) if occam_deltas else None,
            "median_nats": round(float(np.median(occam_deltas)), 3) if occam_deltas else None,
        },
        "classification_3way": {
            "H_CLEAN_BC_MRA": dict(cls_clean),
            "H_UNCOND_anch_eng": dict(cls_ae),
            "H_UNCOND_anch_uni": dict(cls_au),
            "H_UNCOND_free_eng": dict(cls_fe),
        },
        "mean_P_Rin_ge1_if_feas": round(float(np.mean(p_rin_ge1)), 4) if p_rin_ge1 else None,
        "change_location_anch_eng": change_location_stats(pairs, "uncond_anch_eng"),
        "change_location_free_eng": change_location_stats(pairs, "uncond_free_eng"),
        "ene_metrics": ene_res,
    }


def main() -> None:
    proto = json.loads((ROOT / "protocol_frozen.json").read_text(encoding="utf-8"))
    pub_path = ROOT / "dataset" / "public_bc_only.tsv"
    truth_path = ROOT / "dataset" / "truth.json"
    assert sha256_file(pub_path) == proto["artifacts_sha256"]["public_bc_only.tsv"], "public TSV hash mismatch!"
    assert sha256_file(truth_path) == proto["artifacts_sha256"]["truth.json"], "truth JSON hash mismatch!"

    truths = {r["trial_id"]: r for r in json.loads(truth_path.read_text(encoding="utf-8"))}
    preds = {}
    for ln in (RESULTS_DIR / "blinded_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            preds[rec["trial_id"]] = rec
    assert len(preds) == len(truths), f"Expected {len(truths)} predictions, found {len(preds)}"

    all_pairs = [(truths[tid], preds[tid]) for tid in truths]
    by_group = {}
    for grp in proto["groups"]:
        sub = [(t, p) for t, p in all_pairs if t["group"] == grp]
        by_group[grp] = summarize_subset(sub)

    # Stratify uncond_eng_key & uncond_rand_key by (a) inside-BC reset present vs absent, (b) anchored_true vs free
    uncond_splits = {}
    for grp in ("uncond_eng_key", "uncond_rand_key"):
        sub = [(t, p) for t, p in all_pairs if t["group"] == grp]
        uncond_splits[f"{grp}__0_in_bc"] = summarize_subset([(t, p) for t, p in sub if t["n_restarts_inside_bc"] == 0])
        uncond_splits[f"{grp}__ge1_in_bc"] = summarize_subset([(t, p) for t, p in sub if t["n_restarts_inside_bc"] >= 1])
        uncond_splits[f"{grp}__anchored_true"] = summarize_subset([(t, p) for t, p in sub if t["anchored_true"]])
        uncond_splits[f"{grp}__free_start_true"] = summarize_subset([(t, p) for t, p in sub if not t["anchored_true"]])

    # Stratify inside-BC sensitivity groups (inside_bc_1reset_eng + inside_bc_2reset_eng) by u = p - |S_cov|
    inside_all = [(t, p) for t, p in all_pairs if t["group"] in ("inside_bc_1reset_eng", "inside_bc_2reset_eng")]
    by_u_unobs = {}
    for u_val in sorted(set(t["u_unobs_in_bc"] for t, _ in inside_all)):
        sub = [(t, p) for t, p in inside_all if t["u_unobs_in_bc"] == u_val]
        by_u_unobs[f"u={u_val}"] = summarize_subset(sub)

    by_scov = {}
    for sc in sorted(set(t["s_cov_in_bc"] for t, _ in inside_all)):
        sub = [(t, p) for t, p in inside_all if t["s_cov_in_bc"] == sc]
        by_scov[f"S_cov={sc}"] = summarize_subset(sub)

    # Summarize Real-K4 frozen replay vs 30 matched K4 shuffles
    k4_raw = json.loads((RESULTS_DIR / "k4_frozen_replay.json").read_text(encoding="utf-8"))
    k4_summary: dict[str, Any] = {
        "replayed_at_utc": k4_raw["replayed_at_utc"],
        "benchmark_compute_sec": k4_raw["benchmark_compute_sec"],
        "k4_replay_and_shuffles_sec": k4_raw["k4_replay_and_shuffles_sec"],
        "n_shuffles": k4_raw["matched_k4_shuffles_n"],
        "by_mode": {},
    }
    for mode in proto["model_family_frozen"]["modes_k4_replay"]:
        rk4 = k4_raw["real_k4"]["by_mode"][mode]
        shufs = [s["by_mode"][mode] for s in k4_raw["matched_k4_shuffles"]]

        shuf_rk_bfs = [s["bf_rk_vs_null"] for s in shufs]
        shuf_clean_feas = sum(1 for s in shufs if s["clean_bc_mra_feasible"])
        shuf_uae_feas = [s["uncond_anch_eng"]["bf_vs_null"] for s in shufs if s["uncond_anch_eng"]["feasible"]]
        shuf_uau_feas = [s["uncond_anch_uni"]["bf_vs_null"] for s in shufs if s["uncond_anch_uni"]["feasible"]]
        shuf_ufe_feas = [s["uncond_free_eng"]["bf_vs_null"] for s in shufs if s["uncond_free_eng"]["feasible"]]

        k4_summary["by_mode"][mode] = {
            "real_k4": {
                "bf_rk_vs_null": round(rk4["bf_rk_vs_null"], 4),
                "clean_bc_mra_feasible": rk4["clean_bc_mra_feasible"],
                "uncond_anch_eng_feasible": rk4["uncond_anch_eng"]["feasible"],
                "uncond_anch_eng_feas_traj": rk4["uncond_anch_eng"]["feasible_trajectories"],
                "uncond_anch_eng_skipped_u": rk4["uncond_anch_eng"]["skipped_high_u_trajectories"],
                "uncond_anch_eng_bf_vs_null": round(rk4["uncond_anch_eng"]["bf_vs_null"], 4) if rk4["uncond_anch_eng"]["bf_vs_null"] is not None else None,
                "uncond_anch_uni_bf_vs_null": round(rk4["uncond_anch_uni"]["bf_vs_null"], 4) if rk4["uncond_anch_uni"]["bf_vs_null"] is not None else None,
                "uncond_free_eng_bf_vs_null": round(rk4["uncond_free_eng"]["bf_vs_null"], 4) if rk4["uncond_free_eng"]["bf_vs_null"] is not None else None,
                "uncond_anch_eng_p_post": rk4["uncond_anch_eng"]["p_post"],
                "uncond_anch_eng_rc_post": rk4["uncond_anch_eng"]["rc_post"],
                "uncond_anch_eng_rin_post": rk4["uncond_anch_eng"]["rin_post"],
            },
            "shuffles_30": {
                "rk_bf_median": round(float(np.median(shuf_rk_bfs)), 4),
                "rk_bf_max": round(float(np.max(shuf_rk_bfs)), 4),
                "k4_rk_beats_shuffles": sum(1 for x in shuf_rk_bfs if rk4["bf_rk_vs_null"] > x),
                "clean_bc_mra_feasible_count": shuf_clean_feas,
                "uncond_anch_eng_feasible_count": len(shuf_uae_feas),
                "uncond_anch_eng_bf_max_if_feas": round(float(np.max(shuf_uae_feas)), 4) if shuf_uae_feas else None,
                "uncond_anch_uni_feasible_count": len(shuf_uau_feas),
                "uncond_free_eng_feasible_count": len(shuf_ufe_feas),
            },
        }

    out = {
        "hashes_verified": True,
        "by_group": by_group,
        "uncond_splits": uncond_splits,
        "inside_bc_by_u_unobs": by_u_unobs,
        "inside_bc_by_s_cov": by_scov,
        "k4_frozen_replay_summary": k4_summary,
    }
    out_path = RESULTS_DIR / "evaluation_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved evaluation summary -> {out_path}")

    # Compact console overview
    print("\n=== GROUP OVERVIEW ===")
    for g, s in by_group.items():
        print(
            f"{g:22s} feas(cln/unc)={s['feasible']['H_CLEAN_BC_MRA']:2d}/{s['feasible']['H_UNCOND_anch_eng']:2d} "
            f"cls_unc_ae={s['classification_3way']['H_UNCOND_anch_eng']} "
            f"cls_unc_fe={s['classification_3way']['H_UNCOND_free_eng']} "
            f"ENE_top1(unc_fe)={s['ene_metrics']['H_UNCOND_free_eng']['top1']}"
        )
    print("\n=== STRATIFIED BY u = p - |S_cov| (inside-BC groups) ===")
    for uk, s in by_u_unobs.items():
        print(
            f"{uk:6s} n={s['n']:2d} feas={s['feasible']['H_UNCOND_anch_eng']:2d} "
            f"skip_u={s['exactness_uncond_anch_eng']['total_skipped_high_u_trajectories']:3d} "
            f"cls_fe={s['classification_3way']['H_UNCOND_free_eng']} "
            f"ENE_top1(fe)={s['ene_metrics']['H_UNCOND_free_eng']['top1']} "
            f"NLL={s['ene_metrics']['H_UNCOND_free_eng']['nll_nats']}"
        )
    print("\n=== REAL K4 FROZEN REPLAY vs 30 SHUFFLES ===")
    print(json.dumps(k4_summary["by_mode"], indent=2))


if __name__ == "__main__":
    main()
