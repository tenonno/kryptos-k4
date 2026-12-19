#!/usr/bin/env python3
"""Phase 3: Cryptographic Hash Verification & Sealed-Label Evaluation.

1. Verifies SHA-256 hashes of public_benchmark.json, sealed_labels.json,
   null_calibration.json, frozen_blind_outputs.json, and clue_oracle_audit.jsonl
   against audit_hashes.json.
2. Audits clue_oracle_audit.jsonl to confirm ZERO queries in ENE (21..33) or BC (63..73).
3. Opens sealed_labels.json ONLY after verification and computes:
   - Arm 1 (Resource-Matched Blind Arm, L_blind):
       * Exact & near-table (d<=2) recall
       * Conditional-on-inclusion ranking (if recalled)
       * Missed-table posterior gap (ll_true - ll_best_blind)
       * Restart / mode coverage & cross-seed Jaccard overlap
       * Compute sensitivity (budget_2x vs budget_1x on 32-case subset)
       * Naive argmax miscalibration vs calibrated truthful abstention
       * End-to-end untouched ENE predictive scores (bits/letter & MAP /13)
   - Arm 2 (Paired Labeled Upper Comparison, L_oracle = L_blind U {T_true}):
       * Explicitly labeled conditional-on-inclusion upper comparator
       * Evaluated on the EXACT frozen query positions from Phase 2
       * Author-cluster-paired bootstrap 95% CIs (B=2000 over 8 fresh author clusters)

Strictly <= 2 compute threads.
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
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.running_key_followup.sources.run_experiments import (
    ENE_START,
    N_K4,
)
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    train_disjoint_english_trigram,
)
from experiments.running_key_followup.table_neighborhood.stage2_full97_hmm_rerank import (
    BC_CRIB_DICT,
    ENE_PT_U8,
)
from experiments.running_key_followup.clue_blind.clue_oracle import (
    BC_SET,
    ENE_SET,
)
from experiments.running_key_followup.clue_blind.run_blind_pipeline import (
    POLICIES,
    arrays_from_ca,
    eval_batch_hmm97_fb,
)

OUT_DIR = Path(__file__).resolve().parent
PUBLIC_PATH = OUT_DIR / "public_benchmark.json"
SEALED_PATH = OUT_DIR / "sealed_labels.json"
NULL_CAL_PATH = OUT_DIR / "null_calibration.json"
AUDIT_LOG_PATH = OUT_DIR / "clue_oracle_audit.jsonl"
FROZEN_OUT_PATH = OUT_DIR / "frozen_blind_outputs.json"
HASHES_PATH = OUT_DIR / "audit_hashes.json"
EVAL_OUT_PATH = OUT_DIR / "evaluation_results.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_audit_integrity() -> dict[str, Any]:
    hashes = json.loads(HASHES_PATH.read_text(encoding="utf-8"))
    checks = {
        "public_benchmark_sha256": (PUBLIC_PATH, hashes["public_benchmark_sha256"]),
        "sealed_labels_sha256": (SEALED_PATH, hashes["sealed_labels_sha256"]),
        "null_calibration_sha256": (NULL_CAL_PATH, hashes["null_calibration_sha256"]),
        "frozen_blind_outputs_sha256": (FROZEN_OUT_PATH, hashes["frozen_blind_outputs_sha256"]),
        "clue_oracle_audit_sha256": (AUDIT_LOG_PATH, hashes["clue_oracle_audit_sha256"]),
    }
    for name, (p, expected) in checks.items():
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"HASH MISMATCH for {name}: expected {expected}, got {actual}")

    n_queries = 0
    ene_violations = 0
    bc_violations = 0
    for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        n_queries += 1
        pos = int(rec["pos"])
        if pos in ENE_SET:
            ene_violations += 1
        if pos in BC_SET:
            bc_violations += 1

    if ene_violations > 0 or bc_violations > 0:
        raise RuntimeError(f"ORACLE VIOLATION: ene={ene_violations}, bc={bc_violations}")

    return {
        "all_sha256_verified": True,
        "total_oracle_queries": n_queries,
        "ene_violations": ene_violations,
        "bc_violations": bc_violations,
        "hashes": hashes,
    }


def hamming_ca(ca1: str, ca2: str) -> int:
    return sum(1 for a, b in zip(ca1, ca2) if a != b)


def ene_score_from_probs(probs_13x26: list[list[float]]) -> tuple[float, int]:
    arr = np.asarray(probs_13x26, dtype=np.float64)
    bits = -sum(math.log2(max(float(arr[j, int(ENE_PT_U8[j])]), 1e-12)) for j in range(13)) / 13.0
    hits = int(np.sum(np.argmax(arr, axis=1) == ENE_PT_U8))
    return float(bits), hits


def cluster_bootstrap_ci(
    cluster_vals: dict[str, list[float]],
    n_boot: int = 2000,
    seed: int = 20261207,
) -> dict[str, float]:
    """Cluster-level bootstrap 95% CI (resampling author clusters with replacement)."""
    clusters = sorted(cluster_vals.keys())
    c_means = np.array([float(np.mean(cluster_vals[c])) for c in clusters], dtype=np.float64)
    point = float(np.mean(c_means))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    boots = c_means[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": round(point, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
    }


def main() -> None:
    t0 = time.perf_counter()
    audit = verify_audit_integrity()
    print(f"[Phase 3] Hash & oracle audit PASSED ({audit['total_oracle_queries']} queries, 0 ENE/BC violations).")

    lp1, lp2, _, _ = train_disjoint_english_trigram()
    p1, p2 = np.exp(lp1), np.exp(lp2)

    pub = json.loads(PUBLIC_PATH.read_text(encoding="utf-8"))
    sealed = json.loads(SEALED_PATH.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_OUT_PATH.read_text(encoding="utf-8"))

    pub_by_id = {c["case_id"]: c for c in pub["cases"]}
    sealed_by_id = {c["case_id"]: c for c in sealed["cases"]}

    # Precompute true table arrays & full_pt u8 for in-family cases
    true_arrays: dict[str, tuple[np.ndarray, np.ndarray, int, int, np.ndarray, np.ndarray]] = {}
    for cid, srec in sealed_by_id.items():
        ct_u8 = np.frombuffer(pub_by_id[cid]["ct"].encode("ascii"), dtype=np.uint8) - 65
        pt_u8 = np.frombuffer(srec["full_pt"].encode("ascii"), dtype=np.uint8) - 65
        if srec["in_family"]:
            pm, im = arrays_from_ca(srec["true_ca"])
            true_arrays[cid] = (pm, im, int(srec["true_mode"]), int(srec["true_delta"]), ct_u8, pt_u8)
        else:
            true_arrays[cid] = (np.zeros(26, dtype=np.uint8), np.zeros(26, dtype=np.uint8), -1, -1, ct_u8, pt_u8)

    # -----------------------------------------------------------------------
    # Evaluate Arm 1 (Blind) and Arm 2 (Paired Labeled Upper Comparison)
    # -----------------------------------------------------------------------
    arm1_summary: dict[str, Any] = {}
    arm2_oracle_summary: dict[str, Any] = {}
    # Store per-(case_id, seed) metrics on budget_1x for paired cluster bootstrap!
    arm2_per_case: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        pol: {str(k): defaultdict(list) for k in (0, 4, 8, 12)} for pol in POLICIES
    }
    arm1_per_case_1x: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        pol: {str(k): defaultdict(list) for k in (0, 4, 8, 12)} for pol in POLICIES
    }

    for budget_name, seed_dict in frozen["runs"].items():
        arm1_summary[budget_name] = {}
        arm2_oracle_summary[budget_name] = {}

        for pol in POLICIES:
            arm1_summary[budget_name][pol] = {}
            arm2_oracle_summary[budget_name][pol] = {}

            for k_str in ("0", "4", "8", "12"):
                # Collectors for in-family, null, periodic
                in_exact_rec = 0
                in_near_rec = 0
                in_total = 0
                cond_top1_hits = 0
                cond_masses: list[float] = []

                miss_gaps_by_cluster: dict[str, list[float]] = defaultdict(list)
                miss_gaps_all: list[float] = []
                n_unique_all: list[int] = []
                ene_bits_by_cluster: dict[str, list[float]] = defaultdict(list)
                ene_map_all: list[int] = []

                naive_correct = 0
                naive_false_when_absent = 0
                absent_total = 0
                naive_wrong_masses: list[float] = []

                abstain_in_family = 0
                claimed_in_family = 0
                claimed_correct_in_family = 0

                null_total = 0
                null_abstain = 0
                null_naive_masses: list[float] = []
                per_total = 0
                per_abstain = 0
                per_naive_masses: list[float] = []

                # Arm 2 collectors (in-family only)
                o_top1_by_cluster: dict[str, list[float]] = defaultdict(list)
                o_mass_by_cluster: dict[str, list[float]] = defaultdict(list)
                o_ene_by_cluster: dict[str, list[float]] = defaultdict(list)
                o_map_all: list[int] = []
                o_by_family: dict[str, list[float]] = defaultdict(list)

                # For cross-seed Jaccard on budget_1x
                top10_by_case_seed: dict[str, dict[str, set[tuple[str, int, int]]]] = defaultdict(dict)

                for seed_str, case_dict in seed_dict.items():
                    for cid, pol_dict in case_dict.items():
                        rec = pol_dict[pol][k_str]
                        srec = sealed_by_id[cid]
                        cluster = srec["author_cluster"]
                        fam = srec["family"]
                        cands = rec["candidates"]
                        n_unique_all.append(int(rec["n_unique_visited"]))

                        top10_by_case_seed[cid][seed_str] = {
                            (c["ca"], int(c["m"]), int(c["d"])) for c in cands[:10]
                        }

                        if not srec["in_family"]:
                            if fam == "ctrl_null_shuffle":
                                null_total += 1
                                null_naive_masses.append(float(rec["top1_mass"]))
                                if rec["abstained"]:
                                    null_abstain += 1
                            else:
                                per_total += 1
                                per_naive_masses.append(float(rec["top1_mass"]))
                                if rec["abstained"]:
                                    per_abstain += 1
                            continue

                        in_total += 1
                        t_ca = srec["true_ca"]
                        t_m = int(srec["true_mode"])
                        t_d = int(srec["true_delta"])

                        # Check recall in L_blind
                        exact_idx = -1
                        near_found = False
                        for ci, c in enumerate(cands):
                            if c["m"] == t_m and c["d"] == t_d:
                                if c["ca"] == t_ca:
                                    exact_idx = ci
                                    near_found = True
                                    break
                                if hamming_ca(c["ca"], t_ca) <= 2:
                                    near_found = True

                        if exact_idx >= 0:
                            in_exact_rec += 1
                            if exact_idx == 0:
                                cond_top1_hits += 1
                            cond_masses.append(float(cands[exact_idx]["w"]))
                        else:
                            absent_total += 1
                            naive_false_when_absent += 1

                        if near_found:
                            in_near_rec += 1

                        # Naive argmax & abstention
                        top1_is_true = (exact_idx == 0)
                        if top1_is_true:
                            naive_correct += 1
                        else:
                            naive_wrong_masses.append(float(rec["top1_mass"]))

                        if rec["abstained"]:
                            abstain_in_family += 1
                        else:
                            claimed_in_family += 1
                            if top1_is_true:
                                claimed_correct_in_family += 1

                        # End-to-end ENE score of L_blind
                        eb, em = ene_score_from_probs(rec["ene_pred_probs"])
                        ene_bits_by_cluster[cluster].append(eb)
                        ene_map_all.append(em)

                        # Build crib_dict from EXACT frozen queried_positions
                        pm_t, im_t, _, _, ct_u8, pt_u8 = true_arrays[cid]
                        crib_k = dict(BC_CRIB_DICT)
                        for qpos in rec["queried_positions"]:
                            crib_k[int(qpos)] = int(pt_u8[int(qpos)])

                        # Evaluate Arm 2: L_oracle = L_blind U {T_true} (exact 26-state Full-97 HMM)
                        # Deduplicate if T_true already in L_blind
                        oracle_cands = [{"ca": t_ca, "m": t_m, "d": t_d}]
                        for c in cands:
                            if not (c["ca"] == t_ca and int(c["m"]) == t_m and int(c["d"]) == t_d):
                                oracle_cands.append({"ca": c["ca"], "m": int(c["m"]), "d": int(c["d"])})
                        M_o = len(oracle_cands)
                        pos_o = np.empty((M_o, 26), dtype=np.uint8)
                        inv_o = np.empty((M_o, 26), dtype=np.uint8)
                        mod_o = np.empty(M_o, dtype=np.int32)
                        del_o = np.empty(M_o, dtype=np.int32)
                        for oi, oc in enumerate(oracle_cands):
                            p_arr, i_arr = arrays_from_ca(oc["ca"])
                            pos_o[oi] = p_arr
                            inv_o[oi] = i_arr
                            mod_o[oi] = oc["m"]
                            del_o[oi] = oc["d"]

                        log_mo, post_o = eval_batch_hmm97_fb(ct_u8, pos_o, inv_o, mod_o, del_o, p1, p2, crib_k)
                        ll_true = float(log_mo[0])
                        ll_best_blind = float(log_mo[1:].max()) if M_o > 1 else ll_true
                        gap = ll_true - ll_best_blind
                        miss_gaps_all.append(gap)
                        miss_gaps_by_cluster[cluster].append(gap)

                        ml_o = float(log_mo.max())
                        w_o = np.exp(log_mo - ml_o)
                        w_o /= float(w_o.sum())
                        o_top1 = 1.0 if int(np.argmax(log_mo)) == 0 else 0.0
                        o_mass = float(w_o[0])
                        q_all_o = np.tensordot(w_o, post_o, axes=([0], [0]))
                        q_all_o /= np.maximum(q_all_o.sum(axis=1, keepdims=True), 1e-15)
                        o_eb, o_em = ene_score_from_probs(q_all_o[ENE_START : ENE_START + 13].tolist())

                        o_top1_by_cluster[cluster].append(o_top1)
                        o_mass_by_cluster[cluster].append(o_mass)
                        o_ene_by_cluster[cluster].append(o_eb)
                        o_map_all.append(o_em)
                        o_by_family[fam].append(o_top1)

                        if budget_name == "budget_1x":
                            arm2_per_case[pol][k_str][cluster].append({
                                "case_id": cid, "seed": seed_str, "family": fam,
                                "top1": o_top1, "mass": o_mass, "ene_bits": o_eb, "gap": gap,
                            })
                            arm1_per_case_1x[pol][k_str][cluster].append({
                                "case_id": cid, "seed": seed_str, "family": fam,
                                "ene_bits": eb, "best_ll97_per_char": float(rec["best_ll97_per_char"]),
                                "gap": gap, "abstained": bool(rec["abstained"]),
                            })

                # Cross-seed Jaccard overlap of top-10 candidates (when 2 seeds exist)
                jaccards = []
                for cid, sdict in top10_by_case_seed.items():
                    if "0" in sdict and "1" in sdict:
                        u = len(sdict["0"] | sdict["1"])
                        jaccards.append(len(sdict["0"] & sdict["1"]) / u if u > 0 else 0.0)

                arm1_summary[budget_name][pol][k_str] = {
                    "n_in_family_runs": in_total,
                    "exact_recall_count": in_exact_rec,
                    "exact_recall_rate": round(in_exact_rec / max(in_total, 1), 5),
                    "near_d2_recall_count": in_near_rec,
                    "near_d2_recall_rate": round(in_near_rec / max(in_total, 1), 5),
                    "cond_on_recall_top1": round(cond_top1_hits / in_exact_rec, 5) if in_exact_rec > 0 else None,
                    "cond_on_recall_mean_mass": round(float(np.mean(cond_masses)), 5) if cond_masses else None,
                    "missed_table_gap_nats": cluster_bootstrap_ci(miss_gaps_by_cluster),
                    "frac_true_beats_best_blind": round(float(np.mean([g > 0 for g in miss_gaps_all])), 5),
                    "mean_unique_visited": round(float(np.mean(n_unique_all)), 1),
                    "cross_seed_top10_jaccard": round(float(np.mean(jaccards)), 5) if jaccards else None,
                    "naive_argmax_correct_rate": round(naive_correct / max(in_total, 1), 5),
                    "naive_false_claim_when_absent": round(naive_false_when_absent / max(absent_total, 1), 5),
                    "naive_mean_top1_mass_when_wrong": round(float(np.mean(naive_wrong_masses)), 5) if naive_wrong_masses else 0.0,
                    "abstain_rate_in_family": round(abstain_in_family / max(in_total, 1), 5),
                    "claimed_count_in_family": claimed_in_family,
                    "selective_accuracy_in_family": round(claimed_correct_in_family / claimed_in_family, 5) if claimed_in_family > 0 else None,
                    "null_abstain_rate": round(null_abstain / max(null_total, 1), 5),
                    "null_false_claim_rate": round((null_total - null_abstain) / max(null_total, 1), 5),
                    "null_naive_mean_top1_mass": round(float(np.mean(null_naive_masses)), 5) if null_naive_masses else 0.0,
                    "periodic_abstain_rate": round(per_abstain / max(per_total, 1), 5),
                    "periodic_false_claim_rate": round((per_total - per_abstain) / max(per_total, 1), 5),
                    "periodic_naive_mean_top1_mass": round(float(np.mean(per_naive_masses)), 5) if per_naive_masses else 0.0,
                    "ene_bits": cluster_bootstrap_ci(ene_bits_by_cluster),
                    "ene_map_hits": round(float(np.mean(ene_map_all)), 3),
                }

                arm2_oracle_summary[budget_name][pol][k_str] = {
                    "label": "LABELED_UPPER_COMPARISON_NOT_BLIND_RECOVERY",
                    "n_in_family_runs": in_total,
                    "top1_id": cluster_bootstrap_ci(o_top1_by_cluster),
                    "true_post_mass": cluster_bootstrap_ci(o_mass_by_cluster),
                    "ene_bits": cluster_bootstrap_ci(o_ene_by_cluster),
                    "ene_map_hits": round(float(np.mean(o_map_all)), 3),
                    "top1_by_family": {f: round(float(np.mean(v)), 4) for f, v in sorted(o_by_family.items())},
                }

    # -----------------------------------------------------------------------
    # Author-Cluster-Paired Bootstrap Comparisons on Arm 2 (budget_1x)
    # -----------------------------------------------------------------------
    pairs = [
        ("contiguous", "random"),
        ("mi_table", "random"),
        ("contiguous", "neg_control"),
        ("mi_table", "neg_control"),
        ("contiguous", "mi_table"),
    ]
    paired_comparisons: dict[str, Any] = {}
    for k_str in ("4", "8", "12"):
        paired_comparisons[k_str] = {}
        for pol_a, pol_b in pairs:
            diff_top1_c: dict[str, list[float]] = defaultdict(list)
            diff_mass_c: dict[str, list[float]] = defaultdict(list)
            diff_ene_c: dict[str, list[float]] = defaultdict(list)
            diff_gap_c: dict[str, list[float]] = defaultdict(list)
            for cluster in sorted(arm2_per_case[pol_a][k_str].keys()):
                la = arm2_per_case[pol_a][k_str][cluster]
                lb = arm2_per_case[pol_b][k_str][cluster]
                for ra, rb in zip(la, lb):
                    assert ra["case_id"] == rb["case_id"] and ra["seed"] == rb["seed"]
                    diff_top1_c[cluster].append(ra["top1"] - rb["top1"])
                    diff_mass_c[cluster].append(ra["mass"] - rb["mass"])
                    diff_ene_c[cluster].append(ra["ene_bits"] - rb["ene_bits"])
                    diff_gap_c[cluster].append(ra["gap"] - rb["gap"])
            paired_comparisons[k_str][f"{pol_a}_minus_{pol_b}"] = {
                "top1_diff": cluster_bootstrap_ci(diff_top1_c),
                "mass_diff": cluster_bootstrap_ci(diff_mass_c),
                "ene_bits_diff": cluster_bootstrap_ci(diff_ene_c),
                "gap_nats_diff": cluster_bootstrap_ci(diff_gap_c),
            }

    # -----------------------------------------------------------------------
    # Compute Sensitivity (budget_2x vs budget_1x on the EXACT SAME 32 cases, seed=0)
    # -----------------------------------------------------------------------
    sens_cases = sorted(frozen["runs"]["budget_2x"]["0"].keys())
    compute_sensitivity: dict[str, Any] = {"n_paired_cases": len(sens_cases), "by_k": {}}
    for k_str in ("0", "4", "8", "12"):
        d_ll_list, d_uniq_list, d_ene_list = [], [], []
        for cid in sens_cases:
            srec = sealed_by_id[cid]
            for pol in POLICIES:
                r1 = frozen["runs"]["budget_1x"]["0"][cid][pol][k_str]
                r2 = frozen["runs"]["budget_2x"]["0"][cid][pol][k_str]
                d_ll_list.append(float(r2["best_ll97_per_char"]) - float(r1["best_ll97_per_char"]))
                d_uniq_list.append(int(r2["n_unique_visited"]) - int(r1["n_unique_visited"]))
                if srec["in_family"]:
                    eb1, _ = ene_score_from_probs(r1["ene_pred_probs"])
                    eb2, _ = ene_score_from_probs(r2["ene_pred_probs"])
                    d_ene_list.append(eb2 - eb1)
        compute_sensitivity["by_k"][k_str] = {
            "delta_best_ll97_per_char_2x_minus_1x": round(float(np.mean(d_ll_list)), 6),
            "delta_unique_visited_2x_minus_1x": round(float(np.mean(d_uniq_list)), 1),
            "delta_ene_bits_2x_minus_1x": round(float(np.mean(d_ene_list)), 5),
        }

    out = {
        "audit": audit,
        "tau_null": frozen["tau_null"],
        "abstain_mass_thresh": frozen["abstain_mass_thresh"],
        "arm1_blind_resource_matched": arm1_summary,
        "arm2_labeled_upper_comparison": arm2_oracle_summary,
        "arm2_cluster_paired_comparisons_1x": paired_comparisons,
        "compute_sensitivity_2x_vs_1x": compute_sensitivity,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    EVAL_OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Phase 3] Evaluation COMPLETE in {out['elapsed_seconds']}s -> {EVAL_OUT_PATH.name}")


if __name__ == "__main__":
    main()
