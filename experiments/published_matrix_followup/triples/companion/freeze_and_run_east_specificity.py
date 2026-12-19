"""Frozen EAST Ablation Specificity Test under `triples/companion/`:
  1. Freezes `protocol_frozen.json` BEFORE running any K4 or control ablations.
  2. Compares EAST1 (21..24), EAST2 (30..33), and paired (EAST1+EAST2) removal
     gains on Direct 3x3 Affine Hill mod-2 (GL_3(F_2) x F_2^3, 13/13 balance)
     against ALL 18 contiguous 4-letter deletions inside ENE (10) and BC (8),
     and ALL 15 non-overlapping intra-ENE 4+4 pairs, across all 3 offsets
     align in {0, 1, 2} (controlling both per-offset and max/mean across offsets).
  3. Runs the identical pipeline over 50 composition-preserving K4 ciphertext
     shuffles (max_workers=2, OMP_NUM_THREADS=1) to report empirical ranks,
     p-values, effect sizes, and Monte Carlo standard errors.
  4. Runs a repeated-plaintext control (20 repeated-4gram vs 20 non-repeating
     ENE-slot plaintexts on K4 CT and 10 matched shuffles) separating the effect
     of removing 4 equations from the fact that EAST repeats.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

COMP_DIR = Path(__file__).resolve().parent
TRIPLES_DIR = COMP_DIR.parent
sys.path.insert(0, str(TRIPLES_DIR))
RESULTS_DIR = COMP_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from hill3_parity_and_crt import (
    A2I,
    ALPHA,
    K4_CRIBS,
    K4_CT,
    exhaust_gl3_f2_affine,
)

# All 18 contiguous 4-letter windows inside ENE (21..33) and BC (63..73)
ENE_WINDOWS = [(s, s + 3) for s in range(21, 31)]  # 10 windows: 21..24 .. 30..33
BC_WINDOWS = [(s, s + 3) for s in range(63, 71)]   # 8 windows:  63..66 .. 70..73
ALL_18_WINDOWS = ENE_WINDOWS + BC_WINDOWS

# All 15 non-overlapping 4+4 pairs inside ENE (21..33)
INTRA_ENE_PAIRS = [
    (w1, w2)
    for i, w1 in enumerate(ENE_WINDOWS)
    for w2 in ENE_WINDOWS[i + 1 :]
    if w1[1] < w2[0]
]
assert len(ALL_18_WINDOWS) == 18 and len(INTRA_ENE_PAIRS) == 21

EAST1_WIN = (21, 24)
EAST2_WIN = (30, 33)
EAST_PAIR = (EAST1_WIN, EAST2_WIN)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_ct_all_windows(args: tuple[str, str, list[tuple[int, int]]]) -> dict[str, Any]:
    label, ct_str, cribs_nums = args
    ct_nums = [A2I[ch] for ch in ct_str]
    out: dict[str, Any] = {"label": label, "by_align": {}}
    for align in (0, 1, 2):
        r_full = exhaust_gl3_f2_affine(ct_nums, cribs_nums, align, affine=True, verify=False, store_surviving=False)
        base_sat = r_full["n_sat_mod2"]
        base_bal = r_full["total_balanced_assignments_summed"]

        win_res = {}
        for w0, w1 in ALL_18_WINDOWS:
            sub = [(p, c) for p, c in cribs_nums if not (w0 <= p <= w1)]
            rw = exhaust_gl3_f2_affine(ct_nums, sub, align, affine=True, verify=False, store_surviving=False)
            win_res[f"{w0}_{w1}"] = {
                "sat": rw["n_sat_mod2"],
                "delta_sat": rw["n_sat_mod2"] - base_sat,
                "log2_sat_ratio": round(math.log2((rw["n_sat_mod2"] + 1) / (base_sat + 1)), 4),
                "tot_bal": rw["total_balanced_assignments_summed"],
                "log2_bal_ratio": round(math.log2((rw["total_balanced_assignments_summed"] + 1) / (base_bal + 1)), 4),
            }

        pair_res = {}
        for (a0, a1), (b0, b1) in INTRA_ENE_PAIRS:
            sub = [(p, c) for p, c in cribs_nums if not ((a0 <= p <= a1) or (b0 <= p <= b1))]
            rp = exhaust_gl3_f2_affine(ct_nums, sub, align, affine=True, verify=False, store_surviving=False)
            pair_res[f"{a0}_{a1}__{b0}_{b1}"] = {
                "sat": rp["n_sat_mod2"],
                "delta_sat": rp["n_sat_mod2"] - base_sat,
                "log2_sat_ratio": round(math.log2((rp["n_sat_mod2"] + 1) / (base_sat + 1)), 4),
                "tot_bal": rp["total_balanced_assignments_summed"],
                "log2_bal_ratio": round(math.log2((rp["total_balanced_assignments_summed"] + 1) / (base_bal + 1)), 4),
            }

        out["by_align"][str(align)] = {
            "full_sat": base_sat,
            "full_tot_bal": base_bal,
            "windows_18": win_res,
            "intra_ene_pairs_21": pair_res,
        }
    return out


def _eval_repeat_control_one(args: tuple[str, str, list[tuple[int, int]]]) -> dict[str, Any]:
    label, ct_str, cribs_nums = args
    ct_nums = [A2I[ch] for ch in ct_str]
    out: dict[str, Any] = {"label": label, "by_align": {}}
    for align in (0, 1, 2):
        r_full = exhaust_gl3_f2_affine(ct_nums, cribs_nums, align, affine=True, verify=False, store_surviving=False)
        r_e1 = exhaust_gl3_f2_affine(ct_nums, [(p, c) for p, c in cribs_nums if not (21 <= p <= 24)], align, affine=True, verify=False, store_surviving=False)
        r_e2 = exhaust_gl3_f2_affine(ct_nums, [(p, c) for p, c in cribs_nums if not (30 <= p <= 33)], align, affine=True, verify=False, store_surviving=False)
        r_both = exhaust_gl3_f2_affine(ct_nums, [(p, c) for p, c in cribs_nums if not (21 <= p <= 24 or 30 <= p <= 33)], align, affine=True, verify=False, store_surviving=False)
        # Also test a non-endpoint 4-letter window 25..28 (NORT) as internal control
        r_mid = exhaust_gl3_f2_affine(ct_nums, [(p, c) for p, c in cribs_nums if not (25 <= p <= 28)], align, affine=True, verify=False, store_surviving=False)
        out["by_align"][str(align)] = {
            "full_sat": r_full["n_sat_mod2"],
            "d_e1": r_e1["n_sat_mod2"] - r_full["n_sat_mod2"],
            "d_e2": r_e2["n_sat_mod2"] - r_full["n_sat_mod2"],
            "d_both": r_both["n_sat_mod2"] - r_full["n_sat_mod2"],
            "d_mid": r_mid["n_sat_mod2"] - r_full["n_sat_mod2"],
            "l2_e1": math.log2((r_e1["n_sat_mod2"] + 1) / (r_full["n_sat_mod2"] + 1)),
            "l2_e2": math.log2((r_e2["n_sat_mod2"] + 1) / (r_full["n_sat_mod2"] + 1)),
            "l2_both": math.log2((r_both["n_sat_mod2"] + 1) / (r_full["n_sat_mod2"] + 1)),
            "l2_mid": math.log2((r_mid["n_sat_mod2"] + 1) / (r_full["n_sat_mod2"] + 1)),
        }
    return out


def compute_rank_desc(val: float, all_vals: list[float]) -> tuple[int, int]:
    """1-based rank (1 = largest), plus tie-aware count >= val."""
    ge = sum(1 for x in all_vals if x >= val - 1e-12)
    gt = sum(1 for x in all_vals if x > val + 1e-12)
    return gt + 1, ge


def main() -> None:
    t0 = time.perf_counter()
    n_shuf = 50
    seed = 20261207 + 7777

    # 1. Freeze protocol BEFORE running any K4 or shuffle ablations
    proto = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_workers": 2,
        "omp_num_threads": 1,
        "model": "Direct 3x3 Affine Invertible Hill mod-2 (1,344 classes/offset, exact 13/13 balance)",
        "offsets": [0, 1, 2],
        "windows_18_contiguous_4char": [f"{a}_{b}" for a, b in ALL_18_WINDOWS],
        "intra_ene_pairs_21_nonoverlapping_4plus4": [f"{a}_{b}__{c}_{d}" for (a, b), (c, d) in INTRA_ENE_PAIRS],
        "n_composition_preserving_shuffles": n_shuf,
        "shuffle_seed": seed,
        "mc_max_se_binomial": round(math.sqrt(0.25 / n_shuf), 4),
        "repeated_plaintext_control": {
            "n_repeated_plaintexts": 20,
            "n_nonrepeating_plaintexts": 20,
            "evaluated_on": "Real K4 CT + 10 matched K4 shuffles",
            "purpose": "Separate effect of removing 4 contiguous equations from the fact that EAST repeats at 21..24 and 30..33",
        },
        "hill3_code_sha256": sha256_file(TRIPLES_DIR / "hill3_parity_and_crt.py"),
    }
    (COMP_DIR / "protocol_frozen.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")
    print("FROZEN EAST specificity protocol -> protocol_frozen.json", flush=True)

    cribs_k4 = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]

    # 2. Run Real K4 + 50 composition-preserving K4 shuffles (all 18 windows + 15 pairs x 3 offsets)
    rng = np.random.default_rng(seed)
    tasks = [("REAL_K4", K4_CT, cribs_k4)]
    shuf_cts = []
    for i in range(n_shuf):
        chars = list(K4_CT)
        rng.shuffle(chars)
        s_ct = "".join(chars)
        shuf_cts.append(s_ct)
        tasks.append((f"SHUF_{i:02d}", s_ct, cribs_k4))

    print(f"Running Real K4 + {n_shuf} matched shuffles x (1 + 18 + 15) x 3 offsets on max_workers=2 ...", flush=True)
    res_map: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_eval_ct_all_windows, t): t[0] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            res_map[rec["label"]] = rec
            done += 1
            if done % 15 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    k4_rec = res_map["REAL_K4"]
    shuf_recs = [res_map[f"SHUF_{i:02d}"] for i in range(n_shuf)]

    # Summarize within-K4 ranks & shuffle-calibrated p-values (per-offset AND max/mean across offsets)
    def summarize_metric(metric_key: str) -> dict[str, Any]:
        per_align = {}
        k4_w_all_offsets = {f"{a}_{b}": [] for a, b in ALL_18_WINDOWS}
        k4_p_all_offsets = {f"{a}_{b}__{c}_{d}": [] for (a, b), (c, d) in INTRA_ENE_PAIRS}

        for align in ("0", "1", "2"):
            k4_a = k4_rec["by_align"][align]
            w_vals = {k: v[metric_key] for k, v in k4_a["windows_18"].items()}
            p_vals = {k: v[metric_key] for k, v in k4_a["intra_ene_pairs_21"].items()}
            for k, v in w_vals.items():
                k4_w_all_offsets[k].append(v)
            for k, v in p_vals.items():
                k4_p_all_offsets[k].append(v)

            e1_val = w_vals["21_24"]
            e2_val = w_vals["30_33"]
            ep_val = p_vals["21_24__30_33"]
            e1_rk, e1_ge = compute_rank_desc(e1_val, list(w_vals.values()))
            e2_rk, e2_ge = compute_rank_desc(e2_val, list(w_vals.values()))
            ep_rk, ep_ge = compute_rank_desc(ep_val, list(p_vals.values()))

            # Compare against 50 matched shuffles at same offset
            sh_e1 = [s["by_align"][align]["windows_18"]["21_24"][metric_key] for s in shuf_recs]
            sh_e2 = [s["by_align"][align]["windows_18"]["30_33"][metric_key] for s in shuf_recs]
            sh_ep = [s["by_align"][align]["intra_ene_pairs_21"]["21_24__30_33"][metric_key] for s in shuf_recs]
            # Max over all 18 windows on each shuffle (word-position selection control!)
            sh_max18 = [max(v[metric_key] for v in s["by_align"][align]["windows_18"].values()) for s in shuf_recs]
            sh_max21 = [max(v[metric_key] for v in s["by_align"][align]["intra_ene_pairs_21"].values()) for s in shuf_recs]

            def emp_p(obs: float, dist: list[float]) -> dict[str, Any]:
                ge = sum(1 for x in dist if x >= obs - 1e-12)
                p_hat = (ge + 1) / (len(dist) + 1)
                se = math.sqrt(p_hat * (1.0 - p_hat) / (len(dist) + 1))
                return {
                    "obs": round(obs, 4),
                    "shuf_median": round(float(np.median(dist)), 4),
                    "shuf_mean": round(float(np.mean(dist)), 4),
                    "shuf_sd": round(float(np.std(dist, ddof=1)), 4),
                    "z_score": round((obs - float(np.mean(dist))) / max(float(np.std(dist, ddof=1)), 1e-9), 3),
                    "ge_count": f"{ge}/{len(dist)}",
                    "p_emp": round(p_hat, 4),
                    "mc_se": round(se, 4),
                }

            per_align[align] = {
                "k4_full_sat": k4_a["full_sat"],
                "within_k4_18win_rank": {
                    "EAST1_21_24": {"val": round(e1_val, 4), "rank_of_18": e1_rk, "tied_or_higher": e1_ge},
                    "EAST2_30_33": {"val": round(e2_val, 4), "rank_of_18": e2_rk, "tied_or_higher": e2_ge},
                    "all_18_sorted_top5": sorted(((round(v, 4), k) for k, v in w_vals.items()), reverse=True)[:5],
                },
                "within_k4_21pairs_rank": {
                    "EAST1_EAST2_pair": {"val": round(ep_val, 4), "rank_of_21": ep_rk, "tied_or_higher": ep_ge},
                    "all_21_sorted_top5": sorted(((round(v, 4), k) for k, v in p_vals.items()), reverse=True)[:5],
                },
                "vs_50_shuffles_same_position": {
                    "EAST1": emp_p(e1_val, sh_e1),
                    "EAST2": emp_p(e2_val, sh_e2),
                    "EAST_pair": emp_p(ep_val, sh_ep),
                },
                "vs_50_shuffles_max_over_positions": {
                    "max_EAST1_EAST2_vs_shuf_max18": emp_p(max(e1_val, e2_val), sh_max18),
                    "EAST_pair_vs_shuf_max21": emp_p(ep_val, sh_max21),
                },
            }

        # Offset-selection-controlled aggregates (mean and max across all 3 offsets)
        k4_mean_w = {k: float(np.mean(vs)) for k, vs in k4_w_all_offsets.items()}
        k4_max_w = {k: float(np.max(vs)) for k, vs in k4_w_all_offsets.items()}
        k4_mean_p = {k: float(np.mean(vs)) for k, vs in k4_p_all_offsets.items()}

        sh_max_all_e12 = [
            max(
                s["by_align"][al]["windows_18"][wk][metric_key]
                for al in ("0", "1", "2")
                for wk in ("21_24", "30_33")
            )
            for s in shuf_recs
        ]
        sh_max_all_18x3 = [
            max(
                v[metric_key]
                for al in ("0", "1", "2")
                for v in s["by_align"][al]["windows_18"].values()
            )
            for s in shuf_recs
        ]
        k4_max_e12 = max(k4_max_w["21_24"], k4_max_w["30_33"])
        ge_max_e12 = sum(1 for x in sh_max_all_e12 if x >= k4_max_e12 - 1e-12)
        ge_max_18x3 = sum(1 for x in sh_max_all_18x3 if x >= k4_max_e12 - 1e-12)

        return {
            "per_align": per_align,
            "offset_controlled": {
                "mean_across_3_offsets_within_k4_18win": {
                    "EAST1_rank_of_18": compute_rank_desc(k4_mean_w["21_24"], list(k4_mean_w.values()))[0],
                    "EAST1_mean": round(k4_mean_w["21_24"], 4),
                    "EAST2_rank_of_18": compute_rank_desc(k4_mean_w["30_33"], list(k4_mean_w.values()))[0],
                    "EAST2_mean": round(k4_mean_w["30_33"], 4),
                    "top5_windows": sorted(((round(v, 4), k) for k, v in k4_mean_w.items()), reverse=True)[:5],
                },
                "mean_across_3_offsets_within_k4_21pairs": {
                    "EAST_pair_rank_of_21": compute_rank_desc(k4_mean_p["21_24__30_33"], list(k4_mean_p.values()))[0],
                    "EAST_pair_mean": round(k4_mean_p["21_24__30_33"], 4),
                    "top5_pairs": sorted(((round(v, 4), k) for k, v in k4_mean_p.items()), reverse=True)[:5],
                },
                "max_over_offsets_and_EAST12_vs_shuf_max_EAST12": {
                    "k4_obs": round(k4_max_e12, 4),
                    "shuf_median": round(float(np.median(sh_max_all_e12)), 4),
                    "ge_count": f"{ge_max_e12}/{n_shuf}",
                    "p_emp": round((ge_max_e12 + 1) / (n_shuf + 1), 4),
                },
                "max_over_offsets_and_EAST12_vs_shuf_max_all_18x3": {
                    "k4_obs": round(k4_max_e12, 4),
                    "shuf_median": round(float(np.median(sh_max_all_18x3)), 4),
                    "ge_count": f"{ge_max_18x3}/{n_shuf}",
                    "p_emp": round((ge_max_18x3 + 1) / (n_shuf + 1), 4),
                },
            },
        }

    # 3. Repeated-plaintext control (20 repeated-4gram vs 20 non-repeating ENE-slot plaintexts)
    # Use high-frequency English alphabet pool similar to EASTNORTHEAST
    pool = list("ETAOINSHRDLCUMWFGYPB")
    bc_part = [(63 + i, A2I[ch]) for i, ch in enumerate("BERLINCLOCK")]
    rep_tasks = []
    nonrep_tasks = []
    for k in range(20):
        # Repeated 4-gram: W1 (4 distinct) + M5 (5 chars) + W1
        w1 = rng.choice(pool, size=4, replace=False).tolist()
        mid5 = rng.choice(pool, size=5, replace=True).tolist()
        ene_rep = w1 + mid5 + w1
        cribs_rep = [(21 + i, A2I[ch]) for i, ch in enumerate(ene_rep)] + bc_part
        # Non-repeating: W1 (4 distinct) + M5 (5 chars) + W2 (4 distinct disjoint from W1)
        rem_pool = [ch for ch in pool if ch not in w1]
        w2 = rng.choice(rem_pool, size=4, replace=False).tolist()
        ene_non = w1 + mid5 + w2
        cribs_non = [(21 + i, A2I[ch]) for i, ch in enumerate(ene_non)] + bc_part

        rep_tasks.append((f"K4_REP_{k:02d}", K4_CT, cribs_rep))
        nonrep_tasks.append((f"K4_NONREP_{k:02d}", K4_CT, cribs_non))
        if k < 10:
            rep_tasks.append((f"SHUF_REP_{k:02d}", shuf_cts[k], cribs_rep))
            nonrep_tasks.append((f"SHUF_NONREP_{k:02d}", shuf_cts[k], cribs_non))

    print(f"Running repeated vs non-repeating plaintext controls ({len(rep_tasks)+len(nonrep_tasks)} runs) ...", flush=True)
    ctrl_res = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_eval_repeat_control_one, t) for t in rep_tasks + nonrep_tasks]
        for fut in as_completed(futs):
            r = fut.result()
            ctrl_res[r["label"]] = r

    def agg_ctrl(prefix: str, count: int) -> dict[str, Any]:
        out_c = {}
        for al in ("0", "1", "2"):
            sub = [ctrl_res[f"{prefix}_{i:02d}"]["by_align"][al] for i in range(count)]
            out_c[al] = {
                "mean_full_sat": round(float(np.mean([x["full_sat"] for x in sub])), 2),
                "mean_d_e1": round(float(np.mean([x["d_e1"] for x in sub])), 2),
                "mean_d_e2": round(float(np.mean([x["d_e2"] for x in sub])), 2),
                "mean_d_both": round(float(np.mean([x["d_both"] for x in sub])), 2),
                "mean_d_mid": round(float(np.mean([x["d_mid"] for x in sub])), 2),
                "mean_l2_e1": round(float(np.mean([x["l2_e1"] for x in sub])), 3),
                "mean_l2_e2": round(float(np.mean([x["l2_e2"] for x in sub])), 3),
                "mean_l2_both": round(float(np.mean([x["l2_both"] for x in sub])), 3),
                "mean_l2_mid": round(float(np.mean([x["l2_mid"] for x in sub])), 3),
            }
        return out_c

    repeat_summary = {
        "on_k4_ct_repeated_4gram_n20": agg_ctrl("K4_REP", 20),
        "on_k4_ct_nonrepeating_n20": agg_ctrl("K4_NONREP", 20),
        "on_shuffles_repeated_4gram_n10": agg_ctrl("SHUF_REP", 10),
        "on_shuffles_nonrepeating_n10": agg_ctrl("SHUF_NONREP", 10),
    }

    total_sec = round(time.perf_counter() - t0, 2)
    final = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": total_sec,
        "metric_delta_sat": summarize_metric("delta_sat"),
        "metric_log2_sat_ratio": summarize_metric("log2_sat_ratio"),
        "metric_log2_bal_ratio": summarize_metric("log2_bal_ratio"),
        "repeated_plaintext_control": repeat_summary,
    }
    out_path = RESULTS_DIR / "east_specificity_summary.json"
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"DONE EAST specificity suite in {total_sec}s! Saved {out_path}")
    print("\n=== OFFSET-CONTROLLED SUMMARY (delta_sat) ===")
    print(json.dumps(final["metric_delta_sat"]["offset_controlled"], indent=2))
    print("\n=== OFFSET-CONTROLLED SUMMARY (log2_sat_ratio) ===")
    print(json.dumps(final["metric_log2_sat_ratio"]["offset_controlled"], indent=2))
    print("\n=== REPEATED vs NON-REPEATING CONTROL (on K4 CT) ===")
    print("REP:   ", json.dumps(repeat_summary["on_k4_ct_repeated_4gram_n20"]))
    print("NONREP:", json.dumps(repeat_summary["on_k4_ct_nonrepeating_n20"]))


if __name__ == "__main__":
    main()
