"""Unblinding evaluator for experiments/running_key_followup/register/.

Verifies all frozen SHA-256 hashes before touching truth.json.
Computes:
  1. Factorial 3x3 (P-genre x K-genre) matched vs literary-only vs predetermined-mixture
     vs BC-only-selected detection power (ROC-AUC, TPR@lnBF>0, paired delta lnBF with
     paired bootstrap 95% CIs across unseen works).
  2. False-negative shift under cross-register mismatch AND labeled artificial
     K2-style coordinate+X+misspelling sensitivity suite.
  3. Splice-boundary sensitivity (natural vs spliced_crib without/with pt_resets).
  4. False-positive rate on realistic alternative ciphers (decoy_periodic_word).
  5. Blinded ENE (13-letter) predictive distributions & ECE calibration (lit_only vs predet_mix).
  6. Per-work metrics across all 24 unseen test works.
  7. Frozen single Real-K4 replay vs 30 matched whole-pipeline K4 shuffles across all 9
     register pairs (distinguishing relative null-rank shift from positive signal).

Writes results/register_summary.json. Max threads: 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REG_DIR = Path(__file__).resolve().parent
DATASET_DIR = REG_DIR / "dataset"
RESULTS_DIR = REG_DIR / "results"
REGISTERS = ("literary", "expedition_nav", "technical_inst")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def boot_paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0xAE6B007) -> dict[str, Any]:
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(n_boot)])
    return {
        "mean_diff_nats": round(float(np.mean(diff)), 4),
        "boot_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "a_beats_b": f"{int(np.sum(diff > 0))}/{n}",
    }


def boot_auc(pos: np.ndarray, neg: np.ndarray, n_boot: int = 4000, seed: int = 0xAE6A0C) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(pos)
    pt = roc_auc(pos, neg)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = roc_auc(pos[idx], neg[idx])
    return {
        "auc": round(pt, 4),
        "boot_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "pos_gt0": f"{int(np.sum(pos > 0))}/{n}",
        "neg_lt0": f"{int(np.sum(neg < 0))}/{n}",
        "pos_mean": round(float(np.mean(pos)), 3),
        "neg_mean": round(float(np.mean(neg)), 3),
    }


def eval_ene(prob_mats: list[np.ndarray], true_enes: list[str]) -> dict[str, Any]:
    top1, top5, total = 0, 0, 0
    lls, confs, corrs = [], [], []
    for pm, ene in zip(prob_mats, true_enes):
        for j in range(13):
            y = ord(ene[j]) - ord("A")
            pv = pm[j]
            lls.append(-math.log2(max(float(pv[y]), 1e-12)))
            pred = int(np.argmax(pv))
            h1 = int(pred == y)
            top1 += h1
            top5 += int(y in np.argsort(pv)[-5:])
            total += 1
            confs.append(float(pv[pred]))
            corrs.append(float(h1))
    confs_a, corrs_a = np.array(confs), np.array(corrs)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (confs_a >= lo) & (confs_a <= hi if i == 9 else confs_a < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corrs_a[m])) - float(np.mean(confs_a[m])))
    return {
        "top1_hits": f"{top1}/{total}",
        "top1_acc": round(top1 / total, 4),
        "top5_acc": round(top5 / total, 4),
        "mean_log_loss_bits": round(float(np.mean(lls)), 4),
        "top1_ece_10bin": round(ece, 4),
    }


def main() -> None:
    proto = json.loads((REG_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    fh = proto["frozen_hashes_sha256"]
    assert sha256_file(DATASET_DIR / "public_bc_only.tsv") == fh["public_bc_only_tsv"]
    assert sha256_file(DATASET_DIR / "truth.json") == fh["truth_json"]
    assert sha256_file(REG_DIR / "lm_registers.npz") == fh["lm_registers_npz"]

    truth = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))}
    preds = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    assert set(preds.keys()) == set(truth.keys())

    # 1. Factorial 3x3 (P-genre x K-genre) cell table on natural unaltered PT
    factorial_cells: dict[str, Any] = {}
    all_nat_lit, all_nat_matched, all_nat_mix, all_nat_bcsel, all_null_lit, all_null_mix = [], [], [], [], [], []
    all_per_lit, all_per_mix = [], []

    for rp in REGISTERS:
        for rk in REGISTERS:
            cell = f"{rp}__{rk}"
            nat_rows = sorted(
                [(tr["work_pair_idx"], preds[tid], tr) for tid, tr in truth.items()
                 if tr["suite"] == "natural_factorial" and tr["p_register"] == rp and tr["k_register"] == rk and tr["condition"] == "natural"],
                key=lambda x: x[0],
            )
            null_rows = sorted(
                [(tr["work_pair_idx"], preds[tid], tr) for tid, tr in truth.items()
                 if tr["suite"] == "natural_factorial" and tr["p_register"] == rp and tr["k_register"] == rk and tr["condition"] == "null_shuffle"],
                key=lambda x: x[0],
            )
            spl_rows = sorted(
                [(tr["work_pair_idx"], preds[tid], tr) for tid, tr in truth.items()
                 if tr["suite"] == "natural_factorial" and tr["p_register"] == rp and tr["k_register"] == rk and tr["condition"] == "spliced_crib"],
                key=lambda x: x[0],
            )
            per_rows = sorted(
                [(tr["work_pair_idx"], preds[tid], tr) for tid, tr in truth.items()
                 if tr["suite"] == "natural_factorial" and tr["p_register"] == rp and tr["k_register"] == rk and tr["condition"] == "decoy_periodic_word"],
                key=lambda x: x[0],
            )

            v_lit = np.array([p["ln_bf_lit_only"] for _, p, _ in nat_rows])
            v_mat = np.array([p["per_pair_ln_bf"][cell] for _, p, _ in nat_rows])
            v_mix = np.array([p["ln_bf_predet_mix"] for _, p, _ in nat_rows])
            v_bcs = np.array([p["ln_bf_bc_selected"] for _, p, _ in nat_rows])

            n_lit = np.array([p["ln_bf_lit_only"] for _, p, _ in null_rows])
            n_mat = np.array([p["per_pair_ln_bf"][cell] for _, p, _ in null_rows])
            n_mix = np.array([p["ln_bf_predet_mix"] for _, p, _ in null_rows])

            s_no_res = np.array([p["per_pair_ln_bf"][cell] for _, p, _ in spl_rows])
            s_res = np.array([p["per_pair_ln_bf_reset"][cell] for _, p, _ in spl_rows])

            p_lit = np.array([p["ln_bf_lit_only"] for _, p, _ in per_rows])
            p_mix = np.array([p["ln_bf_predet_mix"] for _, p, _ in per_rows])

            all_nat_lit.extend(v_lit.tolist())
            all_nat_matched.extend(v_mat.tolist())
            all_nat_mix.extend(v_mix.tolist())
            all_nat_bcsel.extend(v_bcs.tolist())
            all_null_lit.extend(n_lit.tolist())
            all_null_mix.extend(n_mix.tolist())
            all_per_lit.extend(p_lit.tolist())
            all_per_mix.extend(p_mix.tolist())

            factorial_cells[cell] = {
                "n_pairs": len(nat_rows),
                "lit_only_vs_null": boot_auc(v_lit, n_lit),
                "matched_prior_vs_null": boot_auc(v_mat, n_mat),
                "predet_mix_vs_null": boot_auc(v_mix, n_mix),
                "paired_matched_minus_lit_only": boot_paired_diff(v_mat, v_lit),
                "paired_mix_minus_lit_only": boot_paired_diff(v_mix, v_lit),
                "splice_reset_minus_noreset": boot_paired_diff(s_res, s_no_res),
                "decoy_periodic_gt0_lit_vs_mix": {"lit_only": f"{int(np.sum(p_lit > 0))}/8", "predet_mix": f"{int(np.sum(p_mix > 0))}/8"},
                "ene_lit_only": eval_ene([np.array(p["ene_pred_lit_only"]) for _, p, _ in nat_rows], [t["ene_13"] for _, _, t in nat_rows]),
                "ene_predet_mix": eval_ene([np.array(p["ene_pred_predet_mix"]) for _, p, _ in nat_rows], [t["ene_13"] for _, _, t in nat_rows]),
            }

    # Overall natural factorial summary (72 pairs across 9 cells)
    overall_nat = {
        "n_pairs": len(all_nat_lit),
        "lit_only_vs_null": boot_auc(np.array(all_nat_lit), np.array(all_null_lit)),
        "matched_prior_vs_null": boot_auc(np.array(all_nat_matched), np.array(all_null_mix)),
        "predet_mix_vs_null": boot_auc(np.array(all_nat_mix), np.array(all_null_mix)),
        "paired_matched_minus_lit_only": boot_paired_diff(np.array(all_nat_matched), np.array(all_nat_lit)),
        "paired_mix_minus_lit_only": boot_paired_diff(np.array(all_nat_mix), np.array(all_nat_lit)),
        "decoy_periodic_word_gt0": {
            "lit_only": f"{int(np.sum(np.array(all_per_lit) > 0))}/72",
            "predet_mix": f"{int(np.sum(np.array(all_per_mix) > 0))}/72",
            "mean_ln_bf_lit": round(float(np.mean(all_per_lit)), 3),
            "mean_ln_bf_mix": round(float(np.mean(all_per_mix)), 3),
        },
    }

    # 2. Labeled Artificial K2-style Coordinate + X + 2-Typo Sensitivity Suite (24 pos vs 24 null)
    coord_pos = [(preds[tid], tr) for tid, tr in truth.items() if tr["condition"] == "coord_sens_pos"]
    coord_null = [(preds[tid], tr) for tid, tr in truth.items() if tr["condition"] == "coord_sens_null"]
    cp_lit = np.array([p["ln_bf_lit_only"] for p, _ in coord_pos])
    cp_mix = np.array([p["ln_bf_predet_mix"] for p, _ in coord_pos])
    cn_lit = np.array([p["ln_bf_lit_only"] for p, _ in coord_null])
    cn_mix = np.array([p["ln_bf_predet_mix"] for p, _ in coord_null])
    coord_sens = {
        "label": "ARTIFICIAL_TEMPLATE_SENSITIVITY_ONLY_NOT_NATURAL_ARCHIVE",
        "n_pairs": len(coord_pos),
        "lit_only_vs_null": boot_auc(cp_lit, cn_lit),
        "predet_mix_vs_null": boot_auc(cp_mix, cn_mix),
        "paired_mix_minus_lit_only": boot_paired_diff(cp_mix, cp_lit),
        "ene_lit_only": eval_ene([np.array(p["ene_pred_lit_only"]) for p, _ in coord_pos], [t["ene_13"] for _, t in coord_pos]),
        "ene_predet_mix": eval_ene([np.array(p["ene_pred_predet_mix"]) for p, _ in coord_pos], [t["ene_13"] for _, t in coord_pos]),
    }

    # 3. Per-work metrics across all 24 unseen test works (natural condition, grouped by pt_author)
    per_work: dict[str, dict[str, Any]] = {}
    for tid, tr in truth.items():
        if tr["suite"] == "natural_factorial" and tr["condition"] == "natural":
            au = tr["pt_author"]
            per_work.setdefault(au, {"register": tr["p_register"], "pg_id": tr["pt_pg_id"], "lit_bfs": [], "mix_bfs": []})
            per_work[au]["lit_bfs"].append(preds[tid]["ln_bf_lit_only"])
            per_work[au]["mix_bfs"].append(preds[tid]["ln_bf_predet_mix"])
    per_work_summary = {
        au: {
            "register": d["register"],
            "pg_id": d["pg_id"],
            "n": len(d["lit_bfs"]),
            "mean_ln_bf_lit": round(float(np.mean(d["lit_bfs"])), 3),
            "mean_ln_bf_mix": round(float(np.mean(d["mix_bfs"])), 3),
            "gt0_lit": f"{sum(x > 0 for x in d['lit_bfs'])}/{len(d['lit_bfs'])}",
            "gt0_mix": f"{sum(x > 0 for x in d['mix_bfs'])}/{len(d['mix_bfs'])}",
        }
        for au, d in sorted(per_work.items(), key=lambda kv: (kv[1]["register"], kv[0]))
    }

    # 4. Frozen Single Real-K4 Replay vs 30 Matched Whole-Pipeline K4 Shuffles
    k4_raw = json.loads((RESULTS_DIR / "k4_register_replay.json").read_text(encoding="utf-8"))
    kr = k4_raw["k4_replay"]
    shufs = k4_raw["k4_matched_shuffles_30"]

    def emp_p(v: float, arr: list[float]) -> float:
        return round((sum(x >= v for x in arr) + 1) / (len(arr) + 1), 4)

    k4_per_pair = {}
    for pair_name, val in kr["per_pair_ln_bf"].items():
        s_vals = [s["per_pair_ln_bf"][pair_name] for s in shufs]
        k4_per_pair[pair_name] = {
            "k4_ln_bf_nats": val,
            "k4_ln_bf_reset_nats": kr["per_pair_ln_bf_reset"][pair_name],
            "shuf30_mean": round(float(np.mean(s_vals)), 3),
            "emp_p_vs_30shuf": emp_p(val, s_vals),
        }

    k4_summary = {
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "lit_only": {"k4_ln_bf_nats": kr["ln_bf_lit_only"], "shuf30_mean": round(float(np.mean([s["ln_bf_lit_only"] for s in shufs])), 3), "emp_p": emp_p(kr["ln_bf_lit_only"], [s["ln_bf_lit_only"] for s in shufs])},
        "predet_mix": {"k4_ln_bf_nats": kr["ln_bf_predet_mix"], "shuf30_mean": round(float(np.mean([s["ln_bf_predet_mix"] for s in shufs])), 3), "emp_p": emp_p(kr["ln_bf_predet_mix"], [s["ln_bf_predet_mix"] for s in shufs])},
        "bc_selected": {"pair": kr["bc_selected_pair"], "k4_ln_bf_nats": kr["ln_bf_bc_selected"], "shuf30_mean": round(float(np.mean([s["ln_bf_bc_selected"] for s in shufs])), 3), "emp_p": emp_p(kr["ln_bf_bc_selected"], [s["ln_bf_bc_selected"] for s in shufs])},
        "per_register_pair": k4_per_pair,
        "blinded_ene_lit_only": eval_ene([np.array(kr["ene_pred_lit_only"])], ["EASTNORTHEAST"]),
        "blinded_ene_predet_mix": eval_ene([np.array(kr["ene_pred_predet_mix"])], ["EASTNORTHEAST"]),
    }

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_hashes_verified": True,
        "overall_natural_factorial": overall_nat,
        "factorial_3x3_cells": factorial_cells,
        "artificial_coord_X_typo_sensitivity": coord_sens,
        "per_unseen_work_metrics": per_work_summary,
        "frozen_real_k4_replay": k4_summary,
    }
    out_path = RESULTS_DIR / "register_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== OVERALL NATURAL FACTORIAL (72 pairs across 9 P x K cells) ===")
    print(f"  lit_only   vs null: AUC={overall_nat['lit_only_vs_null']['auc']:.4f} gt0={overall_nat['lit_only_vs_null']['pos_gt0']} mean={overall_nat['lit_only_vs_null']['pos_mean']}")
    print(f"  matched    vs null: AUC={overall_nat['matched_prior_vs_null']['auc']:.4f} gt0={overall_nat['matched_prior_vs_null']['pos_gt0']} mean={overall_nat['matched_prior_vs_null']['pos_mean']}")
    print(f"  predet_mix vs null: AUC={overall_nat['predet_mix_vs_null']['auc']:.4f} gt0={overall_nat['predet_mix_vs_null']['pos_gt0']} mean={overall_nat['predet_mix_vs_null']['pos_mean']}")
    print(f"  paired (matched - lit_only): {overall_nat['paired_matched_minus_lit_only']}")
    print(f"  decoy_periodic_word > 0: {overall_nat['decoy_periodic_word_gt0']}")
    print("\n=== ARTIFICIAL COORD + X + TYPO SENSITIVITY (24 pairs) ===")
    print(f"  lit_only   vs null: AUC={coord_sens['lit_only_vs_null']['auc']:.4f} gt0={coord_sens['lit_only_vs_null']['pos_gt0']} mean={coord_sens['lit_only_vs_null']['pos_mean']}")
    print(f"  predet_mix vs null: AUC={coord_sens['predet_mix_vs_null']['auc']:.4f} gt0={coord_sens['predet_mix_vs_null']['pos_gt0']} mean={coord_sens['predet_mix_vs_null']['pos_mean']}")
    print("\n=== FROZEN REAL K4 REPLAY ===")
    print(f"  lit_only  : {k4_summary['lit_only']}")
    print(f"  predet_mix: {k4_summary['predet_mix']}")
    print(f"  bc_sel    : {k4_summary['bc_selected']}")
    print(f"  ENE lit={k4_summary['blinded_ene_lit_only']} | mix={k4_summary['blinded_ene_predet_mix']}")


if __name__ == "__main__":
    main()
