"""Frozen benchmark and unchanged Real-K4 replay for exact-shift-marginalized
Gromark English evidence (`experiments/gromark_forced_plaintext/evidence/`):
  1. Freezes `protocol_frozen.json` BEFORE running Real K4.
  2. Planted hidden-key benchmark (8 unseen English passages with official K4
     cribs, 4 B10 + 4 B8, random (p, c) in S_26 x S_26) with RESELECTED primers
     (re-enumerating ALL surviving B10 & B8 primers from scratch on each CT!).
  3. Matched K4 shuffled controls (8 non-crib K4 shuffles across K4's 43
     primers) for exact discrimination calibration.
  4. Unchanged Real-K4 replay across ALL 43 surviving primers under TWO
     independent disjoint English LMs (`lm_bigram.npz` and `lm_bigram_alt.npz`).
  5. Strictly <= 2 workers (`max_workers=2`, `OMP_NUM_THREADS=1`), 1-based
     coordinates in all public summaries.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

EVID_DIR = Path(__file__).resolve().parent
GROM_DIR = EVID_DIR.parent
for _d in (str(EVID_DIR), str(GROM_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

RESULTS_DIR = EVID_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from gromark_forced_domains import AUDIT_PATH
from gromark_evidence_engine import (
    CRIB_MAP,
    HIDDEN_POS,
    K4_CRIBS,
    K4_CT,
    LM_PATH,
    MANIFEST_PATH,
    A2I,
    ALPHA,
    build_bipartite_components,
    enumerate_valid_shifts,
    evaluate_primer_evidence,
    expand_gromark,
    logsumexp_1d,
)

ALT_LM_PATH = RESULTS_DIR / "lm_bigram_alt.npz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def blackman_avg_ioc(ct: list[int], k: list[int], base: int) -> float:
    buckets: list[list[int]] = [[] for _ in range(base)]
    for ch, kv in zip(ct, k):
        buckets[kv].append(ch)
    iocs = []
    for b in buckets:
        n = len(b)
        if n >= 2:
            cnt = np.bincount(b, minlength=26)
            iocs.append(float(np.sum(cnt * (cnt - 1))) / (n * (n - 1)))
    return float(np.mean(iocs)) if iocs else 0.0


def reselect_surviving_primers_for_ct(
    ct: list[int],
    cribs: list[tuple[int, int]],
    bases: tuple[int, ...] = (8, 10),
    blind_top_k: int = 40,
) -> tuple[list[tuple[str, int]], int]:
    """Fast exact re-enumeration of surviving 5-digit Gromark primers for an
    arbitrary 97-char ciphertext `ct` and official 24 cribs. If > blind_top_k
    survive, ranks blindly by ciphertext-only Blackman IoC and returns top-K."""
    eq_pairs: list[tuple[int, int]] = []
    neq_pairs: list[tuple[int, int]] = []
    for idx1 in range(len(cribs)):
        pos1, p1 = cribs[idx1]
        c1 = ct[pos1]
        for idx2 in range(idx1 + 1, len(cribs)):
            pos2, p2 = cribs[idx2]
            c2 = ct[pos2]
            if p1 == p2 and c1 == c2:
                eq_pairs.append((pos1, pos2))
            elif (p1 == p2 and c1 != c2) or (p1 != p2 and c1 == c2):
                neq_pairs.append((pos1, pos2))

    survivors: list[tuple[float, str, int]] = []
    for base in bases:
        n_tot = base**5
        idx = np.arange(1, n_tot, dtype=np.int32)
        K = np.empty((len(idx), 97), dtype=np.int16)
        rem = idx.copy()
        for d in range(4, -1, -1):
            K[:, d] = rem % base
            rem //= base
        for i in range(5, 97):
            K[:, i] = (K[:, i - 5] + K[:, i - 4]) % base

        mask = np.ones(len(idx), dtype=bool)
        for a, b in eq_pairs:
            mask &= (K[:, a] == K[:, b])
        for a, b in neq_pairs:
            mask &= (K[:, a] != K[:, b])

        cand_indices = np.nonzero(mask)[0]
        for ci in cand_indices:
            k_list = K[ci].tolist()
            si = enumerate_valid_shifts(ct, cribs, k_list, mod=26, max_shifts=1)
            if si["feasible"]:
                p_str = "".join(str(x) for x in k_list[:5])
                survivors.append((blackman_avg_ioc(ct, k_list, base), p_str, base))

    total_n = len(survivors)
    survivors.sort(reverse=True)
    kept = [(p_str, base) for _, p_str, base in survivors[:blind_top_k]]
    return kept, total_n


def hidden_prediction_metrics(
    marg: np.ndarray,
    pt_true: list[int],
    forced_set: set[int],
) -> dict[str, Any]:
    """Compute Top-1, Top-5, NLL, 10-bin ECE, and precision at conf >= 0.5 / >= 0.8
    split into ALL 73 hidden positions vs UNFORCED hidden positions."""
    def calc(pos_list: list[int]) -> dict[str, Any]:
        if not pos_list:
            return {"n": 0}
        t1 = t5 = 0
        nlls = []
        confs = []
        accs = []
        c50_n = c50_hit = 0
        c80_n = c80_hit = 0
        for pos in pos_list:
            pr = marg[pos]
            pred = int(np.argmax(pr))
            conf = float(pr[pred])
            truth = pt_true[pos]
            hit = int(pred == truth)
            t1 += hit
            t5 += int(truth in set(np.argsort(pr)[-5:].tolist()))
            nlls.append(-math.log(max(float(pr[truth]), 1e-15)))
            confs.append(conf)
            accs.append(float(hit))
            if conf >= 0.5:
                c50_n += 1
                c50_hit += hit
            if conf >= 0.8:
                c80_n += 1
                c80_hit += hit

        confs_a = np.array(confs)
        accs_a = np.array(accs)
        ece = 0.0
        bins = np.linspace(0.0, 1.0, 11)
        for b in range(10):
            lo, hi = bins[b], bins[b + 1]
            m = (confs_a >= lo) & (confs_a <= hi if b == 9 else confs_a < hi)
            if np.any(m):
                ece += (float(np.sum(m)) / len(pos_list)) * abs(float(np.mean(accs_a[m])) - float(np.mean(confs_a[m])))

        return {
            "n": len(pos_list),
            "top1": round(t1 / len(pos_list), 4),
            "top5": round(t5 / len(pos_list), 4),
            "nll_nats": round(float(np.mean(nlls)), 4),
            "ece_10bin": round(ece, 4),
            "conf_ge_050": {"n": c50_n, "hits": c50_hit, "prec": round(c50_hit / c50_n, 4) if c50_n else None},
            "conf_ge_080": {"n": c80_n, "hits": c80_hit, "prec": round(c80_hit / c80_n, 4) if c80_n else None},
        }

    unforced = [pos for pos in HIDDEN_POS if pos not in forced_set]
    return {
        "all_73_hidden": calc(HIDDEN_POS),
        "unforced_hidden_only": calc(unforced),
        "n_algebraically_forced": len(forced_set),
    }


def _eval_one_ciphertext_task(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    lm = np.load(task["lm_path"])
    log_pi, log_T = lm["log_pi"], lm["log_T"]
    ct = task["ct"]
    cribs = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]
    primers = task["primers"]
    n_is = int(task["n_is_samples"])
    rng = np.random.default_rng(int(task["seed"]))

    rows = []
    best_pseudo = -math.inf
    best_marg = None
    best_primer = None
    best_forced_set: set[int] = set()

    for p_str, base in primers:
        k = expand_gromark([int(c) for c in p_str], base, 97)
        res = evaluate_primer_evidence(
            ct, cribs, k, log_pi, log_T,
            n_is_samples=n_is, rng=rng, need_marginals=task["need_marginals"],
        )
        if not res["feasible"]:
            continue
        row = {
            "primer": p_str,
            "base": base,
            "n_valid_shifts": res["n_valid_shifts"],
            "mean_s_pinned": res["mean_s_pinned_hidden"],
            "pseudo_hmm": res["relaxed_hmm_pseudolikelihood_log_mean"],
            "obs_uni_bf": res["exact_observed_subgraph_unigram_bf"],
            "is_full97_bi_bf": res["exact_unbiased_is_full97_bigram"]["ln_bf_vs_null"],
            "is_full97_bi_ess": res["exact_unbiased_is_full97_bigram"]["ess"],
            "is_full97_uni_bf": res["exact_unbiased_is_full97_unigram"]["ln_bf_vs_null"],
            "is_full97_uni_ess": res["exact_unbiased_is_full97_unigram"]["ess"],
        }
        rows.append(row)
        if res["relaxed_hmm_pseudolikelihood_log_mean"] > best_pseudo:
            best_pseudo = res["relaxed_hmm_pseudolikelihood_log_mean"]
            best_primer = (p_str, base)
            if task["need_marginals"] and res["hidden_marginals"] is not None:
                best_marg = res["hidden_marginals"]
                # Count algebraically forced (prob >= 1 - 1e-12)
                best_forced_set = {pos for pos in HIDDEN_POS if float(np.max(best_marg[pos])) >= 1.0 - 1e-12}

    # Rank summaries under each estimator
    by_pseudo = sorted(rows, key=lambda r: r["pseudo_hmm"], reverse=True)
    by_obs_uni = sorted(rows, key=lambda r: r["obs_uni_bf"], reverse=True)
    by_is_bi = sorted(rows, key=lambda r: r["is_full97_bi_bf"], reverse=True)
    by_is_uni = sorted(rows, key=lambda r: r["is_full97_uni_bf"], reverse=True)

    # Family mixture log-mean for B10 vs B8 (pseudo_hmm and is_full97_bi)
    def fam_score(sub: list[dict], key: str) -> float | None:
        if not sub:
            return None
        return round(logsumexp_1d(np.array([r[key] for r in sub], dtype=np.float64)) - math.log(len(sub)), 3)

    b10_rows = [r for r in rows if r["base"] == 10]
    b8_rows = [r for r in rows if r["base"] == 8]

    pred_metrics = None
    if task.get("pt_true") is not None and best_marg is not None:
        pred_metrics = hidden_prediction_metrics(best_marg, task["pt_true"], best_forced_set)

    # Top high-confidence (conf >= 0.8) 1-based positions for K4 diagnostic (NEVER claimed as plaintext!)
    top_conf_1based = None
    if task.get("emit_1based_summary") and best_marg is not None:
        top_conf_1based = [
            {
                "pos_1based": pos + 1,
                "top_letter_branch_pred": ALPHA[int(np.argmax(best_marg[pos]))],
                "branch_prob": round(float(np.max(best_marg[pos])), 4),
                "is_forced_for_top_primer": (pos in best_forced_set),
            }
            for pos in HIDDEN_POS
            if float(np.max(best_marg[pos])) >= 0.8
        ]

    true_p = task.get("true_primer")
    true_b = task.get("true_base")
    ranks = None
    if true_p is not None:
        def find_rk(lst: list[dict]) -> int | None:
            for i, r in enumerate(lst):
                if r["primer"] == true_p and r["base"] == true_b:
                    return i + 1
            return None
        ranks = {
            "true_primer": f"b{true_b}:{true_p}",
            "n_reselected_primers": len(rows),
            "rank_pseudo_hmm": find_rk(by_pseudo),
            "rank_obs_uni": find_rk(by_obs_uni),
            "rank_is_full97_bi": find_rk(by_is_bi),
            "rank_is_full97_uni": find_rk(by_is_uni),
            "top1_base_matches_true_pseudo": (by_pseudo[0]["base"] == true_b) if by_pseudo else False,
        }

    return {
        "label": task["label"],
        "lm_name": Path(task["lm_path"]).name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_primers_evaluated": len(rows),
        "top1_pseudo_hmm": by_pseudo[0] if by_pseudo else None,
        "top1_obs_uni": by_obs_uni[0] if by_obs_uni else None,
        "top1_is_full97_bi": by_is_bi[0] if by_is_bi else None,
        "top1_is_full97_uni": by_is_uni[0] if by_is_uni else None,
        "family_mix_pseudo_hmm": {"B10": fam_score(b10_rows, "pseudo_hmm"), "B8": fam_score(b8_rows, "pseudo_hmm")},
        "family_mix_is_full97_bi": {"B10": fam_score(b10_rows, "is_full97_bi_bf"), "B8": fam_score(b8_rows, "is_full97_bi_bf")},
        "true_primer_ranks": ranks,
        "prediction_metrics": pred_metrics,
        "top_primer_high_conf_1based_diagnostic": top_conf_1based,
        "top5_pseudo_hmm": by_pseudo[:5],
    }


def main() -> None:
    t_wall0 = time.perf_counter()
    assert ALT_LM_PATH.exists(), "Run gromark_evidence_engine.py first!"
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    k4_primers = [(s["primer"], 10) for s in audit["base10"]["survivors"]] + [(s["primer"], 8) for s in audit["base8"]["survivors"]]

    # 1. Freeze protocol BEFORE running Real K4!
    n_is = 2000
    seed = 20261207 + 9090
    proto = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_workers": 2,
        "omp_num_threads": 1,
        "n_is_samples_per_primer": n_is,
        "estimators": {
            "EXACT_UNBIASED_IS_FULL97": "Exact normalized full-97 marginal likelihood P(C|cribs,k) via unbiased IS over (s, pi_P^un, pi_C^un) with exact denominator, ESS, and MC SE",
            "RELAXED_HMM_PSEUDOLIKELIHOOD": "Exact average over all valid shifts s of 26-state bigram HMM (clearly labeled pseudolikelihood: relaxes shared untouched-letter equalities)",
            "EXACT_OBSERVED_SUBGRAPH_UNIGRAM": "100% exact shift-marginalized unigram log-BF strictly on s-pinned observed-P positions (zero MC variance)",
        },
        "planted_benchmark_n": 8,
        "matched_k4_noncrib_shuffles_n": 8,
        "language_models": ["lm_bigram.npz (8 train authors)", "lm_bigram_alt.npz (12 disjoint test_key authors)"],
        "engine_sha256": sha256_file(EVID_DIR / "gromark_evidence_engine.py"),
    }
    (EVID_DIR / "protocol_frozen.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")
    print("FROZEN Gromark evidence protocol -> protocol_frozen.json", flush=True)

    # 2. Build 8 planted hidden-key passages (4 B10 + 4 B8) with RESELECTED primers!
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    cribs_k4 = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]
    planted_spec = [
        ("98800", 10), ("20707", 10), ("84393", 10), ("40909", 10),
        ("00351", 8), ("00537", 8), ("40311", 8), ("40577", 8),
    ]
    tasks: list[dict[str, Any]] = []
    for idx_p, (p_str, base) in enumerate(planted_spec):
        txt = Path(manifest["test_pt"][4 + idx_p]["alpha_path"]).read_text(encoding="ascii").strip()
        start = int(len(txt) * 0.71) + idx_p * 23
        pt_s = txt[start : start + 97]
        pt_s = pt_s[:21] + "EASTNORTHEAST" + pt_s[34:63] + "BERLINCLOCK" + pt_s[74:]
        pt_nums = [A2I[ch] for ch in pt_s]
        p_perm = rng.permutation(26).tolist()
        c_perm = rng.permutation(26).tolist()
        inv_c = [0] * 26
        for ch, v in enumerate(c_perm):
            inv_c[v] = ch
        k = expand_gromark([int(c) for c in p_str], base, 97)
        ct_syn = [inv_c[(p_perm[pt_nums[i]] + k[i]) % 26] for i in range(97)]

        resel, total_resel = reselect_surviving_primers_for_ct(ct_syn, cribs_k4, bases=(8, 10), blind_top_k=40)
        in_blind_top40 = (p_str, base) in resel
        print(f"  Planted {idx_p} (true b{base}:{p_str}): reselected {total_resel} -> blind top-{len(resel)} (true_in_top40={in_blind_top40})", flush=True)
        tasks.append({
            "label": f"PLANTED_{idx_p:02d}_b{base}_{p_str}",
            "ct": ct_syn,
            "primers": resel,
            "lm_path": str(LM_PATH),
            "n_is_samples": n_is,
            "seed": seed + 100 + idx_p,
            "need_marginals": True,
            "pt_true": pt_nums,
            "true_primer": p_str,
            "true_base": base,
            "emit_1based_summary": False,
        })

    # 3. Build 8 matched K4 non-crib shuffles (exact same 43 surviving primers as K4!)
    ct_k4 = [A2I[ch] for ch in K4_CT]
    nc_vals = [ct_k4[i] for i in HIDDEN_POS]
    for sh_i in range(8):
        sh_ct = list(ct_k4)
        perm_nc = rng.permutation(nc_vals).tolist()
        for pos, val in zip(HIDDEN_POS, perm_nc):
            sh_ct[pos] = val
        tasks.append({
            "label": f"SHUF_K4_NC_{sh_i:02d}",
            "ct": sh_ct,
            "primers": k4_primers,
            "lm_path": str(LM_PATH),
            "n_is_samples": n_is,
            "seed": seed + 200 + sh_i,
            "need_marginals": False,
            "pt_true": None,
            "true_primer": None,
            "true_base": None,
            "emit_1based_summary": False,
        })

    # 4. Unchanged Real-K4 replay on BOTH independent English LMs (LM_1 and LM_2)
    for lm_tag, lm_p in [("REAL_K4_LM1", LM_PATH), ("REAL_K4_LM2_ALT", ALT_LM_PATH)]:
        tasks.append({
            "label": lm_tag,
            "ct": ct_k4,
            "primers": k4_primers,
            "lm_path": str(lm_p),
            "n_is_samples": n_is,
            "seed": seed + (300 if lm_tag == "REAL_K4_LM1" else 301),
            "need_marginals": True,
            "pt_true": None,
            "true_primer": None,
            "true_base": None,
            "emit_1based_summary": True,
        })

    print(f"Running {len(tasks)} evaluation suites on max_workers=2 ...", flush=True)
    res_map: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_eval_one_ciphertext_task, t): t["label"] for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            res_map[rec["label"]] = rec
            t1_p = rec["top1_pseudo_hmm"]
            print(
                f"  DONE {rec['label']:24s} ({rec['elapsed_sec']:5.1f}s) n={rec['n_primers_evaluated']:2d} "
                f"top1_pseudo={t1_p['primer']}(b{t1_p['base']}:{t1_p['pseudo_hmm']}) "
                f"top1_is_bi={rec['top1_is_full97_bi']['is_full97_bi_bf']}(ESS={rec['top1_is_full97_bi']['is_full97_bi_ess']}) "
                f"ranks={rec['true_primer_ranks']}",
                flush=True,
            )

    planted_recs = [res_map[t["label"]] for t in tasks if t["label"].startswith("PLANTED_")]
    shuf_recs = [res_map[t["label"]] for t in tasks if t["label"].startswith("SHUF_K4_NC_")]
    k4_lm1 = res_map["REAL_K4_LM1"]
    k4_lm2 = res_map["REAL_K4_LM2_ALT"]

    # Aggregate planted vs shuffle discrimination
    pl_pseudo = [r["top1_pseudo_hmm"]["pseudo_hmm"] for r in planted_recs]
    sh_pseudo = [r["top1_pseudo_hmm"]["pseudo_hmm"] for r in shuf_recs]
    pl_obs = [r["top1_obs_uni"]["obs_uni_bf"] for r in planted_recs]
    sh_obs = [r["top1_obs_uni"]["obs_uni_bf"] for r in shuf_recs]
    pl_is = [r["top1_is_full97_bi"]["is_full97_bi_bf"] for r in planted_recs]
    sh_is = [r["top1_is_full97_bi"]["is_full97_bi_bf"] for r in shuf_recs]

    def auc_score(pos_v: list[float], neg_v: list[float]) -> float:
        wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos_v for n in neg_v)
        return round(wins / (len(pos_v) * len(neg_v)), 4)

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": round(time.perf_counter() - t_wall0, 2),
        "planted_8_summary": {
            "true_primer_rank1_pseudo_hmm": sum(1 for r in planted_recs if r["true_primer_ranks"]["rank_pseudo_hmm"] == 1),
            "true_primer_rank1_obs_uni": sum(1 for r in planted_recs if r["true_primer_ranks"]["rank_obs_uni"] == 1),
            "true_primer_rank1_is_full97_bi": sum(1 for r in planted_recs if r["true_primer_ranks"]["rank_is_full97_bi"] == 1),
            "true_primer_rank1_is_full97_uni": sum(1 for r in planted_recs if r["true_primer_ranks"]["rank_is_full97_uni"] == 1),
            "true_base_family_acc_pseudo_hmm": sum(1 for r in planted_recs if r["true_primer_ranks"]["top1_base_matches_true_pseudo"]),
            "auc_vs_8_shuffles": {
                "pseudo_hmm": auc_score(pl_pseudo, sh_pseudo),
                "obs_uni_bf": auc_score(pl_obs, sh_obs),
                "is_full97_bi": auc_score(pl_is, sh_is),
            },
            "mean_top1_score_planted_vs_shuffles": {
                "pseudo_hmm": [round(float(np.mean(pl_pseudo)), 3), round(float(np.mean(sh_pseudo)), 3)],
                "obs_uni_bf": [round(float(np.mean(pl_obs)), 3), round(float(np.mean(sh_obs)), 3)],
                "is_full97_bi": [round(float(np.mean(pl_is)), 3), round(float(np.mean(sh_is)), 3)],
            },
            "prediction_calibration_mean_across_8_planted": {
                "all_73_top1": round(float(np.mean([r["prediction_metrics"]["all_73_hidden"]["top1"] for r in planted_recs])), 4),
                "all_73_top5": round(float(np.mean([r["prediction_metrics"]["all_73_hidden"]["top5"] for r in planted_recs])), 4),
                "all_73_ece": round(float(np.mean([r["prediction_metrics"]["all_73_hidden"]["ece_10bin"] for r in planted_recs])), 4),
                "unforced_top1": round(float(np.mean([r["prediction_metrics"]["unforced_hidden_only"]["top1"] for r in planted_recs])), 4),
                "unforced_conf_ge_050_hits_total": f"{sum(r['prediction_metrics']['unforced_hidden_only']['conf_ge_050']['hits'] for r in planted_recs)}/{sum(r['prediction_metrics']['unforced_hidden_only']['conf_ge_050']['n'] for r in planted_recs)}",
                "unforced_conf_ge_080_hits_total": f"{sum(r['prediction_metrics']['unforced_hidden_only']['conf_ge_080']['hits'] for r in planted_recs)}/{sum(r['prediction_metrics']['unforced_hidden_only']['conf_ge_080']['n'] for r in planted_recs)}",
            },
        },
        "real_k4_vs_8_shuffles": {
            "k4_lm1_top1_pseudo": k4_lm1["top1_pseudo_hmm"],
            "k4_lm2_top1_pseudo": k4_lm2["top1_pseudo_hmm"],
            "shuffles_8_pseudo_range": [round(min(sh_pseudo), 3), round(float(np.median(sh_pseudo)), 3), round(max(sh_pseudo), 3)],
            "k4_lm1_beats_shuffles_pseudo": sum(1 for x in sh_pseudo if k4_lm1["top1_pseudo_hmm"]["pseudo_hmm"] > x),
            "k4_lm1_top1_obs_uni": k4_lm1["top1_obs_uni"],
            "shuffles_8_obs_uni_range": [round(min(sh_obs), 3), round(float(np.median(sh_obs)), 3), round(max(sh_obs), 3)],
            "k4_lm1_top1_is_bi": k4_lm1["top1_is_full97_bi"],
            "k4_lm2_top1_is_bi": k4_lm2["top1_is_full97_bi"],
            "shuffles_8_is_bi_range": [round(min(sh_is), 3), round(float(np.median(sh_is)), 3), round(max(sh_is), 3)],
            "k4_lm1_family_mix_pseudo": k4_lm1["family_mix_pseudo_hmm"],
            "k4_lm2_family_mix_pseudo": k4_lm2["family_mix_pseudo_hmm"],
        },
        "detail_planted": planted_recs,
        "detail_shuffles": shuf_recs,
        "detail_k4_lm1": k4_lm1,
        "detail_k4_lm2": k4_lm2,
    }
    out_path = RESULTS_DIR / "gromark_evidence_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {summary['total_compute_sec']}s! Saved {out_path}")
    print("\n=== PLANTED 8 SUMMARY ===")
    print(json.dumps(summary["planted_8_summary"], indent=2))
    print("\n=== REAL K4 (LM1 & LM2) vs 8 SHUFFLES ===")
    print(json.dumps(summary["real_k4_vs_8_shuffles"], indent=2))


if __name__ == "__main__":
    main()
