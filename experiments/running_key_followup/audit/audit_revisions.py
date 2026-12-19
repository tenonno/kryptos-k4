"""Rigorous mathematical corrections and revisions for experiments/running_key_followup/audit/.

Preserves ALL original score files (predictions.jsonl, benchmark_summary.json,
identifiability_and_bounds.json) completely untouched. Writes results/audit_revisions.json.

Covers:
  1. Exact qualification/retraction of the 68.2-bit hidden-73 claim:
     - Distinguishes held-out cross-entropy (UPPER bound on true entropy) from internal
       stationary entropy rate H_int(M_k) of a specified Markov-k generative law.
     - Computes exact H_int(M_0), H_int(M_1), H_int(M_2) of train_lm.npz.
     - On exact finite-alphabet oracle Z_4^8, reports expected posterior entropy,
       single-observation posterior entropy distribution (min/q05/med/q95/max across all 256 c),
       and support size.
  2. Rigorous M=142,170 tail bounds for tri-gram scores (11, 13, 24 chars):
     - Exact transfer-matrix DP moment generating function M(lambda) to machine precision.
     - Exact Chernoff upper bound (zero extrapolation, zero MC noise).
     - Exact exponentially tilted Importance Sampling (50,000 tilted paths, <1% relative SE)
       for p ~ 3.5e-7 and 7.0e-8.
     - Side-by-side comparison vs earlier mc_top1pct_exp_tail extrapolation.
  3. Exact L=11 autokey filter diagnosis & full lag overlap geometry (L=1..96):
     - Explains why 12/12 L=11 decoys passed run_benchmark.py (total>=3 omitted L=11's 2 overlaps
       and exact_L11 was computed but not applied in non_decoy_cfgs).
     - Re-evaluates saved predictions.jsonl with exact_L11 applied (0/12 L=11 pass, checking pos FPR).
     - Enumerates exact within-crib and cross-block direct overlaps for all L=1..96.

Max threads: 1 (deterministic).
"""

from __future__ import annotations

import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

AUDIT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = AUDIT_DIR / "results"
DATASET_DIR = AUDIT_DIR / "dataset"


# ---------------------------------------------------------------------------
# 1. Internal Markov-k Entropy Rates & Exact Single-Observation Oracle
# ---------------------------------------------------------------------------

def compute_internal_markov_entropies() -> dict[str, Any]:
    """Compute exact internal stationary entropy rates H_int(M_k) of the fitted
    train_lm.npz Markov-0, Markov-1, and Markov-2 models (as distinct from LOAO
    held-out cross-entropy H(P_true, M_k) >= H(P_true)).
    """
    lm = np.load(AUDIT_DIR / "train_lm.npz")
    log_unif = -math.log(26.0)
    p1 = np.exp(lm["ll1"] + log_unif)
    p1 /= p1.sum()
    p2 = np.exp(lm["ll2"] + log_unif)
    p2 /= p2.sum(axis=-1, keepdims=True)
    p3 = np.exp(lm["ll3"] + log_unif)
    p3 /= p3.sum(axis=-1, keepdims=True)

    ln2 = math.log(2.0)

    # Order-0 internal entropy
    h0_int = float(-np.sum(p1 * np.log(p1)) / ln2)

    # Order-1 stationary distribution via power iteration on 26x26
    pi1 = np.full(26, 1.0 / 26.0)
    for _ in range(200):
        pi1 = pi1 @ p2
    pi1 /= pi1.sum()
    h1_int = float(-np.sum(pi1[:, None] * p2 * np.log(p2)) / ln2)

    # Order-2 stationary distribution on 676 bigram states (a,b) -> (b,c) with prob p3[a,b,c]
    pi2 = np.full((26, 26), 1.0 / 676.0)
    for _ in range(200):
        # next[b, c] = sum_a pi2[a, b] * p3[a, b, c]
        pi2 = np.einsum("ab,abc->bc", pi2, p3)
    pi2 /= pi2.sum()
    h2_int = float(-np.sum(pi2[:, :, None] * p3 * np.log(p3)) / ln2)

    proto = json.loads((AUDIT_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    loao = proto["disjoint_training_lm"]["loao_entropy_bits_per_char"]
    log2_26 = math.log2(26.0)

    rows = []
    for k, h_int in [(0, h0_int), (1, h1_int), (2, h2_int)]:
        h_loao = loao[f"h{k}"]["mean"]
        # Under generative law M_k itself, expected 73-char equivocation >= 73*(2*h_int - log2(26))
        lb_mk = max(0.0, 73.0 * (2.0 * h_int - log2_26))
        rows.append({
            "order_k": k,
            "internal_stationary_entropy_H_int_bits": round(h_int, 4),
            "heldout_LOAO_cross_entropy_bits": h_loao,
            "cross_entropy_minus_internal_bits": round(h_loao - h_int, 4),
            "expected_equivocation_lb_IF_true_law_is_Mk_bits": round(lb_mk, 2),
        })

    return {
        "log2_26_bits": round(log2_26, 6),
        "models": rows,
        "retraction_and_qualification": (
            "Held-out LOAO cross-entropy H(P_true, M_k) is an UPPER bound on true English entropy "
            "H(P_true), NOT a lower bound. Plugging H_LOAO (2.817 bits/char for 4-gram) into "
            "73*(2h - log2(26)) = 68.18 bits therefore does NOT establish a lower bound on true "
            "English hidden-plaintext equivocation (for real English with h_true ~ 1.3-1.5 < 2.3502, "
            "the bound yields 0 bits). The inequality E_C[H(P_hid|C,crib)] >= H(P_hid|crib) + "
            "H(K_hid|crib) - 73*log2(26) is rigorous ONLY for the expected posterior entropy when "
            "the true generative law IS M_k itself, using M_k's internal entropy rate H_int(M_k)."
        ),
    }


def exact_oracle_single_obs_vs_expected() -> dict[str, Any]:
    """On the exact Z_4^8 finite-alphabet oracle, distinguish:
      - Expected posterior entropy E_C[H(P_hid | C, crib)]
      - Single-observation posterior entropy H(P_hid | C = c_obs, crib) across all 256 c_obs
      - Support size |{p : P(p | c_obs, crib) > 0}|
    """
    regimes = {
        "high_entropy_2h_gt_logM": np.array([
            [0.50, 0.30, 0.15, 0.05],
            [0.10, 0.50, 0.30, 0.10],
            [0.15, 0.10, 0.50, 0.25],
            [0.25, 0.10, 0.05, 0.60],
        ], dtype=np.float64),
        "low_entropy_2h_lt_logM": np.array([
            [0.82, 0.12, 0.04, 0.02],
            [0.04, 0.82, 0.10, 0.04],
            [0.02, 0.04, 0.82, 0.12],
            [0.12, 0.02, 0.04, 0.82],
        ], dtype=np.float64),
    }
    crib_pos = [1, 2, 5, 6]
    hid_pos = [0, 3, 4, 7]
    p_crib_vals = (0, 1, 2, 2)
    k_crib_vals = (1, 1, 0, 3)
    all_4 = list(itertools.product(range(4), repeat=4))
    idx_map = {t: i for i, t in enumerate(all_4)}

    def stitch(hid, crib):
        arr = [0] * 8
        for idx, val in zip(hid_pos, hid):
            arr[idx] = val
        for idx, val in zip(crib_pos, crib):
            arr[idx] = val
        return tuple(arr)

    def seq_prob(seq, pi, T):
        p = float(pi[seq[0]])
        for i in range(len(seq) - 1):
            p *= float(T[seq[i], seq[i + 1]])
        return p

    out = {}
    for name, T in regimes.items():
        eigvals, eigvecs = np.linalg.eig(T.T)
        pi = np.real(eigvecs[:, int(np.argmin(np.abs(eigvals - 1.0)))])
        pi /= pi.sum()
        p_dist = np.array([seq_prob(stitch(h, p_crib_vals), pi, T) for h in all_4])
        p_dist /= p_dist.sum()
        k_dist = np.array([seq_prob(stitch(h, k_crib_vals), pi, T) for h in all_4])
        k_dist /= k_dist.sum()

        c_probs = np.zeros(256)
        single_H = np.zeros(256)
        supports = np.zeros(256, dtype=np.int64)
        for ci, c_hid in enumerate(all_4):
            post = np.array([p_dist[pi_i] * k_dist[idx_map[tuple((c_hid[j] - p_hid[j]) % 4 for j in range(4))]]
                             for pi_i, p_hid in enumerate(all_4)])
            z = post.sum()
            c_probs[ci] = z
            post /= z
            nz = post[post > 0]
            supports[ci] = len(nz)
            single_H[ci] = float(-np.sum(nz * np.log2(nz)))

        # Weighted quantiles of single-observation H(P_hid | C = c) under P(C = c)
        order = np.argsort(single_H)
        cdf = np.cumsum(c_probs[order])
        def wq(q: float) -> float:
            return float(single_H[order[np.searchsorted(cdf, q)]])

        out[name] = {
            "expected_posterior_entropy_bits": round(float(np.sum(c_probs * single_H)), 4),
            "single_obs_H_min_bits": round(float(np.min(single_H)), 4),
            "single_obs_H_q05_bits": round(wq(0.05), 4),
            "single_obs_H_median_bits": round(wq(0.50), 4),
            "single_obs_H_q95_bits": round(wq(0.95), 4),
            "single_obs_H_max_bits": round(float(np.max(single_H)), 4),
            "support_size_all_c": int(supports[0]),
        }
    return out


# ---------------------------------------------------------------------------
# 2. Exact Transfer-Matrix Chernoff Bound & Exponentially Tilted IS for M=142,170
# ---------------------------------------------------------------------------

def exact_segment_log_mgf(length: int, lam: float, ll1: np.ndarray, ll2: np.ndarray, ll3: np.ndarray) -> tuple[float, list[np.ndarray]]:
    """Compute exact log E_U[exp(lam * sum_score)] for uniform IID sequence of `length` >= 3
    under order-2 score: ll1[x0] + ll2[x0,x1] + sum_{i=2}^{L-1} ll3[x_{i-2}, x_{i-1}, x_i].
    Returns (log_mgf, backward_Z_tables) for exact exponentially tilted importance sampling.
    """
    log_u = -math.log(26.0)
    # Backward DP: Z_t[a, b] = log E[exp(lam * remaining) | x_{t-2}=a, x_{t-1}=b] for t = length .. 2
    Z: list[np.ndarray] = [None] * (length + 1)  # type: ignore
    Z[length] = np.zeros((26, 26), dtype=np.float64)

    for t in range(length - 1, 1, -1):
        # For each (a, b): log sum_c (1/26) * exp(lam * ll3[a, b, c] + Z[t+1][b, c])
        # shape (26, 26, 26)
        w = lam * ll3 + Z[t + 1][None, :, :] + log_u
        m = np.max(w, axis=2, keepdims=True)
        Z[t] = (m[:, :, 0] + np.log(np.sum(np.exp(w - m), axis=2)))

    # Initial two letters (x0, x1):
    # w01[a, b] = lam * (ll1[a] + ll2[a, b]) + Z[2][a, b] + 2 * log_u
    w01 = lam * (ll1[:, None] + ll2) + Z[2] + 2.0 * log_u
    m01 = float(np.max(w01))
    log_mgf = m01 + math.log(float(np.sum(np.exp(w01 - m01))))
    return log_mgf, Z


def sample_tilted_segment(
    length: int,
    lam: float,
    ll1: np.ndarray,
    ll2: np.ndarray,
    ll3: np.ndarray,
    Z: list[np.ndarray],
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n_samples paths from the EXACT exponentially tilted Markov-2 chain,
    returning their raw sum_score = ll1[x0] + ll2[x0,x1] + sum ll3[x_{i-2},x_{i-1},x_i].
    """
    # Initial pair distribution proportional to exp(lam*(ll1[a]+ll2[a,b]) + Z[2][a,b])
    w01 = lam * (ll1[:, None] + ll2) + Z[2]
    w01 -= np.max(w01)
    p01 = np.exp(w01).ravel()
    p01 /= p01.sum()
    idx01 = rng.choice(676, size=n_samples, p=p01)
    a = idx01 // 26
    b = idx01 % 26
    scores = ll1[a] + ll2[a, b]

    for t in range(2, length):
        # Transition probs for each (a, b) -> c
        w = lam * ll3 + Z[t + 1][None, :, :]
        w -= np.max(w, axis=2, keepdims=True)
        probs = np.exp(w)
        probs /= probs.sum(axis=2, keepdims=True)
        cdf = np.cumsum(probs, axis=2)  # (26, 26, 26)
        u = rng.random(n_samples)
        # Vectorized sampling from cdf[a, b, :]
        c = np.sum(cdf[a, b, :] < u[:, None], axis=1)
        c = np.clip(c, 0, 25)
        scores += ll3[a, b, c]
        a, b = b, c
    return scores


def compute_rigorous_tail_bounds() -> dict[str, Any]:
    """Compute exact Chernoff thresholds and exponentially tilted IS thresholds for
    M = 142,170 (FWER = 0.05 and 0.01) on 11-char, 13-char, and 24-char tri-gram scores,
    and compare against the earlier unverified mc_top1pct_exp_tail extrapolation.
    """
    lm = np.load(AUDIT_DIR / "train_lm.npz")
    ll1, ll2, ll3 = lm["ll1"], lm["ll2"], lm["ll3"]

    # Load positive_rk true-tableau tri scores by work_cluster_id from saved predictions.jsonl + truth.json
    truth_by_id = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))}
    preds_by_id = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    prev_summary = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))

    def pos_clusters(seg_key: str) -> list[list[float]]:
        buckets: list[list[float]] = [[] for _ in range(24)]
        for tid, tr in truth_by_id.items():
            if tr["condition"] == "positive_rk":
                cfg = f"{tr['alphabet']}/{tr['mode']}"
                buckets[tr["work_cluster_id"]].append(preds_by_id[tid]["per_config"][cfg][seg_key]["tri"])
        return buckets

    def rate_with_ci(buckets: list[list[float]], thr: float) -> dict[str, Any]:
        rng_b = np.random.default_rng(0x5EED142)
        cl_rates = np.array([np.mean([x >= thr for x in cl]) for cl in buckets])
        hits = sum(sum(x >= thr for x in cl) for cl in buckets)
        n = sum(len(cl) for cl in buckets)
        boots = [float(np.mean(cl_rates[rng_b.integers(0, len(buckets), size=len(buckets))])) for _ in range(4000)]
        return {
            "rate": round(float(np.mean(cl_rates)), 4),
            "hits": f"{hits}/{n}",
            "cluster_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        }

    def log_mgf_total(seg_kind: str, lam: float) -> float:
        if seg_kind == "11":
            return exact_segment_log_mgf(11, lam, ll1, ll2, ll3)[0]
        elif seg_kind == "13":
            return exact_segment_log_mgf(13, lam, ll1, ll2, ll3)[0]
        else:
            return exact_segment_log_mgf(13, lam, ll1, ll2, ll3)[0] + exact_segment_log_mgf(11, lam, ll1, ll2, ll3)[0]

    def chernoff_log_tail(seg_kind: str, m_len: int, t_per_char: float) -> tuple[float, float]:
        # inf_{lam > 0} (log_mgf(lam) - lam * m_len * t_per_char)
        res = minimize_scalar(lambda l: log_mgf_total(seg_kind, l) - l * m_len * t_per_char, bounds=(1e-4, 4.0), method="bounded")
        return float(res.fun), float(res.x)

    def is_tail_prob(seg_kind: str, m_len: int, t_per_char: float, lam_opt: float, n_is: int = 50_000, seed: int = 20261207) -> tuple[float, float]:
        rng = np.random.default_rng(seed)
        if seg_kind == "11":
            lmgf, Z11 = exact_segment_log_mgf(11, lam_opt, ll1, ll2, ll3)
            raw_sum = sample_tilted_segment(11, lam_opt, ll1, ll2, ll3, Z11, n_is, rng)
        elif seg_kind == "13":
            lmgf, Z13 = exact_segment_log_mgf(13, lam_opt, ll1, ll2, ll3)
            raw_sum = sample_tilted_segment(13, lam_opt, ll1, ll2, ll3, Z13, n_is, rng)
        else:
            lmgf13, Z13 = exact_segment_log_mgf(13, lam_opt, ll1, ll2, ll3)
            lmgf11, Z11 = exact_segment_log_mgf(11, lam_opt, ll1, ll2, ll3)
            lmgf = lmgf13 + lmgf11
            raw_sum = (
                sample_tilted_segment(13, lam_opt, ll1, ll2, ll3, Z13, n_is, rng)
                + sample_tilted_segment(11, lam_opt, ll1, ll2, ll3, Z11, n_is, rng)
            )
        # Weight = exp(lmgf - lam_opt * raw_sum) * 1{raw_sum >= m_len * t_per_char}
        ind = raw_sum >= (m_len * t_per_char)
        w = np.where(ind, np.exp(lmgf - lam_opt * raw_sum), 0.0)
        est = float(np.mean(w))
        se = float(np.std(w, ddof=1) / math.sqrt(n_is))
        return est, se

    M = 142_170
    results: dict[str, Any] = {"M_hypotheses": M, "n_is_samples": 50_000, "segments": {}}

    for seg_kind, m_len, seg_key, prev_key in [
        ("11", 11, "s11", "11_chars_BC"),
        ("13", 13, "s13", "13_chars_ENE"),
        ("24", 24, "s24", "24_chars_13_plus_11"),
    ]:
        buckets = pos_clusters(seg_key)
        prev_row = [r for r in prev_summary["multiple_testing_power_degradation_tri"][prev_key] if r["M_hypotheses"] == M][0]
        seg_out: dict[str, Any] = {}

        for alpha in (0.05, 0.01):
            target_p = 1.0 - (1.0 - alpha) ** (1.0 / M)
            log_target = math.log(target_p)

            # 1. Exact Chernoff threshold via bisection (100% rigorous conservative upper bound)
            lo, hi = -1.0, 3.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                lbound, _ = chernoff_log_tail(seg_kind, m_len, mid)
                if lbound > log_target:
                    lo = mid
                else:
                    hi = mid
            thr_chernoff = hi

            # 2. Exact IS threshold via bisection (with fixed seed for smooth root-finding, then independent validation draw)
            lo_is, hi_is = -1.0, thr_chernoff + 0.1
            for _ in range(20):
                mid = 0.5 * (lo_is + hi_is)
                _, lam_m = chernoff_log_tail(seg_kind, m_len, mid)
                p_est, _ = is_tail_prob(seg_kind, m_len, mid, lam_m, n_is=20_000, seed=101)
                if p_est > target_p:
                    lo_is = mid
                else:
                    hi_is = mid
            thr_is = 0.5 * (lo_is + hi_is)
            _, lam_final = chernoff_log_tail(seg_kind, m_len, thr_is)
            p_check, p_se = is_tail_prob(seg_kind, m_len, thr_is, lam_final, n_is=50_000, seed=20261207)

            # Also evaluate exact IS tail probability AT the old exponential-extrapolated threshold!
            old_thr = prev_row[f"fwer_{alpha}"]["threshold_tri_nats"]
            _, lam_old = chernoff_log_tail(seg_kind, m_len, old_thr)
            p_old_actual, p_old_se = is_tail_prob(seg_kind, m_len, old_thr, lam_old, n_is=50_000, seed=20261208)

            seg_out[f"fwer_{alpha}"] = {
                "target_per_test_p": float(f"{target_p:.3e}"),
                "old_exp_extrap_threshold": old_thr,
                "old_exp_extrap_actual_p_via_IS": float(f"{p_old_actual:.3e}"),
                "old_exp_extrap_power": prev_row[f"fwer_{alpha}"]["hits"],
                "exact_chernoff_conservative_threshold": round(thr_chernoff, 4),
                "exact_chernoff_achievable_power_lb": rate_with_ci(buckets, thr_chernoff),
                "exact_IS_threshold": round(thr_is, 4),
                "exact_IS_verified_p": float(f"{p_check:.3e}"),
                "exact_IS_rel_se": round(p_se / max(p_check, 1e-30), 4),
                "exact_IS_power": rate_with_ci(buckets, thr_is),
            }
        results["segments"][prev_key] = seg_out

    return results


# ---------------------------------------------------------------------------
# 3. Exact L=11 Autokey Filter Diagnosis & Full Lag Overlap Geometry (L=1..96)
# ---------------------------------------------------------------------------

def diagnose_l11_and_lag_geometry() -> dict[str, Any]:
    # Full lag overlap table for K4 cribs: ENE = 21..33 (13), BC = 63..73 (11)
    ene_set = set(range(21, 34))
    bc_set = set(range(63, 74))
    crib_set = ene_set | bc_set

    lag_summary = []
    zero_direct_lags = []
    cross_block_lags = []
    for L in range(1, 97):
        within_ene = sum(1 for j in ene_set if (j - L) in ene_set)
        within_bc = sum(1 for j in bc_set if (j - L) in bc_set)
        cross = sum(1 for j in bc_set if (j - L) in ene_set)
        tot = within_ene + within_bc + cross
        if tot == 0:
            zero_direct_lags.append(L)
        if cross > 0:
            cross_block_lags.append({"L": L, "cross_overlaps": cross})
        if L <= 15 or cross > 0:
            lag_summary.append({"L": L, "within_ene": within_ene, "within_bc": within_bc, "cross_ene_to_bc": cross, "total_direct": tot})

    # Re-evaluate saved predictions.jsonl (read-only!) with exact_L11 included in filter
    truth_by_id = {t["trial_id"]: t for t in json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))}
    preds_by_id = {
        json.loads(line)["trial_id"]: json.loads(line)
        for line in (RESULTS_DIR / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    }
    prev_summary = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    thr_05 = prev_summary["decoy_separation_M6_tri24"]["thresholds_M6_tri24"]["fwer_0.05"]

    re_eval = {}
    for cond in ("positive_rk", "decoy_autokey"):
        sub_tids = [tid for tid, tr in truth_by_id.items() if tr["condition"] == cond]
        old_pass = 0
        new_pass = 0
        by_L: dict[int, list[int]] = {}
        for tid in sub_tids:
            tr = truth_by_id[tid]
            p = preds_by_id[tid]
            old_sc = p["best_of_6_tri24_filtered"]["score"]
            old_pass += int(old_sc >= thr_05)
            # Include exact_L11 in filter
            non_decoy = [
                c for c, d in p["per_config"].items()
                if d["periodicity"]["max_period_match_rate"] < 0.999999
                and d["autokey"]["max_autokey_match_rate_L1_10"] < 0.999999
                and not d["autokey"]["exact_match_L11_2pos"]
            ]
            new_sc = max((p["per_config"][c]["s24"]["tri"] for c in non_decoy), default=-10.0)
            new_pass += int(new_sc >= thr_05)
            if cond == "decoy_autokey":
                L = tr["primer_len"]
                by_L.setdefault(L, [0, 0, 0])
                by_L[L][0] += 1
                by_L[L][1] += int(old_sc >= thr_05)
                by_L[L][2] += int(new_sc >= thr_05)
        re_eval[cond] = {
            "total": len(sub_tids),
            "old_filter_pass_fwer05": f"{old_pass}/{len(sub_tids)}",
            "new_filter_with_L11_pass_fwer05": f"{new_pass}/{len(sub_tids)}",
            "by_primer_len": {f"L={k}": {"n": v[0], "old_pass": v[1], "new_with_L11_pass": v[2]} for k, v in sorted(by_L.items())} if by_L else None,
        }

    return {
        "root_cause_L11_bug": (
            "In audit/run_benchmark.py, blind_autokey_diagnostic gated the L=1..12 loop on `if total >= 3:`, "
            "excluding L=11 (2 exact overlaps: K[32]==P[21], K[33]==P[22]) and L=12 (1 overlap: K[33]==P[21]). "
            "Although `exact_match_L11_2pos` was computed and saved in predictions.jsonl, it was omitted from "
            "`non_decoy_cfgs` when computing `best_of_6_tri24_filtered`."
        ),
        "reeval_from_saved_predictions_jsonl": re_eval,
        "lag_geometry_summary": {
            "within_crib_overlaps_L1_12": "L=1..10 have 4..22 overlaps; L=11 has 2 (pos 21->32, 22->33); L=12 has 1 (pos 21->33).",
            "zero_direct_overlap_band_short": [L for L in zero_direct_lags if L < 30],
            "cross_block_overlap_band_L30_52": {"min_L": 30, "max_L": 52, "peak_overlaps": 11, "peak_lags": [40, 41, 42]},
            "zero_direct_overlap_band_long": f"L >= 53 ({sum(L >= 53 for L in zero_direct_lags)} lags)",
        },
        "lag_table_sample": lag_summary,
    }


def main() -> None:
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_score_files_preserved": True,
        "correction_1_hidden73_entropy": compute_internal_markov_entropies(),
        "correction_1_exact_oracle_single_obs": exact_oracle_single_obs_vs_expected(),
        "correction_2_rigorous_M142170_tails": compute_rigorous_tail_bounds(),
        "correction_3_L11_and_lag_geometry": diagnose_l11_and_lag_geometry(),
    }
    out_path = RESULTS_DIR / "audit_revisions.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")

    print("\n=== C1: Internal Markov Entropy vs LOAO Cross-Entropy ===")
    for row in payload["correction_1_hidden73_entropy"]["models"]:
        print(f"  order-{row['order_k']}: H_int={row['internal_stationary_entropy_H_int_bits']} vs LOAO={row['heldout_LOAO_cross_entropy_bits']} (diff={row['cross_entropy_minus_internal_bits']})")
    print("=== C1b: Exact Z_4^8 Oracle Single-Obs vs Expected ===")
    for r, d in payload["correction_1_exact_oracle_single_obs"].items():
        print(f"  {r}: E[H]={d['expected_posterior_entropy_bits']}  single-obs [min={d['single_obs_H_min_bits']}, med={d['single_obs_H_median_bits']}, max={d['single_obs_H_max_bits']}]  support={d['support_size_all_c']}")
    print("\n=== C2: Rigorous M=142,170 Tail Bounds (Exact Chernoff + Exact IS) ===")
    for seg, d in payload["correction_2_rigorous_M142170_tails"]["segments"].items():
        for a in ("fwer_0.05", "fwer_0.01"):
            x = d[a]
            print(f"  {seg:20s} {a}: old_exp={x['old_exp_extrap_threshold']} ({x['old_exp_extrap_power']}, actual_p={x['old_exp_extrap_actual_p_via_IS']}) | Chernoff={x['exact_chernoff_conservative_threshold']} ({x['exact_chernoff_achievable_power_lb']['hits']}) | ExactIS={x['exact_IS_threshold']} ({x['exact_IS_power']['hits']}, relSE={x['exact_IS_rel_se']})")
    print("\n=== C3: L=11 Filter Re-eval (Saved predictions.jsonl) ===")
    print(json.dumps(payload["correction_3_L11_and_lag_geometry"]["reeval_from_saved_predictions_jsonl"], indent=2))


if __name__ == "__main__":
    main()
