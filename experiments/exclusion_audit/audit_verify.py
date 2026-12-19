#!/usr/bin/env python3
"""Independent verification script for the Stage 1..9 & H68/H70/H72 exclusion audit.

Caps CPU threads to <= 2 and never reruns billion-scale 16-thread searches.
Run from project root:
    python -m experiments.exclusion_audit.audit_verify
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import math
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np

from k4 import K4_CIPHERTEXT, STD_ALPHABET
from k4.k123 import build_k123_payload
from experiments import column_ioc_power as cip

ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# 1. Independent check of experiments/column_ioc_power.py
# ---------------------------------------------------------------------------

def independent_pair_weights_exact(length: int, period: int) -> tuple[float, float, float]:
    """Brute-force independent derivation of (same, shared, disjoint) for unweighted
    mean within-column IoC over unordered pairs (i < j) with (j - i) % period == 0.
    """
    edges: list[tuple[int, int, float]] = []
    for r in range(period):
        cols = list(range(r, length, period))
        m = len(cols)
        if m < 2:
            continue
        w = 2.0 / (period * m * (m - 1))
        for idx_a in range(m):
            for idx_b in range(idx_a + 1, m):
                edges.append((cols[idx_a], cols[idx_b], w))

    total_w = sum(w for _, _, w in edges)
    assert abs(total_w - 1.0) < 1e-12

    same = sum(w * w for _, _, w in edges)
    # Vertex-incident weight sum
    v_sum = [0.0] * length
    for a, b, w in edges:
        v_sum[a] += w
        v_sum[b] += w
    # Every shared-vertex ordered pair (e, f) with e != f shares exactly 1 vertex
    # because simple graph has no parallel edges: sum_v (sum_{e ni v} w_e)^2 = 2*same + shared
    shared = sum(x * x for x in v_sum) - 2.0 * same
    disjoint = 1.0 - same - shared
    return same, shared, disjoint


def independent_null_moments(counts: list[int], length: int, same: float, shared: float) -> tuple[float, float]:
    """Exact analytic mean and variance of unweighted mean column IoC on a uniformly
    shuffled multiset with letter counts `counts`.
    """
    c2 = sum(c * (c - 1) for c in counts)
    c3 = sum(c * (c - 1) * (c - 2) for c in counts)
    c4 = sum(c * (c - 1) * (c - 2) * (c - 3) for c in counts)
    # Ordered 4-tuples (i, j, k, l) with x_i=x_j and x_k=x_l (distinct positions):
    # Either all 4 same letter: sum c(c-1)(c-2)(c-3)
    # Or two distinct letters: sum_{a != b} c_a(c_a-1) c_b(c_b-1) = (sum c(c-1))^2 - sum (c(c-1))^2
    c22 = c4 + c2 * c2 - sum((c * (c - 1)) ** 2 for c in counts)

    q2 = c2 / (length * (length - 1))
    q3 = c3 / (length * (length - 1) * (length - 2))
    q22 = c22 / (length * (length - 1) * (length - 2) * (length - 3))
    var = same * q2 + shared * q3 + (1.0 - same - shared) * q22 - q2 * q2
    return q2, var


def audit_column_ioc_power() -> dict:
    # A. Exact mathematical check against column_ioc_power.design() & z_scores()
    max_same_err = 0.0
    max_shared_err = 0.0
    for L in (96, 97):
        _, _, _, cip_same, cip_shared = cip.design(L)
        for idx, p in enumerate(range(2, 27)):
            s, sh, _ = independent_pair_weights_exact(L, p)
            max_same_err = max(max_same_err, abs(s - float(cip_same[idx])))
            max_shared_err = max(max_shared_err, abs(sh - float(cip_shared[idx])))

    assert max_same_err < 1e-14 and max_shared_err < 1e-14

    # B. Independent Monte Carlo verification on K4_CIPHERTEXT (2,000 shuffles, fresh seed)
    ct_arr = np.array([ord(c) - 65 for c in K4_CIPHERTEXT], dtype=np.int32)
    counts = np.bincount(ct_arr, minlength=26).tolist()

    rng = np.random.default_rng(991234)
    mc_trials = 2000
    shufs = rng.permuted(np.tile(ct_arr, (mc_trials, 1)), axis=1)

    def raw_mean_col_ioc(mat: np.ndarray, p: int) -> np.ndarray:
        L = mat.shape[1]
        out = np.zeros(mat.shape[0], dtype=np.float64)
        for r in range(p):
            col = mat[:, r::p]
            m = col.shape[1]
            if m < 2:
                continue
            eq = np.zeros(mat.shape[0], dtype=np.float64)
            for v in range(26):
                c = np.sum(col == v, axis=1)
                eq += c * (c - 1)
            out += eq / (m * (m - 1))
        return out / p

    mc_mean_z_err = 0.0
    mc_std_z_err = 0.0
    k4_z_by_p = {}
    for p in range(2, 27):
        same, shared, _ = independent_pair_weights_exact(97, p)
        mu, var = independent_null_moments(counts, 97, same, shared)
        sd = math.sqrt(var)
        mc_vals = raw_mean_col_ioc(shufs, p)
        z_mc = (mc_vals - mu) / sd
        mc_mean_z_err = max(mc_mean_z_err, abs(float(z_mc.mean())))
        mc_std_z_err = max(mc_std_z_err, abs(float(z_mc.std()) - 1.0))

        # Check K4 across all 3 trims
        z_trims = []
        for view in (ct_arr, ct_arr[1:], ct_arr[:-1]):
            L = len(view)
            c_v = np.bincount(view, minlength=26).tolist()
            s_v, sh_v, _ = independent_pair_weights_exact(L, p)
            mu_v, var_v = independent_null_moments(c_v, L, s_v, sh_v)
            val_v = float(raw_mean_col_ioc(view[None, :], p)[0])
            z_trims.append((val_v - mu_v) / math.sqrt(var_v))
        k4_z_by_p[p] = max(z_trims)

    peak_p = max(k4_z_by_p, key=k4_z_by_p.get)
    peak_z = k4_z_by_p[peak_p]

    ref = json.loads((ROOT / "experiments" / "column_ioc_power_results.json").read_text(encoding="utf-8"))
    assert abs(peak_z - ref["real_peak_z"]) < 1e-12 and peak_p == ref["real_peak_period"]

    # C. Independent planted power spot-check (500 trials per period on K3)
    k123 = build_k123_payload()
    k3_pt = np.array([ord(c) - 65 for c in k123["k3"]["plaintext"]], dtype=np.int32)
    power_check = {}
    for p in (3, 7, 12, 19, 26):
        n_tr = 500
        starts = rng.integers(0, len(k3_pt) - 96, size=n_tr)
        plain = k3_pt[starts[:, None] + np.arange(97)]
        middle = rng.permuted(plain, axis=1)
        keys = rng.integers(0, 26, size=(n_tr, p))
        ct_syn = (middle + keys[:, np.arange(97) % p]) % 26
        zs = cip.detect(ct_syn)
        power_check[str(p)] = {
            "indep_mc_true_period_ge_1_8": round(float((zs[:, p - 2] >= 1.8).mean()), 3),
            "indep_mc_above_95_cut": round(float((zs.max(axis=1) >= ref["null_95_cut"]).mean()), 3),
            "ref_k3_true_period_ge_1_8": next(
                r["true_period_hits"] / r["trials"] for r in ref["planted"] if r["source"] == "k3" and r["period"] == p
            ),
            "ref_k3_above_95_cut": next(
                r["above_global_cut"] / r["trials"] for r in ref["planted"] if r["source"] == "k3" and r["period"] == p
            ),
        }

    # Check K2/K3 97-char English IoC distribution (for Mode 9 / 18B threshold check)
    ioc_below_055 = 0
    ioc_below_052 = 0
    total_windows = 0
    for name in ("k2", "k3"):
        txt = k123[name]["plaintext"]
        for s in range(len(txt) - 96):
            w = txt[s : s + 97]
            cnt = Counter(w)
            ioc = sum(v * (v - 1) for v in cnt.values()) / (97 * 96)
            total_windows += 1
            if ioc <= 0.055:
                ioc_below_055 += 1
            if ioc <= 0.052:
                ioc_below_052 += 1

    return {
        "analytic_weight_max_err_same": max_same_err,
        "analytic_weight_max_err_shared": max_shared_err,
        "indep_mc_trials": mc_trials,
        "indep_mc_mean_z_max_abs": round(mc_mean_z_err, 4),
        "indep_mc_std_z_max_dev": round(mc_std_z_err, 4),
        "k4_peak_period": peak_p,
        "k4_peak_z": round(peak_z, 6),
        "matches_column_ioc_power_json": True,
        "null_false_positive_rate_at_1_8": round(ref["null_hits"] / ref["null_trials"], 4),
        "null_95_family_cut": round(ref["null_95_cut"], 4),
        "k3_planted_power_check": power_check,
        "english_97_windows_ioc_check": {
            "total_k2_k3_windows": total_windows,
            "ioc_le_0_055": ioc_below_055,
            "ioc_le_0_052": ioc_below_052,
        },
    }


# ---------------------------------------------------------------------------
# 2. Exact Restart/Parameter Coupling Audit (Mode 9, Mode 17, Mode 18B)
# ---------------------------------------------------------------------------

def audit_restart_coupling() -> dict:
    threads = 16

    # --- Mode 9 (english_guided_sa.rs:222-259, 327; main.rs:36 -> restarts_per_thread=240) ---
    w24_counts: Counter[tuple] = Counter()
    col_counts: Counter[tuple] = Counter()
    col_specs_m9 = [
        (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0),
        (7, 8), (8, 9), (9, 10), (10, 11),
    ]
    for tid in range(threads):
        for restart in range(240):
            is_w24 = (restart & 1) == 0
            use_kry = ((restart >> 1) & 1) == 1
            mode = (restart >> 2) % 3
            sub_on_ct = ((restart >> 4) & 1) == 1
            p = 5 + ((restart + tid) % 8)
            invert = ((restart >> 5) & 1) == 1
            if is_w24:
                col_read = ((restart >> 6) & 1) == 0
                lead_extra = ((restart >> 7) & 1) == 1
                use_rots = ((restart >> 3) & 1) == 1
                w24_counts[(use_kry, mode, use_rots, sub_on_ct, invert, col_read, lead_extra, p)] += 1
            else:
                spec = col_specs_m9[(restart + tid) % len(col_specs_m9)]
                col_counts[(spec, use_kry, mode, sub_on_ct, invert, p)] += 1

    all_w24_tuples = [
        (uk, m, ur, soc, inv, cr, le, p)
        for uk in (False, True)
        for m in (0, 1, 2)
        for ur in (False, True)
        for soc in (False, True)
        for inv in (False, True)
        for cr in (False, True)
        for le in (False, True)
        for p in range(5, 13)
    ]
    w24_uncovered = [t for t in all_w24_tuples if w24_counts[t] == 0]

    all_col_m9_tuples = [
        (sp, uk, m, soc, inv, p)
        for sp in col_specs_m9
        for uk in (False, True)
        for m in (0, 1, 2)
        for soc in (False, True)
        for inv in (False, True)
        for p in range(5, 13)
    ]
    col_m9_uncovered = [t for t in all_col_m9_tuples if col_counts[t] == 0]

    # --- Mode 18B (stage9_ultra_deep.rs:250-283; restarts_per_thread=300) ---
    specs_18b = [
        (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0), (17, 0), (18, 0),
        (5, 6), (5, 7), (6, 7), (7, 7), (7, 8), (7, 9), (8, 8), (8, 9), (8, 10), (9, 9), (9, 10), (10, 11),
    ]
    m18b_counts: Counter[tuple] = Counter()
    for tid in range(threads):
        for restart in range(300):
            spec = specs_18b[(restart + tid) % len(specs_18b)]
            use_kry = ((restart >> 1) & 1) == 1
            mode = (restart >> 2) % 3
            sub_on_ct = ((restart >> 4) & 1) == 1
            p = 5 + ((restart + tid * 3) % 8)
            invert = ((restart >> 5) & 1) == 1
            m18b_counts[(spec, use_kry, mode, sub_on_ct, invert, p)] += 1

    all_18b_tuples = [
        (sp, uk, m, soc, inv, p)
        for sp in specs_18b
        for uk in (False, True)
        for m in (0, 1, 2)
        for soc in (False, True)
        for inv in (False, True)
        for p in range(5, 13)
    ]
    m18b_uncovered = [t for t in all_18b_tuples if m18b_counts[t] == 0]

    # --- Mode 17 (stage8_final_frontiers.rs:319, 381-390; restarts_17=160) ---
    # Line 382: is_amsco = (restart & 1) == 0; w = 8 + ((restart + tid) % 8)
    # Line 385-389: use_kry, mode, sub_on_ct, invert, start_sz (for amsco)
    # p = 5 + ((restart + tid * 3) % 8) -- let's check actual coverage of (use_kry, mode, sub_on_ct, invert, start_sz)
    m17_amsco_flags: Counter[tuple] = Counter()
    for restart in range(0, 160, 2):
        use_kry = ((restart >> 1) & 1) == 1
        mode = (restart >> 2) % 3
        sub_on_ct = ((restart >> 4) & 1) == 1
        invert = ((restart >> 5) & 1) == 1
        start_sz = 1 if ((restart >> 6) & 1) == 0 else 2
        m17_amsco_flags[(use_kry, mode, sub_on_ct, invert, start_sz)] += 1

    all_m17_flags = [
        (uk, m, soc, inv, ss)
        for uk in (False, True)
        for m in (0, 1, 2)
        for soc in (False, True)
        for inv in (False, True)
        for ss in (1, 2)
    ]
    m17_uncovered_flags = [f for f in all_m17_flags if m17_amsco_flags[f] == 0]

    return {
        "mode9_w24": {
            "total_restarts": 16 * 120,
            "total_param_tuples": len(all_w24_tuples),
            "covered_tuples": len(all_w24_tuples) - len(w24_uncovered),
            "uncovered_zero_restart_tuples": len(w24_uncovered),
            "example_zero_restart_tuple": {
                "use_kry": w24_uncovered[0][0],
                "mode": w24_uncovered[0][1],
                "use_rots": w24_uncovered[0][2],
                "sub_on_ct": w24_uncovered[0][3],
                "invert": w24_uncovered[0][4],
                "col_read": w24_uncovered[0][5],
                "lead_extra": w24_uncovered[0][6],
                "p": w24_uncovered[0][7],
            },
            "cause": "restart in 0..239 never reaches 240..255, so bits (7,6,5,4)=(1,1,1,1) i.e. (lead_extra=True, col_read=False, invert=True, sub_on_ct=True) gets 0 restarts across all 16 threads",
        },
        "mode9_col": {
            "total_restarts": 16 * 120,
            "total_param_tuples": len(all_col_m9_tuples),
            "covered_tuples": len(all_col_m9_tuples) - len(col_m9_uncovered),
            "uncovered_zero_restart_tuples": len(col_m9_uncovered),
            "max_restarts_on_any_tuple": max(col_counts.values()),
            "example_zero_restart_tuple": {
                "spec": list(col_m9_uncovered[0][0]),
                "use_kry": col_m9_uncovered[0][1],
                "mode": col_m9_uncovered[0][2],
                "sub_on_ct": col_m9_uncovered[0][3],
                "invert": col_m9_uncovered[0][4],
                "p": col_m9_uncovered[0][5],
            },
        },
        "mode18b_ultra_deep": {
            "total_restarts": 16 * 300,
            "total_param_tuples": len(all_18b_tuples),
            "covered_tuples": len(all_18b_tuples) - len(m18b_uncovered),
            "uncovered_zero_restart_tuples": len(m18b_uncovered),
            "max_restarts_on_any_tuple": max(m18b_counts.values()),
            "example_zero_restart_tuple": {
                "spec": list(m18b_uncovered[0][0]),
                "use_kry": m18b_uncovered[0][1],
                "mode": m18b_uncovered[0][2],
                "sub_on_ct": m18b_uncovered[0][3],
                "invert": m18b_uncovered[0][4],
                "p": m18b_uncovered[0][5],
            },
        },
        "mode17_amsco_flag_combinations": {
            "total_flag_combos": len(all_m17_flags),
            "uncovered_zero_restart_flag_combos": len(m17_uncovered_flags),
            "example_uncovered_flag_combo": list(m17_uncovered_flags[0]) if m17_uncovered_flags else None,
        },
    }


# ---------------------------------------------------------------------------
# 3. H72 Theorem-Scope & Counterexample Audit (no 16-thread rerun!)
# ---------------------------------------------------------------------------

def audit_h72_scope() -> dict:
    wl_path = ROOT / "data" / "enable1_4_16.txt"
    words = [line.strip() for line in wl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_words = len(words)
    assert n_words == 169426

    trifid_pairs = n_words * 6 * 95  # tp = 3..97
    # Bifid schedules: p=2 -> 4 modes; p=3..97 -> 6 modes => 4 + 95*6 = 574
    bifid_scheds = 4 + 95 * 6
    assert bifid_scheds == 574
    bifid_pairs = n_words * 6 * bifid_scheds
    grand_total = trifid_pairs + bifid_pairs
    assert grand_total == 680075964

    # Check concrete scope counterexample 1: Trifid '#' symbol frequency on 97-char plaintext
    # With a random 27-symbol cube, how often does Trifid(tp=7) produce >=1 '#' symbol?
    rng = Random(20261207)
    k123 = build_k123_payload()
    pt97 = [ord(c) - 65 for c in k123["k3"]["plaintext"][:97]]
    trials = 1000
    has_hash = 0
    for _ in range(trials):
        cube = list(range(27))
        rng.shuffle(cube)
        inv = [0] * 27
        for i, ch in enumerate(cube):
            inv[ch] = i
        out = []
        for start in range(0, 97, 7):
            m = min(7, 97 - start)
            seq = [0] * (3 * m)
            for i in range(m):
                v = inv[pt97[start + i]]
                seq[i] = v // 9
                seq[m + i] = (v // 3) % 3
                seq[2 * m + i] = v % 3
            for k in range(m):
                out.append(cube[seq[3 * k] * 9 + seq[3 * k + 1] * 3 + seq[3 * k + 2]])
        if 26 in out:
            has_hash += 1

    # Check concrete scope counterexample 2: words missing from enable1_4_16.txt
    word_set = set(words)
    probe_terms = ["KRYPTOS", "PALIMPSEST", "ABSCISSA", "WELTZEITUHR", "ALEXANDERPLATZ", "SANBORN", "SCHEIDT", "BERLINCLOCK", "MENGENLEHREUHR"]
    in_dict = {w: (w in word_set) for w in probe_terms}

    return {
        "wordlist_count": n_words,
        "trifid_tested_exact": trifid_pairs,
        "bifid_scheds_exact": bifid_scheds,
        "bifid_tested_exact": bifid_pairs,
        "grand_total_exact": grand_total,
        "matches_registry_680075964": grand_total == 680075964,
        "trifid_random_cube_produces_hash_fraction": round(has_hash / trials, 4),
        "trifid_hash_trials": trials,
        "probe_words_in_enable1_4_16": in_dict,
    }


def main() -> None:
    res = {
        "column_ioc_power_audit": audit_column_ioc_power(),
        "restart_coupling_audit": audit_restart_coupling(),
        "h72_scope_audit": audit_h72_scope(),
    }
    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "audit_verify_results.json"
    json_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
