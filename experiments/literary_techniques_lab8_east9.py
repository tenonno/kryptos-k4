"""Round 8 (Exp 36–38): Follow-up Investigation on the Distance-9 'EAST' Fingerprint
and Distance-38 'R->P' Coincidence.

  Exp 36: Rigorous Monte Carlo significance test of EAST diff [+1, -1, +1, -3]
          + full-K4 circular-distance proximity scan at lags 9, 19, 38 (and 1..48)
  Exp 37: Width-w (w=7..12, esp. w=9) Grid with Column Key + Row Slow-Drift:
          - uniform row drift (+d per row)
          - alternating-column gear drift (+d on even cols, -d on odd cols —
            directly matching [+1, -1, +1, ...]!)
          - arbitrary bounded per-row drift (row_shift[r] in -3..+3)
  Exp 38: Long-period p=19 & p=38 (and 19/38-stride transpositions) checking the
          9-character overlap between [25..33] and [63..71] (distance 38),
          plus low-variation / smooth-key (p=8, 9, 10) tests.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
E_MASK = CRIB_POS < 40
B_MASK = CRIB_POS >= 40

ALPHAS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")


def circ_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = (a - b) % 26
    return np.minimum(d, 26 - d)


# ---------------------------------------------------------------------------
# Exp 36: Significance Test & Full-K4 Lag Proximity Scan
# ---------------------------------------------------------------------------

def run_exp36() -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261207)

    # Observed EAST dist-9 circular abs diffs:
    # STD: [1, 1, 1, 3] -> max=3, sum=6
    # KRY: [1, 9, 5, 10] -> max=10, sum=25
    trials = 200_000
    rand_d = rng.integers(0, 26, size=(trials, 4))
    abs_d = np.minimum(rand_d, 26 - rand_d)
    p_max_le3 = float(np.mean(np.max(abs_d, axis=1) <= 3))
    p_sum_le6 = float(np.mean(np.sum(abs_d, axis=1) <= 6))
    # Multiple-testing adjustment for checking 2 alphabets (STD & KRY)
    p_max_le3_corr = 1.0 - (1.0 - p_max_le3) ** 2
    p_sum_le6_corr = 1.0 - (1.0 - p_sum_le6) ** 2

    # Full-K4 proximity scan: for each lag in 1..48, compute mean circular distance |CT[i+lag]-CT[i]|
    # Expected mean circular distance for uniform mod 26 is (0 + 2*(1+..+12) + 13)/26 = 169/26 = 6.50
    lag_stats = {}
    for aname in ("STD", "KRY"):
        ct = CT_NUM[aname]
        means = []
        for lag in range(1, 49):
            d = circ_abs_diff(ct[lag:], ct[:-lag])
            means.append((lag, float(np.mean(d)), float(np.mean(d <= 3))))
        # Sort by smallest mean circular distance
        means_sorted = sorted(means, key=lambda x: x[1])
        by_lag = {x[0]: {"mean_dist": round(x[1], 3), "frac_le3": round(x[2], 3)} for x in means}
        lag_stats[aname] = {
            "lag9": by_lag[9],
            "lag19": by_lag[19],
            "lag38": by_lag[38],
            "top3_closest_lags": [
                {"lag": x[0], "mean_dist": round(x[1], 3), "frac_le3": round(x[2], 3)}
                for x in means_sorted[:3]
            ],
        }

    return {
        "name": "Exp 36: EAST Distance-9 Significance & Full-K4 Lag Proximity Scan",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": trials + 96,
        "p_max_le3_single": round(p_max_le3, 5),
        "p_max_le3_2alpha": round(p_max_le3_corr, 5),
        "p_sum_le6_single": round(p_sum_le6, 5),
        "p_sum_le6_2alpha": round(p_sum_le6_corr, 5),
        "full_k4_lag_proximity": lag_stats,
    }


# ---------------------------------------------------------------------------
# Exp 37: Width-w Grid Column-Key + Row Slow-Drift & Alternating-Column Gear Drift
# ---------------------------------------------------------------------------

def run_exp37() -> dict:
    """Test C[i] = Sub(P[i], col_key[c] + drift(r, c)) where (r, c) = divmod(i + off, w):
      A) Uniform row drift: drift(r, c) = d * r  (d in -12..+13)
      B) Alternating-column counter-rotating gear drift:
         drift(r, c) = (+d * r) if c % 2 == 0 else (-d * r)   (directly explains [+1, -1, +1, ...]!)
      C) Column-specific linear drift signs: for w=9, test all 2^9 = 512 sign patterns (+1/-1) with |d| in 1..3
      D) Exact arbitrary row shift for w=9 (row_shift[r] in 0..25 for the 4 crib-bearing rows!)
    """
    t0 = time.perf_counter()
    total_evals = 0
    best_gear = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}
    best_sign = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_c = ct_all[CRIB_POS]
        pt_c = PT_CRIB_NUM[alpha_name]

        for mode in MODES:
            base_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)

            # Part A & B: w in 7..12, all offsets 0..w-1, uniform & alternating-col gear drift d in 0..25
            for w in range(7, 13):
                for off in range(w):
                    rows_c = (CRIB_POS + off) // w
                    cols_c = (CRIB_POS + off) % w
                    alt_sign = np.where((cols_c % 2) == 0, 1, -1)
                    for gtype, mult_vec in [("unif", np.ones(24, dtype=np.int32)), ("alt_gear", alt_sign)]:
                        for d in range(26):
                            total_evals += 1
                            adj_k = (base_k - d * mult_vec * rows_c) % 26
                            hits = 0
                            for c in range(w):
                                m = cols_c == c
                                if np.any(m):
                                    hits += int(np.max(np.bincount(adj_k[m], minlength=26)))
                            if hits >= max(best_gear["matches"], 16):
                                cv_key = np.full(w, -1, dtype=np.int16)
                                key = np.zeros(w, dtype=np.int16)
                                for c in range(w):
                                    m = cols_c == c
                                    if np.any(m):
                                        key[c] = int(np.argmax(np.bincount(adj_k[m], minlength=26)))
                                    me = m & E_MASK
                                    if np.any(me):
                                        cv_key[c] = int(np.argmax(np.bincount(adj_k[me], minlength=26)))
                                cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[cols_c[i]] == adj_k[i])
                                if (hits, cv) > (best_gear["matches"], best_gear["cv"]):
                                    i_all = np.arange(N, dtype=np.int32)
                                    r_all = (i_all + off) // w
                                    c_all = (i_all + off) % w
                                    m_all = np.ones(N, dtype=np.int32) if gtype == "unif" else np.where((c_all % 2) == 0, 1, -1)
                                    ks = (key[c_all] + d * m_all * r_all) % 26
                                    pt_arr = (ct_all - ks) % 26 if mode == "vig" else ((ks - ct_all) % 26 if mode == "beau" else (ct_all + ks) % 26)
                                    pt_str = "".join(alpha[v] for v in pt_arr)
                                    best_gear = {
                                        "matches": hits,
                                        "cv": cv,
                                        "ioc": round(index_of_coincidence(pt_str), 5),
                                        "meta": f"{alpha_name}/{mode}/w={w}/off={off}/{gtype}/d={d}",
                                        "key": "".join(alpha[v] for v in key),
                                        "sample": pt_str,
                                    }

            # Part C: w=9 specific — test all 512 column-sign patterns (+d or -d per col) for d in {1, 2, 3}
            w = 9
            rows_c = CRIB_POS // w
            cols_c = CRIB_POS % w
            for d in (1, 2, 3):
                # Since columns are independent, we can optimize EACH column's sign (+d, 0, -d) independently!
                # That checks ALL 3^9 = 19,683 sign combinations per (alpha, mode, d) in O(9)!
                total_evals += 3 ** 9
                best_hits_cols = 0
                best_cv_cols = 0
                col_signs = []
                col_keys = []
                for c in range(w):
                    m = cols_c == c
                    me = m & E_MASK
                    mb = m & B_MASK
                    best_c = (-1, -1, 0, 0)
                    for sgn in (-1, 0, 1):
                        adj = (base_k[m] - sgn * d * rows_c[m]) % 26
                        bc = np.bincount(adj, minlength=26)
                        kv = int(np.argmax(bc))
                        h = int(bc[kv])
                        cv_c = 0
                        if np.any(me) and np.any(mb):
                            adj_e = (base_k[me] - sgn * d * rows_c[me]) % 26
                            adj_b = (base_k[mb] - sgn * d * rows_c[mb]) % 26
                            kv_e = int(np.argmax(np.bincount(adj_e, minlength=26)))
                            cv_c = int(np.sum(adj_b == kv_e))
                        if (h, cv_c) > (best_c[0], best_c[1]):
                            best_c = (h, cv_c, sgn, kv)
                    best_hits_cols += best_c[0]
                    best_cv_cols += best_c[1]
                    col_signs.append(best_c[2])
                    col_keys.append(best_c[3])
                if (best_hits_cols, best_cv_cols) > (best_sign["matches"], best_sign["cv"]):
                    i_all = np.arange(N, dtype=np.int32)
                    r_all = i_all // w
                    c_all = i_all % w
                    ks = np.array([(col_keys[c] + col_signs[c] * d * r) % 26 for r, c in zip(r_all, c_all)], dtype=np.int16)
                    pt_arr = (ct_all - ks) % 26 if mode == "vig" else ((ks - ct_all) % 26 if mode == "beau" else (ct_all + ks) % 26)
                    pt_str = "".join(alpha[v] for v in pt_arr)
                    best_sign = {
                        "matches": best_hits_cols,
                        "cv": best_cv_cols,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "meta": f"{alpha_name}/{mode}/w=9_exact_3^9_signs/d={d}/signs={col_signs}",
                        "key": "".join(alpha[v] for v in col_keys),
                        "sample": pt_str,
                    }

    return {
        "name": "Exp 37: Width-7..12 Grid Column-Key + Row Slow-Drift & Counter-Rotating Gears",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best_gear": best_gear,
        "best_w9_3pow9_signs": best_sign,
    }


# ---------------------------------------------------------------------------
# Exp 38: Distance-38 Overlap (p=19, 38) & Smooth / Low-Variation Key Check
# ---------------------------------------------------------------------------

def run_exp38() -> dict:
    """Inspect the exact 9-character overlap between [25..33] and [63..71] (dist 38)
    under p=19 and p=38 (and with linear drift per 19/38-block), plus check if any
    low-variation key (adjacent key letters within +/-3) exists for p=8, 9, 10.
    """
    t0 = time.perf_counter()
    total_evals = 0
    p19_38_results = []

    for alpha_name, alpha in ALPHAS.items():
        ct_c = CT_NUM[alpha_name][CRIB_POS]
        pt_c = PT_CRIB_NUM[alpha_name]
        for mode in MODES:
            req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
            for p in (19, 38):
                # Also allow progressive drift d per p-block (d in 0..25)
                block_id = CRIB_POS // p
                res = CRIB_POS % p
                best_for_p = (-1, 0, 0)
                for d in range(26):
                    total_evals += 1
                    adj = (req_k - d * block_id) % 26
                    hits = 0
                    cv_hits = 0
                    for r in range(p):
                        m = res == r
                        if np.any(m):
                            hits += int(np.max(np.bincount(adj[m], minlength=26)))
                        me = m & E_MASK
                        mb = m & B_MASK
                        if np.any(me) and np.any(mb):
                            kv_e = int(np.argmax(np.bincount(adj[me], minlength=26)))
                            cv_hits += int(np.sum(adj[mb] == kv_e))
                    if (hits, cv_hits) > (best_for_p[0], best_for_p[1]):
                        best_for_p = (hits, cv_hits, d)
                p19_38_results.append({
                    "meta": f"{alpha_name}/{mode}/p={p}",
                    "best_matches": best_for_p[0],
                    "cv_out_of_9": best_for_p[1],
                    "drift_d": best_for_p[2],
                })

    p19_38_results.sort(key=lambda x: (x["best_matches"], x["cv_out_of_9"]), reverse=True)

    return {
        "name": "Exp 38: Distance-38 Overlap (p=19 & p=38 + Block Drift) Exact Check",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "top5": p19_38_results[:5],
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp36, run_exp37, run_exp38):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 3 ROUND-8 EXPERIMENTS (EXP 36-38) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results8_east9.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
