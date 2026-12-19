"""Inspect K4's tightest long-period survivors (p1, p2 in 2..26, p1+p2=23..24),
verify full 97-char forward re-encryption of a representative, and calibrate the
p1+p2 <= 24 boundary against 999 fixed-composition shuffles (<= 2 cores).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET
from k4.stats import chi_squared_english, index_of_coincidence
from experiments.h70_graph_exact.run_h70_graph_exact import (
    CRIB_POS,
    CRIB_PT_STD,
    STD_IDX,
    build_h70_canonical_configs,
    evaluate_bc_to_ene_root_domain,
    extract_representative_keys,
    solve_bipartite_exact,
)

OUT_DIR = Path(__file__).resolve().parent
BOUNDARY_PAIRS = [(p1, p2) for p1 in range(2, 27) for p2 in range(2, 27) if p1 + p2 <= 24]
_CFGS = []


def _init() -> None:
    global _CFGS
    _CFGS = build_h70_canonical_configs()


def _eval_boundary(ct_vals: list[int], cfgs=None) -> tuple[int, int, int]:
    if cfgs is None:
        cfgs = _CFGS
    entries = [(pos, CRIB_PT_STD[i], ct_vals[pos]) for i, pos in enumerate(CRIB_POS)]
    c23 = 0
    c24 = 0
    min_s = 999
    for cfg in cfgs:
        for p1, p2 in BOUNDARY_PAIRS:
            sol = solve_bipartite_exact(cfg, p1, p2, entries, need_components=False)
            if sol["feasible"]:
                s = p1 + p2
                if s < min_s:
                    min_s = s
                if s <= 23:
                    c23 += 1
                if s <= 24:
                    c24 += 1
    return min_s, c23, c24


def _batch(cts):
    return [_eval_boundary(c) for c in cts]


def main() -> None:
    t0 = time.perf_counter()
    cfgs = build_h70_canonical_configs()
    k4_vals = [STD_IDX[c] for c in K4_CIPHERTEXT]
    k4_entries = [(pos, CRIB_PT_STD[i], k4_vals[pos]) for i, pos in enumerate(CRIB_POS)]

    # 1. Enumerate all K4 survivors with p1 + p2 <= 24
    surv_23 = []
    surv_24 = []
    for cfg in cfgs:
        for p1, p2 in BOUNDARY_PAIRS:
            sol = solve_bipartite_exact(cfg, p1, p2, k4_entries, need_components=True)
            if sol["feasible"]:
                bc_ev = evaluate_bc_to_ene_root_domain(cfg, p1, p2, k4_vals)
                rec = {
                    "cfg": cfg.label,
                    "mult_18": cfg.mult,
                    "p1": p1,
                    "p2": p2,
                    "p_sum": p1 + p2,
                    "total_solutions": sol["total_solutions"],
                    "log26_solutions": round(math.log(sol["total_solutions"], 26), 4),
                    "free_vars": sol["free_vars"],
                    "n_components": sol["n_components"],
                    "cyclomatic_number": sol["cyclomatic_number"],
                    "bc_to_ene": bc_ev,
                }
                if p1 + p2 <= 23:
                    surv_23.append(rec)
                surv_24.append(rec)

    surv_23.sort(key=lambda r: (r["p_sum"], r["log26_solutions"], r["p1"], r["p2"]))
    print(f"K4 survivors with p1+p2 <= 23: {len(surv_23)} canonical ({sum(r['mult_18'] for r in surv_23)} H70-mode)")
    print(f"K4 survivors with p1+p2 <= 24: {len(surv_24)} canonical ({sum(r['mult_18'] for r in surv_24)} H70-mode)")
    for r in surv_23[:10]:
        print(
            f"  {r['cfg']:22s} p=({r['p1']:2d},{r['p2']:2d}) sols={r['total_solutions']} "
            f"(26^{r['log26_solutions']:.2f}) free={r['free_vars']} cyc={r['cyclomatic_number']} "
            f"| BC->ENE sing={r['bc_to_ene']['singleton_hits']}/{r['bc_to_ene']['singleton_denom']} "
            f"dom={r['bc_to_ene']['domain_hits']}/{r['bc_to_ene']['domain_denom']}"
        )

    # 2. Verify full 97-char forward re-encryption of the tightest representative
    rep = surv_23[0]
    cfg_rep = next(c for c in cfgs if c.label == rep["cfg"])
    sol_rep = solve_bipartite_exact(cfg_rep, rep["p1"], rep["p2"], k4_entries, need_components=True)
    rk1, rk2 = extract_representative_keys(sol_rep, rep["p1"], rep["p2"])
    dec_vals = cfg_rep.decrypt(k4_vals, rk1, rk2)
    reenc_vals = cfg_rep.encrypt(dec_vals, rk1, rk2)
    assert reenc_vals == k4_vals
    pt_str = "".join(STD_ALPHABET[v] for v in dec_vals)
    assert all(pt_str[pos] == ch for pos, ch in CRIB_CHARS.items())
    rep_verify = {
        "cfg": rep["cfg"],
        "p1": rep["p1"],
        "p2": rep["p2"],
        "total_solutions": rep["total_solutions"],
        "k1_shifts": rk1,
        "k2_shifts": rk2,
        "plaintext_97": pt_str,
        "crib_matches": 24,
        "forward_reencryption_exact": True,
        "ioc": round(index_of_coincidence(pt_str), 5),
        "chi2_english": round(chi_squared_english(pt_str), 2),
        "bc_to_ene": rep["bc_to_ene"],
    }
    print("\nRepresentative 97-char forward re-encryption verified:")
    print(json.dumps(rep_verify, indent=2))

    # 3. 999 fixed-composition shuffles on the p1+p2 <= 24 boundary (2 cores)
    k4_min, k4_c23, k4_c24 = _eval_boundary(k4_vals, cfgs)
    rng = random.Random(20261207)
    shufs = []
    for _ in range(999):
        s = k4_vals.copy()
        rng.shuffle(s)
        shufs.append(s)
    chunks = [shufs[i : i + 50] for i in range(0, 999, 50)]
    rows = []
    with ProcessPoolExecutor(max_workers=2, initializer=_init) as ex:
        for b in ex.map(_batch, chunks):
            rows.extend(b)

    mins = sorted(r[0] for r in rows)
    c23s = sorted(r[1] for r in rows)
    c24s = sorted(r[2] for r in rows)
    p_min = (1 + sum(1 for v in mins if v <= k4_min)) / 1000.0
    p_c23 = (1 + sum(1 for v in c23s if v >= k4_c23)) / 1000.0
    p_c24 = (1 + sum(1 for v in c24s if v >= k4_c24)) / 1000.0
    null_b = {
        "n_shuffles": 999,
        "k4_min_p_sum": k4_min,
        "ctrl_min_p_sum_median": mins[499],
        "p_min_p_sum_le": round(p_min, 5),
        "k4_count_le_23": k4_c23,
        "ctrl_mean_le_23": round(sum(c23s) / 999, 3),
        "ctrl_p95_le_23": c23s[int(0.95 * 999)],
        "p_count_le_23_ge": round(p_c23, 5),
        "k4_count_le_24": k4_c24,
        "ctrl_mean_le_24": round(sum(c24s) / 999, 3),
        "ctrl_p95_le_24": c24s[int(0.95 * 999)],
        "p_count_le_24_ge": round(p_c24, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    print("\n999-shuffle boundary calibration (p1+p2 <= 24):")
    print(json.dumps(null_b, indent=2))

    out = {
        "k4_survivors_le_23": surv_23,
        "representative_reencryption": rep_verify,
        "boundary_null_999": null_b,
    }
    (OUT_DIR / "long_period_survivors.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
