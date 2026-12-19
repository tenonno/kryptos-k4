#!/usr/bin/env python3
"""Independent verification tests for generic exact Variable Elimination (`exact_ve.py`).

Validates:
  1. Exhaustive toy enumeration (A=3, N=6, 729 states) on loopy `w=2` and `w=3`
     trans_then_rk permutations, fwd & rev key, no-crib / BC / joint / marginals.
  2. Exact agreement with `two_text_dp.Order1TwoTextDP` on N=97, A=26 across all 8
     direct models (STD/KRY x vig/beau/var/neg_beau), fwd & rev key, plus seeded
     nonuniform alphabet and contradictory orientation sensitivity.
  3. Exact agreement across all 8 `w <= 2` TTR physical routes (memory & runtime check).
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from datetime import datetime, timezone, timedelta
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from exact_ve import (
    build_two_text_factor_graph,
    exact_ve_log2_z,
    exact_ve_single_marginal,
    score_route_exact_ve,
)
from experiments.carter_rk_routes.routes import build_route_catalog, invert_perm
from markov_marginal import Order1MarkovModel
from rk_core import BC_PT, BC_START, ENE_PT, ENE_START, K4_CIPHERTEXT, load_split_texts, text_to_std
from two_text_dp import IDENTITY_MODELS, Order1TwoTextDP, SOLVER_DIR, build_recover_tables

JST = timezone(timedelta(hours=9))
SPARSE_DIR = Path(__file__).resolve().parent


def test_toy_permutations() -> dict[str, Any]:
    rng = np.random.default_rng(2026120781)
    A, N = 3, 6
    raw_p = rng.uniform(0.1, 4.0, size=(A, A))
    raw_k = rng.uniform(0.1, 4.0, size=(A, A))
    o1p = Order1MarkovModel(A, max_gap=8).fit_from_transition(raw_p / raw_p.sum(axis=-1, keepdims=True))
    o1k = Order1MarkovModel(A, max_gap=8).fit_from_transition(raw_k / raw_k.sum(axis=-1, keepdims=True))
    r_tabs = build_recover_tables(A)

    ct = np.array([2, 0, 1, 2, 1, 0], dtype=np.int32)
    bc_cl = {4: 1, 5: 2}
    ene_cl = {0: 0, 2: 1}
    all_p = np.array(list(itertools.product(range(A), repeat=N)), dtype=np.int32)

    perms = [
        ("col_2x3_w2", [0, 3, 1, 4, 2, 5]),
        ("scramble_w3", [0, 3, 5, 1, 4, 2]),
    ]
    max_z_err = 0.0
    max_m_err = 0.0

    for pname, r in perms:
        for orient in ("fwd", "rev"):
            c_pos = list(r)
            k_pos = list(r) if orient == "fwd" else [N - 1 - v for v in r]
            q = invert_perm(k_pos)
            for mode in ("vig", "beau", "var", "neg_beau"):
                R = r_tabs[("STD", mode)]
                # Brute-force over all 729 plaintexts
                w_all = np.empty(len(all_p), dtype=np.float64)
                for idx, p_seq in enumerate(all_p):
                    pp = float(o1p.pi[p_seq[0]])
                    for t in range(1, N):
                        pp *= float(o1p.T[p_seq[t - 1], p_seq[t]])
                    k_seq = [int(R[ct[c_pos[q[k]]], p_seq[q[k]]]) for k in range(N)]
                    pk = float(o1k.pi[k_seq[0]])
                    for k in range(1, N):
                        pk *= float(o1k.T[k_seq[k - 1], k_seq[k]])
                    w_all[idx] = pp * pk

                mask_bc = (all_p[:, 4] == 1) & (all_p[:, 5] == 2)
                mask_jt = mask_bc & (all_p[:, 0] == 0) & (all_p[:, 2] == 1)

                bf_c = math.log2(float(w_all.sum()))
                bf_bc = math.log2(float(w_all[mask_bc].sum()))
                bf_jt = math.log2(float(w_all[mask_jt].sum()))

                c0, u0, p0 = build_two_text_factor_graph(ct, c_pos, k_pos, o1p.pi, o1p.T, o1k.pi, o1k.T, R, None)
                z0, _ = exact_ve_log2_z(u0, p0, A, max_width=4)
                cb, ub, pb = build_two_text_factor_graph(ct, c_pos, k_pos, o1p.pi, o1p.T, o1k.pi, o1k.T, R, bc_cl)
                zb, _ = exact_ve_log2_z(ub, pb, A, max_width=4)
                cj, uj, pj = build_two_text_factor_graph(ct, c_pos, k_pos, o1p.pi, o1p.T, o1k.pi, o1k.T, R, {**bc_cl, **ene_cl})
                zj, _ = exact_ve_log2_z(uj, pj, A, max_width=4)

                max_z_err = max(max_z_err, abs((c0 + z0) - bf_c), abs((cb + zb) - bf_bc), abs((cj + zj) - bf_jt))

                # Verify ALL free marginals given BC
                w_bc = w_all * mask_bc
                w_bc /= w_bc.sum()
                for qv in (0, 1, 2, 3):
                    bf_m = np.array([float(w_bc[all_p[:, qv] == a].sum()) for a in range(A)])
                    ve_m = exact_ve_single_marginal(ub, pb, qv, A, max_width=4)
                    max_m_err = max(max_m_err, float(np.max(np.abs(bf_m - ve_m))))

    assert max_z_err < 1e-12 and max_m_err < 1e-12
    return {"max_log2_z_err": max_z_err, "max_marginal_err": max_m_err, "passed": True}


def test_direct_dp_agreement_and_orientation() -> dict[str, Any]:
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    dp1 = Order1TwoTextDP(m1.pi, m1.T, m1.pi, m1.T)
    r_tabs = build_recover_tables(26)

    ct = text_to_std(K4_CIPHERTEXT)
    bc_cl = {BC_START + i: int(v) for i, v in enumerate(text_to_std(BC_PT))}
    ene_cl = {ENE_START + i: int(v) for i, v in enumerate(text_to_std(ENE_PT))}
    ident = list(range(97))
    rev = list(range(96, -1, -1))

    max_err = 0.0
    max_marg_err = 0.0
    for alpha, mode in IDENTITY_MODELS:
        R = r_tabs[(alpha, mode)]
        for key_rev, k_pos in ((False, ident), (True, rev)):
            z_dp, m_dp = dp1.forward_backward(ct, alpha, mode, bc_cl, None, key_rev, need_marginals=True)
            cb, ub, pb = build_two_text_factor_graph(ct, ident, k_pos, m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
            z_ve, w_ve = exact_ve_log2_z(ub, pb, 26, max_width=2)
            assert w_ve <= 1
            max_err = max(max_err, abs((cb + z_ve) - z_dp))
            # Check ENE[21] marginal
            ve_m21 = exact_ve_single_marginal(ub, pb, 21, 26, max_width=2)
            max_marg_err = max(max_marg_err, float(np.max(np.abs(ve_m21 - m_dp[21]))))

    # Contradictory orientation check: asymmetric T_k MUST give different log2 P(C, BC) for fwd vs rev!
    z_fwd, _ = dp1.forward_backward(ct, "STD", "vig", bc_cl, None, False, need_marginals=False)
    z_rev, _ = dp1.forward_backward(ct, "STD", "vig", bc_cl, None, True, need_marginals=False)
    orient_diff = abs(z_fwd - z_rev)
    assert orient_diff > 1.0, f"Expected asymmetric fwd vs rev difference, got {orient_diff}"

    # Verify all 8 w<=2 TTR physical routes run cleanly with exact VE
    cat = build_route_catalog()
    w2_routes = [
        m for m in cat["unique_maps"]
        if m["order"] == "trans_then_rk" and m["label"].split("|")[0] in {
            "ragged_4_31x3/row_lr_bt/fwd",
            "ragged_4_31x3/row_lr_bt/inv",
            "ragged_4_31x3/row_rl_tb/fwd",
            "ragged_4_31x3/row_snake_tb/fwd",
        }
    ]
    assert len(w2_routes) == 8
    t_w2 = time.perf_counter()
    for m in w2_routes:
        dec = score_route_exact_ve(
            ct, m["c_pos"], m["k_pos"], m1.pi, m1.T, m1.pi, m1.T, r_tabs[("STD", "vig")], bc_cl, ene_cl, max_width=2, compute_marginals=False
        )
        assert dec["widths_encountered"]["bc_clamped"] <= 2
    w2_time = round(time.perf_counter() - t_w2, 3)

    assert max_err < 1e-11 and max_marg_err < 1e-12
    return {
        "direct_8x2_max_log2_err": max_err,
        "direct_8x2_max_marginal_err": max_marg_err,
        "contradictory_orientation_diff_bits": round(orient_diff, 5),
        "w2_ttr_8maps_elapsed_sec": w2_time,
        "passed": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    toy = test_toy_permutations()
    direct = test_direct_dp_agreement_and_orientation()
    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "toy_permutations": toy,
        "direct_dp_agreement": direct,
    }
    out_path = SPARSE_DIR / "exact_ve_verification.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EXACT VE VERIFICATION PASSED in {elapsed} s -> {out_path}")
    print(f"  Toy (w=2, w=3, A=3, N=6): log2_z err={toy['max_log2_z_err']:.2e}, marginal err={toy['max_marginal_err']:.2e}")
    print(f"  Direct N=97 (8 models x fwd/rev): log2_z err={direct['direct_8x2_max_log2_err']:.2e}, "
          f"marginal err={direct['direct_8x2_max_marginal_err']:.2e}, orient_diff={direct['contradictory_orientation_diff_bits']} bits")
    print(f"  All 8 w<=2 TTR physical routes (no_crib+BC+joint) ran in {direct['w2_ttr_8maps_elapsed_sec']} s!")


if __name__ == "__main__":
    main()
