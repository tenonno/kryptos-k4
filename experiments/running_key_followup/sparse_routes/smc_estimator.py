#!/usr/bin/env python3
"""Sequential Monte Carlo (SMC) with exact local-neighbor proposals, systematic resampling,
independent repeats, empirical MCSE, and min-ESS diagnostics for wide factor graphs.

Properties:
  - Strictly positive proposals (exact local conditional given all already-assigned neighbors)
    -> ZERO possibility of zero-weight particles.
  - Exact unbiased estimator of Z = P(C, P_clamps) via Del Moral Feynman-Kac product.
  - Tracks empirical MCSE across R independent repeats and minimum ESS across all steps.
  - Explicitly flags any setting with MCSE > mcse_max or min_ESS < ess_min as
    `numerically_unresolved` rather than drawing conclusions from noisy estimates.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

from datetime import datetime, timezone, timedelta
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from exact_ve import (
    build_two_text_factor_graph,
    exact_ve_log2_z,
)
from experiments.carter_rk_routes.routes import build_route_catalog
from markov_marginal import Order1MarkovModel
from rk_core import (
    BC_END,
    BC_PT,
    BC_START,
    ENE_END,
    ENE_PT,
    ENE_START,
    K4_CIPHERTEXT,
    load_split_texts,
    text_to_std,
)
from two_text_dp import IDENTITY_MODELS, SOLVER_DIR, build_recover_tables
from stage1_calibration_and_freeze import sample_cross_author_pairs
from stage3_extensions_and_bounds import encrypt_route_batch

JST = timezone(timedelta(hours=9))
SPARSE_DIR = Path(__file__).resolve().parent
LN2 = math.log(2.0)


def mcs_order(unary: dict[int, np.ndarray], pairwise: dict[tuple[int, int], np.ndarray]) -> list[int]:
    """Maximum-Cardinality Search (MCS) variable order starting from most-constrained unary node."""
    free = sorted(unary.keys())
    if not free:
        return []
    adj: dict[int, set[int]] = {u: set() for u in free}
    for u, v in pairwise.keys():
        adj[u].add(v)
        adj[v].add(u)

    # Start from node with sharpest unary potential (most clamped neighbors absorbed)
    def unary_sharpness(u: int) -> float:
        p = unary[u]
        s = float(p.sum())
        return float(np.max(p) / s) if s > 0 else 0.0

    remaining = set(free)
    assigned_nbr_count = {u: 0 for u in free}
    order: list[int] = []
    while remaining:
        u = max(remaining, key=lambda x: (assigned_nbr_count[x], unary_sharpness(x), -x))
        remaining.remove(u)
        order.append(u)
        for v in adj[u]:
            if v in remaining:
                assigned_nbr_count[v] += 1
    return order


def _smc_single_run(
    const_log2: float,
    unary: dict[int, np.ndarray],
    pairwise: dict[tuple[int, int], np.ndarray],
    order: list[int],
    n_particles: int,
    rng: np.random.Generator,
    ess_frac: float = 0.5,
) -> tuple[float, float]:
    """Run one SMC particle sweep returning (log2_Z_hat, min_ess)."""
    if not order:
        return const_log2, float(n_particles)

    A = len(next(iter(unary.values())))
    m = len(order)
    pos_in_order = {u: idx for idx, u in enumerate(order)}

    # Pre-index backward neighbors for each step s
    back_nbrs: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(m)]
    for (u, v), mat in pairwise.items():
        iu, iv = pos_in_order[u], pos_in_order[v]
        if iu < iv:
            # At step iv, neighbor iu is already assigned; mat[x_u, x_v]
            back_nbrs[iv].append((iu, mat))
        else:
            # At step iu, neighbor iv is already assigned; mat.T[x_v, x_u]
            back_nbrs[iu].append((iv, mat.T))

    # Store only particle values for variables that still have future neighbors?
    # Keeping (n_particles, m) uint8 is only 512 * 86 = 44 KB!
    samples = np.empty((n_particles, m), dtype=np.uint8)
    log_w = np.zeros(n_particles, dtype=np.float64)
    log_z_ln = 0.0
    min_ess = float(n_particles)
    ess_thresh = ess_frac * n_particles
    log_np = math.log(n_particles)

    for s, u in enumerate(order):
        pot = np.broadcast_to(unary[u][None, :], (n_particles, A)).copy()
        for prev_s, mat_prev_to_u in back_nbrs[s]:
            pot *= mat_prev_to_u[samples[:, prev_s]]

        z_local = pot.sum(axis=1)  # strictly positive
        log_w += np.log(z_local)

        # Sample x_u from pot / z_local
        cdf = np.cumsum(pot, axis=1)
        u_draw = rng.random(n_particles) * z_local
        # Vectorized searchsorted along axis=1
        chosen = (cdf < u_draw[:, None]).sum(axis=1)
        np.clip(chosen, 0, A - 1, out=chosen)
        samples[:, s] = chosen.astype(np.uint8)

        # Compute ESS
        lw_max = float(np.max(log_w))
        w_unnorm = np.exp(log_w - lw_max)
        w_sum = float(w_unnorm.sum())
        w_norm = w_unnorm / w_sum
        ess = 1.0 / float(np.sum(w_norm * w_norm))
        if ess < min_ess:
            min_ess = ess

        if s == m - 1:
            log_z_ln += lw_max + math.log(w_sum) - log_np
        elif ess < ess_thresh:
            log_z_ln += lw_max + math.log(w_sum) - log_np
            # Systematic resampling
            cdf_p = np.cumsum(w_norm)
            cdf_p[-1] = 1.0
            u0 = rng.random() / n_particles
            positions = u0 + np.arange(n_particles, dtype=np.float64) / n_particles
            ancestors = np.searchsorted(cdf_p, positions)
            samples[:, : s + 1] = samples[ancestors, : s + 1]
            log_w.fill(0.0)

    return const_log2 + log_z_ln / LN2, min_ess


def smc_estimate_log2_z(
    const_log2: float,
    unary: dict[int, np.ndarray],
    pairwise: dict[tuple[int, int], np.ndarray],
    n_particles: int = 512,
    n_repeats: int = 4,
    seed: int = 20261207,
    mcse_max_bits: float = 1.5,
    ess_min_req: float = 25.0,
) -> dict[str, Any]:
    """Run R independent SMC repeats returning log2_Z, empirical MCSE, min_ESS, and resolved flag."""
    order = mcs_order(unary, pairwise)
    rng = np.random.default_rng(seed)
    ests = np.empty(n_repeats, dtype=np.float64)
    min_esses = np.empty(n_repeats, dtype=np.float64)

    for r in range(n_repeats):
        z_r, e_r = _smc_single_run(const_log2, unary, pairwise, order, n_particles, rng)
        ests[r] = z_r
        min_esses[r] = e_r

    # Unbiased Z-space average in log2: log2(mean(2^ests))
    e_max = float(np.max(ests))
    log2_unbiased = e_max + math.log2(float(np.mean(np.exp2(ests - e_max))))
    mean_log2 = float(np.mean(ests))
    mcse = float(np.std(ests, ddof=1) / math.sqrt(n_repeats)) if n_repeats > 1 else 0.0
    min_ess = float(np.min(min_esses))
    resolved = (mcse <= mcse_max_bits) and (min_ess >= ess_min_req)
    return {
        "log2_z_unbiased": round(log2_unbiased, 5),
        "log2_z_mean": round(mean_log2, 5),
        "mcse_bits": round(mcse, 5),
        "min_ess": round(min_ess, 2),
        "resolved": bool(resolved),
        "repeats": [round(float(x), 4) for x in ests],
    }


def validate_smc() -> None:
    """Validate SMC directly against exact VE on w<=2 routes + test wide routes (w=4..16)."""
    t0 = time.perf_counter()
    manifest_path = SOLVER_DIR / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_texts = load_split_texts(manifest_path, "TRAIN_EN")
    power_books = manifest["splits"]["POWER_EN"]["books"]

    m1 = Order1MarkovModel(alphabet_size=26, alpha1=0.5, lam2=1.0, max_gap=96).fit_texts(train_texts)
    r_tabs = build_recover_tables(26)
    cat = build_route_catalog()
    ttr_maps = [m for m in cat["unique_maps"] if m["order"] == "trans_then_rk"]

    # Load graph complexity widths
    gc = json.loads((SPARSE_DIR / "graph_complexity.json").read_text(encoding="utf-8"))
    width_by_label = {r["label"]: r["bc_clamped"]["induced_width_ub"] for r in gc["routes"]}

    k4_arr = text_to_std(K4_CIPHERTEXT)
    bc_cl = {BC_START + i: int(v) for i, v in enumerate(text_to_std(BC_PT))}
    ene_cl = {ENE_START + i: int(v) for i, v in enumerate(text_to_std(ENE_PT))}
    both_cl = {**bc_cl, **ene_cl}

    # 1. Forced-approximation comparison on ALL 8 exact w<=2 routes (exact VE vs SMC Np=512, R=4)
    w2_maps = [m for m in ttr_maps if width_by_label[m["label"]] <= 2]
    exact_vs_smc: list[dict[str, Any]] = []
    for i, m in enumerate(w2_maps):
        R = r_tabs[("STD", "vig")]
        cb, ub, pb = build_two_text_factor_graph(k4_arr, m["c_pos"], m["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
        z_ex, _ = exact_ve_log2_z(ub, pb, 26, max_width=2)
        ex_bc = cb + z_ex
        smc_bc = smc_estimate_log2_z(cb, ub, pb, n_particles=512, n_repeats=4, seed=1000 + i)
        err = abs(smc_bc["log2_z_unbiased"] - ex_bc)
        exact_vs_smc.append({
            "label": m["label"],
            "exact_log2_p_c_bc": round(ex_bc, 4),
            "smc_log2_p_c_bc": smc_bc["log2_z_unbiased"],
            "abs_err_bits": round(err, 4),
            "mcse_bits": smc_bc["mcse_bits"],
            "min_ess": smc_bc["min_ess"],
            "resolved": smc_bc["resolved"],
        })

    # 2. Check SMC diagnostics across representative wide routes (w=4, 5, 6, 7, 8, 14, 16)
    # on BOTH a synthetic positive (true English PT + Key) and a K4 shuffle null
    pts, keys, _ = sample_cross_author_pairs(power_books, 2, seed=2026120791)
    pt_syn, k_syn = pts[0], keys[0]
    bc_syn = {BC_START + i: int(pt_syn[BC_START + i]) for i in range(11)}
    ene_syn = {ENE_START + i: int(pt_syn[ENE_START + i]) for i in range(13)}
    both_syn = {**bc_syn, **ene_syn}
    rng_sh = np.random.default_rng(2026120792)
    ct_null = rng_sh.permutation(k4_arr)

    seen_w: set[int] = set()
    wide_diag: list[dict[str, Any]] = []
    for i, m in enumerate(sorted(ttr_maps, key=lambda x: width_by_label[x["label"]])):
        w = width_by_label[m["label"]]
        if w <= 2 or w in seen_w:
            continue
        seen_w.add(w)
        R = r_tabs[("KRY", "vig")]
        ct_pos = encrypt_route_batch(
            pt_syn, k_syn[None, :], np.asarray(m["c_pos"], dtype=np.int32), np.asarray(m["k_pos"], dtype=np.int32), "KRY", "vig"
        )[0]
        cp, up, pp = build_two_text_factor_graph(ct_pos, m["c_pos"], m["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_syn)
        sp = smc_estimate_log2_z(cp, up, pp, n_particles=512, n_repeats=4, seed=2000 + i)

        cn, un, pn = build_two_text_factor_graph(ct_null, m["c_pos"], m["k_pos"], m1.pi, m1.T, m1.pi, m1.T, R, bc_cl)
        sn = smc_estimate_log2_z(cn, un, pn, n_particles=512, n_repeats=4, seed=3000 + i)

        wide_diag.append({
            "width_ub": w,
            "label": m["label"],
            "pos_smc": sp,
            "null_smc": sn,
            "pos_minus_null_bits": round(sp["log2_z_unbiased"] - sn["log2_z_unbiased"], 3),
        })

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "timestamp_jst": datetime.now(JST).isoformat(),
        "elapsed_sec": elapsed,
        "exact_w2_vs_smc": exact_vs_smc,
        "wide_width_diagnostics": wide_diag,
    }
    out_path = SPARSE_DIR / "smc_validation.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SMC validation complete in {elapsed} s -> {out_path}")
    print("  Exact w<=2 vs SMC (Np=512, R=4):")
    for r in exact_vs_smc:
        print(f"    {r['label']:48s} exact={r['exact_log2_p_c_bc']:7.2f} smc={r['smc_log2_p_c_bc']:7.2f} "
              f"err={r['abs_err_bits']:.3f} mcse={r['mcse_bits']:.3f} minESS={r['min_ess']:6.1f} res={r['resolved']}")
    print("  Wide routes (w=4..16) synthetic pos vs null:")
    for r in wide_diag:
        print(f"    w<={r['width_ub']:2d} {r['label']:46s} pos={r['pos_smc']['log2_z_unbiased']:7.2f}(mcse={r['pos_smc']['mcse_bits']:.2f},ESS={r['pos_smc']['min_ess']:.0f}) "
              f"null={r['null_smc']['log2_z_unbiased']:7.2f}(mcse={r['null_smc']['mcse_bits']:.2f},ESS={r['null_smc']['min_ess']:.0f}) "
              f"gap={r['pos_minus_null_bits']:+6.2f}b")


if __name__ == "__main__":
    validate_smc()
