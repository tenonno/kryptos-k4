#!/usr/bin/env python3
"""Generic exact Variable Elimination (VE) for two-text pairwise factor graphs.

Handles arbitrary (possibly loopy) factor graphs formed by merging pointwise
(P_p, K_{k_pos[p]}) into a single variable X_p in 0..A-1 at fixed ciphertext C:
  - Plaintext chain: pi_P(X_0) * prod_{p=0}^{N-2} T_P(X_p, X_{p+1})
  - Key chain:       pi_K(K_0) * prod_{k=0}^{N-2} T_K(K_k, K_{k+1})
    where K_k = R(C_{c_pos[q[k]]}, X_{q[k]}), q = invert_perm(k_pos).
    (For `rev` key orientation, k_pos already runs backwards along the source key,
     so K_0..K_{N-1} is automatically in forward source-key reading order!)

Accounts for ALL parameters:
  - Boundary priors pi_P at p=0 and pi_K at source-key index k=0
  - Keyed alphabet labels (STD / KRY) and all 4 signed conventions (vig/beau/var/neg_beau)
  - Actual ciphertext offsets C[c_pos[p]]
  - Exact log-scaling at every elimination step (zero underflow)
  - Splits disconnected components automatically after clamping

Memory-safe guard: refuses to contract any clique with > max_width+1 variables
(default max_width=3 -> max 26^4 = 456,976 float64s = 3.5 MB).
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _sub in ("solver", "gap_model", "two_text"):
    _p = ROOT / "experiments" / "running_key_followup" / _sub
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.carter_rk_routes.routes import invert_perm
from graph_complexity import connected_components, eliminate_order
from two_text_dp import build_recover_tables


class Factor:
    """Log-scaled dense factor over an ordered tuple of variable IDs."""

    __slots__ = ("vars", "table")

    def __init__(self, var_ids: tuple[int, ...], table: np.ndarray) -> None:
        self.vars = var_ids
        self.table = table


def _multiply_factors(factors: list[Factor], alphabet_size: int) -> Factor:
    """Multiply a list of factors into a single dense tensor over their union of vars."""
    all_vars_set: set[int] = set()
    for f in factors:
        all_vars_set.update(f.vars)
    union_vars = tuple(sorted(all_vars_set))
    if not union_vars:
        prod = 1.0
        for f in factors:
            prod *= float(f.table)
        return Factor((), np.array(prod, dtype=np.float64))

    var_to_axis = {v: i for i, v in enumerate(union_vars)}
    shape = (alphabet_size,) * len(union_vars)
    out = np.ones(shape, dtype=np.float64)
    for f in factors:
        if not f.vars:
            out *= float(f.table)
            continue
        # Align axes of f.table to union_vars
        axes = [var_to_axis[v] for v in f.vars]
        # Transpose f.table so its vars are in ascending axis order
        order = np.argsort(axes)
        t = np.transpose(f.table, order) if len(order) > 1 else f.table
        sorted_axes = [axes[i] for i in order]
        bshape = [1] * len(union_vars)
        for ax in sorted_axes:
            bshape[ax] = alphabet_size
        out *= t.reshape(bshape)
    return Factor(union_vars, out)


def build_two_text_factor_graph(
    ct: np.ndarray,
    c_pos: list[int],
    k_pos: list[int],
    pi_p: np.ndarray,
    T_p: np.ndarray,
    pi_k: np.ndarray,
    T_k: np.ndarray,
    R_tab: np.ndarray,
    clamps: dict[int, int] | None = None,
) -> tuple[float, dict[int, np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Build exact pairwise factor graph on free variables after absorbing clamped nodes.

    Returns:
      const_log2: log2 of exact scalar product of all factors whose endpoints are all clamped
      unary:      dict[free_var -> (A,) float64 unary potential]
      pairwise:   dict[(u, v) with u < v -> (A, A) float64 pairwise potential]
    """
    N = len(ct)
    A = len(pi_p)
    cl = clamps or {}
    q = invert_perm(k_pos)  # q[k] = plaintext index carrying source-key index k

    # Ciphertext aligned with plaintext index p: c_at_p[p] = ct[c_pos[p]]
    c_at_p = [int(ct[c_pos[p]]) for p in range(N)]

    const_log2 = 0.0
    unary: dict[int, np.ndarray] = {p: np.ones(A, dtype=np.float64) for p in range(N) if p not in cl}
    pairwise: dict[tuple[int, int], np.ndarray] = {}

    def add_unary(u: int, vec: np.ndarray) -> None:
        nonlocal const_log2
        if u in cl:
            val = float(vec[cl[u]])
            const_log2 += math.log2(val) if val > 0.0 else float("-inf")
        else:
            unary[u] *= vec

    def add_pair(u: int, v: int, mat: np.ndarray) -> None:
        """Add factor mat[x_u, x_v]."""
        nonlocal const_log2
        if u == v:
            add_unary(u, np.diag(mat))
            return
        u_cl = u in cl
        v_cl = v in cl
        if u_cl and v_cl:
            val = float(mat[cl[u], cl[v]])
            const_log2 += math.log2(val) if val > 0.0 else float("-inf")
        elif u_cl:
            unary[v] *= mat[cl[u], :]
        elif v_cl:
            unary[u] *= mat[:, cl[v]]
        else:
            if u < v:
                key = (u, v)
                m = mat
            else:
                key = (v, u)
                m = mat.T
            if key in pairwise:
                pairwise[key] = pairwise[key] * m
            else:
                pairwise[key] = m.copy()

    # 1. Plaintext boundary prior at p=0 and transitions (p, p+1)
    add_unary(0, pi_p)
    for p in range(N - 1):
        add_pair(p, p + 1, T_p)

    # 2. Key boundary prior at source-key index k=0 (node q[0]) and transitions (q[k], q[k+1])
    u0 = q[0]
    add_unary(u0, pi_k[R_tab[c_at_p[u0]]])
    for k in range(N - 1):
        u = q[k]
        v = q[k + 1]
        ku = R_tab[c_at_p[u]]
        kv = R_tab[c_at_p[v]]
        add_pair(u, v, T_k[np.ix_(ku, kv)])

    return const_log2, unary, pairwise


def exact_ve_log2_z(
    unary: dict[int, np.ndarray],
    pairwise: dict[tuple[int, int], np.ndarray],
    alphabet_size: int = 26,
    max_width: int = 3,
    precomputed_orders: list[tuple[list[int], list[int]]] | None = None,
) -> tuple[float, int]:
    """Exact log2 partition function via Variable Elimination across connected components.

    Returns (log2_Z, max_induced_width_encountered).
    """
    free_vars = sorted(unary.keys())
    if not free_vars:
        return 0.0, 0

    if precomputed_orders is None:
        adj: dict[int, set[int]] = {u: set() for u in free_vars}
        for u, v in pairwise.keys():
            adj[u].add(v)
            adj[v].add(u)
        comps = connected_components(adj)
        comp_orders: list[tuple[list[int], list[int]]] = []
        for comp in comps:
            cset = set(comp)
            sub = {u: (adj[u] & cset) for u in comp}
            w_mf, ord_mf = eliminate_order(sub, "min_fill")
            w_md, ord_md = eliminate_order(sub, "min_degree")
            order = ord_mf if w_mf <= w_md else ord_md
            comp_orders.append((comp, order))
    else:
        comp_orders = precomputed_orders

    total_log2 = 0.0
    max_w_seen = 0

    for comp, order in comp_orders:
        cset = set(comp)
        factors: list[Factor] = [Factor((u,), unary[u].copy()) for u in comp]
        for (u, v), mat in pairwise.items():
            if u in cset and v in cset:
                factors.append(Factor((u, v), mat.copy()))

        for elim_v in order:
            bucket: list[Factor] = []
            rest: list[Factor] = []
            for f in factors:
                if elim_v in f.vars:
                    bucket.append(f)
                else:
                    rest.append(f)
            if not bucket:
                continue

            # Check clique width before materializing
            clique_vars: set[int] = set()
            for f in bucket:
                clique_vars.update(f.vars)
            w = len(clique_vars) - 1
            max_w_seen = max(max_w_seen, w)
            if w > max_width:
                raise MemoryError(f"Clique width {w} exceeds max_width={max_width}")

            prod = _multiply_factors(bucket, alphabet_size)
            axis = prod.vars.index(elim_v)
            summed = prod.table.sum(axis=axis)
            new_vars = prod.vars[:axis] + prod.vars[axis + 1 :]

            scale = float(np.max(summed)) if summed.size > 0 else 0.0
            if scale <= 0.0:
                return float("-inf"), max_w_seen
            total_log2 += math.log2(scale)
            summed = summed / scale

            if new_vars:
                rest.append(Factor(new_vars, summed))
            else:
                val = float(summed)
                if val <= 0.0:
                    return float("-inf"), max_w_seen
                total_log2 += math.log2(val)
            factors = rest

        # Any remaining scalar factors
        for f in factors:
            val = float(f.table)
            if val <= 0.0:
                return float("-inf"), max_w_seen
            total_log2 += math.log2(val)

    return total_log2, max_w_seen


def exact_ve_single_marginal(
    unary: dict[int, np.ndarray],
    pairwise: dict[tuple[int, int], np.ndarray],
    query_var: int,
    alphabet_size: int = 26,
    max_width: int = 3,
) -> np.ndarray:
    """Compute exact single-variable marginal P(X_{query_var} = a) by eliminating all OTHER vars."""
    assert query_var in unary, f"query_var {query_var} not in free variables"
    # Restrict to the connected component containing query_var
    adj: dict[int, set[int]] = {u: set() for u in unary.keys()}
    for u, v in pairwise.keys():
        adj[u].add(v)
        adj[v].add(u)
    comp = None
    for c in connected_components(adj):
        if query_var in c:
            comp = c
            break
    assert comp is not None
    cset = set(comp)

    # Eliminate all nodes except query_var using min-fill on comp \ {query_var}
    other = [u for u in comp if u != query_var]
    if not other:
        p = unary[query_var].copy()
        return p / p.sum()

    # Build elimination order keeping query_var last
    sub = {u: (adj[u] & cset) for u in comp}
    # Greedy min-fill over other only
    g = {u: set(nbrs) for u, nbrs in sub.items()}
    order: list[int] = []
    for _ in range(len(other)):
        best_u = None
        best_key = None
        for u in g.keys():
            if u == query_var:
                continue
            nbrs = g[u]
            d = len(nbrs)
            if d <= 1:
                fill = 0
            else:
                nl = list(nbrs)
                fill = sum(1 for i in range(d) for j in range(i + 1, d) if nl[j] not in g[nl[i]])
            key = (fill, d, u)
            if best_key is None or key < best_key:
                best_key = key
                best_u = u
        assert best_u is not None
        nbrs = g.pop(best_u)
        order.append(best_u)
        nl = list(nbrs)
        for v in nl:
            g[v].discard(best_u)
        for i in range(len(nl)):
            for j in range(i + 1, len(nl)):
                g[nl[i]].add(nl[j])
                g[nl[j]].add(nl[i])

    factors: list[Factor] = [Factor((u,), unary[u].copy()) for u in comp]
    for (u, v), mat in pairwise.items():
        if u in cset and v in cset:
            factors.append(Factor((u, v), mat.copy()))

    for elim_v in order:
        bucket = [f for f in factors if elim_v in f.vars]
        rest = [f for f in factors if elim_v not in f.vars]
        if not bucket:
            continue
        clique_vars: set[int] = set()
        for f in bucket:
            clique_vars.update(f.vars)
        if len(clique_vars) - 1 > max_width:
            raise MemoryError(f"Marginal clique width {len(clique_vars)-1} exceeds max_width={max_width}")
        prod = _multiply_factors(bucket, alphabet_size)
        axis = prod.vars.index(elim_v)
        summed = prod.table.sum(axis=axis)
        new_vars = prod.vars[:axis] + prod.vars[axis + 1 :]
        scale = float(np.max(summed))
        if scale > 0.0:
            summed = summed / scale
        if new_vars:
            rest.append(Factor(new_vars, summed))
        factors = rest

    final = _multiply_factors(factors, alphabet_size)
    assert final.vars == (query_var,), f"Expected ({query_var},), got {final.vars}"
    probs = final.table.astype(np.float64)
    return probs / probs.sum()


def score_route_exact_ve(
    ct: np.ndarray,
    c_pos: list[int],
    k_pos: list[int],
    pi_p: np.ndarray,
    T_p: np.ndarray,
    pi_k: np.ndarray,
    T_k: np.ndarray,
    R_tab: np.ndarray,
    bc_clamps: dict[int, int],
    ene_clamps: dict[int, int],
    max_width: int = 3,
    compute_marginals: bool = True,
) -> dict[str, Any]:
    """Exact VE full decomposition for a low-width route (no-crib, BC, joint, ENE marginals)."""
    A = len(pi_p)
    c0, u0, p0 = build_two_text_factor_graph(ct, c_pos, k_pos, pi_p, T_p, pi_k, T_k, R_tab, None)
    z0, w0 = exact_ve_log2_z(u0, p0, A, max_width)
    log2_p_c = c0 + z0

    c_bc, u_bc, p_bc = build_two_text_factor_graph(ct, c_pos, k_pos, pi_p, T_p, pi_k, T_k, R_tab, bc_clamps)
    z_bc, w_bc = exact_ve_log2_z(u_bc, p_bc, A, max_width)
    log2_p_c_bc = c_bc + z_bc

    both_cl = {**bc_clamps, **ene_clamps}
    c_jt, u_jt, p_jt = build_two_text_factor_graph(ct, c_pos, k_pos, pi_p, T_p, pi_k, T_k, R_tab, both_cl)
    z_jt, w_jt = exact_ve_log2_z(u_jt, p_jt, A, max_width)
    log2_p_c_bc_ene = c_jt + z_jt

    out: dict[str, Any] = {
        "log2_p_c": round(log2_p_c, 5),
        "log2_p_c_bc": round(log2_p_c_bc, 5),
        "log2_p_bc_given_c": round(log2_p_c_bc - log2_p_c, 5),
        "log2_p_c_bc_ene": round(log2_p_c_bc_ene, 5),
        "log2_p_ene_given_c_bc": round(log2_p_c_bc_ene - log2_p_c_bc, 5),
        "widths_encountered": {"no_crib": w0, "bc_clamped": w_bc, "joint_clamped": w_jt},
    }

    if compute_marginals:
        ene_positions = sorted(ene_clamps.keys())
        per_pos = []
        ll_sum = 0.0
        hits = 0
        for pos in ene_positions:
            probs = exact_ve_single_marginal(u_bc, p_bc, pos, A, max_width)
            true_p = ene_clamps[pos]
            pred_p = int(np.argmax(probs))
            p_true = float(probs[true_p])
            ll = -math.log2(max(p_true, 1e-300))
            ll_sum += ll
            hit = int(pred_p == true_p)
            hits += hit
            per_pos.append({
                "pos": pos,
                "true_pt": chr(true_p + 65),
                "top1_pt": chr(pred_p + 65),
                "p_true": round(p_true, 6),
                "p_top1": round(float(probs[pred_p]), 6),
                "log_loss_bits": round(ll, 5),
                "hit": bool(hit),
            })
        out["heldout_marginals_ene13"] = {
            "top1_hits": hits,
            "top1_rate": round(hits / len(ene_positions), 5),
            "mean_log_loss_bits": round(ll_sum / len(ene_positions), 5),
            "per_position": per_pos,
        }
    return out
