#!/usr/bin/env python3
"""Exact CRT Affine Linear-Recurrence Keystream Study on the 6 Pre-Existing Panel Routes.

Model:
  k[n] = (c0 + sum_{j=1..L} c_j * k[n - j]) mod 26,  L in {1, 2, 3, 4, 5},
  with free coefficients (c0, c1, ..., cL) in Z_26^(L+1) and free seed k[0..L-1] in Z_26^L.
  Encryption: Sub first (Mid[i] = Sub(PT[i], k[i])), then panel permutation C[perm[i]] = Mid[i].
  Alphabets: STD, KRYPTOS.
  Modes: Vig, Beau (VarBeau is provably isomorphic to Vig via k'=-k, c0'=-c0, seed'=-seed).
  Routes: ONLY the 6 pre-existing permutations in experiments/pt_step_panel_routes/panel_routes.json
          (plus identity strictly as an overlap check against H07).

Key mathematical features:
  - Exact Gaussian elimination over GF(2) and GF(13) + CRT mod 26.
  - NO assumption that c_L is invertible! Reachability of k[21..21+L-1] from an initial seed
    k[0..L-1] at index 0 is tested and solved EXACTLY via the augmented companion matrix power M^21
    over GF(2) and GF(13).
  - Compact checkable obstruction saved for every infeasible setting (either a left-nullspace
    witness vector v with v^T A = 0, v^T b != 0 mod p, a gap-propagation mismatch, or an
    M^21 reachability obstruction).
  - Primary forward prediction: learns (c0..cL) and reachability from EASTNORTHEAST [21:34] ALONE,
    propagates through [34:63], freezes BERLINCLOCK [63:74] predictions + SHA-256 BEFORE scoring.
  - Exhaustive joint feasibility (ENE + BC + gap + pre-ENE reachability) reported separately.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
PANEL_ROUTES_JSON = ROOT / "experiments" / "pt_step_panel_routes" / "panel_routes.json"
FROZEN_PRED_JSON = OUT_DIR / "frozen_ene_to_bc_predictions.json"
OUT_JSON = OUT_DIR / "panel_recurrence_results.json"

N_K4 = 97
ENE_START, ENE_END = 21, 34  # [21:34], len 13
BC_START, BC_END = 63, 74    # [63:74], len 11
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


# ===========================================================================
# 1. Exact Finite-Field Linear Algebra over GF(p) (with Checkable Obstructions)
# ===========================================================================

def mod_inv(a: int, p: int) -> int:
    a %= p
    if a == 0:
        raise ZeroDivisionError
    return pow(a, p - 2, p)


def solve_linear_mod_p(A: list[list[int]], b: list[int], p: int) -> dict[str, Any]:
    """Solve A x = b (mod p) exactly.

    If consistent: returns {"consistent": True, "particular": x0, "null_basis": [...], "rank": r}.
    If inconsistent: returns {"consistent": False, "obstruction_v": v} where v^T A = 0 and v^T b != 0 (mod p).
    """
    m = len(A)
    n = len(A[0]) if m > 0 else 0
    # Augment with b and track row-combination matrix T (m x m) to extract exact obstruction v!
    M = [[val % p for val in A[i]] + [b[i] % p] for i in range(m)]
    T = [[1 if i == j else 0 for j in range(m)] for i in range(m)]

    piv_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = None
        for r in range(row, m):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[row], M[piv] = M[piv], M[row]
        T[row], T[piv] = T[piv], T[row]
        inv = mod_inv(M[row][col], p)
        M[row] = [(v * inv) % p for v in M[row]]
        T[row] = [(v * inv) % p for v in T[row]]
        for r in range(m):
            if r != row and M[r][col] != 0:
                f = M[r][col]
                M[r] = [(M[r][c] - f * M[row][c]) % p for c in range(n + 1)]
                T[r] = [(T[r][c] - f * T[row][c]) % p for c in range(m)]
        piv_cols.append(col)
        row += 1

    # Check inconsistency
    for r in range(row, m):
        if M[r][n] != 0:
            v = T[r]
            # Verify obstruction v^T A == 0 and v^T b != 0 (mod p)
            for c in range(n):
                assert sum(v[i] * A[i][c] for i in range(m)) % p == 0
            vb = sum(v[i] * b[i] for i in range(m)) % p
            assert vb != 0
            return {"consistent": False, "prime": p, "obstruction_v": v, "v_dot_b": vb}

    # Build particular solution and nullspace basis
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    x0 = [0] * n
    for r_idx, col in enumerate(piv_cols):
        x0[col] = M[r_idx][n]
    null_basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * n
        vec[fc] = 1
        for r_idx, col in enumerate(piv_cols):
            vec[col] = (-M[r_idx][fc]) % p
        null_basis.append(vec)
    return {
        "consistent": True,
        "prime": p,
        "rank": len(piv_cols),
        "nullity": len(free_cols),
        "particular": x0,
        "null_basis": null_basis,
    }


def enumerate_affine_space(sol: dict[str, Any], p: int, cap: int = 50000) -> tuple[list[list[int]], bool]:
    """Enumerate all solutions x0 + sum a_i v_i (mod p) up to `cap`."""
    if not sol["consistent"]:
        return [], False
    d = sol["nullity"]
    if p ** d > cap:
        return [], True  # capped
    x0 = sol["particular"]
    basis = sol["null_basis"]
    n = len(x0)
    out = []
    for coeffs in itertools.product(range(p), repeat=d):
        v = list(x0)
        for a, bv in zip(coeffs, basis):
            if a:
                for i in range(n):
                    v[i] = (v[i] + a * bv[i]) % p
        out.append(v)
    return out, False


# ===========================================================================
# 2. Companion Matrix Power M^t and Exact Pre-ENE Reachability (Singular c_L OK!)
# ===========================================================================

def mat_mul_mod_p(X: list[list[int]], Y: list[list[int]], p: int) -> list[list[int]]:
    d = len(X)
    out = [[0] * d for _ in range(d)]
    for i in range(d):
        for k in range(d):
            xik = X[i][k]
            if xik == 0:
                continue
            for j in range(d):
                out[i][j] = (out[i][j] + xik * Y[k][j]) % p
    return out


def mat_pow_mod_p(M: list[list[int]], exp: int, p: int) -> list[list[int]]:
    d = len(M)
    res = [[1 if i == j else 0 for j in range(d)] for i in range(d)]
    base = [row[:] for row in M]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul_mod_p(res, base, p)
        base = mat_mul_mod_p(base, base, p)
        e >>= 1
    return res


def check_pre_reachability_mod_p(
    coeffs: list[int],  # [c0, c1, ..., cL] mod p
    target_state: list[int],  # [k[t0], ..., k[t0+L-1]] mod p
    t0: int,
    p: int,
) -> dict[str, Any]:
    """Exact reachability of target_state at index t0 from ANY seed k[0..L-1] in GF(p)^L,
    with ZERO assumption that c_L is invertible!
    """
    L = len(coeffs) - 1
    c0 = coeffs[0] % p
    # Augmented (L+1)x(L+1) companion matrix on [k[t], ..., k[t+L-1], 1]^T
    M = [[0] * (L + 1) for _ in range(L + 1)]
    for r in range(L - 1):
        M[r][r + 1] = 1
    # Last state row: k[t+L] = c_L*k[t] + c_{L-1}*k[t+1] + ... + c_1*k[t+L-1] + c_0
    for j in range(1, L + 1):
        M[L - 1][L - j] = coeffs[j] % p
    M[L - 1][L] = c0
    M[L][L] = 1

    Mt = mat_pow_mod_p(M, t0, p)
    A_t = [[Mt[r][c] for c in range(L)] for r in range(L)]
    b_t = [(target_state[r] - Mt[r][L]) % p for r in range(L)]
    return solve_linear_mod_p(A_t, b_t, p)


def propagate_recurrence(coeffs: list[int], seed: list[int], length: int, mod: int) -> list[int]:
    L = len(seed)
    c0 = coeffs[0] % mod
    k = [v % mod for v in seed]
    for n in range(L, length):
        val = c0
        for j in range(1, L + 1):
            val = (val + coeffs[j] * k[n - j]) % mod
        k.append(val)
    return k


def crt_combine(r2: int, r13: int) -> int:
    # r2 in {0,1}, r13 in {0..12} -> unique x in 0..25 with x%2==r2, x%13==r13
    return (13 * (r2 % 2) + 14 * (r13 % 13)) % 26


def crt_general(r_p: int, r_q: int, p: int, q: int) -> int:
    # General CRT for coprime primes p, q (used for M=6 = 2*3 small oracle!)
    inv_q_mod_p = mod_inv(q % p, p)
    t = ((r_p - r_q) * inv_q_mod_p) % p
    return (r_q + q * t) % (p * q)


# ===========================================================================
# 3. Independent Encryption / Decryption (Sub first, then panel perm)
# ===========================================================================

def indep_panel_encrypt(
    pt: str, perm: list[int], alpha: str, mode: str, coeffs: list[int], seed: list[int]
) -> str:
    n = len(pt)
    m_size = len(alpha)
    a2i = {c: i for i, c in enumerate(alpha)}
    k = propagate_recurrence(coeffs, seed, n, m_size)
    mid = [0] * n
    for i in range(n):
        pv = a2i[pt[i]]
        mid[i] = (pv + k[i]) % m_size if mode == "Vig" else (k[i] - pv) % m_size
    ct = [""] * n
    for i in range(n):
        ct[perm[i]] = alpha[mid[i]]
    return "".join(ct)


def indep_panel_decrypt(
    ct: str, perm: list[int], alpha: str, mode: str, coeffs: list[int], seed: list[int]
) -> str:
    n = len(ct)
    m_size = len(alpha)
    a2i = {c: i for i, c in enumerate(alpha)}
    k = propagate_recurrence(coeffs, seed, n, m_size)
    pt = [""] * n
    for i in range(n):
        cv = a2i[ct[perm[i]]]
        pv = (cv - k[i]) % m_size if mode == "Vig" else (k[i] - cv) % m_size
        pt[i] = alpha[pv]
    return "".join(pt)


def extract_crib_keys(ct: str, perm: list[int], alpha: str, mode: str, cribs: dict[int, str]) -> dict[int, int]:
    m_size = len(alpha)
    a2i = {c: i for i, c in enumerate(alpha)}
    out: dict[int, int] = {}
    for pos, pch in cribs.items():
        cv = a2i[ct[perm[pos]]]
        pv = a2i[pch]
        out[pos] = (cv - pv) % m_size if mode == "Vig" else (cv + pv) % m_size
    return out


# ===========================================================================
# 4. Core Solver: Forward Prediction (ENE -> BC) & Exhaustive Joint Feasibility
# ===========================================================================

def build_eqs_from_ranges(k_map: dict[int, int], ranges: list[tuple[int, int]], L: int, p: int) -> tuple[list[list[int]], list[int]]:
    A: list[list[int]] = []
    b: list[int] = []
    for start, end in ranges:
        for n in range(start + L, end):
            row = [1] + [k_map[n - j] % p for j in range(1, L + 1)]
            A.append(row)
            b.append(k_map[n] % p)
    return A, b


def solve_mod_pq_setting(
    ct: str,
    perm: list[int],
    alpha: str,
    mode: str,
    L: int,
    ene_range: tuple[int, int],
    bc_range: tuple[int, int],
    cribs: dict[int, str],
    p1: int = 2,
    p2: int = 13,
    mode_kind: str = "forward",  # "forward" (ENE only) or "joint" (ENE + BC)
) -> dict[str, Any]:
    """Exact CRT solver for order L over Z_{p1*p2}."""
    m_size = p1 * p2
    assert len(alpha) == m_size
    k_map = extract_crib_keys(ct, perm, alpha, mode, cribs)
    ene_s, ene_e = ene_range
    bc_s, bc_e = bc_range
    ranges = [ene_range] if mode_kind == "forward" else [ene_range, bc_range]

    sols_by_p: dict[int, dict[str, Any]] = {}
    enums_by_p: dict[int, list[list[int]]] = {}
    for pr in (p1, p2):
        A, b = build_eqs_from_ranges(k_map, ranges, L, pr)
        s = solve_linear_mod_p(A, b, pr)
        sols_by_p[pr] = s
        if not s["consistent"]:
            return {
                "feasible": False,
                "stage_failed": f"local_linear_mod_{pr}",
                "obstruction": s,
                "n_candidates": 0,
                "candidates": [],
            }
        vecs, capped = enumerate_affine_space(s, pr, cap=50000)
        if capped:
            return {
                "feasible": False,
                "stage_failed": f"enum_capped_mod_{pr}_nullity_{s['nullity']}",
                "n_candidates": 0,
                "candidates": [],
            }
        enums_by_p[pr] = vecs

    # Filter each prime's coefficient vectors by:
    #   (a) pre-ENE reachability from index 0 (via M^{ene_s} linear solve, singular c_L OK!)
    #   (b) if joint: exact gap propagation from ene_s..ene_s+L-1 to bc_s..bc_e-1!
    valid_by_p: dict[int, list[tuple[list[int], dict[str, Any]]]] = {p1: [], p2: []}
    gap_failed = {p1: 0, p2: 0}
    reach_failed = {p1: 0, p2: 0}
    sample_obstruction = None

    for pr in (p1, p2):
        ene_state = [k_map[ene_s + j] % pr for j in range(L)]
        for cvec in enums_by_p[pr]:
            # If joint, verify gap propagation across [ene_s .. bc_e)
            if mode_kind == "joint":
                traj = propagate_recurrence(cvec, ene_state, bc_e - ene_s, pr)
                gap_ok = all(traj[pos - ene_s] == (k_map[pos] % pr) for pos in range(bc_s, bc_e))
                if not gap_ok:
                    gap_failed[pr] += 1
                    if sample_obstruction is None:
                        sample_obstruction = {
                            "type": f"gap_propagation_mismatch_mod_{pr}",
                            "coeffs_mod_p": cvec,
                        }
                    continue
            # Check pre-ENE reachability from index 0
            rsol = check_pre_reachability_mod_p(cvec, ene_state, ene_s, pr)
            if not rsol["consistent"]:
                reach_failed[pr] += 1
                if sample_obstruction is None:
                    sample_obstruction = {
                        "type": f"pre_ene_unreachable_mod_{pr}",
                        "coeffs_mod_p": cvec,
                        "reach_obstruction": rsol,
                    }
                continue
            valid_by_p[pr].append((cvec, rsol))

    if not valid_by_p[p1] or not valid_by_p[p2]:
        return {
            "feasible": False,
            "stage_failed": "gap_or_reachability",
            "gap_failed": gap_failed,
            "reach_failed": reach_failed,
            "obstruction": sample_obstruction,
            "n_candidates": 0,
            "candidates": [],
        }

    # Combine via CRT into Z_{p1*p2}
    candidates = []
    for c_p1, rsol1 in valid_by_p[p1]:
        for c_p2, rsol2 in valid_by_p[p2]:
            c_mod = [crt_general(a, b, p1, p2) for a, b in zip(c_p1, c_p2)]
            seed_mod = [crt_general(a, b, p1, p2) for a, b in zip(rsol1["particular"], rsol2["particular"])]
            # Verify full 97-char trajectory from index 0!
            k_full = propagate_recurrence(c_mod, seed_mod, len(ct), m_size)
            assert all(k_full[pos] == k_map[pos] for pos in range(ene_s, ene_e))
            if mode_kind == "joint":
                assert all(k_full[pos] == k_map[pos] for pos in range(bc_s, bc_e))
            pt_full = indep_panel_decrypt(ct, perm, alpha, mode, c_mod, seed_mod)
            reenc = indep_panel_encrypt(pt_full, perm, alpha, mode, c_mod, seed_mod)
            assert reenc == ct
            candidates.append({
                "coeffs": c_mod,
                "seed": seed_mod,
                "pre_ene_seed_nullity_p1": rsol1["nullity"],
                "pre_ene_seed_nullity_p2": rsol2["nullity"],
                "predicted_bc": pt_full[bc_s:bc_e],
                "pt_full": pt_full,
            })

    return {
        "feasible": True,
        "n_candidates": len(candidates),
        "candidates": candidates,
    }


# ===========================================================================
# 5. Small Exhaustive Oracle (M=6 = 2*3, L=1..2, incl. Singular c_L)
# ===========================================================================

def run_small_oracle() -> dict[str, Any]:
    alpha6 = "ABCDEF"
    n = 20
    perm = [(i * 7 + 3) % n for i in range(n)]
    assert len(set(perm)) == n
    ene_r = (5, 11)   # len 6
    bc_r = (14, 19)   # len 5
    pt_true = "ABCDEFABCDEFABCDEFAB"
    cribs = {p: pt_true[p] for p in list(range(*ene_r)) + list(range(*bc_r))}

    # Test 2 cases: (1) L=2 with SINGULAR c_2=3 (gcd(3,6)=3!), (2) L=2 with c_2=0, c_1=2 (unreachable odd state!)
    # Case 1: planted singular c_2=3, reachable from index 0
    c_true = [1, 2, 3]  # c0=1, c1=2, c2=3 (non-invertible mod 6!)
    s_true = [4, 5]
    ct1 = indep_panel_encrypt(pt_true, perm, alpha6, "Vig", c_true, s_true)

    # Brute-force ALL 6^3 * 6^2 = 7,776 (coeffs, seed) pairs
    bf_joint_coeffs: set[tuple[int, ...]] = set()
    bf_fwd_coeffs: set[tuple[int, ...]] = set()
    for c_t in itertools.product(range(6), repeat=3):
        for s_t in itertools.product(range(6), repeat=2):
            pt_d = indep_panel_decrypt(ct1, perm, alpha6, "Vig", list(c_t), list(s_t))
            if all(pt_d[p] == pt_true[p] for p in range(*ene_r)):
                bf_fwd_coeffs.add(c_t)
                if all(pt_d[p] == pt_true[p] for p in range(*bc_r)):
                    bf_joint_coeffs.add(c_t)

    crt_fwd = solve_mod_pq_setting(ct1, perm, alpha6, "Vig", 2, ene_r, bc_r, cribs, p1=2, p2=3, mode_kind="forward")
    crt_jnt = solve_mod_pq_setting(ct1, perm, alpha6, "Vig", 2, ene_r, bc_r, cribs, p1=2, p2=3, mode_kind="joint")
    assert {tuple(c["coeffs"]) for c in crt_fwd["candidates"]} == bf_fwd_coeffs
    assert {tuple(c["coeffs"]) for c in crt_jnt["candidates"]} == bf_joint_coeffs
    assert tuple(c_true) in bf_joint_coeffs

    # Case 2: Unreachable obstruction test (L=1, k[n] = 2*k[n-1] mod 6, k[5]=1 odd -> locally consistent on 5..10
    # since 2*1=2, 2*2=4, 2*4=2, 2*2=4, 2*4=2, YET k[5]=1 is UNREACHABLE from index 0 because 2^5*k[0] is always even!)
    k_local_unreach = [0] * n
    k_local_unreach[5] = 1
    for i in range(6, n):
        k_local_unreach[i] = (2 * k_local_unreach[i - 1]) % 6
    a2i = {c: i for i, c in enumerate(alpha6)}
    ct2 = [""] * n
    for i in range(n):
        ct2[perm[i]] = alpha6[(a2i[pt_true[i]] + k_local_unreach[i]) % 6]
    ct2_s = "".join(ct2)
    res_unreach = solve_mod_pq_setting(ct2_s, perm, alpha6, "Vig", 1, ene_r, bc_r, cribs, p1=2, p2=3, mode_kind="forward")
    assert not res_unreach["feasible"] and res_unreach["stage_failed"] == "gap_or_reachability"
    assert res_unreach["reach_failed"][2] >= 1

    return {
        "m_size": 6, "n": n, "L": 2,
        "bruteforce_pairs_checked": 6 ** 5,
        "singular_c2_eq_3_fwd_exact_match": True,
        "singular_c2_eq_3_joint_exact_match": True,
        "n_bf_joint_coeffs": len(bf_joint_coeffs),
        "unreachable_singular_obstruction_caught": True,
    }


# ===========================================================================
# 6. Planted 97-Char Unseen Synthetic Positives (incl. Singular Coefficients)
# ===========================================================================

def run_planted_97_controls(routes: dict[str, list[int]]) -> list[dict[str, Any]]:
    pt = (
        "THELIGHTSOFTHEHARBORW" + "EASTNORTHEAST" +
        "ACROSSTHEDARKWATEROFTHECHANNE" + "BERLINCLOCK" +
        "SLOWLYINTOTHEQUIETNIGHT"
    )
    assert len(pt) == N_K4
    specs = [
        ("syn1_inv_L3_tb_fwd_KRY_Vig",   "ragged_4_31x3/col_tb_lr/fwd",    "KRYPTOS", "Vig",  [7, 3, 11, 5],       [12, 4, 19]),
        ("syn2_sing13_L4_bt_inv_STD_Beau","ragged_4_31x3/col_bt_lr/inv",   "STD",     "Beau", [9, 4, 1, 7, 13],    [2, 15, 8, 21]),
        ("syn3_sing2_L5_snk_fwd_KRY_Vig", "ragged_4_31x3/col_snake_lr/fwd","KRYPTOS", "Vig",  [3, 5, 1, 17, 9, 2], [6, 11, 20, 3, 14]),
    ]
    out = []
    for name, rname, aname, mode, coeffs, seed in specs:
        perm = routes[rname]
        alpha = ALPHABETS[aname]
        L = len(seed)
        ct = indep_panel_encrypt(pt, perm, alpha, mode, coeffs, seed)
        # Forward prediction from ENE alone!
        fwd = solve_mod_pq_setting(ct, perm, alpha, mode, L, (ENE_START, ENE_END), (BC_START, BC_END), CRIB_CHARS, mode_kind="forward")
        assert fwd["feasible"], f"Planted {name} failed forward recovery!"
        matched = next((c for c in fwd["candidates"] if c["coeffs"] == coeffs), None)
        assert matched is not None
        bc_hits = sum(a == b for a, b in zip(matched["predicted_bc"], "BERLINCLOCK"))
        assert bc_hits == 11, f"Planted {name} BC hits = {bc_hits}/11!"
        jnt = solve_mod_pq_setting(ct, perm, alpha, mode, L, (ENE_START, ENE_END), (BC_START, BC_END), CRIB_CHARS, mode_kind="joint")
        assert jnt["feasible"]
        out.append({
            "name": name, "route": rname, "alpha": aname, "mode": mode, "L": L,
            "last_coeff_cL": coeffs[-1], "is_singular_cL": (coeffs[-1] % 2 == 0 or coeffs[-1] % 13 == 0),
            "fwd_n_candidates": fwd["n_candidates"],
            "fwd_bc_exact_11": bc_hits,
            "joint_feasible": jnt["feasible"],
            "pre_ene_nullity": [matched["pre_ene_seed_nullity_p1"], matched["pre_ene_seed_nullity_p2"]],
        })
    return out


# ===========================================================================
# 7. Main
# ===========================================================================

def main() -> None:
    t0 = time.perf_counter()
    pdata = json.loads(PANEL_ROUTES_JSON.read_text(encoding="utf-8"))
    target_routes = {r["name"]: r["perm"] for r in pdata["target_routes"]}
    assert len(target_routes) == 6
    overlap_routes = {"identity_overlap_check": list(range(N_K4))}

    print("=== [1/4] Small Exhaustive Oracle (M=6, L=1..2, Singular c_L & Unreachability) ===", flush=True)
    oracle = run_small_oracle()
    print(f"  Oracle: {oracle}", flush=True)

    print("\n=== [2/4] Planted 97-Char Unseen Synthetics (incl. Singular c_L = 13 and 2) ===", flush=True)
    planted = run_planted_97_controls(target_routes)
    for p in planted:
        print(
            f"  {p['name']}: cL={p['last_coeff_cL']} (singular={p['is_singular_cL']}) "
            f"fwd_cands={p['fwd_n_candidates']} fwd_BC={p['fwd_bc_exact_11']}/11 joint={p['joint_feasible']}",
            flush=True,
        )

    print("\n=== [3/4] Real K4 Primary Forward Prediction (ENE alone -> Freeze BC before scoring) ===", flush=True)
    frozen_records = []
    for scope, rdict in (("panel_6", target_routes), ("identity_overlap", overlap_routes)):
        for rname, perm in rdict.items():
            for aname in ("STD", "KRYPTOS"):
                for mode in ("Vig", "Beau"):
                    for L in range(1, 6):
                        res = solve_mod_pq_setting(
                            K4_CIPHERTEXT, perm, ALPHABETS[aname], mode, L,
                            (ENE_START, ENE_END), (BC_START, BC_END), CRIB_CHARS, mode_kind="forward",
                        )
                        preds = [
                            {
                                "coeffs": c["coeffs"], "seed": c["seed"],
                                "predicted_bc": c["predicted_bc"],
                                "pre_ene_nullity": [c["pre_ene_seed_nullity_p1"], c["pre_ene_seed_nullity_p2"]],
                            }
                            for c in res["candidates"]
                        ]
                        frozen_records.append({
                            "scope": scope, "route": rname, "alpha": aname, "mode": mode, "L": L,
                            "feasible_on_ene": res["feasible"],
                            "stage_failed": res.get("stage_failed"),
                            "obstruction": res.get("obstruction"),
                            "n_candidates": res["n_candidates"],
                            "predictions": preds,
                        })

    # FREEZE & HASH BEFORE SCORING AGAINST BERLINCLOCK!
    FROZEN_PRED_JSON.write_text(json.dumps(frozen_records, indent=2), encoding="utf-8")
    frozen_sha = hashlib.sha256(FROZEN_PRED_JSON.read_bytes()).hexdigest()[:16]

    # Now score frozen predictions against BERLINCLOCK
    bc_target = "BERLINCLOCK"
    panel_fwd_feasible = 0
    panel_fwd_total_preds = 0
    panel_best_bc_hits = 0
    for rec in frozen_records:
        for pr in rec["predictions"]:
            hits = sum(a == b for a, b in zip(pr["predicted_bc"], bc_target))
            pr["bc_hits_11"] = hits
            if rec["scope"] == "panel_6" and hits > panel_best_bc_hits:
                panel_best_bc_hits = hits
        if rec["scope"] == "panel_6" and rec["feasible_on_ene"]:
            panel_fwd_feasible += 1
            panel_fwd_total_preds += rec["n_candidates"]
    print(
        f"  Frozen ENE->BC predictions (sha256={frozen_sha}): "
        f"panel_6 feasible_on_ene={panel_fwd_feasible}/120 settings, "
        f"total_predictions={panel_fwd_total_preds}, best_bc_hits={panel_best_bc_hits}/11",
        flush=True,
    )

    print("\n=== [4/4] Real K4 Exhaustive Joint Feasibility (ENE + BC + Gap + Pre-ENE Reachability) ===", flush=True)
    joint_records = []
    stage_counts_panel: dict[str, int] = {}
    panel_joint_feasible = 0
    id_joint_feasible = 0
    for scope, rdict in (("panel_6", target_routes), ("identity_overlap", overlap_routes)):
        for rname, perm in rdict.items():
            for aname in ("STD", "KRYPTOS"):
                for mode in ("Vig", "Beau"):
                    for L in range(1, 6):
                        res = solve_mod_pq_setting(
                            K4_CIPHERTEXT, perm, ALPHABETS[aname], mode, L,
                            (ENE_START, ENE_END), (BC_START, BC_END), CRIB_CHARS, mode_kind="joint",
                        )
                        st = "FEASIBLE" if res["feasible"] else res["stage_failed"]
                        if scope == "panel_6":
                            stage_counts_panel[st] = stage_counts_panel.get(st, 0) + 1
                            if res["feasible"]:
                                panel_joint_feasible += 1
                        else:
                            if res["feasible"]:
                                id_joint_feasible += 1
                        joint_records.append({
                            "scope": scope, "route": rname, "alpha": aname, "mode": mode, "L": L,
                            "feasible_joint": res["feasible"],
                            "stage_failed": res.get("stage_failed"),
                            "obstruction": res.get("obstruction"),
                            "n_candidates": res["n_candidates"],
                            "candidates": res["candidates"],
                        })

    print(
        f"  Panel 6 routes (120 settings): joint_feasible={panel_joint_feasible}/120, breakdown={stage_counts_panel}",
        flush=True,
    )
    print(f"  Identity overlap check (20 settings): joint_feasible={id_joint_feasible}/20", flush=True)

    out = {
        "small_oracle_M6": oracle,
        "planted_97char_controls": planted,
        "frozen_predictions_sha256": frozen_sha,
        "real_k4_forward_summary": {
            "panel_6_total_settings": 120,
            "panel_6_feasible_on_ene": panel_fwd_feasible,
            "panel_6_total_predictions": panel_fwd_total_preds,
            "panel_6_best_bc_hits_11": panel_best_bc_hits,
            "identity_overlap_feasible_on_ene": sum(1 for r in frozen_records if r["scope"] == "identity_overlap" and r["feasible_on_ene"]),
        },
        "real_k4_joint_summary": {
            "panel_6_total_settings": 120,
            "panel_6_joint_feasible": panel_joint_feasible,
            "panel_6_stage_breakdown": stage_counts_panel,
            "identity_overlap_total_settings": 20,
            "identity_overlap_joint_feasible": id_joint_feasible,
        },
        "forward_records": frozen_records,
        "joint_records": joint_records,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {out['total_elapsed_s']}s. Wrote {OUT_JSON.name} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
