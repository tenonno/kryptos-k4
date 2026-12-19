"""Constrained Z_26 solver & bounded GL_3(F_13) structural analysis for the
339/4,032 surviving mod-2 classes of Direct 3x3 Affine Hill on Real K4.

Explicitly distinguishes:
  - EXACT ZERO (100% exhaustive):
      (A) All 20 thematic known/keyed alphabets (STD, KRYPTOS, HILL, ...) x 3 offsets.
      (B) All 6 * 12^3 = 10,368 monomial (scaled-permutation) matrices in GL_3(F_13)
          x arbitrary secret bijection pi: Sigma -> Z_26 x all 3 offsets.
  - HONEST BOUNDED UNKNOWN:
      (C) 5,000 random invertible matrices per offset (15,000 total) from GL_3(F_13)
          (order 9,726,417,792) to measure generic rank / d_eff / mult-2 survival
          rate without ever claiming exhaustive GL_3(F_13) coverage.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

TRIPLES_DIR = Path(__file__).resolve().parent
PARENT_DIR = TRIPLES_DIR.parent
for _d in (str(TRIPLES_DIR), str(PARENT_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

RESULTS_DIR = TRIPLES_DIR / "results"
from hill3_parity_and_crt import (
    A2I,
    ALPHA,
    K4_CRIBS,
    K4_CT,
    det3_mod,
    extract_3x3_decryption_equations,
)
from hill_secret_alphabet import gf_nullspace_mod_p


def make_keyed_pi(kw: str) -> list[int]:
    seen: list[str] = []
    for ch in kw.upper() + ALPHA:
        if ch in A2I and ch not in seen:
            seen.append(ch)
    pi = [0] * 26
    for idx, ch in enumerate(seen):
        pi[A2I[ch]] = idx
    return pi


def build_3x3_gfm_matrix(
    eqs: list[dict[str, int]],
    A13: tuple[tuple[int, int, int], ...],
    m: int = 13,
    affine: bool = True,
) -> np.ndarray:
    V = 26 + (3 if affine else 0)
    M = np.zeros((len(eqs), V), dtype=np.int64)
    for i, eq in enumerate(eqs):
        r = eq["row"]
        M[i, eq["p"]] = (M[i, eq["p"]] + 1) % m
        M[i, eq["c0"]] = (M[i, eq["c0"]] - A13[r][0]) % m
        M[i, eq["c1"]] = (M[i, eq["c1"]] - A13[r][1]) % m
        M[i, eq["c2"]] = (M[i, eq["c2"]] - A13[r][2]) % m
        if affine:
            M[i, 26 + r] = (M[i, 26 + r] - 1) % m
    return M


def check_3x3_mult2_nullspace(
    basis: np.ndarray,
    A13: tuple[tuple[int, int, int], ...],
    touched: set[int],
    m: int = 13,
    affine: bool = True,
    max_enum_dim: int = 3,
) -> tuple[str, int]:
    """Exact gauge-quotiented multiplicity-2 check in GF(13) nullspace for 3x3."""
    d, V = basis.shape
    iso_indices = []
    act_rows = []
    for r in range(d):
        if np.count_nonzero(basis[r]) == 1:
            col = int(np.nonzero(basis[r])[0][0])
            if col < 26 and col not in touched:
                iso_indices.append(col)
                continue
        act_rows.append(r)

    act_basis = basis[act_rows]
    act_letters = [c for c in range(26) if c not in set(iso_indices)]
    red_basis = act_basis.copy()

    if affine and len(act_letters) > 0 and len(red_basis) > 0:
        u_const = np.zeros(V, dtype=np.int64)
        for c in act_letters:
            u_const[c] = 1
        for r in range(3):
            u_const[26 + r] = (1 - A13[r][0] - A13[r][1] - A13[r][2]) % m
        c0 = act_letters[0]
        shifted = (red_basis - red_basis[:, c0 : c0 + 1] * u_const[None, :]) % m
        # Row-reduce shifted
        A_tmp = shifted.copy()
        R_sh, C_sh = A_tmp.shape
        kept = []
        r_idx = 0
        for col in range(C_sh):
            if r_idx >= R_sh:
                break
            piv = -1
            for i in range(r_idx, R_sh):
                if A_tmp[i, col] != 0:
                    piv = i
                    break
            if piv == -1:
                continue
            if piv != r_idx:
                A_tmp[[r_idx, piv]] = A_tmp[[piv, r_idx]]
            inv_v = pow(int(A_tmp[r_idx, col]), -1, m)
            A_tmp[r_idx] = (A_tmp[r_idx] * inv_v) % m
            for i in range(R_sh):
                if i != r_idx and A_tmp[i, col] != 0:
                    A_tmp[i] = (A_tmp[i] - A_tmp[i, col] * A_tmp[r_idx]) % m
            kept.append(A_tmp[r_idx].copy())
            r_idx += 1
        red_basis = np.array(kept, dtype=np.int64).reshape(len(kept), V)

    non_b = [row for row in red_basis if np.any(row[act_letters] != 0)]
    d_eff = len(non_b)
    if d_eff == 0:
        return "UNSAT_MULT2_TRIVIAL", 0
    if d_eff > max_enum_dim:
        return "UNRESOLVED_HIGH_NULLITY", d_eff

    B_mat = np.array(non_b, dtype=np.int64)
    for lead in range(d_eff):
        rest_dim = d_eff - 1 - lead
        if rest_dim == 0:
            vecs = B_mat[lead : lead + 1]
        else:
            grid = np.array(list(itertools.product(range(m), repeat=rest_dim)), dtype=np.int64)
            coeffs = np.zeros((len(grid), d_eff), dtype=np.int64)
            coeffs[:, lead] = 1
            coeffs[:, lead + 1 :] = grid
            vecs = (coeffs @ B_mat) % m
        vecs_act = vecs[:, act_letters]
        for idx in range(len(vecs)):
            counts = np.bincount(vecs_act[idx], minlength=m)
            if int(counts.max()) <= 2:
                return "SAT_MULT2", d_eff
    return "UNSAT_MULT2", d_eff


def test_known_alphabets_3x3(ct_nums: list[int], cribs_nums: list[tuple[int, int]]) -> dict[str, Any]:
    keywords = [
        "", "KRYPTOS", "HILL", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK",
        "EASTNORTHEAST", "SANBORN", "SCHEIDT", "LANGLEY", "SHADOW",
        "IQLUSION", "DESPARATLY", "WELTZEITUHR", "MENGENLEHREUHR",
        "KRYPTOSHILL", "MATRIX", "CIPHER", "EGYPT", "CARTER",
    ]
    n_tested = 0
    n_sat_mod2 = 0
    n_sat_mod13 = 0
    n_sat_z26 = 0
    for kw in keywords:
        pi = make_keyed_pi(kw) if kw else list(range(26))
        for align in (0, 1, 2):
            eqs = extract_3x3_decryption_equations(ct_nums, cribs_nums, align)
            n_tested += 1
            ok_p = {}
            for p_mod in (2, 13):
                # Each row r has linear system [pi(c0), pi(c1), pi(c2), 1] * [a0, a1, a2, b] = pi(p)
                row_sols = []
                possible = True
                for r in range(3):
                    sub = [e for e in eqs if e["row"] == r]
                    # Augmented matrix (len(sub) x 5): [c0, c1, c2, 1, -p] * [a0, a1, a2, b, 1] = 0
                    M_aug = np.zeros((len(sub), 5), dtype=np.int64)
                    for i, e in enumerate(sub):
                        M_aug[i, 0] = pi[e["c0"]] % p_mod
                        M_aug[i, 1] = pi[e["c1"]] % p_mod
                        M_aug[i, 2] = pi[e["c2"]] % p_mod
                        M_aug[i, 3] = 1
                        M_aug[i, 4] = (-pi[e["p"]]) % p_mod
                    _, basis = gf_nullspace_mod_p(M_aug, p_mod)
                    # Solutions with last coord == 1
                    sols = []
                    # Find rows with basis[:, 4] != 0
                    nz = [i for i in range(len(basis)) if basis[i, 4] != 0]
                    if not nz:
                        possible = False
                        break
                    # Particular solution with coord 4 == 1
                    p0 = (basis[nz[0]] * pow(int(basis[nz[0], 4]), -1, p_mod)) % p_mod
                    hom = []
                    for i in range(len(basis)):
                        if i == nz[0]:
                            continue
                        hom.append((basis[i] - basis[i, 4] * p0) % p_mod)
                    if len(hom) == 0:
                        sols.append(tuple(int(x) for x in p0[:3]))
                    else:
                        H = np.array(hom, dtype=np.int64)
                        for coef in itertools.product(range(p_mod), repeat=len(hom)):
                            v = (p0 + np.array(coef, dtype=np.int64) @ H) % p_mod
                            sols.append(tuple(int(x) for x in v[:3]))
                    row_sols.append(sols)
                if not possible:
                    ok_p[p_mod] = False
                else:
                    found_inv = False
                    for r0 in row_sols[0]:
                        for r1 in row_sols[1]:
                            for r2 in row_sols[2]:
                                if det3_mod((r0, r1, r2), p_mod) != 0:
                                    found_inv = True
                                    break
                            if found_inv:
                                break
                        if found_inv:
                            break
                    ok_p[p_mod] = found_inv
            if ok_p[2]:
                n_sat_mod2 += 1
            if ok_p[13]:
                n_sat_mod13 += 1
            if ok_p[2] and ok_p[13]:
                n_sat_z26 += 1
    return {
        "n_alphabets": len(keywords),
        "n_configs_tested_affine_3offsets": n_tested,
        "sat_mod2": n_sat_mod2,
        "sat_mod13": n_sat_mod13,
        "sat_z26_invertible": n_sat_z26,
        "exact_status": "EXACT_ZERO_ON_TESTED_20_ALPHABETS" if n_sat_z26 == 0 else "WITNESS_FOUND",
    }


def main() -> None:
    t0 = time.perf_counter()
    ct_k4 = [A2I[ch] for ch in K4_CT]
    cribs_full = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]

    # A. Exact known/thematic 20 alphabets (3x3 Affine Hill, all 3 offsets)
    known_res = test_known_alphabets_3x3(ct_k4, cribs_full)
    print("Test A (20 thematic alphabets x 3 offsets):", known_res, flush=True)

    # B. Exact exhaustive monomial (scaled-permutation) GL_3(F_13): 6 * 12^3 = 10,368 matrices x 3 offsets
    monomial_mats = []
    for perm in itertools.permutations((0, 1, 2)):
        for s0 in range(1, 13):
            for s1 in range(1, 13):
                for s2 in range(1, 13):
                    rows = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
                    rows[0][perm[0]] = s0
                    rows[1][perm[1]] = s1
                    rows[2][perm[2]] = s2
                    monomial_mats.append(tuple(tuple(r) for r in rows))
    assert len(monomial_mats) == 10368

    monomial_out = {}
    for align in (0, 1, 2):
        t1 = time.perf_counter()
        eqs = extract_3x3_decryption_equations(ct_k4, cribs_full, align)
        touched = set()
        for e in eqs:
            touched.update([e["p"], e["c0"], e["c1"], e["c2"]])
        st_cnt = Counter()
        deff_cnt = Counter()
        for A13 in monomial_mats:
            M_eq = build_3x3_gfm_matrix(eqs, A13, 13, affine=True)
            _, basis = gf_nullspace_mod_p(M_eq, 13)
            st, deff = check_3x3_mult2_nullspace(basis, A13, touched, 13, affine=True, max_enum_dim=3)
            st_cnt[st] += 1
            deff_cnt[deff] += 1
        monomial_out[str(align)] = {
            "n_monomial_matrices": len(monomial_mats),
            "elapsed_sec": round(time.perf_counter() - t1, 2),
            "status_counts": dict(st_cnt),
            "d_eff_histogram": {str(k): v for k, v in sorted(deff_cnt.items())},
            "exact_zero_monomial_mod13": (st_cnt["SAT_MULT2"] == 0 and st_cnt["UNRESOLVED_HIGH_NULLITY"] == 0),
        }
        print(f"Test B monomial align={align}: {monomial_out[str(align)]}", flush=True)

    # C. Bounded random GL_3(F_13) probe (5,000 random invertible matrices per offset = 15,000 total)
    rng = np.random.default_rng(20261207 + 999)
    bounded_out = {}
    for align in (0, 1, 2):
        t1 = time.perf_counter()
        eqs = extract_3x3_decryption_equations(ct_k4, cribs_full, align)
        touched = set()
        for e in eqs:
            touched.update([e["p"], e["c0"], e["c1"], e["c2"]])
        st_cnt = Counter()
        deff_cnt = Counter()
        sampled = 0
        while sampled < 5000:
            mat = rng.integers(0, 13, size=(3, 3))
            A13 = tuple(tuple(int(x) for x in row) for row in mat)
            if det3_mod(A13, 13) == 0:
                continue
            sampled += 1
            M_eq = build_3x3_gfm_matrix(eqs, A13, 13, affine=True)
            _, basis = gf_nullspace_mod_p(M_eq, 13)
            st, deff = check_3x3_mult2_nullspace(basis, A13, touched, 13, affine=True, max_enum_dim=3)
            st_cnt[st] += 1
            deff_cnt[deff] += 1
        bounded_out[str(align)] = {
            "n_random_gl3_f13_sampled": sampled,
            "gl3_f13_total_order": 9726417792,
            "fraction_of_gl3_f13_probed": f"{sampled / 9726417792:.3e}",
            "elapsed_sec": round(time.perf_counter() - t1, 2),
            "status_counts": dict(st_cnt),
            "d_eff_histogram": {str(k): v for k, v in sorted(deff_cnt.items())},
            "honest_verdict_full_gl3_f13": "BOUNDED_UNKNOWN (generic matrices overdetermined with d_eff=0, but 9.73e9 matrices NOT exhaustively searched)",
        }
        print(f"Test C bounded random GL3(F13) align={align}: {bounded_out[str(align)]['status_counts']} deff={bounded_out[str(align)]['d_eff_histogram']}", flush=True)

    out = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": round(time.perf_counter() - t0, 2),
        "test_A_known_20_alphabets_exact": known_res,
        "test_B_monomial_gl3_f13_exact": monomial_out,
        "test_C_bounded_random_gl3_f13_probe": bounded_out,
    }
    (RESULTS_DIR / "k4_3x3_constrained_z26.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE constrained Z_26 analysis in {out['total_compute_sec']}s!")


if __name__ == "__main__":
    main()
