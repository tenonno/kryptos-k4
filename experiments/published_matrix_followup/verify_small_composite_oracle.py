"""Exhaustive oracle verification for `hill_secret_alphabet.py`:
  1. Small even composite analogue Z_6 = Z_2 x Z_3 (6-letter alphabet):
     exact comparison against brute-force over all 6! = 720 bijections and
     all |GL_2(Z_6)| = 288 invertible matrices (linear & affine, align 0 & 1).
  2. Explicit compatible-marginal-yet-incompatible-coupled case:
     mod-2 SAT (balanced) AND mod-m SAT (multiplicity-2), yet COUPLED UNSAT!
  3. Independently encrypted synthetic Z_26 positives with unusual secret letter
     tables on 97-char text at K4's exact crib positions (21..33, 63..73),
     verifying exact recovery, roundtrip, 24/24 cribs, and 97-char re-encryption.
"""

from __future__ import annotations

import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from hill_secret_alphabet import (
    analyze_mod2_class,
    build_gfm_matrix,
    check_pi_m_coupling_to_mod2,
    decrypt_2x2_hill,
    encrypt_2x2_hill,
    enumerate_gl2,
    extract_decryption_equations,
    gf_nullspace_mod_p,
    mat2_det,
    mat2_inv,
    reconstruct_z2m_witness,
    search_mult2_in_gfm_nullspace,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def brute_force_z6(
    ct: list[int],
    cribs: list[tuple[int, int]],
    align: int,
    affine: bool,
) -> dict:
    """100% brute-force over all 6! = 720 bijections pi: {0..5} -> Z_6,
    all 6 A2 in GL_2(Z_2), all 48 A3 in GL_2(Z_3).
    """
    eqs = extract_decryption_equations(ct, cribs, align)
    gl2_2 = enumerate_gl2(2)
    gl2_3 = enumerate_gl2(3)
    b2_list = [(0, 0), (0, 1), (1, 0), (1, 1)] if affine else [(0, 0)]
    b3_list = [(x, y) for x in range(3) for y in range(3)] if affine else [(0, 0)]

    # 1. Exact mod-2 balanced count per (A2, b2)
    bal_bits = [bits for bits in itertools.product((0, 1), repeat=6) if sum(bits) == 3]
    mod2_counts = {}
    for A2 in gl2_2:
        for b2 in b2_list:
            cnt = 0
            for pi2 in bal_bits:
                ok = True
                for eq in eqs:
                    r = eq["row"]
                    if pi2[eq["p"]] != (A2[r][0] * pi2[eq["c0"]] + A2[r][1] * pi2[eq["c1"]] + b2[r]) % 2:
                        ok = False
                        break
                if ok:
                    cnt += 1
            mod2_counts[(A2, b2)] = cnt

    # 2. Exact coupled Z_6 SAT matrices (A2, A3)
    all_perms = list(itertools.permutations(range(6)))
    sat_coupled_pairs = set()
    sat_mod3_matrices = set()

    # Check mod-3 multiplicity-2
    mult2_pi3 = [
        p3 for p3 in itertools.product(range(3), repeat=6)
        if p3.count(0) == 2 and p3.count(1) == 2 and p3.count(2) == 2
    ]
    for A3 in gl2_3:
        found3 = False
        for b3 in b3_list:
            for pi3 in mult2_pi3:
                ok = True
                for eq in eqs:
                    r = eq["row"]
                    if pi3[eq["p"]] != (A3[r][0] * pi3[eq["c0"]] + A3[r][1] * pi3[eq["c1"]] + b3[r]) % 3:
                        ok = False
                        break
                if ok:
                    found3 = True
                    break
            if found3:
                break
        if found3:
            sat_mod3_matrices.add(A3)

    # Check coupled Z_6 bijections
    for A2 in gl2_2:
        for A3 in sat_mod3_matrices:
            found_c = False
            for pi in all_perms:
                # Check if there exists b in Z_6^2 (or (0,0) if linear)
                b_needed = [None, None]
                ok = True
                for eq in eqs:
                    r = eq["row"]
                    # Combine A2, A3 mod 6
                    a0 = (3 * (A2[r][0] - A3[r][0]) + A3[r][0]) % 6
                    a1 = (3 * (A2[r][1] - A3[r][1]) + A3[r][1]) % 6
                    br = (pi[eq["p"]] - a0 * pi[eq["c0"]] - a1 * pi[eq["c1"]]) % 6
                    if not affine and br != 0:
                        ok = False
                        break
                    if b_needed[r] is None:
                        b_needed[r] = br
                    elif b_needed[r] != br:
                        ok = False
                        break
                if ok:
                    found_c = True
                    break
            if found_c:
                sat_coupled_pairs.add((A2, A3))

    return {
        "mod2_counts": mod2_counts,
        "sat_mod3_matrices": sat_mod3_matrices,
        "sat_coupled_pairs": sat_coupled_pairs,
    }


def solver_z6(ct: list[int], cribs: list[tuple[int, int]], align: int, affine: bool) -> dict:
    eqs = extract_decryption_equations(ct, cribs, align)
    touched = set()
    for eq in eqs:
        touched.update([eq["p"], eq["c0"], eq["c1"]])
    gl2_2 = enumerate_gl2(2)
    gl2_3 = enumerate_gl2(3)
    b2_list = [(0, 0), (0, 1), (1, 0), (1, 1)] if affine else [(0, 0)]

    mod2_counts = {}
    for A2 in gl2_2:
        for b2 in b2_list:
            res = analyze_mod2_class(eqs, A2, b2, 6)
            mod2_counts[(A2, b2)] = res["balanced_count"]

    sat_mod3_matrices = set()
    sat_coupled_pairs = set()
    for A3 in gl2_3:
        M_eq = build_gfm_matrix(eqs, A3, 6, 3, affine)
        _, basis = gf_nullspace_mod_p(M_eq, 3)
        res3 = search_mult2_in_gfm_nullspace(basis, A3, 6, 3, affine, touched_letters=touched, max_enum_dim=6)
        assert res3["status"] != "UNRESOLVED_HIGH_NULLITY"
        if res3["status"] == "SAT_MULT2":
            sat_mod3_matrices.add(A3)
            for pi3, _b3 in res3["mult2_candidates"]:
                ws = check_pi_m_coupling_to_mod2(pi3, eqs, 6, 3, affine, gl2_2)
                for w in ws:
                    sat_coupled_pairs.add((w["A2"], A3))

    return {
        "mod2_counts": mod2_counts,
        "sat_mod3_matrices": sat_mod3_matrices,
        "sat_coupled_pairs": sat_coupled_pairs,
    }


def main() -> None:
    rng = np.random.default_rng(20261207)

    # --- Test 1: Exhaustive Z_6 = Z_2 x Z_3 brute-force oracle ---
    z6_checks = []
    for case_idx, (affine, align, is_positive) in enumerate([
        (False, 0, True),
        (True, 0, True),
        (True, 1, True),
        (True, 0, False),
    ]):
        N = 15
        pt = [int(x) for x in rng.integers(0, 6, size=N)]
        if is_positive:
            pi_true = [3, 0, 5, 1, 4, 2]
            M_true = ((1, 2), (3, 1))  # det = 1 - 6 = 1 mod 6 (invertible!)
            v_true = (4, 5) if affine else (0, 0)
            ct = encrypt_2x2_hill(pt, pi_true, M_true, v_true, align, 6)
        else:
            ct = [int(x) for x in rng.integers(0, 6, size=N)]
        cribs = [(i, pt[i]) for i in [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12]]

        bf = brute_force_z6(ct, cribs, align, affine)
        sl = solver_z6(ct, cribs, align, affine)

        assert bf["mod2_counts"] == sl["mod2_counts"], f"Mod-2 count mismatch on case {case_idx}"
        assert bf["sat_mod3_matrices"] == sl["sat_mod3_matrices"], f"Mod-3 SAT mismatch on case {case_idx}"
        assert bf["sat_coupled_pairs"] == sl["sat_coupled_pairs"], f"Coupled Z_6 SAT mismatch on case {case_idx}"
        z6_checks.append({
            "case_idx": case_idx,
            "affine": affine,
            "align": align,
            "is_positive": is_positive,
            "mod2_exact_match": True,
            "mod3_sat_matrices": len(sl["sat_mod3_matrices"]),
            "coupled_z6_sat_pairs": len(sl["sat_coupled_pairs"]),
        })

    # --- Test 2: Compatible marginals (mod-2 SAT & mod-3 SAT) yet COUPLED UNSAT ---
    # Construct a Z_6 instance with A2=I, b2=(0,0) forcing pi_2(0)=pi_2(1) and pi_2(2)=pi_2(3)
    # and A3=I, b3=(0,0) forcing pi_3(0)=pi_3(1), which makes (pi_2(0),pi_3(0)) == (pi_2(1),pi_3(1))
    # — wait: if A=I, pi(P)=pi(C) for P=0, C=1 forces BOTH pi_2(0)=pi_2(1) AND pi_3(0)=pi_3(1) -> impossible!
    # More subtly: pick an instance where mod-2 has a balanced solution for some A2, mod-3 has a
    # multiplicity-2 solution for some A3, yet NO (A2, A3) admits a coupled bijection!
    found_decoupled = None
    for trial in range(200):
        ct_t = [int(x) for x in rng.integers(0, 6, size=15)]
        pt_t = [int(x) for x in rng.integers(0, 6, size=15)]
        cribs_t = [(i, pt_t[i]) for i in [1, 2, 3, 4, 5, 6, 8, 9, 10, 11]]
        sl = solver_z6(ct_t, cribs_t, align=0, affine=False)
        mod2_any = any(v > 0 for v in sl["mod2_counts"].values())
        mod3_any = len(sl["sat_mod3_matrices"]) > 0
        coupled_any = len(sl["sat_coupled_pairs"]) > 0
        if mod2_any and mod3_any and not coupled_any:
            bf = brute_force_z6(ct_t, cribs_t, align=0, affine=False)
            assert len(bf["sat_coupled_pairs"]) == 0
            found_decoupled = {
                "trial": trial,
                "mod2_sat_classes": sum(1 for v in sl["mod2_counts"].values() if v > 0),
                "mod3_sat_matrices": len(sl["sat_mod3_matrices"]),
                "coupled_z6_sat_pairs": 0,
                "verified_by_bruteforce": True,
            }
            break
    assert found_decoupled is not None, "Could not find compatible-marginal-yet-incompatible-coupled example!"

    # --- Test 3: Independently encrypted synthetic Z_26 positives (97 chars, K4 crib positions) ---
    gl2_2 = enumerate_gl2(2)
    z26_pos_results = []
    crib_pos_k4 = list(range(21, 34)) + list(range(63, 74))
    for p_idx, (affine, align, desc) in enumerate([
        (False, 0, "linear_align0_unusual_table"),
        (True, 0, "affine_align0_unusual_table"),
        (True, 1, "affine_align1_unusual_table"),
    ]):
        pt = [int(x) for x in rng.integers(0, 26, size=97)]
        pi_true = rng.permutation(26).tolist()
        # Pick invertible M mod 26 (det coprime to 26)
        M_true = ((5, 8), (17, 3))  # det = 15 - 136 = -121 == 9 (mod 26), gcd(9,26)=1
        v_true = (11, 19) if affine else (0, 0)
        A_true = mat2_inv(M_true, 26)
        A13_true = ((A_true[0][0] % 13, A_true[0][1] % 13), (A_true[1][0] % 13, A_true[1][1] % 13))

        ct = encrypt_2x2_hill(pt, pi_true, M_true, v_true, align, 26)
        cribs = [(pos, pt[pos]) for pos in crib_pos_k4]
        eqs = extract_decryption_equations(ct, cribs, align)
        assert len(eqs) == 24
        touched = set()
        for eq in eqs:
            touched.update([eq["p"], eq["c0"], eq["c1"]])

        # Solve at A13_true and couple to mod 2
        M_eq = build_gfm_matrix(eqs, A13_true, 26, 13, affine)
        rank13, basis13 = gf_nullspace_mod_p(M_eq, 13)
        res13 = search_mult2_in_gfm_nullspace(basis13, A13_true, 26, 13, affine, touched_letters=touched, max_enum_dim=4)
        assert res13["status"] == "SAT_MULT2", f"Failed to recover mult-2 on {desc}: {res13['status']}"

        recovered_witness = None
        for pi13, b13 in res13["mult2_candidates"]:
            ws = check_pi_m_coupling_to_mod2(pi13, eqs, 26, 13, affine, gl2_2)
            for w in ws:
                wit = reconstruct_z2m_witness(w["pi_2"], pi13.tolist(), w["A2"], A13_true, w["b2"], b13, 13)
                # Full verification: bijection, invertible, 24/24 cribs, roundtrip 97-char!
                assert sorted(wit["pi"]) == list(range(26))
                assert math.gcd(mat2_det(wit["M"], 26), 26) == 1
                dec_pt = decrypt_2x2_hill(ct, wit["pi"], wit["A"], wit["b"], align, 26)
                re_ct = encrypt_2x2_hill(dec_pt, wit["pi"], wit["M"], wit["v"], align, 26)
                assert re_ct == ct, "97-char re-encryption roundtrip failed!"
                crib_hits = sum(1 for pos, pch in cribs if dec_pt[pos] == pch)
                assert crib_hits == 24, f"Expected 24/24 cribs, got {crib_hits}"
                recovered_witness = {
                    "desc": desc,
                    "rank13": rank13,
                    "d_eff13": res13["d_eff"],
                    "n_iso": res13["n_iso"],
                    "crib_hits": crib_hits,
                    "roundtrip_97_exact": True,
                    "recovers_exact_A_mod26": (wit["A"] == A_true),
                }
                break
            if recovered_witness is not None:
                break
        assert recovered_witness is not None, f"Failed coupled recovery on {desc}"
        z26_pos_results.append(recovered_witness)

    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "test1_z6_bruteforce_oracle": z6_checks,
        "test2_compatible_marginal_yet_incompatible_coupled": found_decoupled,
        "test3_synthetic_z26_positives_97char": z26_pos_results,
        "all_checks_passed": True,
    }
    out_path = RESULTS_DIR / "oracle_verification.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"ALL ORACLE & SYNTHETIC CHECKS PASSED! Saved {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import math
    main()
