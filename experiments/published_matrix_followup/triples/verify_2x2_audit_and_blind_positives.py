"""Independent audit of earlier 2x2 results:
  1. Exact group-order arithmetic check (6!, GL2(Z2), GL2(Z3), GL2(Z6), GL2(Z13),
     GL2(Z26), GL3(Z2), GL3(Z13), GL3(Z26)).
  2. Completely independent, zero-dependency direct parity certificate verifier
     for ALL 48 (align in {0,1} x GL2(F2) x F2^2) classes of Direct 2x2 Affine
     Hill on Real K4:
       - For UNSAT_LINEAR: independently verifies XOR of certified crib positions
         cancels every letter bit to 0 while RHS XOR == 1.
       - For UNSAT_BALANCE: independently verifies by direct subspace enumeration
         the exact set of achievable Hamming weights and proves 13 not in set.
  3. 100% BLIND full 26,208-matrix + coupled-CRT positive control test on
     independently encrypted 97-char Z_26 positives (WITHOUT passing planted
     matrix A_true or planted alphabet pi_true to the solver!).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

TRIPLES_DIR = Path(__file__).resolve().parent
PARENT_DIR = TRIPLES_DIR.parent
RESULTS_DIR = TRIPLES_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {ch: i for i, ch in enumerate(ALPHA)}
K4_CT = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
K4_CRIBS = (
    [(21 + i, ch) for i, ch in enumerate("EASTNORTHEAST")]
    + [(63 + i, ch) for i, ch in enumerate("BERLINCLOCK")]
)


def check_group_arithmetic() -> dict:
    fact6 = math.factorial(6)
    gl2_2 = (2**2 - 1) * (2**2 - 2)
    gl2_3 = (3**2 - 1) * (3**2 - 3)
    gl2_6 = gl2_2 * gl2_3
    gl2_13 = (13**2 - 1) * (13**2 - 13)
    gl2_26 = gl2_2 * gl2_13
    gl3_2 = (2**3 - 1) * (2**3 - 2) * (2**3 - 4)
    gl3_13 = (13**3 - 1) * (13**3 - 13) * (13**3 - 169)
    gl3_26 = gl3_2 * gl3_13

    # Brute-force verify GL2(Z6) directly
    bf_gl2_6 = sum(
        1
        for a in range(6) for b in range(6) for c in range(6) for d in range(6)
        if math.gcd((a * d - b * c) % 6, 6) == 1
    )
    assert bf_gl2_6 == gl2_6 == 288
    assert fact6 == 720
    assert gl2_2 == 6 and gl2_3 == 48 and gl2_13 == 26208 and gl2_26 == 157248
    assert gl3_2 == 168 and gl3_13 == 2196 * 2184 * 2028 and gl3_26 == 168 * 2196 * 2184 * 2028
    return {
        "6_factorial": fact6,
        "GL2_Z2": gl2_2,
        "GL2_Z3": gl2_3,
        "GL2_Z6_crt_and_bruteforce": gl2_6,
        "GL2_Z13": gl2_13,
        "GL2_Z26": gl2_26,
        "GL3_Z2": gl3_2,
        "GL3_Z13": gl3_13,
        "GL3_Z26": gl3_26,
        "all_verified": True,
    }


def independent_2x2_parity_certificates() -> dict:
    """Zero-dependency independent generator & verifier of direct parity
    certificates for all 48 (align, A2, b2) classes on K4."""
    gl2_2 = [
        ((a, b), (c, d))
        for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)
        if (a * d - b * c) % 2 == 1
    ]
    assert len(gl2_2) == 6
    b2_all = [(0, 0), (0, 1), (1, 0), (1, 1)]
    ct_i = [A2I[ch] for ch in K4_CT]

    certs_out = []
    for align in (0, 1):
        # Build equations directly from K4_CT and K4_CRIBS
        eqs = []
        for pos, pch in K4_CRIBS:
            blk = (pos - align) // 2
            i0 = align + 2 * blk
            i1 = i0 + 1
            row = (pos - align) % 2
            eqs.append((pos, row, A2I[pch], ct_i[i0], ct_i[i1]))

        for A2 in gl2_2:
            for b2 in b2_all:
                # Build GF(2) rows as 26-bit masks + rhs bit
                masks = []
                rhss = []
                for pos, row, p, c0, c1 in eqs:
                    m = (1 << p) ^ (A2[row][0] << c0) ^ (A2[row][1] << c1)
                    masks.append(m)
                    rhss.append(b2[row])

                # Independent Gaussian elimination with origin tracking
                piv = {}
                unsat_src = None
                for idx, (m, r) in enumerate(zip(masks, rhss)):
                    src = 1 << idx
                    while m:
                        col = (m & -m).bit_length() - 1
                        if col in piv:
                            pm, pr, psrc = piv[col]
                            m ^= pm
                            r ^= pr
                            src ^= psrc
                        else:
                            piv[col] = (m, r, src)
                            break
                    else:
                        if r == 1:
                            unsat_src = src
                            break

                if unsat_src is not None:
                    # INDEPENDENTLY VERIFY certificate by XORing raw original equations!
                    cert_idxs = [k for k in range(len(eqs)) if (unsat_src >> k) & 1]
                    chk_m = 0
                    chk_r = 0
                    for k in cert_idxs:
                        chk_m ^= masks[k]
                        chk_r ^= rhss[k]
                    assert chk_m == 0 and chk_r == 1, "Invalid XOR certificate!"
                    certs_out.append({
                        "align": align,
                        "A2": [list(A2[0]), list(A2[1])],
                        "b2": list(b2),
                        "type": "UNSAT_LINEAR",
                        "cert_positions": [eqs[k][0] for k in cert_idxs],
                        "cert_verified_xor_0_eq_1": True,
                    })
                else:
                    # Back-substitute to RREF and verify NO weight-13 vector exists
                    pcols = sorted(piv.keys())
                    rref = {c: (piv[c][0], piv[c][1]) for c in pcols}
                    for c in reversed(pcols):
                        cm, cr = rref[c]
                        for c2 in pcols:
                            if c2 < c and ((rref[c2][0] >> c) & 1):
                                rref[c2] = (rref[c2][0] ^ cm, rref[c2][1] ^ cr)
                    fcols = [c for c in range(26) if c not in rref]
                    x0 = sum((1 << c) for c in pcols if rref[c][1])
                    basis = []
                    for fc in fcols:
                        v = (1 << fc) | sum((1 << c) for c in pcols if (rref[c][0] >> fc) & 1)
                        basis.append(v)
                    iso = [v for v in basis if v.bit_count() == 1]
                    act = [v for v in basis if v.bit_count() > 1]
                    weights = set()
                    for mask_a in range(1 << len(act)):
                        vec = x0
                        for bi, bv in enumerate(act):
                            if (mask_a >> bi) & 1:
                                vec ^= bv
                        wa = vec.bit_count()
                        for ki in range(len(iso) + 1):
                            weights.add(wa + ki)
                    assert 13 not in weights, f"Expected UNSAT_BALANCE, found weight 13!"
                    certs_out.append({
                        "align": align,
                        "A2": [list(A2[0]), list(A2[1])],
                        "b2": list(b2),
                        "type": "UNSAT_BALANCE",
                        "rank": len(pcols),
                        "achievable_weights": sorted(weights),
                        "weight_13_excluded": True,
                    })

    n_lin = sum(1 for c in certs_out if c["type"] == "UNSAT_LINEAR")
    n_bal = sum(1 for c in certs_out if c["type"] == "UNSAT_BALANCE")
    assert len(certs_out) == 48 and n_lin == 28 and n_bal == 20
    return {
        "total_classes_verified": len(certs_out),
        "unsat_linear_verified": n_lin,
        "unsat_balance_verified": n_bal,
        "all_48_independently_verified": True,
        "certificates": certs_out,
    }


def run_blind_2x2_positive_controls() -> list[dict]:
    """Run 100% BLIND full 26,208-matrix + coupled-CRT search on independently
    encrypted 97-char Z_26 positives (NEVER passing A_true or pi_true to solver!).
    """
    sys.path.insert(0, str(PARENT_DIR))
    from hill_secret_alphabet import (
        build_gfm_matrix,
        check_pi_m_coupling_to_mod2,
        decrypt_2x2_hill,
        encrypt_2x2_hill,
        enumerate_gl2,
        extract_decryption_equations,
        gf_nullspace_mod_p,
        mat2_inv,
        reconstruct_z2m_witness,
        search_mult2_in_gfm_nullspace,
    )

    rng = np.random.default_rng(20261207 + 42)
    gl2_2 = enumerate_gl2(2)
    gl2_13 = enumerate_gl2(13)
    crib_pos = [pos for pos, _ in K4_CRIBS]
    out = []

    for label, affine, align in [
        ("blind_pos_linear_align0", False, 0),
        ("blind_pos_affine_align1", True, 1),
    ]:
        t0 = time.perf_counter()
        pt_true = [int(x) for x in rng.integers(0, 26, size=97)]
        pi_true = rng.permutation(26).tolist()
        M_true = ((7, 4), (9, 5))  # det = 35 - 36 = -1 == 25 mod 26 (invertible!)
        v_true = (13, 6) if affine else (0, 0)
        A_true = mat2_inv(M_true, 26)

        ct = encrypt_2x2_hill(pt_true, pi_true, M_true, v_true, align, 26)
        cribs = [(pos, pt_true[pos]) for pos in crib_pos]

        # BLIND SOLVER: receives ONLY (ct, cribs, align, affine) — NO A_true, NO pi_true!
        eqs = extract_decryption_equations(ct, cribs, align, cbc=False)
        touched = set()
        for eq in eqs:
            touched.update([eq["p"], eq["c0"], eq["c1"]])

        recovered_A_list = []
        exact_A_recovered = False
        verified_witnesses = 0
        unresolved = 0
        for A13 in gl2_13:
            M_eq = build_gfm_matrix(eqs, A13, 26, 13, affine)
            _, basis = gf_nullspace_mod_p(M_eq, 13)
            res13 = search_mult2_in_gfm_nullspace(basis, A13, 26, 13, affine, touched_letters=touched, max_enum_dim=4)
            if res13["status"] == "UNRESOLVED_HIGH_NULLITY":
                unresolved += 1
            elif res13["status"] == "SAT_MULT2":
                for pi13, b13 in res13["mult2_candidates"]:
                    for w in check_pi_m_coupling_to_mod2(pi13, eqs, 26, 13, affine, gl2_2):
                        wit = reconstruct_z2m_witness(w["pi_2"], pi13.tolist(), w["A2"], A13, w["b2"], b13, 13)
                        dec_pt = decrypt_2x2_hill(ct, wit["pi"], wit["A"], wit["b"], align, 26)
                        re_ct = encrypt_2x2_hill(dec_pt, wit["pi"], wit["M"], wit["v"], align, 26)
                        hits = sum(1 for pos, pch in cribs if dec_pt[pos] == pch)
                        assert hits == 24 and re_ct == ct and sorted(wit["pi"]) == list(range(26))
                        verified_witnesses += 1
                        recovered_A_list.append(wit["A"])
                        if wit["A"] == A_true:
                            exact_A_recovered = True

        dt = time.perf_counter() - t0
        assert exact_A_recovered and unresolved == 0
        out.append({
            "label": label,
            "affine": affine,
            "align": align,
            "elapsed_sec": round(dt, 2),
            "total_gl2_13_scanned_blind": len(gl2_13),
            "unresolved_matrices": unresolved,
            "verified_coupled_witnesses": verified_witnesses,
            "distinct_A_mod26_recovered": len(set(recovered_A_list)),
            "exact_planted_A_mod26_recovered_blind": exact_A_recovered,
            "conditioning_notes": "K4 crib positions (21..33, 63..73), identity unpaired boundary char, pi recovered up to affine/scaling gauge",
        })
    return out


def main() -> None:
    arith = check_group_arithmetic()
    certs = independent_2x2_parity_certificates()
    blind_pos = run_blind_2x2_positive_controls()

    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "group_arithmetic": arith,
        "independent_2x2_parity_certificates_k4": {
            k: v for k, v in certs.items() if k != "certificates"
        },
        "sample_certificates": certs["certificates"][:6],
        "all_48_certificates_saved_separately": True,
        "blind_2x2_positive_controls": blind_pos,
    }
    (RESULTS_DIR / "audit_2x2_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS_DIR / "k4_2x2_independent_parity_certificates.json").write_text(json.dumps(certs, indent=2), encoding="utf-8")
    print("2x2 INDEPENDENT AUDIT & BLIND POSITIVE CONTROLS PASSED!")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
