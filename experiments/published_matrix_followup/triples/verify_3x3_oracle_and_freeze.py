"""Verify 3x3 parity solver against:
  1. Tiny brute-force oracle (A=6, balanced C(6,3)=20 bitstrings x all 168 GL_3(F_2)
     x affine shifts, align in {0, 1, 2}).
  2. Independently encrypted 97-char Z_26 planted 3x3 positives with BOTH known
     standard numbering (STD) and random unknown secret numbering pi (NEVER
     passing planted matrix or alphabet to the solver!).
  3. Freeze `protocol_frozen.json` with SHA-256 hashes BEFORE any Real-K4 run.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

TRIPLES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRIPLES_DIR))
RESULTS_DIR = TRIPLES_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from hill3_parity_and_crt import (
    K4_CRIBS,
    analyze_3x3_mod2_class,
    decrypt_3x3_hill,
    det3_mod,
    encrypt_3x3_hill,
    enumerate_gl3_f2,
    exhaust_gl3_f2_affine,
    extract_3x3_decryption_equations,
    inv3_mod,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def brute_force_3x3_mod2_a6(ct: list[int], cribs: list[tuple[int, int]], align: int, affine: bool) -> dict:
    eqs = extract_3x3_decryption_equations(ct, cribs, align)
    gl3_2 = enumerate_gl3_f2()
    b2_list = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)] if affine else [(0, 0, 0)]
    bal_bits = [bits for bits in itertools.product((0, 1), repeat=6) if sum(bits) == 3]
    out = {}
    for A2 in gl3_2:
        for b2 in b2_list:
            cnt = 0
            for pi2 in bal_bits:
                ok = True
                for eq in eqs:
                    r = eq["row"]
                    rhs = (A2[r][0] * pi2[eq["c0"]] + A2[r][1] * pi2[eq["c1"]] + A2[r][2] * pi2[eq["c2"]] + b2[r]) % 2
                    if pi2[eq["p"]] != rhs:
                        ok = False
                        break
                if ok:
                    cnt += 1
            out[(A2, b2)] = cnt
    return out


def main() -> None:
    rng = np.random.default_rng(20261207 + 333)
    gl3_2 = enumerate_gl3_f2()

    # 1. Tiny brute-force oracle on A=6 (3x3 Hill, align 0,1,2, linear & affine)
    oracle_cases = []
    for align, affine in [(0, False), (1, True), (2, True)]:
        pt = [int(x) for x in rng.integers(0, 6, size=18)]
        M_true = ((1, 2, 0), (0, 1, 1), (3, 0, 1))  # det = 1*(1-0) - 2*(0-3) = 7 == 1 mod 6
        assert math.gcd(det3_mod(M_true, 6), 6) == 1
        pi_true = [4, 1, 5, 0, 3, 2]
        v_true = (1, 3, 5) if affine else (0, 0, 0)
        ct = encrypt_3x3_hill(pt, pi_true, M_true, v_true, align, 6)
        cribs = [(i, pt[i]) for i in [2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]]
        bf = brute_force_3x3_mod2_a6(ct, cribs, align, affine)
        eqs = extract_3x3_decryption_equations(ct, cribs, align)
        for (A2, b2), bf_cnt in bf.items():
            sl = analyze_3x3_mod2_class(eqs, A2, b2, alphabet_size=6, need_forced_bits=False)
            assert sl["balanced_count"] == bf_cnt, f"Mismatch at align={align} A2={A2} b2={b2}: {sl['balanced_count']} vs {bf_cnt}"
        oracle_cases.append({
            "align": align,
            "affine": affine,
            "classes_checked": len(bf),
            "sat_classes": sum(1 for v in bf.values() if v > 0),
            "exact_match_bruteforce": True,
        })

    # 2. Planted 97-char Z_26 3x3 positive controls (STD numbering + unknown random numbering)
    crib_pos = [pos for pos, _ in K4_CRIBS]
    M_z26 = ((3, 5, 2), (1, 4, 7), (2, 1, 6))  # det = 3(24-7) - 5(6-14) + 2(1-8) = 51 + 40 - 14 = 77 == 25 mod 26
    assert math.gcd(det3_mod(M_z26, 26), 26) == 1
    A_z26 = inv3_mod(M_z26, 26)
    A2_true = [[A_z26[r][c] % 2 for c in range(3)] for r in range(3)]

    planted_results = []
    for desc, numbering_type, align, affine in [
        ("planted_STD_linear_align0", "STD", 0, False),
        ("planted_STD_affine_align1", "STD", 1, True),
        ("planted_UNKNOWN_affine_align0", "RANDOM_SECRET", 0, True),
        ("planted_UNKNOWN_affine_align1", "RANDOM_SECRET", 1, True),
        ("planted_UNKNOWN_affine_align2", "RANDOM_SECRET", 2, True),
    ]:
        pt = [int(x) for x in rng.integers(0, 26, size=97)]
        pi_true = list(range(26)) if numbering_type == "STD" else rng.permutation(26).tolist()
        v_true = (7, 14, 21) if affine else (0, 0, 0)
        b_true = tuple(
            (-(A_z26[r][0] * v_true[0] + A_z26[r][1] * v_true[1] + A_z26[r][2] * v_true[2])) % 26
            for r in range(3)
        )
        b2_true = [x % 2 for x in b_true]

        ct = encrypt_3x3_hill(pt, pi_true, M_z26, v_true, align, 26)
        dec_check = decrypt_3x3_hill(ct, pi_true, A_z26, b_true, align, 26)
        assert dec_check == pt, "3x3 roundtrip failed!"
        cribs = [(pos, pt[pos]) for pos in crib_pos]

        # BLIND exhaustive GL_3(F_2) x F_2^3 search (NO planted matrix or alphabet given!)
        res = exhaust_gl3_f2_affine(ct, cribs, align, affine=affine, alphabet_size=26, verify=True, store_surviving=True)
        found_true = any(
            s["A2"] == A2_true and s["b2"] == b2_true
            for s in res["surviving_classes"]
        )
        assert found_true, f"Planted (A2_true, b2_true) missed on {desc}!"
        planted_results.append({
            "desc": desc,
            "numbering_type": numbering_type,
            "align": align,
            "affine": affine,
            "n_classes_tested": res["n_classes_tested"],
            "n_sat_mod2": res["n_sat_mod2"],
            "found_true_A2_b2_blind": found_true,
            "roundtrip_97_exact": True,
        })

    oracle_report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "tiny_bruteforce_a6_oracle": oracle_cases,
        "planted_z26_97char_blind_controls": planted_results,
        "all_checks_passed": True,
    }
    oracle_path = RESULTS_DIR / "oracle_3x3_verification.json"
    oracle_path.write_text(json.dumps(oracle_report, indent=2), encoding="utf-8")

    # 3. Freeze protocol_frozen.json BEFORE any Real-K4 execution
    proto = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_workers": 2,
        "omp_num_threads": 1,
        "model_family": "Direct 3x3 Linear & Affine Invertible Hill over Z_26 with same arbitrary shared letter numbering pi: Sigma -> Z_26, exact 13/13 parity balance",
        "offsets": [0, 1, 2],
        "gl3_f2_size": 168,
        "affine_shifts_f2": 8,
        "total_classes_per_offset_affine": 1344,
        "total_classes_all_3_offsets_affine": 4032,
        "unpaired_char_convention": "identity (align0: pos 96; align1: pos 0; align2: pos 0,1,95,96; never supplied as crib truth)",
        "ablation_suite": [
            "full_24",
            "leave_out_EAST1_21_24",
            "leave_out_EAST2_30_33",
            "leave_out_BOTH_EAST",
            "leave_out_NORTH_25_29",
            "leave_out_BC_63_73",
            "leave_out_ENE_21_33",
            "leave_one_3letter_block_out_all_crib_blocks",
        ],
        "matched_controls_shuffles": {"n_shuffles": 20, "seed": 20261207},
        "mod13_policy": "GL3(F13) has order 9,726,417,792 (~9.73e9); DO NOT claim exhaustive GL3(F13). If parity survives on K4, inspect surviving classes for compact exact obstructions or constrained Z26 solving with honest bounded UNKNOWN.",
        "artifacts_sha256": {
            "hill3_parity_and_crt.py": sha256_file(TRIPLES_DIR / "hill3_parity_and_crt.py"),
            "oracle_3x3_verification.json": sha256_file(oracle_path),
        },
    }
    proto_path = TRIPLES_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(proto, indent=2), encoding="utf-8")
    print("3x3 ORACLE + PLANTED CONTROLS PASSED & PROTOCOL FROZEN!")
    print(json.dumps(oracle_report, indent=2))


if __name__ == "__main__":
    main()
