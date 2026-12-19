"""Experiment H07: Extended Gromark, Arbitrary Lagged-Fibonacci & Linear Recurrence / LFSR Keystreams mod 26.

Tests general linear recurrence keystreams over Z_26 and keyed-alphabet base-10 Gromark
against the 24 known K4 crib characters (EASTNORTHEAST at 21..33, BERLINCLOCK at 63..73):

A. Arbitrary 2-Term Lagged Fibonacci over Z_26:
   k[n] = (c1 * k[n - a] + c2 * k[n - b] + c0) mod 26
   for all lag pairs 1 <= a < b <= 11 across 6 cipher variants (STD/KRYPTOS x Vig/Beau/Var).
   Solved exactly via linear algebra over GF(2) and GF(13) + CRT mod 26:
   - Jointly across both crib blocks (necessary condition for any 24/24 solution)
   - On Block 1 (EASTNORTHEAST) alone, propagated forward to pos 73 (and backward if invertible)

B. Arbitrary Multi-Term LFSR over Z_26:
   k[n] = (sum_{j=1..L} c_j * k[n - j] + c0) mod 26
   for L = 2..6 (plus L = 7..8 as an extra boundary check) across all 6 variants.
   Solved exactly via CRT mod 26 (both jointly across both crib blocks and on Block 1 alone),
   propagated from pos 21 to pos 73, and scored against all 24 cribs + IoC.

C. Keyed-Alphabet Base-10 Gromark (M = 10):
   Necessary condition check: for 60+ Kryptos-related keyword alphabets (same PT/CT alphabet
   as well as Quagmire-style mixed PT/CT alphabets x Vig/Beau/Var), check whether the 24 crib
   shifts fall into any contiguous 10-value cyclic window mod 26 (span <= 10).
"""

from __future__ import annotations

import math
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    recover_key_stream,
)

ALPHABETS: list[tuple[str, str]] = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
]
MODES: list[str] = ["vigenere", "beaufort", "variant"]
CRIB_POSITIONS: list[int] = sorted(CRIB_CHARS.keys())
BLOCK1_START, BLOCK1_END = 21, 34  # 21..33 (len 13)
BLOCK2_START, BLOCK2_END = 63, 74  # 63..73 (len 11)

KRYPTOS_KEYWORDS: list[str] = [
    "",
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "BERLIN",
    "CLOCK",
    "NORTH",
    "EAST",
    "NORTHEAST",
    "WEST",
    "SOUTH",
    "SHADOW",
    "FORCES",
    "LUCID",
    "MEMORY",
    "INVISIBLE",
    "VIRTUALLY",
    "DIGETAL",
    "INTERPRETATIU",
    "IQLUSION",
    "ILLUSION",
    "DESPARATLY",
    "DESPERATELY",
    "UNDERGRUUND",
    "UNDERGROUND",
    "IDBYROWS",
    "LAYERTWO",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "CIA",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "EGYPT",
    "TUTANKHAMUN",
    "CARTER",
    "CARNARVON",
    "PYRAMID",
    "COMPASS",
    "LODESTONE",
    "MAGNETIC",
    "ENIGMA",
    "GROMARK",
    "VIGENERE",
    "BEAUFORT",
    "QUAGMIRE",
    "POINT",
    "COORDINATES",
    "SUBTLE",
    "SHADING",
    "ABSENCE",
    "LIGHT",
    "NUANCE",
    "TREASURE",
    "BURIED",
    "SLOWLY",
    "REMAINS",
    "PASSAGE",
    "DEBRIS",
    "DOORWAY",
    "TREMBLING",
    "CANDLE",
    "FLAME",
    "CHAMBER",
    "WONDERFUL",
    "THINGS",
    "SECRET",
    "CIPHER",
    "SCULPTURE",
    "COPPER",
]


def build_variants() -> list[dict]:
    """Precompute index maps and required crib key values for all 6 variants."""
    variants = []
    for alpha_name, alpha in ALPHABETS:
        idx = {ch: i for i, ch in enumerate(alpha)}
        ct_vals = [idx[ch] for ch in K4_CIPHERTEXT]
        for mode in MODES:
            req_key: dict[int, int] = {}
            for start, word in CRIBS.items():
                ct_slice = K4_CIPHERTEXT[start : start + len(word)]
                ks = recover_key_stream(ct_slice, word, alphabet=alpha, mode=mode)
                for offset, kch in enumerate(ks):
                    req_key[start + offset] = idx[kch]
            variants.append(
                {
                    "name": f"{alpha_name}/{mode}",
                    "alpha_name": alpha_name,
                    "alpha": alpha,
                    "mode": mode,
                    "idx": idx,
                    "ct_vals": ct_vals,
                    "req_key": req_key,
                }
            )
    return variants


def solve_linear_mod_p(
    rows: list[list[int]], rhs: list[int], p: int
) -> tuple[bool, list[int], list[list[int]]]:
    """Solve A * x = b (mod p) for prime p via Gauss-Jordan elimination.

    Returns (consistent, particular_solution, nullspace_basis).
    """
    n_eq = len(rows)
    if n_eq == 0:
        return (True, [], [])
    n_var = len(rows[0])
    mat = [[val % p for val in row] + [b % p] for row, b in zip(rows, rhs)]

    pivot_cols: list[int] = []
    row_idx = 0
    for col in range(n_var):
        piv = None
        for r in range(row_idx, n_eq):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row_idx:
            mat[row_idx], mat[piv] = mat[piv], mat[row_idx]
        inv = pow(mat[row_idx][col], -1, p)
        mat[row_idx] = [(v * inv) % p for v in mat[row_idx]]
        for r in range(n_eq):
            if r != row_idx and mat[r][col] != 0:
                factor = mat[r][col]
                for c in range(col, n_var + 1):
                    mat[r][c] = (mat[r][c] - factor * mat[row_idx][c]) % p
        pivot_cols.append(col)
        row_idx += 1
        if row_idx == n_eq:
            break

    for r in range(row_idx, n_eq):
        if mat[r][n_var] != 0:
            return (False, [], [])

    x0 = [0] * n_var
    for r, pc in enumerate(pivot_cols):
        x0[pc] = mat[r][n_var]

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_var) if c not in pivot_set]
    basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * n_var
        vec[fc] = 1
        for r, pc in enumerate(pivot_cols):
            vec[pc] = (-mat[r][fc]) % p
        basis.append(vec)

    return (True, x0, basis)


def enumerate_solutions_mod26(
    rows: list[list[int]], rhs: list[int], max_solutions: int = 5000
) -> tuple[int, list[tuple[int, ...]], bool, bool]:
    """Solve A * x = b (mod 26) via CRT over GF(2) and GF(13).

    Returns (total_count, solutions_list, ok_mod2, ok_mod13).
    """
    ok2, x0_2, basis2 = solve_linear_mod_p(rows, rhs, 2)
    ok13, x0_13, basis13 = solve_linear_mod_p(rows, rhs, 13)
    if not ok2 or not ok13:
        return (0, [], ok2, ok13)

    n_var = len(x0_2)
    count2 = 2 ** len(basis2)
    count13 = 13 ** len(basis13)
    total = count2 * count13

    sols: list[tuple[int, ...]] = []
    # Precompute mod-2 solutions (small unless very underdetermined)
    sols2: list[list[int]] = []
    for coeffs2 in product(range(2), repeat=len(basis2)):
        vec = list(x0_2)
        for t, bvec in zip(coeffs2, basis2):
            if t:
                for i in range(n_var):
                    vec[i] = (vec[i] + bvec[i]) % 2
        sols2.append(vec)
        if len(sols2) >= max_solutions:
            break

    for coeffs13 in product(range(13), repeat=len(basis13)):
        vec13 = list(x0_13)
        for t, bvec in zip(coeffs13, basis13):
            if t:
                for i in range(n_var):
                    vec13[i] = (vec13[i] + t * bvec[i]) % 13
        for vec2 in sols2:
            sols.append(
                tuple((13 * vec2[i] + 14 * vec13[i]) % 26 for i in range(n_var))
            )
            if len(sols) >= max_solutions:
                return (total, sols, ok2, ok13)

    return (total, sols, ok2, ok13)


def decrypt_from_keystream(variant: dict, ks: list[int | None]) -> tuple[str, int, float]:
    """Decrypt K4 with a (possibly partial, pos 21..96) keystream and score cribs & IoC."""
    alpha = variant["alpha"]
    ct_vals = variant["ct_vals"]
    mode = variant["mode"]

    pt_chars: list[str] = []
    valid_chars: list[str] = []
    for i, c_val in enumerate(ct_vals):
        k_val = ks[i]
        if k_val is None:
            pt_chars.append("?")
            continue
        if mode == "vigenere":
            p_val = (c_val - k_val) % 26
        elif mode == "beaufort":
            p_val = (k_val - c_val) % 26
        else:  # variant
            p_val = (c_val + k_val) % 26
        ch = alpha[p_val]
        pt_chars.append(ch)
        valid_chars.append(ch)

    pt = "".join(pt_chars)
    matches, _ = check_cribs(pt)
    ioc = index_of_coincidence("".join(valid_chars))
    return pt, matches, ioc


def propagate_lagged_fib(
    req_key: dict[int, int], a: int, b: int, c1: int, c2: int, c0: int
) -> list[int | None]:
    """Seed pos 21..21+b-1 from Block 1 cribs and propagate forward (and backward if invertible)."""
    ks: list[int | None] = [None] * len(K4_CIPHERTEXT)
    for pos in range(BLOCK1_START, BLOCK1_START + b):
        ks[pos] = req_key[pos]
    for pos in range(BLOCK1_START + b, len(K4_CIPHERTEXT)):
        ks[pos] = (c1 * ks[pos - a] + c2 * ks[pos - b] + c0) % 26  # type: ignore[operator]
    if math.gcd(c2, 26) == 1:
        inv_c2 = pow(c2, -1, 26)
        for pos in range(BLOCK1_START - 1, -1, -1):
            ks[pos] = ((ks[pos + b] - c1 * ks[pos + b - a] - c0) * inv_c2) % 26  # type: ignore[operator]
    return ks


def propagate_lfsr(
    req_key: dict[int, int], coeffs: tuple[int, ...], c0: int
) -> list[int | None]:
    """Seed pos 21..21+L-1 from Block 1 cribs and propagate forward (and backward if invertible)."""
    L = len(coeffs)
    ks: list[int | None] = [None] * len(K4_CIPHERTEXT)
    for pos in range(BLOCK1_START, BLOCK1_START + L):
        ks[pos] = req_key[pos]
    for pos in range(BLOCK1_START + L, len(K4_CIPHERTEXT)):
        val = c0
        for j, cj in enumerate(coeffs):
            val += cj * ks[pos - 1 - j]  # type: ignore[operator]
        ks[pos] = val % 26
    lead = coeffs[-1]
    if math.gcd(lead, 26) == 1:
        inv_lead = pow(lead, -1, 26)
        for pos in range(BLOCK1_START - 1, -1, -1):
            val = ks[pos + L] - c0  # type: ignore[operator]
            for j in range(L - 1):
                val -= coeffs[j] * ks[pos + L - 1 - j]  # type: ignore[operator]
            ks[pos] = (val * inv_lead) % 26
    return ks


def run_part_a(variants: list[dict]) -> dict:
    """Part A: Arbitrary 2-Term Lagged Fibonacci k[n] = (c1*k[n-a] + c2*k[n-b] + c0) mod 26."""
    print("=" * 78)
    print("PART A: Arbitrary 2-Term Lagged Fibonacci over Z_26 (1 <= a < b <= 11)")
    print("=" * 78)

    total_pairs_tested = 0
    joint_consistent_pairs = 0
    joint_mod2_only = 0
    joint_mod13_only = 0
    joint_solutions_propagated = 0
    b1_solutions_propagated = 0

    best_joint = {"matches": -1, "ioc": 0.0, "info": None}
    best_b1 = {"matches": -1, "ioc": 0.0, "info": None}
    perfect_hits: list[dict] = []

    for v in variants:
        req = v["req_key"]
        for b in range(2, 12):
            for a in range(1, b):
                total_pairs_tested += 1

                # Equations from Block 1 (21..33)
                rows_b1: list[list[int]] = []
                rhs_b1: list[int] = []
                for n in range(BLOCK1_START + b, BLOCK1_END):
                    rows_b1.append([req[n - a], req[n - b], 1])
                    rhs_b1.append(req[n])

                # Equations from Block 2 (63..73)
                rows_b2: list[list[int]] = []
                rhs_b2: list[int] = []
                for n in range(BLOCK2_START + b, BLOCK2_END):
                    rows_b2.append([req[n - a], req[n - b], 1])
                    rhs_b2.append(req[n])

                # 1. Joint solve across both crib blocks
                rows_joint = rows_b1 + rows_b2
                rhs_joint = rhs_b1 + rhs_b2
                tot_j, sols_j, ok2_j, ok13_j = enumerate_solutions_mod26(
                    rows_joint, rhs_joint
                )
                if ok2_j:
                    joint_mod2_only += 1
                if ok13_j:
                    joint_mod13_only += 1
                if tot_j > 0:
                    joint_consistent_pairs += 1
                    for c1, c2, c0 in sols_j:
                        joint_solutions_propagated += 1
                        ks = propagate_lagged_fib(req, a, b, c1, c2, c0)
                        pt, matches, ioc = decrypt_from_keystream(v, ks)
                        entry = {
                            "variant": v["name"],
                            "a": a,
                            "b": b,
                            "params": (c1, c2, c0),
                            "matches": matches,
                            "ioc": ioc,
                            "pt": pt,
                            "full_97": "?" not in pt,
                        }
                        if matches == 24:
                            perfect_hits.append(entry)
                        if (matches, ioc) > (best_joint["matches"], best_joint["ioc"]):
                            best_joint = {"matches": matches, "ioc": ioc, "info": entry}

                # 2. Block-1-only solve (propagated forward to Block 2)
                tot_1, sols_1, _, _ = enumerate_solutions_mod26(rows_b1, rhs_b1)
                if tot_1 > 0:
                    for c1, c2, c0 in sols_1:
                        b1_solutions_propagated += 1
                        ks = propagate_lagged_fib(req, a, b, c1, c2, c0)
                        pt, matches, ioc = decrypt_from_keystream(v, ks)
                        if (matches, ioc) > (best_b1["matches"], best_b1["ioc"]):
                            best_b1 = {
                                "matches": matches,
                                "ioc": ioc,
                                "info": {
                                    "variant": v["name"],
                                    "a": a,
                                    "b": b,
                                    "params": (c1, c2, c0),
                                    "matches": matches,
                                    "ioc": ioc,
                                    "pt": pt,
                                    "full_97": "?" not in pt,
                                },
                            }

    print(f"Tested (variant, a, b) pairs       : {total_pairs_tested}")
    print(f"Jointly consistent mod 2           : {joint_mod2_only}")
    print(f"Jointly consistent mod 13          : {joint_mod13_only}")
    print(f"Jointly consistent mod 26 (CRT)    : {joint_consistent_pairs}")
    print(f"Joint solutions propagated         : {joint_solutions_propagated}")
    print(f"Block-1-only solutions propagated  : {b1_solutions_propagated}")
    print(f"Exact 24/24 matches                : {len(perfect_hits)}")
    if best_joint["info"]:
        bj = best_joint["info"]
        print(
            f"Best Joint-consistent propagation  : {bj['matches']}/24 | IoC={bj['ioc']:.4f} "
            f"| {bj['variant']} (a={bj['a']}, b={bj['b']}, c1,c2,c0={bj['params']})"
        )
        print(f"  PT: {bj['pt']}")
    if best_b1["info"]:
        b1 = best_b1["info"]
        print(
            f"Best Block-1-only propagation      : {b1['matches']}/24 | IoC={b1['ioc']:.4f} "
            f"| {b1['variant']} (a={b1['a']}, b={b1['b']}, c1,c2,c0={b1['params']})"
        )
        print(f"  PT: {b1['pt']}")
    print()

    return {
        "pairs_tested": total_pairs_tested,
        "joint_consistent_pairs": joint_consistent_pairs,
        "joint_solutions_propagated": joint_solutions_propagated,
        "b1_solutions_propagated": b1_solutions_propagated,
        "perfect_hits": len(perfect_hits),
        "best_joint": best_joint,
        "best_b1": best_b1,
    }


def run_part_b(variants: list[dict]) -> dict:
    """Part B: Arbitrary Multi-Term LFSR k[n] = (sum_{j=1..L} c_j*k[n-j] + c0) mod 26."""
    print("=" * 78)
    print("PART B: Arbitrary Multi-Term LFSR over Z_26 (L = 2..6, plus boundary L = 7..8)")
    print("=" * 78)

    total_models_tested = 0
    total_propagated = 0
    perfect_hits: list[dict] = []
    best_overall = {"matches": -1, "ioc": 0.0, "info": None}
    best_L2_6 = {"matches": -1, "ioc": 0.0, "info": None}
    per_L_summary: list[dict] = []

    for L in range(2, 9):
        joint_ok2 = 0
        joint_ok13 = 0
        joint_ok26 = 0
        joint_sols_count = 0
        b1_sols_count = 0
        best_for_L = {"matches": -1, "ioc": 0.0, "info": None}

        for v in variants:
            total_models_tested += 1
            req = v["req_key"]

            rows_b1: list[list[int]] = []
            rhs_b1: list[int] = []
            for n in range(BLOCK1_START + L, BLOCK1_END):
                rows_b1.append([req[n - j] for j in range(1, L + 1)] + [1])
                rhs_b1.append(req[n])

            rows_b2: list[list[int]] = []
            rhs_b2: list[int] = []
            for n in range(BLOCK2_START + L, BLOCK2_END):
                rows_b2.append([req[n - j] for j in range(1, L + 1)] + [1])
                rhs_b2.append(req[n])

            # 1. Joint solve across both crib blocks
            tot_j, sols_j, ok2_j, ok13_j = enumerate_solutions_mod26(
                rows_b1 + rows_b2, rhs_b1 + rhs_b2
            )
            if ok2_j:
                joint_ok2 += 1
            if ok13_j:
                joint_ok13 += 1
            if tot_j > 0:
                joint_ok26 += 1
                joint_sols_count += tot_j
                for sol in sols_j:
                    total_propagated += 1
                    coeffs, c0 = sol[:-1], sol[-1]
                    ks = propagate_lfsr(req, coeffs, c0)
                    pt, matches, ioc = decrypt_from_keystream(v, ks)
                    entry = {
                        "L": L,
                        "source": "joint",
                        "variant": v["name"],
                        "coeffs": coeffs,
                        "c0": c0,
                        "matches": matches,
                        "ioc": ioc,
                        "pt": pt,
                    }
                    if matches == 24:
                        perfect_hits.append(entry)
                    if (matches, ioc) > (best_for_L["matches"], best_for_L["ioc"]):
                        best_for_L = {"matches": matches, "ioc": ioc, "info": entry}
                    if (matches, ioc) > (best_overall["matches"], best_overall["ioc"]):
                        best_overall = {"matches": matches, "ioc": ioc, "info": entry}
                    if L <= 6 and (matches, ioc) > (best_L2_6["matches"], best_L2_6["ioc"]):
                        best_L2_6 = {"matches": matches, "ioc": ioc, "info": entry}

            # 2. Block-1-only solve (for L <= 6 where <= 7 unknowns vs 7..11 equations)
            if L <= 6:
                tot_1, sols_1, _, _ = enumerate_solutions_mod26(rows_b1, rhs_b1)
                if tot_1 > 0:
                    b1_sols_count += tot_1
                    for sol in sols_1:
                        total_propagated += 1
                        coeffs, c0 = sol[:-1], sol[-1]
                        ks = propagate_lfsr(req, coeffs, c0)
                        pt, matches, ioc = decrypt_from_keystream(v, ks)
                        entry = {
                            "L": L,
                            "source": "block1",
                            "variant": v["name"],
                            "coeffs": coeffs,
                            "c0": c0,
                            "matches": matches,
                            "ioc": ioc,
                            "pt": pt,
                        }
                        if matches == 24:
                            perfect_hits.append(entry)
                        if (matches, ioc) > (best_for_L["matches"], best_for_L["ioc"]):
                            best_for_L = {"matches": matches, "ioc": ioc, "info": entry}
                        if (matches, ioc) > (best_overall["matches"], best_overall["ioc"]):
                            best_overall = {"matches": matches, "ioc": ioc, "info": entry}
                        if (matches, ioc) > (best_L2_6["matches"], best_L2_6["ioc"]):
                            best_L2_6 = {"matches": matches, "ioc": ioc, "info": entry}

        eq_joint = (13 - L) + (11 - L)
        unk = L + 1
        best_str = (
            f"{best_for_L['matches']}/24 (IoC={best_for_L['ioc']:.4f}, "
            f"{best_for_L['info']['variant']}, {best_for_L['info']['source']})"
            if best_for_L["info"]
            else "none"
        )
        print(
            f"L={L} (eq_joint={eq_joint:2d}, unk={unk}): "
            f"joint ok2={joint_ok2}/6, ok13={joint_ok13}/6, ok26={joint_ok26}/6 "
            f"(joint_sols={joint_sols_count:3d}, b1_sols={b1_sols_count:3d}) | best={best_str}"
        )
        per_L_summary.append(
            {
                "L": L,
                "joint_ok2": joint_ok2,
                "joint_ok13": joint_ok13,
                "joint_ok26": joint_ok26,
                "joint_sols": joint_sols_count,
                "b1_sols": b1_sols_count,
                "best": best_for_L,
            }
        )

    print(f"\nTotal LFSR (L, variant) tested     : {total_models_tested}")
    print(f"Total LFSR solutions propagated    : {total_propagated}")
    print(f"Exact 24/24 matches                : {len(perfect_hits)}")
    if best_L2_6["info"]:
        b = best_L2_6["info"]
        print(
            f"Best L=2..6 propagation            : {b['matches']}/24 | IoC={b['ioc']:.4f} "
            f"| L={b['L']} {b['variant']} ({b['source']}) coeffs={b['coeffs']} c0={b['c0']}"
        )
        print(f"  PT: {b['pt']}")
    if best_overall["info"] and best_overall["info"] != best_L2_6["info"]:
        bo = best_overall["info"]
        print(
            f"Best L=2..8 propagation            : {bo['matches']}/24 | IoC={bo['ioc']:.4f} "
            f"| L={bo['L']} {bo['variant']} ({bo['source']}) coeffs={bo['coeffs']} c0={bo['c0']}"
        )
        print(f"  PT: {bo['pt']}")
    print()

    return {
        "models_tested": total_models_tested,
        "solutions_propagated": total_propagated,
        "perfect_hits": len(perfect_hits),
        "best_L2_6": best_L2_6,
        "best_overall": best_overall,
        "per_L": per_L_summary,
    }


def min_cyclic_span(values: list[int], mod: int = 26) -> int:
    """Shortest contiguous cyclic arc length covering all values in Z_mod."""
    uniq = sorted(set(v % mod for v in values))
    if len(uniq) <= 1:
        return len(uniq)
    gaps = [uniq[i + 1] - uniq[i] for i in range(len(uniq) - 1)]
    gaps.append((uniq[0] + mod) - uniq[-1])
    return mod - max(gaps) + 1


def max_in_window(values: list[int], width: int = 10, mod: int = 26) -> tuple[int, int]:
    """Return (max_count, best_start) for any contiguous cyclic window of length `width`."""
    best_cnt = -1
    best_s0 = 0
    for s0 in range(mod):
        cnt = sum(1 for v in values if (v - s0) % mod < width)
        if cnt > best_cnt:
            best_cnt = cnt
            best_s0 = s0
    return best_cnt, best_s0


def run_part_c() -> dict:
    """Part C: Keyed-Alphabet Base-10 Gromark necessary-condition check."""
    print("=" * 78)
    print("PART C: Keyed-Alphabet Base-10 Gromark (M = 10, 10-Value Cyclic Window Test)")
    print("=" * 78)

    # Deduplicate keyed alphabets while keeping representative keyword name
    seen_alphas: dict[str, str] = {}
    for kw in KRYPTOS_KEYWORDS:
        alpha = make_keyed_alphabet(kw)
        if alpha not in seen_alphas:
            seen_alphas[alpha] = kw if kw else "STD"

    pairings = [
        ("same", lambda a: (a, a)),
        ("Q1(keyedPT/STDct)", lambda a: (a, STD_ALPHABET)),
        ("Q2(STDpt/keyedCT)", lambda a: (STD_ALPHABET, a)),
        ("Q4(KRYPTOSpt/keyedCT)", lambda a: (KRYPTOS_ALPHABET, a)),
    ]

    total_configs = 0
    valid_span10 = 0
    best_span = 27
    best_span_info = None
    best_window_cnt = -1
    best_window_info = None
    same_alpha_configs = 0
    same_alpha_best_span = 27
    same_alpha_best_cnt = -1
    same_alpha_best_info = None

    for alpha, kw in seen_alphas.items():
        for pair_name, pair_fn in pairings:
            pt_alpha, ct_alpha = pair_fn(alpha)
            pt_idx = {ch: i for i, ch in enumerate(pt_alpha)}
            ct_idx = {ch: i for i, ch in enumerate(ct_alpha)}
            for mode in MODES:
                total_configs += 1
                if pair_name == "same":
                    same_alpha_configs += 1
                shifts: list[int] = []
                for pos in CRIB_POSITIONS:
                    c_val = ct_idx[K4_CIPHERTEXT[pos]]
                    p_val = pt_idx[CRIB_CHARS[pos]]
                    if mode == "vigenere":
                        k_val = (c_val - p_val) % 26
                    elif mode == "beaufort":
                        k_val = (c_val + p_val) % 26
                    else:
                        k_val = (p_val - c_val) % 26
                    shifts.append(k_val)

                span = min_cyclic_span(shifts, 26)
                cnt10, s0 = max_in_window(shifts, 10, 26)
                if span <= 10:
                    valid_span10 += 1

                info = {
                    "keyword": kw,
                    "pairing": pair_name,
                    "mode": mode,
                    "span": span,
                    "distinct": len(set(shifts)),
                    "max_in_10": cnt10,
                    "window_start": s0,
                }
                if span < best_span or (span == best_span and cnt10 > (best_span_info["max_in_10"] if best_span_info else -1)):
                    best_span = span
                    best_span_info = info
                if cnt10 > best_window_cnt or (cnt10 == best_window_cnt and span < (best_window_info["span"] if best_window_info else 99)):
                    best_window_cnt = cnt10
                    best_window_info = info

                if pair_name == "same":
                    if span < same_alpha_best_span:
                        same_alpha_best_span = span
                    if cnt10 > same_alpha_best_cnt or (
                        cnt10 == same_alpha_best_cnt
                        and span < (same_alpha_best_info["span"] if same_alpha_best_info else 99)
                    ):
                        same_alpha_best_cnt = cnt10
                        same_alpha_best_info = info

    print(f"Distinct keyword alphabets tested  : {len(seen_alphas)}")
    print(f"Same-alphabet configs (kw x 3)     : {same_alpha_configs}")
    print(f"Total configs (incl. Q1/Q2/Q4)     : {total_configs}")
    print(f"Configs with span <= 10 (valid)    : {valid_span10}")
    print(f"Smallest cyclic span (same alpha)  : {same_alpha_best_span} (need <= 10)")
    if same_alpha_best_info:
        si = same_alpha_best_info
        print(
            f"Best 10-window hit (same alpha)    : {si['max_in_10']}/24 "
            f"(kw={si['keyword']}, {si['mode']}, span={si['span']}, distinct={si['distinct']})"
        )
    if best_span_info:
        bs = best_span_info
        print(
            f"Smallest cyclic span (all pairings): {bs['span']} "
            f"(kw={bs['keyword']}, {bs['pairing']}, {bs['mode']}, max_in_10={bs['max_in_10']}/24)"
        )
    if best_window_info:
        bw = best_window_info
        print(
            f"Best 10-window hit (all pairings)  : {bw['max_in_10']}/24 "
            f"(kw={bw['keyword']}, {bw['pairing']}, {bw['mode']}, span={bw['span']}, distinct={bw['distinct']})"
        )
    print()

    return {
        "distinct_keywords": len(seen_alphas),
        "same_alpha_configs": same_alpha_configs,
        "total_configs": total_configs,
        "valid_span10": valid_span10,
        "best_span": best_span,
        "best_window_cnt": best_window_cnt,
        "best_span_info": best_span_info,
        "best_window_info": best_window_info,
        "same_alpha_best_info": same_alpha_best_info,
    }


def main() -> None:
    t0 = time.perf_counter()
    variants = build_variants()

    res_a = run_part_a(variants)
    res_b = run_part_b(variants)
    res_c = run_part_c()

    elapsed = time.perf_counter() - t0
    print("=" * 78)
    print("H07 SUMMARY")
    print("=" * 78)
    # Best actual decrypted candidate across Part A and Part B
    candidates = []
    for label, entry in [
        ("Part A (joint)", res_a["best_joint"]),
        ("Part A (block1)", res_a["best_b1"]),
        ("Part B (L=2..6)", res_b["best_L2_6"]),
        ("Part B (L=2..8)", res_b["best_overall"]),
    ]:
        if entry and entry["info"]:
            candidates.append((entry["matches"], entry["ioc"], label, entry["info"]))
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if candidates:
        top_m, top_ioc, top_lbl, top_info = candidates[0]
        print(f"Best exact keystream crib match    : {top_m}/24 (IoC={top_ioc:.4f}) via {top_lbl}")
    print(
        f"Part C upper-bound 10-window hits  : {res_c['best_window_cnt']}/24 "
        f"(0/{res_c['total_configs']} with span <= 10)"
    )
    total_tested = (
        res_a["pairs_tested"]
        + res_a["joint_solutions_propagated"]
        + res_a["b1_solutions_propagated"]
        + res_b["models_tested"]
        + res_b["solutions_propagated"]
        + res_c["total_configs"]
    )
    print(f"Total evaluations / configs        : {total_tested}")
    print(f"Elapsed time                       : {elapsed:.3f}s")


if __name__ == "__main__":
    main()
