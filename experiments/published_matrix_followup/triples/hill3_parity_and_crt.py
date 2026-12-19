"""Exact 3x3 Linear & Affine Invertible Hill over Z_{2m} (primary: Z_26) with
arbitrary shared secret letter numbering pi: Sigma -> Z_{2m}, all 3 offsets
align in {0, 1, 2}, and exact 13/13 (m/m) parity balance.

Decryption-direction formulation (safe for partial / mixed boundary triples):
    pi(P_i) == A_{r,0} pi(C_0) + A_{r,1} pi(C_1) + A_{r,2} pi(C_2) + b_r (mod 2m)
where (C_0, C_1, C_2) is the full 3-letter ciphertext block containing pos i,
r = (i - align) % 3 in {0, 1, 2}, A = M^{-1} in GL_3(Z_{2m}), b = -A v.
Unknown plaintext in mixed boundary blocks is NEVER supplied as truth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {ch: i for i, ch in enumerate(ALPHA)}
K4_CT = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
K4_CRIBS: list[tuple[int, str]] = (
    [(21 + i, ch) for i, ch in enumerate("EASTNORTHEAST")]
    + [(63 + i, ch) for i, ch in enumerate("BERLINCLOCK")]
)


def det3_mod(M: tuple[tuple[int, int, int], ...], mod: int) -> int:
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    return (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)) % mod


def inv3_mod(M: tuple[tuple[int, int, int], ...], mod: int) -> tuple[tuple[int, int, int], ...]:
    det = det3_mod(M, mod)
    di = pow(det, -1, mod)
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    cof = (
        ((e * i - f * h) % mod, (-(b * i - c * h)) % mod, (b * f - c * e) % mod),
        ((-(d * i - f * g)) % mod, (a * i - c * g) % mod, (-(a * f - c * d)) % mod),
        ((d * h - e * g) % mod, (-(a * h - b * g)) % mod, (a * e - b * d) % mod),
    )
    return tuple(tuple((val * di) % mod for val in row) for row in cof)


def enumerate_gl3_f2() -> list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]]:
    """Enumerate all 168 invertible 3x3 binary matrices in GL_3(F_2)."""
    vecs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if (a, b, c) != (0, 0, 0)]
    out = []
    for r0 in vecs:
        for r1 in vecs:
            if r1 == r0:
                continue
            r01 = (r0[0] ^ r1[0], r0[1] ^ r1[1], r0[2] ^ r1[2])
            for r2 in vecs:
                if r2 != r0 and r2 != r1 and r2 != r01:
                    M = (r0, r1, r2)
                    out.append(M)
    assert len(out) == 168
    return out


def extract_3x3_decryption_equations(
    ct: list[int],
    cribs: list[tuple[int, int]],
    align: int,
) -> list[dict[str, int]]:
    """Extract safe decryption-direction equations for all crib positions inside
    a full 3-letter ciphertext block under `align in {0, 1, 2}`."""
    N = len(ct)
    eqs: list[dict[str, int]] = []
    for pos, p_ch in cribs:
        if pos < align:
            continue
        blk = (pos - align) // 3
        i0 = align + 3 * blk
        if i0 + 2 >= N:
            continue
        row = (pos - align) % 3
        eqs.append({
            "pos": pos,
            "row": row,
            "block_idx": blk,
            "p": p_ch,
            "c0": ct[i0],
            "c1": ct[i0 + 1],
            "c2": ct[i0 + 2],
            "i0": i0,
            "i1": i0 + 1,
            "i2": i0 + 2,
        })
    return eqs


def encrypt_3x3_hill(
    pt: list[int],
    pi: list[int],
    M: tuple[tuple[int, int, int], ...],
    v: tuple[int, int, int],
    align: int,
    mod: int,
) -> list[int]:
    """3x3 Affine Hill encryption over Z_mod with shared secret bijection pi;
    unpaired boundary chars pass through unchanged (`identity`)."""
    inv_pi = [0] * mod
    for ch, val in enumerate(pi):
        inv_pi[val] = ch
    N = len(pt)
    ct = list(pt)
    for i0 in range(align, N - 2, 3):
        x0, x1, x2 = pi[pt[i0]], pi[pt[i0 + 1]], pi[pt[i0 + 2]]
        y0 = (M[0][0] * x0 + M[0][1] * x1 + M[0][2] * x2 + v[0]) % mod
        y1 = (M[1][0] * x0 + M[1][1] * x1 + M[1][2] * x2 + v[1]) % mod
        y2 = (M[2][0] * x0 + M[2][1] * x1 + M[2][2] * x2 + v[2]) % mod
        ct[i0], ct[i0 + 1], ct[i0 + 2] = inv_pi[y0], inv_pi[y1], inv_pi[y2]
    return ct


def decrypt_3x3_hill(
    ct: list[int],
    pi: list[int],
    A: tuple[tuple[int, int, int], ...],
    b: tuple[int, int, int],
    align: int,
    mod: int,
) -> list[int]:
    inv_pi = [0] * mod
    for ch, val in enumerate(pi):
        inv_pi[val] = ch
    N = len(ct)
    pt = list(ct)
    for i0 in range(align, N - 2, 3):
        y0, y1, y2 = pi[ct[i0]], pi[ct[i0 + 1]], pi[ct[i0 + 2]]
        x0 = (A[0][0] * y0 + A[0][1] * y1 + A[0][2] * y2 + b[0]) % mod
        x1 = (A[1][0] * y0 + A[1][1] * y1 + A[1][2] * y2 + b[1]) % mod
        x2 = (A[2][0] * y0 + A[2][1] * y1 + A[2][2] * y2 + b[2]) % mod
        pt[i0], pt[i0 + 1], pt[i0 + 2] = inv_pi[x0], inv_pi[x1], inv_pi[x2]
    return pt


def analyze_3x3_mod2_class(
    eqs: list[dict[str, int]],
    A2: tuple[tuple[int, int, int], ...],
    b2: tuple[int, int, int],
    alphabet_size: int = 26,
    need_forced_bits: bool = True,
) -> dict[str, Any]:
    """Exact GF(2) elimination + exact balanced weight-(alphabet_size//2) count
    for 3x3 Hill class (A2, b2)."""
    half = alphabet_size // 2
    masks: list[int] = []
    rhss: list[int] = []
    for eq in eqs:
        r = eq["row"]
        m = 1 << eq["p"]
        if A2[r][0]:
            m ^= 1 << eq["c0"]
        if A2[r][1]:
            m ^= 1 << eq["c1"]
        if A2[r][2]:
            m ^= 1 << eq["c2"]
        masks.append(m)
        rhss.append(b2[r] & 1)

    piv: dict[int, tuple[int, int, int]] = {}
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
                cert_idxs = [k for k in range(len(eqs)) if (src >> k) & 1]
                return {
                    "status": "UNSAT_LINEAR",
                    "rank": len(piv),
                    "balanced_count": 0,
                    "unsat_cert_eq_indices": cert_idxs,
                    "unsat_cert_positions": [eqs[k]["pos"] for k in cert_idxs],
                }

    # Back-substitute to RREF
    pcols = sorted(piv.keys())
    rref = {c: (piv[c][0], piv[c][1]) for c in pcols}
    for c in reversed(pcols):
        cm, cr = rref[c]
        for c2 in pcols:
            if c2 < c and ((rref[c2][0] >> c) & 1):
                rref[c2] = (rref[c2][0] ^ cm, rref[c2][1] ^ cr)

    fcols = [c for c in range(alphabet_size) if c not in rref]
    x0 = 0
    for c in pcols:
        if rref[c][1]:
            x0 |= 1 << c

    iso_vars: list[int] = []
    act_basis: list[int] = []
    for fc in fcols:
        v = 1 << fc
        for c in pcols:
            if (rref[c][0] >> fc) & 1:
                v |= 1 << c
        if v.bit_count() == 1:
            iso_vars.append(fc)
        else:
            act_basis.append(v)

    k_iso = len(iso_vars)
    d_act = len(act_basis)
    assert d_act <= 20, f"Active mod-2 nullity too large: {d_act}"

    n_act = 1 << d_act
    total_bal = 0
    one_counts = [0] * alphabet_size if need_forced_bits else None
    sample_witness_mask: int | None = None
    achievable_weights: set[int] = set()

    cur = x0
    for step in range(n_act):
        if step > 0:
            tz = (step & -step).bit_length() - 1
            cur ^= act_basis[tz]
        wa = cur.bit_count()
        need_iso = half - wa
        if 0 <= need_iso <= k_iso:
            ways = math.comb(k_iso, need_iso)
            total_bal += ways
            if sample_witness_mask is None:
                wm = cur
                for iv in iso_vars[:need_iso]:
                    wm |= 1 << iv
                sample_witness_mask = wm
            if one_counts is not None:
                tmp = cur
                while tmp:
                    lsb = tmp & -tmp
                    one_counts[lsb.bit_length() - 1] += ways
                    tmp ^= lsb
                if need_iso > 0:
                    w_iso1 = math.comb(k_iso - 1, need_iso - 1)
                    for iv in iso_vars:
                        one_counts[iv] += w_iso1
        else:
            achievable_weights.add(wa)

    if total_bal == 0:
        all_w = set()
        for wa in achievable_weights:
            for ki in range(k_iso + 1):
                all_w.add(wa + ki)
        return {
            "status": "UNSAT_BALANCE",
            "rank": len(pcols),
            "nullity": len(fcols),
            "balanced_count": 0,
            "achievable_weights": sorted(all_w),
        }

    forced_0 = forced_1 = free_bits = None
    if one_counts is not None:
        forced_0 = [c for c in range(alphabet_size) if one_counts[c] == 0]
        forced_1 = [c for c in range(alphabet_size) if one_counts[c] == total_bal]
        free_bits = [c for c in range(alphabet_size) if 0 < one_counts[c] < total_bal]

    return {
        "status": "SAT_MOD2",
        "rank": len(pcols),
        "nullity": len(fcols),
        "k_isolated": k_iso,
        "d_active": d_act,
        "balanced_count": total_bal,
        "sample_pi2": [(sample_witness_mask >> c) & 1 for c in range(alphabet_size)],
        "forced_0": forced_0,
        "forced_1": forced_1,
        "free_bits": free_bits,
    }


def independent_verify_3x3_mod2_result(
    eqs: list[dict[str, int]],
    A2: tuple[tuple[int, int, int], ...],
    b2: tuple[int, int, int],
    res: dict[str, Any],
    alphabet_size: int = 26,
) -> bool:
    """Independent verifier for a single 3x3 mod-2 class outcome."""
    st = res["status"]
    if st == "UNSAT_LINEAR":
        chk_m = 0
        chk_r = 0
        for k in res["unsat_cert_eq_indices"]:
            eq = eqs[k]
            r = eq["row"]
            chk_m ^= (1 << eq["p"]) ^ (A2[r][0] << eq["c0"]) ^ (A2[r][1] << eq["c1"]) ^ (A2[r][2] << eq["c2"])
            chk_r ^= b2[r] & 1
        assert chk_m == 0 and chk_r == 1, "Independent XOR certificate verification FAILED!"
        return True
    if st == "SAT_MOD2":
        pi2 = res["sample_pi2"]
        assert len(pi2) == alphabet_size and sum(pi2) == alphabet_size // 2
        for eq in eqs:
            r = eq["row"]
            lhs = pi2[eq["p"]]
            rhs = (A2[r][0] * pi2[eq["c0"]] + A2[r][1] * pi2[eq["c1"]] + A2[r][2] * pi2[eq["c2"]] + b2[r]) % 2
            assert lhs == rhs, "Independent SAT_MOD2 witness verification FAILED!"
        return True
    if st == "UNSAT_BALANCE":
        assert (alphabet_size // 2) not in res["achievable_weights"]
        return True
    raise ValueError(f"Unknown status: {st}")


def exhaust_gl3_f2_affine(
    ct: list[int],
    cribs: list[tuple[int, int]],
    align: int,
    affine: bool = True,
    alphabet_size: int = 26,
    verify: bool = True,
    store_surviving: bool = True,
) -> dict[str, Any]:
    """Exhaust ALL 168 GL_3(F_2) matrices x 8 affine shifts (or 1 linear shift)."""
    eqs = extract_3x3_decryption_equations(ct, cribs, align)
    gl3_2 = enumerate_gl3_f2()
    b2_list = (
        [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        if affine
        else [(0, 0, 0)]
    )
    n_sat = 0
    n_lin = 0
    n_bal = 0
    tot_bal_sum = 0
    surviving = []
    shortest_cert = None

    for A2 in gl3_2:
        for b2 in b2_list:
            res = analyze_3x3_mod2_class(eqs, A2, b2, alphabet_size=alphabet_size, need_forced_bits=store_surviving)
            if verify:
                independent_verify_3x3_mod2_result(eqs, A2, b2, res, alphabet_size=alphabet_size)
            st = res["status"]
            if st == "UNSAT_LINEAR":
                n_lin += 1
                if shortest_cert is None or len(res["unsat_cert_positions"]) < len(shortest_cert["positions"]):
                    shortest_cert = {
                        "A2": [list(row) for row in A2],
                        "b2": list(b2),
                        "size": len(res["unsat_cert_positions"]),
                        "positions": res["unsat_cert_positions"],
                    }
            elif st == "UNSAT_BALANCE":
                n_bal += 1
            else:
                n_sat += 1
                tot_bal_sum += res["balanced_count"]
                if store_surviving:
                    surviving.append({
                        "A2": [list(row) for row in A2],
                        "b2": list(b2),
                        "rank": res["rank"],
                        "nullity": res["nullity"],
                        "balanced_count": res["balanced_count"],
                        "n_forced_0": len(res["forced_0"]) if res["forced_0"] is not None else None,
                        "n_forced_1": len(res["forced_1"]) if res["forced_1"] is not None else None,
                        "sample_pi2": res["sample_pi2"],
                    })

    return {
        "align": align,
        "affine": affine,
        "n_eqs": len(eqs),
        "n_classes_tested": len(gl3_2) * len(b2_list),
        "n_sat_mod2": n_sat,
        "n_unsat_linear": n_lin,
        "n_unsat_balance": n_bal,
        "total_balanced_assignments_summed": tot_bal_sum,
        "shortest_unsat_cert": shortest_cert,
        "surviving_classes": surviving if store_surviving else None,
    }
