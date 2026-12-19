"""Exact algebraic solver over ALL 26! (~4.03e26) unknown 26-letter alphabets
for Quagmire I, II, and III Autokey (Forward CT-Autokey, Reverse CT-Autokey,
2-tap CT-Autokey, and Forward PT-Autokey) via exact GF(2) + GF(13) linear algebra & CRT,
with automatic elimination of unconstrained (zero-column) letters.

Hypothesis & predicted unknown positions:
- If K4 is a Quagmire I/II/III CT-Autokey (forward lag L=1..21, reverse lag L=1..23,
  or 2-tap 1<=a<b<=21) under ANY arbitrary 26-letter bijection pi in S_26 and ANY
  indicator shift c in Z_26, then recovering pi deterministically predicts ALL unknown
  plaintext positions i >= L (for forward) or i < 97 - L (for reverse), i.e., up to
  73 of 73 unknown K4 positions (1-indexed 1..21, 35..63, 75..97).
- For Quagmire III PT-Autokey (L=1..5), recovering pi deterministically predicts all
  unknown positions cascading from the cribs (35..63, 75..97, etc.).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

HERE = Path(__file__).resolve().parent
A2I = {ch: i for i, ch in enumerate(STD_ALPHABET)}


def rref_mod_p(rows: list[list[int]], rhs: list[int], n_vars: int, p: int) -> tuple[bool, list[int], list[list[int]]]:
    m = len(rows)
    aug = [row[:] + [rhs[i] % p] for i, row in enumerate(rows)]
    pivots: list[tuple[int, int]] = []
    r = 0
    for c in range(n_vars):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if aug[i][c] % p != 0:
                piv = i
                break
        if piv == -1:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        inv = pow(aug[r][c] % p, -1, p)
        aug[r] = [(v * inv) % p for v in aug[r]]
        for i in range(m):
            if i != r and aug[i][c] != 0:
                f = aug[i][c]
                aug[i] = [(aug[i][j] - f * aug[r][j]) % p for j in range(n_vars + 1)]
        pivots.append((r, c))
        r += 1

    for i in range(r, m):
        if aug[i][n_vars] % p != 0:
            return False, [], []

    piv_cols = {c: row_idx for row_idx, c in pivots}
    free_cols = [c for c in range(n_vars) if c not in piv_cols]

    particular = [0] * n_vars
    for row_idx, c in pivots:
        particular[c] = aug[row_idx][n_vars] % p

    basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * n_vars
        vec[fc] = 1
        for row_idx, c in pivots:
            vec[c] = (-aug[row_idx][fc]) % p
        basis.append(vec)

    return True, particular, basis


def compress_used_vars(rows: list[list[int]]) -> tuple[list[int], list[list[int]]]:
    """Identify letters that appear with nonzero coeff in at least one row."""
    used = [j for j in range(26) if any(row[j] != 0 for row in rows)]
    sub_rows = [[row[j] for j in used] for row in rows]
    return used, sub_rows


def solve_gf2_used(rows: list[list[int]], rhs: list[int], max_dim: int = 18) -> tuple[str, list[int], list[int]]:
    """Solve A x = rhs (mod 2) on used variables; keep only masks extendable to weight-13 on 26 vars.
    Condition: ones <= 13 and zeros <= 13 on used vars (i.e., n_used - 13 <= hw <= 13).
    """
    used, sub_rows = compress_used_vars(rows)
    k = len(used)
    ok, part, basis = rref_mod_p(sub_rows, rhs, k, 2)
    if not ok:
        return "UNSAT_LINEAR", used, []
    d = len(basis)
    if d > max_dim:
        return "TOO_LARGE", used, []

    lo_hw = max(0, k - 13)
    hi_hw = min(k, 13)
    part_mask = 0
    for i, v in enumerate(part):
        if v:
            part_mask |= 1 << i
    b_masks = []
    for bv in basis:
        bm = 0
        for i, v in enumerate(bv):
            if v:
                bm |= 1 << i
        b_masks.append(bm)

    sols: list[int] = []
    cur = part_mask
    hw = cur.bit_count()
    if lo_hw <= hw <= hi_hw:
        sols.append(cur)
    prev_g = 0
    for step in range(1, 1 << d):
        g = step ^ (step >> 1)
        bit = (g ^ prev_g).bit_length() - 1
        cur ^= b_masks[bit]
        prev_g = g
        hw = cur.bit_count()
        if lo_hw <= hw <= hi_hw:
            sols.append(cur)
    if not sols:
        return "UNSAT_BALANCE", used, []
    return "SAT", used, sols


def solve_gf13_used(
    rows: list[list[int]],
    rhs: list[int],
    homogeneous: bool = True,
    max_enum: int = 300_000,
) -> tuple[str, list[int], list[tuple[int, ...]]]:
    """Solve A x = rhs (mod 13) on used variables; keep only vectors where every residue 0..12
    appears AT MOST TWICE (necessary & sufficient for extendability to a 2-per-residue 26-vector).
    """
    used, sub_rows = compress_used_vars(rows)
    k = len(used)
    ok, part, basis = rref_mod_p(sub_rows, rhs, k, 13)
    if not ok:
        return "UNSAT_LINEAR", used, []

    ones_in_null = all(sum(row[j] for j in range(k)) % 13 == 0 for row in sub_rows)
    if ones_in_null and k > 0:
        # Fix gauge x[used[0]] = 0
        sub_rows2 = sub_rows + [[1] + [0] * (k - 1)]
        rhs2 = rhs + [0]
        ok2, part, basis = rref_mod_p(sub_rows2, rhs2, k, 13)
        assert ok2

    d = len(basis)
    if d == 0:
        counts = [0] * 13
        for v in part:
            counts[v] += 1
        if all(c <= 2 for c in counts):
            return "SAT", used, [tuple(part)]
        return "UNSAT_BALANCE", used, []

    total_pts = ((13**d - 1) // 12) if homogeneous else (13**d)
    if total_pts > max_enum:
        return "TOO_LARGE", used, []

    sols: list[tuple[int, ...]] = []
    if homogeneous:
        def enum_proj(idx: int, cur: list[int], has_lead: bool) -> None:
            if idx == d:
                if not has_lead:
                    return
                counts = [0] * 13
                for v in cur:
                    counts[v] += 1
                    if counts[v] > 2:
                        return
                sols.append(tuple(cur))
                return
            bv = basis[idx]
            if not has_lead:
                enum_proj(idx + 1, cur, False)
                nxt = [(cur[j] + bv[j]) % 13 for j in range(k)]
                enum_proj(idx + 1, nxt, True)
            else:
                for c in range(13):
                    if c == 0:
                        enum_proj(idx + 1, cur, True)
                    else:
                        nxt = [(cur[j] + c * bv[j]) % 13 for j in range(k)]
                        enum_proj(idx + 1, nxt, True)

        enum_proj(0, part[:], False)
    else:
        def enum_aff(idx: int, cur: list[int]) -> None:
            if idx == d:
                counts = [0] * 13
                for v in cur:
                    counts[v] += 1
                    if counts[v] > 2:
                        return
                sols.append(tuple(cur))
                return
            bv = basis[idx]
            for c in range(13):
                if c == 0:
                    enum_aff(idx + 1, cur)
                else:
                    nxt = [(cur[j] + c * bv[j]) % 13 for j in range(k)]
                    enum_aff(idx + 1, nxt)

        enum_aff(0, part[:])

    if not sols:
        return "UNSAT_BALANCE", used, []
    return "SAT", used, sols


def combine_crt_used(
    used: list[int],
    gf2_masks: list[int],
    gf13_sols: list[tuple[int, ...]],
) -> list[dict[int, int]]:
    """Combine GF(2) and GF(13) solutions on `used` variables into valid partial bijections
    (guaranteed extendable to a full 26-letter bijection S_26).
    Condition: any two used variables sharing the same r13 MUST have opposite parity in m2.
    """
    k = len(used)
    partial_bijs: list[dict[int, int]] = []
    for v13 in gf13_sols:
        by_res: list[list[int]] = [[] for _ in range(13)]
        for i, r in enumerate(v13):
            by_res[r].append(i)
        pairs = [(lst[0], lst[1]) for lst in by_res if len(lst) == 2]

        for m2 in gf2_masks:
            ok = True
            for a, b in pairs:
                if ((m2 >> a) & 1) == ((m2 >> b) & 1):
                    ok = False
                    break
            if ok:
                mapping: dict[int, int] = {}
                for i in range(k):
                    b2 = (m2 >> i) & 1
                    r13 = v13[i]
                    mapping[used[i]] = (13 * b2 + 14 * r13) % 26
                assert len(set(mapping.values())) == k
                partial_bijs.append(mapping)
                if len(partial_bijs) >= 200:
                    return partial_bijs
    return partial_bijs


def complete_partial_bij(partial: dict[int, int]) -> list[int]:
    """Arbitrarily extend a valid partial bijection on `used` to all 26 letters."""
    used_vals = set(partial.values())
    rem_vals = [v for v in range(26) if v not in used_vals]
    it = iter(rem_vals)
    return [partial[i] if i in partial else next(it) for i in range(26)]


# ---------------------------------------------------------------------------
# Equation builders
# ---------------------------------------------------------------------------

def build_q3_ct_autokey_eqs(ct: str, cribs: dict[int, str], lag: int, mode: str, reverse: bool = False):
    n = len(ct)
    rows, rhs = [], []
    for pos, p_ch in sorted(cribs.items()):
        k_pos = pos + lag if reverse else pos - lag
        if k_pos < 0 or k_pos >= n:
            continue
        ci, pi, ki = A2I[ct[pos]], A2I[p_ch], A2I[ct[k_pos]]
        row = [0] * 26
        if mode == "Vig":
            row[ci] += 1; row[pi] -= 1; row[ki] -= 1
        elif mode == "Beau":
            row[ci] += 1; row[pi] += 1; row[ki] -= 1
        elif mode == "VarBeau":
            row[ci] += 1; row[pi] -= 1; row[ki] += 1
        rows.append(row); rhs.append(0)
    return rows, rhs


def build_q3_2tap_ct_autokey_eqs(ct: str, cribs: dict[int, str], a: int, b: int, mode: str, sign_b: int = 1):
    rows, rhs = [], []
    for pos, p_ch in sorted(cribs.items()):
        if pos - b < 0:
            continue
        ci, pi, ka, kb = A2I[ct[pos]], A2I[p_ch], A2I[ct[pos - a]], A2I[ct[pos - b]]
        row = [0] * 26
        if mode == "Vig":
            row[ci] += 1; row[pi] -= 1; row[ka] -= 1; row[kb] -= sign_b
        elif mode == "Beau":
            row[ci] += 1; row[pi] += 1; row[ka] -= 1; row[kb] -= sign_b
        elif mode == "VarBeau":
            row[ci] += 1; row[pi] -= 1; row[ka] += 1; row[kb] += sign_b
        rows.append(row); rhs.append(0)
    return rows, rhs


def build_q3_pt_autokey_eqs(ct: str, cribs: dict[int, str], lag: int, mode: str):
    rows, rhs = [], []
    for pos, p_ch in sorted(cribs.items()):
        if (pos - lag) not in cribs:
            continue
        ci, pi, ki = A2I[ct[pos]], A2I[p_ch], A2I[cribs[pos - lag]]
        row = [0] * 26
        if mode == "Vig":
            row[ci] += 1; row[pi] -= 1; row[ki] -= 1
        elif mode == "Beau":
            row[ci] += 1; row[pi] += 1; row[ki] -= 1
        elif mode == "VarBeau":
            row[ci] += 1; row[pi] -= 1; row[ki] += 1
        rows.append(row); rhs.append(0)
    return rows, rhs


def build_q2_ct_autokey_eqs(ct: str, cribs: dict[int, str], lag: int, mode: str, pt_alpha: str, reverse: bool = False):
    n = len(ct)
    p2i = {ch: i for i, ch in enumerate(pt_alpha)}
    rows, rhs = [], []
    for pos, p_ch in sorted(cribs.items()):
        k_pos = pos + lag if reverse else pos - lag
        if k_pos < 0 or k_pos >= n:
            continue
        ci, ki, pv = A2I[ct[pos]], A2I[ct[k_pos]], p2i[p_ch]
        row = [0] * 26
        if mode == "Vig":
            row[ci] += 1; row[ki] -= 1; b = pv
        elif mode == "Beau":
            row[ci] += 1; row[ki] -= 1; b = (-pv) % 26
        elif mode == "VarBeau":
            row[ci] += 1; row[ki] += 1; b = pv
        rows.append(row); rhs.append(b)
    return rows, rhs


def check_q1_ct_autokey(ct: str, cribs: dict[int, str], lag: int, mode: str, ct_alpha: str, reverse: bool = False) -> bool:
    n = len(ct)
    c2i = {ch: i for i, ch in enumerate(ct_alpha)}
    p_to_val: dict[str, int] = {}
    val_to_p: dict[int, str] = {}
    for pos, p_ch in sorted(cribs.items()):
        k_pos = pos + lag if reverse else pos - lag
        if k_pos < 0 or k_pos >= n:
            continue
        cv, kv = c2i[ct[pos]], c2i[ct[k_pos]]
        val = (cv - kv) % 26 if mode == "Vig" else ((kv - cv) % 26 if mode == "Beau" else (cv + kv) % 26)
        if p_ch in p_to_val and p_to_val[p_ch] != val:
            return False
        if val in val_to_p and val_to_p[val] != p_ch:
            return False
        p_to_val[p_ch] = val
        val_to_p[val] = p_ch
    return True


def solve_system_z26(rows: list[list[int]], rhs: list[int], homogeneous: bool = True, max_enum_13: int = 300_000) -> dict:
    st2, used, m2_list = solve_gf2_used(rows, rhs)
    if st2 != "SAT":
        return {"status": f"GF2_{st2}", "n_used": len(used), "gf2_count": 0, "gf13_count": 0, "bijections": []}

    st13, used13, v13_list = solve_gf13_used(rows, rhs, homogeneous=homogeneous, max_enum=max_enum_13)
    assert used == used13
    if st13 != "SAT":
        return {"status": f"GF13_{st13}", "n_used": len(used), "gf2_count": len(m2_list), "gf13_count": 0, "bijections": []}

    bijs = combine_crt_used(used, m2_list, v13_list)
    if not bijs:
        return {"status": "CRT_UNSAT", "n_used": len(used), "gf2_count": len(m2_list), "gf13_count": len(v13_list), "bijections": []}
    return {"status": "SAT", "n_used": len(used), "gf2_count": len(m2_list), "gf13_count": len(v13_list), "bijections": bijs}


def encrypt_q3_ct_autokey(pt: str, x_map: list[int], lag: int, mode: str, primer: str, reverse: bool = False) -> str:
    inv_map = [""] * 26
    for i, v in enumerate(x_map):
        inv_map[v] = STD_ALPHABET[i]
    n = len(pt)
    ct = [""] * n
    indices = range(n - 1, -1, -1) if reverse else range(n)
    for step, pos in enumerate(indices):
        pv = x_map[A2I[pt[pos]]]
        if step < lag:
            kv = x_map[A2I[primer[step]]]
        else:
            k_pos = pos + lag if reverse else pos - lag
            kv = x_map[A2I[ct[k_pos]]]
        cv = (pv + kv) % 26 if mode == "Vig" else ((kv - pv) % 26 if mode == "Beau" else (pv - kv) % 26)
        ct[pos] = inv_map[cv]
    return "".join(ct)


def decrypt_q3_ct_autokey(ct: str, partial_x: dict[int, int], lag: int, mode: str, reverse: bool = False) -> str:
    inv_map = {v: STD_ALPHABET[k] for k, v in partial_x.items()}
    n = len(ct)
    pt = ["?"] * n
    for pos in range(n):
        k_pos = pos + lag if reverse else pos - lag
        if k_pos < 0 or k_pos >= n:
            continue
        ci, ki = A2I[ct[pos]], A2I[ct[k_pos]]
        if ci not in partial_x or ki not in partial_x:
            continue
        cv, kv = partial_x[ci], partial_x[ki]
        pv = (cv - kv) % 26 if mode == "Vig" else ((kv - cv) % 26 if mode == "Beau" else (cv + kv) % 26)
        pt[pos] = inv_map.get(pv, "?")
    return "".join(pt)


def run_blind_positive_controls() -> None:
    rng = random.Random(20261207)
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt = "".join(base_pt)

    cases = [
        ("fwd", 5, "Vig"),
        ("fwd", 11, "Beau"),
        ("fwd", 17, "VarBeau"),
        ("rev", 7, "Vig"),
        ("rev", 13, "Beau"),
    ]
    for idx, (direction, lag, mode) in enumerate(cases, 1):
        rev = (direction == "rev")
        true_x = list(range(26))
        rng.shuffle(true_x)
        primer = "".join(rng.choice(STD_ALPHABET) for _ in range(lag))
        ct = encrypt_q3_ct_autokey(pt, true_x, lag, mode, primer, reverse=rev)

        rows, rhs = build_q3_ct_autokey_eqs(ct, CRIB_CHARS, lag, mode, reverse=rev)
        res = solve_system_z26(rows, rhs, homogeneous=True)
        assert res["status"] == "SAT", f"Control {idx} failed: {res}"
        best_match = 0
        best_known = 0
        for p_bij in res["bijections"]:
            dec = decrypt_q3_ct_autokey(ct, p_bij, lag, mode, reverse=rev)
            matches = sum(1 for i in range(97) if dec[i] == pt[i])
            known = sum(1 for ch in dec if ch != "?")
            if matches > best_match:
                best_match = matches
                best_known = known
        print(
            f"[PASS] Blind Q3 CT-Autokey control {idx} ({direction}, L={lag}, {mode}): "
            f"used={res['n_used']}/26, bijs={len(res['bijections'])}, recovered={best_match}/{best_known} (of {97-lag})"
        )
        assert best_match == best_known and best_match >= 50


def run_k4_exact_sweep() -> dict:
    t0 = time.perf_counter()
    summary: dict = {
        "q3_fwd_ct_autokey": {},
        "q3_rev_ct_autokey": {},
        "q3_2tap_ct_autokey": {},
        "q3_fwd_pt_autokey": {},
        "q2_ct_autokey": {},
        "q1_ct_autokey": {},
        "sat_candidates": [],
    }

    # 1. Q3 Forward CT-Autokey: L = 1..21 x 3 modes = 63 settings (ALL 26! alphabets)
    c1: dict[str, int] = {}
    for lag in range(1, 22):
        for mode in ("Vig", "Beau", "VarBeau"):
            rows, rhs = build_q3_ct_autokey_eqs(K4_CIPHERTEXT, CRIB_CHARS, lag, mode, reverse=False)
            res = solve_system_z26(rows, rhs, homogeneous=True)
            st = res["status"]
            c1[st] = c1.get(st, 0) + 1
            if st == "SAT":
                summary["sat_candidates"].append({"family": "q3_fwd_ct", "lag": lag, "mode": mode, "n_used": res["n_used"], "bijs": len(res["bijections"])})
    summary["q3_fwd_ct_autokey"] = c1

    # 2. Q3 Reverse CT-Autokey: L = 1..23 x 3 modes = 69 settings (ALL 26! alphabets)
    c2: dict[str, int] = {}
    for lag in range(1, 24):
        for mode in ("Vig", "Beau", "VarBeau"):
            rows, rhs = build_q3_ct_autokey_eqs(K4_CIPHERTEXT, CRIB_CHARS, lag, mode, reverse=True)
            res = solve_system_z26(rows, rhs, homogeneous=True)
            st = res["status"]
            c2[st] = c2.get(st, 0) + 1
            if st == "SAT":
                summary["sat_candidates"].append({"family": "q3_rev_ct", "lag": lag, "mode": mode, "n_used": res["n_used"], "bijs": len(res["bijections"])})
    summary["q3_rev_ct_autokey"] = c2

    # 3. Q3 2-tap CT-Autokey: 1 <= a < b <= 21 x 3 modes x sign_b in {+1, -1} = 1,260 settings (ALL 26! alphabets)
    c3: dict[str, int] = {}
    for a in range(1, 22):
        for b in range(a + 1, 22):
            for mode in ("Vig", "Beau", "VarBeau"):
                for sign_b in (1, -1):
                    rows, rhs = build_q3_2tap_ct_autokey_eqs(K4_CIPHERTEXT, CRIB_CHARS, a, b, mode, sign_b=sign_b)
                    coeff_sum = sum(rows[0])
                    if coeff_sum % 2 != 0 and coeff_sum % 13 != 0:
                        res = solve_system_z26(rows, rhs, homogeneous=True)
                        st = res["status"]
                        if st == "SAT":
                            summary["sat_candidates"].append({"family": "q3_2tap_ct", "a": a, "b": b, "sign_b": sign_b, "mode": mode, "bijs": len(res["bijections"])})
                    else:
                        # Must check indicator c mod 2 and mod 13 when coeff_sum is 0 mod 2 or 0 mod 13
                        c2_vals = (0, 1) if coeff_sum % 2 == 0 else (0,)
                        c13_vals = tuple(range(13)) if coeff_sum % 13 == 0 else (0,)
                        st = "UNSAT_ALL_C"
                        found_sat = False
                        any_large = False
                        for c2v in c2_vals:
                            st2, used, m2_list = solve_gf2_used(rows, [c2v] * len(rows))
                            if st2 == "TOO_LARGE":
                                any_large = True
                                continue
                            if st2 != "SAT":
                                continue
                            for c13v in c13_vals:
                                st13, _, v13_list = solve_gf13_used(
                                    rows, [c13v] * len(rows), homogeneous=(c13v == 0), max_enum=150_000
                                )
                                if st13 == "TOO_LARGE":
                                    any_large = True
                                    continue
                                if st13 == "SAT":
                                    bijs = combine_crt_used(used, m2_list, v13_list)
                                    if bijs:
                                        found_sat = True
                                        summary["sat_candidates"].append(
                                            {"family": "q3_2tap_ct", "a": a, "b": b, "sign_b": sign_b, "c2": c2v, "c13": c13v, "mode": mode, "bijs": len(bijs)}
                                        )
                        if found_sat:
                            st = "SAT"
                        elif any_large:
                            st = "TOO_LARGE"
                    c3[st] = c3.get(st, 0) + 1
    summary["q3_2tap_ct_autokey"] = c3

    # 4. Q3 Forward PT-Autokey: L = 1..5 x 3 modes = 15 settings (ALL 26! alphabets)
    c4: dict[str, int] = {}
    for lag in range(1, 6):
        for mode in ("Vig", "Beau", "VarBeau"):
            rows, rhs = build_q3_pt_autokey_eqs(K4_CIPHERTEXT, CRIB_CHARS, lag, mode)
            res = solve_system_z26(rows, rhs, homogeneous=True)
            st = res["status"]
            c4[st] = c4.get(st, 0) + 1
            if st == "SAT":
                summary["sat_candidates"].append({"family": "q3_fwd_pt", "lag": lag, "mode": mode, "n_used": res["n_used"], "bijs": len(res["bijections"])})
    summary["q3_fwd_pt_autokey"] = c4

    # 5. Q2 CT-Autokey: {STD, KRYPTOS} x {fwd, rev} x L=1..21 x 3 modes = 252 settings (ALL 26! CT alphabets)
    c5: dict[str, int] = {}
    for alpha_name, pt_alpha in [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]:
        for rev in (False, True):
            for lag in range(1, 22):
                for mode in ("Vig", "Beau", "VarBeau"):
                    rows, rhs = build_q2_ct_autokey_eqs(K4_CIPHERTEXT, CRIB_CHARS, lag, mode, pt_alpha, reverse=rev)
                    res = solve_system_z26(rows, rhs, homogeneous=False)
                    st = res["status"]
                    c5[st] = c5.get(st, 0) + 1
                    if st == "SAT":
                        summary["sat_candidates"].append({"family": "q2_ct", "pt_alpha": alpha_name, "rev": rev, "lag": lag, "mode": mode, "bijs": len(res["bijections"])})
    summary["q2_ct_autokey"] = c5

    # 6. Q1 CT-Autokey: {STD, KRYPTOS} x {fwd, rev} x L=1..21 x 3 modes = 252 settings (ALL 26! PT alphabets)
    c6 = {"SAT": 0, "UNSAT": 0}
    for alpha_name, ct_alpha in [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]:
        for rev in (False, True):
            for lag in range(1, 22):
                for mode in ("Vig", "Beau", "VarBeau"):
                    ok = check_q1_ct_autokey(K4_CIPHERTEXT, CRIB_CHARS, lag, mode, ct_alpha, reverse=rev)
                    if ok:
                        c6["SAT"] += 1
                        summary["sat_candidates"].append({"family": "q1_ct", "ct_alpha": alpha_name, "rev": rev, "lag": lag, "mode": mode})
                    else:
                        c6["UNSAT"] += 1
    summary["q1_ct_autokey"] = c6

    summary["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return summary


if __name__ == "__main__":
    run_blind_positive_controls()
    res = run_k4_exact_sweep()
    (HERE / "k4_quagmire_autokey_exact_results.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
