"""Exact algebraic solvers for 2x2 Linear & Affine Hill over Z_{2m} (primary: Z_26)
with an ARBITRARY secret letter-numbering bijection pi: Sigma -> Z_{2m}
(same bijection for plaintext and ciphertext).

Decryption-direction formulation (exact for partial / mixed boundary cribs):
    pi(P_i) == A_{r,0} * pi(C_0) + A_{r,1} * pi(C_1) + b_r  (mod 2m)
where (C_0, C_1) is the full 2-letter ciphertext block containing position i,
r = (i - align) % 2 in {0, 1}, A = M^{-1} in GL_2(Z_{2m}), b = -A v in Z_{2m}^2.
Unknown plaintext in a mixed boundary block is NEVER supplied as truth.

Modules:
  1. Mod-2 exact Gaussian elimination with UNSAT certificate (minimal XOR-collision
     or exact parity-balance proof), exact balanced solution counting (splitting
     isolated unconstrained letters), and exact projected predictive domains.
  2. Mod-m (m=13 for Z_26, m=3 for Z_6) exact exhaustive linear-algebraic solver
     over ALL matrices A_m in GL_2(Z_m), treating b_0, b_1 as linear unknowns,
     with exact multiplicity-2 check and gauge-symmetry factoring.
  3. Exact CRT coupling: given multiplicity-2 pi_m (partitioning Sigma into m pairs
     {(x_r, y_r)}), couples to pi_2 via the m GF(2) linear equations
     pi_2(x_r) ^ pi_2(y_r) = 1 (which automatically enforce balance = m), then
     reconstructs (pi, M, v, A, b) over Z_{2m} and runs full roundtrip verification.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

K4_CT = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
K4_CRIBS: list[tuple[int, str]] = (
    [(21 + i, ch) for i, ch in enumerate("EASTNORTHEAST")]
    + [(63 + i, ch) for i, ch in enumerate("BERLINCLOCK")]
)
K4_BC_CRIBS: list[tuple[int, str]] = [(63 + i, ch) for i, ch in enumerate("BERLINCLOCK")]
K4_ENE_CRIBS: list[tuple[int, str]] = [(21 + i, ch) for i, ch in enumerate("EASTNORTHEAST")]


def inv_mod(a: int, mod: int) -> int:
    return pow(a % mod, -1, mod)


def mat2_det(M: tuple[tuple[int, int], tuple[int, int]], mod: int) -> int:
    return (M[0][0] * M[1][1] - M[0][1] * M[1][0]) % mod


def mat2_inv(M: tuple[tuple[int, int], tuple[int, int]], mod: int) -> tuple[tuple[int, int], tuple[int, int]]:
    d = mat2_det(M, mod)
    di = inv_mod(d, mod)
    return (
        ((M[1][1] * di) % mod, (-M[0][1] * di) % mod),
        ((-M[1][0] * di) % mod, (M[0][0] * di) % mod),
    )


def enumerate_gl2(mod: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Enumerate all invertible 2x2 matrices over Z_mod (for prime mod)."""
    out = []
    for a in range(mod):
        for b in range(mod):
            for c in range(mod):
                for d in range(mod):
                    if math.gcd((a * d - b * c) % mod, mod) == 1:
                        out.append(((a, b), (c, d)))
    return out


def extract_decryption_equations(
    ct: list[int],
    cribs: list[tuple[int, int]],
    align: int,
    cbc: bool = False,
) -> list[dict[str, int]]:
    """Extract safe decryption-direction equations for all crib positions that
    fall inside a full 2-letter ciphertext block under `align in {0, 1}`.
    If `cbc=True`, requires block index >= 1 (so previous CT block C_{t-1} is
    known and IV-independent): pi(P_i) + pi(C_{i-2}) == A_{r,0} pi(C_0) + A_{r,1} pi(C_1) + b_r.
    """
    N = len(ct)
    eqs: list[dict[str, int]] = []
    for pos, p_ch in cribs:
        if pos < align:
            continue
        blk = (pos - align) // 2
        if cbc and blk < 1:
            continue
        i0 = align + 2 * blk
        i1 = i0 + 1
        if i1 >= N:
            continue
        row = (pos - align) % 2
        d: dict[str, int] = {
            "pos": pos,
            "row": row,
            "p": p_ch,
            "c0": ct[i0],
            "c1": ct[i1],
            "i0": i0,
            "i1": i1,
        }
        if cbc:
            d["c_prev"] = ct[pos - 2]
        eqs.append(d)
    return eqs


def encrypt_2x2_hill_cbc(
    pt: list[int],
    pi: list[int],
    M: tuple[tuple[int, int], tuple[int, int]],
    v: tuple[int, int],
    iv: tuple[int, int],
    align: int,
    mod: int,
    unpaired_mode: str = "identity",
) -> list[int]:
    """2x2 Affine Hill-CBC encryption over Z_mod with secret bijection pi:
      C_t = M * (P_t + C_{t-1}) + v (mod mod),  C_{-1} = iv.
    Unpaired boundary char passes through unchanged (`identity`).
    """
    inv_pi = [0] * mod
    for ch, val in enumerate(pi):
        inv_pi[val] = ch
    N = len(pt)
    ct = list(pt)
    prev0, prev1 = iv
    for i0 in range(align, N - 1, 2):
        x0 = (pi[pt[i0]] + prev0) % mod
        x1 = (pi[pt[i0 + 1]] + prev1) % mod
        y0 = (M[0][0] * x0 + M[0][1] * x1 + v[0]) % mod
        y1 = (M[1][0] * x0 + M[1][1] * x1 + v[1]) % mod
        ct[i0] = inv_pi[y0]
        ct[i0 + 1] = inv_pi[y1]
        prev0, prev1 = y0, y1
    if unpaired_mode != "identity":
        raise ValueError(f"Unsupported unpaired_mode: {unpaired_mode}")
    return ct


def decrypt_2x2_hill_cbc(
    ct: list[int],
    pi: list[int],
    A: tuple[tuple[int, int], tuple[int, int]],
    b: tuple[int, int],
    iv: tuple[int, int],
    align: int,
    mod: int,
    unpaired_mode: str = "identity",
) -> list[int]:
    """2x2 Affine Hill-CBC decryption over Z_mod:
      P_t = A * C_t - C_{t-1} + b (mod mod),  C_{-1} = iv.
    """
    inv_pi = [0] * mod
    for ch, val in enumerate(pi):
        inv_pi[val] = ch
    N = len(ct)
    pt = list(ct)
    prev0, prev1 = iv
    for i0 in range(align, N - 1, 2):
        y0, y1 = pi[ct[i0]], pi[ct[i0 + 1]]
        x0 = (A[0][0] * y0 + A[0][1] * y1 + b[0] - prev0) % mod
        x1 = (A[1][0] * y0 + A[1][1] * y1 + b[1] - prev1) % mod
        pt[i0] = inv_pi[x0]
        pt[i0 + 1] = inv_pi[x1]
        prev0, prev1 = y0, y1
    if unpaired_mode != "identity":
        raise ValueError(f"Unsupported unpaired_mode: {unpaired_mode}")
    return pt


def encrypt_2x2_hill(
    pt: list[int],
    pi: list[int],
    M: tuple[tuple[int, int], tuple[int, int]],
    v: tuple[int, int],
    align: int,
    mod: int,
    unpaired_mode: str = "identity",
) -> list[int]:
    """Encrypt `pt` using secret bijection `pi` (char -> Z_mod), 2x2 matrix M,
    shift v, alignment `align in {0, 1}`, and explicit unpaired-char convention
    (`identity`: unpaired boundary char passes through unchanged).
    """
    inv_pi = [0] * mod
    for ch, val in enumerate(pi):
        inv_pi[val] = ch
    N = len(pt)
    ct = list(pt)
    for i0 in range(align, N - 1, 2):
        x0, x1 = pi[pt[i0]], pi[pt[i0 + 1]]
        y0 = (M[0][0] * x0 + M[0][1] * x1 + v[0]) % mod
        y1 = (M[1][0] * x0 + M[1][1] * x1 + v[1]) % mod
        ct[i0] = inv_pi[y0]
        ct[i0 + 1] = inv_pi[y1]
    if unpaired_mode != "identity":
        raise ValueError(f"Unsupported unpaired_mode: {unpaired_mode}")
    return ct


def decrypt_2x2_hill(
    ct: list[int],
    pi: list[int],
    A: tuple[tuple[int, int], tuple[int, int]],
    b: tuple[int, int],
    align: int,
    mod: int,
    unpaired_mode: str = "identity",
) -> list[int]:
    inv_pi = [0] * mod
    for ch, val in enumerate(pi):
        inv_pi[val] = ch
    N = len(ct)
    pt = list(ct)
    for i0 in range(align, N - 1, 2):
        y0, y1 = pi[ct[i0]], pi[ct[i0 + 1]]
        x0 = (A[0][0] * y0 + A[0][1] * y1 + b[0]) % mod
        x1 = (A[1][0] * y0 + A[1][1] * y1 + b[1]) % mod
        pt[i0] = inv_pi[x0]
        pt[i0 + 1] = inv_pi[x1]
    if unpaired_mode != "identity":
        raise ValueError(f"Unsupported unpaired_mode: {unpaired_mode}")
    return pt


# ---------------------------------------------------------------------------
# 1. Exact GF(2) Gaussian Elimination with UNSAT Certificate + Balanced Count
# ---------------------------------------------------------------------------

def solve_gf2_system_with_cert(
    rows_mask: list[int],
    rhs_bits: list[int],
    n_vars: int,
) -> dict[str, Any]:
    """Exact Gaussian elimination over GF(2) on `rows_mask[k] * x = rhs_bits[k]`.
    Tracks bitmask of original equation indices so UNSAT returns an exact
    minimal XOR-collision certificate.
    """
    n_eq = len(rows_mask)
    piv_row: dict[int, tuple[int, int, int]] = {}  # col -> (mask, rhs, orig_eq_mask)

    for eq_i in range(n_eq):
        m = rows_mask[eq_i]
        r = rhs_bits[eq_i] & 1
        src = 1 << eq_i
        while m:
            col = (m & -m).bit_length() - 1
            if col in piv_row:
                pm, pr, psrc = piv_row[col]
                m ^= pm
                r ^= pr
                src ^= psrc
            else:
                piv_row[col] = (m, r, src)
                break
        else:
            if r == 1:
                cert_indices = [k for k in range(n_eq) if (src >> k) & 1]
                return {
                    "consistent": False,
                    "rank": len(piv_row),
                    "unsat_cert_eq_indices": cert_indices,
                }

    # Back-substitute to RREF
    piv_cols = sorted(piv_row.keys())
    rref: dict[int, tuple[int, int]] = {c: (piv_row[c][0], piv_row[c][1]) for c in piv_cols}
    for c in reversed(piv_cols):
        cm, cr = rref[c]
        for c2 in piv_cols:
            if c2 < c:
                m2, r2 = rref[c2]
                if (m2 >> c) & 1:
                    rref[c2] = (m2 ^ cm, r2 ^ cr)

    piv_set = set(piv_cols)
    free_cols = [c for c in range(n_vars) if c not in piv_set]

    # Particular solution (all free vars = 0)
    x0 = 0
    for c in piv_cols:
        if rref[c][1]:
            x0 |= (1 << c)

    # Nullspace basis vectors (one per free variable)
    basis: list[int] = []
    for fc in free_cols:
        vec = 1 << fc
        for c in piv_cols:
            if (rref[c][0] >> fc) & 1:
                vec |= (1 << c)
        basis.append(vec)

    return {
        "consistent": True,
        "rank": len(piv_cols),
        "nullity": len(free_cols),
        "x0": x0,
        "basis": basis,
        "piv_cols": piv_cols,
        "free_cols": free_cols,
    }


def analyze_mod2_class(
    eqs: list[dict[str, int]],
    A2: tuple[tuple[int, int], tuple[int, int]],
    b2: tuple[int, int],
    alphabet_size: int,
    extra_gf2_rows: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Exact mod-2 analysis for a fixed (A2, b2):
      - Consistency + minimal XOR-collision certificate if inconsistent
      - Exact count of balanced solutions (Hamming weight == alphabet_size // 2)
      - Exact projected bit domain per letter (forced 0, forced 1, or {0,1})
      - Splits isolated free letters (not touched by any equation) to stay exact
        and fast even for partial-crib (BC-only) systems.
    """
    half = alphabet_size // 2
    rows_mask: list[int] = []
    rhs_bits: list[int] = []
    for eq in eqs:
        r = eq["row"]
        m = 0
        m ^= (1 << eq["p"])
        if "c_prev" in eq:
            m ^= (1 << eq["c_prev"])
        if A2[r][0]:
            m ^= (1 << eq["c0"])
        if A2[r][1]:
            m ^= (1 << eq["c1"])
        rows_mask.append(m)
        rhs_bits.append(b2[r] & 1)

    if extra_gf2_rows:
        for em, er in extra_gf2_rows:
            rows_mask.append(em)
            rhs_bits.append(er & 1)

    sol = solve_gf2_system_with_cert(rows_mask, rhs_bits, alphabet_size)
    if not sol["consistent"]:
        return {
            "status": "UNSAT_LINEAR",
            "rank": sol["rank"],
            "nullity": alphabet_size - sol["rank"],
            "balanced_count": 0,
            "unsat_cert_eq_indices": sol["unsat_cert_eq_indices"],
            "forced_0": [],
            "forced_1": [],
            "free_bits": [],
        }

    x0 = sol["x0"]
    basis = sol["basis"]
    # Separate isolated unit-vector basis elements (letters untouched by all equations)
    iso_vars: list[int] = []
    act_basis: list[int] = []
    for v in basis:
        if v.bit_count() == 1:
            iso_vars.append(v.bit_length() - 1)
        else:
            act_basis.append(v)

    k_iso = len(iso_vars)
    d_act = len(act_basis)
    assert d_act <= 20, f"Active mod-2 nullity too large for exact enumeration: {d_act}"

    # Gray-code / direct enumeration over 2^{d_act} active assignments
    n_act = 1 << d_act
    # Precompute active vectors via Gray code for speed
    total_balanced = 0
    letter_one_counts = [0] * alphabet_size
    iso_set = set(iso_vars)

    cur = x0
    for step in range(n_act):
        if step > 0:
            # Flip bit corresponding to trailing zeros of step
            tz = (step & -step).bit_length() - 1
            cur ^= act_basis[tz]
        w_act = cur.bit_count()
        need_iso = half - w_act
        if 0 <= need_iso <= k_iso:
            ways = math.comb(k_iso, need_iso)
            total_balanced += ways
            # Accumulate active letters set to 1
            tmp = cur
            while tmp:
                lsb = tmp & -tmp
                letter_one_counts[lsb.bit_length() - 1] += ways
                tmp ^= lsb
            # Accumulate isolated letters (by symmetry each is 1 in comb(k_iso-1, need_iso-1) ways)
            if need_iso > 0:
                ways_iso_1 = math.comb(k_iso - 1, need_iso - 1)
                for iv in iso_vars:
                    letter_one_counts[iv] += ways_iso_1

    if total_balanced == 0:
        return {
            "status": "UNSAT_BALANCE",
            "rank": sol["rank"],
            "nullity": sol["nullity"],
            "k_isolated": k_iso,
            "d_active": d_act,
            "balanced_count": 0,
            "forced_0": [],
            "forced_1": [],
            "free_bits": [],
        }

    forced_0 = [c for c in range(alphabet_size) if letter_one_counts[c] == 0]
    forced_1 = [c for c in range(alphabet_size) if letter_one_counts[c] == total_balanced]
    free_bits = [c for c in range(alphabet_size) if 0 < letter_one_counts[c] < total_balanced]
    return {
        "status": "SAT_MOD2",
        "rank": sol["rank"],
        "nullity": sol["nullity"],
        "k_isolated": k_iso,
        "d_active": d_act,
        "balanced_count": total_balanced,
        "forced_0": forced_0,
        "forced_1": forced_1,
        "free_bits": free_bits,
        "letter_prob_1": [round(letter_one_counts[c] / total_balanced, 6) for c in range(alphabet_size)],
    }


# ---------------------------------------------------------------------------
# 2. Exact GF(m) Linear Algebra (m=13 for Z_26, m=3 for Z_6) & Coupled CRT
# ---------------------------------------------------------------------------

def gf_nullspace_mod_p(mat: np.ndarray, p: int) -> tuple[int, np.ndarray]:
    """Exact RREF nullspace basis of `mat` (shape E x V) over GF(p).
    Returns (rank, basis) where `basis` has shape (nullity, V) over {0..p-1}.
    """
    A = (mat % p).astype(np.int64).copy()
    E, V = A.shape
    piv_cols: list[int] = []
    r = 0
    for c in range(V):
        if r >= E:
            break
        piv = -1
        for i in range(r, E):
            if A[i, c] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        inv_v = pow(int(A[r, c]), -1, p)
        A[r] = (A[r] * inv_v) % p
        for i in range(E):
            if i != r and A[i, c] != 0:
                A[i] = (A[i] - A[i, c] * A[r]) % p
        piv_cols.append(c)
        r += 1

    piv_set = set(piv_cols)
    free_cols = [c for c in range(V) if c not in piv_set]
    basis = np.zeros((len(free_cols), V), dtype=np.int64)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for row_i, pc in enumerate(piv_cols):
            if A[row_i, fc] != 0:
                basis[idx, pc] = (p - A[row_i, fc]) % p
    return len(piv_cols), basis


def build_gfm_matrix(
    eqs: list[dict[str, int]],
    Am: tuple[tuple[int, int], tuple[int, int]],
    alphabet_size: int,
    m: int,
    affine: bool,
) -> np.ndarray:
    """Build homogeneous linear system over GF(m):
      pi_m(p) - A_{r,0} pi_m(c0) - A_{r,1} pi_m(c1) - b_r == 0 (mod m)
    Variables: 0..alphabet_size-1 are pi_m(ch); if affine, alphabet_size is b_0,
    alphabet_size+1 is b_1.
    """
    V = alphabet_size + (2 if affine else 0)
    M = np.zeros((len(eqs), V), dtype=np.int64)
    for i, eq in enumerate(eqs):
        r = eq["row"]
        M[i, eq["p"]] = (M[i, eq["p"]] + 1) % m
        if "c_prev" in eq:
            M[i, eq["c_prev"]] = (M[i, eq["c_prev"]] + 1) % m
        M[i, eq["c0"]] = (M[i, eq["c0"]] - Am[r][0]) % m
        M[i, eq["c1"]] = (M[i, eq["c1"]] - Am[r][1]) % m
        if affine:
            M[i, alphabet_size + r] = (M[i, alphabet_size + r] - 1) % m
    return M


def check_pi_m_coupling_to_mod2(
    pi_m: np.ndarray,
    eqs: list[dict[str, int]],
    alphabet_size: int,
    m: int,
    affine: bool,
    gl2_mod2: list[tuple[tuple[int, int], tuple[int, int]]],
) -> list[dict[str, Any]]:
    """Given a multiplicity-2 `pi_m` (length 2m, each residue 0..m-1 appears twice),
    check EXACT coupling to ALL valid (A_2, b_2) mod 2 via the m GF(2) pairing
    equations pi_2(x_r) ^ pi_2(y_r) = 1. Returns list of coupled witnesses.
    """
    buckets: list[list[int]] = [[] for _ in range(m)]
    for ch, val in enumerate(pi_m.tolist()):
        buckets[val].append(ch)
    if any(len(b) != 2 for b in buckets):
        return []

    pair_rows = [((1 << b[0]) | (1 << b[1]), 1) for b in buckets]
    b2_list = [(0, 0), (0, 1), (1, 0), (1, 1)] if affine else [(0, 0)]
    witnesses: list[dict[str, Any]] = []
    for A2 in gl2_mod2:
        for b2 in b2_list:
            # Build combined GF(2) system: crib equations + m pairing equations
            rows_mask: list[int] = []
            rhs_bits: list[int] = []
            for eq in eqs:
                r = eq["row"]
                mask = (1 << eq["p"])
                if "c_prev" in eq:
                    mask ^= (1 << eq["c_prev"])
                if A2[r][0]:
                    mask ^= (1 << eq["c0"])
                if A2[r][1]:
                    mask ^= (1 << eq["c1"])
                rows_mask.append(mask)
                rhs_bits.append(b2[r] & 1)
            for pm, pr in pair_rows:
                rows_mask.append(pm)
                rhs_bits.append(pr)
            sol = solve_gf2_system_with_cert(rows_mask, rhs_bits, alphabet_size)
            if sol["consistent"]:
                # Extract one concrete pi_2 (x0 is already guaranteed balanced by pair_rows!)
                x0 = sol["x0"]
                pi_2 = [(x0 >> c) & 1 for c in range(alphabet_size)]
                witnesses.append({
                    "A2": A2,
                    "b2": b2,
                    "pi_2": pi_2,
                    "mod2_coupled_nullity": sol["nullity"],
                })
    return witnesses


def crt_combine_2_m(x2: int, xm: int, m: int) -> int:
    """Combine x == x2 (mod 2) and x == xm (mod m) for odd m -> Z_{2m}."""
    if (xm & 1) == (x2 & 1):
        return xm % (2 * m)
    return (xm + m) % (2 * m)


def reconstruct_z2m_witness(
    pi_2: list[int],
    pi_m: list[int],
    A2: tuple[tuple[int, int], tuple[int, int]],
    Am: tuple[tuple[int, int], tuple[int, int]],
    b2: tuple[int, int],
    bm: tuple[int, int],
    m: int,
) -> dict[str, Any]:
    mod = 2 * m
    pi = [crt_combine_2_m(p2, pm, m) for p2, pm in zip(pi_2, pi_m)]
    A = (
        (crt_combine_2_m(A2[0][0], Am[0][0], m), crt_combine_2_m(A2[0][1], Am[0][1], m)),
        (crt_combine_2_m(A2[1][0], Am[1][0], m), crt_combine_2_m(A2[1][1], Am[1][1], m)),
    )
    b = (crt_combine_2_m(b2[0], bm[0], m), crt_combine_2_m(b2[1], bm[1], m))
    M = mat2_inv(A, mod)
    v = (
        (-(M[0][0] * b[0] + M[0][1] * b[1])) % mod,
        (-(M[1][0] * b[0] + M[1][1] * b[1])) % mod,
    )
    return {"pi": pi, "M": M, "v": v, "A": A, "b": b}


def search_mult2_in_gfm_nullspace(
    basis: np.ndarray,
    Am: tuple[tuple[int, int], tuple[int, int]],
    alphabet_size: int,
    m: int,
    affine: bool,
    touched_letters: set[int] | None = None,
    max_enum_dim: int = 4,
    cbc: bool = False,
) -> dict[str, Any]:
    """Search the GF(m) nullspace `basis` (shape d x V) for vectors whose first
    `alphabet_size` coordinates (`pi_m`) have exact multiplicity 2 on every
    residue 0..m-1.

    Uses exact gauge factoring:
      - If `affine=True`, the constant shift `pi_m -> pi_m + 1` is always a
        gauge symmetry (we quotient out the constant-shift direction if present).
      - Global nonzero scaling `pi_m -> c * pi_m` (`c in Z_m*`) preserves
        multiplicity-2, so we fix the first non-zero coordinate in the reduced
        basis to `1` (reducing search by factor `m - 1` losslessly!).
      - Truly untouched letters (not appearing in any equation) are split out
        safely because they are unconstrained in BOTH GF(2) and GF(m).
    """
    d, V = basis.shape

    # Identify truly isolated letters (unit vectors in basis AND not in touched_letters)
    iso_indices: list[int] = []
    act_row_indices: list[int] = []
    for r in range(d):
        if np.count_nonzero(basis[r]) == 1:
            col = int(np.nonzero(basis[r])[0][0])
            if col < alphabet_size and (touched_letters is None or col not in touched_letters):
                iso_indices.append(col)
                continue
        act_row_indices.append(r)

    act_basis = basis[act_row_indices]  # (d_act, V)
    act_letters = [c for c in range(alphabet_size) if c not in set(iso_indices)]
    n_iso = len(iso_indices)

    # Quotient out the EXACT constant-shift gauge u_const in affine mode:
    # u_const[c] = 1 for all active letters c, u_const[b_r] = (1 - Am[r][0] - Am[r][1]) % m.
    # Subtracting v[c0] * u_const from every basis row maps ker(M) -> ker(M)/span(u_const)
    # while preserving exact multiplicity-2 orbits!
    red_basis = act_basis.copy()
    if affine and len(act_letters) > 0 and len(red_basis) > 0:
        u_const = np.zeros(V, dtype=np.int64)
        for c in act_letters:
            u_const[c] = 1
        lhs_coeff = 2 if cbc else 1
        u_const[alphabet_size] = (lhs_coeff - Am[0][0] - Am[0][1]) % m
        u_const[alphabet_size + 1] = (lhs_coeff - Am[1][0] - Am[1][1]) % m
        c0 = act_letters[0]
        shifted = (red_basis - red_basis[:, c0 : c0 + 1] * u_const[None, :]) % m
        # Row-reduce `shifted` to remove linear dependence (exact dimension drops by 1)
        A_tmp = shifted.copy()
        R_sh, C_sh = A_tmp.shape
        kept_rows: list[np.ndarray] = []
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
            kept_rows.append(A_tmp[r_idx].copy())
            r_idx += 1
        red_basis = np.array(kept_rows, dtype=np.int64).reshape(len(kept_rows), V)

    # Remove any basis rows that are zero on all active letters (pure b_0/b_1 gauge if any)
    pure_b_rows = []
    non_b_rows = []
    for i in range(len(red_basis)):
        if np.any(red_basis[i, act_letters] != 0):
            non_b_rows.append(red_basis[i])
        else:
            pure_b_rows.append(red_basis[i])

    d_eff = len(non_b_rows)
    if d_eff == 0:
        # Only constant pi_m on active letters -> impossible if len(act_letters) > 2
        if len(act_letters) > 2:
            return {"status": "UNSAT_MULT2_TRIVIAL", "d_eff": 0, "n_iso": n_iso, "mult2_candidates": []}

    # Projective enumeration (modulo Z_m* scaling): total projective points = (m^{d_eff} - 1) / (m - 1)
    if d_eff > max_enum_dim:
        return {"status": "UNRESOLVED_HIGH_NULLITY", "d_eff": d_eff, "n_iso": n_iso, "mult2_candidates": []}

    B_mat = np.array(non_b_rows, dtype=np.int64)  # (d_eff, V)
    B_act = B_mat[:, act_letters]  # (d_eff, n_act)
    n_act = len(act_letters)
    cands: list[tuple[np.ndarray, tuple[int, int]]] = []

    # Enumerate projective coordinates: leading nonzero coeff == 1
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
        # Vectorized max-multiplicity <= 2 filter over active letters!
        # Count occurrences of each residue 0..m-1 per row
        for idx in range(len(vecs)):
            counts = np.bincount(vecs_act[idx], minlength=m)
            if int(counts.max()) <= 2:
                # Valid on active letters! Complete isolated letters with missing residues (exact multiplicity 2)
                full_pi = vecs[idx, :alphabet_size].copy()
                missing: list[int] = []
                for res_v in range(m):
                    need = 2 - int(counts[res_v])
                    missing.extend([res_v] * need)
                assert len(missing) == n_iso
                for iso_c, mv in zip(iso_indices, missing):
                    full_pi[iso_c] = mv
                bm = (int(vecs[idx, alphabet_size]), int(vecs[idx, alphabet_size + 1])) if affine else (0, 0)
                cands.append((full_pi, bm))

    if not cands:
        return {"status": "UNSAT_MULT2", "d_eff": d_eff, "n_iso": n_iso, "mult2_candidates": []}
    return {"status": "SAT_MULT2", "d_eff": d_eff, "n_iso": n_iso, "mult2_candidates": cands}
