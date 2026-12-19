"""Experiment H54: K3-Style Double 90-deg Matrix Rotations (N in {96,98,99,100})
x 2x2 & 3x3 Hill / Affine Hill (Exact GF(2)/GF(13) CRT), plus 6x6 Four-Square &
6x6 Two-Square (A-Z + 0-9) and Arbitrary 6x6 Two-Square Graph Component Bound.

Two concrete matrix/polygraphic gaps closed:
  Part A — K3-Style Double Matrix Rotations x 2x2 & 3x3 Hill / Affine Hill:
    * Lengths N in {96, 98, 99, 100}, all nontrivial factor pairs (r, c) with r,c >= 2,
      pad/drop at start or end, CW & CCW for both rotations (plus single rotations
      and identity, and inverses of all resulting 97-char permutations).
    * Alphabets: STD, KRYPTOS, HILL (make_keyed_alphabet("HILL")).
    * Both composition orders: Hill->Rot and Rot->Hill.
    * Block sizes m in {2, 3}, all offsets 0..m-1, both Linear Hill and Affine Hill.
    * Exact CRT linear algebra over GF(2) and GF(13) on all 24 cribs (row-by-row
      decryption matrix B = A^{-1} and shift d = -A^{-1} b) to prove whether ANY
      invertible 2x2 or 3x3 Hill / Affine Hill matrix mod 26 exists.

  Part B — 6x6 Four-Square & 6x6 Two-Square (A-Z + 0-9):
    * 20 distinct Kryptos-themed 6x6 squares (STD, KRYPTOS, + 18 Kryptos keywords)
      -> 400 ordered pairs x offset in {0, 1}:
        - 6x6 Four-Square (base = STD and base = KRYPTOS)
        - 6x6 Two-Square (Horizontal standard, Horizontal same-row-identity,
          Horizontal swapped, Vertical standard, Vertical swapped)
    * Exact graph connected-component bound for ARBITRARY 6x6 Two-Square grids
      (max component size <= 6 required for any 6x6 grid) across offset = 0, 1,
      plus bipartite row/column component check for 6x6 Two-Square & Four-Square.

Pure cryptanalysis only.
"""

from __future__ import annotations

from collections import defaultdict, deque
import sys
import time
from pathlib import Path

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS: list[int] = sorted(CRIB_CHARS.keys())
assert len(CRIB_POS) == 24
CRIB_PT: list[str] = [CRIB_CHARS[i] for i in CRIB_POS]

INV13: list[int] = [0] + [pow(x, -1, 13) for x in range(1, 13)]


# =============================================================================
# Part A Helpers: K3-Style Double 90-deg Matrix Rotations
# =============================================================================


def _factor_pairs(n: int) -> list[tuple[int, int]]:
    """All nontrivial factor pairs (rows, cols) with rows >= 2 and cols >= 2."""
    return [(r, n // r) for r in range(2, n) if n % r == 0]


def _rot_perm(rows: int, cols: int, cw: bool) -> list[int]:
    """Return index permutation for a 90-deg CW or CCW rotation of a rows x cols grid.

    out[k] = src index in 0..rows*cols-1.
    """
    out: list[int] = []
    if cw:
        # New grid is cols x rows: new[c][r] = old[rows - 1 - r][c]
        for c in range(cols):
            for r in range(rows):
                out.append((rows - 1 - r) * cols + c)
    else:
        # CCW: new grid is cols x rows: new[c][r] = old[r][cols - 1 - c]
        for c in range(cols):
            for r in range(rows):
                out.append(r * cols + (cols - 1 - c))
    return out


def _compose(p2: list[int], p1: list[int]) -> list[int]:
    """Compose two permutations: out[i] = p1[p2[i]]."""
    return [p1[idx] for idx in p2]


def _invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for dst, src in enumerate(p):
        inv[src] = dst
    return tuple(inv)


def _apply_to_97(perm_n: list[int], n: int, pad_start: int) -> tuple[int, ...]:
    """Map an n-element rotation permutation to a 97-char permutation.

    For n == 96:
      - pad_start == 1: index 0 fixed (dropped from rotation), indices 1..96 rotated.
      - pad_start == 0: indices 0..95 rotated, index 96 fixed.
    For n in {98, 99, 100}:
      - pad_start sentinel pads (-1) placed at start and (n - 97 - pad_start) at end,
        rotated, then stripped.
    """
    if n == 96:
        if pad_start == 1:
            return (0,) + tuple(idx + 1 for idx in perm_n)
        return tuple(perm_n) + (96,)

    k_end = (n - 97) - pad_start
    arr = [-1] * pad_start + list(range(97)) + [-1] * k_end
    rotated = [arr[idx] for idx in perm_n]
    stripped = tuple(x for x in rotated if x != -1)
    assert len(stripped) == 97
    return stripped


def generate_k3_rot_perms() -> tuple[list[tuple[int, ...]], dict[str, int]]:
    """Generate all deduplicated 97-char permutations from K3-style single & double
    90-deg rotations for N in {96, 98, 99, 100}, pad/drop start & end (plus split
    start/end padding for N=99,100), CW/CCW, including identity and all inverses.
    """
    seen: set[tuple[int, ...]] = set()
    perms: list[tuple[int, ...]] = []
    stats = {"raw_configs": 0, "unique_with_inv": 0}

    def add(p: tuple[int, ...]) -> None:
        if p not in seen:
            seen.add(p)
            perms.append(p)
        inv = _invert_perm(p)
        if inv not in seen:
            seen.add(inv)
            perms.append(inv)

    # Identity
    add(tuple(range(97)))
    stats["raw_configs"] += 1

    for n in (96, 98, 99, 100):
        fps = _factor_pairs(n)
        singles = [_rot_perm(r, c, cw) for (r, c) in fps for cw in (True, False)]
        pad_starts = [0, 1] if n == 96 else list(range(n - 97 + 1))
        # Single rotations
        for p1 in singles:
            for ps in pad_starts:
                stats["raw_configs"] += 1
                add(_apply_to_97(p1, n, ps))
        # Double rotations
        for p1 in singles:
            for p2 in singles:
                comp = _compose(p2, p1)
                for ps in pad_starts:
                    stats["raw_configs"] += 1
                    add(_apply_to_97(comp, n, ps))

    stats["unique_with_inv"] = len(perms)
    return perms, stats


# =============================================================================
# Part A Helpers: Exact GF(2) & GF(13) Linear Algebra for Hill / Affine Hill
# =============================================================================


def _gf2_consistent_and_solve(
    rows: list[tuple[int, ...]], rhs: list[int], d: int
) -> tuple[bool, list[int], list[list[int]]]:
    """Exact Gaussian elimination over GF(2) using bitmasks.

    Returns (consistent, particular_sol, nullspace_basis).
    Fast path returns (False, [], []) immediately on contradiction.
    """
    pivots = [0] * d
    for vec, y in zip(rows, rhs):
        mask = 0
        for col in range(d):
            if vec[col] & 1:
                mask |= 1 << col
        if y & 1:
            mask |= 1 << d

        for col in range(d):
            if (mask >> col) & 1:
                p = pivots[col]
                if p:
                    mask ^= p
                else:
                    pivots[col] = mask
                    break
        else:
            if (mask >> d) & 1:
                return False, [], []

    # Back-substitute to RREF
    for col in range(d - 1, -1, -1):
        p = pivots[col]
        if not p:
            continue
        for higher in range(col):
            if (pivots[higher] >> col) & 1:
                pivots[higher] ^= p

    particular = [0] * d
    free_cols: list[int] = []
    for col in range(d):
        p = pivots[col]
        if p:
            particular[col] = (p >> d) & 1
        else:
            free_cols.append(col)

    basis: list[list[int]] = []
    for fc in free_cols:
        v = [0] * d
        v[fc] = 1
        for col in range(d):
            if pivots[col] and ((pivots[col] >> fc) & 1):
                v[col] = 1
        basis.append(v)

    return True, particular, basis


def _gf13_consistent_and_solve(
    rows: list[tuple[int, ...]], rhs: list[int], d: int
) -> tuple[bool, list[int], list[list[int]]]:
    """Exact Gaussian elimination over GF(13).

    Returns (consistent, particular_sol, nullspace_basis).
    """
    mat: list[list[int]] = [
        [vec[c] % 13 for c in range(d)] + [y % 13] for vec, y in zip(rows, rhs)
    ]
    n_rows = len(mat)
    pivot_cols: list[int] = []
    r = 0
    for c in range(d):
        piv = -1
        for i in range(r, n_rows):
            if mat[i][c] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            mat[r], mat[piv] = mat[piv], mat[r]
        inv = INV13[mat[r][c]]
        row_r = mat[r]
        for j in range(c, d + 1):
            row_r[j] = (row_r[j] * inv) % 13
        for i in range(n_rows):
            if i != r and mat[i][c] != 0:
                factor = mat[i][c]
                row_i = mat[i]
                for j in range(c, d + 1):
                    row_i[j] = (row_i[j] - factor * row_r[j]) % 13
        pivot_cols.append(c)
        r += 1

    # Check consistency in remaining rows
    for i in range(r, n_rows):
        if mat[i][d] != 0:
            return False, [], []

    piv_set = set(pivot_cols)
    free_cols = [c for c in range(d) if c not in piv_set]
    particular = [0] * d
    for row_idx, col in enumerate(pivot_cols):
        particular[col] = mat[row_idx][d]

    basis: list[list[int]] = []
    for fc in free_cols:
        v = [0] * d
        v[fc] = 1
        for row_idx, col in enumerate(pivot_cols):
            v[col] = (-mat[row_idx][fc]) % 13
        basis.append(v)

    return True, particular, basis


def _det_mod(mat: list[list[int]], mod: int) -> int:
    m = len(mat)
    if m == 2:
        return (mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]) % mod
    # m == 3
    a, b, c = mat[0]
    d, e, f = mat[1]
    g, h, i = mat[2]
    return (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)) % mod


def _has_invertible_in_space(
    parts: list[list[int]], bases: list[list[list[int]]], m: int, mod: int
) -> list[list[int]] | None:
    """Return one matrix W (m rows of length d) from the affine solution space
    whose leading m x m block has det != 0 (mod `mod`), or None if impossible.
    """
    # Fast path: all rows have unique solution
    if all(len(b) == 0 for b in bases):
        if _det_mod([row[:m] for row in parts], mod) != 0:
            return parts
        return None

    # Enumerate row choices (only happens in rare rank-deficient cases; cap safely)
    def enum_row(part: list[int], basis: list[list[int]]) -> list[list[int]]:
        res = [part]
        for bv in basis:
            nxt: list[list[int]] = []
            for cur in res:
                for coeff in range(mod):
                    nxt.append([(cur[j] + coeff * bv[j]) % mod for j in range(len(part))])
            res = nxt
        return res

    # If search space is small, enumerate exhaustively
    total_choices = 1
    for b in bases:
        total_choices *= mod ** len(b)
    if total_choices <= 50000:
        row_opts = [enum_row(parts[r], bases[r]) for r in range(m)]
        if m == 2:
            for r0 in row_opts[0]:
                for r1 in row_opts[1]:
                    if _det_mod([r0[:2], r1[:2]], mod) != 0:
                        return [r0, r1]
            return None
        for r0 in row_opts[0]:
            for r1 in row_opts[1]:
                for r2 in row_opts[2]:
                    if _det_mod([r0[:3], r1[:3], r2[:3]], mod) != 0:
                        return [r0, r1, r2]
        return None
    return parts  # Fallback indicator if underdetermined (should not happen with 24 cribs)


def _crt_matrix(w2: list[list[int]], w13: list[list[int]]) -> list[list[int]]:
    """Combine mod-2 and mod-13 matrices into mod-26 via CRT."""
    return [
        [(13 * w2[r][c] + 14 * w13[r][c]) % 26 for c in range(len(w2[r]))]
        for r in range(len(w2))
    ]


def _decrypt_hill_stream(
    nums: list[int], w26: list[list[int]], m: int, off: int, affine: bool
) -> list[int]:
    """Apply decryption matrix W = [B | d] (or B) to `nums` with block size m and offset off."""
    out = list(nums)
    n_len = len(nums)
    for start in range(off, n_len - m + 1, m):
        blk = nums[start : start + m]
        for r in range(m):
            row = w26[r]
            s = row[m] if affine else 0
            for c in range(m):
                s += row[c] * blk[c]
            out[start + r] = s % 26
    return out


def _solve_hill_system(
    in_nums: list[int],
    crib_targets: list[tuple[int, int]],
    m: int,
    off: int,
    affine: bool,
) -> tuple[bool, bool, list[list[int]] | None]:
    """Check if ANY invertible m x m Hill (or Affine Hill) decryption matrix satisfies
    all (pos, pt_val) in `crib_targets` where `pos` lies inside a full m-block.

    Returns (gf2_ok, invertible_mod26_ok, w26_or_none).
    """
    d = m + 1 if affine else m
    n_len = len(in_nums)
    lane_rows: list[list[tuple[int, ...]]] = [[] for _ in range(m)]
    lane_rhs: list[list[int]] = [[] for _ in range(m)]

    for pos, pt_val in crib_targets:
        if pos < off:
            continue
        b_start = off + ((pos - off) // m) * m
        if b_start + m > n_len:
            continue
        lane = (pos - off) % m
        if affine:
            vec = tuple(in_nums[b_start : b_start + m]) + (1,)
        else:
            vec = tuple(in_nums[b_start : b_start + m])
        lane_rows[lane].append(vec)
        lane_rhs[lane].append(pt_val)

    # 1. Exact GF(2) check across all m lanes
    parts2: list[list[int]] = []
    bases2: list[list[list[int]]] = []
    for lane in range(m):
        ok, part, basis = _gf2_consistent_and_solve(lane_rows[lane], lane_rhs[lane], d)
        if not ok:
            return False, False, None
        parts2.append(part)
        bases2.append(basis)

    w2 = _has_invertible_in_space(parts2, bases2, m, 2)
    if w2 is None:
        return False, False, None

    # 2. Exact GF(13) check across all m lanes
    parts13: list[list[int]] = []
    bases13: list[list[list[int]]] = []
    for lane in range(m):
        ok, part, basis = _gf13_consistent_and_solve(lane_rows[lane], lane_rhs[lane], d)
        if not ok:
            return True, False, None
        parts13.append(part)
        bases13.append(basis)

    w13 = _has_invertible_in_space(parts13, bases13, m, 13)
    if w13 is None:
        return True, False, None

    return True, True, _crt_matrix(w2, w13)


def _sanity_check_part_a(perms: list[tuple[int, ...]]) -> None:
    """Roundtrip self-test: inject a real invertible 2x2 and 3x3 Affine Hill + K3 double
    rotation in both Hill->Rot and Rot->Hill and verify exact recovery (24/24 cribs).
    """
    alpha = KRYPTOS_ALPHABET
    idx_of = {ch: i for i, ch in enumerate(alpha)}
    # Construct synthetic plaintext containing exact K4 cribs
    pt_chars = list(K4_CIPHERTEXT)  # filler
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    pt_nums = [idx_of[ch] for ch in pt_chars]
    perm = perms[min(42, len(perms) - 1)]
    inv_perm = _invert_perm(perm)

    # Test 2x2 invertible matrix A = [[3, 5], [1, 2]] (det=1), b = [7, 11]
    # and 3x3 invertible matrix A = [[1, 2, 3], [0, 1, 4], [5, 6, 0]] (det=1), b = [4, 9, 17]
    test_cases = [
        (2, 1, [[3, 5, 7], [1, 2, 11]]),
        (3, 2, [[1, 2, 3, 4], [0, 1, 4, 9], [5, 6, 0, 17]]),
    ]
    crib_pairs_hr = [(pos, idx_of[CRIB_CHARS[pos]]) for pos in CRIB_POS]
    crib_pairs_rh = [(inv_perm[pos], idx_of[CRIB_CHARS[pos]]) for pos in CRIB_POS]

    for m, off, a_aug in test_cases:
        # Encrypt Hill->Rot: U = Hill(P), C = Rot(U) where C[i] = U[perm[i]]
        u = _decrypt_hill_stream(pt_nums, a_aug, m, off, affine=True)
        c_hr = [u[perm[i]] for i in range(97)]
        u_rec = [c_hr[inv_perm[i]] for i in range(97)]
        _, ok, w26 = _solve_hill_system(u_rec, crib_pairs_hr, m, off, affine=True)
        assert ok and w26 is not None, f"Sanity Hill->Rot failed for m={m}"
        pt_rec = _decrypt_hill_stream(u_rec, w26, m, off, affine=True)
        pt_str = "".join(alpha[x] for x in pt_rec)
        assert check_cribs(pt_str)[0] == 24, f"Sanity Hill->Rot crib mismatch for m={m}"

        # Encrypt Rot->Hill: V[j] = P[perm[j]] -> V[inv_perm[pos]] = P[pos], C = Hill(V)
        v = [pt_nums[perm[i]] for i in range(97)]
        c_rh = _decrypt_hill_stream(v, a_aug, m, off, affine=True)
        _, ok2, w26_2 = _solve_hill_system(c_rh, crib_pairs_rh, m, off, affine=True)
        assert ok2 and w26_2 is not None, f"Sanity Rot->Hill failed for m={m}"
        v_rec = _decrypt_hill_stream(c_rh, w26_2, m, off, affine=True)
        pt_rec2 = [v_rec[inv_perm[i]] for i in range(97)]
        pt_str2 = "".join(alpha[x] for x in pt_rec2)
        assert check_cribs(pt_str2)[0] == 24, f"Sanity Rot->Hill crib mismatch for m={m}"


def run_part_a() -> dict[str, object]:
    t0 = time.perf_counter()
    perms, perm_stats = generate_k3_rot_perms()
    _sanity_check_part_a(perms)

    alphabets: list[tuple[str, str]] = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
        ("HILL", make_keyed_alphabet("HILL")),
    ]

    tested = 0
    gf2_passed_affine = 0
    gf2_passed_linear = 0
    solutions: list[dict[str, object]] = []

    for alpha_name, alpha in alphabets:
        idx_of = {ch: i for i, ch in enumerate(alpha)}
        ct_nums = [idx_of[ch] for ch in K4_CIPHERTEXT]
        crib_vals = [idx_of[ch] for ch in CRIB_PT]
        crib_targets_hr = list(zip(CRIB_POS, crib_vals))

        for perm in perms:
            # Order 1: Hill -> Rot: U[i] = C[perm[i]]
            u_nums = [ct_nums[perm[i]] for i in range(97)]
            # Order 2: Rot -> Hill: V[pos_v] = P[pos] where pos_v = inv_perm[pos]
            # Note: since `perms` already contains every perm AND its inverse,
            # `perm[pos]` ranges over the exact same set of `inv_perm[pos]` across `perms`.
            crib_targets_rh = [(perm[pos], val) for pos, val in crib_targets_hr]

            for m in (2, 3):
                for off in range(m):
                    # --- Order 1: Hill -> Rot ---
                    # Affine Hill (Linear Hill is a strict subset with d=0)
                    tested += 2  # counts both Linear and Affine
                    gf2_ok, ok26, w26 = _solve_hill_system(
                        u_nums, crib_targets_hr, m, off, affine=True
                    )
                    if gf2_ok:
                        gf2_passed_affine += 1
                        # Also check Linear explicitly
                        gf2_lin, ok26_lin, w26_lin = _solve_hill_system(
                            u_nums, crib_targets_hr, m, off, affine=False
                        )
                        if gf2_lin:
                            gf2_passed_linear += 1
                        if ok26_lin and w26_lin is not None:
                            pt_nums = _decrypt_hill_stream(u_nums, w26_lin, m, off, False)
                            pt = "".join(alpha[x] for x in pt_nums)
                            solutions.append({
                                "order": "Hill->Rot",
                                "alpha": alpha_name,
                                "m": m,
                                "off": off,
                                "affine": False,
                                "cribs": check_cribs(pt)[0],
                                "ioc": index_of_coincidence(pt),
                                "pt": pt,
                            })
                        if ok26 and w26 is not None:
                            pt_nums = _decrypt_hill_stream(u_nums, w26, m, off, True)
                            pt = "".join(alpha[x] for x in pt_nums)
                            solutions.append({
                                "order": "Hill->Rot",
                                "alpha": alpha_name,
                                "m": m,
                                "off": off,
                                "affine": True,
                                "cribs": check_cribs(pt)[0],
                                "ioc": index_of_coincidence(pt),
                                "pt": pt,
                            })

                    # --- Order 2: Rot -> Hill ---
                    tested += 2  # counts both Linear and Affine
                    gf2_ok, ok26, w26 = _solve_hill_system(
                        ct_nums, crib_targets_rh, m, off, affine=True
                    )
                    if gf2_ok:
                        gf2_passed_affine += 1
                        gf2_lin, ok26_lin, w26_lin = _solve_hill_system(
                            ct_nums, crib_targets_rh, m, off, affine=False
                        )
                        if gf2_lin:
                            gf2_passed_linear += 1
                        if ok26_lin and w26_lin is not None:
                            v_nums = _decrypt_hill_stream(ct_nums, w26_lin, m, off, False)
                            pt_nums = [v_nums[perm[i]] for i in range(97)]
                            pt = "".join(alpha[x] for x in pt_nums)
                            solutions.append({
                                "order": "Rot->Hill",
                                "alpha": alpha_name,
                                "m": m,
                                "off": off,
                                "affine": False,
                                "cribs": check_cribs(pt)[0],
                                "ioc": index_of_coincidence(pt),
                                "pt": pt,
                            })
                        if ok26 and w26 is not None:
                            v_nums = _decrypt_hill_stream(ct_nums, w26, m, off, True)
                            pt_nums = [v_nums[perm[i]] for i in range(97)]
                            pt = "".join(alpha[x] for x in pt_nums)
                            solutions.append({
                                "order": "Rot->Hill",
                                "alpha": alpha_name,
                                "m": m,
                                "off": off,
                                "affine": True,
                                "cribs": check_cribs(pt)[0],
                                "ioc": index_of_coincidence(pt),
                                "pt": pt,
                            })

    elapsed = time.perf_counter() - t0
    return {
        "perm_stats": perm_stats,
        "tested": tested,
        "gf2_passed_affine": gf2_passed_affine,
        "gf2_passed_linear": gf2_passed_linear,
        "solutions": solutions,
        "elapsed": elapsed,
    }


# =============================================================================
# Part B: 6x6 Four-Square & 6x6 Two-Square (A-Z + 0-9) + Graph Component Bound
# =============================================================================

DIGITS = "0123456789"
SQUARE_KEYWORDS: list[tuple[str, str]] = [
    ("STD", ""),
    ("KRYPTOS", "KRYPTOS"),
    ("PALIMPSEST", "PALIMPSEST"),
    ("ABSCISSA", "ABSCISSA"),
    ("BERLINCLOCK", "BERLINCLOCK"),
    ("EASTNORTHEAST", "EASTNORTHEAST"),
    ("SHADOW", "SHADOW"),
    ("IQLUSION", "IQLUSION"),
    ("DESPARATLY", "DESPARATLY"),
    ("ANTIPODES", "ANTIPODES"),
    ("SANBORN", "SANBORN"),
    ("SCHEIDT", "SCHEIDT"),
    ("LANGLEY", "LANGLEY"),
    ("WELTZEITUHR", "WELTZEITUHR"),
    ("INTERPRETATU", "INTERPRETATU"),
    ("UNDERGRUUND", "UNDERGRUUND"),
    ("VIRTUALLY", "VIRTUALLY"),
    ("INVISIBLE", "INVISIBLE"),
    ("LUCID", "LUCID"),
    ("MEMORY", "MEMORY"),
]


def make_6x6_square(keyword: str) -> str:
    """Build 36-char 6x6 square: keyed A-Z followed by 0-9."""
    alpha26 = make_keyed_alphabet(keyword) if keyword else STD_ALPHABET
    sq = alpha26 + DIGITS
    assert len(sq) == 36 and len(set(sq)) == 36
    return sq


def _sq_pos(sq: str) -> dict[str, tuple[int, int]]:
    return {ch: (i // 6, i % 6) for i, ch in enumerate(sq)}


def _ioc_alpha(text: str) -> float:
    letters = "".join(ch for ch in text if "A" <= ch <= "Z")
    return index_of_coincidence(letters) if len(letters) >= 2 else 0.0


def decrypt_four_square_6x6(
    ct: str, base_sq: str, tr_pos: dict[str, tuple[int, int]], bl_pos: dict[str, tuple[int, int]], off: int
) -> str:
    out = list(ct)
    for i in range(off, len(ct) - 1, 2):
        r1, c2 = tr_pos[ct[i]]
        r2, c1 = bl_pos[ct[i + 1]]
        out[i] = base_sq[r1 * 6 + c1]
        out[i + 1] = base_sq[r2 * 6 + c2]
    return "".join(out)


def decrypt_two_square_6x6(
    ct: str,
    sq1: str,
    pos1: dict[str, tuple[int, int]],
    sq2: str,
    pos2: dict[str, tuple[int, int]],
    off: int,
    variant: str,
) -> str:
    """Decrypt 6x6 Two-Square.

    Variants:
      - 'vert':       T=sq1, B=sq2; c1 in T (r1,c2), c2 in B (r2,c1) -> p1=T[r1,c1], p2=B[r2,c2]
      - 'vert_swap':  c1 in B (r2,c1), c2 in T (r1,c2) -> p1=T[r1,c1], p2=B[r2,c2]
      - 'horiz':      L=sq1, R=sq2; c1 in R (r1,c2), c2 in L (r2,c1) -> p1=L[r1,c1], p2=R[r2,c2]
      - 'horiz_id':   same as 'horiz', except if r1 == r2 then p1=c1, p2=c2
      - 'horiz_swap': c1 in L (r2,c1), c2 in R (r1,c2) -> p1=L[r1,c1], p2=R[r2,c2]
    """
    out = list(ct)
    for i in range(off, len(ct) - 1, 2):
        a, b = ct[i], ct[i + 1]
        if variant == "vert":
            r1, c2 = pos1[a]
            r2, c1 = pos2[b]
            out[i] = sq1[r1 * 6 + c1]
            out[i + 1] = sq2[r2 * 6 + c2]
        elif variant == "vert_swap":
            r2, c1 = pos2[a]
            r1, c2 = pos1[b]
            out[i] = sq1[r1 * 6 + c1]
            out[i + 1] = sq2[r2 * 6 + c2]
        elif variant == "horiz":
            r1, c2 = pos2[a]
            r2, c1 = pos1[b]
            out[i] = sq1[r1 * 6 + c1]
            out[i + 1] = sq2[r2 * 6 + c2]
        elif variant == "horiz_id":
            r1, c2 = pos2[a]
            r2, c1 = pos1[b]
            if r1 == r2:
                out[i] = a
                out[i + 1] = b
            else:
                out[i] = sq1[r1 * 6 + c1]
                out[i + 1] = sq2[r2 * 6 + c2]
        else:  # horiz_swap
            r2, c1 = pos1[a]
            r1, c2 = pos2[b]
            out[i] = sq1[r1 * 6 + c1]
            out[i + 1] = sq2[r2 * 6 + c2]
    return "".join(out)


def _connected_components(edges: list[tuple[str, str]]) -> list[list[str]]:
    adj: dict[str, set[str]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    visited: set[str] = set()
    comps: list[list[str]] = []
    for node in sorted(adj):
        if node in visited:
            continue
        comp: list[str] = []
        q = deque([node])
        visited.add(node)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def _bipartite_max_side(edges: list[tuple[str, str]]) -> tuple[int, int, list[tuple[list[str], list[str]]]]:
    """Connected components of a bipartite graph (L:u, R:v). Returns max |L_comp|, max |R_comp|."""
    adj: dict[tuple[int, str], set[tuple[int, str]]] = defaultdict(set)
    for u, v in edges:
        nu, nv = (0, u), (1, v)
        adj[nu].add(nv)
        adj[nv].add(nu)
    visited: set[tuple[int, str]] = set()
    comps: list[tuple[list[str], list[str]]] = []
    max_l = 0
    max_r = 0
    for node in sorted(adj):
        if node in visited:
            continue
        lefts: list[str] = []
        rights: list[str] = []
        q = deque([node])
        visited.add(node)
        while q:
            side, ch = q.popleft()
            if side == 0:
                lefts.append(ch)
            else:
                rights.append(ch)
            for nb in adj[(side, ch)]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        lefts.sort()
        rights.sort()
        max_l = max(max_l, len(lefts))
        max_r = max(max_r, len(rights))
        comps.append((lefts, rights))
    comps.sort(key=lambda c: (-max(len(c[0]), len(c[1])), c[0]))
    return max_l, max_r, comps


def analyze_arbitrary_6x6_bounds() -> list[dict[str, object]]:
    """Check whether ANY arbitrary 6x6 Two-Square (or Four-Square) can satisfy
    all 24 K4 cribs via the connected-component size <= 6 bound.
    """
    results: list[dict[str, object]] = []
    for off in (0, 1):
        digraphs: list[tuple[str, str, str, str]] = []
        for i in range(off, N - 1, 2):
            if i in CRIB_CHARS and (i + 1) in CRIB_CHARS:
                digraphs.append((CRIB_CHARS[i], CRIB_CHARS[i + 1], K4_CIPHERTEXT[i], K4_CIPHERTEXT[i + 1]))
        assert len(digraphs) == 11

        # Also include partial boundary crib digraphs (where 1 of 2 plaintext chars is known)
        # For offset=0: (20,21) has p2='E', c1=K4[20], c2=K4[21]; (62,63) has p2='B', c1=K4[62], c2=K4[63]
        # For offset=1: (33,34) has p1='T', c1=K4[33], c2=K4[34]; (73,74) has p1='K', c1=K4[73], c2=K4[74]
        partial_p1: list[tuple[str, str, str]] = []  # (p1, c1, c2)
        partial_p2: list[tuple[str, str, str]] = []  # (p2, c1, c2)
        for i in range(off, N - 1, 2):
            in1 = i in CRIB_CHARS
            in2 = (i + 1) in CRIB_CHARS
            if in1 and not in2:
                partial_p1.append((CRIB_CHARS[i], K4_CIPHERTEXT[i], K4_CIPHERTEXT[i + 1]))
            elif in2 and not in1:
                partial_p2.append((CRIB_CHARS[i + 1], K4_CIPHERTEXT[i], K4_CIPHERTEXT[i + 1]))

        self_mapped = [d for d in digraphs if d[0] == d[2] and d[1] == d[3]]

        def _has_cell_collision(
            same_sq_comps: list[list[str]],
            bip_comps: list[tuple[list[str], list[str]]],
            side_idx: int,
        ) -> list[tuple[str, str]]:
            """Check if two distinct letters are forced into the same row AND same col."""
            comp_id: dict[str, int] = {}
            for cid, comp in enumerate(same_sq_comps):
                for ch in comp:
                    comp_id[ch] = cid
            collisions: list[tuple[str, str]] = []
            for bip in bip_comps:
                pts = bip[side_idx]
                seen_cid: dict[int, str] = {}
                for ch in pts:
                    cid = comp_id.get(ch)
                    if cid is not None:
                        if cid in seen_cid and seen_cid[cid] != ch:
                            collisions.append((seen_cid[cid], ch))
                        seen_cid[cid] = ch
            return collisions

        # Two-Square Case 1: same-position edges (p1-c1 in sq1, p2-c2 in sq2)
        # Applies to: Vertical standard (rows) AND Horizontal swapped (cols)
        edges_p1c1 = [(p1, c1) for p1, p2, c1, c2 in digraphs] + [(p1, c1) for p1, c1, c2 in partial_p1]
        edges_p2c2 = [(p2, c2) for p1, p2, c1, c2 in digraphs] + [(p2, c2) for p2, c1, c2 in partial_p2]
        c_p1c1 = _connected_components(edges_p1c1)
        c_p2c2 = _connected_components(edges_p2c2)
        bip_edges_1 = (
            [(p1, c2) for p1, p2, c1, c2 in digraphs]
            + [(c1, p2) for p1, p2, c1, c2 in digraphs]
            + [(p1, c2) for p1, c1, c2 in partial_p1]
            + [(c1, p2) for p2, c1, c2 in partial_p2]
        )
        ml_1, mr_1, bcomps_1 = _bipartite_max_side(bip_edges_1)
        col1 = _has_cell_collision(c_p1c1, bcomps_1, 0) + _has_cell_collision(c_p2c2, bcomps_1, 1)

        # Two-Square Case 2: cross-position edges (p1-c2 in sq1, p2-c1 in sq2)
        # Applies to: Horizontal standard (cols) AND Vertical swapped (rows)
        edges_p1c2 = [(p1, c2) for p1, p2, c1, c2 in digraphs] + [(p1, c2) for p1, c1, c2 in partial_p1]
        edges_p2c1 = [(p2, c1) for p1, p2, c1, c2 in digraphs] + [(p2, c1) for p2, c1, c2 in partial_p2]
        c_p1c2 = _connected_components(edges_p1c2)
        c_p2c1 = _connected_components(edges_p2c1)
        bip_edges_2 = (
            [(p1, c1) for p1, p2, c1, c2 in digraphs]
            + [(c2, p2) for p1, p2, c1, c2 in digraphs]
            + [(p1, c1) for p1, c1, c2 in partial_p1]
            + [(c2, p2) for p2, c1, c2 in partial_p2]
        )
        ml_2, mr_2, bcomps_2 = _bipartite_max_side(bip_edges_2)
        col2 = _has_cell_collision(c_p1c2, bcomps_2, 0) + _has_cell_collision(c_p2c1, bcomps_2, 1)

        # Four-Square bipartite bounds (TL-TR, BR-TR, BR-BL, TL-BL)
        fs_tl_tr = _bipartite_max_side([(p1, c1) for p1, p2, c1, c2 in digraphs])
        fs_br_tr = _bipartite_max_side([(p2, c1) for p1, p2, c1, c2 in digraphs])
        fs_br_bl = _bipartite_max_side([(p2, c2) for p1, p2, c1, c2 in digraphs])
        fs_tl_bl = _bipartite_max_side([(p1, c2) for p1, p2, c1, c2 in digraphs])

        results.append({
            "offset": off,
            "num_digraphs": len(digraphs),
            "self_mapped": len(self_mapped),
            "vert_std_max_comp": (len(c_p1c1[0]), len(c_p2c2[0])),
            "vert_std_top_comps": ("".join(c_p1c1[0]), "".join(c_p2c2[0])),
            "vert_std_bip_max": (ml_1, mr_1),
            "vert_std_collisions": col1,
            "vert_std_impossible": (
                len(c_p1c1[0]) > 6 or len(c_p2c2[0]) > 6 or ml_1 > 6 or mr_1 > 6 or bool(col1)
            ),
            "horiz_std_max_comp": (len(c_p1c2[0]), len(c_p2c1[0])),
            "horiz_std_top_comps": ("".join(c_p1c2[0]), "".join(c_p2c1[0])),
            "horiz_std_bip_max": (ml_2, mr_2),
            "horiz_std_collisions": col2,
            "horiz_std_impossible": (
                len(c_p1c2[0]) > 6 or len(c_p2c1[0]) > 6 or ml_2 > 6 or mr_2 > 6 or bool(col2)
            ),
            "foursq_bip_max": max(
                fs_tl_tr[0], fs_tl_tr[1],
                fs_br_tr[0], fs_br_tr[1],
                fs_br_bl[0], fs_br_bl[1],
                fs_tl_bl[0], fs_tl_bl[1],
            ),
        })
    return results


def run_part_b() -> dict[str, object]:
    t0 = time.perf_counter()
    squares = [(name, make_6x6_square(kw)) for name, kw in SQUARE_KEYWORDS]
    assert len({sq for _, sq in squares}) == 20, "All 20 6x6 squares must be distinct"
    sq_positions = [(name, sq, _sq_pos(sq)) for name, sq in squares]

    # Roundtrip sanity check for 6x6 Four-Square & Two-Square
    base_std = squares[0][1]
    base_kry = squares[1][1]
    _, s1, p1 = sq_positions[1]
    _, s2, p2 = sq_positions[2]
    # Vertical Two-Square is an exact involution
    test_pt = "EASTNORTHEASTBERLINCLOCK0123456789XY"
    enc_v = decrypt_two_square_6x6(test_pt, s1, p1, s2, p2, 0, "vert")
    dec_v = decrypt_two_square_6x6(enc_v, s1, p1, s2, p2, 0, "vert")
    assert dec_v == test_pt, "6x6 Vertical Two-Square involution check failed"
    # Horizontal Two-Square roundtrip: enc(p1 in L, p2 in R -> R[r1,c2], L[r2,c1])
    enc_h_chars = list(test_pt)
    for i in range(0, len(test_pt) - 1, 2):
        r1, c1 = p1[test_pt[i]]
        r2, c2 = p2[test_pt[i + 1]]
        enc_h_chars[i] = s2[r1 * 6 + c2]
        enc_h_chars[i + 1] = s1[r2 * 6 + c1]
    dec_h = decrypt_two_square_6x6("".join(enc_h_chars), s1, p1, s2, p2, 0, "horiz")
    assert dec_h == test_pt, "6x6 Horizontal Two-Square roundtrip check failed"
    # Four-Square roundtrip check
    base_pos = _sq_pos(base_std)
    enc_f_chars = list(test_pt)
    for i in range(0, len(test_pt) - 1, 2):
        r1, c1 = base_pos[test_pt[i]]
        r2, c2 = base_pos[test_pt[i + 1]]
        enc_f_chars[i] = s1[r1 * 6 + c2]
        enc_f_chars[i + 1] = s2[r2 * 6 + c1]
    dec_f = decrypt_four_square_6x6("".join(enc_f_chars), base_std, p1, p2, 0)
    assert dec_f == test_pt, "6x6 Four-Square roundtrip check failed"

    tested = 0
    best_cribs = -1
    best_ioc = 0.0
    best_info: dict[str, object] = {}

    def record(pt: str, desc: str) -> None:
        nonlocal best_cribs, best_ioc, best_info
        c = check_cribs(pt)[0]
        ioc = _ioc_alpha(pt)
        if c > best_cribs or (c == best_cribs and ioc > best_ioc):
            best_cribs = c
            best_ioc = ioc
            best_info = {"desc": desc, "cribs": c, "ioc": ioc, "pt": pt}

    # 1. 6x6 Four-Square: 2 bases (STD, KRYPTOS) x 20x20 pairs x 2 offsets = 1,600
    for base_name, base_sq in (("STD", base_std), ("KRYPTOS", base_kry)):
        for n1, _, pos1 in sq_positions:
            for n2, _, pos2 in sq_positions:
                for off in (0, 1):
                    tested += 1
                    pt = decrypt_four_square_6x6(K4_CIPHERTEXT, base_sq, pos1, pos2, off)
                    record(pt, f"FourSq6x6(base={base_name}, TR={n1}, BL={n2}, off={off})")

    # 2. 6x6 Two-Square: 5 variants x 20x20 pairs x 2 offsets = 4,000
    for variant in ("vert", "vert_swap", "horiz", "horiz_id", "horiz_swap"):
        for n1, sq1, pos1 in sq_positions:
            for n2, sq2, pos2 in sq_positions:
                for off in (0, 1):
                    tested += 1
                    pt = decrypt_two_square_6x6(K4_CIPHERTEXT, sq1, pos1, sq2, pos2, off, variant)
                    record(pt, f"TwoSq6x6({variant}, sq1={n1}, sq2={n2}, off={off})")

    bounds = analyze_arbitrary_6x6_bounds()
    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "best_cribs": best_cribs,
        "best_ioc": best_ioc,
        "best_info": best_info,
        "bounds": bounds,
        "elapsed": elapsed,
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 78)
    print("Experiment H54: K3 Double Rotations x 2x2/3x3 Hill & 6x6 Four/Two-Square")
    print("=" * 78)

    res_a = run_part_a()
    print("\n[Part A] K3-Style Double 90-deg Rotations (N=96,98,99,100) x 2x2 & 3x3 Hill/Affine Hill")
    print(f"  Raw rotation configs : {res_a['perm_stats']['raw_configs']}")
    print(f"  Unique 97-char perms : {res_a['perm_stats']['unique_with_inv']} (incl. identity & inverses)")
    print(f"  Total Hill configs   : {res_a['tested']:,}")
    print(f"  Passed GF(2) (Affine): {res_a['gf2_passed_affine']:,}")
    print(f"  Passed GF(2) (Linear): {res_a['gf2_passed_linear']:,}")
    print(f"  Valid mod-26 Hill sol: {len(res_a['solutions'])}")
    for sol in res_a["solutions"][:5]:
        print(f"    SOL: {sol}")
    print(f"  Part A elapsed       : {res_a['elapsed']:.2f}s")

    res_b = run_part_b()
    print("\n[Part B] 6x6 Four-Square & 6x6 Two-Square (A-Z + 0-9)")
    print(f"  Total square configs : {res_b['tested']:,} (20x20=400 pairs x offsets 0,1)")
    print(f"  Best crib match      : {res_b['best_cribs']}/24 (IoC={res_b['best_ioc']:.5f})")
    print(f"  Best config          : {res_b['best_info'].get('desc')}")
    print(f"  Best PT snippet      : {str(res_b['best_info'].get('pt', ''))[:60]}...")
    print("\n  [Arbitrary 6x6 Graph Connected-Component Bounds (max <= 6 required)]")
    for b in res_b["bounds"]:
        print(
            f"    offset={b['offset']} ({b['num_digraphs']} crib digraphs, self_mapped={b['self_mapped']}):"
        )
        print(
            f"      Vert-Std / Horiz-Swap : max comp = {b['vert_std_max_comp']} "
            f"({b['vert_std_top_comps']}), bip={b['vert_std_bip_max']}, "
            f"cell_coll={b['vert_std_collisions']} -> "
            f"{'IMPOSSIBLE' if b['vert_std_impossible'] else 'OPEN'}"
        )
        print(
            f"      Horiz-Std / Vert-Swap : max comp = {b['horiz_std_max_comp']} "
            f"({b['horiz_std_top_comps']}), bip={b['horiz_std_bip_max']}, "
            f"cell_coll={b['horiz_std_collisions']} -> "
            f"{'IMPOSSIBLE' if b['horiz_std_impossible'] else 'OPEN'}"
        )
        print(f"      Four-Square bipartite : max side = {b['foursq_bip_max']} (<=6 required)")
    print(f"  Part B elapsed       : {res_b['elapsed']:.2f}s")

    total_tested = int(res_a["tested"]) + int(res_b["tested"])
    best_cribs_overall = max(
        int(res_b["best_cribs"]),
        max((int(s["cribs"]) for s in res_a["solutions"]), default=0),
    )
    best_ioc_overall = (
        max(float(s["ioc"]) for s in res_a["solutions"])
        if res_a["solutions"]
        else float(res_b["best_ioc"])
    )
    total_elapsed = time.perf_counter() - t_all
    print("\n" + "=" * 78)
    print(
        f"SUMMARY: tested={total_tested:,} | crib_best={best_cribs_overall}/24 | "
        f"ioc={best_ioc_overall:.5f} | elapsed={total_elapsed:.2f}s"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
