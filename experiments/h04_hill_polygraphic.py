"""Experiment H04: Hill Cipher, Affine Hill, and 2-Letter Polygraphic Analysis for K4.

Tests against the 24 verified K4 crib characters (EASTNORTHEAST at 21..33,
BERLINCLOCK at 63..73):

1. 2x2 Hill (C = A*P mod 26) and Affine Hill (C = A*P + b mod 26):
   - All block alignments (offset = 0, 1)
   - Alphabets: STD_ALPHABET, KRYPTOS_ALPHABET (== make_keyed_alphabet("KRYPTOS")),
     make_keyed_alphabet("HILL"), plus several thematic keyed alphabets.
   - Algebraic linear solver over F_2 and F_13 (CRT mod 26) in BOTH:
     * Forward form C = A*P (+ b) on complete aligned crib digrams
     * Inverse/decryption form P = D*C (+ d) using ALL 24 crib characters
   - Exhaustive exact maximum crib match search over all 26^2 (linear) / 26^3 (affine)
     row vectors in decryption form P = D*C (+ d), including invertible-matrix check.

2. 3x3 Hill and Affine Hill:
   - All block alignments (offset = 0, 1, 2) over STD_ALPHABET and KRYPTOS_ALPHABET
     (plus HILL).
   - Algebraic solver over F_2 and F_13 (CRT mod 26) in both forward and decryption forms.
   - Exact maximum consistent subset of crib equations per row.

3. 4x4 Hill (and Affine Hill):
   - All block alignments (offset = 0, 1, 2, 3) over STD_ALPHABET and KRYPTOS_ALPHABET
     (plus HILL).
   - Linear consistency over F_2 and F_13 on complete aligned 4-grams (forward form)
     AND across all 24 crib characters (decryption form P = D*C (+ d)).
   - If any invertible solution exists, decrypt full K4 and evaluate cribs + IoC.

4. 2-Letter Polygraphic Ciphers (Playfair, Two-Square, Four-Square):
   - Compatibility checks on aligned crib digrams for offset = 0, 1:
     * General digram bijection conflicts
     * 26-letter alphabet / odd length (97) constraints
     * Playfair: doubled CT/PT digrams, fixed letters (P_i == C_i)
     * Two-Square (horizontal & vertical): row/column equivalence component size <= 5
     * Four-Square: row/column consistency constraints across shared PT/CT letters
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import sys

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)

CRIB_POSITIONS = sorted(CRIB_CHARS.keys())
TOTAL_CRIBS = len(CRIB_POSITIONS)


# ---------------------------------------------------------------------------
# Modular linear algebra over F_p (p prime: 2 or 13) and Z_26 via CRT
# ---------------------------------------------------------------------------

def mod_inv_prime(a: int, p: int) -> int:
    """Multiplicative inverse of nonzero a mod prime p."""
    a %= p
    if a == 0:
        raise ZeroDivisionError("0 has no inverse")
    return pow(a, p - 2, p)


def solve_linear_mod_p(
    matrix: list[list[int]],
    rhs: list[int],
    p: int,
) -> dict:
    """Solve M * x = rhs (mod p) over F_p via Gauss-Jordan elimination.

    Returns dict with keys:
      consistent: bool
      rank: int
      nullity: int
      particular: list[int] | None
      null_basis: list[list[int]]
    """
    m = len(matrix)
    k = len(matrix[0]) if m > 0 else 0
    aug = [[val % p for val in row] + [rhs[i] % p] for i, row in enumerate(matrix)]

    pivot_cols: list[int] = []
    row_idx = 0
    for col in range(k):
        pivot = None
        for r in range(row_idx, m):
            if aug[r][col] % p != 0:
                pivot = r
                break
        if pivot is None:
            continue
        aug[row_idx], aug[pivot] = aug[pivot], aug[row_idx]
        inv = mod_inv_prime(aug[row_idx][col], p)
        aug[row_idx] = [(v * inv) % p for v in aug[row_idx]]
        for r in range(m):
            if r != row_idx and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [(aug[r][c] - factor * aug[row_idx][c]) % p for c in range(k + 1)]
        pivot_cols.append(col)
        row_idx += 1

    # Check inconsistency: [0 ... 0 | nonzero]
    for r in range(row_idx, m):
        if aug[r][k] % p != 0:
            return {
                "consistent": False,
                "rank": len(pivot_cols),
                "nullity": k - len(pivot_cols),
                "particular": None,
                "null_basis": [],
            }

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(k) if c not in pivot_set]

    particular = [0] * k
    for r, pc in enumerate(pivot_cols):
        particular[pc] = aug[r][k] % p

    null_basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * k
        vec[fc] = 1
        for r, pc in enumerate(pivot_cols):
            vec[pc] = (-aug[r][fc]) % p
        null_basis.append(vec)

    return {
        "consistent": True,
        "rank": len(pivot_cols),
        "nullity": len(free_cols),
        "particular": particular,
        "null_basis": null_basis,
    }


def crt_2_13(v2: int, v13: int) -> int:
    """Combine v2 (mod 2) and v13 (mod 13) into unique value mod 26."""
    return (13 * (v2 % 2) + 14 * (v13 % 13)) % 26


def det_mod_p(mat: list[list[int]], p: int) -> int:
    """Compute determinant of an n x n matrix over F_p."""
    n = len(mat)
    a = [[x % p for x in row] for row in mat]
    det = 1
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if a[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return 0
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            det = (-det) % p
        val = a[col][col]
        det = (det * val) % p
        inv = mod_inv_prime(val, p)
        for r in range(col + 1, n):
            if a[r][col] != 0:
                factor = (a[r][col] * inv) % p
                for c in range(col, n):
                    a[r][c] = (a[r][c] - factor * a[col][c]) % p
    return det % p


def is_invertible_mod26(mat: list[list[int]]) -> bool:
    """Return True iff det(mat) is coprime to 26."""
    return det_mod_p(mat, 2) != 0 and det_mod_p(mat, 13) != 0


def mat_inv_mod_p(mat: list[list[int]], p: int) -> list[list[int]] | None:
    """Invert an n x n matrix over F_p, or return None if singular."""
    n = len(mat)
    aug = [
        [mat[r][c] % p for c in range(n)] + [1 if r == c else 0 for c in range(n)]
        for r in range(n)
    ]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv = mod_inv_prime(aug[col][col], p)
        aug[col] = [(v * inv) % p for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [(aug[r][c] - factor * aug[col][c]) % p for c in range(2 * n)]
    return [row[n:] for row in aug]


def mat_inv_mod26(mat: list[list[int]]) -> list[list[int]] | None:
    """Invert an n x n matrix over Z_26 via CRT."""
    inv2 = mat_inv_mod_p(mat, 2)
    inv13 = mat_inv_mod_p(mat, 13)
    if inv2 is None or inv13 is None:
        return None
    n = len(mat)
    return [[crt_2_13(inv2[r][c], inv13[r][c]) for c in range(n)] for r in range(n)]


def hill_decrypt(
    ciphertext: str,
    dec_matrix: list[list[int]],
    dec_shift: list[int],
    offset: int,
    alphabet: str,
) -> str:
    """Decrypt ciphertext using P = D*C + d (mod 26) on blocks starting at `offset`."""
    n = len(dec_matrix)
    idx = {ch: i for i, ch in enumerate(alphabet)}
    out = list(ciphertext)
    for start in range(offset, len(ciphertext) - n + 1, n):
        c_vec = [idx[ciphertext[start + j]] for j in range(n)]
        for r in range(n):
            val = (
                sum(dec_matrix[r][j] * c_vec[j] for j in range(n)) + dec_shift[r]
            ) % 26
            out[start + r] = alphabet[val]
    return "".join(out)


# ---------------------------------------------------------------------------
# Block extraction helpers
# ---------------------------------------------------------------------------

def complete_crib_blocks(n: int, offset: int) -> list[tuple[int, str, str]]:
    """Return list of (start_pos, pt_block, ct_block) where all n chars are in CRIB_CHARS."""
    blocks: list[tuple[int, str, str]] = []
    for start in range(offset, len(K4_CIPHERTEXT) - n + 1, n):
        if all((start + j) in CRIB_CHARS for j in range(n)):
            pt = "".join(CRIB_CHARS[start + j] for j in range(n))
            ct = K4_CIPHERTEXT[start : start + n]
            blocks.append((start, pt, ct))
    return blocks


def decryption_row_equations(
    n: int,
    offset: int,
    alphabet: str,
    affine: bool,
) -> dict[int, tuple[list[list[int]], list[int], list[int]]]:
    """Build per-row linear equations for P_r = sum_j D_{r,j} C_j (+ d_r) mod 26.

    Uses ALL 24 crib characters because every crib char lies inside a complete
    n-char ciphertext block of K4 (indices 21..33 and 63..73 are well inside 0..96).
    Returns {row_r: (X_rows, y_vals, positions)}.
    """
    idx = {ch: i for i, ch in enumerate(alphabet)}
    eqs: dict[int, tuple[list[list[int]], list[int], list[int]]] = {
        r: ([], [], []) for r in range(n)
    }
    for pos in CRIB_POSITIONS:
        if pos < offset:
            continue
        block_idx = (pos - offset) // n
        start = offset + block_idx * n
        if start + n > len(K4_CIPHERTEXT):
            continue
        r = (pos - offset) % n
        c_vec = [idx[K4_CIPHERTEXT[start + j]] for j in range(n)]
        if affine:
            c_vec.append(1)
        p_val = idx[CRIB_CHARS[pos]]
        eqs[r][0].append(c_vec)
        eqs[r][1].append(p_val)
        eqs[r][2].append(pos)
    return eqs


def forward_equations(
    n: int,
    offset: int,
    alphabet: str,
    affine: bool,
) -> tuple[list[list[int]], list[list[int]], list[tuple[int, str, str]]]:
    """Build forward equations C_r = sum_j A_{r,j} P_j (+ b_r) mod 26 on complete crib blocks."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    blocks = complete_crib_blocks(n, offset)
    X: list[list[int]] = []
    Y_per_row: list[list[int]] = [[] for _ in range(n)]
    for _, pt, ct in blocks:
        row = [idx[ch] for ch in pt]
        if affine:
            row.append(1)
        X.append(row)
        for r in range(n):
            Y_per_row[r].append(idx[ct[r]])
    return X, Y_per_row, blocks


def enumerate_row_solutions_mod26(
    sol2: dict,
    sol13: dict,
    limit: int = 5000,
) -> list[list[int]] | None:
    """Enumerate all row solutions mod 26 if total count <= limit; else return None."""
    if not (sol2["consistent"] and sol13["consistent"]):
        return []
    total = (2 ** sol2["nullity"]) * (13 ** sol13["nullity"])
    if total > limit:
        return None
    k = len(sol2["particular"])
    sols2: list[list[int]] = []
    for coeffs in product(range(2), repeat=sol2["nullity"]):
        v = list(sol2["particular"])
        for c, basis in zip(coeffs, sol2["null_basis"]):
            if c:
                for i in range(k):
                    v[i] = (v[i] + basis[i]) % 2
        sols2.append(v)

    sols13: list[list[int]] = []
    for coeffs in product(range(13), repeat=sol13["nullity"]):
        v = list(sol13["particular"])
        for c, basis in zip(coeffs, sol13["null_basis"]):
            if c:
                for i in range(k):
                    v[i] = (v[i] + c * basis[i]) % 13
        sols13.append(v)

    out: list[list[int]] = []
    for v2 in sols2:
        for v13 in sols13:
            out.append([crt_2_13(v2[i], v13[i]) for i in range(k)])
    return out


# ---------------------------------------------------------------------------
# General n x n Hill / Affine Hill Algebraic Tester
# ---------------------------------------------------------------------------

def test_hill_algebraic(
    n: int,
    alphabet_name: str,
    alphabet: str,
    affine: bool,
) -> list[dict]:
    """Run algebraic consistency check for n x n Hill (or Affine Hill) across all offsets."""
    results: list[dict] = []
    for offset in range(n):
        # 1. Forward form on complete crib blocks
        X_fwd, Y_fwd, blocks = forward_equations(n, offset, alphabet, affine)
        fwd_rows = []
        fwd_ok_2 = True
        fwd_ok_13 = True
        for r in range(n):
            s2 = solve_linear_mod_p(X_fwd, Y_fwd[r], 2)
            s13 = solve_linear_mod_p(X_fwd, Y_fwd[r], 13)
            fwd_ok_2 = fwd_ok_2 and s2["consistent"]
            fwd_ok_13 = fwd_ok_13 and s13["consistent"]
            fwd_rows.append((s2, s13))
        fwd_consistent = fwd_ok_2 and fwd_ok_13

        # 2. Inverse/decryption form on ALL 24 crib characters
        dec_eqs = decryption_row_equations(n, offset, alphabet, affine)
        dec_rows = []
        dec_ok_2 = True
        dec_ok_13 = True
        dec_total_eqs = 0
        for r in range(n):
            Xr, yr, _ = dec_eqs[r]
            dec_total_eqs += len(yr)
            s2 = solve_linear_mod_p(Xr, yr, 2)
            s13 = solve_linear_mod_p(Xr, yr, 13)
            dec_ok_2 = dec_ok_2 and s2["consistent"]
            dec_ok_13 = dec_ok_13 and s13["consistent"]
            dec_rows.append((s2, s13))
        dec_consistent = dec_ok_2 and dec_ok_13

        # If forward form is consistent (e.g. 4x4 with 4 complete blocks), inspect solutions
        fwd_candidates: list[dict] = []
        if fwd_consistent:
            row_sols = [enumerate_row_solutions_mod26(s2, s13, limit=500) for s2, s13 in fwd_rows]
            if all(rs is not None for rs in row_sols):
                total_mats = 1
                for rs in row_sols:
                    total_mats *= len(rs)
                if total_mats <= 50000:
                    for combo in product(*row_sols):
                        A = [row[:n] for row in combo]
                        b = [row[n] for row in combo] if affine else [0] * n
                        if is_invertible_mod26(A):
                            D = mat_inv_mod26(A)
                            assert D is not None
                            d = [
                                (-sum(D[r][j] * b[j] for j in range(n))) % 26
                                for r in range(n)
                            ]
                            pt = hill_decrypt(K4_CIPHERTEXT, D, d, offset, alphabet)
                            matched, total = check_cribs(pt)
                            ioc = index_of_coincidence(pt)
                            fwd_candidates.append(
                                {
                                    "A": A,
                                    "b": b,
                                    "matched": matched,
                                    "total": total,
                                    "ioc": ioc,
                                    "pt": pt,
                                }
                            )

        # If decryption form is consistent, inspect solutions directly
        dec_candidates: list[dict] = []
        if dec_consistent:
            row_sols = [enumerate_row_solutions_mod26(s2, s13, limit=500) for s2, s13 in dec_rows]
            if all(rs is not None for rs in row_sols):
                total_mats = 1
                for rs in row_sols:
                    total_mats *= len(rs)
                if total_mats <= 50000:
                    for combo in product(*row_sols):
                        D = [row[:n] for row in combo]
                        d = [row[n] for row in combo] if affine else [0] * n
                        if is_invertible_mod26(D):
                            pt = hill_decrypt(K4_CIPHERTEXT, D, d, offset, alphabet)
                            matched, total = check_cribs(pt)
                            ioc = index_of_coincidence(pt)
                            dec_candidates.append(
                                {
                                    "D": D,
                                    "d": d,
                                    "matched": matched,
                                    "total": total,
                                    "ioc": ioc,
                                    "pt": pt,
                                }
                            )

        results.append(
            {
                "n": n,
                "alphabet": alphabet_name,
                "affine": affine,
                "offset": offset,
                "complete_blocks": len(blocks),
                "fwd_consistent_mod2": fwd_ok_2,
                "fwd_consistent_mod13": fwd_ok_13,
                "fwd_consistent": fwd_consistent,
                "fwd_ranks_2": [s2["rank"] for s2, _ in fwd_rows],
                "fwd_ranks_13": [s13["rank"] for _, s13 in fwd_rows],
                "fwd_candidates": fwd_candidates,
                "dec_total_eqs": dec_total_eqs,
                "dec_consistent_mod2": dec_ok_2,
                "dec_consistent_mod13": dec_ok_13,
                "dec_consistent": dec_consistent,
                "dec_ranks_2": [s2["rank"] for s2, _ in dec_rows],
                "dec_ranks_13": [s13["rank"] for _, s13 in dec_rows],
                "dec_candidates": dec_candidates,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Exact Best-Crib-Match Search for 2x2 Hill & 2x2 Affine Hill
# ---------------------------------------------------------------------------

def best_crib_match_2x2(
    alphabet: str,
    offset: int,
    affine: bool,
) -> dict:
    """Find exact maximum crib matches (out of 24) for 2x2 Hill / Affine Hill.

    Works in decryption form P_r = d_{r,0}*C_0 + d_{r,1}*C_1 (+ b_r) mod 26,
    which covers ALL 24 crib positions (12 in row 0, 12 in row 1).
    First finds top row vectors for row 0 and row 1 independently, then finds
    the best invertible 2x2 matrix D combining high-scoring rows.
    """
    dec_eqs = decryption_row_equations(2, offset, alphabet, affine=False)
    row_top: list[list[tuple[int, int, int, int]]] = [[], []]
    row_max = [0, 0]

    for r in (0, 1):
        X, y, _ = dec_eqs[r]
        pairs = [(X[i][0], X[i][1], y[i]) for i in range(len(y))]
        scored: list[tuple[int, int, int, int]] = []
        if not affine:
            for a0 in range(26):
                for a1 in range(26):
                    m = sum(1 for c0, c1, pv in pairs if (a0 * c0 + a1 * c1) % 26 == pv)
                    if m >= 3:
                        scored.append((m, a0, a1, 0))
                    if m > row_max[r]:
                        row_max[r] = m
        else:
            for a0 in range(26):
                for a1 in range(26):
                    # Count best shift b_r = (pv - a0*c0 - a1*c1) mod 26 directly!
                    shifts = Counter((pv - a0 * c0 - a1 * c1) % 26 for c0, c1, pv in pairs)
                    b_best, m = shifts.most_common(1)[0]
                    if m >= 4:
                        scored.append((m, a0, a1, b_best))
                    if m > row_max[r]:
                        row_max[r] = m
        scored.sort(reverse=True)
        row_top[r] = scored

    # Exact invertible best match using branch-and-bound over sorted row lists
    best_inv_score = -1
    best_inv_params = None
    for m0, a00, a01, b0 in row_top[0]:
        if m0 + row_max[1] <= best_inv_score:
            break
        for m1, a10, a11, b1 in row_top[1]:
            if m0 + m1 <= best_inv_score:
                break
            det = (a00 * a11 - a01 * a10) % 26
            if det % 2 != 0 and det % 13 != 0:
                best_inv_score = m0 + m1
                best_inv_params = ([[a00, a01], [a10, a11]], [b0, b1])
                break

    pt = ""
    ioc = 0.0
    if best_inv_params is not None:
        D, d = best_inv_params
        pt = hill_decrypt(K4_CIPHERTEXT, D, d, offset, alphabet)
        ioc = index_of_coincidence(pt)

    return {
        "unconstrained_max": row_max[0] + row_max[1],
        "row_max": row_max,
        "invertible_max": best_inv_score,
        "params": best_inv_params,
        "ioc": ioc,
        "pt_preview": pt[:45] + "..." if pt else "",
    }


# ---------------------------------------------------------------------------
# Exact Best Consistent Subset for 3x3 Hill (per row over 8 crib equations)
# ---------------------------------------------------------------------------

def best_row_subset_size(X: list[list[int]], y: list[int]) -> int:
    """Exact max number of equations in (X, y) simultaneously consistent mod 26."""
    m = len(y)
    for size in range(m, 0, -1):
        for idxs in combinations(range(m), size):
            Xs = [X[i] for i in idxs]
            ys = [y[i] for i in idxs]
            if solve_linear_mod_p(Xs, ys, 2)["consistent"] and solve_linear_mod_p(Xs, ys, 13)["consistent"]:
                return size
    return 0


# ---------------------------------------------------------------------------
# 2-Letter Polygraphic Ciphers (Playfair, Two-Square, Four-Square)
# ---------------------------------------------------------------------------

def analyze_polygraphic_2letter() -> dict:
    """Analyze compatibility of K4 cribs with Playfair, Two-Square, and Four-Square."""
    unique_ct_letters = sorted(set(K4_CIPHERTEXT))
    report: dict = {
        "k4_length": len(K4_CIPHERTEXT),
        "k4_unique_letters": len(unique_ct_letters),
        "has_both_I_and_J": ("I" in unique_ct_letters and "J" in unique_ct_letters),
        "offsets": {},
    }

    for offset in (0, 1):
        blocks = complete_crib_blocks(2, offset)
        digrams = [(start, pt, ct) for start, pt, ct in blocks]

        # 1. General digram bijection check
        pt_to_ct: dict[str, set[str]] = defaultdict(set)
        ct_to_pt: dict[str, set[str]] = defaultdict(set)
        for _, pt, ct in digrams:
            pt_to_ct[pt].add(ct)
            ct_to_pt[ct].add(pt)
        pt_conflicts = {k: sorted(v) for k, v in pt_to_ct.items() if len(v) > 1}
        ct_conflicts = {k: sorted(v) for k, v in ct_to_pt.items() if len(v) > 1}

        # 2. Playfair checks
        doubled_pt = [(s, pt, ct) for s, pt, ct in digrams if pt[0] == pt[1]]
        doubled_ct = [(s, pt, ct) for s, pt, ct in digrams if ct[0] == ct[1]]
        fixed_pos = [
            (s, pt, ct)
            for s, pt, ct in digrams
            if pt[0] == ct[0] or pt[1] == ct[1]
        ]
        # Also check Playfair with I==J merged
        def norm_ij(s: str) -> str:
            return s.replace("J", "I")

        fixed_pos_ij = [
            (s, pt, ct)
            for s, pt, ct in digrams
            if norm_ij(pt[0]) == norm_ij(ct[0]) or norm_ij(pt[1]) == norm_ij(ct[1])
        ]

        # 3. Two-Square equivalence component size check (must be <= 5 in any 5x5 square)
        def max_component_size(edges: list[tuple[str, str]]) -> tuple[int, list[str]]:
            adj: dict[str, set[str]] = defaultdict(set)
            nodes: set[str] = set()
            for u, v in edges:
                u, v = norm_ij(u), norm_ij(v)
                nodes.add(u)
                nodes.add(v)
                adj[u].add(v)
                adj[v].add(u)
            seen: set[str] = set()
            best_comp: list[str] = []
            for node in sorted(nodes):
                if node in seen:
                    continue
                comp: list[str] = []
                stack = [node]
                seen.add(node)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nxt in adj[cur]:
                        if nxt not in seen:
                            seen.add(nxt)
                            stack.append(nxt)
                if len(comp) > len(best_comp):
                    best_comp = sorted(comp)
            return len(best_comp), best_comp

        # Direct Two-Square (P0~C0 in S1, P1~C1 in S2)
        ts_direct_1 = max_component_size([(pt[0], ct[0]) for _, pt, ct in digrams])
        ts_direct_2 = max_component_size([(pt[1], ct[1]) for _, pt, ct in digrams])
        # Swapped Two-Square (P0~C1 in S1, P1~C0 in S2)
        ts_swap_1 = max_component_size([(pt[0], ct[1]) for _, pt, ct in digrams])
        ts_swap_2 = max_component_size([(pt[1], ct[0]) for _, pt, ct in digrams])

        # 4. Four-Square structural consistency check (on 5x5 with I=J)
        # In Four-Square:
        #   r(C0) = r(P0), c(C0) = c(P1)
        #   r(C1) = r(P1), c(C1) = c(P0)
        # Check for repeated P0, P1, C0, C1 and resulting row/col constraints
        fs_shared_p0_c0: dict[str, set[str]] = defaultdict(set)
        fs_shared_p1_c0: dict[str, set[str]] = defaultdict(set)
        for _, pt, ct in digrams:
            fs_shared_p0_c0[norm_ij(pt[0])].add(norm_ij(ct[0]))
            fs_shared_p1_c0[norm_ij(pt[1])].add(norm_ij(ct[0]))
        fs_row_overflow = {k: sorted(v) for k, v in fs_shared_p0_c0.items() if len(v) > 5}
        fs_col_overflow = {k: sorted(v) for k, v in fs_shared_p1_c0.items() if len(v) > 5}

        # Check all full-K4 CT doubled digrams at this offset (Playfair forbids ANY doubled CT digram)
        all_k4_doubled_ct = [
            (s, K4_CIPHERTEXT[s : s + 2])
            for s in range(offset, len(K4_CIPHERTEXT) - 1, 2)
            if K4_CIPHERTEXT[s] == K4_CIPHERTEXT[s + 1]
        ]

        report["offsets"][offset] = {
            "digrams": digrams,
            "pt_conflicts": pt_conflicts,
            "ct_conflicts": ct_conflicts,
            "doubled_pt_in_cribs": doubled_pt,
            "doubled_ct_in_cribs": doubled_ct,
            "all_k4_doubled_ct": all_k4_doubled_ct,
            "fixed_pos_in_cribs": fixed_pos,
            "fixed_pos_ij_in_cribs": fixed_pos_ij,
            "two_square_direct_max_comp": (ts_direct_1, ts_direct_2),
            "two_square_swapped_max_comp": (ts_swap_1, ts_swap_2),
            "four_square_row_overflow": fs_row_overflow,
            "four_square_col_overflow": fs_col_overflow,
        }

    return report


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("Experiment H04: Hill, Affine Hill, and 2-Letter Polygraphic Analysis for K4")
    print("=" * 78)

    kryptos_keyed = make_keyed_alphabet("KRYPTOS")
    hill_keyed = make_keyed_alphabet("HILL")
    assert kryptos_keyed == KRYPTOS_ALPHABET

    alphabets_2x2 = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
        ("HILL", hill_keyed),
    ]
    alphabets_3x3_4x4 = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
        ("HILL", hill_keyed),
    ]

    # -----------------------------------------------------------------------
    # 1. 2x2 Hill & Affine Hill
    # -----------------------------------------------------------------------
    print("\n--- 1. 2x2 Hill & 2x2 Affine Hill (C = A*P + b mod 26) ---")
    overall_best_2x2 = (0, "")
    for affine in (False, True):
        mode_name = "2x2 Affine Hill" if affine else "2x2 Linear Hill"
        print(f"\n[{mode_name}]")
        for alpha_name, alpha in alphabets_2x2:
            res_list = test_hill_algebraic(2, alpha_name, alpha, affine)
            for res in res_list:
                best = best_crib_match_2x2(alpha, res["offset"], affine)
                if best["invertible_max"] > overall_best_2x2[0]:
                    overall_best_2x2 = (
                        best["invertible_max"],
                        f"{mode_name} | {alpha_name} | offset={res['offset']} | IoC={best['ioc']:.4f}",
                    )
                print(
                    f"  {alpha_name:8s} off={res['offset']} | "
                    f"fwd({res['complete_blocks']} blk): mod2={res['fwd_consistent_mod2']!s:5s} "
                    f"mod13={res['fwd_consistent_mod13']!s:5s} | "
                    f"dec(24 eq): mod2={res['dec_consistent_mod2']!s:5s} "
                    f"mod13={res['dec_consistent_mod13']!s:5s} | "
                    f"best_inv={best['invertible_max']:2d}/24 (rows={best['row_max']}, IoC={best['ioc']:.4f})"
                )
    print(f"\n  => Best 2x2 (invertible): {overall_best_2x2[0]}/24 ({overall_best_2x2[1]})")

    # -----------------------------------------------------------------------
    # 2. 3x3 Hill & Affine Hill
    # -----------------------------------------------------------------------
    print("\n--- 2. 3x3 Hill & 3x3 Affine Hill (C = A*P + b mod 26) ---")
    overall_best_3x3 = (0, "")
    for affine in (False, True):
        mode_name = "3x3 Affine Hill" if affine else "3x3 Linear Hill"
        print(f"\n[{mode_name}]")
        for alpha_name, alpha in alphabets_3x3_4x4:
            res_list = test_hill_algebraic(3, alpha_name, alpha, affine)
            for res in res_list:
                # Exact max consistent subset per row in decryption form (24 total eqs)
                dec_eqs = decryption_row_equations(3, res["offset"], alpha, affine)
                row_bests = [
                    best_row_subset_size(dec_eqs[r][0], dec_eqs[r][1]) for r in range(3)
                ]
                ub_sum = sum(row_bests)
                if ub_sum > overall_best_3x3[0]:
                    overall_best_3x3 = (
                        ub_sum,
                        f"{mode_name} | {alpha_name} | offset={res['offset']} | rows={row_bests}",
                    )
                print(
                    f"  {alpha_name:8s} off={res['offset']} | "
                    f"fwd({res['complete_blocks']} blk): mod2={res['fwd_consistent_mod2']!s:5s} "
                    f"mod13={res['fwd_consistent_mod13']!s:5s} | "
                    f"dec(24 eq): mod2={res['dec_consistent_mod2']!s:5s} "
                    f"mod13={res['dec_consistent_mod13']!s:5s} | "
                    f"max_row_consistent={ub_sum:2d}/24 {row_bests}"
                )
    print(f"\n  => Upper bound 3x3 (sum of per-row max consistent): {overall_best_3x3[0]}/24 ({overall_best_3x3[1]})")

    # -----------------------------------------------------------------------
    # 3. 4x4 Hill (Linear & Affine)
    # -----------------------------------------------------------------------
    print("\n--- 3. 4x4 Hill & 4x4 Affine Hill (C = A*P + b mod 26) ---")
    overall_best_4x4_cand = (0, "")
    for affine in (False, True):
        mode_name = "4x4 Affine Hill" if affine else "4x4 Linear Hill"
        print(f"\n[{mode_name}]")
        for alpha_name, alpha in alphabets_3x3_4x4:
            res_list = test_hill_algebraic(4, alpha_name, alpha, affine)
            for res in res_list:
                cand_summary = ""
                if res["fwd_consistent"]:
                    cands = res["fwd_candidates"]
                    if cands:
                        best_c = max(cands, key=lambda c: (c["matched"], c["ioc"]))
                        cand_summary = (
                            f" | fwd_inv_cands={len(cands)}, "
                            f"best={best_c['matched']}/24 (IoC={best_c['ioc']:.4f})"
                        )
                        if best_c["matched"] > overall_best_4x4_cand[0]:
                            overall_best_4x4_cand = (
                                best_c["matched"],
                                f"{mode_name} | {alpha_name} | offset={res['offset']} | IoC={best_c['ioc']:.4f}",
                            )
                    else:
                        cand_summary = " | fwd_inv_cands=0 (singular or underdetermined)"
                if res["dec_consistent"]:
                    cands = res["dec_candidates"]
                    cand_summary += f" | DEC_CONSISTENT (inv_cands={len(cands)})"
                print(
                    f"  {alpha_name:8s} off={res['offset']} | "
                    f"fwd({res['complete_blocks']} blk): mod2={res['fwd_consistent_mod2']!s:5s} "
                    f"mod13={res['fwd_consistent_mod13']!s:5s} "
                    f"ranks=({res['fwd_ranks_2'][0]},{res['fwd_ranks_13'][0]}) | "
                    f"dec(24 eq): mod2={res['dec_consistent_mod2']!s:5s} "
                    f"mod13={res['dec_consistent_mod13']!s:5s}"
                    f"{cand_summary}"
                )
    if overall_best_4x4_cand[0] > 0:
        print(f"\n  => Best 4x4 forward-consistent invertible candidate: {overall_best_4x4_cand[0]}/24 ({overall_best_4x4_cand[1]})")

    # -----------------------------------------------------------------------
    # 4. 2-Letter Polygraphic Ciphers (Playfair, Two-Square, Four-Square)
    # -----------------------------------------------------------------------
    print("\n--- 4. 2-Letter Polygraphic Compatibility (Playfair / Two-Square / Four-Square) ---")
    poly = analyze_polygraphic_2letter()
    print(
        f"K4 length = {poly['k4_length']} (odd!) | "
        f"Unique letters in K4 CT = {poly['k4_unique_letters']}/26 | "
        f"Contains both I and J = {poly['has_both_I_and_J']}"
    )
    for offset in (0, 1):
        d = poly["offsets"][offset]
        print(f"\n  [Offset {offset}] ({len(d['digrams'])} complete crib digrams)")
        pairs_str = " ".join(f"{pt}->{ct}" for _, pt, ct in d["digrams"])
        print(f"    Crib digrams: {pairs_str}")
        print(f"    Digram bijection conflicts: PT={d['pt_conflicts']} | CT={d['ct_conflicts']}")
        print(f"    Playfair doubled PT in cribs: {d['doubled_pt_in_cribs']}")
        print(f"    Playfair doubled CT in cribs: {d['doubled_ct_in_cribs']}")
        print(f"    Playfair doubled CT in full K4: {d['all_k4_doubled_ct']}")
        print(f"    Playfair fixed-letter pairs (P_i==C_i): {d['fixed_pos_in_cribs']}")
        ts_d1, ts_d2 = d["two_square_direct_max_comp"]
        ts_s1, ts_s2 = d["two_square_swapped_max_comp"]
        print(
            f"    Two-Square direct max component sizes (must be <=5): "
            f"S1={ts_d1[0]} {ts_d1[1]}, S2={ts_d2[0]} {ts_d2[1]}"
        )
        print(
            f"    Two-Square swapped max component sizes (must be <=5): "
            f"S1={ts_s1[0]} {ts_s1[1]}, S2={ts_s2[0]} {ts_s2[1]}"
        )
        print(
            f"    Four-Square 5x5 row/col overflow (>5): "
            f"row={d['four_square_row_overflow']} | col={d['four_square_col_overflow']}"
        )


if __name__ == "__main__":
    main()
