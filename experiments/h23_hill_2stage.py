"""Experiment H23: Two-Stage Hybrid Hill Cipher (2x2 & 3x3) x Polyalphabetic / Columnar Transposition.

Closes the major 2-stage blind spot tied to the extra 'L' -> 'HILL' clue on the Kryptos tableau:

A1. Vigenere / Beaufort / Variant Beaufort / Quagmire III (70+ Kryptos/historical keywords)
    x 2x2 Hill & 2x2 Affine Hill (both orders: Poly -> Hill and Hill -> Poly),
    across STD, KRYPTOS, and HILL alphabets and offsets 0, 1.
    Uses exact algebraic linear consistency over F_2 and F_13 (CRT mod 26).

A2. Arbitrary short periodic Vigenere / Beaufort / Variant Beaufort (p = 2, 3, 4; plus bonus p = 5, 6)
    x 2x2 Hill & 2x2 Affine Hill (both orders), solved algebraically as a joint linear system
    over F_2 and F_13 (simultaneously covering all 26^p keys per configuration).

B.  Columnar Transposition (all 5,912 permutations for w = 2..7 + 60+ Kryptos keyword
    transpositions for w = 8..14) x 2x2 Hill & 2x2 Affine Hill (both orders:
    ColTrans -> Hill and Hill -> ColTrans), across STD, KRYPTOS, and HILL alphabets
    and offsets 0, 1. Uses vectorized F_2 pre-filtering + exact F_13 / CRT verification.

C.  Vigenere / Beaufort / Variant Beaufort / Quagmire III (70+ Kryptos/historical keywords)
    x 3x3 Hill & 3x3 Affine Hill (both orders: Poly -> Hill and Hill -> Poly),
    across STD, KRYPTOS, and HILL alphabets and offsets 0, 1, 2.
"""

from __future__ import annotations

from itertools import permutations, product
from pathlib import Path
import sys
import time

import numpy as np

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

K4_LEN = len(K4_CIPHERTEXT)
CRIB_POSITIONS = sorted(CRIB_CHARS.keys())
CRIB_POS_ARR = np.array(CRIB_POSITIONS, dtype=np.int32)
TOTAL_CRIBS = len(CRIB_POSITIONS)

# ---------------------------------------------------------------------------
# Keyword list (75+ Kryptos, sculpture, Berlin, CIA, and Hill keywords)
# ---------------------------------------------------------------------------

RAW_KEYWORDS: list[str] = [
    # Core prompt & Kryptos keywords
    "PALIMPSEST", "ABSCISSA", "KRYPTOS", "HILL", "BERLIN", "CLOCK",
    "BERLINCLOCK", "EAST", "NORTHEAST", "EASTNORTHEAST", "SHADOW", "LIGHT",
    "LANGLEY", "SANBORN", "SCHEIDT", "MENGENLEHREUHR", "WELTZEITUHR",
    "LAYERTWO", "YAR", "RAY", "INVISIBLE", "MAGNETIC",
    # Additional Kryptos K1/K2/K3/sculpture/historical keywords
    "FORCES", "LUCID", "MEMORY", "ILLUSION", "IQLUSION", "SUBTLE", "SHADING",
    "ABSENCE", "NUANCE", "VIRTUALLY", "DIGETAL", "DIGITAL", "INTERPRETATU",
    "UNDERGROUND", "LOCATION", "UNKNOWN", "IDBYROWS", "DESPERATELY", "SLOWLY",
    "REMAINS", "PASSAGE", "DEBRIS", "DOORWAY", "TREMBLING", "BREACH", "CANDLE",
    "FLAME", "CHAMBER", "WONDERFUL", "THINGS", "CARTER", "TUTANKHAMUN",
    "EGYPT", "CAIRO", "TOMB", "WALL", "BERLINWALL", "ALEXANDERPLATZ",
    "CHECKPOINT", "CHARLIE", "NORTH", "COMPASS", "LODESTONE", "FIELD",
    "VIRGINIA", "AGENCY", "CENTRAL", "INTELLIGENCE", "WEBSTER", "WILLIAMWEBSTER",
    "EDWARDSCHEIDT", "JIMSANBORN", "KRYPTOGRAPHY", "ENIGMA", "CIPHER", "MATRIX",
    "LESTER", "DYAR", "ENDYAHR", "SCULPTURE", "COPPER", "GRANITE", "MORSE",
    "QUAGMIRE", "VIGENERE", "TRANSPOSITION", "ALPHABET", "TABLEAU",
    "SHADOWFORCES", "LUCIDMEMORY", "INTERPRETATION",
]

# Deduplicate preserving order
KEYWORDS: list[str] = list(dict.fromkeys(RAW_KEYWORDS))


# ---------------------------------------------------------------------------
# Modular Linear Algebra over F_p (p = 2, 13) and Z_26 (CRT)
# ---------------------------------------------------------------------------

def mod_inv_prime(a: int, p: int) -> int:
    a %= p
    if a == 0:
        raise ZeroDivisionError("0 has no inverse")
    return pow(a, p - 2, p)


def crt_2_13(v2: int, v13: int) -> int:
    return (13 * (v2 % 2) + 14 * (v13 % 13)) % 26


def solve_linear_mod_p(matrix: list[list[int]], rhs: list[int], p: int) -> dict:
    """Solve M * x = rhs (mod p) via Gauss-Jordan elimination over F_p."""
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


def left_nullspace_mod_p(X: list[list[int]], p: int) -> np.ndarray:
    """Return H (shape (d, m)) whose rows form a basis of {v : v^T X = 0 (mod p)}."""
    m = len(X)
    k = len(X[0]) if m > 0 else 0
    X_T = [[X[r][c] % p for r in range(m)] for c in range(k)]
    sol = solve_linear_mod_p(X_T, [0] * k, p)
    basis = sol["null_basis"]
    if not basis:
        return np.zeros((0, m), dtype=np.int32)
    return np.array(basis, dtype=np.int32)


def det_mod_p(mat: list[list[int]], p: int) -> int:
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
    return det_mod_p(mat, 2) != 0 and det_mod_p(mat, 13) != 0


def mat_inv_mod_p(mat: list[list[int]], p: int) -> list[list[int]] | None:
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
    inv2 = mat_inv_mod_p(mat, 2)
    inv13 = mat_inv_mod_p(mat, 13)
    if inv2 is None or inv13 is None:
        return None
    n = len(mat)
    return [[crt_2_13(inv2[r][c], inv13[r][c]) for c in range(n)] for r in range(n)]


def enumerate_solutions_mod26(sol2: dict, sol13: dict, limit: int = 2000) -> list[list[int]] | None:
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
# Cipher Helpers (Hill, Polyalphabetic, Columnar Transposition)
# ---------------------------------------------------------------------------

def text_to_nums(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text], dtype=np.int32)


def nums_to_text(nums: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in nums)


def hill_apply_nums(
    nums: np.ndarray,
    mat: list[list[int]],
    shift: list[int],
    offset: int,
) -> np.ndarray:
    """Apply Y = mat * X + shift (mod 26) on blocks starting at `offset`."""
    n = len(mat)
    out = nums.copy()
    L = len(nums)
    for start in range(offset, L - n + 1, n):
        x = nums[start : start + n]
        for r in range(n):
            s = shift[r]
            for j in range(n):
                s += mat[r][j] * int(x[j])
            out[start + r] = s % 26
    return out


def poly_transform_nums(
    nums: np.ndarray,
    key_nums: np.ndarray,
    mode: str,
    direction: str,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Apply Vig/Beau/Var encrypt or decrypt on integer arrays mod 26.

    Modes (encrypt: P -> C):
      - vig:  C = (P + K) % 26,  decrypt: P = (C - K) % 26
      - beau: C = (K - P) % 26,  decrypt: P = (K - C) % 26
      - var:  C = (P - K) % 26,  decrypt: P = (C + K) % 26
    """
    klen = len(key_nums)
    if positions is None:
        k = key_nums[np.arange(len(nums)) % klen]
    else:
        k = key_nums[positions % klen]

    if mode == "vig":
        return (nums + k) % 26 if direction == "enc" else (nums - k) % 26
    elif mode == "beau":
        return (k - nums) % 26
    elif mode == "var":
        return (nums - k) % 26 if direction == "enc" else (nums + k) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")


def complete_crib_block_starts(n: int, offset: int, length: int = K4_LEN) -> list[int]:
    return [
        start
        for start in range(offset, length - n + 1, n)
        if all((start + j) in CRIB_CHARS for j in range(n))
    ]


def columnar_maps(width: int, perm: tuple[int, ...], length: int = K4_LEN) -> tuple[np.ndarray, np.ndarray]:
    """Return (fwd_map, inv_map) for irregular columnar transposition.

    Write input row-by-row into `width` columns; read columns in order `perm[0], perm[1], ...`.
    fwd_map[in_pos] = out_pos  (so C[fwd_map[i]] = P[i])
    inv_map[out_pos] = in_pos  (so P[inv_map[j]] = C[j])
    """
    q, rem = divmod(length, width)
    fwd_map = np.empty(length, dtype=np.int32)
    inv_map = np.empty(length, dtype=np.int32)
    out_idx = 0
    for col in perm:
        col_len = q + (1 if col < rem else 0)
        for row in range(col_len):
            in_idx = row * width + col
            fwd_map[in_idx] = out_idx
            inv_map[out_idx] = in_idx
            out_idx += 1
    return fwd_map, inv_map


def keyword_to_col_perm(keyword: str) -> tuple[int, ...]:
    """Standard columnar transposition column read order from keyword (stable tie-break)."""
    return tuple(idx for _, idx in sorted((ch, i) for i, ch in enumerate(keyword.upper())))


# ---------------------------------------------------------------------------
# Fast Vectorized Exact 2x2 Best-Crib-Match (for near-miss reporting)
# ---------------------------------------------------------------------------

_A0_GRID, _A1_GRID = np.meshgrid(np.arange(26, dtype=np.int32), np.arange(26, dtype=np.int32), indexing="ij")
_A0_FLAT = _A0_GRID.ravel()  # (676,)
_A1_FLAT = _A1_GRID.ravel()  # (676,)


def fast_best_2x2_hill_from_dec_pairs(
    c_blocks_r0: np.ndarray,  # (m0, 2)
    p_vals_r0: np.ndarray,    # (m0,)
    c_blocks_r1: np.ndarray,  # (m1, 2)
    p_vals_r1: np.ndarray,    # (m1,)
    affine: bool,
) -> tuple[int, list[list[int]] | None, list[int] | None]:
    """Exact max crib matches for invertible 2x2 decryption matrix D (and shift d)."""
    row_top: list[list[tuple[int, int, int, int]]] = [[], []]
    row_max = [0, 0]

    for r, (cb, pv) in enumerate([(c_blocks_r0, p_vals_r0), (c_blocks_r1, p_vals_r1)]):
        if len(pv) == 0:
            row_top[r] = [(0, 1 if r == 0 else 0, 0 if r == 0 else 1, 0)]
            continue
        # lin: (676, m)
        lin = (_A0_FLAT[:, None] * cb[None, :, 0] + _A1_FLAT[:, None] * cb[None, :, 1]) % 26
        if not affine:
            matches = np.sum(lin == pv[None, :], axis=1)
            row_max[r] = int(matches.max())
            thresh = max(row_max[r] - 3, 0)
            idxs = np.where(matches >= thresh)[0]
            scored = [(int(matches[i]), int(_A0_FLAT[i]), int(_A1_FLAT[i]), 0) for i in idxs]
        else:
            diffs = (pv[None, :] - lin) % 26  # (676, m)
            # Count mode per row
            best_m = np.zeros(676, dtype=np.int32)
            best_b = np.zeros(676, dtype=np.int32)
            for b in range(26):
                cnt = np.sum(diffs == b, axis=1)
                better = cnt > best_m
                best_m[better] = cnt[better]
                best_b[better] = b
            row_max[r] = int(best_m.max())
            thresh = max(row_max[r] - 3, 0)
            idxs = np.where(best_m >= thresh)[0]
            scored = [(int(best_m[i]), int(_A0_FLAT[i]), int(_A1_FLAT[i]), int(best_b[i])) for i in idxs]
        scored.sort(reverse=True)
        row_top[r] = scored

    best_score = -1
    best_D = None
    best_d = None
    for m0, a00, a01, b0 in row_top[0]:
        if m0 + row_max[1] <= best_score:
            break
        for m1, a10, a11, b1 in row_top[1]:
            if m0 + m1 <= best_score:
                break
            det = (a00 * a11 - a01 * a10) % 26
            if det % 2 != 0 and det % 13 != 0:
                best_score = m0 + m1
                best_D = [[a00, a01], [a10, a11]]
                best_d = [b0, b1]
                break
    return best_score, best_D, best_d


# ---------------------------------------------------------------------------
# Self-Test on Synthetic 2-Stage Ciphertexts
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    """Verify exact recovery on synthetic 97-char 2-stage ciphertexts."""
    rng = np.random.default_rng(42)
    alpha = KRYPTOS_ALPHABET
    # Build synthetic 97-char plaintext with official K4 cribs embedded
    pt_nums = rng.integers(0, 26, size=K4_LEN, dtype=np.int32)
    idx = {ch: i for i, ch in enumerate(alpha)}
    for pos, ch in CRIB_CHARS.items():
        pt_nums[pos] = idx[ch]
    pt_str = nums_to_text(pt_nums, alpha)
    assert check_cribs(pt_str) == (24, 24)

    A2 = [[3, 5], [2, 7]]  # det = 11 (coprime to 26)
    b2 = [4, 19]
    A3 = [[6, 24, 1], [13, 16, 10], [20, 17, 15]]  # classic invertible 3x3 (det=25)
    b3 = [5, 11, 2]
    assert is_invertible_mod26(A2) and is_invertible_mod26(A3)

    key_nums = text_to_nums("PALIMPSEST", alpha)

    # 1. Vig -> 2x2 Affine Hill (offset 1)
    m1 = poly_transform_nums(pt_nums, key_nums, "vig", "enc")
    c1 = hill_apply_nums(m1, A2, b2, offset=1)
    # Check decryption equations
    D2 = mat_inv_mod26(A2)
    assert D2 is not None
    d2 = [(-sum(D2[r][j] * b2[j] for j in range(2))) % 26 for r in range(2)]
    rec_m1 = hill_apply_nums(c1, D2, d2, offset=1)
    rec_p1 = poly_transform_nums(rec_m1, key_nums, "vig", "dec")
    assert nums_to_text(rec_p1, alpha)[1:] == pt_str[1:]

    # 2. 2x2 Affine Hill -> Vig (offset 0)
    m2 = hill_apply_nums(pt_nums, A2, b2, offset=0)
    c2 = poly_transform_nums(m2, key_nums, "vig", "enc")
    # Forward equations on complete crib blocks
    starts = complete_crib_block_starts(2, 0)
    X = [[int(pt_nums[s]), int(pt_nums[s + 1]), 1] for s in starts]
    H2 = left_nullspace_mod_p(X, 2)
    H13 = left_nullspace_mod_p(X, 13)
    peeled = poly_transform_nums(c2, key_nums, "vig", "dec")
    for r in range(2):
        yr = np.array([int(peeled[s + r]) for s in starts], dtype=np.int32)
        assert np.all((H2 @ yr) % 2 == 0)
        assert np.all((H13 @ yr) % 13 == 0)

    # 3. ColTrans -> 2x2 Affine Hill (offset 0)
    fwd, inv = columnar_maps(5, (2, 0, 4, 1, 3))
    m3 = pt_nums[inv]  # M[j] = P[inv[j]], i.e., M[fwd[i]] = P[i]
    c3 = hill_apply_nums(m3, A2, b2, offset=0)
    rec_m3 = hill_apply_nums(c3, D2, d2, offset=0)
    assert np.array_equal(rec_m3[:96], m3[:96])
    # Verify decryption form on crib positions
    for pos in CRIB_POSITIONS:
        j = int(fwd[pos])
        if j < 96:
            st = (j // 2) * 2
            r = j % 2
            val = (D2[r][0] * int(c3[st]) + D2[r][1] * int(c3[st + 1]) + d2[r]) % 26
            assert val == int(pt_nums[pos])

    # 4. 3x3 Affine Hill -> Vig (offset 2)
    m4 = hill_apply_nums(pt_nums, A3, b3, offset=2)
    c4 = poly_transform_nums(m4, key_nums, "vig", "enc")
    starts3 = complete_crib_block_starts(3, 2)
    X3 = [[int(pt_nums[s]), int(pt_nums[s + 1]), int(pt_nums[s + 2]), 1] for s in starts3]
    H3_2 = left_nullspace_mod_p(X3, 2)
    H3_13 = left_nullspace_mod_p(X3, 13)
    peeled4 = poly_transform_nums(c4, key_nums, "vig", "dec")
    for r in range(3):
        yr = np.array([int(peeled4[s + r]) for s in starts3], dtype=np.int32)
        assert np.all((H3_2 @ yr) % 2 == 0)
        assert np.all((H3_13 @ yr) % 13 == 0)


# ---------------------------------------------------------------------------
# Core Algebraic Solvers for Parts A1 & C (Poly x n x n Hill)
# ---------------------------------------------------------------------------

def build_poly_transforms(alphabet_name: str, alphabet: str) -> list[tuple[str, np.ndarray, str]]:
    """Build list of (label, key_nums, mode) for all keywords x (vig, beau, var) + Quagmire III."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    transforms: list[tuple[str, np.ndarray, str]] = []
    for kw in KEYWORDS:
        knums = np.array([idx[ch] for ch in kw], dtype=np.int32)
        for mode in ("vig", "beau", "var"):
            transforms.append((f"{kw}/{alphabet_name}/{mode}", knums, mode))
        # Quagmire III with indicator 'A' when using keyed alphabet (KRYPTOS or HILL)
        if alphabet_name != "STD":
            ind = idx["A"]
            qnums = (knums - ind) % 26
            transforms.append((f"{kw}/{alphabet_name}/quag3_A", qnums, "vig"))
    return transforms


def poly_transform_text_to_nums(
    text: str,
    poly_alpha: str,
    hill_alpha: str,
    key_nums: np.ndarray,
    mode: str,
    direction: str,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Apply Poly in `poly_alpha`, then map resulting letters to indices in `hill_alpha`."""
    p_nums = text_to_nums(text, poly_alpha)
    out_p = poly_transform_nums(p_nums, key_nums, mode, direction, positions)
    if poly_alpha == hill_alpha:
        return out_p
    # Map poly_alpha index -> hill_alpha index
    h_idx = {ch: i for i, ch in enumerate(hill_alpha)}
    lut = np.array([h_idx[ch] for ch in poly_alpha], dtype=np.int32)
    return lut[out_p]


def test_poly_times_hill_nxn(
    n: int,
    alphabets: list[tuple[str, str]],
    track_best_2x2: bool = False,
) -> dict:
    """Test both orders (Poly -> nxn Hill and nxn Hill -> Poly) across all 3x3 (poly_alpha, hill_alpha) pairs, offsets, linear/affine."""
    total_configs = 0
    consistent_mod2 = 0
    consistent_mod26 = 0
    invertible_solutions: list[dict] = []
    near_misses_for_2x2: list[tuple[int, str, str, str, int, bool, np.ndarray, str, str]] = []
    crib_str = "".join(CRIB_CHARS[pos] for pos in CRIB_POSITIONS)

    for poly_name, poly_alpha in alphabets:
        transforms = build_poly_transforms(poly_name, poly_alpha)
        n_tr = len(transforms)

        # Precompute Poly-transformed crib letters & peeled CT in poly_alpha indices
        p_crib_nums = text_to_nums(crib_str, poly_alpha)
        p_ct_nums = text_to_nums(K4_CIPHERTEXT, poly_alpha)
        M_cribs_poly = np.empty((n_tr, TOTAL_CRIBS), dtype=np.int32)
        M_peeled_poly = np.empty((n_tr, K4_LEN), dtype=np.int32)
        for t_i, (_, knums, mode) in enumerate(transforms):
            M_cribs_poly[t_i] = poly_transform_nums(p_crib_nums, knums, mode, "enc", CRIB_POS_ARR)
            M_peeled_poly[t_i] = poly_transform_nums(p_ct_nums, knums, mode, "dec")

        for hill_name, hill_alpha in alphabets:
            h_idx = {ch: i for i, ch in enumerate(hill_alpha)}
            ct_nums = text_to_nums(K4_CIPHERTEXT, hill_alpha)
            if poly_alpha == hill_alpha:
                M_cribs_all = M_cribs_poly
                M_peeled_all = M_peeled_poly
            else:
                lut_p2h = np.array([h_idx[ch] for ch in poly_alpha], dtype=np.int32)
                M_cribs_all = lut_p2h[M_cribs_poly]
                M_peeled_all = lut_p2h[M_peeled_poly]
                p_idx_map = {ch: i for i, ch in enumerate(poly_alpha)}
                lut_h2p = np.array([p_idx_map[ch] for ch in hill_alpha], dtype=np.int32)

            for offset in range(n):
                # --- Precompute Order 1 (Poly -> Hill) decryption-form X_r and left nullspaces ---
                dec_row_indices: list[list[int]] = [[] for _ in range(n)]
                dec_X_lin: list[list[list[int]]] = [[] for _ in range(n)]
                dec_X_aff: list[list[list[int]]] = [[] for _ in range(n)]
                for ci, pos in enumerate(CRIB_POSITIONS):
                    blk_start = offset + ((pos - offset) // n) * n
                    r = (pos - offset) % n
                    c_vec = [int(ct_nums[blk_start + j]) for j in range(n)]
                    dec_row_indices[r].append(ci)
                    dec_X_lin[r].append(c_vec)
                    dec_X_aff[r].append(c_vec + [1])

                # --- Precompute Order 2 (Hill -> Poly) forward-form X_fwd and left nullspaces ---
                fwd_starts = complete_crib_block_starts(n, offset)
                fwd_X_lin = [[h_idx[CRIB_CHARS[s + j]] for j in range(n)] for s in fwd_starts]
                fwd_X_aff = [row + [1] for row in fwd_X_lin]
                fwd_starts_arr = np.array(fwd_starts, dtype=np.int32)

                for affine in (False, True):
                    # ===== ORDER 1: Poly -> nxn Hill =====
                    total_configs += n_tr
                    X_rows = dec_X_aff if affine else dec_X_lin
                    H2_rows = [left_nullspace_mod_p(X_rows[r], 2) for r in range(n)]
                    H13_rows = [left_nullspace_mod_p(X_rows[r], 13) for r in range(n)]

                    viol2 = np.zeros(n_tr, dtype=np.int32)
                    for r in range(n):
                        Y_r = M_cribs_all[:, dec_row_indices[r]]
                        if H2_rows[r].shape[0] > 0:
                            res2 = (Y_r @ H2_rows[r].T) % 2
                            viol2 += np.sum(res2 != 0, axis=1)

                    pass2_idxs = np.where(viol2 == 0)[0]
                    consistent_mod2 += len(pass2_idxs)

                    for t_i in pass2_idxs:
                        ok13 = True
                        for r in range(n):
                            Y_r = M_cribs_all[t_i, dec_row_indices[r]]
                            if H13_rows[r].shape[0] > 0 and np.any((H13_rows[r] @ Y_r) % 13 != 0):
                                ok13 = False
                                break
                        if ok13:
                            consistent_mod26 += 1
                            row_sols = []
                            for r in range(n):
                                yr = M_cribs_all[t_i, dec_row_indices[r]].tolist()
                                s2 = solve_linear_mod_p(X_rows[r], yr, 2)
                                s13 = solve_linear_mod_p(X_rows[r], yr, 13)
                                rs = enumerate_solutions_mod26(s2, s13, limit=200)
                                row_sols.append(rs)
                            if all(rs is not None for rs in row_sols):
                                label, knums, mode = transforms[t_i]
                                for combo in product(*row_sols):
                                    D = [row[:n] for row in combo]
                                    d = [row[n] for row in combo] if affine else [0] * n
                                    if is_invertible_mod26(D):
                                        m_full = hill_apply_nums(ct_nums, D, d, offset)
                                        m_in_poly = m_full if poly_alpha == hill_alpha else lut_h2p[m_full]
                                        p_full = poly_transform_nums(m_in_poly, knums, mode, "dec")
                                        pt_str = nums_to_text(p_full, poly_alpha)
                                        matched, _ = check_cribs(pt_str)
                                        ioc = index_of_coincidence(pt_str)
                                        invertible_solutions.append({
                                            "order": f"Poly->{n}x{n}Hill({'Aff' if affine else 'Lin'})",
                                            "transform": f"{label}|hill={hill_name}",
                                            "offset": offset,
                                            "matched": matched,
                                            "ioc": ioc,
                                            "pt": pt_str,
                                        })

                    if track_best_2x2 and n == 2:
                        top_idxs = np.argsort(viol2)[:1]
                        for t_i in top_idxs:
                            label, knums, mode = transforms[int(t_i)]
                            near_misses_for_2x2.append(
                                (int(viol2[t_i]), "Poly->2x2Hill", poly_alpha, hill_alpha, offset, affine, knums, mode, f"{label}|hill={hill_name}")
                            )

                    # ===== ORDER 2: nxn Hill -> Poly =====
                    total_configs += n_tr
                    Xf = fwd_X_aff if affine else fwd_X_lin
                    Hf2 = left_nullspace_mod_p(Xf, 2)
                    Hf13 = left_nullspace_mod_p(Xf, 13)

                    viol2_f = np.zeros(n_tr, dtype=np.int32)
                    for r in range(n):
                        Y_r = M_peeled_all[:, fwd_starts_arr + r]
                        if Hf2.shape[0] > 0:
                            res2 = (Y_r @ Hf2.T) % 2
                            viol2_f += np.sum(res2 != 0, axis=1)

                    pass2_f = np.where(viol2_f == 0)[0]
                    consistent_mod2 += len(pass2_f)

                    for t_i in pass2_f:
                        ok13 = True
                        for r in range(n):
                            Y_r = M_peeled_all[t_i, fwd_starts_arr + r]
                            if Hf13.shape[0] > 0 and np.any((Hf13 @ Y_r) % 13 != 0):
                                ok13 = False
                                break
                        if ok13:
                            consistent_mod26 += 1
                            row_sols = []
                            for r in range(n):
                                yr = M_peeled_all[t_i, fwd_starts_arr + r].tolist()
                                s2 = solve_linear_mod_p(Xf, yr, 2)
                                s13 = solve_linear_mod_p(Xf, yr, 13)
                                rs = enumerate_solutions_mod26(s2, s13, limit=200)
                                row_sols.append(rs)
                            if all(rs is not None for rs in row_sols):
                                label, knums, mode = transforms[t_i]
                                for combo in product(*row_sols):
                                    A = [row[:n] for row in combo]
                                    b = [row[n] for row in combo] if affine else [0] * n
                                    if is_invertible_mod26(A):
                                        D = mat_inv_mod26(A)
                                        assert D is not None
                                        d = [(-sum(D[r][j] * b[j] for j in range(n))) % 26 for r in range(n)]
                                        p_full = hill_apply_nums(M_peeled_all[t_i], D, d, offset)
                                        pt_str = nums_to_text(p_full, hill_alpha)
                                        matched, _ = check_cribs(pt_str)
                                        ioc = index_of_coincidence(pt_str)
                                        invertible_solutions.append({
                                            "order": f"{n}x{n}Hill({'Aff' if affine else 'Lin'})->Poly",
                                            "transform": f"{label}|hill={hill_name}",
                                            "offset": offset,
                                            "matched": matched,
                                            "ioc": ioc,
                                            "pt": pt_str,
                                        })

                    if track_best_2x2 and n == 2:
                        top_idxs = np.argsort(viol2_f)[:1]
                        for t_i in top_idxs:
                            label, knums, mode = transforms[int(t_i)]
                            near_misses_for_2x2.append(
                                (int(viol2_f[t_i]), "2x2Hill->Poly", poly_alpha, hill_alpha, offset, affine, knums, mode, f"{label}|hill={hill_name}")
                            )

    # Evaluate exact best crib match on top near-misses for 2x2 so we report true crib_best & IoC
    best_cand = {"matched": 0, "ioc": 0.0, "desc": "", "pt": ""}
    if invertible_solutions:
        top_sol = max(invertible_solutions, key=lambda x: (x["matched"], x["ioc"]))
        best_cand = {
            "matched": top_sol["matched"],
            "ioc": top_sol["ioc"],
            "desc": f"{top_sol['order']} | {top_sol['transform']} | off={top_sol['offset']}",
            "pt": top_sol["pt"],
        }
    elif track_best_2x2 and near_misses_for_2x2:
        near_misses_for_2x2.sort(key=lambda x: x[0])
        for _, order, poly_alpha, hill_alpha, offset, affine, knums, mode, label in near_misses_for_2x2[:24]:
            ct_nums = text_to_nums(K4_CIPHERTEXT, hill_alpha)
            h_idx = {ch: i for i, ch in enumerate(hill_alpha)}
            crib_p_nums_h = np.array([h_idx[CRIB_CHARS[pos]] for pos in CRIB_POSITIONS], dtype=np.int32)
            if order == "Poly->2x2Hill":
                m_cribs = poly_transform_text_to_nums(crib_str, poly_alpha, hill_alpha, knums, mode, "enc", CRIB_POS_ARR)
                cb0, pv0, cb1, pv1 = [], [], [], []
                for ci, pos in enumerate(CRIB_POSITIONS):
                    st = offset + ((pos - offset) // 2) * 2
                    r = (pos - offset) % 2
                    if r == 0:
                        cb0.append([ct_nums[st], ct_nums[st + 1]])
                        pv0.append(m_cribs[ci])
                    else:
                        cb1.append([ct_nums[st], ct_nums[st + 1]])
                        pv1.append(m_cribs[ci])
                _, D, d = fast_best_2x2_hill_from_dec_pairs(
                    np.array(cb0, dtype=np.int32), np.array(pv0, dtype=np.int32),
                    np.array(cb1, dtype=np.int32), np.array(pv1, dtype=np.int32),
                    affine,
                )
                if D is not None and d is not None:
                    m_full = hill_apply_nums(ct_nums, D, d, offset)
                    p_idx_map = {ch: i for i, ch in enumerate(poly_alpha)}
                    lut_h2p = np.array([p_idx_map[ch] for ch in hill_alpha], dtype=np.int32)
                    p_full = poly_transform_nums(lut_h2p[m_full], knums, mode, "dec")
                    pt_str = nums_to_text(p_full, poly_alpha)
                    matched, _ = check_cribs(pt_str)
                    ioc = index_of_coincidence(pt_str)
                    if (matched, ioc) > (best_cand["matched"], best_cand["ioc"]):
                        best_cand = {
                            "matched": matched,
                            "ioc": ioc,
                            "desc": f"{order}({'Aff' if affine else 'Lin'}) | {label} | off={offset}",
                            "pt": pt_str,
                        }
            else:
                peeled = poly_transform_text_to_nums(K4_CIPHERTEXT, poly_alpha, hill_alpha, knums, mode, "dec")
                cb0, pv0, cb1, pv1 = [], [], [], []
                for ci, pos in enumerate(CRIB_POSITIONS):
                    st = offset + ((pos - offset) // 2) * 2
                    r = (pos - offset) % 2
                    if r == 0:
                        cb0.append([peeled[st], peeled[st + 1]])
                        pv0.append(crib_p_nums_h[ci])
                    else:
                        cb1.append([peeled[st], peeled[st + 1]])
                        pv1.append(crib_p_nums_h[ci])
                _, D, d = fast_best_2x2_hill_from_dec_pairs(
                    np.array(cb0, dtype=np.int32), np.array(pv0, dtype=np.int32),
                    np.array(cb1, dtype=np.int32), np.array(pv1, dtype=np.int32),
                    affine,
                )
                if D is not None and d is not None:
                    p_full = hill_apply_nums(peeled, D, d, offset)
                    pt_str = nums_to_text(p_full, hill_alpha)
                    matched, _ = check_cribs(pt_str)
                    ioc = index_of_coincidence(pt_str)
                    if (matched, ioc) > (best_cand["matched"], best_cand["ioc"]):
                        best_cand = {
                            "matched": matched,
                            "ioc": ioc,
                            "desc": f"{order}({'Aff' if affine else 'Lin'}) | {label} | off={offset}",
                            "pt": pt_str,
                        }

    return {
        "n": n,
        "total_configs": total_configs,
        "consistent_mod2": consistent_mod2,
        "consistent_mod26": consistent_mod26,
        "invertible_solutions": invertible_solutions,
        "best_cand": best_cand,
    }


# ---------------------------------------------------------------------------
# Part A2: Arbitrary Short Periodic Vigenere (p = 2, 3, 4; + bonus 5, 6) x 2x2 Hill
# ---------------------------------------------------------------------------

def test_arbitrary_periodic_vig_2x2(
    alphabets: list[tuple[str, str]],
    periods: tuple[int, ...] = (2, 3, 4, 5, 6),
) -> dict:
    """Exact joint linear solver over F_2 and F_13 covering ALL 26^p keys simultaneously.

    Note: Variant Beaufort (-K) and Beaufort (K - X, equivalent to -A / -D) lie in the
    exact same linear solution space, so this covers Vig, Beau, and Var exhaustively!
    """
    systems_tested = 0
    total_key_configs_covered = 0
    consistent_mod2 = 0
    consistent_mod13 = 0
    consistent_mod26 = 0
    invertible_solutions: list[dict] = []

    for alpha_name, alpha in alphabets:
        ct_nums = text_to_nums(K4_CIPHERTEXT, alpha)
        idx = {ch: i for i, ch in enumerate(alpha)}

        for p in periods:
            for offset in (0, 1):
                fwd_starts = complete_crib_block_starts(2, offset)
                for affine in (False, True):
                    # --- Order 1: Vig(p) -> 2x2 Hill ---
                    # D_{r,0}*C0 + D_{r,1}*C1 (+ d_r) - K[pos % p] = P[pos] (mod q)
                    # Unknowns: [D00, D01, D10, D11, (d0, d1), K0..K_{p-1}]
                    systems_tested += 1
                    total_key_configs_covered += 26 ** p
                    n_hill = 6 if affine else 4
                    n_vars = n_hill + p
                    M_sys: list[list[int]] = []
                    rhs: list[int] = []
                    for pos in CRIB_POSITIONS:
                        st = offset + ((pos - offset) // 2) * 2
                        r = (pos - offset) % 2
                        row = [0] * n_vars
                        row[2 * r] = int(ct_nums[st])
                        row[2 * r + 1] = int(ct_nums[st + 1])
                        if affine:
                            row[4 + r] = 1
                        row[n_hill + (pos % p)] = -1
                        M_sys.append(row)
                        rhs.append(idx[CRIB_CHARS[pos]])

                    s2 = solve_linear_mod_p(M_sys, rhs, 2)
                    s13 = solve_linear_mod_p(M_sys, rhs, 13)
                    if s2["consistent"]:
                        consistent_mod2 += 1
                    if s13["consistent"]:
                        consistent_mod13 += 1
                    if s2["consistent"] and s13["consistent"]:
                        consistent_mod26 += 1
                        sols = enumerate_solutions_mod26(s2, s13, limit=2000)
                        if sols:
                            for v in sols:
                                D = [[v[0], v[1]], [v[2], v[3]]]
                                d = [v[4], v[5]] if affine else [0, 0]
                                knums = np.array(v[n_hill:], dtype=np.int32)
                                if is_invertible_mod26(D):
                                    m_full = hill_apply_nums(ct_nums, D, d, offset)
                                    p_full = poly_transform_nums(m_full, knums, "vig", "dec")
                                    pt_str = nums_to_text(p_full, alpha)
                                    matched, _ = check_cribs(pt_str)
                                    ioc = index_of_coincidence(pt_str)
                                    invertible_solutions.append({
                                        "order": f"Vig(p={p})->2x2Hill({'Aff' if affine else 'Lin'})",
                                        "alphabet": alpha_name,
                                        "offset": offset,
                                        "matched": matched,
                                        "ioc": ioc,
                                        "pt": pt_str,
                                    })

                    # --- Order 2: 2x2 Hill -> Vig(p) ---
                    # A_{r,0}*P0 + A_{r,1}*P1 (+ b_r) + K[(st+r) % p] = C[st+r] (mod q)
                    systems_tested += 1
                    total_key_configs_covered += 26 ** p
                    M_sys2: list[list[int]] = []
                    rhs2: list[int] = []
                    for st in fwd_starts:
                        p0 = idx[CRIB_CHARS[st]]
                        p1 = idx[CRIB_CHARS[st + 1]]
                        for r in (0, 1):
                            row = [0] * n_vars
                            row[2 * r] = p0
                            row[2 * r + 1] = p1
                            if affine:
                                row[4 + r] = 1
                            row[n_hill + ((st + r) % p)] = 1
                            M_sys2.append(row)
                            rhs2.append(int(ct_nums[st + r]))

                    s2_f = solve_linear_mod_p(M_sys2, rhs2, 2)
                    s13_f = solve_linear_mod_p(M_sys2, rhs2, 13)
                    if s2_f["consistent"]:
                        consistent_mod2 += 1
                    if s13_f["consistent"]:
                        consistent_mod13 += 1
                    if s2_f["consistent"] and s13_f["consistent"]:
                        consistent_mod26 += 1
                        sols = enumerate_solutions_mod26(s2_f, s13_f, limit=2000)
                        if sols:
                            for v in sols:
                                A = [[v[0], v[1]], [v[2], v[3]]]
                                b = [v[4], v[5]] if affine else [0, 0]
                                knums = np.array(v[n_hill:], dtype=np.int32)
                                if is_invertible_mod26(A):
                                    D = mat_inv_mod26(A)
                                    assert D is not None
                                    d = [(-sum(D[r][j] * b[j] for j in range(2))) % 26 for r in range(2)]
                                    peeled = poly_transform_nums(ct_nums, knums, "vig", "dec")
                                    p_full = hill_apply_nums(peeled, D, d, offset)
                                    pt_str = nums_to_text(p_full, alpha)
                                    matched, _ = check_cribs(pt_str)
                                    ioc = index_of_coincidence(pt_str)
                                    invertible_solutions.append({
                                        "order": f"2x2Hill({'Aff' if affine else 'Lin'})->Vig(p={p})",
                                        "alphabet": alpha_name,
                                        "offset": offset,
                                        "matched": matched,
                                        "ioc": ioc,
                                        "pt": pt_str,
                                    })

    return {
        "systems_tested": systems_tested,
        "total_key_configs_covered": total_key_configs_covered,
        "consistent_mod2": consistent_mod2,
        "consistent_mod13": consistent_mod13,
        "consistent_mod26": consistent_mod26,
        "invertible_solutions": invertible_solutions,
    }


# ---------------------------------------------------------------------------
# Part B: Columnar Transposition (w=2..7 all 5,912 perms + keywords w=8..14) x 2x2 Hill
# ---------------------------------------------------------------------------

def build_columnar_transpositions() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (labels, fwd_maps_all, inv_maps_all) for w=2..7 (5,912) + keywords w=8..14,
    including both standard (write-rows/read-cols) and inverse (write-cols/read-rows) directions.
    """
    labels: list[str] = []
    fwd_list: list[np.ndarray] = []
    inv_list: list[np.ndarray] = []
    seen_perms: set[tuple[int, ...]] = set()

    def _add(label: str, fwd: np.ndarray, inv: np.ndarray) -> None:
        labels.append(label)
        fwd_list.append(fwd)
        inv_list.append(inv)
        # Also include inverse irregular columnar direction (write cols, read rows)
        labels.append(f"{label}[rev]")
        fwd_list.append(inv)
        inv_list.append(fwd)

    # All 5,912 permutations for w = 2..7
    for w in range(2, 8):
        for perm in permutations(range(w)):
            fwd, inv = columnar_maps(w, perm)
            _add(f"w={w}:{perm}", fwd, inv)
            seen_perms.add(perm)

    # Keyword columnar transpositions for w = 8..14 (both direct and inverse column order)
    for kw in KEYWORDS:
        if 8 <= len(kw) <= 14:
            perm = keyword_to_col_perm(kw)
            if perm not in seen_perms:
                seen_perms.add(perm)
                fwd, inv = columnar_maps(len(kw), perm)
                _add(f"kw={kw}(w={len(kw)})", fwd, inv)
            inv_perm = tuple(int(np.argsort(perm)[i]) for i in range(len(perm)))
            if inv_perm not in seen_perms:
                seen_perms.add(inv_perm)
                fwd, inv = columnar_maps(len(kw), inv_perm)
                _add(f"kw_inv={kw}(w={len(kw)})", fwd, inv)

    return labels, np.stack(fwd_list, axis=0), np.stack(inv_list, axis=0)


def test_columnar_times_2x2_hill(alphabets: list[tuple[str, str]]) -> dict:
    """Test both orders: (ColTrans -> 2x2 Hill) and (2x2 Hill -> ColTrans)."""
    labels, fwd_all, inv_all = build_columnar_transpositions()
    n_trans = len(labels)
    total_configs = 0
    consistent_mod2 = 0
    consistent_mod26 = 0
    invertible_solutions: list[dict] = []
    best_cand = {"matched": 0, "ioc": 0.0, "desc": "", "pt": ""}

    # Pre-slice fwd_all at CRIB_POSITIONS for Order B2 (ColTrans -> Hill): shape (n_trans, 24)
    J_cribs_all = fwd_all[:, CRIB_POS_ARR]

    # Nonzero row vectors (a0, a1, b) mod 2 for Order B2
    # Indices 0..2 are linear (b=0), indices 3..5 are affine (b=1)
    vecs_mod2 = [(0, 1, 0), (1, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)]

    # Keep a few lowest-violation candidates for exact 2x2 best-crib-match reporting
    sample_near_misses: list[tuple[int, str, str, int, bool, int]] = []

    for alpha_name, alpha in alphabets:
        ct_nums = text_to_nums(K4_CIPHERTEXT, alpha)
        idx = {ch: i for i, ch in enumerate(alpha)}
        crib_p_nums = np.array([idx[CRIB_CHARS[pos]] for pos in CRIB_POSITIONS], dtype=np.int32)
        crib_p_bits = crib_p_nums & 1  # (24,)

        for offset in (0, 1):
            # ===== ORDER B1: 2x2 Hill -> ColTrans =====
            # M = ColTrans_inv(C), so M[i] = C[fwd_map[i]]
            fwd_starts = complete_crib_block_starts(2, offset)
            fwd_starts_arr = np.array(fwd_starts, dtype=np.int32)
            # Extract M[start] and M[start+1] for all transpositions: shape (n_trans, 11)
            M_r0 = ct_nums[fwd_all[:, fwd_starts_arr]]
            M_r1 = ct_nums[fwd_all[:, fwd_starts_arr + 1]]

            X_lin = [[idx[CRIB_CHARS[s]], idx[CRIB_CHARS[s + 1]]] for s in fwd_starts]
            X_aff = [row + [1] for row in X_lin]

            for affine in (False, True):
                total_configs += n_trans
                Xf = X_aff if affine else X_lin
                Hf2 = left_nullspace_mod_p(Xf, 2)
                Hf13 = left_nullspace_mod_p(Xf, 13)

                v0 = np.sum(((M_r0 @ Hf2.T) % 2) != 0, axis=1)
                v1 = np.sum(((M_r1 @ Hf2.T) % 2) != 0, axis=1)
                viol_tot = v0 + v1
                pass2 = np.where(viol_tot == 0)[0]
                consistent_mod2 += len(pass2)

                if len(pass2) > 0:
                    for t_i in pass2:
                        ok13 = (
                            np.all((Hf13 @ M_r0[t_i]) % 13 == 0)
                            and np.all((Hf13 @ M_r1[t_i]) % 13 == 0)
                        )
                        if ok13:
                            consistent_mod26 += 1
                            rs0 = enumerate_solutions_mod26(
                                solve_linear_mod_p(Xf, M_r0[t_i].tolist(), 2),
                                solve_linear_mod_p(Xf, M_r0[t_i].tolist(), 13),
                                limit=200,
                            )
                            rs1 = enumerate_solutions_mod26(
                                solve_linear_mod_p(Xf, M_r1[t_i].tolist(), 2),
                                solve_linear_mod_p(Xf, M_r1[t_i].tolist(), 13),
                                limit=200,
                            )
                            if rs0 and rs1:
                                m_full = ct_nums[fwd_all[t_i]]
                                for r0_v in rs0:
                                    for r1_v in rs1:
                                        A = [r0_v[:2], r1_v[:2]]
                                        b = [r0_v[2], r1_v[2]] if affine else [0, 0]
                                        if is_invertible_mod26(A):
                                            D = mat_inv_mod26(A)
                                            assert D is not None
                                            d = [(-sum(D[r][j] * b[j] for j in range(2))) % 26 for r in range(2)]
                                            p_full = hill_apply_nums(m_full, D, d, offset)
                                            pt_str = nums_to_text(p_full, alpha)
                                            matched, _ = check_cribs(pt_str)
                                            ioc = index_of_coincidence(pt_str)
                                            invertible_solutions.append({
                                                "order": f"2x2Hill({'Aff' if affine else 'Lin'})->ColTrans",
                                                "alphabet": alpha_name,
                                                "trans": labels[int(t_i)],
                                                "offset": offset,
                                                "matched": matched,
                                                "ioc": ioc,
                                                "pt": pt_str,
                                            })

                best_idx = int(np.argmin(viol_tot))
                sample_near_misses.append((int(viol_tot[best_idx]), "2x2Hill->ColTrans", alpha, offset, affine, best_idx))

            # ===== ORDER B2: ColTrans -> 2x2 Hill =====
            # P -> M (M[fwd[pos]] = P[pos]) -> C = Hill(M)
            # Decryption form: D_r * C_block + d_r = P[pos] for j = fwd[pos] in blocked region
            valid_mask = (J_cribs_all >= offset) & (J_cribs_all < offset + 96)  # (n_trans, 24)
            r0_mask = valid_mask & (((J_cribs_all - offset) & 1) == 0)
            r1_mask = valid_mask & (((J_cribs_all - offset) & 1) == 1)

            # Precompute predicted bit for every j in 0..96 and every mod-2 vector v in 0..5
            pred_bits = np.zeros((6, K4_LEN), dtype=np.int32)
            for j in range(offset, offset + 96):
                st = offset + ((j - offset) // 2) * 2
                c0 = int(ct_nums[st]) & 1
                c1 = int(ct_nums[st + 1]) & 1
                for vi, (a0, a1, b) in enumerate(vecs_mod2):
                    pred_bits[vi, j] = (a0 * c0 + a1 * c1 + b) & 1

            # Check each vector's mismatches on r0 and r1 for all transpositions at once
            mism_r0 = np.empty((6, n_trans), dtype=np.int32)
            mism_r1 = np.empty((6, n_trans), dtype=np.int32)
            for vi in range(6):
                neq = pred_bits[vi, J_cribs_all] != crib_p_bits[None, :]  # (n_trans, 24)
                mism_r0[vi] = np.sum(neq & r0_mask, axis=1)
                mism_r1[vi] = np.sum(neq & r1_mask, axis=1)

            for affine in (False, True):
                total_configs += n_trans
                v_limit = 6 if affine else 3
                # Invertible mod 2 requires (a0, a1) of row 0 != (a0, a1) of row 1 (i.e. vi0 % 3 != vi1 % 3)
                best_pair_viol = np.full(n_trans, 99, dtype=np.int32)
                for vi0 in range(v_limit):
                    for vi1 in range(v_limit):
                        if (vi0 % 3) == (vi1 % 3):
                            continue
                        tot_v = mism_r0[vi0] + mism_r1[vi1]
                        best_pair_viol = np.minimum(best_pair_viol, tot_v)

                pass2_b2 = np.where(best_pair_viol == 0)[0]
                consistent_mod2 += len(pass2_b2)

                for t_i in pass2_b2:
                    # Build exact mod-13 (and mod-2) decryption equations for this transposition
                    X_r = [[], []]
                    y_r = [[], []]
                    unblocked_ok = True
                    for ci, pos in enumerate(CRIB_POSITIONS):
                        j = int(J_cribs_all[t_i, ci])
                        if j < offset or j >= offset + 96:
                            if int(ct_nums[j]) != int(crib_p_nums[ci]):
                                unblocked_ok = False
                            continue
                        st = offset + ((j - offset) // 2) * 2
                        r = (j - offset) % 2
                        row = [int(ct_nums[st]), int(ct_nums[st + 1])] + ([1] if affine else [])
                        X_r[r].append(row)
                        y_r[r].append(int(crib_p_nums[ci]))
                    if not unblocked_ok:
                        continue
                    s13_0 = solve_linear_mod_p(X_r[0], y_r[0], 13)
                    s13_1 = solve_linear_mod_p(X_r[1], y_r[1], 13)
                    if s13_0["consistent"] and s13_1["consistent"]:
                        s2_0 = solve_linear_mod_p(X_r[0], y_r[0], 2)
                        s2_1 = solve_linear_mod_p(X_r[1], y_r[1], 2)
                        if s2_0["consistent"] and s2_1["consistent"]:
                            consistent_mod26 += 1
                            rs0 = enumerate_solutions_mod26(s2_0, s13_0, limit=200)
                            rs1 = enumerate_solutions_mod26(s2_1, s13_1, limit=200)
                            if rs0 and rs1:
                                for r0_v in rs0:
                                    for r1_v in rs1:
                                        D = [r0_v[:2], r1_v[:2]]
                                        d = [r0_v[2], r1_v[2]] if affine else [0, 0]
                                        if is_invertible_mod26(D):
                                            m_full = hill_apply_nums(ct_nums, D, d, offset)
                                            # P[i] = M[fwd[i]]
                                            p_full = m_full[fwd_all[t_i]]
                                            pt_str = nums_to_text(p_full, alpha)
                                            matched, _ = check_cribs(pt_str)
                                            ioc = index_of_coincidence(pt_str)
                                            invertible_solutions.append({
                                                "order": f"ColTrans->2x2Hill({'Aff' if affine else 'Lin'})",
                                                "alphabet": alpha_name,
                                                "trans": labels[int(t_i)],
                                                "offset": offset,
                                                "matched": matched,
                                                "ioc": ioc,
                                                "pt": pt_str,
                                            })

                best_idx = int(np.argmin(best_pair_viol))
                sample_near_misses.append((int(best_pair_viol[best_idx]), "ColTrans->2x2Hill", alpha, offset, affine, best_idx))

    # Score best candidate for reporting
    if invertible_solutions:
        top_sol = max(invertible_solutions, key=lambda x: (x["matched"], x["ioc"]))
        best_cand = {
            "matched": top_sol["matched"],
            "ioc": top_sol["ioc"],
            "desc": f"{top_sol['order']} | {top_sol['alphabet']} | {top_sol['trans']} | off={top_sol['offset']}",
            "pt": top_sol["pt"],
        }
    else:
        sample_near_misses.sort(key=lambda x: x[0])
        for _, order, alpha, offset, affine, t_i in sample_near_misses[:12]:
            ct_nums = text_to_nums(K4_CIPHERTEXT, alpha)
            idx = {ch: i for i, ch in enumerate(alpha)}
            crib_p_nums = np.array([idx[CRIB_CHARS[pos]] for pos in CRIB_POSITIONS], dtype=np.int32)
            if order == "2x2Hill->ColTrans":
                m_full = ct_nums[fwd_all[t_i]]
                cb0, pv0, cb1, pv1 = [], [], [], []
                for ci, pos in enumerate(CRIB_POSITIONS):
                    st = offset + ((pos - offset) // 2) * 2
                    r = (pos - offset) % 2
                    if r == 0:
                        cb0.append([m_full[st], m_full[st + 1]])
                        pv0.append(crib_p_nums[ci])
                    else:
                        cb1.append([m_full[st], m_full[st + 1]])
                        pv1.append(crib_p_nums[ci])
                _, D, d = fast_best_2x2_hill_from_dec_pairs(
                    np.array(cb0, dtype=np.int32), np.array(pv0, dtype=np.int32),
                    np.array(cb1, dtype=np.int32), np.array(pv1, dtype=np.int32),
                    affine,
                )
                if D is not None and d is not None:
                    p_full = hill_apply_nums(m_full, D, d, offset)
                    pt_str = nums_to_text(p_full, alpha)
                    matched, _ = check_cribs(pt_str)
                    ioc = index_of_coincidence(pt_str)
                    if (matched, ioc) > (best_cand["matched"], best_cand["ioc"]):
                        best_cand = {
                            "matched": matched,
                            "ioc": ioc,
                            "desc": f"{order}({'Aff' if affine else 'Lin'}) | {labels[t_i]} | off={offset}",
                            "pt": pt_str,
                        }
            else:
                cb0, pv0, cb1, pv1 = [], [], [], []
                for ci, pos in enumerate(CRIB_POSITIONS):
                    j = int(J_cribs_all[t_i, ci])
                    if j < offset or j >= offset + 96:
                        continue
                    st = offset + ((j - offset) // 2) * 2
                    r = (j - offset) % 2
                    if r == 0:
                        cb0.append([ct_nums[st], ct_nums[st + 1]])
                        pv0.append(crib_p_nums[ci])
                    else:
                        cb1.append([ct_nums[st], ct_nums[st + 1]])
                        pv1.append(crib_p_nums[ci])
                _, D, d = fast_best_2x2_hill_from_dec_pairs(
                    np.array(cb0, dtype=np.int32), np.array(pv0, dtype=np.int32),
                    np.array(cb1, dtype=np.int32), np.array(pv1, dtype=np.int32),
                    affine,
                )
                if D is not None and d is not None:
                    m_full = hill_apply_nums(ct_nums, D, d, offset)
                    p_full = m_full[fwd_all[t_i]]
                    pt_str = nums_to_text(p_full, alpha)
                    matched, _ = check_cribs(pt_str)
                    ioc = index_of_coincidence(pt_str)
                    if (matched, ioc) > (best_cand["matched"], best_cand["ioc"]):
                        best_cand = {
                            "matched": matched,
                            "ioc": ioc,
                            "desc": f"{order}({'Aff' if affine else 'Lin'}) | {labels[t_i]} | off={offset}",
                            "pt": pt_str,
                        }

    return {
        "n_trans": n_trans,
        "total_configs": total_configs,
        "consistent_mod2": consistent_mod2,
        "consistent_mod26": consistent_mod26,
        "invertible_solutions": invertible_solutions,
        "best_cand": best_cand,
    }


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H23: Two-Stage Hybrid Hill (2x2 & 3x3) x Poly / Columnar Transposition")
    print("=" * 78)

    # 0. Self-test on synthetic ciphertexts
    run_self_tests()
    print(f"[Self-test] All synthetic 2-stage Hill recovery checks PASSED ({time.perf_counter() - t0:.2f}s)")

    alphabets = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
        ("HILL", make_keyed_alphabet("HILL")),
    ]
    print(f"Keywords loaded: {len(KEYWORDS)} | Alphabets: {[a[0] for a in alphabets]}")

    # A1. Poly (70+ keywords x 3 alphabets x Vig/Beau/Var/Quag3) x 2x2 Hill
    t_a1 = time.perf_counter()
    res_a1 = test_poly_times_hill_nxn(2, alphabets, track_best_2x2=True)
    print(f"\n--- Part A1: Polyalphabetic ({len(KEYWORDS)} keywords) x 2x2 Hill / Affine Hill ---")
    print(f"  Configs tested        : {res_a1['total_configs']:,}")
    print(f"  Consistent mod 2      : {res_a1['consistent_mod2']:,}")
    print(f"  Consistent mod 26     : {res_a1['consistent_mod26']:,}")
    print(f"  Invertible 2x2 sols   : {len(res_a1['invertible_solutions'])}")
    print(f"  Best sampled candidate: {res_a1['best_cand']['matched']}/24 | IoC={res_a1['best_cand']['ioc']:.4f} | {res_a1['best_cand']['desc']}")
    print(f"  Elapsed               : {time.perf_counter() - t_a1:.2f}s")

    # A2. Arbitrary short periodic Vig/Beau/Var (p = 2, 3, 4; + bonus 5, 6) x 2x2 Hill
    t_a2 = time.perf_counter()
    res_a2_core = test_arbitrary_periodic_vig_2x2(alphabets, periods=(2, 3, 4))
    res_a2_ext = test_arbitrary_periodic_vig_2x2(alphabets, periods=(5, 6))
    print(f"\n--- Part A2: Arbitrary Periodic Vig/Beau/Var x 2x2 Hill / Affine Hill ---")
    print(f"  p=2..4 systems tested : {res_a2_core['systems_tested']} (covers {res_a2_core['total_key_configs_covered']:,} key configs)")
    print(f"  p=2..4 mod2 / mod13   : {res_a2_core['consistent_mod2']} / {res_a2_core['consistent_mod13']} | mod26: {res_a2_core['consistent_mod26']} | inv_sols: {len(res_a2_core['invertible_solutions'])}")
    print(f"  p=5..6 systems tested : {res_a2_ext['systems_tested']} (covers {res_a2_ext['total_key_configs_covered']:,} key configs)")
    print(f"  p=5..6 mod2 / mod13   : {res_a2_ext['consistent_mod2']} / {res_a2_ext['consistent_mod13']} | mod26: {res_a2_ext['consistent_mod26']} | inv_sols: {len(res_a2_ext['invertible_solutions'])}")
    print(f"  Elapsed               : {time.perf_counter() - t_a2:.2f}s")

    # B. Columnar Transposition (w=2..7 all 5,912 perms + keywords w=8..14) x 2x2 Hill
    t_b = time.perf_counter()
    res_b = test_columnar_times_2x2_hill(alphabets)
    print(f"\n--- Part B: Columnar Transposition ({res_b['n_trans']:,} perms) x 2x2 Hill / Affine Hill ---")
    print(f"  Configs tested        : {res_b['total_configs']:,}")
    print(f"  Consistent mod 2      : {res_b['consistent_mod2']:,}")
    print(f"  Consistent mod 26     : {res_b['consistent_mod26']:,}")
    print(f"  Invertible 2x2 sols   : {len(res_b['invertible_solutions'])}")
    print(f"  Best sampled candidate: {res_b['best_cand']['matched']}/24 | IoC={res_b['best_cand']['ioc']:.4f} | {res_b['best_cand']['desc']}")
    print(f"  Elapsed               : {time.perf_counter() - t_b:.2f}s")

    # C. Poly (70+ keywords x 3 alphabets x Vig/Beau/Var/Quag3) x 3x3 Hill
    t_c = time.perf_counter()
    res_c = test_poly_times_hill_nxn(3, alphabets, track_best_2x2=False)
    print(f"\n--- Part C: Polyalphabetic ({len(KEYWORDS)} keywords) x 3x3 Hill / Affine Hill ---")
    print(f"  Configs tested        : {res_c['total_configs']:,}")
    print(f"  Consistent mod 2      : {res_c['consistent_mod2']:,}")
    print(f"  Consistent mod 26     : {res_c['consistent_mod26']:,}")
    print(f"  Invertible 3x3 sols   : {len(res_c['invertible_solutions'])}")
    print(f"  Elapsed               : {time.perf_counter() - t_c:.2f}s")

    # Summary
    all_sols = (
        res_a1["invertible_solutions"]
        + res_a2_core["invertible_solutions"]
        + res_a2_ext["invertible_solutions"]
        + res_b["invertible_solutions"]
        + res_c["invertible_solutions"]
    )
    explicit_tested = (
        res_a1["total_configs"]
        + res_a2_core["systems_tested"]
        + res_a2_ext["systems_tested"]
        + res_b["total_configs"]
        + res_c["total_configs"]
    )
    overall_best = max(
        [res_a1["best_cand"], res_b["best_cand"]],
        key=lambda x: (x["matched"], x["ioc"]),
    )
    if all_sols:
        top = max(all_sols, key=lambda x: (x["matched"], x["ioc"]))
        if (top["matched"], top["ioc"]) > (overall_best["matched"], overall_best["ioc"]):
            overall_best = {
                "matched": top["matched"],
                "ioc": top["ioc"],
                "desc": str(top),
                "pt": top["pt"],
            }

    total_time = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print("H23 OVERALL SUMMARY")
    print("=" * 78)
    print(f"  Explicit algebraic configs tested : {explicit_tested:,}")
    print(f"  Implicit periodic key configs     : {res_a2_core['total_key_configs_covered'] + res_a2_ext['total_key_configs_covered']:,} (p=2..6 exact linear solver)")
    print(f"  Total exact invertible solutions  : {len(all_sols)}")
    print(f"  Overall best sampled crib match   : {overall_best['matched']}/24 (IoC={overall_best['ioc']:.4f})")
    print(f"  Best candidate desc               : {overall_best['desc']}")
    print(f"  Total elapsed time                : {total_time:.2f}s")
    status = "promising" if len(all_sols) > 0 or overall_best["matched"] >= 16 else "ruled_out"
    print(f"  Recommended status                : {status}")


if __name__ == "__main__":
    main()
