"""Experiment H60: Two-Stage Hybrid — Transposition x CBC Previous-Character Feedback Polyalphabetic.

Closes the untouched 2-stage gap combining H31 (CBC previous-character feedback) with
transposition for Kryptos K4:

  1. Composition orders (both directions):
       - Order 1 (CBC -> Trans): P -> CBC -> M -> Trans -> C
       - Order 2 (Trans -> CBC): P -> Trans -> M -> CBC -> C
  2. CBC Polyalphabetic model:
       - Vigenere: C_i = (P_i + K_{i%p} + s * C_{i-L}) mod 26
       - Beaufort: C_i = (K_{i%p} - P_i + s * C_{i-L}) mod 26
       - Variant:  C_i = (P_i - K_{i%p} + s * C_{i-L}) mod 26
         (Note: Variant with key K is algebraically identical to Vigenere with key -K mod 26;
          both crib counts and decrypted plaintexts are identical, verified in self-tests.)
       - Parameters: s in {+1, -1}, lag L = 1..7, period p = 1..12,
         alphabets in {STD, KRYPTOS}.
       - For Trans -> CBC, we test IV = 0 (matching H31) AND check whether arbitrary IV
         at positions j < L can yield any 24/24 crib match.
  3. Transpositions (all deduplicated 97-char permutations, both forward & inverse):
       - Columnar w = 2..6: all 872 column orders (fwd & inv)
       - Columnar w = 7:    all 5,040 column orders (fwd & inv) [total w=2..7: 5,912 orders]
       - Kryptos keywords w = 7..14: curated Kryptos/historical keywords (fwd & inv)
       - K3-style matrix rotations: N in {96, 98, 99, 100} single & double 90-deg CW/CCW
         rotations with start/end/split padding (fwd & inv)

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np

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
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
assert len(CRIB_POS) == 24
CRIB_PT_CHARS = [CRIB_CHARS[int(i)] for i in CRIB_POS]

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

ALPHABETS: list[tuple[str, str, dict[str, int]]] = [
    ("STD", STD_ALPHABET, STD_IDX),
    ("KRYPTOS", KRYPTOS_ALPHABET, KRY_IDX),
]

CT_VALS: dict[str, np.ndarray] = {
    name: np.array([idx[c] for c in K4_CIPHERTEXT], dtype=np.int16)
    for name, _, idx in ALPHABETS
}
PT_CRIB_VALS: dict[str, np.ndarray] = {
    name: np.array([idx[c] for c in CRIB_PT_CHARS], dtype=np.int16)
    for name, _, idx in ALPHABETS
}

LAGS = tuple(range(1, 8))       # L = 1..7
PERIODS = tuple(range(1, 13))   # p = 1..12
SIGNS = (1, -1)                 # s in {+1, -1}
MODES_DISTINCT = ("vigenere", "beaufort")  # variant == vigenere(-K)

# Kryptos / historical keywords of length 7..14 for columnar transposition
KRYPTOS_KEYWORDS_7_14: list[str] = [
    "KRYPTOS", "SANBORN", "SCHEIDT", "LANGLEY", "COMPASS", "CENTRAL",
    "SCULPTURE", "ABSCISSA", "LAYERTWO", "IQLUSION", "ILLUSION", "MAGNETIC",
    "IDBYROWS", "MERIDIAN", "LATITUDE", "LONGITUDE", "INVISIBLE", "VIRTUALLY",
    "LODESTONE", "EDSCHEIDT", "WONDERFUL", "WHIRLPOOL", "NORTHWEST", "SOUTHEAST",
    "SOUTHWEST", "NORTHEAST", "PALIMPSEST", "DESPARATLY", "JIMSANBORN", "BERLINWALL",
    "CLOCKTOWER", "BERLINCLOCK", "WELTZEITUHR", "UNDERGRUUND", "COORDINATES",
    "TUTANKHAMUN", "INTERPRETATU", "SHADOWFORCES", "INTELLIGENCE", "HOWARDCARTER",
    "EASTNORTHEAST", "MENGENLEHREUHR", "ALEXANDERPLATZ", "SUBTLESHADING",
    "ABSENCEOFLIGHT", "LUCIDMEMORY", "DARKNESS", "POSITION", "UNKNOWN",
    "VIRGINIA", "CHAMBER", "ENIGMA1", "QUAGMIRE", "VIGENERE", "BEAUFORT",
]


# =============================================================================
# Core CBC & Transposition Primitives
# =============================================================================

def cbc_encrypt(
    pt_vals: list[int] | np.ndarray,
    key: list[int],
    mode: str,
    sign: int,
    lag: int,
    iv: list[int] | None = None,
) -> list[int]:
    """Encrypt numeric plaintext values using periodic + previous-CT feedback (CBC)."""
    p = len(key)
    out: list[int] = [0] * len(pt_vals)
    for i, pv in enumerate(pt_vals):
        if i >= lag:
            fb = sign * out[i - lag]
        else:
            fb = sign * iv[i] if iv is not None else 0
        kv = key[i % p]
        if mode == "vigenere":
            out[i] = (int(pv) + kv + fb) % 26
        elif mode == "beaufort":
            out[i] = (kv - int(pv) + fb) % 26
        elif mode == "variant":
            out[i] = (int(pv) - kv + fb) % 26
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return out


def cbc_decrypt(
    ct_vals: list[int] | np.ndarray,
    key: list[int],
    mode: str,
    sign: int,
    lag: int,
    iv: list[int] | None = None,
) -> list[int]:
    """Decrypt numeric ciphertext values using periodic + previous-CT feedback (CBC)."""
    p = len(key)
    out: list[int] = [0] * len(ct_vals)
    for i, cv in enumerate(ct_vals):
        if i >= lag:
            fb = sign * int(ct_vals[i - lag])
        else:
            fb = sign * iv[i] if iv is not None else 0
        kv = key[i % p]
        if mode == "vigenere":
            out[i] = (int(cv) - kv - fb) % 26
        elif mode == "beaufort":
            out[i] = (kv - int(cv) + fb) % 26
        elif mode == "variant":
            out[i] = (int(cv) + kv - fb) % 26
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return out


def invert_perm(perm: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Return inverse permutation inv where inv[perm[j]] = j."""
    inv = [0] * len(perm)
    for dst, src in enumerate(perm):
        inv[src] = dst
    return tuple(inv)


def apply_perm(seq: list[int] | np.ndarray, perm: tuple[int, ...] | np.ndarray) -> list[int]:
    """Apply permutation: out[j] = seq[perm[j]]."""
    return [int(seq[int(idx)]) for idx in perm]


def columnar_perm(col_order: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    """Forward (encrypt) columnar transposition permutation for length n.

    Write 0..n-1 row-by-row into w = len(col_order) columns; read off columns
    in order col_order[0], col_order[1], ...
    Returns perm where out[j] = inp[perm[j]].
    """
    w = len(col_order)
    out: list[int] = []
    for c in col_order:
        out.extend(range(c, n, w))
    return tuple(out)


def keyword_to_col_order(keyword: str) -> tuple[int, ...]:
    """Convert a keyword to its standard columnar read-out order (stable alphabetical)."""
    indexed = sorted(range(len(keyword)), key=lambda i: (keyword[i], i))
    return tuple(indexed)


# =============================================================================
# K3-Style Matrix Rotation Generator (N in {96, 98, 99, 100})
# =============================================================================

def _factor_pairs(n: int) -> list[tuple[int, int]]:
    return [(r, n // r) for r in range(2, n) if n % r == 0]


def _rot_perm(rows: int, cols: int, cw: bool) -> list[int]:
    out: list[int] = []
    if cw:
        for c in range(cols):
            for r in range(rows):
                out.append((rows - 1 - r) * cols + c)
    else:
        for c in range(cols):
            for r in range(rows):
                out.append(r * cols + (cols - 1 - c))
    return out


def _compose(p2: list[int], p1: list[int]) -> list[int]:
    return [p1[idx] for idx in p2]


def _apply_rot_to_97(perm_n: list[int], n: int, pad_start: int) -> tuple[int, ...]:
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


def generate_k3_rot_perms() -> list[tuple[str, tuple[int, ...]]]:
    """Generate K3-style single & double 90-deg rotations for N in {96, 98, 99, 100}."""
    out: list[tuple[str, tuple[int, ...]]] = []
    for n in (96, 98, 99, 100):
        pairs = _factor_pairs(n)
        pad_starts = [0, 1] if n == 96 else list(range(n - 97 + 1))
        for r1, c1 in pairs:
            for cw1 in (True, False):
                p1 = _rot_perm(r1, c1, cw1)
                d1 = "CW" if cw1 else "CCW"
                for ps in pad_starts:
                    p97 = _apply_rot_to_97(p1, n, ps)
                    lbl = f"K3rot(n={n},{r1}x{c1}{d1},ps={ps})"
                    out.append((lbl, p97))
                    out.append((lbl + "_inv", invert_perm(p97)))
                for r2, c2 in pairs:
                    for cw2 in (True, False):
                        p2 = _rot_perm(r2, c2, cw2)
                        p12 = _compose(p2, p1)
                        d2 = "CW" if cw2 else "CCW"
                        for ps in pad_starts:
                            p97 = _apply_rot_to_97(p12, n, ps)
                            lbl = f"K3rot2(n={n},{r1}x{c1}{d1}->{r2}x{c2}{d2},ps={ps})"
                            out.append((lbl, p97))
                            out.append((lbl + "_inv", invert_perm(p97)))
    return out


# =============================================================================
# Build Deduplicated Permutation Pool
# =============================================================================

def build_permutation_pool() -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Build deduplicated 97-char permutation array (M, 97) and labels.

    Includes:
      - Columnar w = 2..6 (all 872 orders, fwd & inv)
      - Columnar w = 7    (all 5,040 orders, fwd & inv)
      - Kryptos keywords w = 7..14 (fwd & inv)
      - K3-style matrix rotations N in {96, 98, 99, 100} (fwd & inv)
    """
    seen: set[tuple[int, ...]] = set()
    perms: list[tuple[int, ...]] = []
    labels: list[str] = []
    counts: dict[str, int] = {}

    def _add(lbl: str, p: tuple[int, ...], bucket: str) -> None:
        if p not in seen:
            seen.add(p)
            perms.append(p)
            labels.append(lbl)
            counts[bucket] = counts.get(bucket, 0) + 1

    # 1. Columnar w = 2..6 (872 orders)
    for w in range(2, 7):
        for order in permutations(range(w)):
            p_fwd = columnar_perm(order)
            p_inv = invert_perm(p_fwd)
            ord_s = "".join(str(x) for x in order)
            _add(f"col(w={w},{ord_s},fwd)", p_fwd, "col_w2_6")
            _add(f"col(w={w},{ord_s},inv)", p_inv, "col_w2_6")

    # 2. Columnar w = 7 (5,040 orders)
    for order in permutations(range(7)):
        p_fwd = columnar_perm(order)
        p_inv = invert_perm(p_fwd)
        ord_s = "".join(str(x) for x in order)
        _add(f"col(w=7,{ord_s},fwd)", p_fwd, "col_w7")
        _add(f"col(w=7,{ord_s},inv)", p_inv, "col_w7")

    # 3. Kryptos keywords w = 7..14
    for kw in KRYPTOS_KEYWORDS_7_14:
        clean = "".join(c for c in kw.upper() if c.isalpha())
        if not (7 <= len(clean) <= 14):
            continue
        order = keyword_to_col_order(clean)
        p_fwd = columnar_perm(order)
        p_inv = invert_perm(p_fwd)
        _add(f"kw({clean},w={len(clean)},fwd)", p_fwd, "kw_w7_14")
        _add(f"kw({clean},w={len(clean)},inv)", p_inv, "kw_w7_14")

    # 4. K3-style matrix rotations
    for lbl, p in generate_k3_rot_perms():
        _add(lbl, p, "k3_rot")

    perm_arr = np.array(perms, dtype=np.uint8)
    counts["total_unique"] = len(perms)
    return perm_arr, labels, counts


# =============================================================================
# Vectorized Scoring Helpers
# =============================================================================

# Precomputed fixed bucket groups for CBC -> Trans (CRIB_POS % p)
FIXED_GROUPS: dict[int, list[np.ndarray]] = {}
for _p in PERIODS:
    _groups = []
    for _r in range(_p):
        _idx = np.where((CRIB_POS % _p) == _r)[0]
        if len(_idx) > 0:
            _groups.append(_idx)
    FIXED_GROUPS[_p] = _groups


def score_fixed_buckets(K: np.ndarray, p: int) -> np.ndarray:
    """Score shape (B, 24) uint8 key values against fixed buckets CRIB_POS % p."""
    B = K.shape[0]
    total = np.zeros(B, dtype=np.uint8)
    for idx in FIXED_GROUPS[p]:
        m = len(idx)
        if m == 1:
            total += 1
        elif m == 2:
            total += 1 + (K[:, idx[0]] == K[:, idx[1]]).astype(np.uint8)
        elif m == 3:
            k0, k1, k2 = K[:, idx[0]], K[:, idx[1]], K[:, idx[2]]
            e01 = k0 == k1
            e02 = k0 == k2
            e12 = k1 == k2
            total += 1 + (e01 | e02 | e12).astype(np.uint8) + (e01 & e02).astype(np.uint8)
        else:
            vals = K[:, idx]  # (B, m)
            eq = vals[:, :, None] == vals[:, None, :]
            total += eq.sum(axis=2, dtype=np.uint8).max(axis=1)
    return total


def recover_best_key_and_decrypt_cbc_trans(
    ct_vals: np.ndarray,
    sigma: np.ndarray,
    pt_crib: np.ndarray,
    alpha: str,
    mode: str,
    sign: int,
    lag: int,
    p: int,
) -> tuple[str, int, float, list[int]]:
    """Reconstruct majority periodic key and decrypt full 97-char plaintext for CBC -> Trans."""
    # Undo transposition: M[i] = C[sigma[i]]
    M = ct_vals[sigma]
    # Required keys at crib positions
    D = (M[CRIB_POS] - sign * M[CRIB_POS - lag]) % 26
    if mode == "vigenere":
        K_req = (D - pt_crib) % 26
    elif mode == "beaufort":
        K_req = (D + pt_crib) % 26
    elif mode == "variant":
        K_req = (pt_crib - D) % 26
    else:
        raise ValueError(mode)

    key = [0] * p
    for r in range(p):
        idx = np.where((CRIB_POS % p) == r)[0]
        if len(idx) > 0:
            vals = K_req[idx]
            counts = np.bincount(vals, minlength=26)
            key[r] = int(np.argmax(counts))

    pt_vals = cbc_decrypt(M, key, mode, sign, lag)
    pt_str = "".join(alpha[v] for v in pt_vals)
    matches, _ = check_cribs(pt_str)
    ioc = index_of_coincidence(pt_str)
    return pt_str, matches, ioc, key


def recover_best_key_and_decrypt_trans_cbc(
    ct_vals: np.ndarray,
    sigma: np.ndarray,
    pt_crib: np.ndarray,
    alpha: str,
    mode: str,
    sign: int,
    lag: int,
    p: int,
    allow_arbitrary_iv: bool = False,
) -> tuple[str, int, float, list[int]]:
    """Reconstruct majority periodic key and decrypt full 97-char plaintext for Trans -> CBC.

    Here M = T(P) with M[sigma[i]] = P[i], so P[i] = M[sigma[i]].
    Wait: since sigma = pi^{-1}, P[i] moves to j = sigma[i] in M.
    After CBC decrypting C -> M, we recover P[i] = M[sigma[i]].
    """
    J = sigma[CRIB_POS]
    D_ct = ct_vals.copy()
    D_ct[lag:] = (ct_vals[lag:] - sign * ct_vals[:-lag]) % 26
    D_vals = D_ct[J]

    if mode == "vigenere":
        K_req = (D_vals - pt_crib) % 26
    elif mode == "beaufort":
        K_req = (D_vals + pt_crib) % 26
    elif mode == "variant":
        K_req = (pt_crib - D_vals) % 26
    else:
        raise ValueError(mode)

    key = [0] * p
    valid_mask = (J >= lag) if allow_arbitrary_iv else np.ones(len(J), dtype=bool)
    for r in range(p):
        idx = np.where(((J % p) == r) & valid_mask)[0]
        if len(idx) > 0:
            vals = K_req[idx]
            counts = np.bincount(vals, minlength=26)
            key[r] = int(np.argmax(counts))

    iv = [0] * lag
    if allow_arbitrary_iv:
        for t, j in enumerate(J):
            if j < lag:
                kv = key[int(j) % p]
                cv = int(ct_vals[int(j)])
                mv = int(pt_crib[t])
                if mode == "vigenere":
                    # C_j = M_j + kv + sign * iv_j -> iv_j = sign * (C_j - M_j - kv)
                    iv[int(j)] = (sign * (cv - mv - kv)) % 26
                elif mode == "beaufort":
                    # C_j = kv - M_j + sign * iv_j -> iv_j = sign * (C_j + M_j - kv)
                    iv[int(j)] = (sign * (cv + mv - kv)) % 26
                else:
                    # C_j = M_j - kv + sign * iv_j -> iv_j = sign * (C_j - M_j + kv)
                    iv[int(j)] = (sign * (cv - mv + kv)) % 26

    M_vals = cbc_decrypt(ct_vals, key, mode, sign, lag, iv=iv)
    # P[i] = M[sigma[i]]
    pt_vals = [M_vals[int(sigma[i])] for i in range(N)]
    pt_str = "".join(alpha[v] for v in pt_vals)
    matches, _ = check_cribs(pt_str)
    ioc = index_of_coincidence(pt_str)
    return pt_str, matches, ioc, key


# =============================================================================
# Synthetic Roundtrip Self-Tests
# =============================================================================

def run_self_tests() -> None:
    """Verify CBC -> Trans and Trans -> CBC encryption, scoring, and exact recovery."""
    # Construct a 97-char synthetic plaintext with exact K4 cribs
    base = list("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGTHEQUICKBROWNFOXJUMPSOVERTHELAZYDOGTHEQUICKBROWNFOXJUMPSOVERTH")
    assert len(base) == N
    for pos, ch in CRIB_CHARS.items():
        base[pos] = ch
    synth_pt = "".join(base)
    assert check_cribs(synth_pt) == (24, 24)

    # Test cases: (order, perm, alpha_name, mode, sign, lag, key_str)
    k3_sample = generate_k3_rot_perms()[10][1]
    cases = [
        ("CBC->Trans", columnar_perm((2, 0, 4, 1, 3)), "KRYPTOS", "vigenere", +1, 3, "PALIMPS"),
        ("CBC->Trans", columnar_perm((6, 1, 4, 0, 5, 2, 3)), "STD", "beaufort", -1, 1, "CLOCK"),
        ("CBC->Trans", k3_sample, "KRYPTOS", "variant", +1, 4, "BERLIN"),
        ("Trans->CBC", columnar_perm((3, 0, 5, 1, 4, 2)), "STD", "vigenere", -1, 2, "ABSCISSA"),
        ("Trans->CBC", columnar_perm((5, 2, 6, 0, 3, 1, 4)), "KRYPTOS", "beaufort", +1, 1, "EASTNORTH"),
        ("Trans->CBC", columnar_perm((4, 1, 3, 0, 2)), "STD", "variant", -1, 5, "HILL"),
    ]

    for order, enc_perm, alpha_name, mode, sign, lag, key_str in cases:
        alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
        idx = STD_IDX if alpha_name == "STD" else KRY_IDX
        pt_vals = [idx[c] for c in synth_pt]
        key = [idx[c] for c in key_str]
        p = len(key)
        sigma = np.array(invert_perm(enc_perm), dtype=np.uint8)

        if order == "CBC->Trans":
            M = cbc_encrypt(pt_vals, key, mode, sign, lag)
            C = apply_perm(M, enc_perm)
            ct_arr = np.array(C, dtype=np.int16)

            # Vectorized score check (using vigenere for variant too!)
            eval_mode = "vigenere" if mode == "variant" else mode
            M_crib = ct_arr[sigma[CRIB_POS]][None, :]
            M_lag = ct_arr[sigma[CRIB_POS - lag]][None, :]
            D = (M_crib - sign * M_lag) % 26
            pt_c = PT_CRIB_VALS[alpha_name][None, :]
            K = ((D - pt_c) % 26 if eval_mode == "vigenere" else (D + pt_c) % 26).astype(np.uint8)
            sc = int(score_fixed_buckets(K, p)[0])
            assert sc == 24, f"Self-test failed ({order} {mode}): score={sc}"

            # Full decryption check
            rec_pt, matches, _, _ = recover_best_key_and_decrypt_cbc_trans(
                ct_arr, sigma, PT_CRIB_VALS[alpha_name], alpha, eval_mode, sign, lag, p
            )
            assert matches == 24, f"Self-test decrypt matches={matches}"
            # Note: if all p residue classes appear in CRIB_POS, full 97-char plaintext matches!
            if len(FIXED_GROUPS[p]) == p:
                assert rec_pt == synth_pt, f"Self-test exact PT mismatch ({order} {mode})"
        else:
            M = apply_perm(pt_vals, enc_perm)
            C = cbc_encrypt(M, key, mode, sign, lag)
            ct_arr = np.array(C, dtype=np.int16)

            eval_mode = "vigenere" if mode == "variant" else mode
            D_ct = ct_arr.copy()
            D_ct[lag:] = (ct_arr[lag:] - sign * ct_arr[:-lag]) % 26
            J = sigma[CRIB_POS][None, :]
            D_vals = D_ct[J]
            pt_c = PT_CRIB_VALS[alpha_name][None, :]
            K = ((D_vals - pt_c) % 26 if eval_mode == "vigenere" else (D_vals + pt_c) % 26).astype(np.uint8)
            b = (J % p).astype(np.uint8)
            eq_b = b[:, :, None] == b[:, None, :]
            eq_k = K[:, :, None] == K[:, None, :]
            cnt = (eq_k & eq_b).sum(axis=2, dtype=np.uint8)
            r = np.arange(p, dtype=np.uint8)[None, None, :]
            sc = int((cnt[:, :, None] * (b[:, :, None] == r).astype(np.uint8)).max(axis=1).sum(axis=1)[0])
            assert sc == 24, f"Self-test failed ({order} {mode}): score={sc}"

            rec_pt, matches, _, _ = recover_best_key_and_decrypt_trans_cbc(
                ct_arr, sigma, PT_CRIB_VALS[alpha_name], alpha, eval_mode, sign, lag, p
            )
            assert matches == 24, f"Self-test decrypt matches={matches}"
            if len(set(int(x) % p for x in sigma[CRIB_POS])) == p:
                assert rec_pt == synth_pt, f"Self-test exact PT mismatch ({order} {mode})"

    print("[SELF-TEST] All 6 synthetic roundtrip tests (CBC->Trans & Trans->CBC, Vig/Beau/Var, STD/KRYPTOS) PASSED!")


# =============================================================================
# Main Search
# =============================================================================

def run_experiment() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print("Experiment H60: Transposition (w=2..7, Keywords w=7..14, K3 Rotations)")
    print("                x CBC Previous-Character Feedback Polyalphabetic")
    print("=" * 78)

    run_self_tests()

    t_pool0 = time.perf_counter()
    perm_arr, labels, pool_counts = build_permutation_pool()
    num_perms = perm_arr.shape[0]
    t_pool1 = time.perf_counter()
    print(f"\n[POOL] Unique 97-char permutations: {num_perms:,} (built in {t_pool1 - t_pool0:.2f}s)")
    print(f"       Breakdown: col_w2_6={pool_counts.get('col_w2_6', 0):,}, "
          f"col_w7={pool_counts.get('col_w7', 0):,}, "
          f"kw_w7_14={pool_counts.get('kw_w7_14', 0):,}, "
          f"k3_rot={pool_counts.get('k3_rot', 0):,}")

    # Track global bests
    # Each entry: (score, ioc, order, label, alpha, mode, sign, lag, p, pt_str, key_str)
    best_overall: tuple | None = None
    best_by_order: dict[str, tuple | None] = {"CBC->Trans": None, "Trans->CBC": None}
    top_candidates: list[tuple] = []
    hits_24_iv0 = 0
    hits_24_arb_iv = 0

    def _record_candidate(
        score: int,
        order: str,
        perm_idx: int,
        alpha_name: str,
        alpha: str,
        mode: str,
        sign: int,
        lag: int,
        p: int,
        allow_arb_iv: bool = False,
    ) -> None:
        nonlocal best_overall, hits_24_iv0, hits_24_arb_iv
        sigma = perm_arr[perm_idx]
        ct_v = CT_VALS[alpha_name]
        pt_c = PT_CRIB_VALS[alpha_name]
        if order == "CBC->Trans":
            pt_str, matches, ioc, key = recover_best_key_and_decrypt_cbc_trans(
                ct_v, sigma, pt_c, alpha, mode, sign, lag, p
            )
        else:
            pt_str, matches, ioc, key = recover_best_key_and_decrypt_trans_cbc(
                ct_v, sigma, pt_c, alpha, mode, sign, lag, p, allow_arbitrary_iv=allow_arb_iv
            )
        key_str = "".join(alpha[k] for k in key)
        if allow_arb_iv and matches == 24:
            hits_24_arb_iv += 1
        elif (not allow_arb_iv) and matches == 24:
            hits_24_iv0 += 1

        rec = (matches, ioc, order, labels[perm_idx], alpha_name, mode, sign, lag, p, pt_str, key_str, allow_arb_iv)
        top_candidates.append(rec)
        if not allow_arb_iv:
            if best_by_order[order] is None or (matches, ioc) > (best_by_order[order][0], best_by_order[order][1]):
                best_by_order[order] = rec
            if best_overall is None or (matches, ioc) > (best_overall[0], best_overall[1]):
                best_overall = rec

    # =========================================================================
    # PART 1: Order 1 — CBC -> Trans
    # =========================================================================
    t1_0 = time.perf_counter()
    tested_cbc_trans = 0
    best_score_o1 = 0
    best_info_o1: list[tuple] = []  # collect ties at current max

    # Pre-index perm_arr[:, CRIB_POS] once: shape (M, 24)
    perm_crib = perm_arr[:, CRIB_POS]
    perm_lag_map = {L: perm_arr[:, CRIB_POS - L] for L in LAGS}

    BATCH = 2048
    for alpha_name, alpha, _ in ALPHABETS:
        ct_v = CT_VALS[alpha_name]
        pt_c = PT_CRIB_VALS[alpha_name][None, :]
        for L in LAGS:
            p_lag = perm_lag_map[L]
            for start in range(0, num_perms, BATCH):
                end = min(start + BATCH, num_perms)
                M_crib = ct_v[perm_crib[start:end]]  # (B, 24)
                M_lag = ct_v[p_lag[start:end]]       # (B, 24)
                for sign in SIGNS:
                    D = (M_crib - sign * M_lag) % 26
                    for mode in MODES_DISTINCT:
                        K = ((D - pt_c) % 26 if mode == "vigenere" else (D + pt_c) % 26).astype(np.uint8)
                        for p in PERIODS:
                            scores = score_fixed_buckets(K, p)
                            # Count all 3 modes (vigenere + variant + beaufort)
                            mode_mult = 2 if mode == "vigenere" else 1
                            tested_cbc_trans += (end - start) * mode_mult
                            mx = int(scores.max())
                            if mx >= best_score_o1:
                                idxs = np.where(scores == mx)[0]
                                if mx > best_score_o1:
                                    best_score_o1 = mx
                                    best_info_o1 = []
                                for local_i in idxs[:5]:
                                    best_info_o1.append((mx, start + int(local_i), alpha_name, alpha, mode, sign, L, p))
                            if mx == 24:
                                for local_i in np.where(scores == 24)[0]:
                                    _record_candidate(24, "CBC->Trans", start + int(local_i), alpha_name, alpha, mode, sign, L, p)

    # Evaluate top hits from Order 1
    for mx, pidx, alpha_name, alpha, mode, sign, L, p in best_info_o1[:20]:
        _record_candidate(mx, "CBC->Trans", pidx, alpha_name, alpha, mode, sign, L, p)

    t1_1 = time.perf_counter()
    b1 = best_by_order["CBC->Trans"]
    print(f"\n[ORDER 1: CBC -> Trans] Done in {t1_1 - t1_0:.2f}s | tested={tested_cbc_trans:,} "
          f"| best_crib={b1[0]}/24 | best_ioc={b1[1]:.4f}")
    print(f"  Best: {b1[3]} | {b1[4]} {b1[5]} s={b1[6]:+d} L={b1[7]} p={b1[8]} key={b1[10]}")
    print(f"  PT:   {b1[9]}")

    # =========================================================================
    # PART 2: Order 2 — Trans -> CBC
    # =========================================================================
    t2_0 = time.perf_counter()
    tested_trans_cbc = 0
    best_score_o2 = 0
    best_info_o2: list[tuple] = []
    arb_iv_candidates: list[tuple] = []

    # Precompute D_ct[alpha_name, L, sign] once (length 97)
    D_ct_table: dict[tuple[str, int, int], np.ndarray] = {}
    for alpha_name, _, _ in ALPHABETS:
        ct_v = CT_VALS[alpha_name]
        for L in LAGS:
            for sign in SIGNS:
                d = ct_v.copy()
                d[L:] = (ct_v[L:] - sign * ct_v[:-L]) % 26
                D_ct_table[(alpha_name, L, sign)] = d

    BATCH2 = 1024
    for start in range(0, num_perms, BATCH2):
        end = min(start + BATCH2, num_perms)
        J_batch = perm_crib[start:end]  # (B, 24) uint8

        # Precompute bucket structures for p = 1..12 ONCE per batch!
        eq_b_list = []
        mask_b_list = []
        for p in PERIODS:
            b = (J_batch % p).astype(np.uint8)
            eq_b_list.append(b[:, :, None] == b[:, None, :])
            r = np.arange(p, dtype=np.uint8)[None, None, :]
            mask_b_list.append((b[:, :, None] == r).astype(np.uint8))

        # Also precompute count(J < L) for arbitrary-IV check
        lt_L_counts = {L: (J_batch < L).sum(axis=1, dtype=np.uint8) for L in LAGS}

        for alpha_name, alpha, _ in ALPHABETS:
            pt_c = PT_CRIB_VALS[alpha_name][None, :]
            for L in LAGS:
                lt_c = lt_L_counts[L]
                for sign in SIGNS:
                    D_vals = D_ct_table[(alpha_name, L, sign)][J_batch]  # (B, 24)
                    for mode in MODES_DISTINCT:
                        K = ((D_vals - pt_c) % 26 if mode == "vigenere" else (D_vals + pt_c) % 26).astype(np.uint8)
                        eq_k = K[:, :, None] == K[:, None, :]
                        mode_mult = 2 if mode == "vigenere" else 1
                        for p_idx, p in enumerate(PERIODS):
                            cnt = (eq_k & eq_b_list[p_idx]).sum(axis=2, dtype=np.uint8)
                            scores = (cnt[:, :, None] * mask_b_list[p_idx]).max(axis=1).sum(axis=1, dtype=np.uint8)
                            tested_trans_cbc += (end - start) * mode_mult

                            mx = int(scores.max())
                            if mx >= best_score_o2:
                                idxs = np.where(scores == mx)[0]
                                if mx > best_score_o2:
                                    best_score_o2 = mx
                                    best_info_o2 = []
                                for local_i in idxs[:5]:
                                    best_info_o2.append((mx, start + int(local_i), alpha_name, alpha, mode, sign, L, p))
                            if mx == 24:
                                for local_i in np.where(scores == 24)[0]:
                                    _record_candidate(24, "Trans->CBC", start + int(local_i), alpha_name, alpha, mode, sign, L, p)

                            # Check arbitrary-IV potential: scores + lt_c >= 24 (only possible when lt_c > 0)
                            pot = np.where((lt_c > 0) & ((scores + lt_c) >= 24))[0]
                            for local_i in pot:
                                arb_iv_candidates.append((start + int(local_i), alpha_name, alpha, mode, sign, L, p))

    # Evaluate top hits from Order 2
    for mx, pidx, alpha_name, alpha, mode, sign, L, p in best_info_o2[:20]:
        _record_candidate(mx, "Trans->CBC", pidx, alpha_name, alpha, mode, sign, L, p)

    # Evaluate arbitrary-IV candidates (if any)
    for pidx, alpha_name, alpha, mode, sign, L, p in arb_iv_candidates:
        _record_candidate(24, "Trans->CBC", pidx, alpha_name, alpha, mode, sign, L, p, allow_arb_iv=True)

    t2_1 = time.perf_counter()
    b2 = best_by_order["Trans->CBC"]
    print(f"\n[ORDER 2: Trans -> CBC] Done in {t2_1 - t2_0:.2f}s | tested={tested_trans_cbc:,} "
          f"| best_crib={b2[0]}/24 | best_ioc={b2[1]:.4f}")
    print(f"  Best: {b2[3]} | {b2[4]} {b2[5]} s={b2[6]:+d} L={b2[7]} p={b2[8]} key={b2[10]}")
    print(f"  PT:   {b2[9]}")
    print(f"  Arbitrary-IV potential candidates checked: {len(arb_iv_candidates)}, exact 24/24 arb-IV hits: {hits_24_arb_iv}")

    total_tested = tested_cbc_trans + tested_trans_cbc
    elapsed = time.perf_counter() - t_start

    print("\n" + "=" * 78)
    print("SUMMARY — EXPERIMENT H60")
    print("=" * 78)
    print(f"Total elapsed:          {elapsed:.2f}s")
    print(f"Unique permutations:    {num_perms:,}")
    print(f"Total configs tested:   {total_tested:,}")
    print(f"  - CBC -> Trans:       {tested_cbc_trans:,} (best crib: {b1[0]}/24, IoC: {b1[1]:.4f})")
    print(f"  - Trans -> CBC:       {tested_trans_cbc:,} (best crib: {b2[0]}/24, IoC: {b2[1]:.4f})")
    print(f"Exact 24/24 (IV=0):     {hits_24_iv0}")
    print(f"Exact 24/24 (arb IV):   {hits_24_arb_iv}")
    print(f"Overall best (IV=0):    crib={best_overall[0]}/24, IoC={best_overall[1]:.4f}")
    print(f"  Config: {best_overall[2]} | {best_overall[3]} | {best_overall[4]} {best_overall[5]} "
          f"s={best_overall[6]:+d} L={best_overall[7]} p={best_overall[8]} key={best_overall[10]}")
    print(f"  PT:     {best_overall[9]}")

    if hits_24_arb_iv > 0:
        arb_recs = [r for r in top_candidates if r[11] and r[0] == 24]
        arb_recs.sort(key=lambda r: r[1], reverse=True)
        print(f"Top arbitrary-IV 24/24 hit: IoC={arb_recs[0][1]:.4f} | {arb_recs[0][3]} | "
              f"{arb_recs[0][4]} {arb_recs[0][5]} s={arb_recs[0][6]:+d} L={arb_recs[0][7]} p={arb_recs[0][8]}")
        print(f"  PT:     {arb_recs[0][9]}")

    status = "promising" if (hits_24_iv0 > 0 or best_overall[0] >= 22) else "ruled_out"
    print(f"Recommended status:     {status}")


if __name__ == "__main__":
    run_experiment()
