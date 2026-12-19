"""Experiment H82: Morse Code Inversion / Reversal / Same-Length Substitution Masking
x Periodic Polyalphabetic & Columnar/K3 Transposition for Kryptos K4.

Unlike H20 (which tested 3-trit Fractionated Morse), this experiment tests
letter-preserving and Morse-length-preserving masking bijections inspired by
K0's Morse code:
  1. MORSE_INVERT  (swap '.' <-> '-', all 4! = 24 bijective completions on {C,H,V,Z})
  2. MORSE_REVERSE (reverse dots/dashes, all 3! = 6 bijective completions on {C,J,Z})
  3. MORSE_INV_REV (invert + reverse, all 2! = 2 bijective completions on {B,H})
     -> 32 exact 26-letter Morse-length-preserving bijections (closed under inverse).
  4. Morse-Length-Grouped Substitution / Transposition:
     Check whether peeling off a periodic polyalphabetic layer (p = 1..12) or
     columnar/K3 transposition (w = 2..6 + K3 rotations) — or both — preserves
     the 4 International Morse length classes:
       len 1: {E, T}
       len 2: {A, I, M, N}
       len 3: {D, G, K, O, R, S, U, W}
       len 4: {B, C, F, H, J, L, P, Q, V, X, Y, Z}
     between plaintext cribs and ciphertext, and whether any 24/24 length-match
     key admits a bijection-consistent monoalphabetic substitution.

Combinations tested for all 32 Morse masks:
  - Pure Morse masks (0-poly, 0-trans)
  - Periodic Polyalphabetic (p = 1..15, STD/KRYPTOS x Vig/Beau/Var,
    both Mask -> Poly and Poly -> Mask)
  - Columnar Transposition (w = 2..6, all 872 perms fwd+inv) + K3 Rotations
    x Periodic Polyalphabetic (p = 1..12, STD/KRYPTOS x Vig/Beau/Var,
    all 4 distinct composition orders of {Trans, Mask, Poly}, plus 0-poly).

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

ALPHABETS: dict[str, tuple[str, dict[str, int]]] = {
    "STD": (STD_ALPHABET, STD_IDX),
    "KRY": (KRYPTOS_ALPHABET, KRY_IDX),
}
MODES = ("vig", "beau", "var")

# ---------------------------------------------------------------------------
# International Morse Code table & Morse-based masking bijections
# ---------------------------------------------------------------------------

MORSE_CODE: dict[str, str] = {
    "A": ".-",   "B": "-...", "C": "-.-.", "D": "-..",  "E": ".",
    "F": "..-.", "G": "--.",  "H": "....", "I": "..",   "J": ".---",
    "K": "-.-",  "L": ".-..", "M": "--",   "N": "-.",   "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.",  "S": "...",  "T": "-",
    "U": "..-",  "V": "...-", "W": ".--",  "X": "-..-", "Y": "-.--",
    "Z": "--..",
}
CODE_TO_CHAR: dict[str, str] = {v: k for k, v in MORSE_CODE.items()}
MORSE_LEN_MAP: dict[str, int] = {ch: len(code) for ch, code in MORSE_CODE.items()}

MORSE_LEN_CLASSES: dict[int, frozenset[str]] = {
    1: frozenset("ET"),
    2: frozenset("AIMN"),
    3: frozenset("DGKORSUW"),
    4: frozenset("BCFHJLPQVXYZ"),
}


def _invert_morse_code(code: str) -> str:
    return "".join("-" if c == "." else "." for c in code)


def _reverse_morse_code(code: str) -> str:
    return code[::-1]


def _inv_rev_morse_code(code: str) -> str:
    return _invert_morse_code(code)[::-1]


def build_morse_bijections() -> list[tuple[str, dict[str, str], dict[str, str]]]:
    """Build all bijective completions for MORSE_INVERT, MORSE_REVERSE, MORSE_INV_REV.

    Returns list of (name, fwd_map, inv_map).
    """
    specs = [
        ("MORSE_INVERT", _invert_morse_code),
        ("MORSE_REVERSE", _reverse_morse_code),
        ("MORSE_INV_REV", _inv_rev_morse_code),
    ]
    out: list[tuple[str, dict[str, str], dict[str, str]]] = []
    for family, fn in specs:
        base_map: dict[str, str] = {}
        unmapped_src: list[str] = []
        used_dst: set[str] = set()
        for ch in STD_ALPHABET:
            tc = fn(MORSE_CODE[ch])
            if tc in CODE_TO_CHAR:
                dst = CODE_TO_CHAR[tc]
                base_map[ch] = dst
                used_dst.add(dst)
            else:
                unmapped_src.append(ch)
        unmapped_dst = [ch for ch in STD_ALPHABET if ch not in used_dst]
        assert len(unmapped_src) == len(unmapped_dst)
        for perm in permutations(unmapped_dst):
            fwd = dict(base_map)
            for s, d in zip(unmapped_src, perm):
                fwd[s] = d
            inv = {v: k for k, v in fwd.items()}
            assert len(inv) == 26
            tag = "".join(perm)
            out.append((f"{family}[{''.join(unmapped_src)}->{tag}]", fwd, inv))
    return out


def apply_sub_str(text: str, sub: dict[str, str]) -> str:
    return "".join(sub[c] for c in text)


def mask_to_arr(sub: dict[str, str], alpha: str, idx: dict[str, int]) -> np.ndarray:
    """Array `arr` of length 26 where arr[idx[ch]] = idx[sub[ch]]."""
    return np.array([idx[sub[ch]] for ch in alpha], dtype=np.int32)


# ---------------------------------------------------------------------------
# Transposition generators: Columnar (w = 2..6) + K3 rotations
# ---------------------------------------------------------------------------

def invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for dst, src in enumerate(perm):
        inv[src] = dst
    return tuple(inv)


def columnar_enc_perm(n: int, col_order: tuple[int, ...]) -> tuple[int, ...]:
    """Pull permutation for standard incomplete columnar transposition encryption.

    Write row-wise into width w = len(col_order); read columns in `col_order`.
    CT[j] = PT[perm[j]].
    """
    w = len(col_order)
    full_rows, rem = divmod(n, w)
    out: list[int] = []
    for c in col_order:
        rows = full_rows + (1 if c < rem else 0)
        for r in range(rows):
            out.append(r * w + c)
    return tuple(out)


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


def _apply_rot_to_97(perm_n: list[int], n: int, pad_start: int) -> tuple[int, ...]:
    if n == 96:
        if pad_start == 1:
            return (0,) + tuple(idx + 1 for idx in perm_n)
        return tuple(perm_n) + (96,)
    k_end = (n - 97) - pad_start
    arr = [-1] * pad_start + list(range(97)) + [-1] * k_end
    rotated = [arr[idx] for idx in perm_n]
    return tuple(x for x in rotated if x >= 0)


def build_transpositions() -> tuple[list[tuple[str, tuple[int, ...]]], dict[str, int]]:
    """Build deduplicated pull permutations for:
      - Columnar w = 2..6 (all 872 perms, both fwd & inv)
      - K3 single 90-deg rotations (N in {96, 98, 99, 100}, CW/CCW, all pad_start, fwd+inv)
      - K3 double 90-deg rotations (N in {96, 98, 99, 100}, CW/CCW x CW/CCW, fwd+inv)
    Returns ([(label, perm), ...], counts_by_family).
    """
    seen: dict[tuple[int, ...], str] = {}
    counts = {"columnar_raw": 0, "columnar_unique": 0, "k3_unique": 0}

    # 1. Columnar w = 2..6
    for w in range(2, 7):
        for col_order in permutations(range(w)):
            counts["columnar_raw"] += 1
            ep = columnar_enc_perm(N, col_order)
            dp = invert_perm(ep)
            key_str = "".join(str(x) for x in col_order)
            if ep not in seen:
                seen[ep] = f"col_w{w}_{key_str}_enc"
                counts["columnar_unique"] += 1
            if dp not in seen:
                seen[dp] = f"col_w{w}_{key_str}_dec"
                counts["columnar_unique"] += 1

    # 2. K3 single & double rotations for N in {96, 98, 99, 100}
    for n in (96, 98, 99, 100):
        pairs = _factor_pairs(n)
        pad_options = [0, 1] if n == 96 else list(range(n - 97 + 1))
        # Single rotations
        single_perms: list[tuple[str, list[int]]] = []
        for r, c in pairs:
            for cw in (True, False):
                rp = _rot_perm(r, c, cw)
                dtag = "CW" if cw else "CCW"
                single_perms.append((f"{r}x{c}{dtag}", rp))
                for ps in pad_options:
                    p97 = _apply_rot_to_97(rp, n, ps)
                    for tag, perm in ((f"k3_n{n}_{r}x{c}{dtag}_p{ps}", p97),
                                      (f"k3_n{n}_{r}x{c}{dtag}_p{ps}_inv", invert_perm(p97))):
                        if perm not in seen:
                            seen[perm] = tag
                            counts["k3_unique"] += 1
        # Double rotations (same N, K3-style)
        for name1, rp1 in single_perms:
            for name2, rp2 in single_perms:
                comp = [rp1[i] for i in rp2]
                for ps in pad_options:
                    p97 = _apply_rot_to_97(comp, n, ps)
                    for tag, perm in ((f"k3d_n{n}_{name1}_{name2}_p{ps}", p97),
                                      (f"k3d_n{n}_{name1}_{name2}_p{ps}_inv", invert_perm(p97))):
                        if perm not in seen:
                            seen[perm] = tag
                            counts["k3_unique"] += 1

    return [(label, perm) for perm, label in seen.items()], counts


# ---------------------------------------------------------------------------
# Polyalphabetic primitives & vectorized crib scorers
# ---------------------------------------------------------------------------

def poly_key_vals(c_vals: np.ndarray, p_vals: np.ndarray, mode: str) -> np.ndarray:
    """Compute implied key values in 0..25 from aligned CT and PT indices."""
    if mode == "vig":
        return (c_vals - p_vals) % 26
    if mode == "beau":
        return (c_vals + p_vals) % 26
    if mode == "var":
        return (p_vals - c_vals) % 26
    raise ValueError(mode)


def poly_decrypt_arr(ct_vals: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    """Decrypt full 97-char index array using periodic key."""
    p = len(key)
    k_stream = key[np.arange(len(ct_vals)) % p]
    if mode == "vig":
        return (ct_vals - k_stream) % 26
    if mode == "beau":
        return (k_stream - ct_vals) % 26
    if mode == "var":
        return (ct_vals + k_stream) % 26
    raise ValueError(mode)


def poly_encrypt_arr(pt_vals: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    """Encrypt full 97-char index array using periodic key."""
    p = len(key)
    k_stream = key[np.arange(len(pt_vals)) % p]
    if mode == "vig":
        return (pt_vals + k_stream) % 26
    if mode == "beau":
        return (k_stream - pt_vals) % 26
    if mode == "var":
        return (pt_vals - k_stream) % 26
    raise ValueError(mode)


def best_periodic_key_and_score_single(
    k_vals: np.ndarray, residues: np.ndarray, period: int
) -> tuple[int, np.ndarray]:
    """Exact max crib match count and optimal key for a single (24,) key vector."""
    key = np.zeros(period, dtype=np.int32)
    score = 0
    for r in range(period):
        vals = k_vals[residues == r]
        if len(vals) == 0:
            key[r] = 0
            continue
        bc = np.bincount(vals, minlength=26)
        best_k = int(bc.argmax())
        key[r] = best_k
        score += int(bc[best_k])
    return score, key


def batch_periodic_scores_fixed_res(
    k_mat: np.ndarray, residues: np.ndarray, period: int
) -> np.ndarray:
    """Vectorized exact max periodic crib score for B rows with shared residues (24,).

    k_mat: (B, 24) int32 in 0..25.
    Returns scores: (B,) int32.
    """
    B = k_mat.shape[0]
    counts = np.zeros((B, period * 26), dtype=np.uint8)
    rows = np.arange(B)
    offsets = residues * 26
    for c in range(24):
        counts[rows, offsets[c] + k_mat[:, c]] += 1
    return counts.reshape(B, period, 26).max(axis=2).sum(axis=1, dtype=np.int32)


def batch_periodic_scores_var_res(
    k_mat: np.ndarray, res_mat: np.ndarray, period: int
) -> np.ndarray:
    """Vectorized exact max periodic crib score for B rows with per-row residues (B, 24).

    k_mat: (B, 24) int32 in 0..25.
    res_mat: (B, 24) int32 in 0..period-1.
    Returns scores: (B,) int32.
    """
    B = k_mat.shape[0]
    counts = np.zeros((B, period * 26), dtype=np.uint8)
    rows = np.arange(B)
    code = res_mat * 26 + k_mat
    for c in range(24):
        counts[rows, code[:, c]] += 1
    return counts.reshape(B, period, 26).max(axis=2).sum(axis=1, dtype=np.int32)


def reconstruct_plaintext_3layer(
    ct_str: str,
    perm: tuple[int, ...],
    mask_inv: dict[str, str],
    alpha_name: str,
    mode: str,
    order: str,
    key: np.ndarray,
) -> str:
    """Reconstruct full 97-char plaintext for any of the 4 {Trans, Mask, Poly} orders.

    Encryption conventions (pull perm: T(X)[j] = X[perm[j]]):
      - 'T_M_P' (TransBeforePoly, MaskBeforePoly): C = E_K(T(M(P))) -> P = M^-1(T^-1(D_K(C)))
      - 'P_T_M' (PolyBeforeTrans, PolyBeforeMask): C = T(M(E_K(P))) -> P = D_K(T^-1(M^-1(C)))
      - 'M_P_T' (PolyBeforeTrans, MaskBeforePoly): C = T(E_K(M(P))) -> P = M^-1(D_K(T^-1(C)))
      - 'T_P_M' (TransBeforePoly, PolyBeforeMask): C = M(E_K(T(P))) -> P = T^-1(D_K(M^-1(C)))
    """
    alpha, idx = ALPHABETS[alpha_name]
    inv_p = invert_perm(perm)

    def apply_t_inv(s: str) -> str:
        return "".join(s[i] for i in inv_p)

    def dec_poly(s: str) -> str:
        arr = np.array([idx[c] for c in s], dtype=np.int32)
        out = poly_decrypt_arr(arr, key, mode)
        return "".join(alpha[int(v)] for v in out)

    if order == "T_M_P":
        return apply_sub_str(apply_t_inv(dec_poly(ct_str)), mask_inv)
    if order == "P_T_M":
        return dec_poly(apply_t_inv(apply_sub_str(ct_str, mask_inv)))
    if order == "M_P_T":
        return apply_sub_str(dec_poly(apply_t_inv(ct_str)), mask_inv)
    if order == "T_P_M":
        return apply_t_inv(dec_poly(apply_sub_str(ct_str, mask_inv)))
    raise ValueError(order)


# ---------------------------------------------------------------------------
# Morse-length-class preservation & bijection-consistency solver
# ---------------------------------------------------------------------------

def check_bijection_consistent_length_poly(
    ct_crib_vals: np.ndarray,
    pt_crib_vals: np.ndarray,
    residues: np.ndarray,
    period: int,
    alpha_name: str,
    mode: str,
    order: str,
    max_nodes: int = 50000,
) -> tuple[int, bool, int]:
    """Check Morse-length preservation under an arbitrary length-preserving sub S
    combined with periodic polyalphabetic cipher of period `period`.

    Orders:
      - 'S_then_Poly': C = E_K(S(P)) => morse_len(D_K(C[i])) == morse_len(P[i])
                       and S maps P[i] -> D_K(C[i]) bijectively.
      - 'Poly_then_S': C = S(E_K(P)) => morse_len(E_K(P[i])) == morse_len(C[i])
                       and S maps E_K(P[i]) -> C[i] bijectively.

    Returns (max_len_matches_out_of_24, has_bijection_consistent_24, nodes_visited).
    """
    alpha, _ = ALPHABETS[alpha_name]
    len_arr = np.array([MORSE_LEN_MAP[ch] for ch in alpha], dtype=np.int32)

    valid_k_per_res: list[list[tuple[int, list[tuple[int, int]]]]] = []
    max_matches = 0

    for r in range(period):
        idxs = np.where(residues == r)[0]
        if len(idxs) == 0:
            valid_k_per_res.append([(0, [])])
            continue
        best_r = 0
        perfect_ks: list[tuple[int, list[tuple[int, int]]]] = []
        for k in range(26):
            if order == "S_then_Poly":
                # D_k(C) = S(P)
                if mode == "vig":
                    mid = (ct_crib_vals[idxs] - k) % 26
                elif mode == "beau":
                    mid = (k - ct_crib_vals[idxs]) % 26
                else:
                    mid = (ct_crib_vals[idxs] + k) % 26
                m = int(np.sum(len_arr[mid] == len_arr[pt_crib_vals[idxs]]))
                pairs = list(zip(pt_crib_vals[idxs].tolist(), mid.tolist()))
            else:
                # E_k(P) -> C via S
                if mode == "vig":
                    mid = (pt_crib_vals[idxs] + k) % 26
                elif mode == "beau":
                    mid = (k - pt_crib_vals[idxs]) % 26
                else:
                    mid = (pt_crib_vals[idxs] - k) % 26
                m = int(np.sum(len_arr[mid] == len_arr[ct_crib_vals[idxs]]))
                pairs = list(zip(mid.tolist(), ct_crib_vals[idxs].tolist()))
            if m > best_r:
                best_r = m
            if m == len(idxs):
                # Local bijection consistency check within residue r
                fwd: dict[int, int] = {}
                rev: dict[int, int] = {}
                ok = True
                for a, b in pairs:
                    if (a in fwd and fwd[a] != b) or (b in rev and rev[b] != a):
                        ok = False
                        break
                    fwd[a] = b
                    rev[b] = a
                if ok:
                    perfect_ks.append((k, pairs))
        max_matches += best_r
        valid_k_per_res.append(perfect_ks)

    if max_matches < 24 or any(len(v) == 0 for v in valid_k_per_res):
        return max_matches, False, 0

    # Backtracking with MRV ordering to test global bijection consistency
    order_res = sorted(range(period), key=lambda r: len(valid_k_per_res[r]))
    fwd_map: dict[int, int] = {}
    rev_map: dict[int, int] = {}
    nodes = 0

    def dfs(step: int) -> bool:
        nonlocal nodes
        if step == period:
            return True
        if nodes >= max_nodes:
            return False
        r = order_res[step]
        for _, pairs in valid_k_per_res[r]:
            nodes += 1
            added: list[tuple[int, int]] = []
            ok = True
            for a, b in pairs:
                if a in fwd_map:
                    if fwd_map[a] != b:
                        ok = False
                        break
                elif b in rev_map:
                    ok = False
                    break
                else:
                    fwd_map[a] = b
                    rev_map[b] = a
                    added.append((a, b))
            if ok and dfs(step + 1):
                return True
            for a, b in added:
                del fwd_map[a]
                del rev_map[b]
        return False

    found = dfs(0)
    return max_matches, found, nodes


# ---------------------------------------------------------------------------
# Synthetic roundtrip self-tests
# ---------------------------------------------------------------------------

def run_self_tests(masks: list[tuple[str, dict[str, str], dict[str, str]]]) -> None:
    # 1. Verify Morse table & length classes
    assert len(MORSE_CODE) == 26
    assert len(CODE_TO_CHAR) == 26
    for length, expected in MORSE_LEN_CLASSES.items():
        actual = frozenset(ch for ch, code in MORSE_CODE.items() if len(code) == length)
        assert actual == expected, f"Length {length} mismatch: {actual} vs {expected}"

    # 2. Verify all 32 Morse bijections
    assert len(masks) == 24 + 6 + 2 == 32
    for name, fwd, inv in masks:
        assert len(fwd) == 26 and len(inv) == 26
        for ch in STD_ALPHABET:
            assert inv[fwd[ch]] == ch, f"{name} inverse failed on {ch}"
            assert MORSE_LEN_MAP[fwd[ch]] == MORSE_LEN_MAP[ch], f"{name} changed Morse length on {ch}"

    # 3. Synthetic 97-char plaintext with official K4 cribs
    rng = np.random.default_rng(82)
    pt_list = [STD_ALPHABET[int(x)] for x in rng.integers(0, 26, size=N)]
    for pos, ch in CRIB_CHARS.items():
        pt_list[pos] = ch
    synth_pt = "".join(pt_list)
    assert check_cribs(synth_pt) == (24, 24)

    _, fwd_m, inv_m = masks[0]  # MORSE_INVERT[0]
    test_perm = columnar_enc_perm(N, (2, 0, 3, 1))
    test_inv_perm = invert_perm(test_perm)
    test_key = np.array([3, 14, 15, 9, 2, 6, 5], dtype=np.int32)  # period 7
    p = len(test_key)
    alpha, idx = ALPHABETS["KRY"]

    def enc_poly(s: str, mode: str) -> str:
        arr = np.array([idx[c] for c in s], dtype=np.int32)
        return "".join(alpha[int(v)] for v in poly_encrypt_arr(arr, test_key, mode))

    def apply_t(s: str) -> str:
        return "".join(s[i] for i in test_perm)

    # Test all 4 orders of {Trans, Mask, Poly}
    synth_cases = {
        "T_M_P": enc_poly(apply_t(apply_sub_str(synth_pt, fwd_m)), "vig"),
        "P_T_M": apply_t(apply_sub_str(enc_poly(synth_pt, "beau"), fwd_m)),
        "M_P_T": apply_t(enc_poly(apply_sub_str(synth_pt, fwd_m), "var")),
        "T_P_M": apply_sub_str(enc_poly(apply_t(synth_pt), "vig"), fwd_m),
    }
    case_modes = {"T_M_P": "vig", "P_T_M": "beau", "M_P_T": "var", "T_P_M": "vig"}

    pt_crib_arr = np.array([idx[c] for c in CRIB_PT_CHARS], dtype=np.int32)
    m_fwd_arr = mask_to_arr(fwd_m, alpha, idx)
    m_inv_arr = mask_to_arr(inv_m, alpha, idx)
    j_pos = np.array([test_inv_perm[int(i)] for i in CRIB_POS], dtype=np.int32)

    for order, synth_ct in synth_cases.items():
        mode = case_modes[order]
        ct_arr = np.array([idx[c] for c in synth_ct], dtype=np.int32)
        c_side = m_inv_arr[ct_arr[j_pos]] if order in ("P_T_M", "T_P_M") else ct_arr[j_pos]
        p_side = m_fwd_arr[pt_crib_arr] if order in ("T_M_P", "M_P_T") else pt_crib_arr
        res = (j_pos % p) if order in ("T_M_P", "T_P_M") else (CRIB_POS % p)
        k_vals = poly_key_vals(c_side, p_side, mode)
        sc, rec_key = best_periodic_key_and_score_single(k_vals, res, p)
        assert sc == 24, f"Synthetic {order} expected 24/24, got {sc}"
        rec_pt = reconstruct_plaintext_3layer(synth_ct, test_perm, inv_m, "KRY", mode, order, rec_key)
        assert check_cribs(rec_pt) == (24, 24), f"Synthetic {order} reconstruct failed"

    # 4. Synthetic Morse-length-class preservation test (arbitrary random length-preserving sub)
    rand_lp_sub: dict[str, str] = {}
    for _, cls in MORSE_LEN_CLASSES.items():
        chars = sorted(cls)
        shuffled = list(chars)
        rng.shuffle(shuffled)
        for a, b in zip(chars, shuffled):
            rand_lp_sub[a] = b
    synth_lp_ct = enc_poly(apply_sub_str(synth_pt, rand_lp_sub), "vig")
    ct_lp_crib = np.array([idx[synth_lp_ct[int(i)]] for i in CRIB_POS], dtype=np.int32)
    lm, bij_ok, _ = check_bijection_consistent_length_poly(
        ct_lp_crib, pt_crib_arr, CRIB_POS % p, p, "KRY", "vig", "S_then_Poly"
    )
    assert lm == 24 and bij_ok, f"Synthetic length-preserving sub test failed: lm={lm}, bij={bij_ok}"


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    masks = build_morse_bijections()
    run_self_tests(masks)
    t_self = time.perf_counter() - t0
    print(f"[H82] Self-tests PASSED in {t_self:.2f}s (32 Morse bijections verified)")

    total_tested = 0
    global_best_crib = 0
    global_best_desc = ""
    global_best_ioc = 0.0
    global_best_pt = ""

    def update_best(score: int, desc: str, pt: str | None = None) -> None:
        nonlocal global_best_crib, global_best_desc, global_best_ioc, global_best_pt
        ioc = index_of_coincidence(pt) if pt is not None else 0.0
        if score > global_best_crib or (score == global_best_crib and ioc > global_best_ioc):
            global_best_crib = score
            global_best_desc = desc
            global_best_ioc = ioc
            if pt is not None:
                global_best_pt = pt

    # =========================================================================
    # Part 1: Pure Morse Masks (0-poly, 0-trans)
    # =========================================================================
    p1_best = 0
    p1_best_ioc = 0.0
    for name, _, inv_m in masks:
        cand = apply_sub_str(K4_CIPHERTEXT, inv_m)
        sc, _ = check_cribs(cand)
        ioc = index_of_coincidence(cand)
        total_tested += 1
        if sc > p1_best:
            p1_best = sc
        if ioc > p1_best_ioc:
            p1_best_ioc = ioc
        update_best(sc, f"PureMask {name}", cand)
    print(f"[Part 1] Pure Morse masks: tested=32, best_crib={p1_best}/24, max_ioc={p1_best_ioc:.4f}")

    # =========================================================================
    # Part 2: All 32 Morse Masks x Periodic Polyalphabetic (p = 1..15)
    # =========================================================================
    p2_tested = 0
    p2_best = 0
    p2_best_desc = ""
    p2_best_ioc = 0.0
    ident_perm = tuple(range(N))

    for alpha_name, (alpha, idx) in ALPHABETS.items():
        ct_arr = np.array([idx[c] for c in K4_CIPHERTEXT], dtype=np.int32)
        ct_crib = ct_arr[CRIB_POS]
        pt_crib = np.array([idx[c] for c in CRIB_PT_CHARS], dtype=np.int32)
        for m_name, fwd_m, inv_m in masks:
            m_fwd_arr = mask_to_arr(fwd_m, alpha, idx)
            m_inv_arr = mask_to_arr(inv_m, alpha, idx)
            for order in ("Mask->Poly", "Poly->Mask"):
                c_side = ct_crib if order == "Mask->Poly" else m_inv_arr[ct_crib]
                p_side = m_fwd_arr[pt_crib] if order == "Mask->Poly" else pt_crib
                o_code = "T_M_P" if order == "Mask->Poly" else "T_P_M"
                for mode in MODES:
                    k_vals = poly_key_vals(c_side, p_side, mode)
                    for p in range(1, 16):
                        sc, key = best_periodic_key_and_score_single(k_vals, CRIB_POS % p, p)
                        p2_tested += 1
                        total_tested += 1
                        if sc >= p2_best:
                            pt = reconstruct_plaintext_3layer(
                                K4_CIPHERTEXT, ident_perm, inv_m, alpha_name, mode, o_code, key
                            )
                            ioc = index_of_coincidence(pt)
                            desc = f"{m_name} | {order} | {alpha_name}/{mode}/p={p}"
                            if sc > p2_best or (sc == p2_best and ioc > p2_best_ioc):
                                p2_best = sc
                                p2_best_desc = desc
                                p2_best_ioc = ioc
                            update_best(sc, desc, pt)

    print(
        f"[Part 2] 32 Masks x Poly(p=1..15): tested={p2_tested:,}, "
        f"best_crib={p2_best}/24 (IoC={p2_best_ioc:.4f}) [{p2_best_desc}]"
    )

    # =========================================================================
    # Part 3: Morse-Length-Grouped Substitution / Transposition
    # =========================================================================
    t_p3 = time.perf_counter()
    ct_lens = np.array([MORSE_LEN_MAP[c] for c in K4_CIPHERTEXT], dtype=np.int32)
    pt_crib_lens = np.array([MORSE_LEN_MAP[c] for c in CRIB_PT_CHARS], dtype=np.int32)
    direct_len_match = int(np.sum(ct_lens[CRIB_POS] == pt_crib_lens))

    # 3A: Periodic Poly (p = 1..12) x Arbitrary Morse-Length-Preserving Sub
    p3a_tested = 0
    p3a_len24_count = 0
    p3a_bij24_count = 0
    p3a_best_by_p: dict[int, tuple[int, int]] = {}  # p -> (max_len_match, bij24_hits)
    for p in range(1, 13):
        best_lm_p = 0
        bij_hits_p = 0
        res = CRIB_POS % p
        for alpha_name, (_, idx) in ALPHABETS.items():
            ct_crib = np.array([idx[K4_CIPHERTEXT[int(i)]] for i in CRIB_POS], dtype=np.int32)
            pt_crib = np.array([idx[c] for c in CRIB_PT_CHARS], dtype=np.int32)
            for mode in MODES:
                for order in ("S_then_Poly", "Poly_then_S"):
                    lm, bij_ok, _ = check_bijection_consistent_length_poly(
                        ct_crib, pt_crib, res, p, alpha_name, mode, order
                    )
                    p3a_tested += 1
                    total_tested += 1
                    if lm > best_lm_p:
                        best_lm_p = lm
                    if lm == 24:
                        p3a_len24_count += 1
                    if bij_ok:
                        bij_hits_p += 1
                        p3a_bij24_count += 1
        p3a_best_by_p[p] = (best_lm_p, bij_hits_p)

    # Build all transpositions (Columnar w=2..6 + K3 single/double rotations)
    trans_list, trans_counts = build_transpositions()
    num_trans = len(trans_list)
    inv_perms_arr = np.empty((num_trans, 24), dtype=np.int32)
    for ti, (_, perm) in enumerate(trans_list):
        inv_p = invert_perm(perm)
        inv_perms_arr[ti] = [inv_p[int(i)] for i in CRIB_POS]

    # 3B: Pure Transposition (Columnar w=2..6 + K3) x Arbitrary Morse-Length-Preserving Sub
    len_matches_trans = np.sum(ct_lens[inv_perms_arr] == pt_crib_lens[None, :], axis=1)
    p3b_best = int(len_matches_trans.max())
    p3b_best_idx = int(len_matches_trans.argmax())
    p3b_best_label = trans_list[p3b_best_idx][0]
    total_tested += num_trans

    # 3C: Columnar + K3 x Poly (p = 1..6) x Arbitrary Morse-Length-Preserving Sub
    # (For p <= 6, 24/24 Morse-length match is highly selective!)
    p3c_tested = 0
    p3c_best = 0
    p3c_best_desc = ""
    p3c_len24 = 0
    p3c_bij24 = 0
    for alpha_name, (alpha, idx) in ALPHABETS.items():
        len_arr = np.array([MORSE_LEN_MAP[ch] for ch in alpha], dtype=np.int32)
        ct_full = np.array([idx[c] for c in K4_CIPHERTEXT], dtype=np.int32)
        ct_mat = ct_full[inv_perms_arr]  # (T, 24)
        pt_crib = np.array([idx[c] for c in CRIB_PT_CHARS], dtype=np.int32)
        # Precompute len-match tables for all 26 shifts:
        # For S_then_Poly: D_k(c) has same Morse len as p_ch
        # table_s_poly[c_idx, p_idx, k] in {0, 1}
        c_grid = np.arange(26)[:, None, None]
        p_grid = np.arange(26)[None, :, None]
        k_grid = np.arange(26)[None, None, :]
        for mode in MODES:
            if mode == "vig":
                d_val = (c_grid - k_grid) % 26
                e_val = (p_grid + k_grid) % 26
            elif mode == "beau":
                d_val = (k_grid - c_grid) % 26
                e_val = (k_grid - p_grid) % 26
            else:
                d_val = (c_grid + k_grid) % 26
                e_val = (p_grid - k_grid) % 26
            ok_sp = (len_arr[d_val] == len_arr[p_grid]).astype(np.uint8)  # (26, 26, 26)
            ok_ps = (len_arr[e_val] == len_arr[c_grid]).astype(np.uint8)  # (26, 26, 26)

            for order_name, ok_tbl in (("S_then_Poly", ok_sp), ("Poly_then_S", ok_ps)):
                # match_tbl: (T, 24, 26)
                match_tbl = ok_tbl[ct_mat, pt_crib[None, :]]  # (T, 24, 26)
                for p in range(1, 7):
                    # PolyBeforeTrans: residue = CRIB_POS % p
                    res_fixed = CRIB_POS % p
                    scores = np.zeros(num_trans, dtype=np.int32)
                    for r in range(p):
                        cols = np.where(res_fixed == r)[0]
                        if len(cols) > 0:
                            scores += match_tbl[:, cols, :].sum(axis=1, dtype=np.int32).max(axis=1)
                    p3c_tested += num_trans
                    total_tested += num_trans
                    mx = int(scores.max())
                    if mx > p3c_best:
                        p3c_best = mx
                        bi = int(scores.argmax())
                        p3c_best_desc = f"{trans_list[bi][0]} | {order_name} | {alpha_name}/{mode}/p={p}"
                    if mx == 24:
                        hit_idxs = np.where(scores == 24)[0]
                        p3c_len24 += len(hit_idxs)
                        for hi in hit_idxs:
                            _, bij_ok, _ = check_bijection_consistent_length_poly(
                                ct_mat[hi], pt_crib, res_fixed, p, alpha_name, mode, order_name
                            )
                            if bij_ok:
                                p3c_bij24 += 1

    print(
        f"[Part 3] Morse-Length-Class Preservation ({time.perf_counter() - t_p3:.2f}s):\n"
        f"  Direct K4 vs Cribs length match: {direct_len_match}/24\n"
        f"  3A. Poly(p=1..12) x Arbitrary Length-Preserving Sub: tested={p3a_tested}, "
        f"len24={p3a_len24_count}, bij_consistent_24={p3a_bij24_count}\n"
        f"      by period (p: max_len/bij24): "
        + ", ".join(f"p{p}:{v[0]}/{v[1]}" for p, v in p3a_best_by_p.items())
        + f"\n  3B. Trans(Col w=2..6 + K3, {num_trans:,} unique) x Length-Preserving Sub: "
        f"best_len_match={p3b_best}/24 [{p3b_best_label}]\n"
        f"  3C. Trans x Poly(p=1..6) x Length-Preserving Sub: tested={p3c_tested:,}, "
        f"best_len_match={p3c_best}/24, len24={p3c_len24}, bij_consistent_24={p3c_bij24} "
        f"[{p3c_best_desc}]"
    )

    # =========================================================================
    # Part 4: All 32 Morse Masks x Columnar (w=2..6) + K3 Rotations
    #         x (0-poly + Periodic Poly p = 1..12, all 4 orders)
    # =========================================================================
    t_p4 = time.perf_counter()
    print(
        f"[Part 4] Transpositions: columnar_raw={trans_counts['columnar_raw']}, "
        f"columnar_unique={trans_counts['columnar_unique']}, "
        f"k3_unique={trans_counts['k3_unique']}, total_unique={num_trans:,}"
    )

    # 4A: 32 Masks x Trans (0-poly)
    p4a_tested = 0
    p4a_best = 0
    p4a_best_desc = ""
    ct_std_full = np.array([STD_IDX[c] for c in K4_CIPHERTEXT], dtype=np.int32)
    pt_std_crib = np.array([STD_IDX[c] for c in CRIB_PT_CHARS], dtype=np.int32)
    ct_std_mat = ct_std_full[inv_perms_arr]  # (T, 24)
    for m_name, fwd_m, inv_m in masks:
        m_fwd_std = mask_to_arr(fwd_m, STD_ALPHABET, STD_IDX)
        target = m_fwd_std[pt_std_crib]  # (24,)
        sc_arr = np.sum(ct_std_mat == target[None, :], axis=1)
        p4a_tested += num_trans
        total_tested += num_trans
        mx = int(sc_arr.max())
        if mx > p4a_best:
            p4a_best = mx
            bi = int(sc_arr.argmax())
            p4a_best_desc = f"{trans_list[bi][0]} | {m_name} | 0-poly"
            inv_p = invert_perm(trans_list[bi][1])
            pt = apply_sub_str("".join(K4_CIPHERTEXT[i] for i in inv_p), inv_m)
            update_best(mx, p4a_best_desc, pt)

    # 4B: 32 Masks x Trans x Periodic Poly (p = 1..12, STD/KRY x Vig/Beau/Var x 4 orders)
    # Precompute residue matrices for TransBeforePoly (res = inv_perms_arr % p)
    res_var_by_p = {p: (inv_perms_arr % p).astype(np.int32) for p in range(1, 13)}
    res_fixed_by_p = {p: (CRIB_POS % p).astype(np.int32) for p in range(1, 13)}

    p4b_tested = 0
    p4b_best = 0
    p4b_best_desc = ""
    p4b_best_ioc = 0.0

    # Deduplicate masks on PT_CRIB for MaskBeforePoly orders (exact equivalence for crib score!)
    for alpha_name, (alpha, idx) in ALPHABETS.items():
        ct_full = np.array([idx[c] for c in K4_CIPHERTEXT], dtype=np.int32)
        ct_mat = ct_full[inv_perms_arr]  # (T, 24)
        pt_crib = np.array([idx[c] for c in CRIB_PT_CHARS], dtype=np.int32)

        # Group masks by their image on pt_crib (for MaskBeforePoly: T_M_P and M_P_T)
        pt_groups: dict[tuple[int, ...], list[int]] = {}
        for mi, (_, fwd_m, _) in enumerate(masks):
            mapped = tuple(mask_to_arr(fwd_m, alpha, idx)[pt_crib].tolist())
            pt_groups.setdefault(mapped, []).append(mi)

        # 1) MaskBeforePoly orders: T_M_P (TransBeforePoly) and M_P_T (PolyBeforeTrans)
        for mapped_pt_tuple, mask_indices in pt_groups.items():
            p_side = np.array(mapped_pt_tuple, dtype=np.int32)
            group_mult = len(mask_indices)
            rep_mi = mask_indices[0]
            rep_name, _, rep_inv_m = masks[rep_mi]

            for mode in MODES:
                k_mat = poly_key_vals(ct_mat, p_side[None, :], mode)  # (T, 24)
                for p in range(1, 13):
                    # Order M_P_T (fixed residues)
                    sc_fixed = batch_periodic_scores_fixed_res(k_mat, res_fixed_by_p[p], p)
                    # Order T_M_P (variable residues)
                    sc_var = batch_periodic_scores_var_res(k_mat, res_var_by_p[p], p)

                    n_eval = num_trans * group_mult
                    p4b_tested += 2 * n_eval
                    total_tested += 2 * n_eval

                    for o_code, sc_vec, use_var in (
                        ("M_P_T", sc_fixed, False),
                        ("T_M_P", sc_var, True),
                    ):
                        mx = int(sc_vec.max())
                        if mx >= max(p4b_best, 16):
                            top_idxs = np.where(sc_vec == mx)[0][:5]
                            for ti in top_idxs:
                                res = res_var_by_p[p][ti] if use_var else res_fixed_by_p[p]
                                _, key = best_periodic_key_and_score_single(k_mat[ti], res, p)
                                for mi in mask_indices[:2]:
                                    m_n, _, inv_m = masks[mi]
                                    pt = reconstruct_plaintext_3layer(
                                        K4_CIPHERTEXT, trans_list[ti][1], inv_m,
                                        alpha_name, mode, o_code, key
                                    )
                                    ioc = index_of_coincidence(pt)
                                    desc = f"{trans_list[ti][0]} | {m_n} | {o_code} | {alpha_name}/{mode}/p={p}"
                                    if mx > p4b_best or (mx == p4b_best and ioc > p4b_best_ioc):
                                        p4b_best = mx
                                        p4b_best_desc = desc
                                        p4b_best_ioc = ioc
                                    update_best(mx, desc, pt)

        # 2) PolyBeforeMask orders: T_P_M (TransBeforePoly) and P_T_M (PolyBeforeTrans)
        # Note: all 32 masks act on all 97 CT chars, so evaluate each of the 32 masks.
        for m_name, _, inv_m in masks:
            m_inv_arr = mask_to_arr(inv_m, alpha, idx)
            c_mat_masked = m_inv_arr[ct_mat]  # (T, 24)
            for mode in MODES:
                k_mat = poly_key_vals(c_mat_masked, pt_crib[None, :], mode)
                for p in range(1, 13):
                    sc_fixed = batch_periodic_scores_fixed_res(k_mat, res_fixed_by_p[p], p)
                    sc_var = batch_periodic_scores_var_res(k_mat, res_var_by_p[p], p)
                    p4b_tested += 2 * num_trans
                    total_tested += 2 * num_trans

                    for o_code, sc_vec, use_var in (
                        ("P_T_M", sc_fixed, False),
                        ("T_P_M", sc_var, True),
                    ):
                        mx = int(sc_vec.max())
                        if mx >= max(p4b_best, 16):
                            top_idxs = np.where(sc_vec == mx)[0][:5]
                            for ti in top_idxs:
                                res = res_var_by_p[p][ti] if use_var else res_fixed_by_p[p]
                                _, key = best_periodic_key_and_score_single(k_mat[ti], res, p)
                                pt = reconstruct_plaintext_3layer(
                                    K4_CIPHERTEXT, trans_list[ti][1], inv_m,
                                    alpha_name, mode, o_code, key
                                )
                                ioc = index_of_coincidence(pt)
                                desc = f"{trans_list[ti][0]} | {m_name} | {o_code} | {alpha_name}/{mode}/p={p}"
                                if mx > p4b_best or (mx == p4b_best and ioc > p4b_best_ioc):
                                    p4b_best = mx
                                    p4b_best_desc = desc
                                    p4b_best_ioc = ioc
                                update_best(mx, desc, pt)

    elapsed = time.perf_counter() - t0
    print(
        f"[Part 4A] 32 Masks x Trans (0-poly): tested={p4a_tested:,}, "
        f"best_crib={p4a_best}/24 [{p4a_best_desc}]"
    )
    print(
        f"[Part 4B] 32 Masks x Trans x Poly(p=1..12, 4 orders): tested={p4b_tested:,}, "
        f"best_crib={p4b_best}/24 (IoC={p4b_best_ioc:.4f}) [{p4b_best_desc}] "
        f"({time.perf_counter() - t_p4:.2f}s)"
    )

    status = "promising" if global_best_crib >= 22 or p3a_bij24_count > 0 or p3c_bij24 > 0 else "ruled_out"
    print("=" * 72)
    print(f"H82 SUMMARY | elapsed={elapsed:.2f}s | status={status}")
    print(f"  total_tested : {total_tested:,}")
    print(f"  crib_best    : {global_best_crib}/24")
    print(f"  best_ioc     : {global_best_ioc:.4f}")
    print(f"  best_config  : {global_best_desc}")
    if global_best_pt:
        print(f"  best_pt      : {global_best_pt}")
    print("=" * 72)


if __name__ == "__main__":
    main()
