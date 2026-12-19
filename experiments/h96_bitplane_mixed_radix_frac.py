"""Experiment H96: Exact 2x13 Mixed-Radix Bit-Plane Fractionation & 5-Bit Bacon/XOR Plane Shifts
for Kryptos K4.

Models sub-letter fractionation that is an exact 26-to-26 bijection (no invalid 26..31 symbols)
as well as 5-bit Bacon / A=0..Z=25 bit-plane permutations, shifts, and periodic XOR:

  Part A: 2x13 Mixed-Radix Exact Fractionation (x = 13*b + m and x = 2*m + b)
    - 12 alphabets: STD, KRYPTOS + top 10 Kryptos keyed alphabets.
    - Exact bijection between x in 0..25 and (b in {0,1}, m in 0..12).
    - A1: Relative cyclic shifts between b and m (0..96 on b or m), stream reversals
          (rev_b, rev_m), fixed KRYPTOS/keyword parity masks, and analytical optimal
          periodic XOR bit keys (p_b = 1..12) + periodic mod-13 keys (p_m = 1..12,
          both additive/Vigenere and Beaufort).
    - A2: Bifid-style mixed-radix block recombination (P = 2..97: block interleave /
          even-odd split-rejoin, block cyclic shifts, block reversals) and independent
          columnar transpositions (w = 2..6) on b and m.

  Part B: 5-Bit Bacon / A=0..Z=25 Bit-Plane Shifts & Periodic XOR
    - Encodings: STD & KRYPTOS x offsets {0 (0..25), 1 (1..26), 3 (3..28)}.
    - B1: All 5! = 120 bit-position permutations + periodic 5-bit XOR key (p = 1..12),
          checking both exact 0..25 validity and mod-26 wrap, plus periodic Vig/Beau.
    - B2: Bit-plane cyclic shifts (single-plane 1..96, linear progressions k*d, small
          5-plane shifts {-1,0,1}^5, all 2^5 plane reversal subsets) x mod-26 wrap x
          Caesar/Vigenere/Beaufort (p = 1..8), PLUS exact factorized independent
          5-plane shift/reversal search (194^5 effective space) under periodic 5-bit XOR
          (p = 1..8).

  Part C: 2x13 Mixed-Radix x Outer Columnar Transposition (w = 2..6)
    - All 872 columnar permutations (w = 2..6) + inverses (deduplicated) in BOTH
      composition orders (Inner Mixed-Radix -> Outer Columnar, and Outer Columnar ->
      Inner Mixed-Radix), combined with bit-plane cyclic shifts (0..96) + periodic
      XOR bit keys (p_b = 1..10) + periodic mod-13 keys (p_m = 1..10, additive & Beau).

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations
from math import ceil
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
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
assert len(CRIB_POS) == 24
CRIB_PT_CHARS = [CRIB_CHARS[int(i)] for i in CRIB_POS]

EXTRA_KEYWORDS = [
    "PALIMPSEST",
    "ABSCISSA",
    "SHADOW",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "IQLUSION",
    "DESPARATLY",
]


def build_alphabets() -> list[tuple[str, str]]:
    alphs: list[tuple[str, str]] = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
    ]
    seen = {STD_ALPHABET, KRYPTOS_ALPHABET}
    for kw in EXTRA_KEYWORDS:
        a = make_keyed_alphabet(kw)
        if a not in seen:
            seen.add(a)
            alphs.append((kw, a))
    return alphs


def crib_score(pt: str) -> int:
    return check_cribs(pt)[0]


def encode_text(text: str, alphabet: str) -> np.ndarray:
    idx = {c: i for i, c in enumerate(alphabet)}
    return np.array([idx[c] for c in text], dtype=np.int32)


def decode_arr(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v)] for v in arr)


# ---------------------------------------------------------------------------
# 2x13 Mixed-Radix Exact Bijection Helpers
# ---------------------------------------------------------------------------

def split_2x13(arr: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Exact bijection x in 0..25 -> (b in {0,1}, m in 0..12)."""
    if mode == "13b+m":
        return (arr // 13).astype(np.int32), (arr % 13).astype(np.int32)
    elif mode == "2m+b":
        return (arr % 2).astype(np.int32), (arr // 2).astype(np.int32)
    raise ValueError(f"Unknown mode: {mode}")


def join_2x13(b: np.ndarray, m: np.ndarray, mode: str) -> np.ndarray:
    """Inverse bijection (b in {0,1}, m in 0..12) -> x in 0..25."""
    if mode == "13b+m":
        return (13 * b + m).astype(np.int32)
    elif mode == "2m+b":
        return (2 * m + b).astype(np.int32)
    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# Precomputed residue index groups for fixed CRIB_POS
# ---------------------------------------------------------------------------

RES_GROUPS: dict[int, list[np.ndarray]] = {}
for _p in range(1, 13):
    groups = []
    for _r in range(_p):
        idxs = np.where(CRIB_POS % _p == _r)[0]
        if len(idxs) > 0:
            groups.append(idxs)
    RES_GROUPS[_p] = groups


def best_periodic_bin_fixed(req: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized optimal periodic binary key for fixed CRIB_POS.

    Args:
        req: shape (B, 24), values in {0, 1}
        p: period 1..12

    Returns:
        scores: (B,) int32
        ok: (B, 24) bool
        keys: (B, p) int32
    """
    B = req.shape[0]
    scores = np.zeros(B, dtype=np.int32)
    ok = np.zeros((B, 24), dtype=bool)
    keys = np.zeros((B, p), dtype=np.int32)
    for r in range(p):
        idxs = np.where(CRIB_POS % p == r)[0]
        c_r = len(idxs)
        if c_r == 0:
            continue
        sub = req[:, idxs]
        ones = sub.sum(axis=1)
        best_bit = (ones * 2 >= c_r).astype(np.int32)
        keys[:, r] = best_bit
        scores += np.maximum(ones, c_r - ones)
        ok[:, idxs] = sub == best_bit[:, None]
    return scores, ok, keys


def best_periodic_mod_fixed(
    req: np.ndarray, p: int, modulus: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized optimal periodic key mod `modulus` for fixed CRIB_POS.

    Args:
        req: shape (B, 24), values in 0..modulus-1
        p: period 1..12
        modulus: alphabet/radix size (13, 26, or 32)

    Returns:
        scores: (B,) int32
        ok: (B, 24) bool
        keys: (B, p) int32
    """
    B = req.shape[0]
    scores = np.zeros(B, dtype=np.int32)
    ok = np.zeros((B, 24), dtype=bool)
    keys = np.zeros((B, p), dtype=np.int32)
    rows = np.arange(B)
    for r in range(p):
        idxs = np.where(CRIB_POS % p == r)[0]
        c_r = len(idxs)
        if c_r == 0:
            continue
        if c_r == 1:
            j = idxs[0]
            keys[:, r] = req[:, j]
            scores += 1
            ok[:, j] = True
            continue
        if c_r == 2:
            j0, j1 = idxs[0], idxs[1]
            v0 = req[:, j0]
            eq = v0 == req[:, j1]
            keys[:, r] = v0
            scores += 1 + eq.astype(np.int32)
            ok[:, j0] = True
            ok[:, j1] = eq
            continue
        counts = np.zeros((B, modulus), dtype=np.int16)
        for j in idxs:
            counts[rows, req[:, j]] += 1
        best_val = counts.argmax(axis=1).astype(np.int32)
        keys[:, r] = best_val
        scores += counts[rows, best_val]
        ok[:, idxs] = req[:, idxs] == best_val[:, None]
    return scores, ok, keys


def best_periodic_mod_varpos(
    req: np.ndarray, pos: np.ndarray, p: int, modulus: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized optimal periodic key mod `modulus` when positions vary per batch item.

    Args:
        req: shape (B, 24), values in 0..modulus-1
        pos: shape (B, 24), integer positions in 0..N-1
        p: period
        modulus: radix size

    Returns:
        scores: (B,) int32
        ok: (B, 24) bool
        keys: (B, p) int32
    """
    B = req.shape[0]
    res = pos % p
    scores = np.zeros(B, dtype=np.int32)
    ok = np.zeros((B, 24), dtype=bool)
    keys = np.zeros((B, p), dtype=np.int32)
    rows = np.arange(B)
    for r in range(p):
        counts = np.zeros((B, modulus), dtype=np.int16)
        present = np.zeros(B, dtype=bool)
        for j in range(24):
            mask = res[:, j] == r
            if mask.any():
                present |= mask
                counts[rows[mask], req[mask, j]] += 1
        best_val = counts.argmax(axis=1).astype(np.int32)
        keys[:, r] = best_val
        scores += np.where(present, counts[rows, best_val], 0)
        for j in range(24):
            mask = res[:, j] == r
            if mask.any():
                ok[mask, j] = req[mask, j] == best_val[mask]
    return scores, ok, keys


# ---------------------------------------------------------------------------
# Permutation Generators (Columnar w = 2..6 + Bifid-style block transforms)
# ---------------------------------------------------------------------------

def columnar_perm(w: int, col_order: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    """Standard columnar transposition pull permutation: out[i] = inp[perm[i]].
    Write row-wise into width w, read out columns in `col_order`."""
    rows = ceil(n / w)
    out = []
    for c in col_order:
        for r in range(rows):
            idx = r * w + c
            if idx < n:
                out.append(idx)
    return tuple(out)


def invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def build_columnar_bank(max_w: int = 6) -> tuple[np.ndarray, list[str]]:
    """Return deduplicated array of shape (M, N) of columnar perms w=2..max_w + inverses."""
    seen: dict[tuple[int, ...], str] = {}
    for w in range(2, max_w + 1):
        for order in permutations(range(w)):
            p = columnar_perm(w, order, N)
            if p not in seen:
                seen[p] = f"col_w{w}_{''.join(map(str, order))}"
            inv = invert_perm(p)
            if inv not in seen:
                seen[inv] = f"inv_col_w{w}_{''.join(map(str, order))}"
    perms = list(seen.keys())
    labels = [seen[p] for p in perms]
    return np.array(perms, dtype=np.int32), labels


def build_bifid_block_transforms(n: int = N) -> tuple[np.ndarray, list[str]]:
    """Build Bifid-style within-block stream permutations for P = 2..97.
    Includes even/odd split-rejoin (and inverse), block reversal, and half-block cyclic shift."""
    seen: dict[tuple[int, ...], str] = {}

    def add(p: tuple[int, ...], label: str) -> None:
        if p not in seen:
            seen[p] = label

    # Identity
    add(tuple(range(n)), "id")
    # Global reverse
    add(tuple(range(n - 1, -1, -1)), "rev_all")

    for P in range(2, n + 1):
        # 1. Even/odd split-rejoin within each block of size P (Bifid horizontal-pair style)
        eo = []
        for start in range(0, n, P):
            blk = list(range(start, min(start + P, n)))
            eo.extend(blk[0::2] + blk[1::2])
        eo_t = tuple(eo)
        add(eo_t, f"blk_eo_P{P}")
        add(invert_perm(eo_t), f"inv_blk_eo_P{P}")

        # 2. Block-wise reversal
        rev = []
        for start in range(0, n, P):
            blk = list(range(start, min(start + P, n)))
            rev.extend(blk[::-1])
        add(tuple(rev), f"blk_rev_P{P}")

        # 3. Block-wise cyclic shift by 1 and by P//2 (if > 1)
        for s in sorted({1, P // 2}):
            if 0 < s < P:
                sh = []
                for start in range(0, n, P):
                    blk = list(range(start, min(start + P, n)))
                    L = len(blk)
                    ss = s % L
                    sh.extend(blk[ss:] + blk[:ss])
                sh_t = tuple(sh)
                add(sh_t, f"blk_sh{s}_P{P}")
                add(invert_perm(sh_t), f"inv_blk_sh{s}_P{P}")

    perms = list(seen.keys())
    labels = [seen[p] for p in perms]
    return np.array(perms, dtype=np.int32), labels


# ---------------------------------------------------------------------------
# Result Tracker
# ---------------------------------------------------------------------------

class BestTracker:
    def __init__(self) -> None:
        self.tested: int = 0
        self.best_crib: int = 0
        self.best_ioc: float = 0.0
        self.best_crib_info: str = ""
        self.best_crib_pt: str = ""
        self.best_ioc_info: str = ""
        self.best_ioc_pt: str = ""

    def consider(self, crib_score: int, pt: str, info: str) -> None:
        ioc = index_of_coincidence(pt)
        if crib_score > self.best_crib or (crib_score == self.best_crib and ioc > self.best_ioc and not self.best_crib_pt):
            self.best_crib = crib_score
            self.best_crib_info = info
            self.best_crib_pt = pt
        elif crib_score == self.best_crib and ioc > index_of_coincidence(self.best_crib_pt):
            self.best_crib_info = info
            self.best_crib_pt = pt
        if ioc > self.best_ioc:
            self.best_ioc = ioc
            self.best_ioc_info = info
            self.best_ioc_pt = pt


# ---------------------------------------------------------------------------
# Part A: 2x13 Mixed-Radix Exact Fractionation
# ---------------------------------------------------------------------------

def run_part_a(
    ct_text: str,
    alphabets: list[tuple[str, str]],
    col_perms: np.ndarray,
    col_labels: list[str],
    bifid_perms: np.ndarray,
    bifid_labels: list[str],
    max_p: int = 12,
    verbose: bool = True,
) -> BestTracker:
    tracker = BestTracker()
    idx_n = np.arange(N, dtype=np.int32)

    # Precompute cyclic shift + reversal transforms (97 shifts x 2 rev = 194)
    shift_perms = np.empty((2 * N, N), dtype=np.int32)
    shift_labels: list[str] = []
    for s in range(N):
        shift_perms[s] = (idx_n + s) % N
        shift_labels.append(f"sh{s}")
    for s in range(N):
        shift_perms[N + s] = (N - 1 - ((idx_n + s) % N))
        shift_labels.append(f"rev_sh{s}")

    # Fixed parity masks (non-fitted b keys): KRYPTOS (p=7), PALIMPSEST (p=10), ABSCISSA (p=8), KRYPTOS_ALPHABET (p=26)
    fixed_masks_info: list[tuple[str, np.ndarray]] = []
    for name, kw in [
        ("zero", "A"),
        ("ones", "B"),
        ("KRYPTOS_par", "KRYPTOS"),
        ("PALIMPSEST_par", "PALIMPSEST"),
        ("ABSCISSA_par", "ABSCISSA"),
        ("KRYALPH_par", KRYPTOS_ALPHABET),
    ]:
        arr = np.array([STD_ALPHABET.index(c) % 2 for c in kw], dtype=np.int32)
        mask_97 = arr[idx_n % len(arr)]
        fixed_masks_info.append((name, mask_97))

    # --- A1: All 12 alphabets x 2 modes x shifts/reversals x periodic (p_b=1..max_p, p_m=1..max_p) ---
    for alph_name, alph in alphabets:
        ct_arr = encode_text(ct_text, alph)
        pt_crib = np.array([alph.index(c) for c in CRIB_PT_CHARS], dtype=np.int32)

        for mode in ("13b+m", "2m+b"):
            b_ct, m_ct = split_2x13(ct_arr, mode)
            b_pt, m_pt = split_2x13(pt_crib, mode)

            # Candidate b streams: 194 shift/rev transforms
            b_cands = b_ct[shift_perms]  # (194, 97)
            b_req = b_cands[:, CRIB_POS] ^ b_pt[None, :]  # (194, 24)

            # Candidate m streams: 194 shift/rev transforms
            m_cands = m_ct[shift_perms]  # (194, 97)
            m_req_vig = (m_cands[:, CRIB_POS] - m_pt[None, :]) % 13  # (194, 24)
            m_req_beau = (m_cands[:, CRIB_POS] + m_pt[None, :]) % 13  # (194, 24)

            # Precompute optimal b_ok for each p_b = 1..max_p
            b_oks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for pb in range(1, max_p + 1):
                b_oks[pb] = best_periodic_bin_fixed(b_req, pb)

            # Fixed parity masks on b (p_b = 0 / fixed)
            b_fixed_oks: list[tuple[str, np.ndarray, np.ndarray]] = []
            for mname, mask_97 in fixed_masks_info:
                ok_f = b_req == mask_97[CRIB_POS][None, :]
                b_fixed_oks.append((mname, ok_f, mask_97))

            # For each m_variant (vig, beau) and p_m = 1..max_p:
            # Test (a) b shifted/rev (194) with m unshifted/rev (2: id, rev_all)
            #      (b) m shifted/rev (194) with b unshifted/rev (2: id, rev_all)
            #      (c) ALL 194 x 194 pairs for p_b = p_m (or p_b = 1..max_p via fast matmul!)
            # Using uint8 matmul: (194, 24) @ (24, 194) = (194, 194) in <0.1 ms!
            for m_var, m_req in (("vig", m_req_vig), ("beau", m_req_beau)):
                for pm in range(1, max_p + 1):
                    m_sc, m_ok, m_keys = best_periodic_mod_fixed(m_req, pm, 13)
                    m_ok_u8 = m_ok.astype(np.uint16)  # (194, 24)

                    # Fixed parity masks on b x all 194 m shifts
                    for mname, ok_f, mask_97 in b_fixed_oks:
                        mat = ok_f.astype(np.uint16) @ m_ok_u8.T  # (194, 194)
                        tracker.tested += mat.size
                        mx = int(mat.max())
                        if mx >= max(tracker.best_crib, 14):
                            bi, mi = np.unravel_index(int(mat.argmax()), mat.shape)
                            b_dec = b_cands[bi] ^ mask_97
                            k_m = m_keys[mi][idx_n % pm]
                            m_dec = (m_cands[mi] - k_m) % 13 if m_var == "vig" else (k_m - m_cands[mi]) % 13
                            pt = decode_arr(join_2x13(b_dec, m_dec, mode), alph)
                            cs = crib_score(pt)
                            tracker.consider(
                                cs, pt,
                                f"A1 {alph_name} {mode} b={shift_labels[bi]}^{mname} m={shift_labels[mi]} {m_var}(p={pm})"
                            )

                    # Periodic b keys p_b = 1..max_p x all 194 x 194 shift/rev pairs!
                    for pb in range(1, max_p + 1):
                        b_sc, b_ok, b_keys = b_oks[pb]
                        mat = b_ok.astype(np.uint16) @ m_ok_u8.T  # (194, 194)
                        tracker.tested += mat.size
                        mx = int(mat.max())
                        if mx >= max(tracker.best_crib, 16):
                            bi, mi = np.unravel_index(int(mat.argmax()), mat.shape)
                            k_b = b_keys[bi][idx_n % pb]
                            b_dec = b_cands[bi] ^ k_b
                            k_m = m_keys[mi][idx_n % pm]
                            m_dec = (m_cands[mi] - k_m) % 13 if m_var == "vig" else (k_m - m_cands[mi]) % 13
                            pt = decode_arr(join_2x13(b_dec, m_dec, mode), alph)
                            cs = crib_score(pt)
                            tracker.consider(
                                cs, pt,
                                f"A1 {alph_name} {mode} b={shift_labels[bi]}(pb={pb}) m={shift_labels[mi]} {m_var}(pm={pm})"
                            )

    # --- A2: Bifid-style block recombination (P=2..97) & Columnar w=2..6 on b and m ---
    # Test on STD and KRYPTOS (both modes)
    for alph_name, alph in alphabets[:2]:
        ct_arr = encode_text(ct_text, alph)
        pt_crib = np.array([alph.index(c) for c in CRIB_PT_CHARS], dtype=np.int32)

        for mode in ("13b+m", "2m+b"):
            b_ct, m_ct = split_2x13(ct_arr, mode)
            b_pt, m_pt = split_2x13(pt_crib, mode)

            # 1) Bifid block transforms (~600 perms) on b and m
            b_bif = b_ct[bifid_perms]
            m_bif = m_ct[bifid_perms]
            b_req_bif = b_bif[:, CRIB_POS] ^ b_pt[None, :]
            m_req_bif_v = (m_bif[:, CRIB_POS] - m_pt[None, :]) % 13
            m_req_bif_b = (m_bif[:, CRIB_POS] + m_pt[None, :]) % 13

            # Same transform on both b & m, OR transform on b only (m=id), OR transform on m only (b=id)
            for pb in range(1, 11):
                _, b_ok, b_keys = best_periodic_bin_fixed(b_req_bif, pb)
                b_ok_u8 = b_ok.astype(np.uint16)
                for m_var, m_req in (("vig", m_req_bif_v), ("beau", m_req_bif_b)):
                    for pm in range(1, 11):
                        _, m_ok, m_keys = best_periodic_mod_fixed(m_req, pm, 13)
                        m_ok_u8 = m_ok.astype(np.uint16)

                        # (a) Same transform on b and m
                        same_sc = (b_ok & m_ok).sum(axis=1)
                        # (b) Transform on b, m = id (index 0)
                        bonly_sc = (b_ok & m_ok[0:1]).sum(axis=1)
                        # (c) Transform on m, b = id (index 0)
                        monly_sc = (b_ok[0:1] & m_ok).sum(axis=1)
                        tracker.tested += 3 * len(bifid_perms)

                        for tag, sc_arr in (("same", same_sc), ("bonly", bonly_sc), ("monly", monly_sc)):
                            mx = int(sc_arr.max())
                            if mx >= max(tracker.best_crib, 16):
                                idx_best = int(sc_arr.argmax())
                                bi = idx_best if tag != "monly" else 0
                                mi = idx_best if tag != "bonly" else 0
                                b_dec = b_bif[bi] ^ b_keys[bi][idx_n % pb]
                                k_m = m_keys[mi][idx_n % pm]
                                m_dec = (m_bif[mi] - k_m) % 13 if m_var == "vig" else (k_m - m_bif[mi]) % 13
                                pt = decode_arr(join_2x13(b_dec, m_dec, mode), alph)
                                cs = crib_score(pt)
                                tracker.consider(
                                    cs, pt,
                                    f"A2-Bifid {alph_name} {mode} {tag} b={bifid_labels[bi]}(pb={pb}) m={bifid_labels[mi]} {m_var}(pm={pm})"
                                )

            # 2) Independent Columnar w = 2..6 on b only (m=id) and m only (b=id)
            b_col = b_ct[col_perms]
            m_col = m_ct[col_perms]
            b_req_col = b_col[:, CRIB_POS] ^ b_pt[None, :]
            m_req_col_v = (m_col[:, CRIB_POS] - m_pt[None, :]) % 13
            m_req_col_b = (m_col[:, CRIB_POS] + m_pt[None, :]) % 13

            b_id_req = (b_ct[CRIB_POS] ^ b_pt)[None, :]
            m_id_req_v = ((m_ct[CRIB_POS] - m_pt) % 13)[None, :]
            m_id_req_b = ((m_ct[CRIB_POS] + m_pt) % 13)[None, :]

            for pb in range(1, 11):
                _, b_col_ok, b_col_keys = best_periodic_bin_fixed(b_req_col, pb)
                _, b_id_ok, b_id_keys = best_periodic_bin_fixed(b_id_req, pb)
                for m_var, m_req_c, m_req_i in (
                    ("vig", m_req_col_v, m_id_req_v),
                    ("beau", m_req_col_b, m_id_req_b),
                ):
                    for pm in range(1, 11):
                        _, m_col_ok, m_col_keys = best_periodic_mod_fixed(m_req_c, pm, 13)
                        _, m_id_ok, m_id_keys = best_periodic_mod_fixed(m_req_i, pm, 13)

                        # b=col, m=id
                        sc_bc = (b_col_ok & m_id_ok).sum(axis=1)
                        # b=id, m=col
                        sc_mc = (b_id_ok & m_col_ok).sum(axis=1)
                        tracker.tested += 2 * len(col_perms)

                        mx_b = int(sc_bc.max())
                        if mx_b >= max(tracker.best_crib, 16):
                            bi = int(sc_bc.argmax())
                            b_dec = b_col[bi] ^ b_col_keys[bi][idx_n % pb]
                            k_m = m_id_keys[0][idx_n % pm]
                            m_dec = (m_ct - k_m) % 13 if m_var == "vig" else (k_m - m_ct) % 13
                            pt = decode_arr(join_2x13(b_dec, m_dec, mode), alph)
                            tracker.consider(
                                crib_score(pt), pt,
                                f"A2-ColB {alph_name} {mode} b={col_labels[bi]}(pb={pb}) m=id {m_var}(pm={pm})"
                            )

                        mx_m = int(sc_mc.max())
                        if mx_m >= max(tracker.best_crib, 16):
                            mi = int(sc_mc.argmax())
                            b_dec = b_ct ^ b_id_keys[0][idx_n % pb]
                            k_m = m_col_keys[mi][idx_n % pm]
                            m_dec = (m_col[mi] - k_m) % 13 if m_var == "vig" else (k_m - m_col[mi]) % 13
                            pt = decode_arr(join_2x13(b_dec, m_dec, mode), alph)
                            tracker.consider(
                                crib_score(pt), pt,
                                f"A2-ColM {alph_name} {mode} b=id(pb={pb}) m={col_labels[mi]} {m_var}(pm={pm})"
                            )

    if verbose:
        print(f"[Part A] tested={tracker.tested:,} crib_best={tracker.best_crib}/24 ioc={tracker.best_ioc:.4f}")
        if tracker.best_crib_info:
            print(f"         best_crib: {tracker.best_crib_info}")
            print(f"         pt: {tracker.best_crib_pt}")
    return tracker


# ---------------------------------------------------------------------------
# Part B: 5-Bit Bacon / A=0..Z=25 Bit-Plane Shifts & Periodic XOR
# ---------------------------------------------------------------------------

def build_bit_perm_luts() -> tuple[np.ndarray, list[str]]:
    """Precompute lookup tables (120, 32) for all 5! = 120 bit permutations of 5-bit ints."""
    luts = np.zeros((120, 32), dtype=np.int32)
    labels: list[str] = []
    vals = np.arange(32, dtype=np.int32)
    for idx, perm in enumerate(permutations(range(5))):
        out = np.zeros(32, dtype=np.int32)
        for dst_bit, src_bit in enumerate(perm):
            out |= ((vals >> src_bit) & 1) << dst_bit
        luts[idx] = out
        labels.append("".join(map(str, perm)))
    return luts, labels


def run_part_b(
    ct_text: str,
    alphabets: list[tuple[str, str]],
    verbose: bool = True,
) -> BestTracker:
    tracker = BestTracker()
    idx_n = np.arange(N, dtype=np.int32)
    bit_luts, bit_labels = build_bit_perm_luts()  # (120, 32)

    # Precompute 194 shift/rev perms for bit-plane operations
    shift_perms = np.empty((2 * N, N), dtype=np.int32)
    shift_labels: list[str] = []
    for s in range(N):
        shift_perms[s] = (idx_n + s) % N
        shift_labels.append(f"sh{s}")
    for s in range(N):
        shift_perms[N + s] = (N - 1 - ((idx_n + s) % N))
        shift_labels.append(f"rev_sh{s}")

    # Precompute structured 5-plane shift tuples for Vig/Beau (carries couple planes)
    plane_shift_configs: list[tuple[str, tuple[int, ...], int]] = []
    # (label, shifts_5, rev_mask)
    # 1. All 32 reversal masks with zero shifts
    for rmask in range(32):
        plane_shift_configs.append((f"rev{rmask:05b}", (0, 0, 0, 0, 0), rmask))
    # 2. Single-plane shifts (5 x 96 = 480)
    for k in range(5):
        for s in range(1, N):
            sh = [0, 0, 0, 0, 0]
            sh[k] = s
            plane_shift_configs.append((f"p{k}_sh{s}", tuple(sh), 0))
    # 3. Linear progression shifts k*d and (4-k)*d for d = 1..96 (192)
    for d in range(1, N):
        plane_shift_configs.append((f"lin_up_d{d}", tuple((k * d) % N for k in range(5)), 0))
        plane_shift_configs.append((f"lin_dn_d{d}", tuple(((4 - k) * d) % N for k in range(5)), 0))
    # 4. Small 5-plane shifts {-1, 0, 1}^5 = 243
    for s0 in (-1, 0, 1):
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                for s3 in (-1, 0, 1):
                    for s4 in (-1, 0, 1):
                        if s0 == s1 == s2 == s3 == s4 == 0:
                            continue
                        plane_shift_configs.append((f"sm_{s0}_{s1}_{s2}_{s3}_{s4}", (s0 % N, s1 % N, s2 % N, s3 % N, s4 % N), 0))

    offsets = (0, 1, 3)

    for alph_name, alph in alphabets[:2]:  # STD and KRYPTOS
        ct_base = encode_text(ct_text, alph)
        pt_crib_base = np.array([alph.index(c) for c in CRIB_PT_CHARS], dtype=np.int32)

        for off in offsets:
            ct_5 = ct_base + off  # values in off..off+25
            pt_crib_5 = pt_crib_base + off

            # --- B1: All 120 bit permutations x periodic 5-bit XOR (p = 1..12) ---
            c_perm = bit_luts[:, ct_5]  # (120, 97)
            xor_req = c_perm[:, CRIB_POS] ^ pt_crib_5[None, :]  # (120, 24), values 0..31

            for p in range(1, 13):
                scores, ok, keys = best_periodic_mod_fixed(xor_req, p, 32)
                tracker.tested += 120
                mx = int(scores.max())
                if mx >= max(tracker.best_crib, 14):
                    bi = int(scores.argmax())
                    k_full = keys[bi][idx_n % p]
                    dec_raw = (c_perm[bi] ^ k_full) - off
                    valid_cnt = int(((dec_raw >= 0) & (dec_raw < 26)).sum())
                    dec_wrap = dec_raw % 26
                    pt = decode_arr(dec_wrap, alph)
                    cs = crib_score(pt)
                    tracker.consider(
                        cs, pt,
                        f"B1-XOR {alph_name} off={off} bitperm={bit_labels[bi]} p={p} valid={valid_cnt}/97"
                    )

            # Also bit permutation with mod-26 wrap + periodic Vig/Beau (p = 1..10)
            c_perm_wrap = (c_perm - off) % 26
            vig_req = (c_perm_wrap[:, CRIB_POS] - pt_crib_base[None, :]) % 26
            beau_req = (c_perm_wrap[:, CRIB_POS] + pt_crib_base[None, :]) % 26
            for vname, req in (("vig", vig_req), ("beau", beau_req)):
                for p in range(1, 11):
                    scores, _, keys = best_periodic_mod_fixed(req, p, 26)
                    tracker.tested += 120
                    mx = int(scores.max())
                    if mx >= max(tracker.best_crib, 14):
                        bi = int(scores.argmax())
                        k_full = keys[bi][idx_n % p]
                        dec = (c_perm_wrap[bi] - k_full) % 26 if vname == "vig" else (k_full - c_perm_wrap[bi]) % 26
                        pt = decode_arr(dec, alph)
                        tracker.consider(
                            crib_score(pt), pt,
                            f"B1-{vname} {alph_name} off={off} bitperm={bit_labels[bi]} p={p}"
                        )

            # --- B2a: Factorized Independent 5-Plane Shift/Rev Search under Periodic 5-Bit XOR (p = 1..8) ---
            # Because 5-bit XOR is bitwise independent, each bit plane k=0..4 can be solved independently!
            # A true 24/24 solution MUST have score 24/24 on EVERY plane k=0..4.
            ct_planes = [(ct_5 >> k) & 1 for k in range(5)]
            pt_planes = [(pt_crib_5 >> k) & 1 for k in range(5)]

            for p in range(1, 9):
                plane_best_idx = []
                plane_best_key = []
                plane_best_sc = []
                for k in range(5):
                    c_k = ct_planes[k][shift_perms]  # (194, 97)
                    req_k = c_k[:, CRIB_POS] ^ pt_planes[k][None, :]
                    sc_k, _, keys_k = best_periodic_bin_fixed(req_k, p)
                    best_i = int(sc_k.argmax())
                    plane_best_idx.append(best_i)
                    plane_best_key.append(keys_k[best_i])
                    plane_best_sc.append(int(sc_k[best_i]))
                # Effective space checked for this p is 194^5, record direct plane evaluations (5*194=970)
                tracker.tested += 5 * len(shift_perms)
                # Reconstruct the combined best-per-plane candidate
                rec = np.zeros(N, dtype=np.int32)
                for k in range(5):
                    c_k_best = ct_planes[k][shift_perms[plane_best_idx[k]]]
                    dec_k = c_k_best ^ plane_best_key[k][idx_n % p]
                    rec |= (dec_k << k)
                dec_raw = rec - off
                valid_cnt = int(((dec_raw >= 0) & (dec_raw < 26)).sum())
                pt = decode_arr(dec_raw % 26, alph)
                cs = crib_score(pt)
                if cs >= max(tracker.best_crib, 14) or min(plane_best_sc) == 24:
                    sh_desc = ",".join(shift_labels[i] for i in plane_best_idx)
                    tracker.consider(
                        cs, pt,
                        f"B2-IndepXOR {alph_name} off={off} p={p} planes=[{sh_desc}] min_pl={min(plane_best_sc)} valid={valid_cnt}/97"
                    )

            # --- B2b: Structured 5-plane shifts/reversals x mod-26 wrap x Vig/Beau (p = 1..8) ---
            num_cfg = len(plane_shift_configs)
            shifted_vals = np.zeros((num_cfg, N), dtype=np.int32)
            for ci, (_, sh5, rmask) in enumerate(plane_shift_configs):
                acc = np.zeros(N, dtype=np.int32)
                for k in range(5):
                    p_idx = (N + sh5[k]) if ((rmask >> k) & 1) else sh5[k]
                    acc |= (ct_planes[k][shift_perms[p_idx]] << k)
                shifted_vals[ci] = (acc - off) % 26

            v_req = (shifted_vals[:, CRIB_POS] - pt_crib_base[None, :]) % 26
            b_req = (shifted_vals[:, CRIB_POS] + pt_crib_base[None, :]) % 26
            for vname, req in (("vig", v_req), ("beau", b_req)):
                for p in range(1, 9):
                    scores, _, keys = best_periodic_mod_fixed(req, p, 26)
                    tracker.tested += num_cfg
                    mx = int(scores.max())
                    if mx >= max(tracker.best_crib, 14):
                        ci = int(scores.argmax())
                        k_full = keys[ci][idx_n % p]
                        dec = (shifted_vals[ci] - k_full) % 26 if vname == "vig" else (k_full - shifted_vals[ci]) % 26
                        pt = decode_arr(dec, alph)
                        tracker.consider(
                            crib_score(pt), pt,
                            f"B2-Shift-{vname} {alph_name} off={off} cfg={plane_shift_configs[ci][0]} p={p}"
                        )

    if verbose:
        print(f"[Part B] tested={tracker.tested:,} crib_best={tracker.best_crib}/24 ioc={tracker.best_ioc:.4f}")
        if tracker.best_crib_info:
            print(f"         best_crib: {tracker.best_crib_info}")
            print(f"         pt: {tracker.best_crib_pt}")
    return tracker


# ---------------------------------------------------------------------------
# Part C: 2x13 Mixed-Radix x Outer Columnar Transposition (w = 2..6)
# ---------------------------------------------------------------------------

def run_part_c(
    ct_text: str,
    alphabets: list[tuple[str, str]],
    col_perms: np.ndarray,
    col_labels: list[str],
    max_p: int = 10,
    verbose: bool = True,
) -> BestTracker:
    tracker = BestTracker()
    idx_n = np.arange(N, dtype=np.int32)
    num_perms = len(col_perms)

    # Precompute inverse perms for Order 2 reconstruction
    inv_col_perms = np.argsort(col_perms, axis=1).astype(np.int32)

    # Precompute 97 cyclic shifts
    cyc_shifts = np.array([(idx_n + s) % N for s in range(N)], dtype=np.int32)  # (97, 97)

    for alph_name, alph in alphabets[:2]:  # STD and KRYPTOS
        ct_arr = encode_text(ct_text, alph)
        pt_crib = np.array([alph.index(c) for c in CRIB_PT_CHARS], dtype=np.int32)

        for mode in ("13b+m", "2m+b"):
            b_ct, m_ct = split_2x13(ct_arr, mode)
            b_pt, m_pt = split_2x13(pt_crib, mode)

            # =================================================================
            # Order 1: Inner Mixed-Radix -> Outer Columnar T
            # Decrypt: undo T first (M = CT[perm]), then split M -> (b_M, m_M),
            # undo bit-shift s=0..96 + pb=1..max_p and pm=1..max_p.
            # Exact branch-and-bound: combined_score <= m_score(perm, pm).
            # =================================================================
            m_after_t = m_ct[col_perms]  # (P, 97)
            b_after_t = b_ct[col_perms]  # (P, 97)
            m_req_v = (m_after_t[:, CRIB_POS] - m_pt[None, :]) % 13
            m_req_b = (m_after_t[:, CRIB_POS] + m_pt[None, :]) % 13

            for m_var, m_req in (("vig", m_req_v), ("beau", m_req_b)):
                for pm in range(1, max_p + 1):
                    m_sc, m_ok, m_keys = best_periodic_mod_fixed(m_req, pm, 13)
                    # Virtual space covered for this (m_var, pm): num_perms * 97 * max_p
                    tracker.tested += num_perms * N * max_p

                    # Exact branch-and-bound: only evaluate b-shifts for perms where m_sc >= thresh
                    thresh = max(tracker.best_crib, 15)
                    cand_idxs = np.where(m_sc >= thresh)[0]
                    # Also always check top 5 perms even if below thresh so tracker gets populated
                    if len(cand_idxs) == 0:
                        cand_idxs = np.argsort(m_sc)[-3:]

                    for pi in cand_idxs:
                        b_stream = b_after_t[pi]  # (97,)
                        b_shifted = b_stream[cyc_shifts]  # (97, 97)
                        b_req = b_shifted[:, CRIB_POS] ^ b_pt[None, :]  # (97, 24)
                        m_ok_row = m_ok[pi]  # (24,)

                        for pb in range(1, max_p + 1):
                            _, b_ok, b_keys = best_periodic_bin_fixed(b_req, pb)
                            comb = (b_ok & m_ok_row[None, :]).sum(axis=1)
                            mx = int(comb.max())
                            if mx >= max(tracker.best_crib, 15):
                                si = int(comb.argmax())
                                b_dec = b_shifted[si] ^ b_keys[si][idx_n % pb]
                                k_m = m_keys[pi][idx_n % pm]
                                m_dec = (m_after_t[pi] - k_m) % 13 if m_var == "vig" else (k_m - m_after_t[pi]) % 13
                                pt = decode_arr(join_2x13(b_dec, m_dec, mode), alph)
                                tracker.consider(
                                    crib_score(pt), pt,
                                    f"C-Ord1 {alph_name} {mode} T={col_labels[pi]} b_sh={si}(pb={pb}) {m_var}(pm={pm})"
                                )

            # =================================================================
            # Order 2: Inner Columnar T -> Outer Mixed-Radix
            # Encryption: M[T[j]] = PT[j]; then m_C[i] = (m_M[i] + km[i%pm])%13,
            #             b_C[i] = b_M[(i+s)%N] ^ kb[i%pb] (or XOR before shift).
            # At PT crib pos j, intermediate pos is i = T[j] = col_perms[pi, CRIB_POS].
            # m_req[pi, j] = (m_ct[i] - m_pt[j]) % 13, keyed at i % pm.
            # =================================================================
            pos_t = col_perms[:, CRIB_POS]  # (P, 24)
            m_at_pos = m_ct[pos_t]  # (P, 24)
            m_req2_v = (m_at_pos - m_pt[None, :]) % 13
            m_req2_b = (m_at_pos + m_pt[None, :]) % 13

            for m_var, m_req in (("vig", m_req2_v), ("beau", m_req2_b)):
                for pm in range(1, max_p + 1):
                    m_sc, m_ok, m_keys = best_periodic_mod_varpos(m_req, pos_t, pm, 13)
                    tracker.tested += num_perms * N * max_p

                    thresh = max(tracker.best_crib, 15)
                    cand_idxs = np.where(m_sc >= thresh)[0]
                    if len(cand_idxs) == 0:
                        cand_idxs = np.argsort(m_sc)[-2:]

                    for pi in cand_idxs:
                        p_row = pos_t[pi]  # (24,)
                        m_ok_row = m_ok[pi]
                        # Shifted positions for b: (p_row + s) % N for s = 0..96
                        b_pos = (p_row[None, :] + np.arange(N, dtype=np.int32)[:, None]) % N  # (97, 24)
                        b_req = b_ct[b_pos] ^ b_pt[None, :]  # (97, 24)

                        for pb in range(1, max_p + 1):
                            # Check XOR keyed at b_pos % pb
                            _, b_ok, b_keys = best_periodic_mod_varpos(b_req, b_pos, pb, 2)
                            comb = (b_ok & m_ok_row[None, :]).sum(axis=1)
                            mx = int(comb.max())
                            if mx >= max(tracker.best_crib, 15):
                                si = int(comb.argmax())
                                # Decrypt full intermediate M:
                                k_b = b_keys[si][idx_n % pb]
                                b_m = (b_ct ^ k_b)[(idx_n + si) % N]
                                k_m = m_keys[pi][idx_n % pm]
                                m_m = (m_ct - k_m) % 13 if m_var == "vig" else (k_m - m_ct) % 13
                                m_full = join_2x13(b_m, m_m, mode)
                                # Undo columnar: PT[j] = M[col_perms[pi, j]]
                                pt = decode_arr(m_full[col_perms[pi]], alph)
                                tracker.consider(
                                    crib_score(pt), pt,
                                    f"C-Ord2 {alph_name} {mode} T={col_labels[pi]} b_sh={si}(pb={pb}) {m_var}(pm={pm})"
                                )

    if verbose:
        print(f"[Part C] tested={tracker.tested:,} crib_best={tracker.best_crib}/24 ioc={tracker.best_ioc:.4f}")
        if tracker.best_crib_info:
            print(f"         best_crib: {tracker.best_crib_info}")
            print(f"         pt: {tracker.best_crib_pt}")
    return tracker


# ---------------------------------------------------------------------------
# Synthetic Self-Test
# ---------------------------------------------------------------------------

def run_synthetic_self_test(
    alphabets: list[tuple[str, str]],
    col_perms: np.ndarray,
    col_labels: list[str],
    bifid_perms: np.ndarray,
    bifid_labels: list[str],
) -> None:
    print("=== Running Synthetic Self-Tests ===")
    # Construct a 97-char synthetic English-like plaintext with exact K4 cribs
    base = list("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGSANDTHECRYPTICSCULPTUREATLANGLEYHOLDSTHESECRETOFKRYPTOSFOURXXX")
    assert len(base) == N
    for pos, ch in CRIB_CHARS.items():
        base[pos] = ch
    synth_pt = "".join(base)
    assert crib_score(synth_pt) == 24

    idx_n = np.arange(N, dtype=np.int32)

    # --- Test 1: 2x13 Mixed-Radix with shifted bit-plane (shift=17) + mod-13 key (p=7) + XOR bit key (p=5) ---
    alph = KRYPTOS_ALPHABET
    pt_arr = encode_text(synth_pt, alph)
    b_p, m_p = split_2x13(pt_arr, "13b+m")
    kb = np.array([1, 0, 1, 1, 0], dtype=np.int32)  # p=5
    km = np.array([3, 11, 7, 2, 9, 5, 12], dtype=np.int32)  # p=7
    # Encrypt: b_c[(i + 17) % N] = b_p[i] ^ kb[i % 5]  => b_c[j] = (b_p ^ kb)[(j - 17) % N]
    # So decrypting shifts b_c by +17 and XORs with kb!
    b_xored = b_p ^ kb[idx_n % 5]
    b_c = b_xored[(idx_n - 17) % N]
    m_c = (m_p + km[idx_n % 7]) % 13
    ct1 = decode_arr(join_2x13(b_c, m_c, "13b+m"), alph)

    t1 = run_part_a(ct1, alphabets[:2], col_perms[:5], col_labels[:5], bifid_perms[:5], bifid_labels[:5], max_p=8, verbose=False)
    print(f"  [Self-Test 1: 2x13 sh=17 pb=5 pm=7] crib_best={t1.best_crib}/24 info={t1.best_crib_info}")
    assert t1.best_crib == 24, f"Self-Test 1 failed: got {t1.best_crib}/24"

    # --- Test 2: 5-bit periodic XOR (p=7) with bit permutation ---
    pt_arr_std = encode_text(synth_pt, STD_ALPHABET)
    # Choose a 5-bit XOR key of period 7 and bit permutation (2,0,4,1,3); wrap mod 26 if needed
    # Better: choose a 5-bit XOR key whose bits 4,3 stay valid or test exact 5-bit XOR with off=0
    # Note: if XOR key has values in 0..31, in real cipher ct_5 = inv_perm(pt_5 ^ k) must be in 0..25
    # OR if we use XOR key values in {0, 1, 2, 3, 4, 5, 6, 7} (low 3 bits, so 0..23 stays in 0..23; for 24,25 avoid bit 1..2 overflow -> use low 1 bit or off=3 with key in {0..3}!)
    # With off=3, pt_5 in 3..28. Actually if key is in {0, 1} on bits 0..1? Even simpler: off=0, pt_5 in 0..25;
    # XOR with k_xor = [1, 0, 1, 0, 1, 1, 0] (p=7) keeps 0..25 strictly in 0..25 (bijection on 0..25!).
    # Wait: even better, for any x in 0..25, x^1 is in 0..25 because 25^1=24, 24^1=25!
    # And what about higher bits? With off=3 (3..28): 3^0=3, 28^0=28; if we test a general 5-bit XOR key [5, 2, 7, 1, 6, 3, 4] on 0..25 where out-of-range wraps mod 26, wait: if ct is stored as a letter A..Z, ct_5 = pt_5 ^ k must be in 0..25 for exact recovery!
    # Let's construct a valid 5-bit XOR key of period 7 that maps every letter of synth_pt into 0..25:
    k_xor = np.array([1, 2, 3, 5, 4, 6, 7], dtype=np.int32)
    # Check if any position overflows 25; if so, adjust that non-crib plaintext char so ct is exact A..Z!
    pt2_arr = pt_arr_std.copy()
    for i in range(N):
        if (pt2_arr[i] ^ k_xor[i % 7]) >= 26:
            # All crib chars: check if crib overflows; if so, pick a key value for that residue that doesn't overflow any crib
            pass
    # Pick a p=7 5-bit XOR key where ALL 97 chars of synth_pt map strictly into 0..25!
    k_xor_valid = []
    for r in range(7):
        pos_r = np.where(idx_n % 7 == r)[0]
        vals_r = pt_arr_std[pos_r]
        chosen = 0
        for cand in range(31, 0, -1):
            if np.all((vals_r ^ cand) < 26):
                chosen = cand
                break
        k_xor_valid.append(chosen)
    k_xor_arr = np.array(k_xor_valid, dtype=np.int32)
    ct2_arr = pt_arr_std ^ k_xor_arr[idx_n % 7]
    assert np.all((ct2_arr >= 0) & (ct2_arr < 26))
    ct2 = decode_arr(ct2_arr, STD_ALPHABET)

    t2 = run_part_b(ct2, alphabets[:2], verbose=False)
    print(f"  [Self-Test 2: 5-bit XOR p=7 keys={k_xor_valid}] crib_best={t2.best_crib}/24 info={t2.best_crib_info}")
    assert t2.best_crib == 24, f"Self-Test 2 failed: got {t2.best_crib}/24"

    # --- Test 3: Part C (2x13 Mixed-Radix + Outer Columnar w=5) ---
    # Encrypt synth_pt with 2x13 (sh=17, pb=5, pm=7) -> ct1, then apply outer columnar w=5 (2,0,4,1,3)
    p_w5 = columnar_perm(5, (2, 0, 4, 1, 3), N)
    ct3 = "".join(ct1[i] for i in p_w5)
    t3 = run_part_c(ct3, alphabets[:2], col_perms, col_labels, max_p=8, verbose=False)
    print(f"  [Self-Test 3: 2x13 + Outer Col w=5] crib_best={t3.best_crib}/24 info={t3.best_crib_info}")
    assert t3.best_crib == 24, f"Self-Test 3 failed: got {t3.best_crib}/24"
    print("=== All Synthetic Self-Tests PASSED (24/24) ===\n")


def main() -> None:
    t0 = time.perf_counter()
    alphabets = build_alphabets()
    col_perms, col_labels = build_columnar_bank(max_w=6)
    bifid_perms, bifid_labels = build_bifid_block_transforms(N)
    print(f"Loaded {len(alphabets)} alphabets, {len(col_perms)} columnar perms (w=2..6 + inv), {len(bifid_perms)} Bifid block perms.")

    # 1. Synthetic self-tests
    run_synthetic_self_test(alphabets, col_perms, col_labels, bifid_perms, bifid_labels)

    # 2. Run on K4 ciphertext
    t_k4 = time.perf_counter()
    res_a = run_part_a(K4_CIPHERTEXT, alphabets, col_perms, col_labels, bifid_perms, bifid_labels, max_p=12, verbose=True)
    res_b = run_part_b(K4_CIPHERTEXT, alphabets, verbose=True)
    res_c = run_part_c(K4_CIPHERTEXT, alphabets, col_perms, col_labels, max_p=10, verbose=True)

    total_tested = res_a.tested + res_b.tested + res_c.tested
    best_crib = max(res_a.best_crib, res_b.best_crib, res_c.best_crib)
    best_ioc = max(res_a.best_ioc, res_b.best_ioc, res_c.best_ioc)
    elapsed = time.perf_counter() - t0
    elapsed_k4 = time.perf_counter() - t_k4

    print("\n=== H96 Summary ===")
    print(f"Total tested: {total_tested:,}")
    print(f"  Part A (2x13 Mixed-Radix + Bifid/Col): tested={res_a.tested:,}, crib_best={res_a.best_crib}/24, ioc={res_a.best_ioc:.4f}")
    print(f"  Part B (5-Bit Bacon/XOR/Bit-Planes):   tested={res_b.tested:,}, crib_best={res_b.best_crib}/24, ioc={res_b.best_ioc:.4f}")
    print(f"  Part C (2x13 x Outer Columnar w=2..6): tested={res_c.tested:,}, crib_best={res_c.best_crib}/24, ioc={res_c.best_ioc:.4f}")
    print(f"Overall crib_best: {best_crib}/24 | best_ioc: {best_ioc:.4f}")
    print(f"Elapsed: {elapsed:.2f}s (K4 scan: {elapsed_k4:.2f}s)")


if __name__ == "__main__":
    main()
