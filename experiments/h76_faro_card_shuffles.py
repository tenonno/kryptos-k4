"""Experiment H76: Non-Rectangular Paper/Card Shuffle Transpositions for Kryptos K4.

Comprehensive suite of non-rectangular permutations operating natively on prime
length N = 97 with ZERO padding:
  1. Faro Riffle Shuffles:
     - 2-way out-shuffle & in-shuffle (splits 49+48 and 48+49), iterated 1..48 (+ inv)
     - k-way perfect riffle shuffles (k = 3, 4, 5, 6, 7):
       * all k! pile orders for k = 3, 4, 5 (6 + 24 + 120 = 150 orders)
       * identity, reverse, cyclic & reversed-cyclic orders for k = 6, 7
       * front-heavy and back-heavy splits, iterated 1..48 (+ inv)
  2. Mongean Shuffle (top-then-bottom & bottom-then-top), iterated 1..48 (+ inv)
  3. Milk / Klondike Shuffle (4 variants: pair order x stack order), iterated 1..48 (+ inv)
  4. Overhand Chunk-Shuffles (chunk = 2..16, 3 variants), iterated 1..48 (+ inv)
  5. Josephus Deal-Out Permutations (step = 2..96, start = 0..96, fwd + inv)

Every unique 97-char permutation is tested against:
  - Pure transposition (0-sub)
  - Periodic Polyalphabetic (p = 1..15, STD/KRYPTOS x Vig/Beau/Var, Sub->Shuffle & Shuffle->Sub)
  - Plaintext Autokey (L = 1..10, STD/KRYPTOS x Vig/Beau/Var, Sub->Shuffle & Shuffle->Sub)
  - Ciphertext Autokey (L = 1..10, STD/KRYPTOS x Vig/Beau/Var, Sub->Shuffle & Shuffle->Sub)

Pure cryptanalysis only.
"""

from __future__ import annotations

from collections import Counter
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

CT_STD = np.array([STD_IDX[c] for c in K4_CIPHERTEXT], dtype=np.int32)
CT_KRY = np.array([KRY_IDX[c] for c in K4_CIPHERTEXT], dtype=np.int32)
PT_CRIB_STD = np.array([STD_IDX[c] for c in CRIB_PT_CHARS], dtype=np.int32)
PT_CRIB_KRY = np.array([KRY_IDX[c] for c in CRIB_PT_CHARS], dtype=np.int32)

ALPHABETS: dict[str, tuple[str, np.ndarray, np.ndarray]] = {
    "STD": (STD_ALPHABET, CT_STD, PT_CRIB_STD),
    "KRY": (KRYPTOS_ALPHABET, CT_KRY, PT_CRIB_KRY),
}


# ---------------------------------------------------------------------------
# Permutation primitives (pull convention: out[i] = inp[perm[i]])
# ---------------------------------------------------------------------------

def apply_perm_str(text: str, perm: tuple[int, ...] | np.ndarray) -> str:
    """Apply pull permutation `perm` to `text`: out[i] = text[perm[i]]."""
    return "".join(text[int(i)] for i in perm)


def invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    """Return inverse permutation `inv` such that inv[perm[i]] = i."""
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def compose_perm(p1: tuple[int, ...], p2: tuple[int, ...]) -> tuple[int, ...]:
    """Return pull permutation equivalent to applying p1 first, then p2."""
    return tuple(p1[i] for i in p2)


def iterate_perm(base: tuple[int, ...], max_iter: int = 48) -> list[tuple[int, tuple[int, ...]]]:
    """Return [(t, base^t) for t in 1..max_iter], stopping early if identity is reached."""
    ident = tuple(range(len(base)))
    out: list[tuple[int, tuple[int, ...]]] = []
    cur = base
    for t in range(1, max_iter + 1):
        out.append((t, cur))
        if cur == ident:
            break
        cur = compose_perm(cur, base)
    return out


# ---------------------------------------------------------------------------
# Non-rectangular card / paper shuffle generators on N = 97
# ---------------------------------------------------------------------------

def faro_2way(n: int, top_size: int, in_shuffle: bool) -> tuple[int, ...]:
    """2-way Faro riffle shuffle with split (top_size, n - top_size).

    out-shuffle: A[0], B[0], A[1], B[1], ...
    in-shuffle:  B[0], A[0], B[1], A[1], ...
    Remaining card from the larger half is appended at the end.
    """
    a = list(range(0, top_size))
    b = list(range(top_size, n))
    piles = [b, a] if in_shuffle else [a, b]
    out: list[int] = []
    max_len = max(len(a), len(b))
    for i in range(max_len):
        for pile in piles:
            if i < len(pile):
                out.append(pile[i])
    return tuple(out)


def faro_kway(
    n: int,
    k: int,
    pile_order: tuple[int, ...],
    back_heavy: bool = False,
) -> tuple[int, ...]:
    """k-way perfect riffle shuffle on n cards with specified pile interleave order."""
    q, r = divmod(n, k)
    if not back_heavy:
        sizes = [q + 1 if i < r else q for i in range(k)]
    else:
        sizes = [q if i < k - r else q + 1 for i in range(k)]
    piles: list[list[int]] = []
    pos = 0
    for sz in sizes:
        piles.append(list(range(pos, pos + sz)))
        pos += sz
    ordered_piles = [piles[idx] for idx in pile_order]
    out: list[int] = []
    max_len = max(sizes)
    for i in range(max_len):
        for pile in ordered_piles:
            if i < len(pile):
                out.append(pile[i])
    return tuple(out)


def mongean_shuffle(n: int, bottom_first: bool = False) -> tuple[int, ...]:
    """Mongean shuffle: start with card 0, alternate placing on top (left) and bottom (right)."""
    # Use two lists for O(n) construction
    left: list[int] = []
    right: list[int] = [0]
    for i in range(1, n):
        place_bottom = (i % 2 == 1) if bottom_first else (i % 2 == 0)
        if place_bottom:
            right.append(i)
        else:
            left.append(i)
    left.reverse()
    return tuple(left + right)


def milk_klondike_shuffle(
    n: int,
    bottom_first_in_pair: bool = False,
    prepend_pairs: bool = False,
) -> tuple[int, ...]:
    """Milk / Klondike shuffle: peel (top, bottom) pairs from deck into new pile."""
    lo, hi = 0, n - 1
    chunks: list[list[int]] = []
    while lo < hi:
        pair = [hi, lo] if bottom_first_in_pair else [lo, hi]
        chunks.append(pair)
        lo += 1
        hi -= 1
    if lo == hi:
        chunks.append([lo])
    if prepend_pairs:
        chunks.reverse()
    out: list[int] = []
    for ch in chunks:
        out.extend(ch)
    return tuple(out)


def overhand_chunk_shuffle(n: int, chunk: int, variant: int = 0) -> tuple[int, ...]:
    """Overhand chunk-shuffle with fixed chunk size.

    variant 0: slice chunks from top (0:c, c:2c, ..., rem), reverse chunk order.
    variant 1: slice remainder first (0:rem, rem:rem+c, ...), reverse chunk order.
    variant 2: slice chunks from top, alternate placing chunks on top/bottom (milk-overhand).
    """
    chunks: list[list[int]] = []
    if variant == 1:
        rem = n % chunk
        pos = 0
        if rem > 0:
            chunks.append(list(range(0, rem)))
            pos = rem
        while pos < n:
            chunks.append(list(range(pos, min(pos + chunk, n))))
            pos += chunk
    else:
        for pos in range(0, n, chunk):
            chunks.append(list(range(pos, min(pos + chunk, n))))

    if variant in (0, 1):
        chunks.reverse()
        out: list[int] = []
        for ch in chunks:
            out.extend(ch)
        return tuple(out)
    else:
        left: list[list[int]] = []
        right: list[list[int]] = [chunks[0]]
        for idx, ch in enumerate(chunks[1:], start=1):
            if idx % 2 == 1:
                left.append(ch)
            else:
                right.append(ch)
        left.reverse()
        out = []
        for ch in left + right:
            out.extend(ch)
        return tuple(out)


def josephus_base(n: int, step: int) -> tuple[int, ...]:
    """Josephus deal-out permutation starting at index 0 with given step (>= 2)."""
    alive = list(range(n))
    out: list[int] = []
    idx = 0
    while alive:
        idx = (idx + step - 1) % len(alive)
        out.append(alive.pop(idx))
    return tuple(out)


def josephus_perm(n: int, step: int, start: int) -> tuple[int, ...]:
    """Josephus deal-out permutation starting at `start` (0..n-1) with given step."""
    base = josephus_base(n, step)
    if start == 0:
        return base
    return tuple((x + start) % n for x in base)


# ---------------------------------------------------------------------------
# Generate & deduplicate all H76 permutations
# ---------------------------------------------------------------------------

def generate_all_permutations(max_iter: int = 48) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Build and deduplicate all H76 permutations.

    Returns:
        perms_arr: uint8 array of shape (M, 97)
        labels: list of length M describing the first source of each unique perm
        family_counts: dict mapping family name -> count of unique perms contributed
    """
    seen: dict[tuple[int, ...], str] = {}
    family_counts: dict[str, int] = Counter()

    def register(perm: tuple[int, ...], label: str, family: str) -> None:
        if perm not in seen:
            seen[perm] = label
            family_counts[family] += 1
        inv = invert_perm(perm)
        if inv not in seen:
            seen[inv] = f"inv({label})"
            family_counts[family] += 1

    # 1a. 2-way Faro Riffle Shuffles (49+48 and 48+49, out & in) x 1..48
    for top_sz in (49, 48):
        for in_shuf in (False, True):
            tag = f"faro2_{top_sz}_{'in' if in_shuf else 'out'}"
            base = faro_2way(N, top_sz, in_shuf)
            for t, p in iterate_perm(base, max_iter):
                register(p, f"{tag}^{t}", "faro_2way")

    # 1b. k-way Faro Riffle Shuffles (k = 3, 4, 5: all k! orders; k = 6, 7: cyclic/rev)
    for k in (3, 4, 5):
        orders = list(permutations(range(k)))
        for back_heavy in (False, True):
            bh_tag = "B" if back_heavy else "F"
            for order in orders:
                ord_s = "".join(str(x) for x in order)
                base = faro_kway(N, k, order, back_heavy=back_heavy)
                for t, p in iterate_perm(base, max_iter):
                    register(p, f"faro{k}_{bh_tag}_{ord_s}^{t}", f"faro_{k}way")

    for k in (6, 7):
        orders_k = [tuple((s + i) % k for i in range(k)) for s in range(k)]
        orders_k += [tuple((s - i) % k for i in range(k)) for s in range(k)]
        for back_heavy in (False, True):
            bh_tag = "B" if back_heavy else "F"
            for order in orders_k:
                ord_s = "".join(str(x) for x in order)
                base = faro_kway(N, k, order, back_heavy=back_heavy)
                for t, p in iterate_perm(base, max_iter):
                    register(p, f"faro{k}_{bh_tag}_{ord_s}^{t}", f"faro_{k}way")

    # 2. Mongean Shuffle (2 variants) x 1..48
    for bottom_first in (False, True):
        tag = f"mongean_{'in' if bottom_first else 'out'}"
        base = mongean_shuffle(N, bottom_first=bottom_first)
        for t, p in iterate_perm(base, max_iter):
            register(p, f"{tag}^{t}", "mongean")

    # 3. Milk / Klondike Shuffle (4 variants) x 1..48
    for bf in (False, True):
        for pp in (False, True):
            tag = f"milk_{'bt' if bf else 'tb'}_{'pre' if pp else 'app'}"
            base = milk_klondike_shuffle(N, bottom_first_in_pair=bf, prepend_pairs=pp)
            for t, p in iterate_perm(base, max_iter):
                register(p, f"{tag}^{t}", "milk_klondike")

    # 4. Overhand Chunk-Shuffles (chunk = 2..16, 3 variants) x 1..48
    for chunk in range(2, 17):
        for var in (0, 1, 2):
            tag = f"overhand_c{chunk}_v{var}"
            base = overhand_chunk_shuffle(N, chunk, variant=var)
            for t, p in iterate_perm(base, max_iter):
                register(p, f"{tag}^{t}", "overhand")

    # 5. Josephus Deal-Out Permutations (step = 2..96, start = 0..96)
    for step in range(2, N):
        base = josephus_base(N, step)
        for start in range(N):
            p = base if start == 0 else tuple((x + start) % N for x in base)
            register(p, f"josephus_s{step}_st{start}", "josephus")

    perm_list = list(seen.keys())
    labels = [seen[p] for p in perm_list]
    perms_arr = np.array(perm_list, dtype=np.uint8)
    return perms_arr, labels, dict(family_counts)


# ---------------------------------------------------------------------------
# Fast vectorized crib scoring engines
# ---------------------------------------------------------------------------

def _precompute_fixed_residues(max_p: int) -> dict[int, list[np.ndarray]]:
    """For each period p, group indices 0..23 by CRIB_POS[k] % p."""
    groups: dict[int, list[np.ndarray]] = {}
    for p in range(1, max_p + 1):
        res_map: dict[int, list[int]] = {}
        for k, pos in enumerate(CRIB_POS):
            res_map.setdefault(int(pos) % p, []).append(k)
        groups[p] = [np.array(idxs, dtype=np.int32) for idxs in res_map.values()]
    return groups


FIXED_RESIDUES = _precompute_fixed_residues(15)


def score_fixed_residues(K: np.ndarray, p: int) -> np.ndarray:
    """Exact max crib matches for key-requirement array K of shape (B, 24)
    grouped by fixed plaintext residue CRIB_POS % p.
    """
    B = K.shape[0]
    total = np.zeros(B, dtype=np.int16)
    for idxs in FIXED_RESIDUES[p]:
        sz = len(idxs)
        if sz == 1:
            total += 1
        elif sz == 2:
            total += 1 + (K[:, idxs[0]] == K[:, idxs[1]])
        elif sz == 3:
            a, b, c = K[:, idxs[0]], K[:, idxs[1]], K[:, idxs[2]]
            ab = a == b
            ac = a == c
            bc = b == c
            total += 1 + (ab | ac | bc).astype(np.int16) + (ab & bc).astype(np.int16)
        else:
            # General exact max frequency via pairwise equality matrix
            sub = K[:, idxs]  # (B, sz)
            eq = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
            total += eq.max(axis=1).astype(np.int16)
    return total


def score_dynamic_residues(K: np.ndarray, R: np.ndarray, p: int) -> np.ndarray:
    """Exact max crib matches for K (B, 24) in 0..25 grouped by R (B, 24) in 0..p-1."""
    B = K.shape[0]
    stride = p * 26
    row_offsets = (np.arange(B, dtype=np.int32) * stride)[:, None]
    flat_idx = (row_offsets + R.astype(np.int32) * 26 + K.astype(np.int32)).ravel()
    counts = np.bincount(flat_idx, minlength=B * stride).reshape(B, p, 26)
    return counts.max(axis=2).sum(axis=1).astype(np.int16)


def _precompute_pt_autokey_matrices(max_L: int = 10) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Precompute linear sum matrices for Plaintext Autokey (Sub->Shuffle).

    For each L in 1..max_L:
      W_alt[L]: (97, 24) int32 matrix giving alt_sum_vig[j] = sum_{t=0}^k (-1)^{k-t} M[r + t*L]
      W_cum[L]: (97, 24) int32 matrix giving cum_sum[j]     = sum_{t=0}^k M[r + t*L]
      sign_vig[L]: (24,) int32 array giving (-1)^{k+1} where k = j // L
    """
    W_alt: dict[int, np.ndarray] = {}
    W_cum: dict[int, np.ndarray] = {}
    sign_vig: dict[int, np.ndarray] = {}
    for L in range(1, max_L + 1):
        wa = np.zeros((N, 24), dtype=np.int32)
        wc = np.zeros((N, 24), dtype=np.int32)
        sv = np.zeros(24, dtype=np.int32)
        for col, pos in enumerate(CRIB_POS):
            j = int(pos)
            r = j % L
            k = j // L
            sv[col] = -1 if (k % 2 == 0) else 1  # (-1)^(k+1)
            for t in range(k + 1):
                idx = r + t * L
                wc[idx, col] = 1
                wa[idx, col] = 1 if ((k - t) % 2 == 0) else -1
        W_alt[L] = wa
        W_cum[L] = wc
        sign_vig[L] = sv
    return W_alt, W_cum, sign_vig


W_ALT, W_CUM, SIGN_VIG = _precompute_pt_autokey_matrices(10)


def _precompute_ct_fixed_autokey_arrays(ct_arr: np.ndarray, max_L: int = 10) -> dict[int, dict[str, np.ndarray]]:
    """Precompute Shuffle->Sub autokey arrays for a fixed ciphertext array `ct_arr`."""
    res: dict[int, dict[str, np.ndarray]] = {}
    for L in range(1, max_L + 1):
        # Plaintext autokey on fixed CT:
        # U[r + k*L] = alt_sum(CT) + (-1)^(k+1) * primer[r]   (vig)
        # U[r + k*L] = primer[r] - cum_sum(CT)                (beau)
        # U[r + k*L] = primer[r] + cum_sum(CT)                (var)
        alt_ct = np.zeros(N, dtype=np.int32)
        cum_ct = np.zeros(N, dtype=np.int32)
        sign_ct = np.zeros(N, dtype=np.int32)
        for j in range(N):
            k = j // L
            sign_ct[j] = -1 if (k % 2 == 0) else 1
            if j < L:
                alt_ct[j] = ct_arr[j]
                cum_ct[j] = ct_arr[j]
            else:
                alt_ct[j] = (ct_arr[j] - alt_ct[j - L]) % 26
                cum_ct[j] = (ct_arr[j] + cum_ct[j - L]) % 26

        # Ciphertext autokey on fixed CT (valid for i >= L):
        ct_ak_vig = np.full(N, -1, dtype=np.int32)
        ct_ak_beau = np.full(N, -1, dtype=np.int32)
        ct_ak_var = np.full(N, -1, dtype=np.int32)
        ct_ak_vig[L:] = (ct_arr[L:] - ct_arr[:-L]) % 26
        ct_ak_beau[L:] = (ct_arr[:-L] - ct_arr[L:]) % 26
        ct_ak_var[L:] = (ct_arr[L:] + ct_arr[:-L]) % 26

        res[L] = {
            "alt_ct": alt_ct,
            "cum_ct": cum_ct,
            "sign_ct": sign_ct,
            "ct_ak_vig": ct_ak_vig,
            "ct_ak_beau": ct_ak_beau,
            "ct_ak_var": ct_ak_var,
        }
    return res


# ---------------------------------------------------------------------------
# Full plaintext reconstruction (independent verification via k4.check_cribs)
# ---------------------------------------------------------------------------

def reconstruct_periodic(
    ct_text: str,
    perm: np.ndarray,
    alpha_name: str,
    mode: str,
    p: int,
    order: str,
) -> tuple[str, str, int, float]:
    """Reconstruct optimal periodic key & full 97-char plaintext, returning (pt, key, crib_hits, ioc)."""
    alpha, _, _ = ALPHABETS[alpha_name]
    idx_map = {ch: i for i, ch in enumerate(alpha)}
    ct_nums = [idx_map[c] for c in ct_text]

    # Collect required key votes per residue 0..p-1
    votes: list[list[int]] = [[] for _ in range(p)]
    for pos, ch in CRIB_CHARS.items():
        m_val = ct_nums[int(perm[pos])]
        p_val = idx_map[ch]
        if mode == "vig":
            kv = (m_val - p_val) % 26
        elif mode == "beau":
            kv = (m_val + p_val) % 26
        elif mode == "var":
            kv = (p_val - m_val) % 26
        else:
            raise ValueError(mode)
        r = (pos % p) if order == "Sub->Shuf" else (int(perm[pos]) % p)
        votes[r].append(kv)

    key_vals = [Counter(v).most_common(1)[0][0] if v else 0 for v in votes]
    key_str = "".join(alpha[v] for v in key_vals)

    pt_chars: list[str] = []
    for j in range(N):
        c_val = ct_nums[int(perm[j])]
        r = (j % p) if order == "Sub->Shuf" else (int(perm[j]) % p)
        kv = key_vals[r]
        if mode == "vig":
            pv = (c_val - kv) % 26
        elif mode == "beau":
            pv = (kv - c_val) % 26
        else:
            pv = (c_val + kv) % 26
        pt_chars.append(alpha[pv])
    pt = "".join(pt_chars)
    hits, _ = check_cribs(pt)
    return pt, key_str, hits, index_of_coincidence(pt)


def reconstruct_autokey(
    ct_text: str,
    perm: np.ndarray,
    alpha_name: str,
    mode: str,
    L: int,
    order: str,
    ct_autokey: bool,
) -> tuple[str, str, int, float]:
    """Reconstruct optimal autokey primer & full 97-char plaintext, returning (pt, primer, crib_hits, ioc)."""
    alpha, _, _ = ALPHABETS[alpha_name]
    idx_map = {ch: i for i, ch in enumerate(alpha)}
    ct_nums = [idx_map[c] for c in ct_text]

    if order == "Sub->Shuf":
        # First unshuffle CT -> M
        m_nums = [ct_nums[int(perm[j])] for j in range(N)]
        if ct_autokey:
            # Primer only affects j < L; fill primer with 0 ('A'/'K')
            primer_vals = [0] * L
            pt_nums = [0] * N
            for j in range(N):
                kv = primer_vals[j] if j < L else m_nums[j - L]
                if mode == "vig":
                    pt_nums[j] = (m_nums[j] - kv) % 26
                elif mode == "beau":
                    pt_nums[j] = (kv - m_nums[j]) % 26
                else:
                    pt_nums[j] = (m_nums[j] + kv) % 26
        else:
            # Plaintext autokey: vote for primer[r]
            votes: list[list[int]] = [[] for _ in range(L)]
            alt_m = [0] * N
            cum_m = [0] * N
            for j in range(N):
                if j < L:
                    alt_m[j] = m_nums[j]
                    cum_m[j] = m_nums[j]
                else:
                    alt_m[j] = (m_nums[j] - alt_m[j - L]) % 26
                    cum_m[j] = (m_nums[j] + cum_m[j - L]) % 26
            for pos, ch in CRIB_CHARS.items():
                p_val = idx_map[ch]
                r = pos % L
                k = pos // L
                if mode == "vig":
                    sgn = -1 if (k % 2 == 0) else 1
                    pr = (sgn * (p_val - alt_m[pos])) % 26
                elif mode == "beau":
                    pr = (p_val + cum_m[pos]) % 26
                else:
                    pr = (p_val - cum_m[pos]) % 26
                votes[r].append(pr)
            primer_vals = [Counter(v).most_common(1)[0][0] if v else 0 for v in votes]
            pt_nums = [0] * N
            for j in range(N):
                kv = primer_vals[j] if j < L else pt_nums[j - L]
                if mode == "vig":
                    pt_nums[j] = (m_nums[j] - kv) % 26
                elif mode == "beau":
                    pt_nums[j] = (kv - m_nums[j]) % 26
                else:
                    pt_nums[j] = (m_nums[j] + kv) % 26
        pt = "".join(alpha[v] for v in pt_nums)
        primer_str = "".join(alpha[v] for v in primer_vals)
        hits, _ = check_cribs(pt)
        return pt, primer_str, hits, index_of_coincidence(pt)

    else:
        # Shuffle->Sub: decrypt CT with autokey -> U, then PT[j] = U[perm[j]]
        if ct_autokey:
            primer_vals = [0] * L
            # Choose primer[i] for any crib mapped to i < L
            for pos, ch in CRIB_CHARS.items():
                i = int(perm[pos])
                if i < L:
                    p_val = idx_map[ch]
                    c_val = ct_nums[i]
                    if mode == "vig":
                        primer_vals[i] = (c_val - p_val) % 26
                    elif mode == "beau":
                        primer_vals[i] = (c_val + p_val) % 26
                    else:
                        primer_vals[i] = (p_val - c_val) % 26
            u_nums = [0] * N
            for i in range(N):
                kv = primer_vals[i] if i < L else ct_nums[i - L]
                if mode == "vig":
                    u_nums[i] = (ct_nums[i] - kv) % 26
                elif mode == "beau":
                    u_nums[i] = (kv - ct_nums[i]) % 26
                else:
                    u_nums[i] = (ct_nums[i] + kv) % 26
        else:
            votes = [[] for _ in range(L)]
            alt_c = [0] * N
            cum_c = [0] * N
            for i in range(N):
                if i < L:
                    alt_c[i] = ct_nums[i]
                    cum_c[i] = ct_nums[i]
                else:
                    alt_c[i] = (ct_nums[i] - alt_c[i - L]) % 26
                    cum_c[i] = (ct_nums[i] + cum_c[i - L]) % 26
            for pos, ch in CRIB_CHARS.items():
                i = int(perm[pos])
                p_val = idx_map[ch]
                r = i % L
                k = i // L
                if mode == "vig":
                    sgn = -1 if (k % 2 == 0) else 1
                    pr = (sgn * (p_val - alt_c[i])) % 26
                elif mode == "beau":
                    pr = (p_val + cum_c[i]) % 26
                else:
                    pr = (p_val - cum_c[i]) % 26
                votes[r].append(pr)
            primer_vals = [Counter(v).most_common(1)[0][0] if v else 0 for v in votes]
            u_nums = [0] * N
            for i in range(N):
                kv = primer_vals[i] if i < L else u_nums[i - L]
                if mode == "vig":
                    u_nums[i] = (ct_nums[i] - kv) % 26
                elif mode == "beau":
                    u_nums[i] = (kv - ct_nums[i]) % 26
                else:
                    u_nums[i] = (ct_nums[i] + kv) % 26

        pt = "".join(alpha[u_nums[int(perm[j])]] for j in range(N))
        primer_str = "".join(alpha[v] for v in primer_vals)
        hits, _ = check_cribs(pt)
        return pt, primer_str, hits, index_of_coincidence(pt)


# ---------------------------------------------------------------------------
# Roundtrip self-tests (shuffle bijections + planted-crib cryptanalysis)
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    """Verify permutation roundtrips and exact planted-crib recovery for all cipher modes."""
    ident = tuple(range(N))
    sample = K4_CIPHERTEXT

    # 1. Permutation validity & roundtrip tests
    test_perms = [
        ("faro2_49_out", faro_2way(N, 49, False)),
        ("faro2_49_in", faro_2way(N, 49, True)),
        ("faro2_48_out", faro_2way(N, 48, False)),
        ("faro2_48_in", faro_2way(N, 48, True)),
        ("faro3_F_201", faro_kway(N, 3, (2, 0, 1), False)),
        ("faro5_B_43210", faro_kway(N, 5, (4, 3, 2, 1, 0), True)),
        ("faro7_F_rot", faro_kway(N, 7, (3, 4, 5, 6, 0, 1, 2), False)),
        ("mongean_out", mongean_shuffle(N, False)),
        ("mongean_in", mongean_shuffle(N, True)),
        ("milk_tb_app", milk_klondike_shuffle(N, False, False)),
        ("milk_bt_pre", milk_klondike_shuffle(N, True, True)),
        ("overhand_c7_v0", overhand_chunk_shuffle(N, 7, 0)),
        ("overhand_c7_v1", overhand_chunk_shuffle(N, 7, 1)),
        ("overhand_c7_v2", overhand_chunk_shuffle(N, 7, 2)),
        ("josephus_s7_st13", josephus_perm(N, 7, 13)),
    ]
    for name, p in test_perms:
        assert len(p) == N and sorted(p) == list(range(N)), f"Invalid perm: {name}"
        inv = invert_perm(p)
        assert compose_perm(p, inv) == ident, f"p*inv != id for {name}"
        assert compose_perm(inv, p) == ident, f"inv*p != id for {name}"
        rt = apply_perm_str(apply_perm_str(sample, p), inv)
        assert rt == sample, f"String roundtrip failed for {name}"

    # Verify known Faro-2 out-shuffle (49+48) on prime N=97:
    # push map is x -> 2x mod 97, so card 0 stays at 0, card 48 lands at 96, order = ord_97(2) = 48
    f2_out = faro_2way(N, 49, False)
    assert f2_out[0] == 0 and f2_out[96] == 48
    iters = iterate_perm(f2_out, 48)
    assert len(iters) == 48 and iters[-1][1] == ident, f"Expected order 48, got {len(iters)}"

    # Verify Mongean out puts card 0 in the middle (index 48)
    m_out = mongean_shuffle(N, False)
    assert m_out[48] == 0

    # 2. Planted-crib cryptanalytic roundtrip tests
    rng = np.random.default_rng(42)
    synth_list = [STD_ALPHABET[int(x)] for x in rng.integers(0, 26, size=N)]
    for pos, ch in CRIB_CHARS.items():
        synth_list[pos] = ch
    synth_pt = "".join(synth_list)
    assert check_cribs(synth_pt) == (24, 24)

    enc_perm = faro_kway(N, 5, (3, 1, 4, 0, 2), False)
    dec_perm = invert_perm(enc_perm)
    dec_arr = np.array([dec_perm], dtype=np.uint8)

    # 2a. Pure transposition
    ct_pure = apply_perm_str(synth_pt, enc_perm)
    ct_pure_std = np.array([STD_IDX[c] for c in ct_pure], dtype=np.int32)
    assert int((ct_pure_std[dec_arr[:, CRIB_POS]] == PT_CRIB_STD[None, :]).sum()) == 24

    def _enc_char(pv: int, kv: int, mode: str) -> int:
        if mode == "vig":
            return (pv + kv) % 26
        if mode == "beau":
            return (kv - pv) % 26
        return (pv - kv) % 26  # var: P = C + K => C = P - K

    # 2b. Periodic Sub->Shuf and Shuf->Sub
    for alpha_name in ("STD", "KRY"):
        alpha, _, pt_crib_arr = ALPHABETS[alpha_name]
        amap = {c: i for i, c in enumerate(alpha)}
        pt_nums = [amap[c] for c in synth_pt]
        key_nums = [amap[c] for c in "PALIMPS"]  # period 7
        p = len(key_nums)

        for mode in ("vig", "beau", "var"):
            # Sub -> Shuf
            mid = [alpha[_enc_char(pt_nums[j], key_nums[j % p], mode)] for j in range(N)]
            ct_ss = apply_perm_str("".join(mid), enc_perm)
            ct_ss_arr = np.array([amap[c] for c in ct_ss], dtype=np.int32)
            m_crib = ct_ss_arr[dec_arr[:, CRIB_POS]]
            if mode == "vig":
                k_req = (m_crib - pt_crib_arr[None, :]) % 26
            elif mode == "beau":
                k_req = (m_crib + pt_crib_arr[None, :]) % 26
            else:
                k_req = (pt_crib_arr[None, :] - m_crib) % 26
            assert int(score_fixed_residues(k_req, p)[0]) == 24
            pt_rec, _, hits, _ = reconstruct_periodic(ct_ss, dec_arr[0], alpha_name, mode, p, "Sub->Shuf")
            assert hits == 24 and pt_rec == synth_pt

            # Shuf -> Sub
            u_str = apply_perm_str(synth_pt, enc_perm)
            u_nums = [amap[c] for c in u_str]
            ct_sh = "".join(alpha[_enc_char(u_nums[i], key_nums[i % p], mode)] for i in range(N))
            ct_sh_arr = np.array([amap[c] for c in ct_sh], dtype=np.int32)
            m_crib = ct_sh_arr[dec_arr[:, CRIB_POS]]
            if mode == "vig":
                k_req = (m_crib - pt_crib_arr[None, :]) % 26
            elif mode == "beau":
                k_req = (m_crib + pt_crib_arr[None, :]) % 26
            else:
                k_req = (pt_crib_arr[None, :] - m_crib) % 26
            R = dec_arr[:, CRIB_POS].astype(np.int32) % p
            assert int(score_dynamic_residues(k_req, R, p)[0]) == 24
            pt_rec, _, hits, _ = reconstruct_periodic(ct_sh, dec_arr[0], alpha_name, mode, p, "Shuf->Sub")
            assert hits == 24 and pt_rec == synth_pt

    # 2c. Plaintext & Ciphertext Autokey (Sub->Shuf and Shuf->Sub)
    for alpha_name in ("STD", "KRY"):
        alpha, _, pt_crib_arr = ALPHABETS[alpha_name]
        amap = {c: i for i, c in enumerate(alpha)}
        pt_nums = [amap[c] for c in synth_pt]
        primer_nums = [amap[c] for c in "CLOCK"]  # L = 5
        L = len(primer_nums)

        for mode in ("vig", "beau", "var"):
            for ct_ak in (False, True):
                # Sub -> Shuf
                c_mid = [0] * N
                for j in range(N):
                    kv = primer_nums[j] if j < L else (c_mid[j - L] if ct_ak else pt_nums[j - L])
                    c_mid[j] = _enc_char(pt_nums[j], kv, mode)
                ct_ss = apply_perm_str("".join(alpha[v] for v in c_mid), enc_perm)
                ct_ss_arr = np.array([amap[c] for c in ct_ss], dtype=np.int32)
                m_full = ct_ss_arr[dec_arr]  # (1, 97)
                if ct_ak:
                    m_j = m_full[:, CRIB_POS]
                    m_jl = m_full[:, CRIB_POS - L]
                    if mode == "vig":
                        p_pred = (m_j - m_jl) % 26
                    elif mode == "beau":
                        p_pred = (m_jl - m_j) % 26
                    else:
                        p_pred = (m_j + m_jl) % 26
                    sc = int((p_pred == pt_crib_arr[None, :]).sum())
                else:
                    if mode == "vig":
                        s_alt = (m_full @ W_ALT[L]) % 26
                        pr = (SIGN_VIG[L][None, :] * (pt_crib_arr[None, :] - s_alt)) % 26
                    elif mode == "beau":
                        s_cum = (m_full @ W_CUM[L]) % 26
                        pr = (pt_crib_arr[None, :] + s_cum) % 26
                    else:
                        s_cum = (m_full @ W_CUM[L]) % 26
                        pr = (pt_crib_arr[None, :] - s_cum) % 26
                    sc = int(score_fixed_residues(pr, L)[0])
                assert sc == 24, f"Sub->Shuf autokey failed: {alpha_name} {mode} ct_ak={ct_ak} got {sc}"
                pt_rec, _, hits, _ = reconstruct_autokey(ct_ss, dec_arr[0], alpha_name, mode, L, "Sub->Shuf", ct_ak)
                assert hits == 24

                # Shuf -> Sub
                u_str = apply_perm_str(synth_pt, enc_perm)
                u_nums = [amap[c] for c in u_str]
                c_out = [0] * N
                for i in range(N):
                    kv = primer_nums[i] if i < L else (c_out[i - L] if ct_ak else u_nums[i - L])
                    c_out[i] = _enc_char(u_nums[i], kv, mode)
                ct_sh = "".join(alpha[v] for v in c_out)
                ct_sh_arr = np.array([amap[c] for c in ct_sh], dtype=np.int32)
                ak_tables = _precompute_ct_fixed_autokey_arrays(ct_sh_arr, L)[L]
                idx_crib = dec_arr[:, CRIB_POS].astype(np.int32)
                if ct_ak:
                    u_tab = ak_tables[f"ct_ak_{mode}"]
                    u_pred = u_tab[idx_crib]
                    sc = int(((idx_crib < L) | (u_pred == pt_crib_arr[None, :])).sum())
                else:
                    if mode == "vig":
                        pr = (ak_tables["sign_ct"][idx_crib] * (pt_crib_arr[None, :] - ak_tables["alt_ct"][idx_crib])) % 26
                    elif mode == "beau":
                        pr = (pt_crib_arr[None, :] + ak_tables["cum_ct"][idx_crib]) % 26
                    else:
                        pr = (pt_crib_arr[None, :] - ak_tables["cum_ct"][idx_crib]) % 26
                    sc = int(score_dynamic_residues(pr, idx_crib % L, L)[0])
                assert sc == 24, f"Shuf->Sub autokey failed: {alpha_name} {mode} ct_ak={ct_ak} got {sc}"
                pt_rec, _, hits, _ = reconstruct_autokey(ct_sh, dec_arr[0], alpha_name, mode, L, "Shuf->Sub", ct_ak)
                assert hits == 24

    print("[SELF-TEST] All permutation roundtrips & planted-crib cryptanalysis tests PASSED.")


# ---------------------------------------------------------------------------
# Main H76 sweep
# ---------------------------------------------------------------------------

def run_h76() -> None:
    t0 = time.perf_counter()
    run_self_tests()
    t_self = time.perf_counter() - t0

    t_gen0 = time.perf_counter()
    perms, labels, fam_counts = generate_all_permutations(max_iter=48)
    M = perms.shape[0]
    t_gen = time.perf_counter() - t_gen0
    print(f"[GEN] Generated {M:,} unique 97-char permutations in {t_gen:.2f}s (self-tests: {t_self:.2f}s)")
    for fam, cnt in sorted(fam_counts.items()):
        print(f"      - {fam:16s}: {cnt:,}")

    # Track best hits per category
    # Each entry: (score, perm_idx, details_dict)
    best: dict[str, tuple[int, int, dict]] = {}
    tested_counts: dict[str, int] = Counter()

    def update_best(cat: str, scores: np.ndarray, batch_start: int, info: dict) -> None:
        mx = int(scores.max())
        prev = best.get(cat)
        if prev is None or mx > prev[0]:
            loc = int(np.argmax(scores))
            best[cat] = (mx, batch_start + loc, dict(info))

    # 1. Pure transposition (0-sub)
    ct_at_cribs_all = CT_STD[perms[:, CRIB_POS]]
    pure_scores = (ct_at_cribs_all == PT_CRIB_STD[None, :]).sum(axis=1)
    update_best("pure_trans", pure_scores, 0, {"kind": "pure"})
    tested_counts["pure_trans"] += M

    # Precompute Shuffle->Sub autokey tables on K4_CIPHERTEXT
    ak_fixed = {
        alpha_name: _precompute_ct_fixed_autokey_arrays(ct_arr, max_L=10)
        for alpha_name, (_, ct_arr, _) in ALPHABETS.items()
    }

    # Batch processing over all M permutations
    BATCH = 4096
    t_scan0 = time.perf_counter()

    for b0 in range(0, M, BATCH):
        b1 = min(b0 + BATCH, M)
        P = perms[b0:b1]  # (B, 97) uint8
        P_crib = P[:, CRIB_POS].astype(np.int32)  # (B, 24)
        B = P.shape[0]

        # Precompute P_crib % p for p = 1..15 once per batch
        R_dyn = {p: P_crib % p for p in range(1, 16)}

        for alpha_name, (_, ct_arr, pt_crib_arr) in ALPHABETS.items():
            M_full = ct_arr[P]  # (B, 97) int32
            M_crib = M_full[:, CRIB_POS]  # (B, 24) int32

            # --- A. Periodic Polyalphabetic (p = 1..15, Vig/Beau/Var, Sub->Shuf & Shuf->Sub) ---
            # Note: Var key = (-Vig key) mod 26, so exact crib score for Var == Vig.
            K_vig = (M_crib - pt_crib_arr[None, :]) % 26
            K_beau = (M_crib + pt_crib_arr[None, :]) % 26

            for p in range(1, 16):
                cat_p = "periodic_p1_10" if p <= 10 else "periodic_p11_15"
                # Sub -> Shuf
                sc_vig = score_fixed_residues(K_vig, p)
                update_best(cat_p, sc_vig, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "vig", "p": p, "order": "Sub->Shuf"})
                sc_beau = score_fixed_residues(K_beau, p)
                update_best(cat_p, sc_beau, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "beau", "p": p, "order": "Sub->Shuf"})

                # Shuf -> Sub
                Rp = R_dyn[p]
                sc_vig_s = score_dynamic_residues(K_vig, Rp, p)
                update_best(cat_p, sc_vig_s, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "vig", "p": p, "order": "Shuf->Sub"})
                sc_beau_s = score_dynamic_residues(K_beau, Rp, p)
                update_best(cat_p, sc_beau_s, b0, {"kind": "periodic", "alpha": alpha_name, "mode": "beau", "p": p, "order": "Shuf->Sub"})

                # Count Vig + Beau + Var x 2 orders = 6 configs per (alpha, p, perm)
                tested_counts[cat_p] += B * 6

            # --- B. Plaintext & Ciphertext Autokey (L = 1..10, Vig/Beau/Var, both orders) ---
            ak_tab_alpha = ak_fixed[alpha_name]
            for L in range(1, 11):
                # B1. Sub -> Shuf Plaintext Autokey
                s_alt = (M_full @ W_ALT[L]) % 26
                s_cum = (M_full @ W_CUM[L]) % 26
                pr_vig = (SIGN_VIG[L][None, :] * (pt_crib_arr[None, :] - s_alt)) % 26
                pr_beau = (pt_crib_arr[None, :] + s_cum) % 26
                pr_var = (pt_crib_arr[None, :] - s_cum) % 26

                for mode, pr in (("vig", pr_vig), ("beau", pr_beau), ("var", pr_var)):
                    sc = score_fixed_residues(pr, L)
                    update_best("pt_autokey", sc, b0, {"kind": "autokey", "ct_ak": False, "alpha": alpha_name, "mode": mode, "L": L, "order": "Sub->Shuf"})

                # B2. Shuf -> Sub Plaintext Autokey
                tab_L = ak_tab_alpha[L]
                RL = R_dyn[L]
                alt_c = tab_L["alt_ct"][P_crib]
                cum_c = tab_L["cum_ct"][P_crib]
                sgn_c = tab_L["sign_ct"][P_crib]
                pr_vig_s = (sgn_c * (pt_crib_arr[None, :] - alt_c)) % 26
                pr_beau_s = (pt_crib_arr[None, :] + cum_c) % 26
                pr_var_s = (pt_crib_arr[None, :] - cum_c) % 26

                for mode, pr in (("vig", pr_vig_s), ("beau", pr_beau_s), ("var", pr_var_s)):
                    sc = score_dynamic_residues(pr, RL, L)
                    update_best("pt_autokey", sc, b0, {"kind": "autokey", "ct_ak": False, "alpha": alpha_name, "mode": mode, "L": L, "order": "Shuf->Sub"})

                tested_counts["pt_autokey"] += B * 6

                # B3. Sub -> Shuf Ciphertext Autokey
                M_jl = M_full[:, CRIB_POS - L]
                for mode, p_pred in (
                    ("vig", (M_crib - M_jl) % 26),
                    ("beau", (M_jl - M_crib) % 26),
                    ("var", (M_crib + M_jl) % 26),
                ):
                    sc = (p_pred == pt_crib_arr[None, :]).sum(axis=1)
                    update_best("ct_autokey", sc, b0, {"kind": "autokey", "ct_ak": True, "alpha": alpha_name, "mode": mode, "L": L, "order": "Sub->Shuf"})

                # B4. Shuf -> Sub Ciphertext Autokey
                free_mask = P_crib < L
                for mode in ("vig", "beau", "var"):
                    u_pred = tab_L[f"ct_ak_{mode}"][P_crib]
                    sc = (free_mask | (u_pred == pt_crib_arr[None, :])).sum(axis=1)
                    update_best("ct_autokey", sc, b0, {"kind": "autokey", "ct_ak": True, "alpha": alpha_name, "mode": mode, "L": L, "order": "Shuf->Sub"})

                tested_counts["ct_autokey"] += B * 6

    t_scan = time.perf_counter() - t_scan0
    t_total = time.perf_counter() - t0
    total_tested = sum(tested_counts.values())

    print(f"\n[SCAN] Completed {total_tested:,} cipher evaluations in {t_scan:.2f}s (total: {t_total:.2f}s)")
    print("=" * 88)
    print("CATEGORY SUMMARY (verified via independent k4.check_cribs & IoC):")
    print("=" * 88)

    overall_best_score = -1
    overall_best_ioc = 0.0
    overall_best_desc = ""

    for cat in ("pure_trans", "periodic_p1_10", "periodic_p11_15", "pt_autokey", "ct_autokey"):
        score, pidx, info = best[cat]
        perm = perms[pidx]
        lbl = labels[pidx]
        if info["kind"] == "pure":
            pt = apply_perm_str(K4_CIPHERTEXT, perm)
            hits, _ = check_cribs(pt)
            ioc = index_of_coincidence(pt)
            key_s = "-"
            desc = f"pure_trans | perm={lbl}"
        elif info["kind"] == "periodic":
            pt, key_s, hits, ioc = reconstruct_periodic(
                K4_CIPHERTEXT, perm, info["alpha"], info["mode"], info["p"], info["order"]
            )
            desc = f"periodic p={info['p']} {info['alpha']} {info['mode']} {info['order']} key={key_s} | perm={lbl}"
        else:
            pt, key_s, hits, ioc = reconstruct_autokey(
                K4_CIPHERTEXT, perm, info["alpha"], info["mode"], info["L"], info["order"], info["ct_ak"]
            )
            ak_kind = "CT-AK" if info["ct_ak"] else "PT-AK"
            desc = f"{ak_kind} L={info['L']} {info['alpha']} {info['mode']} {info['order']} primer={key_s} | perm={lbl}"

        assert hits == score, f"Verification mismatch for {cat}: vectorized={score}, verified={hits}"
        print(f"  {cat:16s} | tested={tested_counts[cat]:11,} | best={hits:2d}/24 | IoC={ioc:.4f} | {desc}")
        print(f"                   | PT: {pt}")

        if hits > overall_best_score or (hits == overall_best_score and ioc > overall_best_ioc):
            overall_best_score = hits
            overall_best_ioc = ioc
            overall_best_desc = desc

    print("=" * 88)
    print(f"OVERALL: unique_perms={M:,} | total_tested={total_tested:,} | crib_best={overall_best_score}/24 | best_IoC={overall_best_ioc:.4f}")
    print(f"BEST HIT: {overall_best_desc}")
    status = "promising" if overall_best_score >= 22 else "ruled_out"
    print(f"RECOMMENDED STATUS: {status}")


if __name__ == "__main__":
    run_h76()
