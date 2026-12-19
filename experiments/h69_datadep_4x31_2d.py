"""Experiment H69: Data-Dependent / Attribute-Driven Irregular Transpositions &
Physical 4x31 Sculpture Bounding-Box 2D Transformations x Polyalphabetic Substitution.

Pure cryptanalysis of Kryptos K4 (no leaked plaintext).

Part A: Data-Dependent / Attribute-Driven Irregular Transpositions
  - Partition K4 into 2 or 3 buckets by letter attribute:
      2-bucket: Vowels (AEIOU / AEIOUY) vs Consonants, Even vs Odd (STD / KRYPTOS),
                First-half vs Second-half (A..M vs N..Z in STD, top/bottom 13 in KRYPTOS),
                KRYPTOS letters vs rest.
      3-bucket: mod-3 (STD / KRYPTOS), thirds (STD / KRYPTOS), KRYPTOS / Vowels / Rest.
  - Rearrange buckets via concat / interleave / reverse (all bucket orders & orientations,
    both forward and inverse permutations).
  - Combine with periodic STD/KRYPTOS x Vig/Beau/Var (p = 1..15, both Sub->BucketTrans
    and BucketTrans->Sub), plus exact p = 1 intermediate-text data-dependent partitioning
    (InvSub(C) -> BucketTrans).

Part B: Physical 4x31 Sculpture Bounding-Box 2D Transformations
  - Embed K4 at its exact physical coordinates on the 4x31 lower panel (Rows 25-28:
    "OBKR" at row 0 cols 27..30, followed by three full 31-char rows).
  - Apply all 124 cyclic shifts (dr in 0..3, dc in 0..30) x all 8 dihedral symmetries (D_4).
  - Read out non-empty cells row-wise, col-wise, boustrophedon, diagonally, and spirally
    (both forward and inverse permutations, deduplicated).
  - Combine with periodic STD/KRYPTOS x Vig/Beau/Var (p = 1..15, both orders) and
    exact optimal-primer Autokey (L = 1..10, PT-Autokey & CT-Autokey, STD/KRYPTOS,
    Vig/Beau/Var, both Sub->Trans and Trans->Sub).
"""

from __future__ import annotations

from collections import Counter
import itertools
import os
import sys
import time
from typing import Any

import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from k4.ciphers import (
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)
from k4.data import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.sculpture_layout import CIPHER_PANEL_ROWS
from k4.stats import chi_squared_english, index_of_coincidence

N_LEN = len(K4_CIPHERTEXT)
assert N_LEN == 97

CRIB_POS_LIST = sorted(CRIB_CHARS.keys())
CRIB_POS_ARR = np.array(CRIB_POS_LIST, dtype=np.int16)
CRIB_STR = "".join(CRIB_CHARS[p] for p in CRIB_POS_LIST)

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}


# ---------------------------------------------------------------------------
# Permutation helpers
# ---------------------------------------------------------------------------

def invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def interleave_buckets(buckets: list[list[int]], weights: tuple[int, ...] | None = None) -> list[int]:
    """Interleave lists of indices according to per-bucket weights (default 1 each)."""
    k = len(buckets)
    if weights is None:
        weights = (1,) * k
    ptrs = [0] * k
    lens = [len(b) for b in buckets]
    out: list[int] = []
    total = sum(lens)
    while len(out) < total:
        progressed = False
        for bi in range(k):
            w = weights[bi]
            for _ in range(w):
                if ptrs[bi] < lens[bi]:
                    out.append(buckets[bi][ptrs[bi]])
                    ptrs[bi] += 1
                    progressed = True
        if not progressed:
            break
    return out


# ---------------------------------------------------------------------------
# Part A: Data-Dependent / Attribute-Driven Irregular Transpositions
# ---------------------------------------------------------------------------

def get_attribute_partitions(text: str) -> list[tuple[str, list[list[int]]]]:
    """Return list of (partition_name, list_of_index_buckets) for `text`."""
    partitions: list[tuple[str, list[list[int]]]] = []

    def make_2(name: str, pred) -> None:
        b0 = [i for i, ch in enumerate(text) if pred(ch)]
        b1 = [i for i, ch in enumerate(text) if not pred(ch)]
        partitions.append((name, [b0, b1]))

    def make_3(name: str, key_fn) -> None:
        bs: list[list[int]] = [[], [], []]
        for i, ch in enumerate(text):
            bs[key_fn(ch)].append(i)
        partitions.append((name, bs))

    # 2-bucket partitions
    make_2("Vowels_AEIOU", lambda c: c in "AEIOU")
    make_2("Vowels_AEIOUY", lambda c: c in "AEIOUY")
    make_2("EvenOdd_STD", lambda c: STD_IDX[c] % 2 == 0)
    make_2("EvenOdd_KRYPTOS", lambda c: KRY_IDX[c] % 2 == 0)
    make_2("Half_STD_AM", lambda c: STD_IDX[c] < 13)
    make_2("Half_KRYPTOS_Top13", lambda c: KRY_IDX[c] < 13)
    make_2("KRYPTOS_Set", lambda c: c in "KRYPTOS")

    # 3-bucket partitions
    make_3("Mod3_STD", lambda c: STD_IDX[c] % 3)
    make_3("Mod3_KRYPTOS", lambda c: KRY_IDX[c] % 3)
    make_3("Thirds_STD", lambda c: 0 if STD_IDX[c] < 9 else (1 if STD_IDX[c] < 18 else 2))
    make_3("Thirds_KRYPTOS", lambda c: 0 if KRY_IDX[c] < 9 else (1 if KRY_IDX[c] < 18 else 2))
    make_3("KRYPTOS_Vowels_Rest", lambda c: 0 if c in "KRYPTOS" else (1 if c in "AEIOU" else 2))

    return partitions


def generate_part_a_perms(text: str = K4_CIPHERTEXT) -> tuple[dict[tuple[int, ...], str], dict[str, int]]:
    """Generate deduplicated 97-char permutations from letter-attribute bucket rearrangements."""
    partitions = get_attribute_partitions(text)
    unique_perms: dict[tuple[int, ...], str] = {}
    raw_count = 0

    def add_perm(p_list: list[int], label: str) -> None:
        nonlocal raw_count
        p = tuple(p_list)
        raw_count += 2
        if p not in unique_perms:
            unique_perms[p] = f"{label}[fwd]"
        inv = invert_perm(p)
        if inv not in unique_perms:
            unique_perms[inv] = f"{label}[inv]"

    for pname, buckets in partitions:
        k = len(buckets)
        for order in itertools.permutations(range(k)):
            for flips in itertools.product((False, True), repeat=k):
                oriented = [
                    list(reversed(buckets[order[i]])) if flips[i] else list(buckets[order[i]])
                    for i in range(k)
                ]
                ord_tag = "".join(f"{order[i]}{'r' if flips[i] else ''}" for i in range(k))

                # 1. Concat
                concat_p = [idx for b in oriented for idx in b]
                add_perm(concat_p, f"{pname}:concat({ord_tag})")

                # 2. Interleave 1:1(:1)
                inter_p = interleave_buckets(oriented)
                add_perm(inter_p, f"{pname}:inter({ord_tag})")
                add_perm(list(reversed(inter_p)), f"{pname}:rev_inter({ord_tag})")

                if k == 2:
                    # Extra asymmetric interleaves for 2 buckets
                    inter21 = interleave_buckets(oriented, (2, 1))
                    add_perm(inter21, f"{pname}:inter21({ord_tag})")
                    inter12 = interleave_buckets(oriented, (1, 2))
                    add_perm(inter12, f"{pname}:inter12({ord_tag})")

    return unique_perms, {"raw_perms": raw_count, "unique_perms": len(unique_perms), "partitions": len(partitions)}


# ---------------------------------------------------------------------------
# Part B: Physical 4x31 Sculpture Bounding-Box 2D Transformations
# ---------------------------------------------------------------------------

def build_4x31_base_grid() -> np.ndarray:
    """Build exact 4x31 sculpture bounding box from k4.sculpture_layout.

    Row 0 (panel row 25): cols 0..26 empty (-1), cols 27..30 = 0..3 ("OBKR")
    Row 1 (panel row 26): cols 0..30 = 4..34
    Row 2 (panel row 27): cols 0..30 = 35..65
    Row 3 (panel row 28): cols 0..30 = 66..96
    """
    panel_k4_rows = CIPHER_PANEL_ROWS[24:28]
    assert [len(r) for r in panel_k4_rows] == [31, 31, 31, 31]
    assert panel_k4_rows[0][26] == "?" and panel_k4_rows[0][27:] == "OBKR"

    grid = np.full((4, 31), -1, dtype=np.int16)
    idx = 0
    for r in range(4):
        c_start = 27 if r == 0 else 0
        for c in range(c_start, 31):
            assert panel_k4_rows[r][c] == K4_CIPHERTEXT[idx]
            grid[r, c] = idx
            idx += 1
    assert idx == N_LEN
    return grid


def readout_coords_for_shape(rows: int, cols: int) -> list[tuple[str, list[tuple[int, int]]]]:
    """Precompute all 2D readout coordinate sequences for an (rows x cols) grid."""
    orders: list[tuple[str, list[tuple[int, int]]]] = []

    # 1. Row-wise
    orders.append(("row", [(r, c) for r in range(rows) for c in range(cols)]))

    # 2. Row boustrophedon (snake)
    orders.append((
        "row_snake",
        [
            (r, c)
            for r in range(rows)
            for c in (range(cols) if r % 2 == 0 else range(cols - 1, -1, -1))
        ],
    ))

    # 3. Col-wise
    orders.append(("col", [(r, c) for c in range(cols) for r in range(rows)]))

    # 4. Col boustrophedon (snake)
    orders.append((
        "col_snake",
        [
            (r, c)
            for c in range(cols)
            for r in (range(rows) if c % 2 == 0 else range(rows - 1, -1, -1))
        ],
    ))

    # 5. Anti-diagonals (r + c = d)
    anti_down: list[tuple[int, int]] = []
    anti_up: list[tuple[int, int]] = []
    anti_snake: list[tuple[int, int]] = []
    for d in range(rows + cols - 1):
        r_lo = max(0, d - (cols - 1))
        r_hi = min(rows - 1, d)
        diag_d = [(r, d - r) for r in range(r_lo, r_hi + 1)]
        diag_u = list(reversed(diag_d))
        anti_down.extend(diag_d)
        anti_up.extend(diag_u)
        anti_snake.extend(diag_d if d % 2 == 0 else diag_u)
    orders.append(("diag_anti_down", anti_down))
    orders.append(("diag_anti_up", anti_up))
    orders.append(("diag_anti_snake", anti_snake))

    # 6. Main diagonals (r - c = d, from -(cols-1) to rows-1)
    main_down: list[tuple[int, int]] = []
    main_snake: list[tuple[int, int]] = []
    for idx_d, d in enumerate(range(-(cols - 1), rows)):
        r_lo = max(0, d)
        r_hi = min(rows - 1, cols - 1 + d)
        diag_d = [(r, r - d) for r in range(r_lo, r_hi + 1)]
        main_down.extend(diag_d)
        main_snake.extend(diag_d if idx_d % 2 == 0 else list(reversed(diag_d)))
    orders.append(("diag_main_down", main_down))
    orders.append(("diag_main_snake", main_snake))

    # 7. Spirals CW & CCW (inward and outward)
    def spiral_coords(cw: bool) -> list[tuple[int, int]]:
        res: list[tuple[int, int]] = []
        top, bottom, left, right = 0, rows - 1, 0, cols - 1
        if cw:
            while top <= bottom and left <= right:
                for c in range(left, right + 1):
                    res.append((top, c))
                top += 1
                for r in range(top, bottom + 1):
                    res.append((r, right))
                right -= 1
                if top <= bottom:
                    for c in range(right, left - 1, -1):
                        res.append((bottom, c))
                    bottom -= 1
                if left <= right:
                    for r in range(bottom, top - 1, -1):
                        res.append((r, left))
                    left += 1
        else:
            while top <= bottom and left <= right:
                for r in range(top, bottom + 1):
                    res.append((r, left))
                left += 1
                for c in range(left, right + 1):
                    res.append((bottom, c))
                bottom -= 1
                if left <= right:
                    for r in range(bottom, top - 1, -1):
                        res.append((r, right))
                    right -= 1
                if top <= bottom:
                    for c in range(right, left - 1, -1):
                        res.append((top, c))
                    top += 1
        return res

    sp_cw = spiral_coords(cw=True)
    sp_ccw = spiral_coords(cw=False)
    orders.append(("spiral_cw_in", sp_cw))
    orders.append(("spiral_ccw_in", sp_ccw))
    orders.append(("spiral_cw_out", list(reversed(sp_cw))))
    orders.append(("spiral_ccw_out", list(reversed(sp_ccw))))

    for name, coords in orders:
        assert len(coords) == rows * cols, f"{name} length mismatch"
    return orders


def generate_part_b_perms() -> tuple[dict[tuple[int, ...], str], dict[str, int]]:
    """Generate deduplicated 97-char permutations from 4x31 shifts x D_4 x readouts."""
    base = build_4x31_base_grid()
    readouts_by_shape = {
        (4, 31): readout_coords_for_shape(4, 31),
        (31, 4): readout_coords_for_shape(31, 4),
    }
    # Pre-convert readout coords to flat index arrays for fast extraction
    flat_readouts: dict[tuple[int, int], list[tuple[str, np.ndarray]]] = {}
    for shape, rlist in readouts_by_shape.items():
        cols = shape[1]
        flat_readouts[shape] = [
            (rname, np.array([r * cols + c for r, c in coords], dtype=np.int32))
            for rname, coords in rlist
        ]

    unique_perms: dict[tuple[int, ...], str] = {}
    raw_count = 0

    for dr in range(4):
        g_r = np.roll(base, dr, axis=0)
        for dc in range(31):
            g_rc = np.roll(g_r, dc, axis=1)
            d4_grids = (
                ("rot0", g_rc),
                ("rot90", np.rot90(g_rc, 1)),
                ("rot180", np.rot90(g_rc, 2)),
                ("rot270", np.rot90(g_rc, 3)),
                ("flipH", np.fliplr(g_rc)),
                ("flipV", np.flipud(g_rc)),
                ("trans", g_rc.T),
                ("antitrans", np.rot90(g_rc, 2).T),
            )
            for sym_name, g_sym in d4_grids:
                shape = g_sym.shape
                flat_g = np.ascontiguousarray(g_sym).ravel()
                for rname, fidx in flat_readouts[shape]:
                    seq = flat_g[fidx]
                    p = tuple(int(x) for x in seq[seq >= 0])
                    raw_count += 2
                    if p not in unique_perms:
                        unique_perms[p] = f"shift({dr},{dc}):{sym_name}:{rname}[fwd]"
                    inv = invert_perm(p)
                    if inv not in unique_perms:
                        unique_perms[inv] = f"shift({dr},{dc}):{sym_name}:{rname}[inv]"

    return unique_perms, {"raw_perms": raw_count, "unique_perms": len(unique_perms)}


# ---------------------------------------------------------------------------
# Decryption & verification helpers
# ---------------------------------------------------------------------------

def autokey_decrypt_general(
    ciphertext: str,
    primer: str,
    alphabet: str,
    cipher_mode: str,
    ct_autokey: bool,
) -> str:
    """Decrypt PT-autokey or CT-autokey under Vig/Beau/Var over `alphabet`."""
    imap = {ch: i for i, ch in enumerate(alphabet)}
    n = len(alphabet)
    k_stream = [imap[c] for c in primer]
    out: list[str] = []
    for i, ch in enumerate(ciphertext):
        c_val = imap[ch]
        k_val = k_stream[i]
        if cipher_mode == "Vig":
            p_val = (c_val - k_val) % n
        elif cipher_mode == "Beau":
            p_val = (k_val - c_val) % n
        elif cipher_mode == "Var":
            p_val = (c_val + k_val) % n
        else:
            raise ValueError(cipher_mode)
        out.append(alphabet[p_val])
        k_stream.append(c_val if ct_autokey else p_val)
    return "".join(out)


def reconstruct_periodic(
    perm: tuple[int, ...],
    alphabet_name: str,
    cipher_mode: str,
    order: str,
    period: int,
) -> dict[str, Any]:
    """Reconstruct optimal periodic key from cribs and decrypt full 97-char plaintext."""
    alphabet = STD_ALPHABET if alphabet_name == "STD" else KRYPTOS_ALPHABET
    imap = {ch: i for i, ch in enumerate(alphabet)}

    votes: list[Counter[int]] = [Counter() for _ in range(period)]
    for pos in CRIB_POS_LIST:
        ct_pos = perm[pos]
        c_val = imap[K4_CIPHERTEXT[ct_pos]]
        p_val = imap[CRIB_CHARS[pos]]
        if cipher_mode == "Vig":
            k_val = (c_val - p_val) % 26
        elif cipher_mode == "Beau":
            k_val = (c_val + p_val) % 26
        else:
            k_val = (p_val - c_val) % 26
        res = (pos % period) if order == "Sub->Trans" else (ct_pos % period)
        votes[res][k_val] += 1

    key_str = "".join(
        alphabet[v.most_common(1)[0][0]] if v else alphabet[0]
        for v in votes
    )
    dec_fn = {
        "Vig": vigenere_decrypt,
        "Beau": beaufort_decrypt,
        "Var": variant_beaufort_decrypt,
    }[cipher_mode]

    if order == "Sub->Trans":
        transposed = "".join(K4_CIPHERTEXT[i] for i in perm)
        pt = dec_fn(transposed, key_str, alphabet)
    else:
        subbed = dec_fn(K4_CIPHERTEXT, key_str, alphabet)
        pt = "".join(subbed[i] for i in perm)

    matched, total = check_cribs(pt)
    return {
        "matched": matched,
        "total": total,
        "key": key_str,
        "plaintext": pt,
        "ioc": index_of_coincidence(pt),
        "chi2": chi_squared_english(pt),
    }


def reconstruct_autokey(
    perm: tuple[int, ...],
    alphabet_name: str,
    cipher_mode: str,
    order: str,
    ak_type: str,
    primer_len: int,
) -> dict[str, Any]:
    """Reconstruct optimal autokey primer of length L from cribs and decrypt."""
    alphabet = STD_ALPHABET if alphabet_name == "STD" else KRYPTOS_ALPHABET
    imap = {ch: i for i, ch in enumerate(alphabet)}
    ct_ak = ak_type == "CT-Autokey"

    if order == "Sub->Trans":
        y_str = "".join(K4_CIPHERTEXT[i] for i in perm)
    else:
        y_str = K4_CIPHERTEXT
    y_vals = [imap[ch] for ch in y_str]

    votes: list[Counter[int]] = [Counter() for _ in range(primer_len)]
    for pos in CRIB_POS_LIST:
        p_val = imap[CRIB_CHARS[pos]]
        t_pos = pos if order == "Sub->Trans" else perm[pos]
        if ct_ak:
            if t_pos < primer_len:
                c_val = y_vals[t_pos]
                if cipher_mode == "Vig":
                    k_val = (c_val - p_val) % 26
                elif cipher_mode == "Beau":
                    k_val = (c_val + p_val) % 26
                else:
                    k_val = (p_val - c_val) % 26
                votes[t_pos][k_val] += 1
        else:
            # Propagate backward from t_pos to r = t_pos % L
            cur = p_val
            t = t_pos
            while t >= 0:
                c_val = y_vals[t]
                if cipher_mode == "Vig":
                    cur = (c_val - cur) % 26
                elif cipher_mode == "Beau":
                    cur = (cur + c_val) % 26
                else:
                    cur = (cur - c_val) % 26
                if t < primer_len:
                    votes[t][cur] += 1
                    break
                t -= primer_len

    primer = "".join(
        alphabet[v.most_common(1)[0][0]] if v else alphabet[0]
        for v in votes
    )

    if order == "Sub->Trans":
        pt = autokey_decrypt_general(y_str, primer, alphabet, cipher_mode, ct_ak)
    else:
        subbed = autokey_decrypt_general(y_str, primer, alphabet, cipher_mode, ct_ak)
        pt = "".join(subbed[i] for i in perm)

    matched, total = check_cribs(pt)
    return {
        "matched": matched,
        "total": total,
        "key": primer,
        "plaintext": pt,
        "ioc": index_of_coincidence(pt),
        "chi2": chi_squared_english(pt),
    }


# ---------------------------------------------------------------------------
# Vectorized evaluators (Periodic + Autokey + Periodic IoC)
# ---------------------------------------------------------------------------

def evaluate_periodic_and_ioc(
    perm_list: list[tuple[int, ...]],
    labels: list[str],
    max_period: int = 15,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Vectorized evaluation of Pure, Periodic (p=1..max_period), and Periodic IoC."""
    m_total = len(perm_list)
    perms_arr = np.array(perm_list, dtype=np.int16)
    perm_crib = perms_arr[:, CRIB_POS_ARR]  # (M, 24)

    alpha_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for aname, astr in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        imap = {ch: i for i, ch in enumerate(astr)}
        ct_arr = np.array([imap[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        cr_arr = np.array([imap[ch] for ch in CRIB_STR], dtype=np.int16)
        alpha_data[aname] = (ct_arr, cr_arr)

    # 1. Pure transposition
    ct_std, cr_std = alpha_data["STD"]
    pure_scores = (ct_std[perm_crib] == cr_std[None, :]).sum(axis=1)
    best_pure_idx = int(np.argmax(pure_scores))
    best_pure_score = int(pure_scores[best_pure_idx])
    best_pure_pt = "".join(K4_CIPHERTEXT[i] for i in perm_list[best_pure_idx])

    # 2. Periodic polyalphabetic (p = 1..max_period)
    best_by_period: dict[int, dict[str, Any]] = {
        p: {"score": -1} for p in range(1, max_period + 1)
    }
    exact_hits: list[dict[str, Any]] = []
    crib_res_o1 = {p: (CRIB_POS_ARR % p).astype(np.int32) for p in range(1, max_period + 1)}

    for aname in ("STD", "KRYPTOS"):
        ct_arr, cr_arr = alpha_data[aname]
        for start in range(0, m_total, chunk_size):
            end = min(start + chunk_size, m_total)
            b = end - start
            pc_chunk = perm_crib[start:end]
            c_vals = ct_arr[pc_chunk]
            row_idx = np.arange(b, dtype=np.int32)[:, None]

            # Note: Var is algebraically equivalent to Vig for unconstrained periodic keys
            # (k_var = -k_vig mod 26). We evaluate Vig & Beau explicitly and count all 3.
            for cmode in ("Vig", "Beau"):
                if cmode == "Vig":
                    k_vals = ((c_vals - cr_arr[None, :]) % 26).astype(np.int32)
                else:
                    k_vals = ((c_vals + cr_arr[None, :]) % 26).astype(np.int32)

                for p in range(1, max_period + 1):
                    stride = p * 26
                    row_base = row_idx * stride

                    # Order 1: Sub -> Trans
                    flat1 = (row_base + crib_res_o1[p][None, :] * 26 + k_vals).ravel()
                    counts1 = np.bincount(flat1, minlength=b * stride).reshape(b, p, 26)
                    scores1 = counts1.max(axis=2).sum(axis=1)
                    mx1_i = int(np.argmax(scores1))
                    mx1_v = int(scores1[mx1_i])
                    if mx1_v > best_by_period[p]["score"]:
                        best_by_period[p] = {
                            "score": mx1_v,
                            "perm_idx": start + mx1_i,
                            "alphabet": aname,
                            "mode": cmode,
                            "order": "Sub->Trans",
                            "period": p,
                        }
                    if mx1_v == 24:
                        for h in np.where(scores1 == 24)[0]:
                            exact_hits.append({
                                "score": 24,
                                "perm_idx": start + int(h),
                                "alphabet": aname,
                                "mode": cmode,
                                "order": "Sub->Trans",
                                "period": p,
                            })

                    # Order 2: Trans -> Sub
                    res2 = (pc_chunk % p).astype(np.int32)
                    flat2 = (row_base + res2 * 26 + k_vals).ravel()
                    counts2 = np.bincount(flat2, minlength=b * stride).reshape(b, p, 26)
                    scores2 = counts2.max(axis=2).sum(axis=1)
                    mx2_i = int(np.argmax(scores2))
                    mx2_v = int(scores2[mx2_i])
                    if mx2_v > best_by_period[p]["score"]:
                        best_by_period[p] = {
                            "score": mx2_v,
                            "perm_idx": start + mx2_i,
                            "alphabet": aname,
                            "mode": cmode,
                            "order": "Trans->Sub",
                            "period": p,
                        }
                    if mx2_v == 24:
                        for h in np.where(scores2 == 24)[0]:
                            exact_hits.append({
                                "score": 24,
                                "perm_idx": start + int(h),
                                "alphabet": aname,
                                "mode": cmode,
                                "order": "Trans->Sub",
                                "period": p,
                            })

    # 3. Periodic IoC spike scan (p = 1..max_period)
    best_ioc = {"ioc": -1.0, "period": 0, "perm_idx": 0}
    pos_arange = np.arange(N_LEN, dtype=np.int32)
    ioc_meta = {}
    for p in range(1, max_period + 1):
        coset_idx = (pos_arange % p).astype(np.int32)
        coset_lens = np.array([(N_LEN - r + p - 1) // p for r in range(p)], dtype=np.float64)
        denom = coset_lens * (coset_lens - 1.0)
        ioc_meta[p] = (coset_idx, denom)

    for start in range(0, m_total, chunk_size):
        end = min(start + chunk_size, m_total)
        b = end - start
        t_chunk = ct_std[perms_arr[start:end]].astype(np.int32)
        row_idx = np.arange(b, dtype=np.int32)[:, None]
        for p in range(1, max_period + 1):
            coset_idx, denom = ioc_meta[p]
            stride = p * 26
            flat = (row_idx * stride + coset_idx[None, :] * 26 + t_chunk).ravel()
            counts = np.bincount(flat, minlength=b * stride).reshape(b, p, 26)
            num = (counts * (counts - 1)).sum(axis=2)
            pioc = (num / denom[None, :]).mean(axis=1)
            lb = int(np.argmax(pioc))
            val = float(pioc[lb])
            if val > best_ioc["ioc"]:
                best_ioc = {"ioc": val, "period": p, "perm_idx": start + lb}

    # Verify best per period
    verified_by_period: dict[int, dict[str, Any]] = {}
    for p, rec in best_by_period.items():
        v = reconstruct_periodic(
            perm_list[rec["perm_idx"]],
            rec["alphabet"],
            rec["mode"],
            rec["order"],
            p,
        )
        assert v["matched"] == rec["score"], f"Periodic verify mismatch p={p}: {v['matched']} vs {rec['score']}"
        verified_by_period[p] = {**rec, **v, "label": labels[rec["perm_idx"]]}

    verified_exact: list[dict[str, Any]] = []
    for rec in exact_hits[:20]:
        v = reconstruct_periodic(
            perm_list[rec["perm_idx"]],
            rec["alphabet"],
            rec["mode"],
            rec["order"],
            rec["period"],
        )
        verified_exact.append({**rec, **v, "label": labels[rec["perm_idx"]]})

    tested_models = m_total * (1 + max_period * 2 * 3 * 2)  # pure + p * alpha * mode * order

    return {
        "unique_perms": m_total,
        "tested_models": tested_models,
        "best_pure": {
            "score": best_pure_score,
            "label": labels[best_pure_idx],
            "ioc": index_of_coincidence(best_pure_pt),
            "plaintext": best_pure_pt,
        },
        "best_by_period": verified_by_period,
        "exact_hits_count": len(exact_hits),
        "exact_hits_sample": verified_exact,
        "best_periodic_ioc": {
            **best_ioc,
            "label": labels[best_ioc["perm_idx"]],
        },
    }


def evaluate_autokey(
    perm_list: list[tuple[int, ...]],
    labels: list[str],
    max_L: int = 10,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Exact optimal-primer Autokey evaluator (L=1..max_L, PT & CT, STD/KRYPTOS, Vig/Beau/Var, both orders)."""
    m_total = len(perm_list)
    perms_arr = np.array(perm_list, dtype=np.int16)  # (M, 97)
    perm_crib = perms_arr[:, CRIB_POS_ARR]  # (M, 24)

    alpha_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for aname, astr in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        imap = {ch: i for i, ch in enumerate(astr)}
        ct_arr = np.array([imap[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        cr_arr = np.array([imap[ch] for ch in CRIB_STR], dtype=np.int16)
        alpha_data[aname] = (ct_arr, cr_arr)

    best_by_L: dict[int, dict[str, Any]] = {L: {"score": -1} for L in range(1, max_L + 1)}
    exact_hits: list[dict[str, Any]] = []

    def update_best(L: int, scores: np.ndarray, start: int, aname: str, cmode: str, order: str, ak_type: str) -> None:
        mx_i = int(np.argmax(scores))
        mx_v = int(scores[mx_i])
        if mx_v > best_by_L[L]["score"]:
            best_by_L[L] = {
                "score": mx_v,
                "perm_idx": start + mx_i,
                "alphabet": aname,
                "mode": cmode,
                "order": order,
                "ak_type": ak_type,
                "L": L,
            }
        if mx_v == 24:
            for h in np.where(scores == 24)[0]:
                exact_hits.append({
                    "score": 24,
                    "perm_idx": start + int(h),
                    "alphabet": aname,
                    "mode": cmode,
                    "order": order,
                    "ak_type": ak_type,
                    "L": L,
                })

    # Precompute chain indices for PT-Autokey Sub->Trans at the 24 crib positions
    # For each L, for each crib pos i (idx c_i in 0..23):
    #   chain is [r, r+L, ..., i], length k+1 where k = i // L
    #   sign_k = (-1)^k
    pt_sub_chains: dict[int, tuple[np.ndarray, list[list[int]], list[list[int]], np.ndarray]] = {}
    for L in range(1, max_L + 1):
        res_arr = (CRIB_POS_ARR % L).astype(np.int32)
        sign_k = np.array([1 if (int(pos) // L) % 2 == 0 else -1 for pos in CRIB_POS_LIST], dtype=np.int32)
        # Build a (24, 97) linear combination matrix? Even faster: sum over chain steps!
        # Since max chain length is 74 (for L=1), matrix multiply (b, 97) @ (97, 24) in int32!
        mat_alt = np.zeros((N_LEN, 24), dtype=np.int32)  # for Vig: (-1)^m at r + m*L
        mat_sum = np.zeros((N_LEN, 24), dtype=np.int32)  # for Beau/Var: +1 at r + m*L
        for c_idx, pos in enumerate(CRIB_POS_LIST):
            r = pos % L
            m = 0
            t = r
            while t <= pos:
                mat_alt[t, c_idx] = 1 if (m % 2 == 0) else -1
                mat_sum[t, c_idx] = 1
                t += L
                m += 1
        pt_sub_chains[L] = (res_arr, mat_alt, mat_sum, sign_k)

    for aname in ("STD", "KRYPTOS"):
        ct_arr, cr_arr = alpha_data[aname]
        ct_i32 = ct_arr.astype(np.int32)
        cr_i32 = cr_arr.astype(np.int32)

        # Precompute Trans->Sub tables (since C = K4_CIPHERTEXT is fixed!)
        # 1. CT-Autokey Trans->Sub: X[j] for j >= L is fixed
        ct_ts_x: dict[tuple[int, str], np.ndarray] = {}
        # 2. PT-Autokey Trans->Sub: cumulative chain sums S_alt[j] and S_sum[j] on C
        pt_ts_tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for L in range(1, max_L + 1):
            # CT-Autokey X[j] for j >= L (j < L marked -1)
            x_vig = np.full(N_LEN, -1, dtype=np.int16)
            x_beau = np.full(N_LEN, -1, dtype=np.int16)
            x_var = np.full(N_LEN, -1, dtype=np.int16)
            x_vig[L:] = (ct_arr[L:] - ct_arr[:-L]) % 26
            x_beau[L:] = (ct_arr[:-L] - ct_arr[L:]) % 26
            x_var[L:] = (ct_arr[L:] + ct_arr[:-L]) % 26
            ct_ts_x[(L, "Vig")] = x_vig
            ct_ts_x[(L, "Beau")] = x_beau
            ct_ts_x[(L, "Var")] = x_var

            # PT-Autokey cumulative sums on fixed C
            s_alt = np.zeros(N_LEN, dtype=np.int32)
            s_sum = np.zeros(N_LEN, dtype=np.int32)
            s_sign = np.zeros(N_LEN, dtype=np.int32)
            for j in range(N_LEN):
                r = j % L
                k = j // L
                s_sign[j] = 1 if (k % 2 == 0) else -1
                acc_alt = 0
                acc_sum = 0
                m = 0
                t = r
                while t <= j:
                    v = int(ct_i32[t])
                    acc_alt += v if (m % 2 == 0) else -v
                    acc_sum += v
                    t += L
                    m += 1
                s_alt[j] = acc_alt % 26
                s_sum[j] = acc_sum % 26
            pt_ts_tables[L] = (s_alt, s_sum, s_sign)

        for start in range(0, m_total, chunk_size):
            end = min(start + chunk_size, m_total)
            b = end - start
            p_chunk = perms_arr[start:end]          # (b, 97)
            pc_chunk = perm_crib[start:end]         # (b, 24)
            y_chunk = ct_i32[p_chunk]               # (b, 97)
            row_idx = np.arange(b, dtype=np.int32)[:, None]

            for L in range(1, max_L + 1):
                # --- A. CT-Autokey, Sub->Trans ---
                # All crib positions >= 21 > L, so K[pos] = Y[pos - L] is fully known!
                y_c = y_chunk[:, CRIB_POS_ARR]          # (b, 24)
                y_prev = y_chunk[:, CRIB_POS_ARR - L]   # (b, 24)

                sc_vig = (((y_c - y_prev) % 26) == cr_i32[None, :]).sum(axis=1)
                update_best(L, sc_vig, start, aname, "Vig", "Sub->Trans", "CT-Autokey")

                sc_beau = (((y_prev - y_c) % 26) == cr_i32[None, :]).sum(axis=1)
                update_best(L, sc_beau, start, aname, "Beau", "Sub->Trans", "CT-Autokey")

                sc_var = (((y_c + y_prev) % 26) == cr_i32[None, :]).sum(axis=1)
                update_best(L, sc_var, start, aname, "Var", "Sub->Trans", "CT-Autokey")

                # --- B. CT-Autokey, Trans->Sub ---
                # Positions with perm[pos] < L can always be matched via primer[perm[pos]]
                free_cnt = (pc_chunk < L).sum(axis=1)
                for cmode in ("Vig", "Beau", "Var"):
                    x_arr = ct_ts_x[(L, cmode)]
                    sc = (x_arr[pc_chunk] == cr_arr[None, :]).sum(axis=1) + free_cnt
                    update_best(L, sc, start, aname, cmode, "Trans->Sub", "CT-Autokey")

                # --- C. PT-Autokey, Sub->Trans ---
                res_o1, mat_alt, mat_sum, sign_k = pt_sub_chains[L]
                stride = L * 26
                row_base = row_idx * stride
                res_o1_26 = res_o1[None, :] * 26

                # Vig: primer[r] = (S_alt - sign_k * P) % 26
                s_alt_b = y_chunk @ mat_alt  # (b, 24)
                k_vig = (s_alt_b - (sign_k * cr_i32)[None, :]) % 26
                flat = (row_base + res_o1_26 + k_vig).ravel()
                sc = np.bincount(flat, minlength=b * stride).reshape(b, L, 26).max(axis=2).sum(axis=1)
                update_best(L, sc, start, aname, "Vig", "Sub->Trans", "PT-Autokey")

                # Beau: primer[r] = (S_sum + P) % 26
                # Var:  primer[r] = (-S_sum + P) % 26
                s_sum_b = y_chunk @ mat_sum  # (b, 24)
                k_beau = (s_sum_b + cr_i32[None, :]) % 26
                flat = (row_base + res_o1_26 + k_beau).ravel()
                sc = np.bincount(flat, minlength=b * stride).reshape(b, L, 26).max(axis=2).sum(axis=1)
                update_best(L, sc, start, aname, "Beau", "Sub->Trans", "PT-Autokey")

                k_var = (cr_i32[None, :] - s_sum_b) % 26
                flat = (row_base + res_o1_26 + k_var).ravel()
                sc = np.bincount(flat, minlength=b * stride).reshape(b, L, 26).max(axis=2).sum(axis=1)
                update_best(L, sc, start, aname, "Var", "Sub->Trans", "PT-Autokey")

                # --- D. PT-Autokey, Trans->Sub ---
                s_alt_c, s_sum_c, s_sign_c = pt_ts_tables[L]
                res_o2_26 = (pc_chunk % L).astype(np.int32) * 26

                k_vig2 = (s_alt_c[pc_chunk] - s_sign_c[pc_chunk] * cr_i32[None, :]) % 26
                flat = (row_base + res_o2_26 + k_vig2).ravel()
                sc = np.bincount(flat, minlength=b * stride).reshape(b, L, 26).max(axis=2).sum(axis=1)
                update_best(L, sc, start, aname, "Vig", "Trans->Sub", "PT-Autokey")

                k_beau2 = (s_sum_c[pc_chunk] + cr_i32[None, :]) % 26
                flat = (row_base + res_o2_26 + k_beau2).ravel()
                sc = np.bincount(flat, minlength=b * stride).reshape(b, L, 26).max(axis=2).sum(axis=1)
                update_best(L, sc, start, aname, "Beau", "Trans->Sub", "PT-Autokey")

                k_var2 = (cr_i32[None, :] - s_sum_c[pc_chunk]) % 26
                flat = (row_base + res_o2_26 + k_var2).ravel()
                sc = np.bincount(flat, minlength=b * stride).reshape(b, L, 26).max(axis=2).sum(axis=1)
                update_best(L, sc, start, aname, "Var", "Trans->Sub", "PT-Autokey")

    verified_by_L: dict[int, dict[str, Any]] = {}
    for L, rec in best_by_L.items():
        v = reconstruct_autokey(
            perm_list[rec["perm_idx"]],
            rec["alphabet"],
            rec["mode"],
            rec["order"],
            rec["ak_type"],
            L,
        )
        assert v["matched"] == rec["score"], (
            f"Autokey verify mismatch L={L} {rec}: {v['matched']} vs {rec['score']}"
        )
        verified_by_L[L] = {**rec, **v, "label": labels[rec["perm_idx"]]}

    verified_exact: list[dict[str, Any]] = []
    for rec in exact_hits[:20]:
        v = reconstruct_autokey(
            perm_list[rec["perm_idx"]],
            rec["alphabet"],
            rec["mode"],
            rec["order"],
            rec["ak_type"],
            rec["L"],
        )
        verified_exact.append({**rec, **v, "label": labels[rec["perm_idx"]]})

    tested_models = m_total * max_L * 2 * 2 * 3 * 2  # L * (PT/CT) * alpha * mode * order
    return {
        "tested_models": tested_models,
        "best_by_L": verified_by_L,
        "exact_hits_count": len(exact_hits),
        "exact_hits_sample": verified_exact,
    }


# ---------------------------------------------------------------------------
# Bonus Part A: Exact p=1 intermediate-text data-dependent partitioning
# ---------------------------------------------------------------------------

def evaluate_part_a_p1_intermediate() -> dict[str, Any]:
    """Apply monoalphabetic InvSub(C) first, then partition InvSub(C) by its own letter attributes."""
    best = {"score": -1, "label": "", "plaintext": "", "ioc": 0.0, "chi2": 9999.0}
    tested = 0

    for aname, astr in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        for cmode, dec_fn in (("Vig", vigenere_decrypt), ("Beau", beaufort_decrypt)):
            for kch in astr:
                inter = dec_fn(K4_CIPHERTEXT, kch, astr)
                pdict, _ = generate_part_a_perms(inter)
                tested += len(pdict)
                # Fast numpy check for all perms of `inter`
                inter_arr = np.frombuffer(inter.encode("ascii"), dtype=np.uint8)
                crib_bytes = np.frombuffer(CRIB_STR.encode("ascii"), dtype=np.uint8)
                plist = list(pdict.keys())
                parr = np.array(plist, dtype=np.int16)[:, CRIB_POS_ARR]
                scores = (inter_arr[parr] == crib_bytes[None, :]).sum(axis=1)
                mx_i = int(np.argmax(scores))
                mx_v = int(scores[mx_i])
                if mx_v > best["score"]:
                    p_best = plist[mx_i]
                    pt = "".join(inter[i] for i in p_best)
                    matched, _ = check_cribs(pt)
                    assert matched == mx_v
                    best = {
                        "score": mx_v,
                        "label": f"{aname}:{cmode}(k={kch})->{pdict[p_best]}",
                        "plaintext": pt,
                        "ioc": index_of_coincidence(pt),
                        "chi2": chi_squared_english(pt),
                    }

    return {"tested_models": tested, "best": best}


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    """Verify vectorized Periodic and Autokey evaluators against exact decryption."""
    rng = np.random.default_rng(69)
    sample_perms = [tuple(int(x) for x in rng.permutation(N_LEN)) for _ in range(8)]
    sample_labels = [f"rand_{i}" for i in range(len(sample_perms))]

    res_p = evaluate_periodic_and_ioc(sample_perms, sample_labels, max_period=5)
    assert res_p["unique_perms"] == 8

    res_ak = evaluate_autokey(sample_perms, sample_labels, max_L=5)
    assert len(res_ak["best_by_L"]) == 5

    # Also verify autokey_decrypt_general matches k4.ciphers.autokey_vigenere_decrypt
    for ct_ak in (False, True):
        a = autokey_vigenere_decrypt(K4_CIPHERTEXT, "KRYPTOS", KRYPTOS_ALPHABET, ciphertext_autokey=ct_ak)
        b = autokey_decrypt_general(K4_CIPHERTEXT, "KRYPTOS", KRYPTOS_ALPHABET, "Vig", ct_ak)
        assert a == b, "Autokey decrypt mismatch with k4.ciphers"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H69: Data-Dependent Bucket Transpositions & 4x31 Sculpture 2D")
    print("=" * 78)

    run_self_tests()
    print("[OK] Vectorized Periodic & Autokey self-tests passed.")

    # --- PART A ---
    t_a0 = time.perf_counter()
    perms_a, stats_a = generate_part_a_perms(K4_CIPHERTEXT)
    plist_a = list(perms_a.keys())
    labels_a = [perms_a[p] for p in plist_a]
    res_a = evaluate_periodic_and_ioc(plist_a, labels_a, max_period=15)
    res_a_p1 = evaluate_part_a_p1_intermediate()
    t_a = time.perf_counter() - t_a0

    print(f"\n--- Part A: Data-Dependent / Attribute-Driven Irregular Transpositions ({t_a:.2f}s) ---")
    print(f"Partitions: {stats_a['partitions']}, Raw perms: {stats_a['raw_perms']:,}, Unique perms: {stats_a['unique_perms']:,}")
    print(f"Tested models (C-attr periodic): {res_a['tested_models']:,} | Bonus p=1 InvSub(C)-attr: {res_a_p1['tested_models']:,}")
    print(f"Pure best: {res_a['best_pure']['score']}/24 | IoC={res_a['best_pure']['ioc']:.4f} | {res_a['best_pure']['label']}")
    print(f"Bonus p=1 InvSub(C)->Bucket best: {res_a_p1['best']['score']}/24 | IoC={res_a_p1['best']['ioc']:.4f} | {res_a_p1['best']['label']}")
    print(
        f"Best Periodic IoC: {res_a['best_periodic_ioc']['ioc']:.4f} "
        f"(p={res_a['best_periodic_ioc']['period']}, {res_a['best_periodic_ioc']['label']})"
    )
    print("Best crib match by period p=1..15 (Part A):")
    for p in range(1, 16):
        r = res_a["best_by_period"][p]
        print(
            f"  p={p:2d}: {r['matched']:2d}/24 | IoC={r['ioc']:.4f} | chi2={r['chi2']:6.1f} | "
            f"{r['alphabet']}/{r['mode']}/{r['order']} key={r['key']} | {r['label']}"
        )
    print(f"Exact 24/24 hits (Part A): {res_a['exact_hits_count']}")

    # --- PART B ---
    t_b0 = time.perf_counter()
    perms_b, stats_b = generate_part_b_perms()
    plist_b = list(perms_b.keys())
    labels_b = [perms_b[p] for p in plist_b]
    res_b_per = evaluate_periodic_and_ioc(plist_b, labels_b, max_period=15)
    t_b_per = time.perf_counter() - t_b0

    t_b_ak0 = time.perf_counter()
    res_b_ak = evaluate_autokey(plist_b, labels_b, max_L=10)
    t_b_ak = time.perf_counter() - t_b_ak0

    print(f"\n--- Part B: Physical 4x31 Sculpture Bounding-Box 2D ({t_b_per + t_b_ak:.2f}s) ---")
    print(f"Raw perms: {stats_b['raw_perms']:,}, Unique perms: {stats_b['unique_perms']:,}")
    print(
        f"Tested models: Periodic={res_b_per['tested_models']:,} ({t_b_per:.2f}s) + "
        f"Autokey={res_b_ak['tested_models']:,} ({t_b_ak:.2f}s)"
    )
    print(f"Pure best: {res_b_per['best_pure']['score']}/24 | IoC={res_b_per['best_pure']['ioc']:.4f} | {res_b_per['best_pure']['label']}")
    print(
        f"Best Periodic IoC: {res_b_per['best_periodic_ioc']['ioc']:.4f} "
        f"(p={res_b_per['best_periodic_ioc']['period']}, {res_b_per['best_periodic_ioc']['label']})"
    )
    print("Best crib match by period p=1..15 (Part B Periodic):")
    for p in range(1, 16):
        r = res_b_per["best_by_period"][p]
        print(
            f"  p={p:2d}: {r['matched']:2d}/24 | IoC={r['ioc']:.4f} | chi2={r['chi2']:6.1f} | "
            f"{r['alphabet']}/{r['mode']}/{r['order']} key={r['key']} | {r['label']}"
        )
    print(f"Exact 24/24 hits (Part B Periodic): {res_b_per['exact_hits_count']}")

    print("Best crib match by primer length L=1..10 (Part B Autokey):")
    for L in range(1, 11):
        r = res_b_ak["best_by_L"][L]
        print(
            f"  L={L:2d}: {r['matched']:2d}/24 | IoC={r['ioc']:.4f} | chi2={r['chi2']:6.1f} | "
            f"{r['ak_type']}/{r['alphabet']}/{r['mode']}/{r['order']} primer={r['key']} | {r['label']}"
        )
    print(f"Exact 24/24 hits (Part B Autokey): {res_b_ak['exact_hits_count']}")

    # --- OVERALL SUMMARY ---
    total_tested = (
        res_a["tested_models"]
        + res_a_p1["tested_models"]
        + res_b_per["tested_models"]
        + res_b_ak["tested_models"]
    )
    all_candidates = (
        [res_a["best_by_period"][p] for p in range(1, 16)]
        + [res_b_per["best_by_period"][p] for p in range(1, 16)]
        + [res_b_ak["best_by_L"][L] for L in range(1, 11)]
    )
    # Overall highest crib_best
    best_overall = max(all_candidates, key=lambda r: (r["matched"], r["ioc"]))
    # Also highest crib_best for p <= 10 / L <= 10 (meaningful constrained regime)
    constrained = (
        [res_a["best_by_period"][p] for p in range(1, 11)]
        + [res_b_per["best_by_period"][p] for p in range(1, 11)]
        + [res_b_ak["best_by_L"][L] for L in range(1, 11)]
    )
    best_constrained = max(constrained, key=lambda r: (r["matched"], r["ioc"]))
    best_ioc_overall = max(
        res_a["best_periodic_ioc"]["ioc"],
        res_b_per["best_periodic_ioc"]["ioc"],
    )

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print("H69 SUMMARY")
    print("=" * 78)
    print(f"Total elapsed: {elapsed:.2f}s")
    print(f"Total tested:  {total_tested:,}")
    print(
        f"Overall crib_best: {best_overall['matched']}/24 "
        f"(IoC={best_overall['ioc']:.4f}, chi2={best_overall['chi2']:.1f}, {best_overall['label']})"
    )
    print(
        f"Constrained (p<=10 / L<=10) crib_best: {best_constrained['matched']}/24 "
        f"(IoC={best_constrained['ioc']:.4f}, chi2={best_constrained['chi2']:.1f}, {best_constrained['label']})"
    )
    print(f"Best periodic IoC: {best_ioc_overall:.4f}")
    print(f"Best overall PT: {best_overall['plaintext']}")


if __name__ == "__main__":
    main()
