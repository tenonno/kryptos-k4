"""Experiment H50: Retained-Null Masking Composite.

Tests the hypothesis that 1-4 dummy/null characters are inserted and RETAINED
inside the 97-char K4 ciphertext (yielding a 93-96 char true core), combined
with a transposition (Columnar w=2..7 or K3-style single/double matrix
rotations) and a periodic polyalphabetic substitution (p=1..12, STD/KRYPTOS,
Vigenere/Beaufort/Variant, both Sub->Trans and Trans->Sub orders).

Part A:
  Curated boundary / sculpture row-edge / rare-letter retained-null masks
  (1..4 nulls removed -> length 96, 95, 94, 93) x
  - All 5,912 Columnar Transpositions (w=2..7)
  - K3-style Single & Double Matrix Rotations (highlighting length 96:
    8x12, 6x16, 4x24, 3x32 and length 93: 3x31 with OBKR removed)
  x Periodic Polyalphabetic (p=1..12, STD/KRYPTOS, Vig/Beau/Var, both orders).

Part B:
  Exhaustive interior 1-null removal (all 73 non-crib positions 0..20, 34..62,
  74..96 -> length 96) x K3-style Single & Double Matrix Rotations (8x12, 12x8,
  6x16, 16x6, 4x24, 24x4, 3x32, 32x3) x Periodic Polyalphabetic (p=1..12,
  STD/KRYPTOS, Vig/Beau/Var, both orders).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np

# Ensure repository root is on sys.path when run as a script.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    chi_squared_english,
    index_of_coincidence,
)
from k4.stats import ENGLISH_FREQ

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES: tuple[str, ...] = ("vigenere", "beaufort", "variant")
PERIODS: tuple[int, ...] = tuple(range(1, 13))
ORDERS: tuple[str, ...] = ("sub_then_trans", "trans_then_sub")

CRIB_ITEMS: list[tuple[int, str]] = sorted(CRIB_CHARS.items())
NON_CRIB_POSITIONS: list[int] = [
    i for i in range(len(K4_CIPHERTEXT)) if i not in CRIB_CHARS
]
assert len(NON_CRIB_POSITIONS) == 73


# ---------------------------------------------------------------------------
# Transposition permutation builders
# Convention: perm[i] = j means decrypt maps CT[j] -> PT_pos[i].
# ---------------------------------------------------------------------------


def columnar_decrypt_perm(n: int, col_order: tuple[int, ...]) -> list[int]:
    """Return perm[i] = ct_idx for standard columnar decryption (write rows, read cols)."""
    w = len(col_order)
    base_h, rem = divmod(n, w)
    # Column c has height base_h + (1 if c < rem else 0).
    # In ciphertext, columns appear in the order given by col_order.
    col_start: dict[int, int] = {}
    cursor = 0
    for c in col_order:
        col_start[c] = cursor
        cursor += base_h + (1 if c < rem else 0)

    perm = [0] * n
    for i in range(n):
        r, c = divmod(i, w)
        perm[i] = col_start[c] + r
    return perm


def build_all_columnar_perms(n: int, max_w: int = 7) -> tuple[np.ndarray, list[str]]:
    """Generate all columnar decrypt permutations for w=2..max_w (5,912 perms for max_w=7)."""
    perms: list[list[int]] = []
    labels: list[str] = []
    for w in range(2, max_w + 1):
        for col_order in permutations(range(w)):
            perms.append(columnar_decrypt_perm(n, col_order))
            labels.append(f"col_w{w}_{''.join(str(x) for x in col_order)}")
    return np.array(perms, dtype=np.int16), labels


def matrix_rot_perm(rows: int, cols: int, direction: str) -> list[int]:
    """Return permutation for writing row-by-row into (rows x cols), rotating 90 deg, reading rows."""
    n = rows * cols
    grid = [[r * cols + c for c in range(cols)] for r in range(rows)]
    if direction == "CW":
        rot = [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]
    elif direction == "CCW":
        rot = [[grid[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]
    else:
        raise ValueError(f"Unknown direction: {direction}")
    flat = [cell for row in rot for cell in row]
    assert len(flat) == n
    return flat


def compose_perms(p1: list[int], p2: list[int]) -> list[int]:
    """Apply p1 then p2: out[i] = in[p1[p2[i]]]."""
    return [p1[idx] for idx in p2]


def build_k3_matrix_perms(
    n: int,
    grids: Iterable[tuple[int, int]],
) -> tuple[np.ndarray, list[str]]:
    """Build deduplicated single and double K3-style 90-deg matrix rotation perms."""
    singles: list[tuple[str, list[int]]] = []
    for r, c in grids:
        assert r * c == n, f"Grid {r}x{c} != {n}"
        for d in ("CW", "CCW"):
            singles.append((f"{r}x{c}_{d}", matrix_rot_perm(r, c, d)))

    seen: set[tuple[int, ...]] = set()
    perms: list[list[int]] = []
    labels: list[str] = []

    # Single rotations
    for name, p in singles:
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            perms.append(p)
            labels.append(f"rot1({name})")

    # Double rotations (K3-style)
    for name1, p1 in singles:
        for name2, p2 in singles:
            p12 = compose_perms(p1, p2)
            key = tuple(p12)
            if key not in seen:
                seen.add(key)
                perms.append(p12)
                labels.append(f"rot2({name1}->{name2})")

    return np.array(perms, dtype=np.int16), labels


# ---------------------------------------------------------------------------
# Fast vectorized crib-consistency scorer over all 26^p periodic keys
# ---------------------------------------------------------------------------


def _score_order1_batch(
    k_mat: np.ndarray,
    res_groups_by_p: dict[int, list[list[int]]],
) -> dict[int, np.ndarray]:
    """Compute exact max crib matches (out of 24) for Order 1 (Sub->Trans).

    k_mat: shape (P, 24), values in 0..25.
    For each period p, residue classes depend only on plaintext crib index i % p.
    """
    p_count = k_mat.shape[0]
    out: dict[int, np.ndarray] = {}
    for p, groups in res_groups_by_p.items():
        scores = np.zeros(p_count, dtype=np.int16)
        for grp in groups:
            m = len(grp)
            if m == 0:
                continue
            if m == 1:
                scores += 1
            elif m == 2:
                scores += 1 + (k_mat[:, grp[0]] == k_mat[:, grp[1]])
            elif m == 3:
                a = k_mat[:, grp[0]]
                b = k_mat[:, grp[1]]
                c = k_mat[:, grp[2]]
                ab = a == b
                ac = a == c
                bc = b == c
                scores += 1 + (ab | ac | bc).astype(np.int16) + (ab & ac).astype(np.int16)
            else:
                sub = k_mat[:, grp]  # (P, m)
                eq = sub[:, :, None] == sub[:, None, :]  # (P, m, m)
                scores += eq.sum(axis=2).max(axis=1).astype(np.int16)
        out[p] = scores
    return out


def _score_order2_batch(
    k_mat: np.ndarray,
    j_mat: np.ndarray,
    periods: tuple[int, ...] = PERIODS,
) -> dict[int, np.ndarray]:
    """Compute exact max crib matches (out of 24) for Order 2 (Trans->Sub).

    k_mat: shape (P, 24), values in 0..25.
    j_mat: shape (P, 24), ciphertext indices perm[i] for each crib position i.
    Residue class for crib position i is j_mat[:, i] % p.
    """
    p_count = k_mat.shape[0]
    # Precompute pairwise key equality (P, 24, 24) once across all periods.
    k_eq = k_mat[:, :, None] == k_mat[:, None, :]
    out: dict[int, np.ndarray] = {}
    for p in periods:
        if p == 1:
            out[1] = k_eq.sum(axis=2).max(axis=1).astype(np.int16)
            continue
        r_mat = j_mat % p  # (P, 24)
        same_r = r_mat[:, :, None] == r_mat[:, None, :]
        # Multiplicity of (r_mat[t, i], k_mat[t, i]) in row t
        mult = (k_eq & same_r).sum(axis=2)  # (P, 24)
        scores = np.zeros(p_count, dtype=np.int16)
        for r in range(p):
            scores += np.where(r_mat == r, mult, 0).max(axis=1).astype(np.int16)
        out[p] = scores
    return out


def _make_res_groups(crib_pos: list[int]) -> dict[int, list[list[int]]]:
    res: dict[int, list[list[int]]] = {}
    for p in PERIODS:
        groups: list[list[int]] = [[] for _ in range(p)]
        for local_idx, pos in enumerate(crib_pos):
            groups[pos % p].append(local_idx)
        res[p] = groups
    return res


# ---------------------------------------------------------------------------
# Key recovery and full decryption for top candidates
# ---------------------------------------------------------------------------


def _alpha_maps(alpha: str) -> tuple[dict[str, int], np.ndarray]:
    char_to_idx = {ch: i for i, ch in enumerate(alpha)}
    eng_probs = np.array([ENGLISH_FREQ[ch] / 100.0 for ch in alpha], dtype=np.float64)
    return char_to_idx, eng_probs


def recover_and_decrypt(
    ct_reduced: str,
    perm: np.ndarray,
    crib_pos: list[int],
    crib_chars_str: str,
    alphabet_name: str,
    mode: str,
    order: str,
    period: int,
) -> tuple[str, str, int, float, float]:
    """Reconstruct best periodic key, decrypt full N-char text, compute crib matches & IoC."""
    alpha = ALPHABETS[alphabet_name]
    c2i, eng_probs = _alpha_maps(alpha)
    n = len(ct_reduced)
    ct_idx = np.array([c2i[ch] for ch in ct_reduced], dtype=np.int16)

    # Collect implied key values per residue class from cribs
    residue_votes: list[list[int]] = [[] for _ in range(period)]
    for local_i, pos in enumerate(crib_pos):
        j = int(perm[pos])
        c_val = int(ct_idx[j])
        p_val = c2i[crib_chars_str[local_i]]
        if mode == "vigenere":
            k_val = (c_val - p_val) % 26
        elif mode == "beaufort":
            k_val = (c_val + p_val) % 26
        elif mode == "variant":
            k_val = (p_val - c_val) % 26
        else:
            raise ValueError(mode)
        r = (pos % period) if order == "sub_then_trans" else (j % period)
        residue_votes[r].append(k_val)

    # Choose mode key letter for constrained residues; best English chi2 for unconstrained
    key_vals = [0] * period
    for r in range(period):
        if residue_votes[r]:
            counts = np.bincount(residue_votes[r], minlength=26)
            key_vals[r] = int(np.argmax(counts))
        else:
            # Pick key letter minimizing chi2 on that coset
            if order == "sub_then_trans":
                coset_ct = ct_idx[perm[r::period]]
            else:
                coset_ct = ct_idx[r::period]
            best_k = 0
            best_chi = float("inf")
            m = len(coset_ct)
            if m > 0:
                for k_try in range(26):
                    if mode == "vigenere":
                        pt_try = (coset_ct - k_try) % 26
                    elif mode == "beaufort":
                        pt_try = (k_try - coset_ct) % 26
                    else:
                        pt_try = (coset_ct + k_try) % 26
                    obs = np.bincount(pt_try, minlength=26)
                    exp = m * eng_probs
                    chi = float(np.sum(((obs - exp) ** 2) / exp))
                    if chi < best_chi:
                        best_chi = chi
                        best_k = k_try
            key_vals[r] = best_k

    # Decrypt full N-char text
    pt_idx = np.empty(n, dtype=np.int16)
    key_arr = np.array(key_vals, dtype=np.int16)
    if order == "sub_then_trans":
        c_seq = ct_idx[perm]
        k_seq = key_arr[np.arange(n) % period]
    else:
        c_seq = ct_idx[perm]
        k_seq = key_arr[perm % period]

    if mode == "vigenere":
        pt_idx = (c_seq - k_seq) % 26
    elif mode == "beaufort":
        pt_idx = (k_seq - c_seq) % 26
    else:
        pt_idx = (c_seq + k_seq) % 26

    pt = "".join(alpha[v] for v in pt_idx)
    key_str = "".join(alpha[v] for v in key_vals)
    matches = sum(
        1 for local_i, pos in enumerate(crib_pos) if pt[pos] == crib_chars_str[local_i]
    )
    ioc = index_of_coincidence(pt)
    chi2 = chi_squared_english(pt)
    return pt, key_str, matches, ioc, chi2


# ---------------------------------------------------------------------------
# Candidate tracking & scanning engine
# ---------------------------------------------------------------------------


@dataclass
class Hit:
    section: str
    mask_name: str
    removed: tuple[int, ...]
    crib_align: str
    trans_label: str
    order: str
    alphabet: str
    mode: str
    period: int
    crib_score: int
    ioc: float
    chi2: float
    key: str
    plaintext: str


def remove_nulls(ct: str, removed: tuple[int, ...]) -> tuple[str, list[int], list[int], str]:
    """Remove sorted null indices from ct.

    Returns (reduced_ct, shifted_crib_pos, unshifted_crib_pos, crib_chars_str).
    """
    rem_set = set(removed)
    reduced = "".join(ch for i, ch in enumerate(ct) if i not in rem_set)
    shifted_pos: list[int] = []
    unshifted_pos: list[int] = []
    crib_chars_list: list[str] = []
    for orig_idx, ch in CRIB_ITEMS:
        assert orig_idx not in rem_set, f"Null {orig_idx} overlaps crib!"
        shift = sum(1 for r in removed if r < orig_idx)
        shifted_pos.append(orig_idx - shift)
        unshifted_pos.append(orig_idx)
        crib_chars_list.append(ch)
    return reduced, shifted_pos, unshifted_pos, "".join(crib_chars_list)


def scan_mask_with_perms(
    section: str,
    mask_name: str,
    removed: tuple[int, ...],
    perms: np.ndarray,
    perm_labels: list[str],
    alpha_tables: dict[str, dict[str, int]],
    best_by_bucket: dict[str, Hit],
    exact_hits: list[Hit],
    top_hits: list[Hit],
) -> int:
    """Evaluate all (crib_align, perm, order, alphabet, mode, period) for one null mask.

    Returns total number of tested configurations.
    """
    reduced_ct, shifted_pos, unshifted_pos, crib_str = remove_nulls(K4_CIPHERTEXT, removed)
    p_count = perms.shape[0]

    alignments: list[tuple[str, list[int]]] = [("shifted", shifted_pos)]
    if unshifted_pos != shifted_pos:
        alignments.append(("unshifted", unshifted_pos))

    tested = 0

    for align_name, crib_pos in alignments:
        j_mat = perms[:, crib_pos]  # (P, 24)
        res_groups_by_p = _make_res_groups(crib_pos)

        for alpha_name, c2i in alpha_tables.items():
            ct_idx = np.array([c2i[ch] for ch in reduced_ct], dtype=np.int16)
            pt_crib = np.array([c2i[ch] for ch in crib_str], dtype=np.int16)
            c_vals = ct_idx[j_mat]  # (P, 24)

            # Note: Variant Beaufort ((p - c) % 26) is exact negation mod 26 of
            # Vigenere ((c - p) % 26), so its crib-consistency scores are
            # mathematically identical to Vigenere for every (perm, period, order).
            # We compute Vig and Beau, and account for Var in `tested` and key recovery.
            k_vig = (c_vals - pt_crib) % 26
            k_beau = (c_vals + pt_crib) % 26

            mode_k_pairs = [
                ("vigenere", k_vig, ("vigenere", "variant")),
                ("beaufort", k_beau, ("beaufort",)),
            ]

            for _, k_mat, represented_modes in mode_k_pairs:
                s_ord1 = _score_order1_batch(k_mat, res_groups_by_p)
                s_ord2 = _score_order2_batch(k_mat, j_mat, PERIODS)

                for order_name, score_dict in (
                    ("sub_then_trans", s_ord1),
                    ("trans_then_sub", s_ord2),
                ):
                    for p in PERIODS:
                        scores = score_dict[p]
                        tested += p_count * len(represented_modes)
                        max_score = int(scores.max())

                        # Record any exact 24/24 hit (should always inspect!)
                        if max_score == 24:
                            idxs = np.flatnonzero(scores == 24)
                            for perm_i in idxs[:5]:
                                for real_mode in represented_modes:
                                    pt, key, m_cnt, ioc, chi2 = recover_and_decrypt(
                                        reduced_ct,
                                        perms[perm_i],
                                        crib_pos,
                                        crib_str,
                                        alpha_name,
                                        real_mode,
                                        order_name,
                                        p,
                                    )
                                    hit = Hit(
                                        section=section,
                                        mask_name=mask_name,
                                        removed=removed,
                                        crib_align=align_name,
                                        trans_label=perm_labels[int(perm_i)],
                                        order=order_name,
                                        alphabet=alpha_name,
                                        mode=real_mode,
                                        period=p,
                                        crib_score=m_cnt,
                                        ioc=ioc,
                                        chi2=chi2,
                                        key=key,
                                        plaintext=pt,
                                    )
                                    exact_hits.append(hit)

                        # Update bucket bests (overall, p<=7, p<=9, section)
                        buckets = [f"overall_p{p}", "overall", section]
                        if p <= 7:
                            buckets.append("p_le_7")
                        if p <= 9:
                            buckets.append("p_le_9")

                        needs_record = any(
                            (b not in best_by_bucket) or (max_score > best_by_bucket[b].crib_score)
                            for b in buckets
                        )
                        if needs_record:
                            perm_i = int(np.argmax(scores))
                            # Evaluate represented modes (usually 1 or 2) and pick higher IoC
                            best_local: Hit | None = None
                            for real_mode in represented_modes:
                                pt, key, m_cnt, ioc, chi2 = recover_and_decrypt(
                                    reduced_ct,
                                    perms[perm_i],
                                    crib_pos,
                                    crib_str,
                                    alpha_name,
                                    real_mode,
                                    order_name,
                                    p,
                                )
                                cand = Hit(
                                    section=section,
                                    mask_name=mask_name,
                                    removed=removed,
                                    crib_align=align_name,
                                    trans_label=perm_labels[perm_i],
                                    order=order_name,
                                    alphabet=alpha_name,
                                    mode=real_mode,
                                    period=p,
                                    crib_score=m_cnt,
                                    ioc=ioc,
                                    chi2=chi2,
                                    key=key,
                                    plaintext=pt,
                                )
                                if best_local is None or cand.ioc > best_local.ioc:
                                    best_local = cand
                            assert best_local is not None
                            for b in buckets:
                                if (b not in best_by_bucket) or (
                                    best_local.crib_score > best_by_bucket[b].crib_score
                                    or (
                                        best_local.crib_score == best_by_bucket[b].crib_score
                                        and best_local.ioc > best_by_bucket[b].ioc
                                    )
                                ):
                                    best_by_bucket[b] = best_local
                            if best_local.crib_score >= 19 or (p <= 7 and best_local.crib_score >= 15):
                                top_hits.append(best_local)

    return tested


# ---------------------------------------------------------------------------
# Synthetic self-test (verifies 24/24 recovery on both orders & transpositions)
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    alpha = KRYPTOS_ALPHABET
    c2i = {ch: i for i, ch in enumerate(alpha)}

    # Build a 96-char plaintext with shifted cribs (1 null at index 0 -> cribs at 20..32, 62..72)
    pt_chars = [alpha[int(x)] for x in rng.integers(0, 26, size=96)]
    for orig_idx, ch in CRIB_ITEMS:
        pt_chars[orig_idx - 1] = ch
    pt96 = "".join(pt_chars)

    key = "PALIMPSEST"[:7]  # p=7
    k_vals = [c2i[c] for c in key]

    # Case 1: Sub-then-Trans with K3 double rotation (8x12_CW -> 6x16_CCW) + 1 retained null at 0
    sub1 = "".join(alpha[(c2i[ch] + k_vals[i % 7]) % 26] for i, ch in enumerate(pt96))
    p1 = matrix_rot_perm(8, 12, "CW")
    p2 = matrix_rot_perm(6, 16, "CCW")
    dec_perm = compose_perms(p1, p2)  # dec_perm[i] = j => CT[j] -> PT[i]
    ct96 = [""] * 96
    for i, j in enumerate(dec_perm):
        ct96[j] = sub1[i]
    ct97 = "X" + "".join(ct96)

    # Verify our vectorized scorer recovers 24/24
    reduced, shifted_pos, _, crib_str = remove_nulls(ct97, (0,))
    perm_arr = np.array([dec_perm], dtype=np.int16)
    j_mat = perm_arr[:, shifted_pos]
    ct_idx = np.array([c2i[c] for c in reduced], dtype=np.int16)
    pt_crib = np.array([c2i[c] for c in crib_str], dtype=np.int16)
    k_vig = (ct_idx[j_mat] - pt_crib) % 26
    scores = _score_order1_batch(k_vig, _make_res_groups(shifted_pos))
    assert int(scores[7][0]) == 24, f"Self-test Case 1 failed: {scores[7][0]}"
    pt_rec, key_rec, m_cnt, _, _ = recover_and_decrypt(
        reduced, perm_arr[0], shifted_pos, crib_str, "KRYPTOS", "vigenere", "sub_then_trans", 7
    )
    assert m_cnt == 24 and pt_rec == pt96 and key_rec == key

    # Case 2: Trans-then-Sub with Columnar w=5 + Beaufort + 4 retained nulls at 0..3 (length 93)
    pt93_chars = [alpha[int(x)] for x in rng.integers(0, 26, size=93)]
    for orig_idx, ch in CRIB_ITEMS:
        pt93_chars[orig_idx - 4] = ch
    pt93 = "".join(pt93_chars)
    col_perm = columnar_decrypt_perm(93, (2, 0, 4, 1, 3))
    trans_buf = [""] * 93
    for i, j in enumerate(col_perm):
        trans_buf[j] = pt93[i]
    key2 = "ABSCIS"  # p=6
    k2_vals = [c2i[c] for c in key2]
    # Beaufort encrypt: C = (K - P) mod 26
    ct93 = "".join(alpha[(k2_vals[j % 6] - c2i[ch]) % 26] for j, ch in enumerate(trans_buf))
    ct97_2 = "OBKR" + ct93

    reduced2, shifted_pos2, _, crib_str2 = remove_nulls(ct97_2, (0, 1, 2, 3))
    perm_arr2 = np.array([col_perm], dtype=np.int16)
    j_mat2 = perm_arr2[:, shifted_pos2]
    ct_idx2 = np.array([c2i[c] for c in reduced2], dtype=np.int16)
    pt_crib2 = np.array([c2i[c] for c in crib_str2], dtype=np.int16)
    k_beau2 = (ct_idx2[j_mat2] + pt_crib2) % 26
    scores2 = _score_order2_batch(k_beau2, j_mat2, PERIODS)
    assert int(scores2[6][0]) == 24, f"Self-test Case 2 failed: {scores2[6][0]}"
    pt_rec2, key_rec2, m_cnt2, _, _ = recover_and_decrypt(
        reduced2, perm_arr2[0], shifted_pos2, crib_str2, "KRYPTOS", "beaufort", "trans_then_sub", 6
    )
    assert m_cnt2 == 24 and pt_rec2 == pt93 and key_rec2 == key2


# ---------------------------------------------------------------------------
# Main Experiment H50
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    run_self_test()
    t_self = time.perf_counter() - t0
    print(f"[H50] Self-test PASSED ({t_self:.2f}s)")

    alpha_tables = {
        name: {ch: i for i, ch in enumerate(alpha)}
        for name, alpha in ALPHABETS.items()
    }

    best_by_bucket: dict[str, Hit] = {}
    exact_hits: list[Hit] = []
    top_hits: list[Hit] = []
    total_tested = 0

    # -----------------------------------------------------------------------
    # Part A: Boundary / Row-Edge / Rare-Letter Retained Nulls (1..4 nulls)
    # -----------------------------------------------------------------------
    part_a_masks: dict[int, list[tuple[str, tuple[int, ...]]]] = {
        96: [
            ("len96_start_O[0]", (0,)),
            ("len96_end_R[96]", (96,)),
            ("len96_row25_end_R[3]", (3,)),
            ("len96_row26_start_U[4]", (4,)),
            ("len96_row26_end_O[34]", (34,)),
            ("len96_row27_start_T[35]", (35,)),
            ("len96_rare_N[60]", (60,)),
        ],
        95: [
            ("len95_start_OB[0,1]", (0, 1)),
            ("len95_end_AR[95,96]", (95, 96)),
            ("len95_ends_OR[0,96]", (0, 96)),
            ("len95_seam_OT[34,35]", (34, 35)),
            ("len95_all_X[6,79]", (6, 79)),
            ("len95_row_ends_RR[3,96]", (3, 96)),
            ("len95_noncrib_QQ[38,41]", (38, 41)),
        ],
        94: [
            ("len94_start_OBK[0,1,2]", (0, 1, 2)),
            ("len94_end_CAR[94,95,96]", (94, 95, 96)),
            ("len94_start2_end1[0,1,96]", (0, 1, 96)),
            ("len94_start1_end2[0,95,96]", (0, 95, 96)),
            ("len94_row_ends[3,34,96]", (3, 34, 96)),
            ("len94_all_J[40,51,81]", (40, 51, 81)),
        ],
        93: [
            ("len93_OBKR[0..3]", (0, 1, 2, 3)),
            ("len93_end_KCAR[93..96]", (93, 94, 95, 96)),
            ("len93_ends_2+2[0,1,95,96]", (0, 1, 95, 96)),
            ("len93_row_bounds[0,3,34,96]", (0, 3, 34, 96)),
            ("len93_all_X_noncrib_Q[6,38,41,79]", (6, 38, 41, 79)),
        ],
    }

    k3_grids_by_len: dict[int, list[tuple[int, int]]] = {
        96: [(8, 12), (12, 8), (6, 16), (16, 6), (4, 24), (24, 4), (3, 32), (32, 3)],
        95: [(5, 19), (19, 5)],
        94: [(2, 47), (47, 2)],
        93: [(3, 31), (31, 3)],
    }

    t_a0 = time.perf_counter()
    tested_a_col = 0
    tested_a_k3 = 0

    for n_len in (96, 95, 94, 93):
        col_perms, col_labels = build_all_columnar_perms(n_len, max_w=7)
        k3_perms, k3_labels = build_k3_matrix_perms(n_len, k3_grids_by_len[n_len])
        assert col_perms.shape[0] == 5912

        for mask_name, removed in part_a_masks[n_len]:
            tested_a_col += scan_mask_with_perms(
                section=f"PartA_col_len{n_len}",
                mask_name=mask_name,
                removed=removed,
                perms=col_perms,
                perm_labels=col_labels,
                alpha_tables=alpha_tables,
                best_by_bucket=best_by_bucket,
                exact_hits=exact_hits,
                top_hits=top_hits,
            )
            tested_a_k3 += scan_mask_with_perms(
                section=f"PartA_k3_len{n_len}",
                mask_name=mask_name,
                removed=removed,
                perms=k3_perms,
                perm_labels=k3_labels,
                alpha_tables=alpha_tables,
                best_by_bucket=best_by_bucket,
                exact_hits=exact_hits,
                top_hits=top_hits,
            )

    t_a = time.perf_counter() - t_a0
    total_tested += tested_a_col + tested_a_k3
    print(
        f"[H50] Part A done in {t_a:.2f}s | "
        f"col_tested={tested_a_col:,} | k3_tested={tested_a_k3:,}"
    )

    # -----------------------------------------------------------------------
    # Part B: All 73 non-crib 1-null removals -> 96-char K3 Double Rotations
    # -----------------------------------------------------------------------
    t_b0 = time.perf_counter()
    k3_96_perms, k3_96_labels = build_k3_matrix_perms(96, k3_grids_by_len[96])
    tested_b = 0
    for null_pos in NON_CRIB_POSITIONS:
        mask_name = f"int96_null[{null_pos}:{K4_CIPHERTEXT[null_pos]}]"
        tested_b += scan_mask_with_perms(
            section="PartB_int96_k3",
            mask_name=mask_name,
            removed=(null_pos,),
            perms=k3_96_perms,
            perm_labels=k3_96_labels,
            alpha_tables=alpha_tables,
            best_by_bucket=best_by_bucket,
            exact_hits=exact_hits,
            top_hits=top_hits,
        )

    t_b = time.perf_counter() - t_b0
    total_tested += tested_b
    print(
        f"[H50] Part B done in {t_b:.2f}s | "
        f"k3_96_unique_perms={k3_96_perms.shape[0]} | tested={tested_b:,}"
    )

    # -----------------------------------------------------------------------
    # Summary Report
    # -----------------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"H50 SUMMARY | total_tested={total_tested:,} | elapsed={elapsed:.2f}s")
    print(f"Exact 24/24 crib hits: {len(exact_hits)}")
    print("=" * 78)

    if exact_hits:
        print("\n*** EXACT 24/24 HITS ***")
        for h in sorted(exact_hits, key=lambda x: (-x.ioc, x.period))[:10]:
            print(
                f"  [{h.section}] {h.mask_name} ({h.crib_align}) | {h.trans_label} | "
                f"{h.order} | {h.alphabet}/{h.mode}/p={h.period} | "
                f"crib={h.crib_score}/24 | IoC={h.ioc:.4f} | chi2={h.chi2:.1f} | key={h.key}"
            )
            print(f"    PT: {h.plaintext}")

    print("\n--- Best Crib Score by Period (p = 1..12) ---")
    for p in PERIODS:
        h = best_by_bucket[f"overall_p{p}"]
        print(
            f"  p={p:2d}: crib={h.crib_score:2d}/24 | IoC={h.ioc:.4f} | chi2={h.chi2:5.1f} | "
            f"{h.section} | {h.mask_name} ({h.crib_align}) | {h.trans_label} | "
            f"{h.order} | {h.alphabet}/{h.mode} | key={h.key}"
        )

    print("\n--- Best Crib Score by Section ---")
    for sec in (
        "PartA_col_len96",
        "PartA_k3_len96",
        "PartA_col_len95",
        "PartA_k3_len95",
        "PartA_col_len94",
        "PartA_k3_len94",
        "PartA_col_len93",
        "PartA_k3_len93",
        "PartB_int96_k3",
    ):
        if sec in best_by_bucket:
            h = best_by_bucket[sec]
            print(
                f"  {sec:16s}: crib={h.crib_score:2d}/24 (p={h.period:2d}) | IoC={h.ioc:.4f} | "
                f"{h.mask_name} ({h.crib_align}) | {h.trans_label} | {h.order} | {h.alphabet}/{h.mode}"
            )

    overall = best_by_bucket["overall"]
    p_le_7 = best_by_bucket["p_le_7"]
    print("\n--- Overall Best ---")
    print(
        f"  Overall (p=1..12): crib_best={overall.crib_score}/24 (p={overall.period}), "
        f"IoC={overall.ioc:.4f}, chi2={overall.chi2:.1f}, key={overall.key}"
    )
    print(f"    Config: {overall.section} | {overall.mask_name} ({overall.crib_align}) | {overall.trans_label} | {overall.order} | {overall.alphabet}/{overall.mode}")
    print(f"    PT: {overall.plaintext}")
    print(
        f"  Small-period (p<=7): crib_best={p_le_7.crib_score}/24 (p={p_le_7.period}), "
        f"IoC={p_le_7.ioc:.4f}, chi2={p_le_7.chi2:.1f}, key={p_le_7.key}"
    )
    print(f"    Config: {p_le_7.section} | {p_le_7.mask_name} ({p_le_7.crib_align}) | {p_le_7.trans_label} | {p_le_7.order} | {p_le_7.alphabet}/{p_le_7.mode}")
    print(f"    PT: {p_le_7.plaintext}")


if __name__ == "__main__":
    main()
