"""Experiment H84: Physical Cardan Grille / Copper-Sheet Light-Through-Holes Overlay.

Pure cryptanalysis experiment for Kryptos K4.

Inspired by K1's "BETWEEN SUBTLE SHADING AND THE ABSENCE OF LIGHT" and the
physical cut-through copper screen of the 28-row Kryptos sculpture:
  - Take every contiguous 4-row slice of the upper copper panel (rows 1..24,
    i.e. 21 slices) in 4 physical fold/rotation orientations:
      normal, flip_h (horizontal fold), flip_v (vertical fold), rot180 (180 deg).
  - Overlay the 4-row slice directly onto K4's physical 4 rows (rows 25..28:
    row 25 cols 28..31 + rows 26..28 cols 1..31 = 97 positions).
  - Define 33 Cardan Grille binary masks M[0..96] in {0, 1} from the overlaid
    character at each K4 position:
      * Individual letters A..Z (26 masks)
      * KRYPTOS letters
      * Vowels AEIOU
      * Stencil loop letters ABDOPQR
      * '?' marks
      * Alphabet halves A..M and N..Z
      * Matching letter (overlay[i] == K4[i])
  - For every physical overlay x hole-set mask M[0..96], test:
      A. Two-Shift Binary Mask: shift `a` on M[i]==1, shift `b` on M[i]==0
         (exact over all a,b in 0..25, STD/KRYPTOS x Vig/Beau/Var).
      B1. Grille-Conditional Key Advance: periodic key p=1..12 advances ONLY on
          holes M[i]==1 (both advance-after and advance-before conventions,
          exact over all 26^p keys, STD/KRYPTOS x Vig/Beau/Var).
      B2. Grille-Conditional Mode Switch: periodic key p=1..12 with cipher mode
          switching on holes M[i]==1 (all 6 ordered pairs among Vig/Beau/Var,
          exact over all 26^p keys, STD/KRYPTOS).
      C. Cardan Grille Reading Order: read all M[i]==1 positions first, then
         M[i]==0 positions (forward & inverse, both Trans->Poly and Poly->Trans),
         combined with periodic p=1..12 (exact over all 26^p keys,
         STD/KRYPTOS x Vig/Beau/Var).
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is on sys.path when run as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from k4.stats import ENGLISH_FREQ, index_of_coincidence  # noqa: E402

N = len(K4_CIPHERTEXT)
assert N == 97

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vigenere", "beaufort", "variant")
MODE_PAIRS = (
    ("vigenere", "beaufort"),
    ("beaufort", "vigenere"),
    ("vigenere", "variant"),
    ("variant", "vigenere"),
    ("beaufort", "variant"),
    ("variant", "beaufort"),
)
ORIENTATIONS = ("normal", "flip_h", "flip_v", "rot180")

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # shape (24,)
N_CRIB = len(CRIB_POS)
assert N_CRIB == 24

# Physical (row_offset, col_0based) for each K4 index 0..96 on rows 25..28
K4_GRID_COORDS: list[tuple[int, int]] = (
    [(0, c) for c in range(27, 31)]
    + [(1, c) for c in range(31)]
    + [(2, c) for c in range(31)]
    + [(3, c) for c in range(31)]
)
assert len(K4_GRID_COORDS) == N


def text_to_arr(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text], dtype=np.int16)


def arr_to_text(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


def required_key_arr(c_arr: np.ndarray, p_arr: np.ndarray, mode: str) -> np.ndarray:
    """Return shift k in 0..25 such that decrypt(c, k, mode) == p."""
    if mode == "vigenere":
        return (c_arr - p_arr) % 26
    if mode == "beaufort":
        return (p_arr + c_arr) % 26
    if mode == "variant":
        return (p_arr - c_arr) % 26
    raise ValueError(f"Unknown mode: {mode}")


def decrypt_vals(c_arr: np.ndarray, k_arr: np.ndarray, mode: str) -> np.ndarray:
    """Decrypt ciphertext indices c_arr with key indices k_arr under mode."""
    if mode == "vigenere":
        return (c_arr - k_arr) % 26
    if mode == "beaufort":
        return (k_arr - c_arr) % 26
    if mode == "variant":
        return (c_arr + k_arr) % 26
    raise ValueError(f"Unknown mode: {mode}")


# Precompute log-probabilities for English monograms per alphabet (for filling unconstrained slots)
LOG_FREQ: dict[str, np.ndarray] = {}
for _aname, _alph in ALPHABETS.items():
    LOG_FREQ[_aname] = np.array(
        [math.log(ENGLISH_FREQ[ch] + 1e-9) for ch in _alph], dtype=np.float64
    )


def best_shift_by_monogram(
    c_vals: np.ndarray, alphabet_name: str, mode: str
) -> int:
    """Pick shift k in 0..25 maximizing English monogram log-likelihood."""
    if len(c_vals) == 0:
        return 0
    lf = LOG_FREQ[alphabet_name]
    best_k = 0
    best_ll = -1e18
    for k in range(26):
        p_vals = decrypt_vals(c_vals, np.full_like(c_vals, k), mode)
        ll = float(lf[p_vals].sum())
        if ll > best_ll:
            best_ll = ll
            best_k = k
    return best_k


def build_hole_sets() -> list[tuple[str, set[str] | None]]:
    """Return list of (name, char_set_or_None_for_match_k4)."""
    hole_sets: list[tuple[str, set[str] | None]] = []
    for ch in STD_ALPHABET:
        hole_sets.append((f"char_{ch}", {ch}))
    hole_sets.append(("KRYPTOS", set("KRYPTOS")))
    hole_sets.append(("VOWELS", set("AEIOU")))
    hole_sets.append(("STENCIL_LOOPS", set("ABDOPQR")))
    hole_sets.append(("QMARK", {"?"}))
    hole_sets.append(("HALF_AM", set("ABCDEFGHIJKLM")))
    hole_sets.append(("HALF_NZ", set("NOPQRSTUVWXYZ")))
    hole_sets.append(("MATCH_K4", None))
    return hole_sets


def orient_slice(rows4: list[str], orientation: str) -> list[str]:
    if orientation == "normal":
        return list(rows4)
    if orientation == "flip_h":
        return [r[::-1] for r in rows4]
    if orientation == "flip_v":
        return list(rows4[::-1])
    if orientation == "rot180":
        return [r[::-1] for r in rows4[::-1]]
    raise ValueError(f"Unknown orientation: {orientation}")


def overlay_chars_for_slice(rows4: list[str], orientation: str) -> list[str]:
    """Extract the 97 overlaid characters corresponding to K4 positions 0..96."""
    oriented = orient_slice(rows4, orientation)
    out: list[str] = []
    for r_off, col in K4_GRID_COORDS:
        row_text = oriented[r_off]
        out.append(row_text[col] if col < len(row_text) else "")
    return out


def build_all_masks() -> tuple[np.ndarray, list[str], int]:
    """Generate all (overlay, hole_set) masks, deduplicating identical binary vectors.

    Returns:
        unique_masks: uint8 array of shape (U, 97)
        labels: representative label for each unique mask
        raw_mask_count: total (slice x orientation x hole_set) combinations generated
    """
    hole_sets = build_hole_sets()
    seen: dict[bytes, int] = {}
    unique_list: list[np.ndarray] = []
    labels: list[str] = []
    raw_count = 0

    # Rows 1..24 -> 0-based indices 0..23 -> 21 contiguous 4-row slices (start = 0..20)
    for start in range(21):
        rows4 = CIPHER_PANEL_ROWS[start : start + 4]
        slice_tag = f"R{start + 1:02d}-{start + 4:02d}"
        for orient in ORIENTATIONS:
            ov = overlay_chars_for_slice(rows4, orient)
            for hname, hset in hole_sets:
                raw_count += 1
                if hset is None:
                    mask = np.fromiter(
                        (1 if ov[i] == K4_CIPHERTEXT[i] else 0 for i in range(N)),
                        dtype=np.uint8,
                        count=N,
                    )
                else:
                    mask = np.fromiter(
                        (1 if ov[i] in hset else 0 for i in range(N)),
                        dtype=np.uint8,
                        count=N,
                    )
                key = mask.tobytes()
                if key not in seen:
                    seen[key] = len(unique_list)
                    unique_list.append(mask)
                    labels.append(f"{slice_tag}|{orient}|{hname}")

    unique_masks = np.stack(unique_list, axis=0)  # (U, 97)
    return unique_masks, labels, raw_count


@dataclass
class BestCandidate:
    test: str
    crib_matches: int
    ioc: float
    period: int
    alphabet: str
    mode: str
    mask_label: str
    holes_count: int
    details: str
    plaintext: str


def vectorized_slot_max_matches(
    slots: np.ndarray, k_req: np.ndarray, p: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact max crib matches and optimal keys for U masks simultaneously.

    Args:
        slots: int32 array of shape (U, 24) with values in 0..p-1
        k_req: int32 array of shape (U, 24) with values in 0..25
        p: number of independent key slots

    Returns:
        scores: int32 array of shape (U,) with exact max crib matches in 0..24
        best_keys: int32 array of shape (U, p) with optimal shift per slot
    """
    u = slots.shape[0]
    counts = np.zeros((u, p, 26), dtype=np.int16)
    row_idx = np.broadcast_to(np.arange(u, dtype=np.int32)[:, None], slots.shape)
    np.add.at(counts, (row_idx, slots, k_req), 1)
    max_per_slot = counts.max(axis=2)  # (U, p)
    best_keys = counts.argmax(axis=2).astype(np.int32)  # (U, p)
    scores = max_per_slot.sum(axis=1).astype(np.int32)  # (U,)
    return scores, best_keys


def run_test_a(
    masks: np.ndarray,
    labels: list[str],
    raw_mask_count: int,
    c_arrs: dict[str, np.ndarray],
    p_crib_arrs: dict[str, np.ndarray],
) -> tuple[int, list[BestCandidate]]:
    """Test A: Two-Shift Binary Mask (all a,b in 0..25, STD/KRYPTOS x Vig/Beau/Var)."""
    u = masks.shape[0]
    mask_crib = masks[:, CRIB_POS].astype(np.int32)  # (U, 24), values in {0, 1}
    top_candidates: list[BestCandidate] = []
    # Exact key configurations evaluated across all raw (overlay x hole_set) masks
    tested = raw_mask_count * len(ALPHABETS) * len(MODES) * 26 * 26

    for aname, alph in ALPHABETS.items():
        c_full = c_arrs[aname]
        c_crib = c_full[CRIB_POS]
        p_crib = p_crib_arrs[aname]
        for mode in MODES:
            kr = required_key_arr(c_crib, p_crib, mode).astype(np.int32)  # (24,)
            kr_2d = np.broadcast_to(kr[None, :], (u, N_CRIB))
            scores, best_ab = vectorized_slot_max_matches(mask_crib, kr_2d, 2)
            # best_ab[:, 0] is shift b (M==0), best_ab[:, 1] is shift a (M==1)
            top_idx = np.argsort(scores)[-5:][::-1]
            for idx in top_idx:
                idx_i = int(idx)
                m = masks[idx_i]
                b_val = int(best_ab[idx_i, 0])
                a_val = int(best_ab[idx_i, 1])
                # If a slot has no crib positions, pick monogram-best shift
                if not np.any(mask_crib[idx_i] == 0):
                    b_val = best_shift_by_monogram(c_full[m == 0], aname, mode)
                if not np.any(mask_crib[idx_i] == 1):
                    a_val = best_shift_by_monogram(c_full[m == 1], aname, mode)
                k_full = np.where(m == 1, a_val, b_val)
                pt = arr_to_text(decrypt_vals(c_full, k_full, mode), alph)
                matched, _ = check_cribs(pt)
                assert matched == int(scores[idx_i]), (
                    f"Mismatch in Test A: {matched} vs {scores[idx_i]}"
                )
                top_candidates.append(
                    BestCandidate(
                        test="A_two_shift",
                        crib_matches=matched,
                        ioc=index_of_coincidence(pt),
                        period=2,
                        alphabet=aname,
                        mode=mode,
                        mask_label=labels[idx_i],
                        holes_count=int(m.sum()),
                        details=f"a(M=1)={a_val}({alph[a_val]}), b(M=0)={b_val}({alph[b_val]})",
                        plaintext=pt,
                    )
                )

    top_candidates.sort(key=lambda x: (x.crib_matches, x.ioc), reverse=True)
    return tested, top_candidates[:10]


def run_test_b1(
    masks: np.ndarray,
    labels: list[str],
    raw_mask_count: int,
    c_arrs: dict[str, np.ndarray],
    p_crib_arrs: dict[str, np.ndarray],
) -> tuple[int, list[BestCandidate], dict[int, int]]:
    """Test B1: Grille-Conditional Key Advance (advance periodic key p=1..12 ONLY on M[i]==1)."""
    u = masks.shape[0]
    # Precompute cumulative hole indices for both conventions:
    #   advance_after:  kp[i] = sum_{j < i} M[j]   (use current key, then advance if M[i]==1)
    #   advance_before: kp[i] = sum_{j <= i} M[j]  (advance if M[i]==1, then use key)
    cumsum_incl = np.cumsum(masks, axis=1, dtype=np.int32)  # (U, 97)
    cumsum_excl = cumsum_incl - masks.astype(np.int32)  # (U, 97)
    conventions = (
        ("adv_after", cumsum_excl),
        ("adv_before", cumsum_incl),
    )

    tested = raw_mask_count * len(ALPHABETS) * len(MODES) * 12 * len(conventions)
    top_candidates: list[BestCandidate] = []
    best_by_p: dict[int, int] = {p: 0 for p in range(1, 13)}

    for conv_name, kp_full in conventions:
        kp_crib = kp_full[:, CRIB_POS]  # (U, 24)
        for p in range(1, 13):
            slots_crib = kp_crib % p  # (U, 24)
            for aname, alph in ALPHABETS.items():
                c_full = c_arrs[aname]
                c_crib = c_full[CRIB_POS]
                p_crib = p_crib_arrs[aname]
                for mode in MODES:
                    kr = required_key_arr(c_crib, p_crib, mode).astype(np.int32)
                    kr_2d = np.broadcast_to(kr[None, :], (u, N_CRIB))
                    scores, best_keys = vectorized_slot_max_matches(slots_crib, kr_2d, p)
                    max_s = int(scores.max())
                    if max_s > best_by_p[p]:
                        best_by_p[p] = max_s

                    # Keep top 2 for this (conv, p, aname, mode) if promising or globally competitive
                    top_idx = np.argsort(scores)[-2:][::-1]
                    for idx in top_idx:
                        idx_i = int(idx)
                        sc = int(scores[idx_i])
                        # Only reconstruct plaintext for high scores or p <= 6 top hits
                        if sc < 14 and p > 6:
                            continue
                        slots_full = kp_full[idx_i] % p
                        key_vec = best_keys[idx_i].copy()
                        # Fill any slot unused by cribs using monogram frequency
                        used_slots = set(int(x) for x in slots_crib[idx_i])
                        for s in range(p):
                            if s not in used_slots:
                                key_vec[s] = best_shift_by_monogram(
                                    c_full[slots_full == s], aname, mode
                                )
                        k_full = key_vec[slots_full]
                        pt = arr_to_text(decrypt_vals(c_full, k_full, mode), alph)
                        matched, _ = check_cribs(pt)
                        assert matched == sc
                        key_str = "".join(alph[int(v)] for v in key_vec)
                        top_candidates.append(
                            BestCandidate(
                                test=f"B1_{conv_name}",
                                crib_matches=matched,
                                ioc=index_of_coincidence(pt),
                                period=p,
                                alphabet=aname,
                                mode=mode,
                                mask_label=labels[idx_i],
                                holes_count=int(masks[idx_i].sum()),
                                details=f"p={p}, key={key_str}",
                                plaintext=pt,
                            )
                        )

    top_candidates.sort(key=lambda x: (x.crib_matches, x.ioc), reverse=True)
    return tested, top_candidates[:10], best_by_p


def run_test_b2(
    masks: np.ndarray,
    labels: list[str],
    raw_mask_count: int,
    c_arrs: dict[str, np.ndarray],
    p_crib_arrs: dict[str, np.ndarray],
) -> tuple[int, list[BestCandidate], dict[int, int]]:
    """Test B2: Grille-Conditional Mode Switch (Vig <-> Beaufort etc. on M[i]==1, p=1..12)."""
    u = masks.shape[0]
    mask_crib = masks[:, CRIB_POS].astype(bool)  # (U, 24)
    tested = raw_mask_count * len(ALPHABETS) * len(MODE_PAIRS) * 12
    top_candidates: list[BestCandidate] = []
    best_by_p: dict[int, int] = {p: 0 for p in range(1, 13)}

    for aname, alph in ALPHABETS.items():
        c_full = c_arrs[aname]
        c_crib = c_full[CRIB_POS]
        p_crib = p_crib_arrs[aname]
        kr_by_mode = {
            m: required_key_arr(c_crib, p_crib, m).astype(np.int32) for m in MODES
        }
        for m1, m0 in MODE_PAIRS:
            # k_req[u, j] = kr_by_mode[m1][j] if mask_crib[u, j] else kr_by_mode[m0][j]
            kr_2d = np.where(mask_crib, kr_by_mode[m1][None, :], kr_by_mode[m0][None, :])
            for p in range(1, 13):
                slots_1d = (CRIB_POS % p).astype(np.int32)
                slots_2d = np.broadcast_to(slots_1d[None, :], (u, N_CRIB))
                scores, best_keys = vectorized_slot_max_matches(slots_2d, kr_2d, p)
                max_s = int(scores.max())
                if max_s > best_by_p[p]:
                    best_by_p[p] = max_s

                top_idx = np.argsort(scores)[-2:][::-1]
                for idx in top_idx:
                    idx_i = int(idx)
                    sc = int(scores[idx_i])
                    if sc < 14 and p > 6:
                        continue
                    m_full = masks[idx_i].astype(bool)
                    slots_full = np.arange(N, dtype=np.int32) % p
                    key_vec = best_keys[idx_i].copy()
                    used_slots = set(int(x) for x in slots_1d)
                    for s in range(p):
                        if s not in used_slots:
                            # Mixed mode slot: test all 26 shifts for monogram LL
                            idxs = np.where(slots_full == s)[0]
                            best_k = 0
                            best_ll = -1e18
                            lf = LOG_FREQ[aname]
                            for k in range(26):
                                p1 = decrypt_vals(c_full[idxs], np.full(len(idxs), k), m1)
                                p0 = decrypt_vals(c_full[idxs], np.full(len(idxs), k), m0)
                                pv = np.where(m_full[idxs], p1, p0)
                                ll = float(lf[pv].sum())
                                if ll > best_ll:
                                    best_ll = ll
                                    best_k = k
                            key_vec[s] = best_k
                    k_full = key_vec[slots_full]
                    p_m1 = decrypt_vals(c_full, k_full, m1)
                    p_m0 = decrypt_vals(c_full, k_full, m0)
                    pt_arr = np.where(m_full, p_m1, p_m0)
                    pt = arr_to_text(pt_arr, alph)
                    matched, _ = check_cribs(pt)
                    assert matched == sc
                    key_str = "".join(alph[int(v)] for v in key_vec)
                    top_candidates.append(
                        BestCandidate(
                            test="B2_mode_switch",
                            crib_matches=matched,
                            ioc=index_of_coincidence(pt),
                            period=p,
                            alphabet=aname,
                            mode=f"M1:{m1}/M0:{m0}",
                            mask_label=labels[idx_i],
                            holes_count=int(m_full.sum()),
                            details=f"p={p}, key={key_str}",
                            plaintext=pt,
                        )
                    )

    top_candidates.sort(key=lambda x: (x.crib_matches, x.ioc), reverse=True)
    return tested, top_candidates[:10], best_by_p


def run_test_c(
    masks: np.ndarray,
    labels: list[str],
    raw_mask_count: int,
    c_arrs: dict[str, np.ndarray],
    p_crib_arrs: dict[str, np.ndarray],
) -> tuple[int, list[BestCandidate], dict[int, int]]:
    """Test C: Cardan Grille Reading Order (M==1 first, then M==0) x periodic p=1..12."""
    u = masks.shape[0]
    # Build perm (U, 97) and inv_perm (U, 97)
    # perm[u] = [i where M[u,i]==1] + [i where M[u,i]==0]
    perms = np.empty((u, N), dtype=np.int32)
    inv_perms = np.empty((u, N), dtype=np.int32)
    arange_n = np.arange(N, dtype=np.int32)
    for i in range(u):
        m = masks[i]
        p_vec = np.concatenate((arange_n[m == 1], arange_n[m == 0]))
        perms[i] = p_vec
        inv_perms[i, p_vec] = arange_n

    # 4 transposition-substitution orders:
    #   fwd_T_then_S: X[j] = C[perm[j]],     P[j] = S_dec(X[j], j % p)       -> c_pos = perm[p_pos],     slot = p_pos % p
    #   inv_T_then_S: X[j] = C[inv_perm[j]], P[j] = S_dec(X[j], j % p)       -> c_pos = inv_perm[p_pos], slot = p_pos % p
    #   S_then_fwd_T: Y[i] = S_dec(C[i], i % p), P[j] = Y[perm[j]]           -> c_pos = perm[p_pos],     slot = c_pos % p
    #   S_then_inv_T: Y[i] = S_dec(C[i], i % p), P[j] = Y[inv_perm[j]]       -> c_pos = inv_perm[p_pos], slot = c_pos % p
    trans_configs = (
        ("fwd_T_S", perms, False),
        ("inv_T_S", inv_perms, False),
        ("S_fwd_T", perms, True),
        ("S_inv_T", inv_perms, True),
    )

    tested = raw_mask_count * len(trans_configs) * len(ALPHABETS) * len(MODES) * 12
    top_candidates: list[BestCandidate] = []
    best_by_p: dict[int, int] = {p: 0 for p in range(1, 13)}

    for tname, map_arr, slot_on_c in trans_configs:
        c_pos_crib = map_arr[:, CRIB_POS]  # (U, 24)
        for aname, alph in ALPHABETS.items():
            c_full = c_arrs[aname]
            c_at_crib = c_full[c_pos_crib]  # (U, 24)
            p_crib = p_crib_arrs[aname][None, :]  # (1, 24)
            for mode in MODES:
                kr_2d = required_key_arr(c_at_crib, p_crib, mode).astype(np.int32)
                for p in range(1, 13):
                    if slot_on_c:
                        slots_2d = c_pos_crib % p
                    else:
                        slots_2d = np.broadcast_to(
                            (CRIB_POS % p).astype(np.int32)[None, :], (u, N_CRIB)
                        )
                    scores, best_keys = vectorized_slot_max_matches(slots_2d, kr_2d, p)
                    max_s = int(scores.max())
                    if max_s > best_by_p[p]:
                        best_by_p[p] = max_s

                    top_idx = np.argsort(scores)[-2:][::-1]
                    for idx in top_idx:
                        idx_i = int(idx)
                        sc = int(scores[idx_i])
                        if sc < 15 and p > 6:
                            continue
                        key_vec = best_keys[idx_i].copy()
                        used_slots = set(int(x) for x in slots_2d[idx_i])
                        if slot_on_c:
                            slots_c = arange_n % p
                            for s in range(p):
                                if s not in used_slots:
                                    key_vec[s] = best_shift_by_monogram(
                                        c_full[slots_c == s], aname, mode
                                    )
                            y_arr = decrypt_vals(c_full, key_vec[slots_c], mode)
                            pt_arr = y_arr[map_arr[idx_i]]
                        else:
                            x_arr = c_full[map_arr[idx_i]]
                            slots_p = arange_n % p
                            for s in range(p):
                                if s not in used_slots:
                                    key_vec[s] = best_shift_by_monogram(
                                        x_arr[slots_p == s], aname, mode
                                    )
                            pt_arr = decrypt_vals(x_arr, key_vec[slots_p], mode)
                        pt = arr_to_text(pt_arr, alph)
                        matched, _ = check_cribs(pt)
                        assert matched == sc
                        key_str = "".join(alph[int(v)] for v in key_vec)
                        top_candidates.append(
                            BestCandidate(
                                test=f"C_{tname}",
                                crib_matches=matched,
                                ioc=index_of_coincidence(pt),
                                period=p,
                                alphabet=aname,
                                mode=mode,
                                mask_label=labels[idx_i],
                                holes_count=int(masks[idx_i].sum()),
                                details=f"p={p}, key={key_str}",
                                plaintext=pt,
                            )
                        )

    top_candidates.sort(key=lambda x: (x.crib_matches, x.ioc), reverse=True)
    return tested, top_candidates[:10], best_by_p


def main() -> dict[str, Any]:
    t0 = time.perf_counter()

    c_arrs = {name: text_to_arr(K4_CIPHERTEXT, alph) for name, alph in ALPHABETS.items()}
    p_crib_arrs = {
        name: np.array(
            [alph.index(CRIB_CHARS[int(pos)]) for pos in CRIB_POS], dtype=np.int16
        )
        for name, alph in ALPHABETS.items()
    }

    masks, labels, raw_mask_count = build_all_masks()
    t_masks = time.perf_counter()

    tested_a, top_a = run_test_a(masks, labels, raw_mask_count, c_arrs, p_crib_arrs)
    t_a = time.perf_counter()

    tested_b1, top_b1, b1_by_p = run_test_b1(
        masks, labels, raw_mask_count, c_arrs, p_crib_arrs
    )
    t_b1 = time.perf_counter()

    tested_b2, top_b2, b2_by_p = run_test_b2(
        masks, labels, raw_mask_count, c_arrs, p_crib_arrs
    )
    t_b2 = time.perf_counter()

    tested_c, top_c, c_by_p = run_test_c(
        masks, labels, raw_mask_count, c_arrs, p_crib_arrs
    )
    t_c = time.perf_counter()

    total_tested = tested_a + tested_b1 + tested_b2 + tested_c
    all_tops = top_a + top_b1 + top_b2 + top_c
    all_tops.sort(key=lambda x: (x.crib_matches, x.ioc), reverse=True)
    overall_best = all_tops[0]

    elapsed = t_c - t0

    print("=== Experiment H84: Physical Copper-Sheet Cardan Grille Overlay ===")
    print(
        f"Overlays: 21 slices x 4 orientations = 84 | Hole sets: 33 | "
        f"Raw masks: {raw_mask_count} | Unique masks: {masks.shape[0]}"
    )
    print(
        f"Timings: masks={t_masks - t0:.2f}s, A={t_a - t_masks:.2f}s, "
        f"B1={t_b1 - t_a:.2f}s, B2={t_b2 - t_b1:.2f}s, C={t_c - t_b2:.2f}s | "
        f"Total={elapsed:.2f}s"
    )
    print(
        f"Tested counts: A={tested_a:,}, B1={tested_b1:,}, B2={tested_b2:,}, "
        f"C={tested_c:,} | Total={total_tested:,}"
    )
    print()

    def print_section(title: str, cands: list[BestCandidate], by_p: dict[int, int] | None = None) -> None:
        print(f"--- {title} ---")
        if by_p is not None:
            p_summary = " ".join(f"p{p}={v}" for p, v in sorted(by_p.items()))
            print(f"  Best crib by period: {p_summary}")
        for rank, c in enumerate(cands[:3], start=1):
            print(
                f"  #{rank}: crib={c.crib_matches}/24  IoC={c.ioc:.5f}  "
                f"[{c.test} | {c.alphabet} | {c.mode} | {c.mask_label} (holes={c.holes_count}) | {c.details}]"
            )
            print(f"       PT: {c.plaintext}")
        print()

    print_section("Test A: Two-Shift Binary Mask (all 26x26 shifts)", top_a)
    print_section("Test B1: Grille-Conditional Key Advance (p=1..12)", top_b1, b1_by_p)
    print_section("Test B2: Grille-Conditional Mode Switch (p=1..12)", top_b2, b2_by_p)
    print_section("Test C: Cardan Grille Reading Order x Periodic (p=1..12)", top_c, c_by_p)

    # Also find the best candidate with high IoC among top crib hits
    best_ioc_cand = max(all_tops, key=lambda x: x.ioc)
    print(
        f"OVERALL BEST CRIB: {overall_best.crib_matches}/24 "
        f"(IoC={overall_best.ioc:.5f}, {overall_best.test}, p={overall_best.period}, "
        f"{overall_best.mask_label})"
    )
    print(
        f"BEST IoC AMONG TOPS: {best_ioc_cand.ioc:.5f} "
        f"(crib={best_ioc_cand.crib_matches}/24, {best_ioc_cand.test}, p={best_ioc_cand.period}, "
        f"{best_ioc_cand.mask_label})"
    )

    return {
        "tested": total_tested,
        "crib_best": overall_best.crib_matches,
        "ioc": round(overall_best.ioc, 5),
        "elapsed": round(elapsed, 2),
    }


if __name__ == "__main__":
    main()
