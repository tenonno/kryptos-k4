"""Experiment H75: Differential / Adjacent-Sum Masking x Transposition & Polyalphabetic.

Pure cryptanalysis experiment for Kryptos K4.

Hypotheses tested:
  Differential / Adjacent-Sum Pre-Masking over STD & KRYPTOS alphabets:
    - M1_diff(L):        Y[i] = (P[i] - P[i-L]) mod 26               (L = 1..7)
    - M2_sum(L):         Y[i] = (P[i] + P[i-L]) mod 26               (L = 1..7)
    - M3_diff2(L):       Y[i] = (P[i] - 2*P[i-L] + P[i-2L]) mod 26   (L = 1..7)
    - M4_running_sum(L): Y[i] = (Y[i-L] + P[i]) mod 26               (L = 1..7)

  Part A (2-Stage: Masking x Periodic Polyalphabetic, p = 1..15):
    - Both orders: Diff -> Poly and Poly -> Diff
    - Alphabets: STD & KRYPTOS (same-alphabet and cross-alphabet where tractable)
    - Modes: Vigenere, Beaufort, Variant Beaufort

  Part B (3-Stage: Masking [M1_diff, M2_sum, M4_running_sum, L=1]
          x Transposition [Columnar w=2..7 all 5,912 perms fwd/inv + K3 98/99/100 rotations]
          x Periodic Polyalphabetic [p = 1..12, STD/KRYPTOS, Vig/Beau/Var]):
    - Both orders: Diff -> Trans -> Poly (B1) and Diff -> Poly -> Trans (B2)
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# Ensure repository root is on sys.path when run as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIB_CHARS,
    CRIBS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402

N = len(K4_CIPHERTEXT)
assert N == 97

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vigenere", "beaufort", "variant")

CRIB_POSITIONS = sorted(CRIB_CHARS.keys())  # 24 positions: 21..33, 63..73
BLOCK1_POS = list(range(21, 34))  # 13 positions: EASTNORTHEAST
BLOCK2_POS = list(range(63, 74))  # 11 positions: BERLINCLOCK


def text_to_arr(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text.upper()], dtype=np.int16)


def arr_to_text(arr: Sequence[int] | np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


# ---------------------------------------------------------------------------
# Differential / Adjacent-Sum Masking Transforms (M1..M4)
# ---------------------------------------------------------------------------


def mask_encrypt(
    p: np.ndarray,
    mask_name: str,
    lag: int = 1,
    seeds: Sequence[int] | None = None,
) -> np.ndarray:
    """Apply differential/adjacent-sum mask M1..M4 to integer array p (mod 26)."""
    n = len(p)
    y = np.zeros(n, dtype=np.int16)
    if mask_name == "M1_diff":
        s = list(seeds) if seeds is not None else [0] * lag
        for i in range(n):
            prev = s[i] if i < lag else int(p[i - lag])
            y[i] = (int(p[i]) - prev) % 26
    elif mask_name == "M2_sum":
        s = list(seeds) if seeds is not None else [0] * lag
        for i in range(n):
            prev = s[i] if i < lag else int(p[i - lag])
            y[i] = (int(p[i]) + prev) % 26
    elif mask_name == "M3_diff2":
        s = list(seeds) if seeds is not None else [0] * (2 * lag)
        for i in range(n):
            p1 = s[i] if i < lag else int(p[i - lag])
            if i < lag:
                p2 = s[lag + i]
            elif i < 2 * lag:
                p2 = s[i - lag]
            else:
                p2 = int(p[i - 2 * lag])
            y[i] = (int(p[i]) - 2 * p1 + p2) % 26
    elif mask_name == "M4_running_sum":
        s = list(seeds) if seeds is not None else [0] * lag
        for i in range(n):
            prev_y = s[i] if i < lag else int(y[i - lag])
            y[i] = (prev_y + int(p[i])) % 26
    else:
        raise ValueError(f"Unknown mask: {mask_name}")
    return y


def mask_decrypt(
    y: np.ndarray,
    mask_name: str,
    lag: int = 1,
    seeds: Sequence[int] | None = None,
) -> np.ndarray:
    """Invert differential/adjacent-sum mask M1..M4 on integer array y (mod 26)."""
    n = len(y)
    p = np.zeros(n, dtype=np.int16)
    if mask_name == "M1_diff":
        s = list(seeds) if seeds is not None else [0] * lag
        for i in range(n):
            prev = s[i] if i < lag else int(p[i - lag])
            p[i] = (int(y[i]) + prev) % 26
    elif mask_name == "M2_sum":
        s = list(seeds) if seeds is not None else [0] * lag
        for i in range(n):
            prev = s[i] if i < lag else int(p[i - lag])
            p[i] = (int(y[i]) - prev) % 26
    elif mask_name == "M3_diff2":
        s = list(seeds) if seeds is not None else [0] * (2 * lag)
        for i in range(n):
            p1 = s[i] if i < lag else int(p[i - lag])
            if i < lag:
                p2 = s[lag + i]
            elif i < 2 * lag:
                p2 = s[i - lag]
            else:
                p2 = int(p[i - 2 * lag])
            p[i] = (int(y[i]) + 2 * p1 - p2) % 26
    elif mask_name == "M4_running_sum":
        s = list(seeds) if seeds is not None else [0] * lag
        for i in range(n):
            prev_y = s[i] if i < lag else int(y[i - lag])
            p[i] = (int(y[i]) - prev_y) % 26
    else:
        raise ValueError(f"Unknown mask: {mask_name}")
    return p


def poly_encrypt(x: np.ndarray, key: Sequence[int], mode: str) -> np.ndarray:
    p = len(key)
    k = np.array([key[i % p] for i in range(len(x))], dtype=np.int16)
    if mode == "vigenere":
        return (x + k) % 26
    if mode == "beaufort":
        return (k - x) % 26
    if mode == "variant":
        return (x - k) % 26
    raise ValueError(f"Unknown mode: {mode}")


def poly_decrypt(c: np.ndarray, key: Sequence[int], mode: str) -> np.ndarray:
    p = len(key)
    k = np.array([key[i % p] for i in range(len(c))], dtype=np.int16)
    if mode == "vigenere":
        return (c - k) % 26
    if mode == "beaufort":
        return (k - c) % 26
    if mode == "variant":
        return (c + k) % 26
    raise ValueError(f"Unknown mode: {mode}")


def implied_key_vals(c_vals: np.ndarray, y_vals: np.ndarray, mode: str) -> np.ndarray:
    """Compute implied key k such that poly_encrypt(y, k, mode) == c."""
    if mode == "vigenere":
        return (c_vals - y_vals) % 26
    if mode == "beaufort":
        return (c_vals + y_vals) % 26
    if mode == "variant":
        return (y_vals - c_vals) % 26
    raise ValueError(f"Unknown mode: {mode}")


def known_masked_cribs(
    mask_name: str,
    lag: int,
    alphabet: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions, y_values) for exact seed-free known Y[i] inside cribs."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    p_map = {pos: idx[ch] for pos, ch in CRIB_CHARS.items()}
    pos_list: list[int] = []
    val_list: list[int] = []
    for i in CRIB_POSITIONS:
        if mask_name == "M1_diff":
            if (i - lag) in p_map:
                pos_list.append(i)
                val_list.append((p_map[i] - p_map[i - lag]) % 26)
        elif mask_name == "M2_sum":
            if (i - lag) in p_map:
                pos_list.append(i)
                val_list.append((p_map[i] + p_map[i - lag]) % 26)
        elif mask_name == "M3_diff2":
            if (i - lag) in p_map and (i - 2 * lag) in p_map:
                pos_list.append(i)
                val_list.append((p_map[i] - 2 * p_map[i - lag] + p_map[i - 2 * lag]) % 26)
        else:
            raise ValueError(f"known_masked_cribs not defined for {mask_name}")
    return np.array(pos_list, dtype=np.int32), np.array(val_list, dtype=np.int16)


def best_periodic_key(
    positions: np.ndarray,
    k_vals: np.ndarray,
    period: int,
) -> tuple[int, list[int]]:
    """Return (max_consistent_matches, majority_key) for a 1D set of (pos, key_val)."""
    key = [0] * period
    total = 0
    for r in range(period):
        mask = (positions % period) == r
        if not np.any(mask):
            continue
        vals = k_vals[mask]
        counts = np.bincount(vals, minlength=26)
        best_v = int(np.argmax(counts))
        key[r] = best_v
        total += int(counts[best_v])
    return total, key


def best_seed_plaintext(
    y: np.ndarray,
    mask_name: str,
    lag: int,
    alphabet: str,
) -> tuple[str, int]:
    """Invert mask on Y choosing optimal seed(s) to maximize 24-char crib matches."""
    if mask_name == "M4_running_sum":
        # Seeds only affect positions i < lag (0..lag-1), outside cribs (21..73).
        p_arr = mask_decrypt(y, mask_name, lag=lag, seeds=[0] * lag)
        pt = arr_to_text(p_arr, alphabet)
        return pt, check_cribs(pt)[0]

    idx = {ch: i for i, ch in enumerate(alphabet)}
    p0 = mask_decrypt(y, mask_name, lag=lag, seeds=None)

    if mask_name == "M1_diff":
        # p[i] = (p0[i] + s_{i % lag}) % 26
        seeds = [0] * lag
        for r in range(lag):
            diffs = [
                (idx[ch] - int(p0[pos])) % 26
                for pos, ch in CRIB_CHARS.items()
                if pos % lag == r
            ]
            if diffs:
                seeds[r] = int(np.argmax(np.bincount(diffs, minlength=26)))
        p_arr = mask_decrypt(y, mask_name, lag=lag, seeds=seeds)
        pt = arr_to_text(p_arr, alphabet)
        return pt, check_cribs(pt)[0]

    if mask_name == "M2_sum":
        # p[i] = (p0[i] + (-1)**(i // lag + 1) * s_{i % lag}) % 26
        seeds = [0] * lag
        for r in range(lag):
            diffs = []
            for pos, ch in CRIB_CHARS.items():
                if pos % lag == r:
                    sign = -1 if ((pos // lag) % 2 == 0) else 1
                    # p0[pos] + sign * s == target => s = sign * (target - p0[pos])
                    diffs.append((sign * (idx[ch] - int(p0[pos]))) % 26)
            if diffs:
                seeds[r] = int(np.argmax(np.bincount(diffs, minlength=26)))
        p_arr = mask_decrypt(y, mask_name, lag=lag, seeds=seeds)
        pt = arr_to_text(p_arr, alphabet)
        return pt, check_cribs(pt)[0]

    if mask_name == "M3_diff2":
        # For lag=1, p[i] = p0[i] + a_i * s0 + b_i * s1 (linear in i):
        # Solve over (s0, s1) if lag == 1 (only 676 pairs); else use 0 seeds.
        if lag == 1:
            # p_true[i] - p0[i] = (i+1)*s0 - i*s1? Let's compute basis vectors!
            e0 = (mask_decrypt(y, "M3_diff2", lag=1, seeds=[1, 0]) - p0) % 26
            e1 = (mask_decrypt(y, "M3_diff2", lag=1, seeds=[0, 1]) - p0) % 26
            cpos = np.array(CRIB_POSITIONS, dtype=np.int32)
            ctgt = np.array([idx[CRIB_CHARS[pos]] for pos in CRIB_POSITIONS], dtype=np.int16)
            rem = (ctgt - p0[cpos]) % 26
            b0 = e0[cpos]
            b1 = e1[cpos]
            # Vectorized search over 26 x 26 seeds
            s0_grid = np.arange(26, dtype=np.int16)[:, None, None]
            s1_grid = np.arange(26, dtype=np.int16)[None, :, None]
            pred = (s0_grid * b0[None, None, :] + s1_grid * b1[None, None, :]) % 26
            matches = (pred == rem[None, None, :]).sum(axis=2)
            flat_best = int(np.argmax(matches))
            bs0, bs1 = divmod(flat_best, 26)
            p_arr = mask_decrypt(y, "M3_diff2", lag=1, seeds=[bs0, bs1])
            pt = arr_to_text(p_arr, alphabet)
            return pt, check_cribs(pt)[0]
        pt = arr_to_text(p0, alphabet)
        return pt, check_cribs(pt)[0]

    raise ValueError(f"Unknown mask: {mask_name}")


# ---------------------------------------------------------------------------
# Transposition Builders (Columnar w=2..7 + K3 98/99/100 rotations)
# ---------------------------------------------------------------------------


def build_columnar_perm(n: int, width: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Return perm of length n where out[j] = inp[perm[j]] (write rows, read cols)."""
    perm: list[int] = []
    for c in col_order:
        for idx in range(c, n, width):
            perm.append(idx)
    return np.array(perm, dtype=np.int32)


def invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def build_k3_rotation_perms(n: int = 97) -> list[tuple[str, np.ndarray]]:
    """Build K3-style matrix rotation permutations for padded lengths 98, 99, 100."""
    specs = [
        (98, [(7, 14), (14, 7), (2, 49), (49, 2)]),
        (99, [(9, 11), (11, 9), (3, 33), (33, 3)]),
        (100, [(10, 10), (4, 25), (25, 4), (5, 20), (20, 5)]),
    ]
    out: list[tuple[str, np.ndarray]] = []
    seen: set[bytes] = set()

    for pad_len, dims in specs:
        pad = pad_len - n
        for pad_pos in ("end", "start"):
            # Map grid linear index -> real index in 0..n-1, or -1 for padding
            if pad_pos == "end":
                cells = list(range(n)) + [-1] * pad
            else:
                cells = [-1] * pad + list(range(n))

            for rows, cols in dims:
                grid = [cells[r * cols : (r + 1) * cols] for r in range(rows)]
                transforms = {
                    "cw90": [
                        [grid[rows - 1 - r][c] for r in range(rows)]
                        for c in range(cols)
                    ],
                    "ccw90": [
                        [grid[r][cols - 1 - c] for r in range(rows)]
                        for c in range(cols)
                    ],
                    "rot180": [
                        [grid[rows - 1 - r][cols - 1 - c] for c in range(cols)]
                        for r in range(rows)
                    ],
                    "transpose": [
                        [grid[r][c] for r in range(rows)]
                        for c in range(cols)
                    ],
                }
                for tname, tgrid in transforms.items():
                    flat = [v for row in tgrid for v in row if v >= 0]
                    perm = np.array(flat, dtype=np.int32)
                    assert len(perm) == n
                    for direction, p_arr in (("fwd", perm), ("inv", invert_perm(perm))):
                        key_b = p_arr.tobytes()
                        if key_b not in seen:
                            seen.add(key_b)
                            label = f"K3_{pad_len}_{rows}x{cols}_{pad_pos}_{tname}_{direction}"
                            out.append((label, p_arr))
    return out


def build_all_transpositions(n: int = 97) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build all columnar (w=2..7 fwd/inv) + K3 98/99/100 rotation permutations.

    Returns:
      labels: list[str] of length M
      perms:  (M, n) int32 where Z[j] = Y[perms[t, j]]
      inv_perms: (M, n) int32 where inv_perms[t, i] = j (position of Y[i] in Z)
    """
    labels: list[str] = []
    perm_list: list[np.ndarray] = []

    for w in range(2, 8):
        for col_order in itertools.permutations(range(w)):
            p_fwd = build_columnar_perm(n, w, col_order)
            p_inv = invert_perm(p_fwd)
            ord_s = "".join(str(x) for x in col_order)
            labels.append(f"col_w{w}_{ord_s}_fwd")
            perm_list.append(p_fwd)
            labels.append(f"col_w{w}_{ord_s}_inv")
            perm_list.append(p_inv)

    k3_perms = build_k3_rotation_perms(n)
    for label, p_arr in k3_perms:
        labels.append(label)
        perm_list.append(p_arr)

    perms = np.stack(perm_list, axis=0)
    # Vectorized inversion: inv_perms[t, perms[t, j]] = j
    inv_perms = np.empty_like(perms)
    rows = np.arange(len(perms))[:, None]
    cols = np.arange(n, dtype=np.int32)[None, :]
    inv_perms[rows, perms] = cols
    return labels, perms, inv_perms


# ---------------------------------------------------------------------------
# Result Record
# ---------------------------------------------------------------------------


@dataclass
class Hit:
    part: str
    order: str
    mask: str
    lag: int
    alphabet: str
    mode: str
    period: int
    transposition: str
    inter_score: int
    inter_total: int
    crib_score: int
    ioc: float
    key: str
    plaintext: str


# ---------------------------------------------------------------------------
# Part A: Differential Masking (M1..M4, L=1..7) x Periodic Poly (p=1..15)
# ---------------------------------------------------------------------------


def run_part_a(ct_text: str) -> tuple[int, list[Hit], list[Hit], Hit | None]:
    tested = 0
    top_hits: list[Hit] = []
    top_l1_hits: list[Hit] = []
    best_crib_hit: Hit | None = None

    def record(hit: Hit) -> None:
        nonlocal best_crib_hit
        if best_crib_hit is None or (hit.crib_score, hit.ioc) > (
            best_crib_hit.crib_score,
            best_crib_hit.ioc,
        ):
            best_crib_hit = hit
        if hit.lag == 1:
            top_l1_hits.append(hit)
            top_l1_hits.sort(
                key=lambda h: (h.inter_score / max(1, h.inter_total), h.crib_score, h.ioc),
                reverse=True,
            )
            if len(top_l1_hits) > 25:
                del top_l1_hits[25:]
        top_hits.append(hit)
        top_hits.sort(
            key=lambda h: (h.crib_score, h.inter_score / max(1, h.inter_total), h.ioc),
            reverse=True,
        )
        if len(top_hits) > 25:
            del top_hits[25:]

    for alph_name, alph in ALPHABETS.items():
        c_arr = text_to_arr(ct_text, alph)
        idx = {ch: i for i, ch in enumerate(alph)}
        p_crib_arr = np.array([idx[CRIB_CHARS[pos]] for pos in CRIB_POSITIONS], dtype=np.int16)
        cpos_arr = np.array(CRIB_POSITIONS, dtype=np.int32)

        for lag in range(1, 8):
            # --- 1) M1_diff, M2_sum, M3_diff2: Diff -> Poly (and algebraically Poly -> Diff) ---
            for mask_name in ("M1_diff", "M2_sum", "M3_diff2"):
                y_pos, y_vals = known_masked_cribs(mask_name, lag, alph)
                if len(y_pos) < 4:
                    continue
                c_at_y = c_arr[y_pos]
                for mode in MODES:
                    k_imp = implied_key_vals(c_at_y, y_vals, mode)
                    for period in range(1, 16):
                        tested += 1
                        score, key = best_periodic_key(y_pos, k_imp, period)
                        # Also count Poly -> Diff (same periodic key space by linearity)
                        tested += 1
                        if score >= len(y_pos) - 2 or score >= 14 or (len(top_hits) < 25):
                            y_dec = poly_decrypt(c_arr, key, mode)
                            pt, crib_sc = best_seed_plaintext(y_dec, mask_name, lag, alph)
                            record(
                                Hit(
                                    part="A",
                                    order="Diff->Poly (equiv Poly->Diff)",
                                    mask=mask_name,
                                    lag=lag,
                                    alphabet=alph_name,
                                    mode=mode,
                                    period=period,
                                    transposition="none",
                                    inter_score=score,
                                    inter_total=len(y_pos),
                                    crib_score=crib_sc,
                                    ioc=round(index_of_coincidence(pt), 5),
                                    key=arr_to_text(key, alph),
                                    plaintext=pt,
                                )
                            )

            # --- 2) M4_running_sum: Diff -> Poly AND Poly -> Diff ---
            # In BOTH orders for M4_running_sum(lag):
            #   Diff -> Poly (Vig): C[i] - C[i-lag] = P[i] + (K[i%p] - K[(i-lag)%p])
            #   Poly -> Diff (Vig): X[i] = C[i] - C[i-lag] = P[i] + K[i%p]
            # So D[i] = (C[i] - C[i-lag]) % 26 is known for ALL 24 crib positions (since 21 >= lag)!
            d_arr = np.zeros(N, dtype=np.int16)
            d_arr[lag:] = (c_arr[lag:] - c_arr[:-lag]) % 26
            d_at_crib = d_arr[cpos_arr]
            for mode in MODES:
                k_imp = implied_key_vals(d_at_crib, p_crib_arr, mode)
                for period in range(1, 16):
                    # Order 1: Poly -> M4_running_sum (unconstrained periodic key K)
                    tested += 1
                    score, key = best_periodic_key(cpos_arr, k_imp, period)
                    # Order 2: M4_running_sum -> Poly (periodic K' = diff_lag(K))
                    tested += 1
                    if score >= 16 or len(top_hits) < 25:
                        p_dec = poly_decrypt(d_arr, key, mode)
                        pt = arr_to_text(p_dec, alph)
                        crib_sc = check_cribs(pt)[0]
                        record(
                            Hit(
                                part="A",
                                order="Poly->M4 / M4->Poly",
                                mask="M4_running_sum",
                                lag=lag,
                                alphabet=alph_name,
                                mode=mode,
                                period=period,
                                transposition="none",
                                inter_score=score,
                                inter_total=24,
                                crib_score=crib_sc,
                                ioc=round(index_of_coincidence(pt), 5),
                                key=arr_to_text(key, alph),
                                plaintext=pt,
                            )
                        )

        # --- 3) Cross-alphabet Diff(A1) -> Poly(A2) and Poly(A2) -> M4(A1) ---
        other_name = "KRYPTOS" if alph_name == "STD" else "STD"
        other_alph = ALPHABETS[other_name]
        c_other = text_to_arr(ct_text, other_alph)
        idx_other = {ch: i for i, ch in enumerate(other_alph)}
        p_crib_other = np.array([idx_other[CRIB_CHARS[pos]] for pos in CRIB_POSITIONS], dtype=np.int16)

        for lag in range(1, 8):
            for mask_name in ("M1_diff", "M2_sum", "M3_diff2"):
                y_pos, y_vals_a1 = known_masked_cribs(mask_name, lag, alph)
                if len(y_pos) < 4:
                    continue
                # Convert Y characters from alph -> indices in other_alph
                y_vals_a2 = np.array([idx_other[alph[int(v)]] for v in y_vals_a1], dtype=np.int16)
                c_at_y = c_other[y_pos]
                for mode in MODES:
                    k_imp = implied_key_vals(c_at_y, y_vals_a2, mode)
                    for period in range(1, 16):
                        tested += 1
                        score, key = best_periodic_key(y_pos, k_imp, period)
                        if score >= len(y_pos) - 2 or score >= 14:
                            y_dec_a2 = poly_decrypt(c_other, key, mode)
                            y_chars = arr_to_text(y_dec_a2, other_alph)
                            y_dec_a1 = text_to_arr(y_chars, alph)
                            pt, crib_sc = best_seed_plaintext(y_dec_a1, mask_name, lag, alph)
                            record(
                                Hit(
                                    part="A",
                                    order=f"Diff({alph_name})->Poly({other_name})",
                                    mask=mask_name,
                                    lag=lag,
                                    alphabet=f"{alph_name}->{other_name}",
                                    mode=mode,
                                    period=period,
                                    transposition="none",
                                    inter_score=score,
                                    inter_total=len(y_pos),
                                    crib_score=crib_sc,
                                    ioc=round(index_of_coincidence(pt), 5),
                                    key=arr_to_text(key, other_alph),
                                    plaintext=pt,
                                )
                            )

            # Cross-alphabet Poly(other_alph) -> M4_running_sum(alph)
            d_arr_a1 = np.zeros(N, dtype=np.int16)
            d_arr_a1[lag:] = (c_arr[lag:] - c_arr[:-lag]) % 26
            x_chars = arr_to_text(d_arr_a1, alph)
            x_arr_a2 = text_to_arr(x_chars, other_alph)
            x_at_crib = x_arr_a2[cpos_arr]
            for mode in MODES:
                k_imp = implied_key_vals(x_at_crib, p_crib_other, mode)
                for period in range(1, 16):
                    tested += 1
                    score, key = best_periodic_key(cpos_arr, k_imp, period)
                    if score >= 16:
                        p_dec = poly_decrypt(x_arr_a2, key, mode)
                        pt = arr_to_text(p_dec, other_alph)
                        crib_sc = check_cribs(pt)[0]
                        record(
                            Hit(
                                part="A",
                                order=f"Poly({other_name})->M4({alph_name})",
                                mask="M4_running_sum",
                                lag=lag,
                                alphabet=f"{other_name}->{alph_name}",
                                mode=mode,
                                period=period,
                                transposition="none",
                                inter_score=score,
                                inter_total=24,
                                crib_score=crib_sc,
                                ioc=round(index_of_coincidence(pt), 5),
                                key=arr_to_text(key, other_alph),
                                plaintext=pt,
                            )
                        )

        # Cross-alphabet Poly(other_alph) -> M1_diff / M2_sum (alph, lag=1, all 26 seeds)
        for mask_name in ("M1_diff", "M2_sum"):
            for seed in range(26):
                x_a1 = mask_decrypt(c_arr, mask_name, lag=1, seeds=[seed])
                x_a2 = text_to_arr(arr_to_text(x_a1, alph), other_alph)
                x_at_crib = x_a2[cpos_arr]
                for mode in MODES:
                    k_imp = implied_key_vals(x_at_crib, p_crib_other, mode)
                    for period in range(1, 16):
                        tested += 1
                        score, key = best_periodic_key(cpos_arr, k_imp, period)
                        if score >= 18:
                            p_dec = poly_decrypt(x_a2, key, mode)
                            pt = arr_to_text(p_dec, other_alph)
                            crib_sc = check_cribs(pt)[0]
                            record(
                                Hit(
                                    part="A",
                                    order=f"Poly({other_name})->{mask_name}({alph_name},s={seed})",
                                    mask=mask_name,
                                    lag=1,
                                    alphabet=f"{other_name}->{alph_name}",
                                    mode=mode,
                                    period=period,
                                    transposition="none",
                                    inter_score=score,
                                    inter_total=24,
                                    crib_score=crib_sc,
                                    ioc=round(index_of_coincidence(pt), 5),
                                    key=arr_to_text(key, other_alph),
                                    plaintext=pt,
                                )
                            )

    return tested, top_hits, top_l1_hits, best_crib_hit


# ---------------------------------------------------------------------------
# Part B: Vectorized Scoring Helpers
# ---------------------------------------------------------------------------


def score_b1_vectorized(
    k_imp: np.ndarray,
    r_mat: np.ndarray,
    period: int,
    chunk: int = 2000,
) -> np.ndarray:
    """Exact max periodic consistency score for each row of k_imp (M, m) with residues r_mat (M, m)."""
    m_rows = k_imp.shape[0]
    out = np.empty(m_rows, dtype=np.uint8)
    for s in range(0, m_rows, chunk):
        e = min(s + chunk, m_rows)
        n_c = e - s
        r = r_mat[s:e]
        code = r.astype(np.uint16) * 26 + k_imp[s:e]
        eq = code[:, :, None] == code[:, None, :]
        cnt = eq.sum(axis=2, dtype=np.uint8)
        max_per_r = np.zeros((n_c, period), dtype=np.uint8)
        row_idx = np.broadcast_to(np.arange(n_c)[:, None], r.shape)
        np.maximum.at(max_per_r, (row_idx, r), cnt)
        out[s:e] = max_per_r.sum(axis=1, dtype=np.uint8)
    return out


def score_b2_vectorized(
    k_imp: np.ndarray,
    r_vec: np.ndarray,
    period: int,
) -> np.ndarray:
    """Exact max periodic consistency score when residue vector r_vec (m,) is shared across all rows."""
    m_rows = k_imp.shape[0]
    out = np.zeros(m_rows, dtype=np.uint8)
    for rv in range(period):
        cols = np.nonzero(r_vec == rv)[0]
        g = len(cols)
        if g == 0:
            continue
        if g == 1:
            out += 1
        elif g == 2:
            out += 1 + (k_imp[:, cols[0]] == k_imp[:, cols[1]]).astype(np.uint8)
        else:
            sub = k_imp[:, cols]
            eq = sub[:, :, None] == sub[:, None, :]
            out += eq.sum(axis=2, dtype=np.uint8).max(axis=1)
    return out


def exact_m4_score_single(
    k1: np.ndarray,
    r1: np.ndarray,
    k2: np.ndarray,
    r2: np.ndarray,
    period: int,
) -> tuple[int, int, list[int]]:
    """Exact max M4_running_sum score over all 26 cross-block offsets delta = (c2 - c1) % 26.

    Returns (best_score, best_delta, best_key_of_len_period).
    """
    best_sc = -1
    best_d = 0
    best_key = [0] * period
    r_all = np.concatenate([r1, r2])
    for d in range(26):
        k_all = np.concatenate([k1, (k2 - d) % 26])
        sc = 0
        key = [0] * period
        for rv in range(period):
            mask = r_all == rv
            if not np.any(mask):
                continue
            vals = k_all[mask]
            cnts = np.bincount(vals, minlength=26)
            bv = int(np.argmax(cnts))
            key[rv] = bv
            sc += int(cnts[bv])
        if sc > best_sc:
            best_sc = sc
            best_d = d
            best_key = key
    return best_sc, best_d, best_key


def score_m4_vectorized_ub(
    k1: np.ndarray,
    r1: np.ndarray,
    k2: np.ndarray,
    r2: np.ndarray,
    period: int,
    chunk: int = 2000,
) -> np.ndarray:
    """Guaranteed upper bound on exact M4_running_sum score across all rows."""
    m_rows = k1.shape[0]
    ub = np.empty(m_rows, dtype=np.uint8)
    for s in range(0, m_rows, chunk):
        e = min(s + chunk, m_rows)
        n_c = e - s
        rk1, kk1 = r1[s:e], k1[s:e]
        rk2, kk2 = r2[s:e], k2[s:e]

        # Max per residue in block 1
        c1 = rk1.astype(np.uint16) * 26 + kk1
        cnt1 = (c1[:, :, None] == c1[:, None, :]).sum(axis=2, dtype=np.uint8)
        m1 = np.zeros((n_c, period), dtype=np.uint8)
        np.maximum.at(m1, (np.broadcast_to(np.arange(n_c)[:, None], rk1.shape), rk1), cnt1)

        # Max per residue in block 2
        c2 = rk2.astype(np.uint16) * 26 + kk2
        cnt2 = (c2[:, :, None] == c2[:, None, :]).sum(axis=2, dtype=np.uint8)
        m2 = np.zeros((n_c, period), dtype=np.uint8)
        np.maximum.at(m2, (np.broadcast_to(np.arange(n_c)[:, None], rk2.shape), rk2), cnt2)

        base = np.maximum(m1, m2).sum(axis=1, dtype=np.uint16)
        sum_cap = m1.sum(axis=1, dtype=np.uint16) + m2.sum(axis=1, dtype=np.uint16)

        # Cross-block matching pairs per delta
        same_r = rk1[:, :, None] == rk2[:, None, :]
        ti, ai, bi = np.nonzero(same_r)
        if len(ti) > 0:
            diff = (kk2[ti, bi].astype(np.int16) - kk1[ti, ai].astype(np.int16)) % 26
            flat = ti * 26 + diff
            cnt_td = np.bincount(flat, minlength=n_c * 26).reshape(n_c, 26)
            cross_max = cnt_td.max(axis=1).astype(np.uint16)
        else:
            cross_max = np.zeros(n_c, dtype=np.uint16)

        ub[s:e] = np.minimum(sum_cap, base + cross_max).astype(np.uint8)
    return ub


def reconstruct_part_b_plaintext(
    c_arr: np.ndarray,
    perm: np.ndarray,
    inv_perm: np.ndarray,
    order: str,
    mask_name: str,
    mode: str,
    key: Sequence[int],
    alphabet: str,
) -> tuple[str, int]:
    """Decrypt C -> Y -> P for a Part B candidate and return (plaintext, crib_score)."""
    if order == "B1:Diff->Trans->Poly":
        # Encryption: Y = M(P); Z[j] = Y[perm[j]]; C[j] = Poly(Z[j], K[j%p])
        z_arr = poly_decrypt(c_arr, key, mode)
        y_arr = z_arr[inv_perm]
    elif order == "B2:Diff->Poly->Trans":
        # Encryption: Y = M(P); W[i] = Poly(Y[i], K[i%p]); C[j] = W[perm[j]]
        w_arr = c_arr[inv_perm]
        y_arr = poly_decrypt(w_arr, key, mode)
    else:
        raise ValueError(f"Unknown order: {order}")
    return best_seed_plaintext(y_arr, mask_name, lag=1, alphabet=alphabet)


def run_part_b(
    ct_text: str,
    labels: list[str],
    perms: np.ndarray,
    inv_perms: np.ndarray,
) -> tuple[int, list[Hit]]:
    n_trans = len(labels)
    tested = 0
    top_hits: list[Hit] = []

    def record(hit: Hit) -> None:
        top_hits.append(hit)
        top_hits.sort(
            key=lambda h: (h.inter_score / max(1, h.inter_total), h.crib_score, h.ioc),
            reverse=True,
        )
        if len(top_hits) > 25:
            del top_hits[25:]

    # Precompute J indices for M1/M2 (22 positions) and M4 (13 + 11 positions)
    pos_m12, _ = known_masked_cribs("M1_diff", 1, STD_ALPHABET)
    j_m12 = inv_perms[:, pos_m12]  # (n_trans, 22)
    j_b1 = inv_perms[:, np.array(BLOCK1_POS, dtype=np.int32)]  # (n_trans, 13)
    j_b2 = inv_perms[:, np.array(BLOCK2_POS, dtype=np.int32)]  # (n_trans, 11)

    # Precompute R matrices for periods 1..12
    r_m12_by_p = {p: (j_m12 % p).astype(np.uint8) for p in range(1, 13)}
    r_b1_by_p = {p: (j_b1 % p).astype(np.uint8) for p in range(1, 13)}
    r_b2_by_p = {p: (j_b2 % p).astype(np.uint8) for p in range(1, 13)}
    r_m12_fixed = {p: (pos_m12 % p).astype(np.uint8) for p in range(1, 13)}
    r_b1_fixed = {
        p: np.broadcast_to((np.array(BLOCK1_POS) % p).astype(np.uint8)[None, :], (n_trans, 13))
        for p in range(1, 13)
    }
    r_b2_fixed = {
        p: np.broadcast_to((np.array(BLOCK2_POS) % p).astype(np.uint8)[None, :], (n_trans, 11))
        for p in range(1, 13)
    }

    for alph_name, alph in ALPHABETS.items():
        c_arr = text_to_arr(ct_text, alph)
        c_u8 = c_arr.astype(np.uint8)
        idx = {ch: i for i, ch in enumerate(alph)}

        # ------------------------------------------------------------------
        # 1) M1_diff and M2_sum (L = 1, 22 exact known Y positions)
        # ------------------------------------------------------------------
        c_at_j_m12 = c_u8[j_m12]  # (n_trans, 22)
        for mask_name in ("M1_diff", "M2_sum"):
            _, y_vals = known_masked_cribs(mask_name, 1, alph)
            y_u8 = y_vals.astype(np.uint8)[None, :]

            # Vig and Var have identical consistency scores (k_var = -k_vig mod 26)
            k_vig = ((c_at_j_m12.astype(np.int16) - y_u8.astype(np.int16)) % 26).astype(np.uint8)
            k_beau = ((c_at_j_m12.astype(np.int16) + y_u8.astype(np.int16)) % 26).astype(np.uint8)

            for mode_group, k_mat in ((("vigenere", "variant"), k_vig), (("beaufort",), k_beau)):
                for period in range(1, 13):
                    for order, scores in (
                        ("B1:Diff->Trans->Poly", score_b1_vectorized(k_mat, r_m12_by_p[period], period)),
                        ("B2:Diff->Poly->Trans", score_b2_vectorized(k_mat, r_m12_fixed[period], period)),
                    ):
                        tested += n_trans * len(mode_group)
                        max_sc = int(scores.max())
                        # Evaluate top candidates (at least top 2 per config, or any >= 19)
                        if max_sc >= 19:
                            cand_idx = np.nonzero(scores >= max(19, max_sc - 1))[0][:10]
                        else:
                            cand_idx = np.array([int(np.argmax(scores))])

                        for ti in cand_idx:
                            ti_int = int(ti)
                            r_use = (
                                r_m12_by_p[period][ti_int]
                                if order.startswith("B1")
                                else r_m12_fixed[period]
                            )
                            for mode in mode_group:
                                kv = (
                                    ((-k_mat[ti_int].astype(np.int16)) % 26)
                                    if mode == "variant"
                                    else k_mat[ti_int].astype(np.int16)
                                )
                                sc_chk, key = best_periodic_key(r_use, kv, period)
                                pt, crib_sc = reconstruct_part_b_plaintext(
                                    c_arr,
                                    perms[ti_int],
                                    inv_perms[ti_int],
                                    order,
                                    mask_name,
                                    mode,
                                    key,
                                    alph,
                                )
                                record(
                                    Hit(
                                        part="B",
                                        order=order,
                                        mask=mask_name,
                                        lag=1,
                                        alphabet=alph_name,
                                        mode=mode,
                                        period=period,
                                        transposition=labels[ti_int],
                                        inter_score=sc_chk,
                                        inter_total=22,
                                        crib_score=crib_sc,
                                        ioc=round(index_of_coincidence(pt), 5),
                                        key=arr_to_text(key, alph),
                                        plaintext=pt,
                                    )
                                )

        # ------------------------------------------------------------------
        # 2) M4_running_sum (L = 1, 13 + 11 positions with 1 free delta)
        # ------------------------------------------------------------------
        # Inside Block 1 (21..33): Y[i] = c1 + S1[i], where S1[i] = sum_{21..i} P[j]
        # Inside Block 2 (63..73): Y[i] = c2 + S2[i], where S2[i] = sum_{63..i} P[j]
        s1 = np.cumsum([idx[CRIB_CHARS[p]] for p in BLOCK1_POS], dtype=np.int16) % 26
        s2 = np.cumsum([idx[CRIB_CHARS[p]] for p in BLOCK2_POS], dtype=np.int16) % 26
        c_b1 = c_u8[j_b1].astype(np.int16)
        c_b2 = c_u8[j_b2].astype(np.int16)

        k1_vig = ((c_b1 - s1[None, :]) % 26).astype(np.uint8)
        k2_vig = ((c_b2 - s2[None, :]) % 26).astype(np.uint8)
        k1_beau = ((c_b1 + s1[None, :]) % 26).astype(np.uint8)
        k2_beau = ((c_b2 + s2[None, :]) % 26).astype(np.uint8)

        for mode_group, k1_mat, k2_mat in (
            (("vigenere", "variant"), k1_vig, k2_vig),
            (("beaufort",), k1_beau, k2_beau),
        ):
            for period in range(1, 13):
                for order, r1_mat, r2_mat in (
                    ("B1:Diff->Trans->Poly", r_b1_by_p[period], r_b2_by_p[period]),
                    ("B2:Diff->Poly->Trans", r_b1_fixed[period], r_b2_fixed[period]),
                ):
                    tested += n_trans * len(mode_group)
                    ub = score_m4_vectorized_ub(k1_mat, r1_mat, k2_mat, r2_mat, period)
                    # Exact verification in descending order of upper bound until ub <= best_exact
                    order_idx = np.argsort(ub)[::-1]
                    best_exact = -1
                    top_exact: list[tuple[int, int, list[int]]] = []

                    for ti_raw in order_idx:
                        ti_int = int(ti_raw)
                        if int(ub[ti_int]) < best_exact and len(top_exact) >= 3:
                            break
                        sc_ex, _, key_ex = exact_m4_score_single(
                            k1_mat[ti_int].astype(np.int16),
                            r1_mat[ti_int],
                            k2_mat[ti_int].astype(np.int16),
                            r2_mat[ti_int],
                            period,
                        )
                        if sc_ex > best_exact:
                            best_exact = sc_ex
                        if sc_ex >= max(18, best_exact - 1) or len(top_exact) < 3:
                            top_exact.append((sc_ex, ti_int, key_ex))
                            top_exact.sort(key=lambda x: x[0], reverse=True)
                            if len(top_exact) > 5:
                                del top_exact[5:]
                        # Safety cap so we never scan too many tied low-ub items
                        if len(top_exact) >= 3 and int(ub[ti_int]) <= best_exact and best_exact < 21:
                            # Already guaranteed optimal exact score found!
                            break

                    for sc_ex, ti_int, key_ex in top_exact[:2]:
                        for mode in mode_group:
                            key_use = (
                                [(-v) % 26 for v in key_ex]
                                if mode == "variant"
                                else key_ex
                            )
                            pt, crib_sc = reconstruct_part_b_plaintext(
                                c_arr,
                                perms[ti_int],
                                inv_perms[ti_int],
                                order,
                                "M4_running_sum",
                                mode,
                                key_use,
                                alph,
                            )
                            record(
                                Hit(
                                    part="B",
                                    order=order,
                                    mask="M4_running_sum",
                                    lag=1,
                                    alphabet=alph_name,
                                    mode=mode,
                                    period=period,
                                    transposition=labels[ti_int],
                                    inter_score=sc_ex,
                                    inter_total=24,
                                    crib_score=crib_sc,
                                    ioc=round(index_of_coincidence(pt), 5),
                                    key=arr_to_text(key_use, alph),
                                    plaintext=pt,
                                )
                            )

    return tested, top_hits


# ---------------------------------------------------------------------------
# Synthetic Roundtrip Self-Tests
# ---------------------------------------------------------------------------


def run_self_tests(labels: list[str], perms: np.ndarray, inv_perms: np.ndarray) -> None:
    rng = np.random.default_rng(42)
    base_pt = list("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG" * 3)[:N]
    for pos, ch in CRIB_CHARS.items():
        base_pt[pos] = ch
    synth_pt = "".join(base_pt)
    assert check_cribs(synth_pt) == (24, 24)

    # 1. Invertibility of M1..M4 for lags 1..7 across both alphabets
    for alph in ALPHABETS.values():
        p_arr = text_to_arr(synth_pt, alph)
        for mask_name in ("M1_diff", "M2_sum", "M3_diff2", "M4_running_sum"):
            for lag in range(1, 8):
                n_seeds = 2 * lag if mask_name == "M3_diff2" else lag
                seeds = rng.integers(0, 26, size=n_seeds).tolist()
                y = mask_encrypt(p_arr, mask_name, lag=lag, seeds=seeds)
                p_back = mask_decrypt(y, mask_name, lag=lag, seeds=seeds)
                assert np.array_equal(p_arr, p_back), f"Roundtrip failed: {mask_name} L={lag}"

    # 2. Part A synthetic recovery tests
    # 2a. M1_diff(L=1) -> Vig(p=7, KRYPTOS)
    alph = KRYPTOS_ALPHABET
    p_arr = text_to_arr(synth_pt, alph)
    y = mask_encrypt(p_arr, "M1_diff", lag=1, seeds=[13])
    c = poly_encrypt(y, text_to_arr("KRYPTOS", alph), "vigenere")
    _, hits_a, _, _ = run_part_a(arr_to_text(c, alph))
    assert any(h.mask == "M1_diff" and h.lag == 1 and h.crib_score == 24 for h in hits_a), (
        f"Part A M1_diff recovery failed: top={hits_a[:3]}"
    )

    # 2b. Beau(p=5, STD) -> M4_running_sum(L=2)
    alph = STD_ALPHABET
    p_arr = text_to_arr(synth_pt, alph)
    x = poly_encrypt(p_arr, text_to_arr("CLOCK", alph), "beaufort")
    c = mask_encrypt(x, "M4_running_sum", lag=2, seeds=[7, 19])
    _, hits_a2, _, _ = run_part_a(arr_to_text(c, alph))
    assert any(h.mask == "M4_running_sum" and h.lag == 2 and h.crib_score == 24 for h in hits_a2), (
        f"Part A Poly->M4 recovery failed: top={hits_a2[:3]}"
    )

    # 3. Part B synthetic recovery tests (vectorized B1, B2, and M4)
    # 3a. M1_diff(L=1) -> ColTrans(w=6, fwd) -> Vig(p=7, KRYPTOS)
    t_idx = labels.index("col_w6_315042_fwd")
    alph = KRYPTOS_ALPHABET
    p_arr = text_to_arr(synth_pt, alph)
    y = mask_encrypt(p_arr, "M1_diff", lag=1, seeds=[11])
    z = y[perms[t_idx]]
    c = poly_encrypt(z, text_to_arr("PALIMPS", alph), "vigenere")
    pos_m12, y_vals = known_masked_cribs("M1_diff", 1, alph)
    j_m12 = inv_perms[:, pos_m12]
    k_vig = ((c[j_m12] - y_vals[None, :]) % 26).astype(np.uint8)
    sc_b1 = score_b1_vectorized(k_vig, (j_m12 % 7).astype(np.uint8), 7)
    assert int(sc_b1[t_idx]) == 22, f"Part B1 M1_diff score expected 22, got {sc_b1[t_idx]}"
    _, key_rec = best_periodic_key((j_m12[t_idx] % 7), k_vig[t_idx], 7)
    pt_rec, crib_rec = reconstruct_part_b_plaintext(
        c, perms[t_idx], inv_perms[t_idx], "B1:Diff->Trans->Poly", "M1_diff", "vigenere", key_rec, alph
    )
    assert crib_rec == 24 and pt_rec == synth_pt, f"Part B1 plaintext mismatch: crib={crib_rec}"

    # 3b. M2_sum(L=1) -> Beau(p=5, STD) -> ColTrans(w=5, inv)
    t_idx2 = labels.index("col_w5_24031_inv")
    alph = STD_ALPHABET
    p_arr = text_to_arr(synth_pt, alph)
    y = mask_encrypt(p_arr, "M2_sum", lag=1, seeds=[5])
    w = poly_encrypt(y, text_to_arr("BERLI", alph), "beaufort")
    c = w[perms[t_idx2]]
    pos_m12, y_vals = known_masked_cribs("M2_sum", 1, alph)
    j_m12 = inv_perms[:, pos_m12]
    k_beau = ((c[j_m12] + y_vals[None, :]) % 26).astype(np.uint8)
    sc_b2 = score_b2_vectorized(k_beau, (pos_m12 % 5).astype(np.uint8), 5)
    assert int(sc_b2[t_idx2]) == 22, f"Part B2 M2_sum score expected 22, got {sc_b2[t_idx2]}"

    # 3c. M4_running_sum(L=1) -> K3_98_7x14_end_cw90_fwd -> Vig(p=6, KRYPTOS)
    t_idx3 = labels.index("K3_98_7x14_end_cw90_fwd")
    alph = KRYPTOS_ALPHABET
    idx = {ch: i for i, ch in enumerate(alph)}
    p_arr = text_to_arr(synth_pt, alph)
    y = mask_encrypt(p_arr, "M4_running_sum", lag=1, seeds=[17])
    z = y[perms[t_idx3]]
    c = poly_encrypt(z, text_to_arr("SHADOW", alph), "vigenere")
    s1 = np.cumsum([idx[CRIB_CHARS[p]] for p in BLOCK1_POS], dtype=np.int16) % 26
    s2 = np.cumsum([idx[CRIB_CHARS[p]] for p in BLOCK2_POS], dtype=np.int16) % 26
    jb1 = inv_perms[:, np.array(BLOCK1_POS, dtype=np.int32)]
    jb2 = inv_perms[:, np.array(BLOCK2_POS, dtype=np.int32)]
    k1 = ((c[jb1] - s1[None, :]) % 26).astype(np.uint8)
    k2 = ((c[jb2] - s2[None, :]) % 26).astype(np.uint8)
    r1 = (jb1 % 6).astype(np.uint8)
    r2 = (jb2 % 6).astype(np.uint8)
    ub = score_m4_vectorized_ub(k1, r1, k2, r2, 6)
    assert int(ub[t_idx3]) == 24, f"Part B M4 UB expected 24, got {ub[t_idx3]}"
    sc_ex, _, key_ex = exact_m4_score_single(
        k1[t_idx3].astype(np.int16), r1[t_idx3], k2[t_idx3].astype(np.int16), r2[t_idx3], 6
    )
    assert sc_ex == 24, f"Part B M4 exact expected 24, got {sc_ex}"
    pt_rec, crib_rec = reconstruct_part_b_plaintext(
        c, perms[t_idx3], inv_perms[t_idx3], "B1:Diff->Trans->Poly", "M4_running_sum", "vigenere", key_ex, alph
    )
    assert crib_rec == 24 and pt_rec[1:] == synth_pt[1:], f"Part B M4 plaintext mismatch: crib={crib_rec}"


def main() -> None:
    t0 = time.perf_counter()
    labels, perms, inv_perms = build_all_transpositions(N)
    t_build = time.perf_counter() - t0
    print(f"[H75] Built {len(labels)} transpositions in {t_build:.3f}s")

    t_st0 = time.perf_counter()
    run_self_tests(labels, perms, inv_perms)
    print(f"[H75] All synthetic roundtrip & recovery self-tests PASSED in {time.perf_counter() - t_st0:.3f}s")

    t_a0 = time.perf_counter()
    tested_a, hits_a, hits_a_l1, best_crib_a = run_part_a(K4_CIPHERTEXT)
    t_a = time.perf_counter() - t_a0
    print(f"[H75] Part A completed: tested={tested_a:,} in {t_a:.3f}s")

    t_b0 = time.perf_counter()
    tested_b, hits_b = run_part_b(K4_CIPHERTEXT, labels, perms, inv_perms)
    t_b = time.perf_counter() - t_b0
    print(f"[H75] Part B completed: tested={tested_b:,} in {t_b:.3f}s")

    total_tested = tested_a + tested_b
    all_hits = hits_a + hits_a_l1 + hits_b + ([best_crib_a] if best_crib_a else [])
    best_by_crib = max(all_hits, key=lambda h: (h.crib_score, h.ioc))
    best_crib = best_by_crib.crib_score
    best_by_inter_a_l1 = hits_a_l1[0] if hits_a_l1 else None
    best_by_inter_b = hits_b[0] if hits_b else None
    total_time = time.perf_counter() - t0

    print("\n=== Top 5 Part A (by full crib) ===")
    for h in hits_a[:5]:
        print(
            f"  inter={h.inter_score}/{h.inter_total} crib={h.crib_score}/24 IoC={h.ioc:.5f} "
            f"| {h.order} {h.mask}(L={h.lag}) {h.alphabet} {h.mode} p={h.period} key={h.key}"
        )

    print("\n=== Top 5 Part A (L=1 strongly constrained) ===")
    for h in hits_a_l1[:5]:
        print(
            f"  inter={h.inter_score}/{h.inter_total} crib={h.crib_score}/24 IoC={h.ioc:.5f} "
            f"| {h.order} {h.mask}(L={h.lag}) {h.alphabet} {h.mode} p={h.period} key={h.key}"
        )

    print("\n=== Top 5 Part B ===")
    for h in hits_b[:5]:
        print(
            f"  inter={h.inter_score}/{h.inter_total} crib={h.crib_score}/24 IoC={h.ioc:.5f} "
            f"| {h.order} {h.mask} {h.alphabet} {h.mode} p={h.period} T={h.transposition} key={h.key}"
        )

    print(f"\n=== Summary ===")
    print(f"Total tested: {total_tested:,} (Part A: {tested_a:,}, Part B: {tested_b:,})")
    print(f"Best full crib: {best_crib}/24 | Best candidate IoC: {best_by_crib.ioc:.5f}")
    if best_by_inter_a_l1:
        print(
            f"Part A (L=1) best inter: {best_by_inter_a_l1.inter_score}/{best_by_inter_a_l1.inter_total} "
            f"(crib={best_by_inter_a_l1.crib_score}/24, IoC={best_by_inter_a_l1.ioc:.5f})"
        )
    if best_by_inter_b:
        print(
            f"Part B best inter: {best_by_inter_b.inter_score}/{best_by_inter_b.inter_total} "
            f"(crib={best_by_inter_b.crib_score}/24, IoC={best_by_inter_b.ioc:.5f})"
        )
    print(f"Total runtime: {total_time:.3f}s")

    # Save structured JSON summary
    out_path = Path(__file__).with_name("h75_differential_masking_results.json")
    payload = {
        "experiment": "H75",
        "total_tested": total_tested,
        "tested_part_a": tested_a,
        "tested_part_b": tested_b,
        "transpositions_count": len(labels),
        "crib_best": best_crib,
        "best_candidate_ioc": best_by_crib.ioc,
        "best_candidate": asdict(best_by_crib),
        "runtime_seconds": round(total_time, 3),
        "top_part_a": [asdict(h) for h in hits_a[:10]],
        "top_part_a_l1": [asdict(h) for h in hits_a_l1[:10]],
        "top_part_b": [asdict(h) for h in hits_b[:10]],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[H75] Saved results to {out_path}")


if __name__ == "__main__":
    main()
