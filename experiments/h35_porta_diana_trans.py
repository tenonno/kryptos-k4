"""Experiment H35: Fixed-Point-Free Ciphers (Porta / M-138-A / DIANA) x Transposition
& Padding-Removed Rectangular Transposition for Kryptos K4.

Parts:
  A. Porta (Standard & Reversed-Half) x Transposition
     - Columnar w=2..7 (all 5,912 perms, enc & dec) + Kryptos keywords w=8..14 + K3 matrix rotations
     - Both Sub->Trans and Trans->Sub, periods p=1..15, STD & KRYPTOS alphabets
     - Instant fixed-point-free (CT != PT) and opposite-half pruning + full crib_best scoring
  B. DIANA (P + C + K = 25 mod 26, general & fixed-point-free even-K) x Transposition
     and M-138-A (offset != 0, N=10..26: arbitrary strips consistency, single-alphabet
     non-zero-offset periodic, and Kryptos-keyword strip bank) x Transposition
  C. Padding-Removed Rectangular Transposition
     - Grids: 98=(7x14, 14x7), 99=(9x11, 11x9), 100=(10x10), 104=(8x13, 13x8), 105=(7x15, 15x7)
     - End & Start padding, route transpositions + columnar (exhaustive C=7, Kryptos keywords C=8..15)
     - Combined with periodic Vigenere, Beaufort, Variant Beaufort, and Porta (p=1..15, STD & KRYPTOS)
     - Tested under all 3 key-timing orders: Sub->Pad->Trans->Strip, Pad->Trans->Strip->Sub, Pad->Trans->Sub->Strip
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

# Ensure workspace root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence, monogram_log_likelihood

N_LEN = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_PT_CHARS = [CRIB_CHARS[int(i)] for i in CRIB_POS]
N_CRIBS = len(CRIB_POS)  # 24

KRYPTOS_KEYWORDS: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "SHADOW", "FORCES", "LUCID", "MEMORY", "VIRTUAL", "INVISIBLE",
    "DIGETAL", "INTERPRETATU", "IQLUSION", "DESPARATLY", "LAYERTWO",
    "SANBORN", "SCHEIDT", "LANGLEY", "WEBSTER", "CARTER", "TUTANKHAMUN",
    "MAGNETIC", "COMPASS", "CLOCK", "BERLIN", "NORTHEAST", "SOUTHEAST",
    "NORTHWEST", "SOUTHWEST", "UNDERGROUND", "SUBTLE", "SHADING",
    "ABSENCE", "LIGHT", "NUANCE", "ILLUSION", "TOTALLY", "POSITION",
    "LOCATION", "COORDINATES", "DEGREES", "MINUTES", "SECONDS",
    "LATITUDE", "LONGITUDE", "MERIDIAN", "EQUINOX", "SOLSTICE",
    "ANTIPODES", "HIRSHHORN", "SMITHSONIAN", "SCULPTURE", "COPPER",
    "GRANITE", "QUARTZ", "LODESTONE", "WHIRLPOOL", "CYRILLIC",
    "ENIGMA", "VIGENERE", "BEAUFORT", "PORTA", "DIANA", "M138A",
    "SEVENTYFOUR", "THIRTYEIGHT", "SEVENTYSEVEN", "WUNDERBAR",
    "ALEXANDERPLATZ", "WELTZEITUHR", "MENGENLEHREUHR", "CHECKPOINT",
    "CHARLIE", "COLDWAR", "ESPIONAGE", "INTELLIGENCE", "SECRET",
]


def _alpha_to_arr(text: str, alphabet: str) -> np.ndarray:
    mp = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([mp[ch] for ch in text], dtype=np.int32)


def keyword_to_col_order(kw: str, width: int) -> tuple[int, ...] | None:
    clean = "".join(c for c in kw.upper() if c in STD_ALPHABET)
    if len(clean) < width:
        return None
    sub = clean[:width]
    return tuple(sorted(range(width), key=lambda i: (sub[i], i)))


def columnar_enc_perm(n: int, order: tuple[int, ...]) -> np.ndarray:
    """Return perm such that CT[j] = PT[perm[j]] for incomplete columnar encryption."""
    w = len(order)
    perm = []
    for c in order:
        perm.extend(range(c, n, w))
    return np.array(perm, dtype=np.int32)


def invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=np.int32)
    return inv


def build_transposition_bank_AB() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build transposition bank for Parts A and B.

    Returns:
        names: list of length M
        enc_perms: (M, 97) int32 where CT[j] = M[enc_perms[m, j]]
        inv_perms: (M, 97) int32 where M[i] = CT[inv_perms[m, i]]
    """
    seen: set[bytes] = set()
    names: list[str] = []
    enc_list: list[np.ndarray] = []

    def add(name: str, perm: np.ndarray) -> None:
        key = perm.tobytes()
        if key not in seen:
            seen.add(key)
            names.append(name)
            enc_list.append(perm)

    # 1. All columnar permutations w = 2..7 (5,912 perms, both enc and dec)
    for w in range(2, 8):
        for order in itertools.permutations(range(w)):
            p_enc = columnar_enc_perm(N_LEN, order)
            tag = "".join(str(x) for x in order)
            add(f"col_w{w}_{tag}_enc", p_enc)
            add(f"col_w{w}_{tag}_dec", invert_perm(p_enc))

    # 2. Kryptos keywords for w = 8..14 (both enc and dec)
    for w in range(8, 15):
        used_orders: set[tuple[int, ...]] = set()
        # Natural / reversed / alternating orders
        for tag, order in [
            ("nat", tuple(range(w))),
            ("rev", tuple(range(w - 1, -1, -1))),
            ("even_odd", tuple(list(range(0, w, 2)) + list(range(1, w, 2)))),
            ("odd_even", tuple(list(range(1, w, 2)) + list(range(0, w, 2)))),
        ]:
            if order not in used_orders:
                used_orders.add(order)
                p_enc = columnar_enc_perm(N_LEN, order)
                add(f"col_w{w}_{tag}_enc", p_enc)
                add(f"col_w{w}_{tag}_dec", invert_perm(p_enc))
        for kw in KRYPTOS_KEYWORDS:
            order = keyword_to_col_order(kw, w)
            if order is not None and order not in used_orders:
                used_orders.add(order)
                p_enc = columnar_enc_perm(N_LEN, order)
                add(f"col_w{w}_{kw[:w]}_enc", p_enc)
                add(f"col_w{w}_{kw[:w]}_dec", invert_perm(p_enc))

    # 3. K3-style matrix rotations & route transpositions on 97-char grids (pad-stripped)
    grids_k3 = [
        (7, 14), (14, 7), (9, 11), (11, 9), (10, 10),
        (8, 13), (13, 8), (7, 15), (15, 7), (4, 25), (25, 4),
    ]
    for r, c in grids_k3:
        for pad_mode in ("end", "start"):
            for rname, perm, _ in generate_grid_routes(r, c, pad_mode):
                add(f"k3_{r}x{c}_{pad_mode}_{rname}_enc", perm)
                add(f"k3_{r}x{c}_{pad_mode}_{rname}_dec", invert_perm(perm))

    enc_perms = np.stack(enc_list, axis=0)
    inv_perms = np.stack([invert_perm(p) for p in enc_list], axis=0)
    return names, enc_perms, inv_perms


def generate_grid_routes(
    rows: int, cols: int, pad_mode: str = "end"
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Generate route permutations on an R x C grid with padding removed.

    Returns list of (name, perm_97, padded_out_pos_of_pt):
      - perm_97: length-97 array where CT[j] = PT[perm_97[j]]
      - padded_out_pos_of_pt: length-97 array giving the 0..(R*C-1) position in the
        transposed stream BEFORE removing nulls, for each plaintext index i in 0..96.
    """
    total = rows * cols
    pad = total - N_LEN
    grid = np.full((rows, cols), -1, dtype=np.int32)
    if pad_mode == "end":
        flat = np.concatenate([np.arange(N_LEN, dtype=np.int32), np.full(pad, -1, dtype=np.int32)])
    elif pad_mode == "start":
        flat = np.concatenate([np.full(pad, -1, dtype=np.int32), np.arange(N_LEN, dtype=np.int32)])
    else:
        raise ValueError(pad_mode)
    grid = flat.reshape((rows, cols))

    routes: dict[str, list[int]] = {}

    # Rotations and reflections
    routes["rot90_cw"] = np.rot90(grid, k=-1).ravel().tolist()
    routes["rot90_ccw"] = np.rot90(grid, k=1).ravel().tolist()
    routes["rot180"] = np.rot90(grid, k=2).ravel().tolist()
    routes["transpose"] = grid.T.ravel().tolist()
    routes["flip_lr"] = np.fliplr(grid).ravel().tolist()
    routes["flip_ud"] = np.flipud(grid).ravel().tolist()
    routes["transpose_flip_ud"] = np.flipud(grid.T).ravel().tolist()
    routes["transpose_flip_lr"] = np.fliplr(grid.T).ravel().tolist()

    # K3-style double rotation: rot90_cw -> reshape (rows, cols) -> rot90_cw
    g1 = np.rot90(grid, k=-1).ravel().reshape((rows, cols))
    routes["k3_dbl_cw"] = np.rot90(g1, k=-1).ravel().tolist()
    g2 = np.rot90(grid, k=1).ravel().reshape((rows, cols))
    routes["k3_dbl_ccw"] = np.rot90(g2, k=1).ravel().tolist()

    # Snake (boustrophedon) rows & cols
    s_row = []
    for r in range(rows):
        row = grid[r].tolist()
        s_row.extend(row if r % 2 == 0 else row[::-1])
    routes["snake_row"] = s_row

    s_col = []
    for c in range(cols):
        col = grid[:, c].tolist()
        s_col.extend(col if c % 2 == 0 else col[::-1])
    routes["snake_col"] = s_col

    # Spiral CW inward
    sp_cw = []
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            sp_cw.append(int(grid[top, c]))
        top += 1
        for r in range(top, bottom + 1):
            sp_cw.append(int(grid[r, right]))
        right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                sp_cw.append(int(grid[bottom, c]))
            bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                sp_cw.append(int(grid[r, left]))
            left += 1
    routes["spiral_cw_in"] = sp_cw
    routes["spiral_cw_out"] = sp_cw[::-1]

    # Spiral CCW inward (down left col first)
    sp_ccw = []
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    while top <= bottom and left <= right:
        for r in range(top, bottom + 1):
            sp_ccw.append(int(grid[r, left]))
        left += 1
        for c in range(left, right + 1):
            sp_ccw.append(int(grid[bottom, c]))
        bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                sp_ccw.append(int(grid[r, right]))
            right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                sp_ccw.append(int(grid[top, c]))
            top += 1
    routes["spiral_ccw_in"] = sp_ccw
    routes["spiral_ccw_out"] = sp_ccw[::-1]

    # Diagonals
    diag1 = []
    for s in range(rows + cols - 1):
        for r in range(max(0, s - cols + 1), min(rows, s + 1)):
            diag1.append(int(grid[r, s - r]))
    routes["diag_tl_br"] = diag1

    diag2 = []
    for d in range(-(cols - 1), rows):
        for r in range(max(0, d), min(rows, cols + d)):
            diag2.append(int(grid[r, r - d]))
    routes["diag_tr_bl"] = diag2

    out: list[tuple[str, np.ndarray, np.ndarray]] = []
    for rname, seq in routes.items():
        perm_97 = np.array([x for x in seq if x >= 0], dtype=np.int32)
        padded_pos = np.empty(N_LEN, dtype=np.int32)
        for out_idx, val in enumerate(seq):
            if val >= 0:
                padded_pos[val] = out_idx
        out.append((rname, perm_97, padded_pos))
    return out


def score_periodic_vectorized(
    k_vals: np.ndarray,
    valid_mask: np.ndarray,
    coset_pos: np.ndarray,
    period: int,
    k_size: int,
) -> np.ndarray:
    """Compute exact max consistent crib count (out of 24) for each of M transpositions.

    Args:
        k_vals: (M, 24) int32 in [0, k_size - 1]
        valid_mask: (M, 24) bool (True if crib pair is valid for this cipher)
        coset_pos: (24,) or (M, 24) int32 position indices whose mod `period` gives coset
        period: int in 1..15
        k_size: int (13 for Porta, 26 for DIANA/Vig/Beau)
    Returns:
        scores: (M,) int32 best possible crib match count in 0..24
    """
    m = k_vals.shape[0]
    if m == 0:
        return np.empty(0, dtype=np.int32)
    stride = period * k_size
    if coset_pos.ndim == 1:
        cosets = np.broadcast_to((coset_pos % period)[None, :], (m, N_CRIBS))
    else:
        cosets = coset_pos % period
    row_offsets = (np.arange(m, dtype=np.int64) * stride)[:, None]
    flat_idx = row_offsets + cosets.astype(np.int64) * k_size + k_vals.astype(np.int64)
    if np.all(valid_mask):
        counts = np.bincount(flat_idx.ravel(), minlength=m * stride)
    else:
        counts = np.bincount(flat_idx[valid_mask], minlength=m * stride)
    counts = counts.reshape((m, period, k_size))
    return counts.max(axis=2).sum(axis=1).astype(np.int32)


def recover_best_key_and_decrypt(
    enc_perm: np.ndarray,
    alphabet: str,
    period: int,
    cipher_mode: str,
    order_mode: str,
    padded_pos: np.ndarray | None = None,
) -> tuple[str, list[int], int, float]:
    """Reconstruct best periodic key for a winning (transposition, cipher, period),
    decrypt all 97 chars, and return (plaintext, key, crib_matches, ioc).
    """
    inv_perm = invert_perm(enc_perm)
    ct_arr = _alpha_to_arr(K4_CIPHERTEXT, alphabet)
    pt_crib = _alpha_to_arr("".join(CRIB_PT_CHARS), alphabet)

    # Mapped ciphertext values for each plaintext index i in 0..96
    c_for_p = ct_arr[inv_perm]

    # Key index for each plaintext index i in 0..96
    if order_mode == "Sub->Trans":
        key_idx_all = np.arange(N_LEN, dtype=np.int32) % period
    elif order_mode == "Trans->Sub":
        key_idx_all = inv_perm % period
    elif order_mode == "Pad->Trans->Sub->Strip":
        assert padded_pos is not None
        key_idx_all = padded_pos % period
    else:
        raise ValueError(order_mode)

    k_size = 13 if cipher_mode.startswith("porta") else 26
    # Determine allowed keys
    if cipher_mode == "diana_even":
        allowed_keys = list(range(0, 26, 2))
    elif cipher_mode == "m138a_single":
        allowed_keys = list(range(1, 26))
    else:
        allowed_keys = list(range(k_size))

    # Recover best key per coset from cribs
    key = [allowed_keys[0]] * period
    crib_key_idx = key_idx_all[CRIB_POS]
    c_crib = c_for_p[CRIB_POS]

    def dec_char(c_val: int, k_val: int) -> int:
        if cipher_mode == "porta_std":
            return (13 + (c_val + k_val) % 13) if c_val < 13 else ((c_val - 13 - k_val) % 13)
        elif cipher_mode == "porta_rev":
            return (13 + (k_val - c_val) % 13) if c_val < 13 else ((k_val - (c_val - 13)) % 13)
        elif cipher_mode in ("diana", "diana_even"):
            return (25 - c_val - k_val) % 26
        elif cipher_mode in ("vigenere", "m138a_single"):
            return (c_val - k_val) % 26
        elif cipher_mode == "beaufort":
            return (k_val - c_val) % 26
        elif cipher_mode == "variant":
            return (c_val + k_val) % 26
        else:
            raise ValueError(cipher_mode)

    for r in range(period):
        mask = crib_key_idx == r
        if np.any(mask):
            p_sub = pt_crib[mask]
            c_sub = c_crib[mask]
            best_k = allowed_keys[0]
            best_cnt = -1
            for kv in allowed_keys:
                cnt = sum(1 for pv, cv in zip(p_sub, c_sub) if dec_char(int(cv), kv) == int(pv))
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_k = kv
            key[r] = best_k
        else:
            # Fill unconstrained coset by English monogram log-likelihood
            pos_r = np.where(key_idx_all == r)[0]
            if len(pos_r) > 0:
                best_k = allowed_keys[0]
                best_ll = -1e9
                for kv in allowed_keys:
                    chars = "".join(alphabet[dec_char(int(c_for_p[i]), kv)] for i in pos_r)
                    ll = monogram_log_likelihood(chars)
                    if ll > best_ll:
                        best_ll = ll
                        best_k = kv
                key[r] = best_k

    pt_chars = [
        alphabet[dec_char(int(c_for_p[i]), key[int(key_idx_all[i])])]
        for i in range(N_LEN)
    ]
    pt_str = "".join(pt_chars)
    matches, _ = check_cribs(pt_str)
    ioc = index_of_coincidence(pt_str)
    return pt_str, key, matches, ioc


# ============================================================================
# PART A: Porta x Transposition
# ============================================================================
def run_part_a(
    names: list[str],
    enc_perms: np.ndarray,
    inv_perms: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    m_total = len(names)
    mapped_cribs = inv_perms[:, CRIB_POS]  # (M, 24)

    # Fixed-point-free check (independent of alphabet!)
    ct_std = _alpha_to_arr(K4_CIPHERTEXT, STD_ALPHABET)
    pt_std = _alpha_to_arr("".join(CRIB_PT_CHARS), STD_ALPHABET)
    c_std_cribs = ct_std[mapped_cribs]
    fp_free_mask = np.all(c_std_cribs != pt_std[None, :], axis=1)
    fp_free_idx = np.where(fp_free_mask)[0]
    m_fp = len(fp_free_idx)

    best = {"score": -1}
    total_tested = 0
    exact_24 = 0
    opp_half_24_counts: dict[str, int] = {}

    for alpha_name, alpha in [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]:
        ct_arr = _alpha_to_arr(K4_CIPHERTEXT, alpha)
        pt_arr = _alpha_to_arr("".join(CRIB_PT_CHARS), alpha)
        c_fp = ct_arr[mapped_cribs[fp_free_idx]]  # (M_fp, 24)
        p_b = pt_arr[None, :]  # (1, 24)

        opp_half = (c_fp < 13) != (p_b < 13)
        opp_24 = int(np.sum(np.all(opp_half, axis=1)))
        opp_half_24_counts[alpha_name] = opp_24

        # Standard Porta key recovery:
        # if p < 13 and c >= 13: k = (c - 13 - p) % 13
        # if p >= 13 and c < 13: k = (p - 13 - c) % 13
        k_std = np.where(p_b < 13, (c_fp - 13 - p_b) % 13, (p_b - 13 - c_fp) % 13)
        # Reversed-half Porta key recovery: k = (p + c - 13) % 13
        k_rev = (p_b + c_fp - 13) % 13

        for variant_name, k_mat in [("porta_std", k_std), ("porta_rev", k_rev)]:
            for order_mode in ("Sub->Trans", "Trans->Sub"):
                coset_pos = CRIB_POS if order_mode == "Sub->Trans" else mapped_cribs[fp_free_idx]
                for p in range(1, 16):
                    # Count all M_total transpositions as logically tested (fp-pruned ones guaranteed < 24)
                    total_tested += m_total
                    scores = score_periodic_vectorized(k_mat, opp_half, coset_pos, p, 13)
                    max_idx_local = int(np.argmax(scores))
                    max_sc = int(scores[max_idx_local])
                    exact_24 += int(np.sum(scores == 24))
                    if max_sc > best["score"]:
                        global_idx = int(fp_free_idx[max_idx_local])
                        best = {
                            "score": max_sc,
                            "trans_idx": global_idx,
                            "trans_name": names[global_idx],
                            "alpha_name": alpha_name,
                            "alpha": alpha,
                            "variant": variant_name,
                            "order": order_mode,
                            "period": p,
                        }

    pt, key, verified_cribs, ioc = recover_best_key_and_decrypt(
        enc_perms[best["trans_idx"]],
        best["alpha"],
        best["period"],
        best["variant"],
        best["order"],
    )
    elapsed = time.perf_counter() - t0
    return {
        "part": "A_Porta",
        "m_trans": m_total,
        "m_fp_free": m_fp,
        "opp_half_24": opp_half_24_counts,
        "tested": total_tested,
        "exact_24": exact_24,
        "crib_best": verified_cribs,
        "ioc": ioc,
        "best_meta": {
            "trans": best["trans_name"],
            "alpha": best["alpha_name"],
            "variant": best["variant"],
            "order": best["order"],
            "period": best["period"],
            "key": key,
            "pt_preview": pt[:45] + "...",
        },
        "elapsed": elapsed,
    }


# ============================================================================
# PART B1: DIANA x Transposition
# ============================================================================
def run_part_b1_diana(
    names: list[str],
    enc_perms: np.ndarray,
    inv_perms: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    m_total = len(names)
    mapped_cribs = inv_perms[:, CRIB_POS]  # (M, 24)
    all_true = np.ones((m_total, N_CRIBS), dtype=bool)

    best = {"score": -1}
    best_fpf = {"score": -1}
    total_tested = 0
    exact_24 = 0
    exact_24_fpf = 0

    for alpha_name, alpha in [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]:
        ct_arr = _alpha_to_arr(K4_CIPHERTEXT, alpha)
        pt_arr = _alpha_to_arr("".join(CRIB_PT_CHARS), alpha)
        c_all = ct_arr[mapped_cribs]  # (M, 24)
        p_b = pt_arr[None, :]
        # DIANA: P + C + K = 25 (mod 26) => K = (25 - P - C) % 26
        k_all = (25 - p_b - c_all) % 26
        even_mask = (k_all % 2) == 0  # Fixed-point-free DIANA (K even => 2P+K != 25 mod 26)

        for order_mode in ("Sub->Trans", "Trans->Sub"):
            coset_pos = CRIB_POS if order_mode == "Sub->Trans" else mapped_cribs
            for p in range(1, 16):
                # 1. General DIANA (K in 0..25)
                total_tested += m_total
                scores = score_periodic_vectorized(k_all, all_true, coset_pos, p, 26)
                idx = int(np.argmax(scores))
                sc = int(scores[idx])
                exact_24 += int(np.sum(scores == 24))
                if sc > best["score"]:
                    best = {
                        "score": sc,
                        "trans_idx": idx,
                        "trans_name": names[idx],
                        "alpha_name": alpha_name,
                        "alpha": alpha,
                        "variant": "diana",
                        "order": order_mode,
                        "period": p,
                    }

                # 2. Fixed-point-free DIANA (K even)
                total_tested += m_total
                scores_e = score_periodic_vectorized(k_all // 2, even_mask, coset_pos, p, 13)
                idx_e = int(np.argmax(scores_e))
                sc_e = int(scores_e[idx_e])
                exact_24_fpf += int(np.sum(scores_e == 24))
                if sc_e > best_fpf["score"]:
                    best_fpf = {
                        "score": sc_e,
                        "trans_idx": idx_e,
                        "trans_name": names[idx_e],
                        "alpha_name": alpha_name,
                        "alpha": alpha,
                        "variant": "diana_even",
                        "order": order_mode,
                        "period": p,
                    }

    pt, key, verified_cribs, ioc = recover_best_key_and_decrypt(
        enc_perms[best["trans_idx"]],
        best["alpha"],
        best["period"],
        best["variant"],
        best["order"],
    )
    pt_e, key_e, verified_cribs_e, ioc_e = recover_best_key_and_decrypt(
        enc_perms[best_fpf["trans_idx"]],
        best_fpf["alpha"],
        best_fpf["period"],
        best_fpf["variant"],
        best_fpf["order"],
    )
    elapsed = time.perf_counter() - t0
    return {
        "part": "B1_DIANA",
        "tested": total_tested,
        "exact_24": exact_24,
        "exact_24_fpf": exact_24_fpf,
        "crib_best": verified_cribs,
        "ioc": ioc,
        "crib_best_fpf": verified_cribs_e,
        "ioc_fpf": ioc_e,
        "best_meta": {
            "trans": best["trans_name"],
            "alpha": best["alpha_name"],
            "order": best["order"],
            "period": best["period"],
            "key": "".join(best["alpha"][k] for k in key),
            "pt_preview": pt[:45] + "...",
        },
        "best_fpf_meta": {
            "trans": best_fpf["trans_name"],
            "alpha": best_fpf["alpha_name"],
            "order": best_fpf["order"],
            "period": best_fpf["period"],
            "key": "".join(best_fpf["alpha"][k] for k in key_e),
            "pt_preview": pt_e[:45] + "...",
        },
        "elapsed": elapsed,
    }


# ============================================================================
# PART B2: M-138-A (offset != 0, N = 10..26) x Transposition
# ============================================================================
def _check_m138a_arbitrary_strips(
    c_fp: np.ndarray,
    pt_arr: np.ndarray,
    pos_fp: np.ndarray,
    n_strips: int,
) -> tuple[int, int, int]:
    """Check how many fixed-point-free transpositions are consistent with an arbitrary
    M-138-A strip cipher of N strips for cycle lengths L_d in {2 (d=13), 13 (d even), 26 (d odd)}.
    Returns (count_L2, count_L13, count_L26).
    """
    m_fp = c_fp.shape[0]
    pt_list = pt_arr.tolist()
    c_list = c_fp.tolist()
    static_cosets = pos_fp.ndim == 1
    if static_cosets:
        cosets_fixed = (pos_fp % n_strips).tolist()
        # Group indices by coset (only cosets with >= 2 cribs constrain arbitrary strips)
        groups: list[list[int]] = [[] for _ in range(n_strips)]
        for idx, r in enumerate(cosets_fixed):
            groups[r].append(idx)
        active_groups = [g for g in groups if len(g) >= 2]
        if not active_groups:
            return m_fp, m_fp, m_fp
    else:
        cosets_mat = (pos_fp % n_strips).tolist()

    cnt_2 = 0
    cnt_13 = 0
    cnt_26 = 0

    for m in range(m_fp):
        cm = c_list[m]
        if static_cosets:
            iter_groups = active_groups
        else:
            gdict: dict[int, list[int]] = {}
            for idx, r in enumerate(cosets_mat[m]):
                gdict.setdefault(r, []).append(idx)
            iter_groups = [g for g in gdict.values() if len(g) >= 2]

        ok_bij = True
        ok_2 = True
        ok_13 = True
        ok_26 = True

        for grp in iter_groups:
            fwd: dict[int, int] = {}
            rev: dict[int, int] = {}
            for idx in grp:
                p = pt_list[idx]
                c = cm[idx]
                if p in fwd:
                    if fwd[p] != c:
                        ok_bij = False
                        break
                else:
                    if c in rev:
                        ok_bij = False
                        break
                    fwd[p] = c
                    rev[c] = p
            if not ok_bij:
                break

            # Cycle length checks on directed partial bijection fwd
            if ok_2:
                # L_d = 2 requires every edge p->c to allow c->p (no path p->c->x with x!=p)
                for p, c in fwd.items():
                    if c in fwd and fwd[c] != p:
                        ok_2 = False
                        break
            if ok_13 or ok_26:
                # Check if any closed cycle exists of length < 13 or < 26
                visited: set[int] = set()
                for start in fwd:
                    if start in visited:
                        continue
                    cur = start
                    step = 0
                    path: dict[int, int] = {}
                    while cur in fwd and cur not in path:
                        path[cur] = step
                        visited.add(cur)
                        cur = fwd[cur]
                        step += 1
                    if cur in path:
                        cyc_len = step - path[cur]
                        if cyc_len < 13:
                            ok_13 = False
                        if cyc_len < 26:
                            ok_26 = False

        if ok_bij:
            if ok_2:
                cnt_2 += 1
            if ok_13:
                cnt_13 += 1
            if ok_26:
                cnt_26 += 1

    return cnt_2, cnt_13, cnt_26


def run_part_b2_m138a(
    names: list[str],
    enc_perms: np.ndarray,
    inv_perms: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    m_total = len(names)
    mapped_cribs = inv_perms[:, CRIB_POS]  # (M, 24)

    ct_std = _alpha_to_arr(K4_CIPHERTEXT, STD_ALPHABET)
    pt_std = _alpha_to_arr("".join(CRIB_PT_CHARS), STD_ALPHABET)
    c_std_all = ct_std[mapped_cribs]
    fp_free_mask = np.all(c_std_all != pt_std[None, :], axis=1)
    fp_free_idx = np.where(fp_free_mask)[0]
    m_fp = len(fp_free_idx)
    c_fp_std = c_std_all[fp_free_idx]

    total_tested = 0

    # --- B2-i: Single-alphabet M-138-A (per-strip offset d_s in 1..25, p=1..15, STD & KRYPTOS) ---
    best_single = {"score": -1}
    exact_24_single = 0
    for alpha_name, alpha in [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]:
        ct_arr = _alpha_to_arr(K4_CIPHERTEXT, alpha)
        pt_arr = _alpha_to_arr("".join(CRIB_PT_CHARS), alpha)
        c_fp = ct_arr[mapped_cribs[fp_free_idx]]
        k_fp = (c_fp - pt_arr[None, :]) % 26
        nonzero = k_fp != 0
        for order_mode in ("Sub->Trans", "Trans->Sub"):
            coset_pos = CRIB_POS if order_mode == "Sub->Trans" else mapped_cribs[fp_free_idx]
            for p in range(1, 16):
                total_tested += m_total
                scores = score_periodic_vectorized(k_fp, nonzero, coset_pos, p, 26)
                idx_l = int(np.argmax(scores))
                sc = int(scores[idx_l])
                exact_24_single += int(np.sum(scores == 24))
                if sc > best_single["score"]:
                    g_idx = int(fp_free_idx[idx_l])
                    best_single = {
                        "score": sc,
                        "trans_idx": g_idx,
                        "trans_name": names[g_idx],
                        "alpha_name": alpha_name,
                        "alpha": alpha,
                        "order": order_mode,
                        "period": p,
                    }

    pt_s, key_s, cribs_s, ioc_s = recover_best_key_and_decrypt(
        enc_perms[best_single["trans_idx"]],
        best_single["alpha"],
        best_single["period"],
        "m138a_single",
        best_single["order"],
    )

    # --- B2-ii: Kryptos-keyword strip bank M-138-A (26 distinct strips, N=10..26, d=1..25) ---
    strip_kws = KRYPTOS_KEYWORDS[:26]
    strip_alphas = [make_keyed_alphabet(kw) for kw in strip_kws]
    # Precompute enc_table[s, d, p_std] -> c_std for s in 0..25, d in 1..25
    enc_table = np.empty((26, 25, 26), dtype=np.int32)
    dec_table = np.empty((26, 25, 26), dtype=np.int32)
    for s, sa in enumerate(strip_alphas):
        s_to_std = np.array([ord(ch) - 65 for ch in sa], dtype=np.int32)
        std_to_s = np.empty(26, dtype=np.int32)
        std_to_s[s_to_std] = np.arange(26, dtype=np.int32)
        for di, d in enumerate(range(1, 26)):
            enc_table[s, di] = s_to_std[(std_to_s + d) % 26]
            dec_table[s, di] = s_to_std[(std_to_s - d) % 26]

    best_bank = {"score": -1}
    exact_24_bank = 0
    for order_mode in ("Sub->Trans", "Trans->Sub"):
        for n_strips in range(10, 27):
            if order_mode == "Sub->Trans":
                strips_crib = CRIB_POS % n_strips  # (24,)
                # expected_c[d_idx, k] = enc_table[strips_crib[k], d_idx, pt_std[k]]
                exp_c = enc_table[strips_crib[None, :], np.arange(25)[:, None], pt_std[None, :]]  # (25, 24)
                # Compare against c_fp_std (M_fp, 24)
                # Shape (M_fp, 25): matches per (trans, d)
                # Chunked to keep RAM tiny
                for d_idx in range(25):
                    total_tested += m_total
                    sc_vec = np.sum(c_fp_std == exp_c[d_idx][None, :], axis=1)
                    idx_l = int(np.argmax(sc_vec))
                    sc = int(sc_vec[idx_l])
                    exact_24_bank += int(np.sum(sc_vec == 24))
                    if sc > best_bank["score"]:
                        g_idx = int(fp_free_idx[idx_l])
                        best_bank = {
                            "score": sc,
                            "trans_idx": g_idx,
                            "trans_name": names[g_idx],
                            "order": order_mode,
                            "n_strips": n_strips,
                            "offset": d_idx + 1,
                        }
            else:
                strips_mat = mapped_cribs[fp_free_idx] % n_strips  # (M_fp, 24)
                for d_idx in range(25):
                    total_tested += m_total
                    exp_c = enc_table[strips_mat, d_idx, pt_std[None, :]]  # (M_fp, 24)
                    sc_vec = np.sum(c_fp_std == exp_c, axis=1)
                    idx_l = int(np.argmax(sc_vec))
                    sc = int(sc_vec[idx_l])
                    exact_24_bank += int(np.sum(sc_vec == 24))
                    if sc > best_bank["score"]:
                        g_idx = int(fp_free_idx[idx_l])
                        best_bank = {
                            "score": sc,
                            "trans_idx": g_idx,
                            "trans_name": names[g_idx],
                            "order": order_mode,
                            "n_strips": n_strips,
                            "offset": d_idx + 1,
                        }

    # Decrypt best_bank candidate
    inv_b = inv_perms[best_bank["trans_idx"]]
    c_for_p = ct_std[inv_b]
    ns_b = best_bank["n_strips"]
    d_b = best_bank["offset"] - 1
    if best_bank["order"] == "Sub->Trans":
        s_all = np.arange(N_LEN, dtype=np.int32) % ns_b
    else:
        s_all = inv_b % ns_b
    pt_bank = "".join(STD_ALPHABET[int(dec_table[s_all[i], d_b, c_for_p[i]])] for i in range(N_LEN))
    cribs_bank, _ = check_cribs(pt_bank)
    ioc_bank = index_of_coincidence(pt_bank)

    # --- B2-iii: Arbitrary unknown-strip M-138-A structural consistency (N = 10..26) ---
    arb_summary: dict[str, dict[int, tuple[int, int, int]]] = {"Sub->Trans": {}, "Trans->Sub": {}}
    for n_strips in (10, 12, 15, 20, 25, 26):
        total_tested += m_total * 2
        arb_summary["Sub->Trans"][n_strips] = _check_m138a_arbitrary_strips(
            c_fp_std, pt_std, CRIB_POS, n_strips
        )
        arb_summary["Trans->Sub"][n_strips] = _check_m138a_arbitrary_strips(
            c_fp_std, pt_std, mapped_cribs[fp_free_idx], n_strips
        )

    elapsed = time.perf_counter() - t0
    best_overall_cribs = max(cribs_s, cribs_bank)
    best_overall_ioc = ioc_s if cribs_s >= cribs_bank else ioc_bank
    return {
        "part": "B2_M138A",
        "tested": total_tested,
        "exact_24_single": exact_24_single,
        "exact_24_bank": exact_24_bank,
        "crib_best": best_overall_cribs,
        "ioc": best_overall_ioc,
        "single_best": {
            "cribs": cribs_s,
            "ioc": ioc_s,
            "trans": best_single["trans_name"],
            "alpha": best_single["alpha_name"],
            "order": best_single["order"],
            "period": best_single["period"],
            "key": "".join(best_single["alpha"][k] for k in key_s),
        },
        "bank_best": {
            "cribs": cribs_bank,
            "ioc": ioc_bank,
            "trans": best_bank["trans_name"],
            "order": best_bank["order"],
            "n_strips": best_bank["n_strips"],
            "offset": best_bank["offset"],
        },
        "arb_survivors_L2_L13_L26": arb_summary,
        "elapsed": elapsed,
    }


# ============================================================================
# PART C: Padding-Removed Rectangular Transposition x Periodic Polyalphabetic
# ============================================================================
def build_transposition_bank_C() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Build padding-removed rectangular transposition bank.

    Returns:
        names: list of length M
        enc_perms: (M, 97) int32
        inv_perms: (M, 97) int32
        padded_pos_all: (M, 97) int32 (position in padded transposed stream before null removal)
    """
    seen: set[bytes] = set()
    names: list[str] = []
    enc_list: list[np.ndarray] = []
    padpos_list: list[np.ndarray] = []

    def add(name: str, perm: np.ndarray, padpos: np.ndarray) -> None:
        # Deduplicate on (perm, padpos) pair
        key = perm.tobytes() + padpos.tobytes()
        if key not in seen:
            seen.add(key)
            names.append(name)
            enc_list.append(perm)
            padpos_list.append(padpos)

    rects = [
        (7, 14), (14, 7),
        (9, 11), (11, 9),
        (10, 10),
        (8, 13), (13, 8),
        (7, 15), (15, 7),
    ]

    # 1. All route transpositions on all 9 rectangles x {end, start} padding
    for r, c in rects:
        for pad_mode in ("end", "start"):
            for rname, perm, padpos in generate_grid_routes(r, c, pad_mode):
                add(f"rect_{r}x{c}_{pad_mode}_{rname}", perm, padpos)
                # Also inverse route (using inv_perm, with padpos = inv_perm)
                inv_p = invert_perm(perm)
                add(f"rect_{r}x{c}_{pad_mode}_{rname}_inv", inv_p, inv_p)

    # 2. Columnar transpositions on padded rectangles:
    #    - For C = 7 ((14,7) and (15,7)): exhaustive all 7! = 5,040 orders with START padding
    #      (Note: END padding on (14,7)/(15,7) is identical to standard w=7 incomplete columnar,
    #       which we also include once on (14,7) end-padding with padded_pos!)
    for r, c in [(14, 7), (15, 7)]:
        total = r * c
        pad = total - N_LEN
        for pad_mode in ("start", "end"):
            if (r, c) == (15, 7) and pad_mode == "end":
                # Same stripped perm as (14,7) end, but padded_pos differs because of row 14 nulls!
                pass
            if pad_mode == "end":
                flat = np.concatenate([np.arange(N_LEN, dtype=np.int32), np.full(pad, -1, dtype=np.int32)])
            else:
                flat = np.concatenate([np.full(pad, -1, dtype=np.int32), np.arange(N_LEN, dtype=np.int32)])
            grid = flat.reshape((r, c))
            # Precompute column slices
            cols_arr = [grid[:, col] for col in range(c)]
            for order in itertools.permutations(range(c)):
                seq = np.concatenate([cols_arr[col] for col in order])
                valid = seq >= 0
                perm_97 = seq[valid]
                padpos = np.empty(N_LEN, dtype=np.int32)
                padpos[perm_97] = np.nonzero(valid)[0].astype(np.int32)
                tag = "".join(str(x) for x in order)
                add(f"padcol_{r}x{c}_{pad_mode}_{tag}", perm_97, padpos)

    # 3. Columnar transpositions for C in {8, 9, 10, 11, 13, 14, 15} using Kryptos keywords
    for r, c in rects:
        if c == 7:
            continue
        total = r * c
        pad = total - N_LEN
        orders: list[tuple[str, tuple[int, ...]]] = [
            ("nat", tuple(range(c))),
            ("rev", tuple(range(c - 1, -1, -1))),
            ("even_odd", tuple(list(range(0, c, 2)) + list(range(1, c, 2)))),
            ("odd_even", tuple(list(range(1, c, 2)) + list(range(0, c, 2)))),
        ]
        seen_ord = {o for _, o in orders}
        for kw in KRYPTOS_KEYWORDS:
            o = keyword_to_col_order(kw, c)
            if o is not None and o not in seen_ord:
                seen_ord.add(o)
                orders.append((kw[:c], o))
        for pad_mode in ("start", "end"):
            if pad_mode == "end":
                flat = np.concatenate([np.arange(N_LEN, dtype=np.int32), np.full(pad, -1, dtype=np.int32)])
            else:
                flat = np.concatenate([np.full(pad, -1, dtype=np.int32), np.arange(N_LEN, dtype=np.int32)])
            grid = flat.reshape((r, c))
            cols_arr = [grid[:, col] for col in range(c)]
            for tag, order in orders:
                seq = np.concatenate([cols_arr[col] for col in order])
                valid = seq >= 0
                perm_97 = seq[valid]
                padpos = np.empty(N_LEN, dtype=np.int32)
                padpos[perm_97] = np.nonzero(valid)[0].astype(np.int32)
                add(f"padcol_{r}x{c}_{pad_mode}_{tag}", perm_97, padpos)

    enc_perms = np.stack(enc_list, axis=0)
    inv_perms = np.stack([invert_perm(p) for p in enc_list], axis=0)
    padded_pos_all = np.stack(padpos_list, axis=0)
    return names, enc_perms, inv_perms, padded_pos_all


def run_part_c() -> dict:
    t0 = time.perf_counter()
    names, enc_perms, inv_perms, padded_pos_all = build_transposition_bank_C()
    m_total = len(names)
    mapped_cribs = inv_perms[:, CRIB_POS]      # (M, 24)
    padded_cribs = padded_pos_all[:, CRIB_POS]  # (M, 24)
    all_true = np.ones((m_total, N_CRIBS), dtype=bool)

    best = {"score": -1}
    total_tested = 0
    exact_24 = 0

    timings = [
        ("Sub->Trans", CRIB_POS),
        ("Trans->Sub", mapped_cribs),
        ("Pad->Trans->Sub->Strip", padded_cribs),
    ]

    for alpha_name, alpha in [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]:
        ct_arr = _alpha_to_arr(K4_CIPHERTEXT, alpha)
        pt_arr = _alpha_to_arr("".join(CRIB_PT_CHARS), alpha)
        c_all = ct_arr[mapped_cribs]  # (M, 24)
        p_b = pt_arr[None, :]

        # Key recovery matrices:
        # Vigenere: K = (C - P) % 26
        # Beaufort: K = (C + P) % 26
        # Variant:  K = (P - C) % 26
        # Note: Variant Beaufort has the exact same equivalence classes as Vigenere (K_var = -K_vig mod 26),
        # so its max crib consistency score is identical to Vigenere! We test Vigenere, Beaufort, and Porta.
        k_vig = (c_all - p_b) % 26
        k_beau = (c_all + p_b) % 26
        opp_half = (c_all < 13) != (p_b < 13)
        k_porta = np.where(p_b < 13, (c_all - 13 - p_b) % 13, (p_b - 13 - c_all) % 13)

        cipher_specs = [
            ("vigenere", k_vig, all_true, 26),
            ("beaufort", k_beau, all_true, 26),
            ("porta_std", k_porta, opp_half, 13),
        ]

        for cname, k_mat, vmask, k_size in cipher_specs:
            for order_mode, coset_pos in timings:
                for p in range(1, 16):
                    total_tested += m_total
                    scores = score_periodic_vectorized(k_mat, vmask, coset_pos, p, k_size)
                    idx = int(np.argmax(scores))
                    sc = int(scores[idx])
                    exact_24 += int(np.sum(scores == 24))
                    if sc > best["score"]:
                        best = {
                            "score": sc,
                            "trans_idx": idx,
                            "trans_name": names[idx],
                            "alpha_name": alpha_name,
                            "alpha": alpha,
                            "cipher": cname,
                            "order": order_mode,
                            "period": p,
                        }

    pt, key, verified_cribs, ioc = recover_best_key_and_decrypt(
        enc_perms[best["trans_idx"]],
        best["alpha"],
        best["period"],
        best["cipher"],
        best["order"],
        padded_pos=padded_pos_all[best["trans_idx"]],
    )
    elapsed = time.perf_counter() - t0
    return {
        "part": "C_PadRemoved_Rect",
        "m_trans": m_total,
        "tested": total_tested,
        "exact_24": exact_24,
        "crib_best": verified_cribs,
        "ioc": ioc,
        "best_meta": {
            "trans": best["trans_name"],
            "alpha": best["alpha_name"],
            "cipher": best["cipher"],
            "order": best["order"],
            "period": best["period"],
            "key": "".join(best["alpha"][k] for k in key) if best["cipher"] != "porta_std" else str(key),
            "pt_preview": pt[:45] + "...",
        },
        "elapsed": elapsed,
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 78)
    print("Experiment H35: Fixed-Point-Free Ciphers x Transposition & Padding-Removed Rect")
    print("=" * 78)

    t_bank = time.perf_counter()
    names_ab, enc_ab, inv_ab = build_transposition_bank_AB()
    print(f"[Bank A/B] Built {len(names_ab):,} unique transpositions in {time.perf_counter() - t_bank:.2f}s")

    res_a = run_part_a(names_ab, enc_ab, inv_ab)
    print(f"\n[Part A: Porta x Transposition] ({res_a['elapsed']:.2f}s)")
    print(f"  Transpositions: {res_a['m_trans']:,} | FP-free survivors: {res_a['m_fp_free']:,} ({100*res_a['m_fp_free']/res_a['m_trans']:.1f}%)")
    print(f"  Exact 24/24 opposite-half survivors: {res_a['opp_half_24']}")
    print(f"  Tested: {res_a['tested']:,} | Exact 24/24: {res_a['exact_24']}")
    print(f"  crib_best: {res_a['crib_best']}/24 | IoC: {res_a['ioc']:.5f} | best: {res_a['best_meta']}")

    res_b1 = run_part_b1_diana(names_ab, enc_ab, inv_ab)
    print(f"\n[Part B1: DIANA x Transposition] ({res_b1['elapsed']:.2f}s)")
    print(f"  Tested: {res_b1['tested']:,} | Exact 24/24 (general): {res_b1['exact_24']} | (FP-free even-K): {res_b1['exact_24_fpf']}")
    print(f"  General crib_best: {res_b1['crib_best']}/24 | IoC: {res_b1['ioc']:.5f} | best: {res_b1['best_meta']}")
    print(f"  FP-free crib_best: {res_b1['crib_best_fpf']}/24 | IoC: {res_b1['ioc_fpf']:.5f} | best: {res_b1['best_fpf_meta']}")

    res_b2 = run_part_b2_m138a(names_ab, enc_ab, inv_ab)
    print(f"\n[Part B2: M-138-A x Transposition] ({res_b2['elapsed']:.2f}s)")
    print(f"  Tested: {res_b2['tested']:,} | Exact 24/24 (single-alpha): {res_b2['exact_24_single']} | (Kryptos-bank): {res_b2['exact_24_bank']}")
    print(f"  Single-alpha best: {res_b2['single_best']}")
    print(f"  Kryptos-bank best: {res_b2['bank_best']}")
    print(f"  Arbitrary unknown-strip survivors (L2, L13, L26) out of {res_a['m_fp_free']:,} FP-free transpositions:")
    for om, d in res_b2["arb_survivors_L2_L13_L26"].items():
        print(f"    {om}: " + ", ".join(f"N={k}:{v}" for k, v in sorted(d.items())))

    res_c = run_part_c()
    print(f"\n[Part C: Padding-Removed Rectangular Transposition] ({res_c['elapsed']:.2f}s)")
    print(f"  Transpositions: {res_c['m_trans']:,} | Tested: {res_c['tested']:,} | Exact 24/24: {res_c['exact_24']}")
    print(f"  crib_best: {res_c['crib_best']}/24 | IoC: {res_c['ioc']:.5f} | best: {res_c['best_meta']}")

    grand_tested = res_a["tested"] + res_b1["tested"] + res_b2["tested"] + res_c["tested"]
    best_crib = max(res_a["crib_best"], res_b1["crib_best"], res_b2["crib_best"], res_c["crib_best"])
    best_ioc = max(res_a["ioc"], res_b1["ioc"], res_b2["ioc"], res_c["ioc"])
    total_time = time.perf_counter() - t_all
    print("\n" + "=" * 78)
    print(f"H35 SUMMARY | Total tested: {grand_tested:,} | Overall crib_best: {best_crib}/24 | Max IoC: {best_ioc:.5f} | Time: {total_time:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
