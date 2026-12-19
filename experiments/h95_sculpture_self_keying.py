"""Experiment H95: Sculpture Self-Keying for Kryptos K4.

Tests three self-contained Kryptos sculpture mechanisms:
  - Part A: K1-K3 97-char window rank-transposition x periodic polyalphabetic
            (p = 1..15, STD/KRYPTOS, Vig/Beau/Var, Sub->Trans & Trans->Sub).
  - Part B: Physical column-above / column-sum / diagonal neighbor keying on the
            28-row copper panel (CT panel & K1-K3 PT panel, wrap/clamp,
            dr = 1..24, k = 2..24, dc = -3..+3, Vig/Beau/Var, STD/KRYPTOS,
            optional outer periodic shift p = 0..10).
  - Part C: K1-K3 running key (CT & PT, all 672 offsets + cyclic K1, fwd & rev)
            x transpositions (w = 2..6 columnar 872 perms fwd/inv + K3-style
            rotations + reverse; Sub->Trans & Trans->Sub; Vig/Beau/Var;
            STD & KRYPTOS).

Pure cryptanalysis only.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import vigenere_encrypt
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import (
    K1_CIPHERTEXT,
    K2_CIPHERTEXT_RAW,
    K3_CIPHERTEXT_RAW,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)
from k4.sculpture_layout import CIPHER_PANEL_ROWS
from k4.stats import index_of_coincidence

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LETTERS = "".join(CRIB_CHARS[int(i)] for i in CRIB_POS)
N_CRIBS = len(CRIB_POS)  # 24

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_MAPS: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}
CRIB_IDX: dict[str, np.ndarray] = {
    name: np.array([ALPHA_MAPS[name][ch] for ch in CRIB_LETTERS], dtype=np.int32)
    for name in ALPHABETS
}

# Exact K1-K3 letter sequences (768 letters each)
K1_CT = K1_CIPHERTEXT
K2_CT = K2_CIPHERTEXT_RAW.replace("?", "")
K3_CT = K3_CIPHERTEXT_RAW.replace("?", "")
K123_CT = K1_CT + K2_CT + K3_CT

K1_PT = decrypt_k1()
K2_PT = decrypt_k2()
K3_PT = decrypt_k3_steps()["plaintext"]
K123_PT = K1_PT + K2_PT + K3_PT

assert len(K123_CT) == 768 and len(K123_PT) == 768

# Precompute K4 physical coordinates on the 28-row copper panel (0-indexed)
K4_COORDS: list[tuple[int, int]] = []
for _c in range(27, 31):
    K4_COORDS.append((24, _c))
for _r in range(25, 28):
    for _c in range(31):
        K4_COORDS.append((_r, _c))
assert len(K4_COORDS) == N


def text_to_arr(text: str, alpha_name: str) -> np.ndarray:
    mp = ALPHA_MAPS[alpha_name]
    return np.array([mp[ch] for ch in text], dtype=np.int32)


def arr_to_text(arr: np.ndarray, alpha_name: str) -> str:
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v)] for v in arr)


def periodic_crib_best_fixed_pos(k_vals: np.ndarray, period: int) -> np.ndarray:
    """Exact max crib matches for (B, 24) key values with fixed CRIB_POS % period."""
    b_size = k_vals.shape[0]
    res = CRIB_POS % period
    total = np.zeros(b_size, dtype=np.int32)
    for r in range(period):
        idxs = np.where(res == r)[0]
        m = len(idxs)
        if m == 0:
            continue
        if m == 1:
            total += 1
        elif m == 2:
            total += 1 + (k_vals[:, idxs[0]] == k_vals[:, idxs[1]]).astype(np.int32)
        else:
            sub = k_vals[:, idxs]  # (B, m)
            eq = sub[:, :, None] == sub[:, None, :]  # (B, m, m)
            total += eq.sum(axis=2).max(axis=1)
    return total


def periodic_crib_best_var_pos(
    k_vals: np.ndarray, pos_arr: np.ndarray, period: int
) -> np.ndarray:
    """Exact max crib matches for (B, 24) key values with per-row positions pos_arr % period."""
    b_size = k_vals.shape[0]
    res = pos_arr % period  # (B, 24)
    stride = period * 26
    base = (np.arange(b_size, dtype=np.int32) * stride)[:, None]
    flat = (base + res * 26 + k_vals).ravel()
    counts = np.bincount(flat, minlength=b_size * stride).reshape(b_size, period, 26)
    return counts.max(axis=2).sum(axis=1)


def recover_periodic_plaintext(
    ct_arr: np.ndarray,
    perm: np.ndarray | None,
    alpha_name: str,
    mode: str,
    order: str,
    period: int,
) -> tuple[str, int, float]:
    """Reconstruct optimal periodic key from cribs, decrypt full 97 chars, return (pt, crib, ioc)."""
    crib_arr = CRIB_IDX[alpha_name]
    if perm is None:
        perm = np.arange(N, dtype=np.int32)
    m_crib = ct_arr[perm[CRIB_POS]]
    if mode == "vig":
        k_vals = (m_crib - crib_arr) % 26
    elif mode == "beau":
        k_vals = (m_crib + crib_arr) % 26
    elif mode == "var":
        k_vals = (crib_arr - m_crib) % 26
    else:
        raise ValueError(mode)

    pos_for_res = CRIB_POS if order == "sub_trans" else perm[CRIB_POS]
    key = np.zeros(period, dtype=np.int32)
    for r in range(period):
        idxs = np.where((pos_for_res % period) == r)[0]
        if len(idxs) > 0:
            vals, cnts = np.unique(k_vals[idxs], return_counts=True)
            key[r] = vals[int(np.argmax(cnts))]

    if order == "sub_trans":
        m_full = ct_arr[perm]
        k_full = key[np.arange(N) % period]
        if mode == "vig":
            pt_arr = (m_full - k_full) % 26
        elif mode == "beau":
            pt_arr = (k_full - m_full) % 26
        else:
            pt_arr = (m_full + k_full) % 26
    else:
        k_full = key[np.arange(N) % period]
        if mode == "vig":
            mid = (ct_arr - k_full) % 26
        elif mode == "beau":
            mid = (k_full - ct_arr) % 26
        else:
            mid = (ct_arr + k_full) % 26
        pt_arr = mid[perm]

    pt_str = arr_to_text(pt_arr, alpha_name)
    crib_matches = int(np.sum(pt_arr[CRIB_POS] == crib_arr))
    ioc = index_of_coincidence(pt_str)
    return pt_str, crib_matches, ioc


# ---------------------------------------------------------------------------
# Part A: K1-K3 97-Char Window Rank-Transposition x Periodic Polyalphabetic
# ---------------------------------------------------------------------------

def build_part_a_permutations() -> tuple[np.ndarray, list[str]]:
    """Generate all 97-char rank-transposition perms from K1-K3 CT & PT windows."""
    sources: list[tuple[str, str]] = [
        ("K123_CT_fwd", K123_CT),
        ("K123_CT_rev", K123_CT[::-1]),
        ("K123_PT_fwd", K123_PT),
        ("K123_PT_rev", K123_PT[::-1]),
    ]
    perms_list: list[np.ndarray] = []
    labels: list[str] = []
    ar = np.arange(N, dtype=np.int32)

    for src_name, seq in sources:
        n_win = len(seq) - N + 1
        for alpha_name in ("STD", "KRYPTOS"):
            arr = text_to_arr(seq, alpha_name)
            # Sliding windows view: shape (n_win, 97)
            wins = np.lib.stride_tricks.sliding_window_view(arr, N)
            for desc in (False, True):
                sort_keys = (25 - wins) if desc else wins
                # Stable argsort along axis=1
                p_fwd = np.argsort(sort_keys, axis=1, kind="stable").astype(np.int32)
                # Inverse permutations
                p_inv = np.empty_like(p_fwd)
                row_idx = np.arange(n_win, dtype=np.int32)[:, None]
                p_inv[row_idx, p_fwd] = ar[None, :]

                dir_tag = "desc" if desc else "asc"
                perms_list.append(p_fwd)
                perms_list.append(p_inv)
                for w in range(n_win):
                    labels.append(f"{src_name}[{w}:{w+N}]_{alpha_name}_{dir_tag}_fwd")
                for w in range(n_win):
                    labels.append(f"{src_name}[{w}:{w+N}]_{alpha_name}_{dir_tag}_inv")

    all_perms = np.vstack(perms_list)  # (21504, 97)
    return all_perms, labels


def run_part_a(
    ct_str: str,
    all_perms: np.ndarray,
    labels: list[str],
    periods: range = range(1, 16),
) -> dict[str, Any]:
    """Run Part A on ciphertext `ct_str`."""
    n_perms = all_perms.shape[0]
    perm_crib_pos = all_perms[:, CRIB_POS]  # (n_perms, 24)

    tested = 0
    best_crib = 0
    best_crib_by_p: dict[int, int] = {p: 0 for p in periods}
    best_ioc = 0.0
    best_hits: list[dict[str, Any]] = []

    batch_size = 2048

    for alpha_name in ("STD", "KRYPTOS"):
        ct_arr = text_to_arr(ct_str, alpha_name)
        crib_arr = CRIB_IDX[alpha_name]  # (24,)

        # Evaluate Vig (shares exact crib match count with Var) and Beau
        # We count all 3 modes (Vig, Beau, Var) in `tested` and reconstruct for top hits.
        for start in range(0, n_perms, batch_size):
            end = min(start + batch_size, n_perms)
            p_pos = perm_crib_pos[start:end]  # (B, 24)
            m_crib = ct_arr[p_pos]  # (B, 24)

            k_vig = (m_crib - crib_arr[None, :]) % 26
            k_beau = (m_crib + crib_arr[None, :]) % 26

            for mode_group, k_vals, mode_mult, modes_in_group in (
                ("vig_var", k_vig, 2, ("vig", "var")),
                ("beau", k_beau, 1, ("beau",)),
            ):
                for p in periods:
                    # 1) Sub -> Trans
                    scores_st = periodic_crib_best_fixed_pos(k_vals, p)
                    tested += (end - start) * mode_mult
                    max_st = int(scores_st.max())
                    if max_st > best_crib_by_p[p]:
                        best_crib_by_p[p] = max_st
                    if max_st > best_crib:
                        best_crib = max_st

                    # Inspect promising hits (always inspect >= 18 or p<=8 and >= 13 or 24)
                    thresh = 24 if max_st == 24 else (13 if p <= 8 else 18)
                    if max_st >= thresh:
                        hit_idxs = np.where(scores_st >= max(thresh, max_st))[0][:5]
                        for hi in hit_idxs:
                            g_idx = start + int(hi)
                            for m_name in modes_in_group:
                                pt_s, c_cnt, ioc = recover_periodic_plaintext(
                                    ct_arr, all_perms[g_idx], alpha_name, m_name, "sub_trans", p
                                )
                                if ioc > best_ioc:
                                    best_ioc = ioc
                                best_hits.append(
                                    {
                                        "part": "A",
                                        "crib": c_cnt,
                                        "ioc": round(ioc, 5),
                                        "p": p,
                                        "alpha": alpha_name,
                                        "mode": m_name,
                                        "order": "sub_trans",
                                        "label": labels[g_idx],
                                        "pt": pt_s[:45],
                                    }
                                )

                    # 2) Trans -> Sub
                    scores_ts = periodic_crib_best_var_pos(k_vals, p_pos, p)
                    tested += (end - start) * mode_mult
                    max_ts = int(scores_ts.max())
                    if max_ts > best_crib_by_p[p]:
                        best_crib_by_p[p] = max_ts
                    if max_ts > best_crib:
                        best_crib = max_ts

                    thresh_ts = 24 if max_ts == 24 else (13 if p <= 8 else 18)
                    if max_ts >= thresh_ts:
                        hit_idxs = np.where(scores_ts >= max(thresh_ts, max_ts))[0][:5]
                        for hi in hit_idxs:
                            g_idx = start + int(hi)
                            for m_name in modes_in_group:
                                pt_s, c_cnt, ioc = recover_periodic_plaintext(
                                    ct_arr, all_perms[g_idx], alpha_name, m_name, "trans_sub", p
                                )
                                if ioc > best_ioc:
                                    best_ioc = ioc
                                best_hits.append(
                                    {
                                        "part": "A",
                                        "crib": c_cnt,
                                        "ioc": round(ioc, 5),
                                        "p": p,
                                        "alpha": alpha_name,
                                        "mode": m_name,
                                        "order": "trans_sub",
                                        "label": labels[g_idx],
                                        "pt": pt_s[:45],
                                    }
                                )

    best_hits.sort(key=lambda x: (x["crib"], -x["p"], x["ioc"]), reverse=True)
    return {
        "tested": tested,
        "crib_best": best_crib,
        "crib_best_by_p": best_crib_by_p,
        "best_ioc": best_ioc,
        "top_hits": best_hits[:10],
    }


# ---------------------------------------------------------------------------
# Part B: Physical Column-Above / Column-Sum / Diagonal Neighbor Keying
# ---------------------------------------------------------------------------

def build_panel_rows(ct_str: str, use_pt_for_k123: bool) -> list[str]:
    """Build 28-row panel with optional K1-K3 plaintext replacement and custom K4 ciphertext."""
    if not use_pt_for_k123:
        rows = list(CIPHER_PANEL_ROWS)
    else:
        # Map K1, K2, K3 plaintext letters 1-to-1 onto non-'?' positions of rows 0..24 (before col 27)
        pt_iter = iter(K123_PT)
        rows = []
        for r_idx, row in enumerate(CIPHER_PANEL_ROWS):
            if r_idx < 24:
                new_chars = [ch if ch == "?" else next(pt_iter) for ch in row]
                rows.append("".join(new_chars))
            elif r_idx == 24:
                new_chars = [ch if ch == "?" else next(pt_iter) for ch in row[:27]]
                rows.append("".join(new_chars) + row[27:])
            else:
                rows.append(row)
        # Ensure all 768 K1-K3 PT chars were consumed
        assert next(pt_iter, None) is None

    # Substitute K4 region with ct_str (exact same length 97)
    rows[24] = rows[24][:27] + ct_str[:4]
    rows[25] = ct_str[4:35]
    rows[26] = ct_str[35:66]
    rows[27] = ct_str[66:97]
    return rows


def _panel_cell_val(
    rows_num: list[np.ndarray], r: int, c: int, boundary: str
) -> int:
    if boundary == "wrap":
        rr = r % len(rows_num)
        row = rows_num[rr]
        cc = c % len(row)
        return int(row[cc])
    else:  # clamp
        rr = max(0, min(len(rows_num) - 1, r))
        row = rows_num[rr]
        cc = max(0, min(len(row) - 1, c))
        return int(row[cc])


def build_part_b_keystreams(
    ct_str: str, alpha_name: str
) -> tuple[np.ndarray, list[str]]:
    """Build all physical panel keystreams (shape: (M, 97)) for a given alphabet."""
    mp = ALPHA_MAPS[alpha_name]
    keys_list: list[np.ndarray] = []
    labels: list[str] = []

    for panel_tag, use_pt in (("CTpanel", False), ("PTpanel", True)):
        rows_str = build_panel_rows(ct_str, use_pt)
        rows_num = [
            np.array([0 if ch == "?" else mp[ch] for ch in row], dtype=np.int32)
            for row in rows_str
        ]

        for boundary in ("wrap", "clamp"):
            # Precompute single-row lookup table for dr = 1..24, dc = -3..+3
            single: dict[tuple[int, int], np.ndarray] = {}
            for dr in range(1, 25):
                for dc in range(-3, 4):
                    arr = np.empty(N, dtype=np.int32)
                    for idx, (r, c) in enumerate(K4_COORDS):
                        arr[idx] = _panel_cell_val(rows_num, r - dr, c + dc, boundary)
                    single[(dr, dc)] = arr
                    keys_list.append(arr)
                    labels.append(f"{panel_tag}_{boundary}_single_dr{dr}_dc{dc:+d}")

            # Cumulative sum over k = 2..24 rows above with fixed column offset dc
            for dc in range(-3, 4):
                running = single[(1, dc)].copy()
                for k in range(2, 25):
                    running = (running + single[(k, dc)]) % 26
                    keys_list.append(running.copy())
                    labels.append(f"{panel_tag}_{boundary}_cumsum_k{k}_dc{dc:+d}")

            # Cumulative sum along diagonal rays (r - s, c + s * dc) for dc != 0
            for dc in (-3, -2, -1, 1, 2, 3):
                running = single[(1, dc)].copy()
                for k in range(2, 25):
                    step_arr = np.empty(N, dtype=np.int32)
                    for idx, (r, c) in enumerate(K4_COORDS):
                        step_arr[idx] = _panel_cell_val(
                            rows_num, r - k, c + k * dc, boundary
                        )
                    running = (running + step_arr) % 26
                    keys_list.append(running.copy())
                    labels.append(f"{panel_tag}_{boundary}_diagsum_k{k}_slope{dc:+d}")

    return np.vstack(keys_list), labels


def run_part_b(ct_str: str, max_outer_p: int = 10) -> dict[str, Any]:
    """Run Part B on ciphertext `ct_str`."""
    tested = 0
    best_crib = 0
    best_crib_p0 = 0
    best_crib_by_p: dict[int, int] = {p: 0 for p in range(0, max_outer_p + 1)}
    best_ioc = 0.0
    best_hits: list[dict[str, Any]] = []

    for alpha_name in ("STD", "KRYPTOS"):
        ct_arr = text_to_arr(ct_str, alpha_name)
        crib_arr = CRIB_IDX[alpha_name]
        keys, labels = build_part_b_keystreams(ct_str, alpha_name)  # (M, 97)
        m_keys = keys.shape[0]

        for mode in ("vig", "beau", "var"):
            if mode == "vig":
                mid = (ct_arr[None, :] - keys) % 26
            elif mode == "beau":
                mid = (keys - ct_arr[None, :]) % 26
            else:
                mid = (ct_arr[None, :] + keys) % 26

            # p = 0 (direct, no outer shift)
            scores_p0 = (mid[:, CRIB_POS] == crib_arr[None, :]).sum(axis=1)
            tested += m_keys
            max_p0 = int(scores_p0.max())
            if max_p0 > best_crib_p0:
                best_crib_p0 = max_p0
            if max_p0 > best_crib_by_p[0]:
                best_crib_by_p[0] = max_p0
            if max_p0 > best_crib:
                best_crib = max_p0

            # Compute IoC for top p=0 hits
            top_p0_idx = np.argsort(scores_p0)[-3:][::-1]
            for idx in top_p0_idx:
                sc = int(scores_p0[idx])
                pt_s = arr_to_text(mid[idx], alpha_name)
                ioc = index_of_coincidence(pt_s)
                if ioc > best_ioc:
                    best_ioc = ioc
                if sc >= 6 or sc == max_p0:
                    best_hits.append(
                        {
                            "part": "B",
                            "crib": sc,
                            "ioc": round(ioc, 5),
                            "p": 0,
                            "alpha": alpha_name,
                            "mode": mode,
                            "label": labels[int(idx)],
                            "pt": pt_s[:45],
                        }
                    )

            # Outer periodic shift p = 1..max_outer_p (shift residual (mid - crib) mod 26)
            resid = (mid[:, CRIB_POS] - crib_arr[None, :]) % 26  # (M, 24)
            for p in range(1, max_outer_p + 1):
                scores_p = periodic_crib_best_fixed_pos(resid, p)
                tested += m_keys
                max_p = int(scores_p.max())
                if max_p > best_crib_by_p[p]:
                    best_crib_by_p[p] = max_p
                if max_p > best_crib:
                    best_crib = max_p

                thresh = 24 if max_p == 24 else (13 if p <= 7 else 16)
                if max_p >= thresh:
                    hit_idxs = np.where(scores_p >= max(thresh, max_p))[0][:3]
                    for hi in hit_idxs:
                        hi_i = int(hi)
                        # Reconstruct outer periodic key
                        key_p = np.zeros(p, dtype=np.int32)
                        for r in range(p):
                            c_idxs = np.where((CRIB_POS % p) == r)[0]
                            if len(c_idxs) > 0:
                                vals, cnts = np.unique(resid[hi_i, c_idxs], return_counts=True)
                                key_p[r] = vals[int(np.argmax(cnts))]
                        pt_arr = (mid[hi_i] - key_p[np.arange(N) % p]) % 26
                        pt_s = arr_to_text(pt_arr, alpha_name)
                        ioc = index_of_coincidence(pt_s)
                        if ioc > best_ioc:
                            best_ioc = ioc
                        best_hits.append(
                            {
                                "part": "B",
                                "crib": int(scores_p[hi_i]),
                                "ioc": round(ioc, 5),
                                "p": p,
                                "alpha": alpha_name,
                                "mode": mode,
                                "label": labels[hi_i],
                                "pt": pt_s[:45],
                            }
                        )

    best_hits.sort(key=lambda x: (x["crib"], -x["p"], x["ioc"]), reverse=True)
    return {
        "tested": tested,
        "crib_best": best_crib,
        "crib_best_p0": best_crib_p0,
        "crib_best_by_p": best_crib_by_p,
        "best_ioc": best_ioc,
        "top_hits": best_hits[:10],
    }


# ---------------------------------------------------------------------------
# Part C: K1-K3 Running Key x Transposition (w=2..6 columnar + K3 rot + rev)
# ---------------------------------------------------------------------------

def columnar_perm(n: int, width: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Return permutation `perm` such that out[i] = in[perm[i]] for columnar read-out."""
    # Standard columnar encryption writes row-by-row into `width` columns and reads by `col_order`.
    # So enc[k] = pt[enc_perm[k]] where enc_perm lists indices by column in col_order.
    enc_perm: list[int] = []
    for c in col_order:
        for idx in range(c, n, width):
            enc_perm.append(idx)
    return np.array(enc_perm, dtype=np.int32)


def grid_rotation_perm(n: int, rows: int, cols: int, k_cw: int) -> np.ndarray:
    """Write 0..n-1 row-wise into (rows x cols) grid (None for padding), rotate 90*k_cw CW, read row-wise."""
    grid: list[list[int | None]] = []
    idx = 0
    for _ in range(rows):
        row: list[int | None] = []
        for _ in range(cols):
            row.append(idx if idx < n else None)
            idx += 1
        grid.append(row)
    for _ in range(k_cw % 4):
        r_len, c_len = len(grid), len(grid[0])
        grid = [[grid[r_len - 1 - r][c] for r in range(r_len)] for c in range(c_len)]
    out = [cell for row in grid for cell in row if cell is not None]
    assert len(out) == n
    return np.array(out, dtype=np.int32)


def build_part_c_transpositions() -> tuple[np.ndarray, list[str]]:
    """Build w=2..6 columnar (872 perms x fwd/inv) + K3-style rotations + reverse."""
    perms_list: list[np.ndarray] = []
    labels: list[str] = []
    seen: set[bytes] = set()
    ar = np.arange(N, dtype=np.int32)

    def add_perm(p: np.ndarray, label: str) -> None:
        key = p.tobytes()
        if key not in seen:
            seen.add(key)
            perms_list.append(p)
            labels.append(label)

    # Reverse
    add_perm(ar[::-1].copy(), "reverse")

    # w = 2..6 columnar (2! + 3! + 4! + 5! + 6! = 872 perms, both fwd and inv)
    for w in range(2, 7):
        for col_order in itertools.permutations(range(w)):
            p_fwd = columnar_perm(N, w, col_order)
            p_inv = np.empty_like(p_fwd)
            p_inv[p_fwd] = ar
            tag = f"col_w{w}_{''.join(map(str, col_order))}"
            add_perm(p_fwd, f"{tag}_fwd")
            add_perm(p_inv, f"{tag}_inv")

    # K3-style single and double matrix rotations on near-97 grids
    for rows, cols in ((7, 14), (14, 7), (8, 13), (13, 8), (9, 11), (11, 9), (10, 10)):
        for k_cw in (1, 2, 3):
            p = grid_rotation_perm(N, rows, cols, k_cw)
            p_inv = np.empty_like(p)
            p_inv[p] = ar
            add_perm(p, f"rot_{rows}x{cols}_cw{k_cw}_fwd")
            add_perm(p_inv, f"rot_{rows}x{cols}_cw{k_cw}_inv")

    # K3-style double rotations (e.g. 7x14 CW -> 14x7 -> 11x9 CW, etc.)
    for (r1, c1), (r2, c2) in (
        ((7, 14), (14, 7)),
        ((14, 7), (7, 14)),
        ((7, 14), (11, 9)),
        ((9, 11), (14, 7)),
        ((8, 13), (13, 8)),
        ((10, 10), (7, 14)),
    ):
        p1 = grid_rotation_perm(N, r1, c1, 1)
        p2 = grid_rotation_perm(N, r2, c2, 1)
        p_dbl = p1[p2]
        p_dbl_inv = np.empty_like(p_dbl)
        p_dbl_inv[p_dbl] = ar
        add_perm(p_dbl, f"k3dbl_{r1}x{c1}_{r2}x{c2}_fwd")
        add_perm(p_dbl_inv, f"k3dbl_{r1}x{c1}_{r2}x{c2}_inv")

    return np.vstack(perms_list), labels


def build_part_c_running_keys(alpha_name: str) -> tuple[np.ndarray, list[str]]:
    """Build all 97-char running keys from K1-K3 CT & PT (all offsets + cyclic K1, fwd & rev)."""
    keys_list: list[np.ndarray] = []
    labels: list[str] = []

    sources: list[tuple[str, str]] = [
        ("K123_CT_fwd", K123_CT),
        ("K123_CT_rev", K123_CT[::-1]),
        ("K123_PT_fwd", K123_PT),
        ("K123_PT_rev", K123_PT[::-1]),
    ]
    for src_name, seq in sources:
        arr = text_to_arr(seq, alpha_name)
        wins = np.lib.stride_tricks.sliding_window_view(arr, N)
        keys_list.append(wins.copy())
        for w in range(wins.shape[0]):
            labels.append(f"{src_name}[{w}:{w+N}]")

    # Cyclic K1 (since len(K1)=63 < 97)
    for k1_tag, k1_seq in (
        ("K1_CT_cyc_fwd", (K1_CT * 2)[:N]),
        ("K1_CT_cyc_rev", (K1_CT[::-1] * 2)[:N]),
        ("K1_PT_cyc_fwd", (K1_PT * 2)[:N]),
        ("K1_PT_cyc_rev", (K1_PT[::-1] * 2)[:N]),
    ):
        keys_list.append(text_to_arr(k1_seq, alpha_name)[None, :])
        labels.append(k1_tag)

    return np.vstack(keys_list), labels


def run_part_c(
    ct_str: str,
    trans_perms: np.ndarray,
    trans_labels: list[str],
) -> dict[str, Any]:
    """Run Part C via exact BLAS one-hot crib scoring."""
    n_trans = trans_perms.shape[0]
    p_crib_pos = trans_perms[:, CRIB_POS]  # (n_trans, 24)
    j_arange = np.arange(N_CRIBS, dtype=np.int32)

    tested = 0
    best_crib = 0
    best_ioc = 0.0
    best_hits: list[dict[str, Any]] = []

    for alpha_name in ("STD", "KRYPTOS"):
        ct_arr = text_to_arr(ct_str, alpha_name)
        crib_arr = CRIB_IDX[alpha_name]  # (24,)
        rkeys, rkey_labels = build_part_c_running_keys(alpha_name)
        n_keys = rkeys.shape[0]
        rkeys_crib = rkeys[:, CRIB_POS]  # (n_keys, 24)

        # Precompute B for Sub->Trans: shape (24*26, n_trans)
        # B[j*26 + ct_arr[p_crib_pos[t, j]], t] = 1.0
        b_st = np.zeros((N_CRIBS * 26, n_trans), dtype=np.float32)
        b_rows = (j_arange[None, :] * 26 + ct_arr[p_crib_pos]).ravel()
        b_cols = np.repeat(np.arange(n_trans, dtype=np.int32), N_CRIBS)
        b_st[b_rows, b_cols] = 1.0

        # Precompute V for Trans->Sub: shape (97*26, n_trans)
        # V[p_crib_pos[t, j]*26 + crib_arr[j], t] = 1.0
        v_ts = np.zeros((N * 26, n_trans), dtype=np.float32)
        v_rows = (p_crib_pos * 26 + crib_arr[None, :]).ravel()
        v_ts[v_rows, b_cols] = 1.0

        k_idx_rep_crib = np.repeat(np.arange(n_keys, dtype=np.int32), N_CRIBS)
        k_idx_rep_full = np.repeat(np.arange(n_keys, dtype=np.int32), N)
        c_arange = np.arange(N, dtype=np.int32)

        for mode in ("vig", "beau", "var"):
            # --- Order 1: Sub -> Trans ---
            # Decrypt: W[i] = CT[P[i]], PT[i] = InvSub(W[i], K[i])
            # Match iff CT[P[i]] == Sub(CRIB[i], K[i])
            if mode == "vig":
                req = (crib_arr[None, :] + rkeys_crib) % 26
            elif mode == "beau":
                req = (rkeys_crib - crib_arr[None, :]) % 26
            else:
                req = (crib_arr[None, :] - rkeys_crib) % 26

            a_st = np.zeros((n_keys, N_CRIBS * 26), dtype=np.float32)
            a_cols = (j_arange[None, :] * 26 + req).ravel()
            a_st[k_idx_rep_crib, a_cols] = 1.0

            scores_st = a_st @ b_st  # (n_keys, n_trans)
            tested += n_keys * n_trans
            max_st = int(np.rint(scores_st.max()))
            if max_st > best_crib:
                best_crib = max_st

            if max_st >= 8:
                flat_top = np.argpartition(scores_st.ravel(), -5)[-5:]
                for fi in flat_top:
                    ki, ti = divmod(int(fi), n_trans)
                    sc = int(np.rint(scores_st[ki, ti]))
                    if sc >= max(8, max_st - 1):
                        w_arr = ct_arr[trans_perms[ti]]
                        k_arr = rkeys[ki]
                        if mode == "vig":
                            pt_arr = (w_arr - k_arr) % 26
                        elif mode == "beau":
                            pt_arr = (k_arr - w_arr) % 26
                        else:
                            pt_arr = (w_arr + k_arr) % 26
                        pt_s = arr_to_text(pt_arr, alpha_name)
                        ioc = index_of_coincidence(pt_s)
                        if ioc > best_ioc:
                            best_ioc = ioc
                        best_hits.append(
                            {
                                "part": "C",
                                "crib": sc,
                                "ioc": round(ioc, 5),
                                "alpha": alpha_name,
                                "mode": mode,
                                "order": "sub_trans",
                                "key": rkey_labels[ki],
                                "trans": trans_labels[ti],
                                "pt": pt_s[:45],
                            }
                        )

            # --- Order 2: Trans -> Sub ---
            # Decrypt: M[c] = InvSub(CT[c], K[c]), PT[i] = M[P[i]]
            if mode == "vig":
                mid = (ct_arr[None, :] - rkeys) % 26
            elif mode == "beau":
                mid = (rkeys - ct_arr[None, :]) % 26
            else:
                mid = (ct_arr[None, :] + rkeys) % 26

            u_ts = np.zeros((n_keys, N * 26), dtype=np.float32)
            u_cols = (c_arange[None, :] * 26 + mid).ravel()
            u_ts[k_idx_rep_full, u_cols] = 1.0

            scores_ts = u_ts @ v_ts  # (n_keys, n_trans)
            tested += n_keys * n_trans
            max_ts = int(np.rint(scores_ts.max()))
            if max_ts > best_crib:
                best_crib = max_ts

            if max_ts >= 8:
                flat_top = np.argpartition(scores_ts.ravel(), -5)[-5:]
                for fi in flat_top:
                    ki, ti = divmod(int(fi), n_trans)
                    sc = int(np.rint(scores_ts[ki, ti]))
                    if sc >= max(8, max_ts - 1):
                        pt_arr = mid[ki][trans_perms[ti]]
                        pt_s = arr_to_text(pt_arr, alpha_name)
                        ioc = index_of_coincidence(pt_s)
                        if ioc > best_ioc:
                            best_ioc = ioc
                        best_hits.append(
                            {
                                "part": "C",
                                "crib": sc,
                                "ioc": round(ioc, 5),
                                "alpha": alpha_name,
                                "mode": mode,
                                "order": "trans_sub",
                                "key": rkey_labels[ki],
                                "trans": trans_labels[ti],
                                "pt": pt_s[:45],
                            }
                        )

    best_hits.sort(key=lambda x: (x["crib"], x["ioc"]), reverse=True)
    return {
        "tested": tested,
        "crib_best": best_crib,
        "best_ioc": best_ioc,
        "top_hits": best_hits[:10],
    }


# ---------------------------------------------------------------------------
# Synthetic Self-Tests
# ---------------------------------------------------------------------------

def make_synthetic_plaintext() -> str:
    """Create a 97-char English-like synthetic plaintext with exact K4 cribs."""
    filler = (
        "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGSINBERLINATMIDNIGHT"
        "WHENTHECLOCKSTRIKESTWELVEANDTHESHADOWSFADEAWAY"
    )[:N]
    chars = list(filler)
    for pos, ch in CRIB_CHARS.items():
        chars[pos] = ch
    pt = "".join(chars)
    assert len(pt) == N
    return pt


def run_synthetic_self_tests(
    all_perms_a: np.ndarray,
    labels_a: list[str],
    trans_perms_c: np.ndarray,
    trans_labels_c: list[str],
) -> None:
    """Verify exact 24/24 recovery on synthetic ciphertexts for Parts A, B, and C."""
    syn_pt = make_synthetic_plaintext()

    # 1) Part A self-test: K3-window rank-transposition + Vigenere (p=7)
    # Encrypt: PT -> Vigenere(p=7, STD) -> Trans(K3_CT[10:107] STD asc)
    k3_win = K3_CT[10:107]
    k3_win_arr = text_to_arr(k3_win, "STD")
    perm_enc = np.argsort(k3_win_arr, kind="stable").astype(np.int32)
    sub_ct = vigenere_encrypt(syn_pt, "PALIMPS", STD_ALPHABET)  # p = 7
    syn_ct_a = "".join(sub_ct[int(i)] for i in perm_enc)
    res_a = run_part_a(syn_ct_a, all_perms_a, labels_a, periods=range(7, 8))
    assert res_a["crib_best"] == 24, f"Part A self-test failed: {res_a['crib_best']}/24"

    # 2) Part B self-test: Physical column-above cumulative sum keying (k=5, dc=0, wrap)
    # Use K1-K3 rows strictly above K4 (rows 19..23 for r=24 -> all strictly in K3)
    # plus outer shift p=0 and p=4
    keys_b, labels_b = build_part_b_keystreams(K4_CIPHERTEXT, "KRYPTOS")
    target_lbl = "CTpanel_wrap_cumsum_k5_dc+0"
    idx_b = labels_b.index(target_lbl)
    k_panel = keys_b[idx_b]
    # Note: for k=5, r=25..27 uses rows 24..26 (K4 itself). To make encryption self-consistent
    # row-by-row from top to bottom, encrypt row 24..27 sequentially using the actual CT written!
    pt_arr_k = text_to_arr(syn_pt, "KRYPTOS")
    mp_k = ALPHA_MAPS["KRYPTOS"]
    rows_work = [
        np.array([0 if ch == "?" else mp_k[ch] for ch in row], dtype=np.int32)
        for row in CIPHER_PANEL_ROWS
    ]
    ct_arr_b = np.empty(N, dtype=np.int32)
    for idx, (r, c) in enumerate(K4_COORDS):
        k_sum = 0
        for s in range(1, 6):
            k_sum = (k_sum + _panel_cell_val(rows_work, r - s, c, "wrap")) % 26
        c_val = (int(pt_arr_k[idx]) + k_sum) % 26
        ct_arr_b[idx] = c_val
        rows_work[r][c] = c_val
    syn_ct_b = arr_to_text(ct_arr_b, "KRYPTOS")
    res_b = run_part_b(syn_ct_b, max_outer_p=4)
    assert res_b["crib_best_p0"] == 24, f"Part B self-test failed: {res_b['crib_best_p0']}/24"

    # 3) Part C self-test: K3 running key + w=5 columnar (Trans -> Sub, Beaufort, KRYPTOS)
    p_c = columnar_perm(N, 5, (2, 0, 4, 1, 3))
    trans_pt = "".join(syn_pt[int(i)] for i in p_c)
    rk = K3_PT[25 : 25 + N]
    t_arr = text_to_arr(trans_pt, "KRYPTOS")
    rk_arr = text_to_arr(rk, "KRYPTOS")
    syn_ct_c = arr_to_text((rk_arr - t_arr) % 26, "KRYPTOS")
    res_c = run_part_c(syn_ct_c, trans_perms_c, trans_labels_c)
    assert res_c["crib_best"] == 24, f"Part C self-test failed: {res_c['crib_best']}/24"

    print(
        "[SELF-TEST PASS] "
        f"Part A (K3 rank-trans + Vig p=7): {res_a['crib_best']}/24 | "
        f"Part B (Col-above cumsum k=5, p=0): {res_b['crib_best_p0']}/24 | "
        f"Part C (K3 running key x col w=5): {res_c['crib_best']}/24"
    )


def main() -> None:
    t0 = time.perf_counter()

    # Build shared structures
    all_perms_a, labels_a = build_part_a_permutations()
    trans_perms_c, trans_labels_c = build_part_c_transpositions()

    # Run synthetic self-tests
    run_synthetic_self_tests(all_perms_a, labels_a, trans_perms_c, trans_labels_c)
    t_self = time.perf_counter()

    # Run Part A on K4
    res_a = run_part_a(K4_CIPHERTEXT, all_perms_a, labels_a, periods=range(1, 16))
    t_a = time.perf_counter()

    # Run Part B on K4
    res_b = run_part_b(K4_CIPHERTEXT, max_outer_p=10)
    t_b = time.perf_counter()

    # Run Part C on K4
    res_c = run_part_c(K4_CIPHERTEXT, trans_perms_c, trans_labels_c)
    t_c = time.perf_counter()

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    overall_crib_best = max(res_a["crib_best"], res_b["crib_best"], res_c["crib_best"])
    overall_ioc_best = max(res_a["best_ioc"], res_b["best_ioc"], res_c["best_ioc"])

    print("\n=== Experiment H95: Sculpture Self-Keying ===")
    print(
        f"Part A (K1-K3 window rank-trans x periodic p=1..15): "
        f"tested={res_a['tested']:,}, crib_best={res_a['crib_best']}/24, "
        f"best_ioc={res_a['best_ioc']:.5f}, time={t_a - t_self:.2f}s"
    )
    print(f"  Part A best by p: {res_a['crib_best_by_p']}")
    for h in res_a["top_hits"][:3]:
        print(f"  Top A: {h}")

    print(
        f"Part B (Physical panel col-above/cumsum/diag x p=0..10): "
        f"tested={res_b['tested']:,}, crib_best={res_b['crib_best']}/24 "
        f"(p=0: {res_b['crib_best_p0']}/24), "
        f"best_ioc={res_b['best_ioc']:.5f}, time={t_b - t_a:.2f}s"
    )
    print(f"  Part B best by p: {res_b['crib_best_by_p']}")
    for h in res_b["top_hits"][:3]:
        print(f"  Top B: {h}")

    print(
        f"Part C (K1-K3 running key x w=2..6 col/K3rot/rev): "
        f"tested={res_c['tested']:,}, crib_best={res_c['crib_best']}/24, "
        f"best_ioc={res_c['best_ioc']:.5f}, time={t_c - t_b:.2f}s"
    )
    for h in res_c["top_hits"][:3]:
        print(f"  Top C: {h}")

    print(
        f"\nTOTAL: tested={total_tested:,}, crib_best={overall_crib_best}/24, "
        f"best_ioc={overall_ioc_best:.5f}, total_time={t_c - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
