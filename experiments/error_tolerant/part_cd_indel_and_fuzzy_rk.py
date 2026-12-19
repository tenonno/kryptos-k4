#!/usr/bin/env python3
"""Strict verification of K4 under 1-char indels (Part C) and Fuzzy Running Key (Part D).

Part C:
  1. 1-char insertion (98 chars: 2x49, 7x14) or 1-char deletion (96 chars: 3x32, 4x24, 6x16, 8x12)
     at any pos, allowing >= 23/24 crib matches (i.e. +1 substitution typo) for:
     - Periodic substitution (p=2..18, 6 modes: STD/KRY x Vig/Beau/Var), both crib-shift conventions.
     - Rectangular route transpositions + periodic substitution (p=1..12, 6 modes).
     - Small-width columnar transpositions (w=3,4,6,7) + periodic substitution (p=1..12, 6 modes).
  2. Autokey (PT/CT, L=1..12, 6 modes) + 1-char indel, 1-char typo, or independent halves / slip_pos reset.

Part D:
  Fuzzy Running Key over Carter & Mace (1923) Vol. I (261,680 chars), K1/K2/K3 PT/CT, and K0 Morse:
  - 12 variants: STD/KRY x Vig/Beau/Var x fwd/rev.
  - Allows crib gap in 42 +/- 3 (39..45).
  - Within each crib, allows up to 1-char indel and arbitrary substitutions (exact edit distance with <=1 indel).
  - Evaluates Englishness (IoC, empirical bigram log-likelihood) and 60 shuffled-K4 negative controls.

Mandatory planted synthetic positive tests are executed and asserted before K4 analysis.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import (
    autokey_vigenere_decrypt,
    recover_key_stream,
    vigenere_encrypt,
)
from k4.data import (
    CRIB_CHARS,
    CRIBS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
)
from k4.k123 import (
    K1_CIPHERTEXT,
    K2_CIPHERTEXT_RAW,
    K3_CIPHERTEXT_RAW,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)
from k4.stats import ENGLISH_FREQ, index_of_coincidence, monogram_log_likelihood

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "part_cd_results.json"

# Standard cache locations for Carter Vol. I
CACHE_CANDIDATES = [
    Path(tempfile.gettempdir()) / "carter_volume_rk_cache",
    Path(tempfile.gettempdir()) / "carter_volume_rk_cache",
]

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
MODES: list[str] = ["vigenere", "beaufort", "variant"]

# Precompute 6 mode specs: (name, alpha_name, mode)
MODE_SPECS: list[tuple[str, str, str]] = [
    (f"{a}_{m}", a, m) for a in ("STD", "KRY") for m in MODES
]

# English monogram log-prob array indexed by STD (0..25)
MONO_LOGP_STD = np.array(
    [math.log(ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET], dtype=np.float64
)

K0_MORSE_ACTUAL = (
    "EEVIRTUALLYEEEEEINVISIBLEEEDIGETALEEEINTERPRETATUEESHADOWEEFORCES"
    "EEEEELUCIDEEEMEMORYEETISYOUREEPOSITIONEESOSRQ"
)
K0_MORSE_CLEAN = (
    "VIRTUALLYINVISIBLEDIGETALINTERPRETATUSHADOWFORCESLUCIDMEMORYTISYOURPOSITION"
)


# =============================================================================
# Corpus & Bigram Scoring
# =============================================================================

def find_cache_dir() -> Path:
    for p in CACHE_CANDIDATES:
        if (p / "carter_vol1_clean.alpha").exists():
            return p
    raise FileNotFoundError(
        f"carter_vol1_clean.alpha not found in {[str(p) for p in CACHE_CANDIDATES]}"
    )


def build_bigram_matrix(reference_alpha: str) -> np.ndarray:
    """Build 26x26 log-probability bigram matrix (indexed by A=0..Z=25) with Laplace smoothing."""
    arr = np.frombuffer(reference_alpha.encode("ascii"), dtype=np.uint8) - 65
    counts = np.ones((26, 26), dtype=np.float64)  # Laplace +1
    np.add.at(counts, (arr[:-1], arr[1:]), 1.0)
    probs = counts / counts.sum(axis=1, keepdims=True)
    return np.log(probs)


def bigram_ll(text: str, bigram_mat: np.ndarray) -> float:
    clean = [ord(ch) - 65 for ch in text.upper() if "A" <= ch <= "Z"]
    if len(clean) < 2:
        return -10.0
    a = np.array(clean, dtype=np.int32)
    return float(bigram_mat[a[:-1], a[1:]].mean())


def score_english(text: str, bigram_mat: np.ndarray, exclude_indices: set[int] | None = None) -> dict[str, float]:
    """Compute IoC, bigram LL, and monogram LL on full text and non-crib text."""
    full_clean = "".join(ch for ch in text.upper() if "A" <= ch <= "Z")
    full_ioc = index_of_coincidence(full_clean)
    full_bi = bigram_ll(full_clean, bigram_mat)
    full_mono = monogram_log_likelihood(full_clean)
    if exclude_indices:
        nc = "".join(
            ch for i, ch in enumerate(text.upper())
            if i not in exclude_indices and "A" <= ch <= "Z"
        )
        nc_ioc = index_of_coincidence(nc)
        nc_bi = bigram_ll(nc, bigram_mat)
        nc_mono = monogram_log_likelihood(nc)
    else:
        nc_ioc, nc_bi, nc_mono = full_ioc, full_bi, full_mono
    return {
        "full_ioc": round(full_ioc, 5),
        "full_bigram_ll": round(full_bi, 4),
        "full_mono_ll": round(full_mono, 4),
        "noncrib_ioc": round(nc_ioc, 5),
        "noncrib_bigram_ll": round(nc_bi, 4),
        "noncrib_mono_ll": round(nc_mono, 4),
    }


def str_to_alpha_arr(text: str, alpha_name: str) -> np.ndarray:
    """Convert A-Z string (with optional '?') to int16 array (-1 for '?')."""
    mp = ALPHA_IDX[alpha_name]
    return np.array([mp.get(ch, -1) for ch in text], dtype=np.int16)


def alpha_arr_to_str(arr: np.ndarray, alpha_name: str) -> str:
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v)] if 0 <= int(v) < 26 else "?" for v in arr)


def decrypt_vals(c: np.ndarray, k: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vigenere":
        return (c - k) % 26
    elif mode == "beaufort":
        return (k - c) % 26
    elif mode == "variant":
        return (c + k) % 26
    raise ValueError(mode)


def key_from_cp(c: np.ndarray, p: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vigenere":
        return (c - p) % 26
    elif mode == "beaufort":
        return (c + p) % 26
    elif mode == "variant":
        return (p - c) % 26
    raise ValueError(mode)


def encrypt_vals(p: np.ndarray, k: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vigenere":
        return (p + k) % 26
    elif mode == "beaufort":
        return (k - p) % 26
    elif mode == "variant":
        return (p - k) % 26
    raise ValueError(mode)


# =============================================================================
# Part C.1: 1-char Indel + Periodic Substitution & Transpositions
# =============================================================================

def make_indel_variants(
    ct: str,
    cribs: dict[int, str],
) -> list[tuple[str, int, bool, str, list[tuple[int, str]]]]:
    """Generate all (kind, pos, shift_cribs, ct_mod, active_cribs) for 1-char insert (len+1) and delete (len-1).

    kind: 'ins' (insert '?' at pos in 0..len(ct) -> len+1) or 'del' (delete char at pos in 0..len(ct)-1 -> len-1).
    shift_cribs=True: observed crib index shifts with the indel.
    shift_cribs=False: crib indices stay fixed at original positions in the modified text.
    """
    n = len(ct)
    crib_items = sorted(cribs.items())
    out = []

    # 1-char insertion -> n+1 chars (models 1 char omitted during carving)
    for pos in range(n + 1):
        ct_mod = ct[:pos] + "?" + ct[pos:]
        # shift_cribs=True
        ac_shift = [(i if i < pos else i + 1, ch) for i, ch in crib_items]
        out.append(("ins", pos, True, ct_mod, ac_shift))
        # shift_cribs=False
        ac_fixed = [(i, ch) for i, ch in crib_items if i != pos]
        out.append(("ins", pos, False, ct_mod, ac_fixed))

    # 1-char deletion -> n-1 chars (models 1 extra char duplicated/inserted during carving)
    for pos in range(n):
        ct_mod = ct[:pos] + ct[pos + 1 :]
        # shift_cribs=True
        ac_shift = [
            (i if i < pos else i - 1, ch)
            for i, ch in crib_items
            if i != pos
        ]
        out.append(("del", pos, True, ct_mod, ac_shift))
        # shift_cribs=False
        ac_fixed = [(i, ch) for i, ch in crib_items if i < n - 1]
        out.append(("del", pos, False, ct_mod, ac_fixed))

    return out


def solve_periodic_exact(
    ct_arr: np.ndarray,
    crib_pos: np.ndarray,
    crib_p: np.ndarray,
    period: int,
    alpha_name: str,
    mode: str,
    bigram_mat: np.ndarray,
    min_matches: int = 23,
) -> dict[str, Any] | None:
    """Exact check for best periodic key of length `period`; reconstruct full PT if matches >= min_matches."""
    c_vals = ct_arr[crib_pos]
    valid = c_vals >= 0
    pos_v = crib_pos[valid]
    c_v = c_vals[valid]
    p_v = crib_p[valid]
    k_v = key_from_cp(c_v, p_v, mode)

    # Count max frequency per residue class
    residues = pos_v % period
    total_matches = 0
    key_choices: list[list[int]] = [[] for _ in range(period)]
    for r in range(period):
        kr = k_v[residues == r]
        if len(kr) == 0:
            key_choices[r] = []
            continue
        counts = np.bincount(kr, minlength=26)
        mx = int(counts.max())
        total_matches += mx
        key_choices[r] = [int(x) for x in np.where(counts == mx)[0]]

    if total_matches < min_matches:
        return None

    # Reconstruct optimal key: for unconstrained/tied residue classes, pick key maximizing monogram LL
    alpha = ALPHABETS[alpha_name]
    mono_alpha = np.array([MONO_LOGP_STD[ord(ch) - 65] for ch in alpha], dtype=np.float64)
    key = np.zeros(period, dtype=np.int16)
    n = len(ct_arr)
    for r in range(period):
        cands = key_choices[r] if key_choices[r] else list(range(26))
        if len(cands) == 1:
            key[r] = cands[0]
        else:
            coset_c = ct_arr[r:n:period]
            coset_c = coset_c[coset_c >= 0]
            best_k = cands[0]
            best_ll = -1e18
            for kc in cands:
                pv = decrypt_vals(coset_c, np.full_like(coset_c, kc), mode)
                ll = float(mono_alpha[pv].sum())
                if ll > best_ll:
                    best_ll = ll
                    best_k = kc
            key[r] = best_k

    # Decrypt full text
    idx = np.arange(n)
    k_stream = key[idx % period]
    pt_arr = np.where(ct_arr >= 0, decrypt_vals(ct_arr, k_stream, mode), -1)
    pt_str = alpha_arr_to_str(pt_arr, alpha_name)
    excl = set(int(x) for x in pos_v)
    eng = score_english(pt_str, bigram_mat, exclude_indices=excl)
    return {
        "matches": total_matches,
        "active_cribs": int(len(pos_v)),
        "period": period,
        "mode": f"{alpha_name}_{mode}",
        "key": "".join(alpha[int(x)] for x in key),
        "plaintext": pt_str,
        **eng,
    }


def scan_part_c1_periodic(
    ct: str,
    cribs: dict[int, str],
    bigram_mat: np.ndarray,
    periods: range = range(2, 19),
    min_matches: int = 23,
) -> dict[str, Any]:
    """Scan all 1-char indels x periods 2..18 x 6 modes."""
    variants = make_indel_variants(ct, cribs)
    hits: list[dict[str, Any]] = []
    tested = 0

    for kind, pos, shift_cribs, ct_mod, ac in variants:
        crib_pos = np.array([i for i, _ in ac], dtype=np.int32)
        for alpha_name in ("STD", "KRY"):
            ct_arr = str_to_alpha_arr(ct_mod, alpha_name)
            mp = ALPHA_IDX[alpha_name]
            crib_p = np.array([mp[ch] for _, ch in ac], dtype=np.int16)
            for mode in MODES:
                for p in periods:
                    tested += 1
                    res = solve_periodic_exact(
                        ct_arr, crib_pos, crib_p, p, alpha_name, mode, bigram_mat, min_matches=min_matches
                    )
                    if res is not None:
                        res["indel_kind"] = kind
                        res["indel_pos"] = pos
                        res["shift_cribs"] = shift_cribs
                        hits.append(res)

    hits.sort(key=lambda x: (-x["matches"], -x["noncrib_bigram_ll"], -x["noncrib_ioc"]))
    return {
        "configs_tested": tested,
        "hits_ge_23": len(hits),
        "hits_24": sum(1 for h in hits if h["matches"] >= 24),
        "top_hits": hits[:15],
    }


def build_rect_routes(rows: int, cols: int) -> list[tuple[str, np.ndarray]]:
    """Build standard rectangular route permutations (array `perm` where out[k] = in[perm[k]])."""
    n = rows * cols
    routes: list[tuple[str, list[int]]] = []

    # 1. Column-major reads from 4 corners
    for r_rev in (False, True):
        for c_rev in (False, True):
            r_seq = range(rows - 1, -1, -1) if r_rev else range(rows)
            c_seq = range(cols - 1, -1, -1) if c_rev else range(cols)
            perm = [r * cols + c for c in c_seq for r in r_seq]
            routes.append((f"col_{'B' if r_rev else 'T'}{'R' if c_rev else 'L'}", perm))

    # 2. Snake column-major reads (2 variants)
    for c_rev in (False, True):
        c_seq = list(range(cols - 1, -1, -1) if c_rev else range(cols))
        perm = []
        for idx_c, c in enumerate(c_seq):
            r_seq = range(rows - 1, -1, -1) if (idx_c % 2 == 1) else range(rows)
            perm.extend(r * cols + c for r in r_seq)
        routes.append((f"snake_col_{'R' if c_rev else 'L'}", perm))

    # 3. Snake row-major reads (2 variants)
    for r_rev in (False, True):
        r_seq = list(range(rows - 1, -1, -1) if r_rev else range(rows))
        perm = []
        for idx_r, r in enumerate(r_seq):
            c_seq = range(cols - 1, -1, -1) if (idx_r % 2 == 1) else range(cols)
            perm.extend(r * cols + c for c in c_seq)
        routes.append((f"snake_row_{'B' if r_rev else 'T'}", perm))

    # 4. Spiral CW inward and CCW inward
    for cw in (True, False):
        top, bottom, left, right = 0, rows - 1, 0, cols - 1
        perm = []
        while top <= bottom and left <= right:
            if cw:
                for c in range(left, right + 1):
                    perm.append(top * cols + c)
                top += 1
                for r in range(top, bottom + 1):
                    perm.append(r * cols + right)
                right -= 1
                if top <= bottom:
                    for c in range(right, left - 1, -1):
                        perm.append(bottom * cols + c)
                    bottom -= 1
                if left <= right:
                    for r in range(bottom, top - 1, -1):
                        perm.append(r * cols + left)
                    left += 1
            else:
                for r in range(top, bottom + 1):
                    perm.append(r * cols + left)
                left += 1
                for c in range(left, right + 1):
                    perm.append(bottom * cols + c)
                bottom -= 1
                if left <= right:
                    for r in range(bottom, top - 1, -1):
                        perm.append(r * cols + right)
                    right -= 1
                if top <= bottom:
                    for c in range(right, left - 1, -1):
                        perm.append(top * cols + c)
                    top += 1
        routes.append((f"spiral_{'CW' if cw else 'CCW'}", perm))

    # Deduplicate and include inverses
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[str, np.ndarray]] = []
    for name, p in routes:
        assert len(p) == n and len(set(p)) == n
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            out.append((f"{rows}x{cols}_{name}", np.array(p, dtype=np.int32)))
        inv = [0] * n
        for i, v in enumerate(p):
            inv[v] = i
        tinv = tuple(inv)
        if tinv not in seen:
            seen.add(tinv)
            out.append((f"{rows}x{cols}_{name}_inv", np.array(inv, dtype=np.int32)))
    return out


def vectorized_periodic_max_matches(k_mat: np.ndarray, pos_arr: np.ndarray, period: int) -> np.ndarray:
    """Given k_mat (M, C) with -1 for missing and crib positions pos_arr (C,), return max matches (M,) for `period`."""
    M = k_mat.shape[0]
    total = np.zeros(M, dtype=np.int16)
    res = pos_arr % period
    for r in range(period):
        cols = np.where(res == r)[0]
        if len(cols) == 0:
            continue
        sub = k_mat[:, cols]  # (M, s)
        s = sub.shape[1]
        if s == 1:
            total += (sub[:, 0] >= 0).astype(np.int16)
        else:
            # Pairwise equality (M, s, s), ignoring -1
            valid = sub >= 0
            eq = (sub[:, :, None] == sub[:, None, :]) & valid[:, :, None] & valid[:, None, :]
            total += eq.sum(axis=2).max(axis=1).astype(np.int16)
    return total


def build_columnar_perms(n: int, width: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Return (key_orders, inv_perms) of shape (width!, n) where PT_after_undo[i] = CT[inv_perm[i]].

    Encryption: write row-by-row into `width` columns, read columns in order `order`.
    So CT[j] = PT[enc_perm[j]], hence PT[i] = CT[inv_perm[i]].
    """
    full_rows, rem = divmod(n, width)
    col_lens = [full_rows + (1 if c < rem else 0) for c in range(width)]
    col_cells = [[r * width + c for r in range(col_lens[c])] for c in range(width)]

    orders = list(itertools.permutations(range(width)))
    inv_perms = np.empty((len(orders), n), dtype=np.int32)
    for idx_o, order in enumerate(orders):
        j = 0
        for c in order:
            for cell in col_cells[c]:
                inv_perms[idx_o, cell] = j
                j += 1
    return orders, inv_perms


def scan_part_c1_routes_and_columnar(
    ct: str,
    cribs: dict[int, str],
    bigram_mat: np.ndarray,
    periods: range = range(1, 13),
    min_matches: int = 23,
) -> dict[str, Any]:
    """Scan rectangular route transpositions (98: 2x49, 7x14; 96: 3x32, 4x24, 6x16, 8x12)
    and small-width columnar transpositions (w=3,4,6,7) with periodic substitution (p=1..12, 6 modes).
    """
    n = len(ct)
    crib_items = sorted(cribs.items())

    # Prebuild rectangular routes
    routes_98 = []
    for r, c in ((2, 49), (49, 2), (7, 14), (14, 7)):
        routes_98.extend(build_rect_routes(r, c))
    routes_96 = []
    for r, c in ((3, 32), (32, 3), (4, 24), (24, 4), (6, 16), (16, 6), (8, 12), (12, 8)):
        routes_96.extend(build_rect_routes(r, c))

    route_hits: list[dict[str, Any]] = []
    route_tested = 0

    def run_routes_for_len(kind: str, target_len: int, routes: list[tuple[str, np.ndarray]]) -> None:
        nonlocal route_tested
        perm_mat = np.stack([p for _, p in routes], axis=0)  # (R, target_len)
        route_names = [nm for nm, _ in routes]
        pos_range = range(n + 1) if kind == "ins" else range(n)
        for pos in pos_range:
            ct_mod = (ct[:pos] + "?" + ct[pos:]) if kind == "ins" else (ct[:pos] + ct[pos + 1 :])
            for shift_cribs in (True, False):
                if kind == "ins":
                    ac = [(i if i < pos else i + 1, ch) for i, ch in crib_items] if shift_cribs else [(i, ch) for i, ch in crib_items if i != pos]
                else:
                    ac = [(i if i < pos else i - 1, ch) for i, ch in crib_items if i != pos] if shift_cribs else [(i, ch) for i, ch in crib_items if i < target_len]
                c_pos = np.array([i for i, _ in ac], dtype=np.int32)
                gathered_idx = perm_mat[:, c_pos]  # (R, C)

                for alpha_name in ("STD", "KRY"):
                    ct_arr = str_to_alpha_arr(ct_mod, alpha_name)
                    mp = ALPHA_IDX[alpha_name]
                    c_p = np.array([mp[ch] for _, ch in ac], dtype=np.int16)
                    c_vals = ct_arr[gathered_idx]  # (R, C)
                    valid = c_vals >= 0
                    for mode in MODES:
                        k_mat = np.where(valid, key_from_cp(c_vals, c_p[None, :], mode), -1)
                        for p in periods:
                            route_tested += len(routes)
                            scores = vectorized_periodic_max_matches(k_mat, c_pos, p)
                            good = np.where(scores >= min_matches)[0]
                            for r_i in good:
                                # Reconstruct full plaintext
                                un_ct = ct_arr[perm_mat[r_i]]
                                res = solve_periodic_exact(
                                    un_ct, c_pos, c_p, p, alpha_name, mode, bigram_mat, min_matches=min_matches
                                )
                                if res is not None:
                                    res["indel_kind"] = kind
                                    res["indel_pos"] = pos
                                    res["shift_cribs"] = shift_cribs
                                    res["route"] = route_names[int(r_i)]
                                    route_hits.append(res)

    run_routes_for_len("ins", n + 1, routes_98)
    run_routes_for_len("del", n - 1, routes_96)

    route_hits.sort(key=lambda x: (-x["matches"], -x["noncrib_bigram_ll"], -x["noncrib_ioc"]))

    # Small-width columnar transpositions (w=3,4,6 on 96-char exact & 98-char; w=7 on 98-char exact & 96-char)
    # To keep runtime fast (~10-20s), run exact rectangles for w=7 on 98-char (shift_cribs=True & False),
    # and w=3,4,6 on both 96-char and 98-char (shift_cribs=True & False).
    col_hits: list[dict[str, Any]] = []
    col_tested = 0

    col_jobs: list[tuple[str, int, int, tuple[bool, ...]]] = [
        ("del", n - 1, 3, (True, False)),
        ("del", n - 1, 4, (True, False)),
        ("del", n - 1, 6, (True, False)),
        ("ins", n + 1, 3, (True, False)),
        ("ins", n + 1, 4, (True, False)),
        ("ins", n + 1, 6, (True, False)),
        ("ins", n + 1, 7, (True, False)),  # 7x14 exact!
        ("del", n - 1, 7, (True,)),        # ragged 96-char shift_cribs=True
    ]

    for kind, target_len, width, shift_opts in col_jobs:
        orders, inv_perms = build_columnar_perms(target_len, width)
        n_orders = len(orders)
        pos_range = range(n + 1) if kind == "ins" else range(n)
        for pos in pos_range:
            ct_mod = (ct[:pos] + "?" + ct[pos:]) if kind == "ins" else (ct[:pos] + ct[pos + 1 :])
            for shift_cribs in shift_opts:
                if kind == "ins":
                    ac = [(i if i < pos else i + 1, ch) for i, ch in crib_items] if shift_cribs else [(i, ch) for i, ch in crib_items if i != pos]
                else:
                    ac = [(i if i < pos else i - 1, ch) for i, ch in crib_items if i != pos] if shift_cribs else [(i, ch) for i, ch in crib_items if i < target_len]
                c_pos = np.array([i for i, _ in ac], dtype=np.int32)
                gathered_idx = inv_perms[:, c_pos]  # (W!, C)

                for alpha_name in ("STD", "KRY"):
                    ct_arr = str_to_alpha_arr(ct_mod, alpha_name)
                    mp = ALPHA_IDX[alpha_name]
                    c_p = np.array([mp[ch] for _, ch in ac], dtype=np.int16)
                    c_vals = ct_arr[gathered_idx]  # (W!, C)
                    valid = c_vals >= 0
                    for mode in MODES:
                        k_mat = np.where(valid, key_from_cp(c_vals, c_p[None, :], mode), -1)
                        for p in periods:
                            col_tested += n_orders
                            scores = vectorized_periodic_max_matches(k_mat, c_pos, p)
                            good = np.where(scores >= min_matches)[0]
                            for o_i in good:
                                un_ct = ct_arr[inv_perms[o_i]]
                                res = solve_periodic_exact(
                                    un_ct, c_pos, c_p, p, alpha_name, mode, bigram_mat, min_matches=min_matches
                                )
                                if res is not None:
                                    res["indel_kind"] = kind
                                    res["indel_pos"] = pos
                                    res["shift_cribs"] = shift_cribs
                                    res["width"] = width
                                    res["col_order"] = list(orders[int(o_i)])
                                    col_hits.append(res)

    col_hits.sort(key=lambda x: (-x["matches"], -x["noncrib_bigram_ll"], -x["noncrib_ioc"]))
    return {
        "rect_routes": {
            "configs_tested": route_tested,
            "hits_ge_23": len(route_hits),
            "hits_24": sum(1 for h in route_hits if h["matches"] >= 24),
            "top_hits": route_hits[:15],
        },
        "columnar": {
            "configs_tested": col_tested,
            "hits_ge_23": len(col_hits),
            "hits_24": sum(1 for h in col_hits if h["matches"] >= 24),
            "top_hits": col_hits[:15],
        },
    }


# =============================================================================
# Part C.2: Autokey (PT/CT, L=1..12) + 1-char Indel / 1-char Typo / Half-Split
# =============================================================================

def pt_autokey_propagate(
    ct_arr: np.ndarray,
    seed_start: int,
    seed_vals: np.ndarray,
    L: int,
    mode: str,
) -> np.ndarray:
    """Given PT[seed_start .. seed_start+L-1], uniquely propagate PT forward and backward.

    Returns int16 array of length len(ct_arr) (-1 where unknown/blocked by '?').
    """
    n = len(ct_arr)
    pt = np.full(n, -1, dtype=np.int16)
    pt[seed_start : seed_start + L] = seed_vals

    # Forward: P[i] = Dec(C[i], P[i - L])
    for i in range(seed_start + L, n):
        c = int(ct_arr[i])
        k = int(pt[i - L])
        if c >= 0 and k >= 0:
            if mode == "vigenere":
                pt[i] = (c - k) % 26
            elif mode == "beaufort":
                pt[i] = (k - c) % 26
            else:
                pt[i] = (c + k) % 26

    # Backward: P[i - L] = KeyFromCP(C[i], P[i])
    for i in range(seed_start + L - 1, L - 1, -1):
        c = int(ct_arr[i])
        p = int(pt[i])
        if c >= 0 and p >= 0:
            if mode == "vigenere":
                pt[i - L] = (c - p) % 26
            elif mode == "beaufort":
                pt[i - L] = (c + p) % 26
            else:
                pt[i - L] = (p - c) % 26
    return pt


def ct_autokey_decrypt_from_ct(ct_arr: np.ndarray, L: int, mode: str) -> np.ndarray:
    """For i >= L, P[i] = Dec(C[i], C[i - L]). Positions 0..L-1 remain -1."""
    n = len(ct_arr)
    pt = np.full(n, -1, dtype=np.int16)
    c_cur = ct_arr[L:]
    c_prev = ct_arr[:-L]
    valid = (c_cur >= 0) & (c_prev >= 0)
    pt[L:] = np.where(valid, decrypt_vals(c_cur, c_prev, mode), -1)
    return pt


def scan_part_c2_autokey(
    ct: str,
    cribs: dict[int, str],
    bigram_mat: np.ndarray,
    L_range: range = range(1, 13),
    min_matches: int = 23,
) -> dict[str, Any]:
    """Scan PT/CT Autokey (L=1..12, 6 modes) under:
    (a) 1-char indel (ins/del at any pos, shift_cribs=True/False)
    (b) 1-char ciphertext substitution error at any pos in 0..96 with any replacement 0..25
    (c) Independent halves (0..45 and 46..end) / state reset between cribs.
    """
    hits_indel: list[dict[str, Any]] = []
    hits_typo: list[dict[str, Any]] = []
    hits_split: list[dict[str, Any]] = []
    tested_indel = 0
    tested_typo = 0
    tested_split = 0

    # --- (a) 1-char indel (CT98 and CT96) ---
    variants = make_indel_variants(ct, cribs)
    for kind, pos, shift_cribs, ct_mod, ac in variants:
        crib_map = dict(ac)
        crib_pos = np.array([i for i, _ in ac], dtype=np.int32)
        # Find contiguous start of EASTNORTHEAST (first crib)
        first_crib_start = min(i for i, _ in ac if i < 45)
        for alpha_name in ("STD", "KRY"):
            ct_arr = str_to_alpha_arr(ct_mod, alpha_name)
            mp = ALPHA_IDX[alpha_name]
            crib_p = np.array([mp[ch] for _, ch in ac], dtype=np.int16)
            for mode in MODES:
                for L in L_range:
                    # CT-autokey
                    tested_indel += 1
                    pt_ct = ct_autokey_decrypt_from_ct(ct_arr, L, mode)
                    m_ct = int(np.sum(pt_ct[crib_pos] == crib_p))
                    if m_ct >= min_matches:
                        pt_str = alpha_arr_to_str(pt_ct, alpha_name)
                        hits_indel.append({
                            "autokey": "CT",
                            "L": L,
                            "mode": f"{alpha_name}_{mode}",
                            "indel_kind": kind,
                            "indel_pos": pos,
                            "shift_cribs": shift_cribs,
                            "matches": m_ct,
                            "plaintext": pt_str,
                            **score_english(pt_str, bigram_mat, exclude_indices=set(crib_map.keys())),
                        })

                    # PT-autokey: seed from first L contiguous chars of EASTNORTHEAST if available
                    tested_indel += 1
                    seed_ok = all((first_crib_start + j) in crib_map for j in range(L))
                    if seed_ok:
                        seed_vals = np.array([mp[crib_map[first_crib_start + j]] for j in range(L)], dtype=np.int16)
                        pt_pt = pt_autokey_propagate(ct_arr, first_crib_start, seed_vals, L, mode)
                        m_pt = int(np.sum(pt_pt[crib_pos] == crib_p))
                        if m_pt >= min_matches:
                            pt_str = alpha_arr_to_str(pt_pt, alpha_name)
                            hits_indel.append({
                                "autokey": "PT",
                                "L": L,
                                "mode": f"{alpha_name}_{mode}",
                                "indel_kind": kind,
                                "indel_pos": pos,
                                "shift_cribs": shift_cribs,
                                "matches": m_pt,
                                "plaintext": pt_str,
                                **score_english(pt_str, bigram_mat, exclude_indices=set(crib_map.keys())),
                            })

    # --- (b) 1-char substitution typo in 97-char CT at any err_pos in 0..96 x 26 letters ---
    crib_items = sorted(cribs.items())
    c_pos_97 = np.array([i for i, _ in crib_items], dtype=np.int32)
    crib_set_97 = set(cribs.keys())
    for alpha_name in ("STD", "KRY"):
        base_ct = str_to_alpha_arr(ct, alpha_name)
        mp = ALPHA_IDX[alpha_name]
        c_p_97 = np.array([mp[ch] for _, ch in crib_items], dtype=np.int16)
        seed_e = np.array([mp[cribs[21 + j]] for j in range(13)], dtype=np.int16)

        for mode in MODES:
            for L in L_range:
                # CT-autokey: check base first, then all 97*26 single-char edits
                # Only positions in crib_set or crib_set - L can change crib matches
                rel_pos = sorted({p for p in crib_set_97} | {p - L for p in crib_set_97 if p - L >= 0})
                for err_pos in rel_pos:
                    orig_v = int(base_ct[err_pos])
                    for rep in range(26):
                        if rep == orig_v:
                            continue
                        tested_typo += 1
                        mut = base_ct.copy()
                        mut[err_pos] = rep
                        pt_ct = ct_autokey_decrypt_from_ct(mut, L, mode)
                        m_ct = int(np.sum(pt_ct[c_pos_97] == c_p_97))
                        if m_ct >= min_matches:
                            pt_str = alpha_arr_to_str(pt_ct, alpha_name)
                            hits_typo.append({
                                "autokey": "CT",
                                "L": L,
                                "mode": f"{alpha_name}_{mode}",
                                "err_pos": err_pos,
                                "orig_char": ALPHABETS[alpha_name][orig_v],
                                "rep_char": ALPHABETS[alpha_name][rep],
                                "matches": m_ct,
                                "plaintext": pt_str,
                                **score_english(pt_str, bigram_mat, exclude_indices=crib_set_97),
                            })

                # PT-autokey: seed from 21..21+L-1, propagate forward to 73.
                # Only err_pos in 21+L .. 73 can affect forward propagation from 21..21+L-1 into 21..73!
                # (Also if err_pos is in 21..21+L-1, it only affects backward propagation.)
                for err_pos in range(21 + L, 74):
                    orig_v = int(base_ct[err_pos])
                    # Quick precheck: if there are already >1 mismatches strictly BEFORE err_pos, skip!
                    pt_base = pt_autokey_propagate(base_ct, 21, seed_e[:L], L, mode)
                    pre_mask = c_pos_97 < err_pos
                    pre_mismatches = int(np.sum(pt_base[c_pos_97[pre_mask]] != c_p_97[pre_mask]))
                    if pre_mismatches > (24 - min_matches):
                        tested_typo += 25
                        continue
                    for rep in range(26):
                        if rep == orig_v:
                            continue
                        tested_typo += 1
                        mut = base_ct.copy()
                        mut[err_pos] = rep
                        pt_pt = pt_autokey_propagate(mut, 21, seed_e[:L], L, mode)
                        m_pt = int(np.sum(pt_pt[c_pos_97] == c_p_97))
                        if m_pt >= min_matches:
                            pt_str = alpha_arr_to_str(pt_pt, alpha_name)
                            hits_typo.append({
                                "autokey": "PT",
                                "L": L,
                                "mode": f"{alpha_name}_{mode}",
                                "err_pos": err_pos,
                                "orig_char": ALPHABETS[alpha_name][orig_v],
                                "rep_char": ALPHABETS[alpha_name][rep],
                                "matches": m_pt,
                                "plaintext": pt_str,
                                **score_english(pt_str, bigram_mat, exclude_indices=crib_set_97),
                            })

    # --- (c) Independent halves (0..45 and 46..96) / state reset between cribs ---
    c_pos_h1 = np.array([i for i in range(21, 34)], dtype=np.int32)
    c_pos_h2 = np.array([i for i in range(63, 74)], dtype=np.int32)
    for alpha_name in ("STD", "KRY"):
        base_ct = str_to_alpha_arr(ct, alpha_name)
        mp = ALPHA_IDX[alpha_name]
        c_p_h1 = np.array([mp[cribs[i]] for i in c_pos_h1], dtype=np.int16)
        c_p_h2 = np.array([mp[cribs[i]] for i in c_pos_h2], dtype=np.int16)
        for mode in MODES:
            for L in L_range:
                # PT-autokey independent halves:
                # Half 1 seeded from 21..21+L-1 (always valid since L<=12<13)
                pt1 = pt_autokey_propagate(base_ct[:46], 21, c_p_h1[:L], L, mode)
                m1 = int(np.sum(pt1[c_pos_h1] == c_p_h1))
                # Half 2 (indices 46..96 -> shifted by 46, so BERLINCLOCK is at 17..27)
                if L <= 11:
                    tested_split += 1
                    pt2 = pt_autokey_propagate(base_ct[46:], 17, c_p_h2[:L], L, mode)
                    m2 = int(np.sum(pt2[c_pos_h2 - 46] == c_p_h2))
                    if m1 + m2 >= min_matches:
                        pt_full = np.concatenate([pt1, pt2])
                        pt_str = alpha_arr_to_str(pt_full, alpha_name)
                        hits_split.append({
                            "autokey": "PT_split_halves",
                            "L": L,
                            "mode": f"{alpha_name}_{mode}",
                            "matches_h1": m1,
                            "matches_h2": m2,
                            "matches": m1 + m2,
                            "free_crib_checks": (13 - L) + (11 - L),
                            "plaintext": pt_str,
                            **score_english(pt_str, bigram_mat, exclude_indices=crib_set_97),
                        })
                else:
                    # L == 12: 1 unknown letter at pos 74 (shifted 28) -> try all 26
                    best_h2 = None
                    for v74 in range(26):
                        tested_split += 1
                        seed2 = np.append(c_p_h2, np.int16(v74))
                        pt2 = pt_autokey_propagate(base_ct[46:], 17, seed2, L, mode)
                        m2 = int(np.sum(pt2[c_pos_h2 - 46] == c_p_h2))
                        if m1 + m2 >= min_matches:
                            pt_full = np.concatenate([pt1, pt2])
                            pt_str = alpha_arr_to_str(pt_full, alpha_name)
                            sc = score_english(pt_str, bigram_mat, exclude_indices=crib_set_97)
                            cand = {
                                "autokey": "PT_split_halves",
                                "L": L,
                                "mode": f"{alpha_name}_{mode}",
                                "matches_h1": m1,
                                "matches_h2": m2,
                                "matches": m1 + m2,
                                "free_crib_checks": (13 - L) + max(0, 11 - L),
                                "plaintext": pt_str,
                                **sc,
                            }
                            if best_h2 is None or cand["noncrib_bigram_ll"] > best_h2["noncrib_bigram_ll"]:
                                best_h2 = cand
                    if best_h2 is not None:
                        hits_split.append(best_h2)

    hits_indel.sort(key=lambda x: (-x["matches"], -x["noncrib_bigram_ll"]))
    hits_typo.sort(key=lambda x: (-x["matches"], -x["noncrib_bigram_ll"]))
    hits_split.sort(key=lambda x: (-x["noncrib_bigram_ll"], -x["noncrib_ioc"]))
    return {
        "indel": {
            "configs_tested": tested_indel,
            "hits_ge_23": len(hits_indel),
            "top_hits": hits_indel[:15],
        },
        "single_typo": {
            "configs_tested": tested_typo,
            "hits_ge_23": len(hits_typo),
            "top_hits": hits_typo[:15],
        },
        "split_halves": {
            "configs_tested": tested_split,
            "hits_ge_23": len(hits_split),
            "top_hits": hits_split[:15],
        },
    }


# =============================================================================
# Part D: Fuzzy Running Key (1-char Indel + up to 2-char Substitution Tolerance)
# =============================================================================

def exact_fuzzy_edit_dist_1indel(text_arr: np.ndarray, pat_arr: np.ndarray) -> np.ndarray:
    """Compute exact minimum edit distance (substitutions + at most 1 indel) of `pat_arr` (len m)
    starting at every position `s` in `text_arr` (len N).

    Returns uint8 array `ed` of length N - m (valid for s in 0 .. N - m - 1).
    Cases covered at each start position s:
      - 0 indels: align pat[0..m-1] with text[s..s+m-1] -> cost = mismatches
      - 1 deletion in text (text is 1 char shorter): align pat[:d]+pat[d+1:] with text[s..s+m-2]
        for any d in 0..m-1 -> cost = 1 + mismatches
      - 1 insertion in text (text has 1 extra char): align pat[:k]+?+pat[k:] with text[s..s+m]
        for any k in 1..m-1 -> cost = 1 + mismatches
    """
    N = len(text_arr)
    m = len(pat_arr)
    L = N - m  # safe for s + m <= N - 1 (i.e. s + m + 1 <= N)
    if L <= 0:
        return np.empty(0, dtype=np.uint8)

    # Prefix matches: pref[k][s] = sum_{j=0..k-1} (text[s+j] == pat[j])
    pref = np.zeros((m + 1, L), dtype=np.uint8)
    for j in range(m):
        pref[j + 1] = pref[j] + (text_arr[j : j + L] == pat_arr[j])

    # 0-indel edit distance
    best_ed = (m - pref[m]).copy()

    # 1 deletion in text at pattern index d in 0..m-1:
    # text[s + j - 1] == pat[j] for j = d+1 .. m-1
    suff_del = np.zeros(L, dtype=np.uint8)
    for d in range(m - 1, -1, -1):
        # matches = pref[d] + suff_del (out of m-1); ed = 1 + (m - 1 - matches) = m - matches
        ed_d = m - (pref[d] + suff_del)
        np.minimum(best_ed, ed_d, out=best_ed)
        if d > 0:
            suff_del = suff_del + (text_arr[d - 1 : d - 1 + L] == pat_arr[d])

    # 1 insertion in text before pattern index k in 1..m-1:
    # text[s + j + 1] == pat[j] for j = k .. m-1
    suff_ins = np.zeros(L, dtype=np.uint8)
    for k in range(m - 1, 0, -1):
        suff_ins = suff_ins + (text_arr[k + 1 : k + 1 + L] == pat_arr[k])
        # matches = pref[k] + suff_ins (out of m); ed = 1 + (m - matches)
        ed_k = (m + 1) - (pref[k] + suff_ins)
        np.minimum(best_ed, ed_k, out=best_ed)

    return best_ed


def scan_fuzzy_rk_corpus(
    ct: str,
    corpus_text: str,
    corpus_name: str,
    bigram_mat: np.ndarray,
    gaps: tuple[int, ...] = (39, 40, 41, 42, 43, 44, 45),
    top_k: int = 10,
) -> dict[str, Any]:
    """Scan a corpus (forward & reversed) x 6 cipher modes for fuzzy Running Key hits."""
    c1_str = ct[21:34]
    c2_str = ct[63:74]
    p1_str = "EASTNORTHEAST"
    p2_str = "BERLINCLOCK"

    # Precompute required key strings for all 6 modes (as ASCII 0..25 uint8 arrays)
    mode_keys: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    for mode_label, alpha_name, mode in MODE_SPECS:
        k1_str = recover_key_stream(c1_str, p1_str, ALPHABETS[alpha_name], mode)
        k2_str = recover_key_stream(c2_str, p2_str, ALPHABETS[alpha_name], mode)
        k1_arr = np.frombuffer(k1_str.encode("ascii"), dtype=np.uint8) - 65
        k2_arr = np.frombuffer(k2_str.encode("ascii"), dtype=np.uint8) - 65
        mode_keys.append((mode_label, alpha_name, mode, k1_arr, k2_arr))

    directions = [("fwd", corpus_text), ("rev", corpus_text[::-1])]
    max_gap = max(gaps)
    best_hits: list[dict[str, Any]] = []
    global_min_ed = 99
    min_ed1_seen = 99
    min_ed2_seen = 99
    hits_ed_le_4 = 0
    hits_crib1_le_2 = 0
    hits_crib2_le_2 = 0

    for dir_name, text in directions:
        N = len(text)
        if N < 60:
            continue
        t_arr = np.frombuffer(text.encode("ascii"), dtype=np.uint8) - 65
        for mode_label, alpha_name, mode, k1_arr, k2_arr in mode_keys:
            ed1 = exact_fuzzy_edit_dist_1indel(t_arr, k1_arr)  # len N - 13
            ed2 = exact_fuzzy_edit_dist_1indel(t_arr, k2_arr)  # len N - 11
            valid_len = min(len(ed1), len(ed2) - max_gap)
            if valid_len <= 0:
                continue

            m1 = int(ed1[:valid_len].min())
            m2 = int(ed2[:valid_len + max_gap].min())
            if m1 < min_ed1_seen:
                min_ed1_seen = m1
            if m2 < min_ed2_seen:
                min_ed2_seen = m2
            hits_crib1_le_2 += int(np.sum(ed1[:valid_len] <= 2))
            hits_crib2_le_2 += int(np.sum(ed2[:valid_len + max_gap] <= 2))

            # Best gap in gaps for each start s
            ed2_best = np.full(valid_len, 99, dtype=np.uint8)
            best_gap_arr = np.full(valid_len, 42, dtype=np.int16)
            for g in gaps:
                sub2 = ed2[g : g + valid_len]
                better = sub2 < ed2_best
                ed2_best = np.where(better, sub2, ed2_best)
                best_gap_arr = np.where(better, g, best_gap_arr)

            total_ed = ed1[:valid_len].astype(np.int16) + ed2_best.astype(np.int16)
            cur_min = int(total_ed.min())
            if cur_min < global_min_ed:
                global_min_ed = cur_min
            hits_ed_le_4 += int(np.sum(total_ed <= 4))

            # Collect top candidates from this (dir, mode)
            k_take = min(top_k, valid_len)
            top_idx = np.argpartition(total_ed, k_take - 1)[:k_take]
            top_idx = top_idx[np.argsort(total_ed[top_idx])]
            for s in top_idx:
                s_int = int(s)
                ted = int(total_ed[s_int])
                e1 = int(ed1[s_int])
                e2 = int(ed2_best[s_int])
                gap_val = int(best_gap_arr[s_int])
                # Decrypt 97-char window anchored at s_int - 21 (if in bounds)
                key_start = s_int - 21
                if 0 <= key_start and key_start + len(ct) <= N:
                    key_slice = text[key_start : key_start + len(ct)]
                    c_a = str_to_alpha_arr(ct, alpha_name)
                    k_a = str_to_alpha_arr(key_slice, alpha_name)
                    pt_a = decrypt_vals(c_a, k_a, mode)
                    pt_str = alpha_arr_to_str(pt_a, alpha_name)
                    eng = score_english(pt_str, bigram_mat, exclude_indices=set(CRIB_CHARS.keys()))
                else:
                    key_slice = ""
                    pt_str = ""
                    eng = {
                        "full_ioc": 0.0,
                        "full_bigram_ll": -10.0,
                        "full_mono_ll": -10.0,
                        "noncrib_ioc": 0.0,
                        "noncrib_bigram_ll": -10.0,
                        "noncrib_mono_ll": -10.0,
                    }
                best_hits.append({
                    "corpus": corpus_name,
                    "direction": dir_name,
                    "mode": mode_label,
                    "crib1_offset": s_int,
                    "key_start_offset": key_start,
                    "gap": gap_val,
                    "ed1": e1,
                    "ed2": e2,
                    "total_ed": ted,
                    "fuzzy_matches_of_24": 24 - ted,
                    "key_snippet_c1": text[s_int : s_int + 13],
                    "key_snippet_c2": text[s_int + gap_val : s_int + gap_val + 11],
                    "plaintext": pt_str,
                    **eng,
                })

    best_hits.sort(key=lambda x: (x["total_ed"], -x["noncrib_bigram_ll"], -x["noncrib_ioc"]))
    return {
        "corpus": corpus_name,
        "corpus_len": len(corpus_text),
        "global_min_ed": global_min_ed,
        "best_fuzzy_matches_of_24": 24 - global_min_ed if global_min_ed < 99 else 0,
        "min_ed1_seen": min_ed1_seen,
        "min_ed2_seen": min_ed2_seen,
        "hits_total_ed_le_4": hits_ed_le_4,
        "hits_crib1_ed_le_2": hits_crib1_le_2,
        "hits_crib2_ed_le_2": hits_crib2_le_2,
        "top_hits": best_hits[:top_k],
    }


def run_shuffled_controls_part_d(
    carter_text: str,
    bigram_mat: np.ndarray,
    n_trials: int = 60,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Run n_trials shuffled-K4 negative controls against the real Carter Vol. I corpus (all 12 variants)."""
    rng = random.Random(seed)
    base_chars = list(K4_CIPHERTEXT)
    min_eds: list[int] = []
    best_bi_lls: list[float] = []
    best_iocs: list[float] = []

    # Pre-encode forward & reverse Carter once
    t_fwd = np.frombuffer(carter_text.encode("ascii"), dtype=np.uint8) - 65
    t_rev = t_fwd[::-1].copy()
    gaps = (39, 40, 41, 42, 43, 44, 45)
    max_gap = 45
    p1_str = "EASTNORTHEAST"
    p2_str = "BERLINCLOCK"

    for _ in range(n_trials):
        shuf = base_chars[:]
        rng.shuffle(shuf)
        shuf_ct = "".join(shuf)
        c1_str = shuf_ct[21:34]
        c2_str = shuf_ct[63:74]

        trial_min_ed = 99
        best_info = None
        for dir_idx, t_arr in enumerate((t_fwd, t_rev)):
            for mode_label, alpha_name, mode in MODE_SPECS:
                k1_str = recover_key_stream(c1_str, p1_str, ALPHABETS[alpha_name], mode)
                k2_str = recover_key_stream(c2_str, p2_str, ALPHABETS[alpha_name], mode)
                k1_arr = np.frombuffer(k1_str.encode("ascii"), dtype=np.uint8) - 65
                k2_arr = np.frombuffer(k2_str.encode("ascii"), dtype=np.uint8) - 65
                ed1 = exact_fuzzy_edit_dist_1indel(t_arr, k1_arr)
                ed2 = exact_fuzzy_edit_dist_1indel(t_arr, k2_arr)
                valid_len = min(len(ed1), len(ed2) - max_gap)
                ed2_best = ed2[gaps[0] : gaps[0] + valid_len].copy()
                for g in gaps[1:]:
                    np.minimum(ed2_best, ed2[g : g + valid_len], out=ed2_best)
                total_ed = ed1[:valid_len].astype(np.int16) + ed2_best.astype(np.int16)
                m = int(total_ed.min())
                if m < trial_min_ed:
                    trial_min_ed = m
                    s_int = int(np.argmin(total_ed))
                    best_info = (dir_idx, alpha_name, mode, s_int)

        min_eds.append(trial_min_ed)
        if best_info is not None:
            dir_idx, alpha_name, mode, s_int = best_info
            text_ref = carter_text if dir_idx == 0 else carter_text[::-1]
            ks = s_int - 21
            if 0 <= ks and ks + len(shuf_ct) <= len(text_ref):
                c_a = str_to_alpha_arr(shuf_ct, alpha_name)
                k_a = str_to_alpha_arr(text_ref[ks : ks + len(shuf_ct)], alpha_name)
                pt_str = alpha_arr_to_str(decrypt_vals(c_a, k_a, mode), alpha_name)
                eng = score_english(pt_str, bigram_mat, exclude_indices=set(CRIB_CHARS.keys()))
                best_bi_lls.append(eng["noncrib_bigram_ll"])
                best_iocs.append(eng["noncrib_ioc"])

    return {
        "n_trials": n_trials,
        "min_ed_min": int(min(min_eds)),
        "min_ed_median": float(np.median(min_eds)),
        "min_ed_mean": round(float(np.mean(min_eds)), 3),
        "min_ed_max": int(max(min_eds)),
        "best_fuzzy_matches_mean": round(24.0 - float(np.mean(min_eds)), 3),
        "best_fuzzy_matches_max": 24 - int(min(min_eds)),
        "noncrib_bigram_ll_mean": round(float(np.mean(best_bi_lls)), 4) if best_bi_lls else None,
        "noncrib_ioc_mean": round(float(np.mean(best_iocs)), 5) if best_iocs else None,
        "all_min_eds": min_eds,
    }


# =============================================================================
# Planted Synthetic Positive Tests (Mandatory Assertions)
# =============================================================================

def run_synthetic_positive_tests(
    carter_text: str,
    smith_text: str,
    bigram_mat: np.ndarray,
) -> dict[str, Any]:
    """Run planted positive controls for Part C.1, Part C.2, and Part D; assert 100% detection."""
    report: dict[str, Any] = {}

    # Helper to plant cribs into an English snippet
    def make_planted_pt(base: str, length: int, crib_positions: dict[int, str]) -> str:
        chars = list(base[:length])
        for start, word in crib_positions.items():
            for off, ch in enumerate(word):
                chars[start + off] = ch
        return "".join(chars)

    # --- Test 1: Part C.1a — Periodic Sub (KRY Vigenere, p=10) + 1-char deletion + 1-char typo ---
    pt98 = make_planted_pt(smith_text[1000:], 98, {21: "EASTNORTHEAST", 64: "BERLINCLOCK"})
    ct98_full = vigenere_encrypt(pt98, "PALIMPSEST", KRYPTOS_ALPHABET)
    # Delete char at pos=40 (shifts BERLINCLOCK from 64..74 to 63..73) -> 97 chars
    ct97_c1a = list(ct98_full[:40] + ct98_full[41:])
    # Add 1 substitution error inside EASTNORTHEAST at pos=25
    ct97_c1a[25] = "Z" if ct97_c1a[25] != "Z" else "A"
    ct97_c1a_str = "".join(ct97_c1a)
    res_c1a = scan_part_c1_periodic(ct97_c1a_str, CRIB_CHARS, bigram_mat, periods=range(2, 19), min_matches=23)
    found_c1a = [
        h for h in res_c1a["top_hits"]
        if h["indel_kind"] == "ins" and h["indel_pos"] == 40 and h["shift_cribs"]
        and h["period"] == 10 and h["mode"] == "KRY_vigenere"
    ]
    assert len(found_c1a) >= 1, f"Synthetic C.1a failed! Top hits: {res_c1a['top_hits'][:3]}"
    assert found_c1a[0]["matches"] == 23 and found_c1a[0]["noncrib_ioc"] > 0.055
    report["C1a_periodic_indel_plus_typo"] = {
        "passed": True,
        "recovered_key": found_c1a[0]["key"],
        "matches": found_c1a[0]["matches"],
        "noncrib_ioc": found_c1a[0]["noncrib_ioc"],
        "noncrib_bigram_ll": found_c1a[0]["noncrib_bigram_ll"],
    }

    # --- Test 2: Part C.1b — 7x14 Columnar Transposition + KRY Vig p=5 + 1-char deletion ---
    pt98_b = make_planted_pt(smith_text[5000:], 98, {21: "EASTNORTHEAST", 64: "BERLINCLOCK"})
    sub98_b = vigenere_encrypt(pt98_b, "CLOCK", KRYPTOS_ALPHABET)
    # Encrypt with 7x14 columnar order (3, 0, 5, 1, 6, 2, 4)
    col_order = (3, 0, 5, 1, 6, 2, 4)
    ct98_col = "".join(sub98_b[r * 7 + c] for c in col_order for r in range(14))
    # Delete 1 char from CT at pos=50 -> 97 chars; note that for Trans(Sub(PT)), deleting CT[50] leaves
    # PT crib positions at 21..33 and 64..74 (fixed in PT98, wait: if Sanborn's cribs are at 21..33 & 63..73
    # in the 97-char PT, let's plant cribs at 21..33 & 63..73 with shift_cribs=False!)
    pt98_b2 = make_planted_pt(smith_text[5000:], 98, {21: "EASTNORTHEAST", 63: "BERLINCLOCK"})
    sub98_b2 = vigenere_encrypt(pt98_b2, "CLOCK", KRYPTOS_ALPHABET)
    ct98_col2 = "".join(sub98_b2[r * 7 + c] for c in col_order for r in range(14))
    ct97_c1b = ct98_col2[:50] + ct98_col2[51:]
    # Run targeted check using exact same vectorized engine on w=7, ins, pos=50, shift_cribs=False
    orders7, inv_perms7 = build_columnar_perms(98, 7)
    ct98_rec = ct97_c1b[:50] + "?" + ct97_c1b[50:]
    ct_arr_b = str_to_alpha_arr(ct98_rec, "KRY")
    c_pos_b = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
    mp_k = ALPHA_IDX["KRY"]
    c_p_b = np.array([mp_k[CRIB_CHARS[int(i)]] for i in c_pos_b], dtype=np.int16)
    c_vals_b = ct_arr_b[inv_perms7[:, c_pos_b]]
    k_mat_b = np.where(c_vals_b >= 0, key_from_cp(c_vals_b, c_p_b[None, :], "vigenere"), -1)
    scores_b = vectorized_periodic_max_matches(k_mat_b, c_pos_b, 5)
    target_idx = orders7.index(col_order)
    assert int(scores_b[target_idx]) >= 23, f"Synthetic C.1b failed! score={scores_b[target_idx]}"
    res_b = solve_periodic_exact(
        ct_arr_b[inv_perms7[target_idx]], c_pos_b, c_p_b, 5, "KRY", "vigenere", bigram_mat, min_matches=23
    )
    assert res_b is not None and res_b["key"] == "CLOCK" and res_b["noncrib_ioc"] > 0.055
    report["C1b_columnar7x14_indel"] = {
        "passed": True,
        "recovered_key": res_b["key"],
        "matches": res_b["matches"],
        "noncrib_ioc": res_b["noncrib_ioc"],
        "noncrib_bigram_ll": res_b["noncrib_bigram_ll"],
    }

    # --- Test 3: Part C.2 — PT-Autokey (STD Vigenere, L=6) + 1-char typo between cribs ---
    pt97_c2 = make_planted_pt(smith_text[9000:], 97, {21: "EASTNORTHEAST", 63: "BERLINCLOCK"})
    primer = "KRYPTO"
    key_stream_c2 = primer + pt97_c2[:-6]
    ct97_c2 = "".join(
        STD_ALPHABET[(ord(p) - 65 + ord(k) - 65) % 26]
        for p, k in zip(pt97_c2, key_stream_c2)
    )
    # Verify clean decryption first
    assert autokey_vigenere_decrypt(ct97_c2, primer, STD_ALPHABET, ciphertext_autokey=False) == pt97_c2
    # Corrupt 1 char at pos=48 (destroys BERLINCLOCK without error tolerance!)
    ct97_c2_mut = list(ct97_c2)
    ct97_c2_mut[48] = "Z" if ct97_c2_mut[48] != "Z" else "A"
    ct97_c2_mut_str = "".join(ct97_c2_mut)
    res_c2 = scan_part_c2_autokey(ct97_c2_mut_str, CRIB_CHARS, bigram_mat, L_range=range(1, 13), min_matches=23)
    found_c2 = [
        h for h in res_c2["single_typo"]["top_hits"]
        if h["autokey"] == "PT" and h["L"] == 6 and h["mode"] == "STD_vigenere" and h["err_pos"] == 48
    ]
    assert len(found_c2) >= 1 and found_c2[0]["matches"] == 24 and found_c2[0]["plaintext"] == pt97_c2
    report["C2_autokey_single_typo"] = {
        "passed": True,
        "recovered_err_pos": found_c2[0]["err_pos"],
        "recovered_char": found_c2[0]["rep_char"],
        "matches": found_c2[0]["matches"],
        "exact_plaintext_match": True,
    }

    # --- Test 4: Part D — Fuzzy Running Key on real Carter Vol. I (1-char drop in middle + 1-char sub inside crib) ---
    carter_off = 132071  # Famous breach passage
    # Build 97-char key from Carter with 1 char dropped at key offset 45 (so gap between cribs becomes 43!)
    carter_key_98 = carter_text[carter_off : carter_off + 98]
    carter_key_dropped = carter_key_98[:45] + carter_key_98[46:]  # len 97
    pt97_d = make_planted_pt(smith_text[15000:], 97, {21: "EASTNORTHEAST", 63: "BERLINCLOCK"})
    # Encrypt with KRY Vigenere using dropped Carter key
    c_a = encrypt_vals(
        str_to_alpha_arr(pt97_d, "KRY"),
        str_to_alpha_arr(carter_key_dropped, "KRY"),
        "vigenere",
    )
    ct97_d = list(alpha_arr_to_str(c_a, "KRY"))
    # Add 1 substitution error inside EASTNORTHEAST (at index 26)
    ct97_d[26] = "Q" if ct97_d[26] != "Q" else "X"
    ct97_d_str = "".join(ct97_d)

    res_d = scan_fuzzy_rk_corpus(ct97_d_str, carter_text, "carter_synthetic_test", bigram_mat, top_k=5)
    top_d = res_d["top_hits"][0]
    assert top_d["direction"] == "fwd", f"Synthetic D wrong dir: {top_d}"
    assert top_d["mode"] == "KRY_vigenere", f"Synthetic D wrong mode: {top_d}"
    assert top_d["crib1_offset"] == carter_off + 21, f"Synthetic D wrong offset: {top_d}"
    assert top_d["gap"] == 43, f"Synthetic D wrong gap: {top_d}"
    assert top_d["total_ed"] == 1, f"Synthetic D wrong total_ed: {top_d}"
    report["D1_carter_fuzzy_rk_drop_plus_sub"] = {
        "passed": True,
        "expected_crib1_offset": carter_off + 21,
        "found_crib1_offset": top_d["crib1_offset"],
        "found_gap": top_d["gap"],
        "total_ed": top_d["total_ed"],
        "mode": top_d["mode"],
    }

    # --- Test 5: Part D2 — 1-char drop INSIDE EASTNORTHEAST + 1-char drop in middle + 1-char sub inside BERLINCLOCK ---
    # Key has 99 chars from Carter; drop 1 char at offset 25 (inside crib1) and 1 char at offset 50 (between cribs)
    carter_key_99 = carter_text[carter_off : carter_off + 99]
    carter_key_d2 = carter_key_99[:25] + carter_key_99[26:50] + carter_key_99[51:]  # len 97
    c_a2 = encrypt_vals(
        str_to_alpha_arr(pt97_d, "STD"),
        str_to_alpha_arr(carter_key_d2, "STD"),
        "beaufort",
    )
    ct97_d2 = list(alpha_arr_to_str(c_a2, "STD"))
    # Add 1 substitution error inside BERLINCLOCK (at index 68)
    ct97_d2[68] = "Z" if ct97_d2[68] != "Z" else "M"
    ct97_d2_str = "".join(ct97_d2)
    res_d2 = scan_fuzzy_rk_corpus(ct97_d2_str, carter_text, "carter_synthetic_test2", bigram_mat, top_k=5)
    top_d2 = res_d2["top_hits"][0]
    assert top_d2["direction"] == "fwd" and top_d2["mode"] == "STD_beaufort", f"Synthetic D2 failed: {top_d2}"
    assert top_d2["crib1_offset"] == carter_off + 21 and top_d2["gap"] == 44, f"Synthetic D2 offset/gap: {top_d2}"
    assert top_d2["total_ed"] == 2, f"Synthetic D2 total_ed: {top_d2}"
    report["D2_carter_fuzzy_rk_crib_indel_plus_mid_drop_plus_sub"] = {
        "passed": True,
        "found_crib1_offset": top_d2["crib1_offset"],
        "found_gap": top_d2["gap"],
        "total_ed": top_d2["total_ed"],
        "mode": top_d2["mode"],
    }

    return report


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    cache_dir = find_cache_dir()
    carter_text = (cache_dir / "carter_vol1_clean.alpha").read_text(encoding="ascii").strip()
    smith_text = (cache_dir / "smith_1923_clean.alpha").read_text(encoding="ascii").strip()
    assert len(carter_text) == 261680, f"Unexpected Carter len: {len(carter_text)}"

    # Train English bigram model on G. Elliot Smith (1923) control text (independent of Carter Vol. I)
    bigram_mat = build_bigram_matrix(smith_text)

    # Calibrate English vs random baseline on 97-char windows
    eng_sample_scores = [
        score_english(smith_text[i : i + 97], bigram_mat)
        for i in range(0, 5000, 100)
    ]
    baseline_english = {
        "ioc_mean": round(float(np.mean([s["full_ioc"] for s in eng_sample_scores])), 5),
        "bigram_ll_mean": round(float(np.mean([s["full_bigram_ll"] for s in eng_sample_scores])), 4),
    }

    print("[1/5] Running planted synthetic positive tests...")
    t_syn = time.perf_counter()
    syn_report = run_synthetic_positive_tests(carter_text, smith_text, bigram_mat)
    print(f"  All 5 synthetic positive tests PASSED in {time.perf_counter() - t_syn:.2f}s")

    print("[2/5] Running Part C.1 (1-char indel + periodic substitution p=2..18)...")
    t_c1p = time.perf_counter()
    c1_periodic = scan_part_c1_periodic(K4_CIPHERTEXT, CRIB_CHARS, bigram_mat, periods=range(2, 19), min_matches=23)
    print(
        f"  C.1 periodic done in {time.perf_counter() - t_c1p:.2f}s: "
        f"tested={c1_periodic['configs_tested']:,}, hits>=23={c1_periodic['hits_ge_23']}, hits24={c1_periodic['hits_24']}"
    )

    print("[3/5] Running Part C.1 (1-char indel + rectangular routes & columnar w=3,4,6,7)...")
    t_c1t = time.perf_counter()
    c1_trans = scan_part_c1_routes_and_columnar(K4_CIPHERTEXT, CRIB_CHARS, bigram_mat, periods=range(1, 13), min_matches=23)
    print(
        f"  C.1 routes+columnar done in {time.perf_counter() - t_c1t:.2f}s: "
        f"routes_tested={c1_trans['rect_routes']['configs_tested']:,} (hits>=23: {c1_trans['rect_routes']['hits_ge_23']}), "
        f"col_tested={c1_trans['columnar']['configs_tested']:,} (hits>=23: {c1_trans['columnar']['hits_ge_23']})"
    )

    print("[4/5] Running Part C.2 (Autokey PT/CT L=1..12 + indel / single-typo / split-halves)...")
    t_c2 = time.perf_counter()
    c2_autokey = scan_part_c2_autokey(K4_CIPHERTEXT, CRIB_CHARS, bigram_mat, L_range=range(1, 13), min_matches=23)
    print(
        f"  C.2 autokey done in {time.perf_counter() - t_c2:.2f}s: "
        f"indel_hits={c2_autokey['indel']['hits_ge_23']}, "
        f"typo_hits={c2_autokey['single_typo']['hits_ge_23']}, "
        f"split_hits={c2_autokey['split_halves']['hits_ge_23']}"
    )

    print("[5/5] Running Part D (Fuzzy Running Key: Carter Vol. I, K1/K2/K3, K0 + 60 shuffled controls)...")
    t_d = time.perf_counter()
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k3_data = decrypt_k3_steps()
    k3_pt = k3_data["plaintext"]
    k3_ct = k3_data["ciphertext"]

    corpora = [
        ("carter_vol1_clean", carter_text),
        ("k1_pt_x2", k1_pt * 2),
        ("k1_ct_x2", K1_CIPHERTEXT * 2),
        ("k2_pt", k2_pt),
        ("k2_ct", k2_ct),
        ("k3_pt", k3_pt),
        ("k3_ct", k3_ct),
        ("k123_pt_concat", k1_pt + k2_pt + k3_pt),
        ("k123_ct_concat", K1_CIPHERTEXT + k2_ct + k3_ct),
        ("k0_morse_actual", K0_MORSE_ACTUAL),
        ("k0_morse_clean_x2", K0_MORSE_CLEAN * 2),
    ]
    part_d_corpora: dict[str, Any] = {}
    for cname, ctext in corpora:
        part_d_corpora[cname] = scan_fuzzy_rk_corpus(K4_CIPHERTEXT, ctext, cname, bigram_mat, top_k=10)
        res = part_d_corpora[cname]
        print(
            f"  [Part D] {cname:20s} (len={res['corpus_len']:6d}): "
            f"min_ed={res['global_min_ed']:2d} (best_fuzzy={res['best_fuzzy_matches_of_24']:2d}/24), "
            f"ed1_min={res['min_ed1_seen']}, ed2_min={res['min_ed2_seen']}, ed<=4={res['hits_total_ed_le_4']}"
        )

    t_ctrl = time.perf_counter()
    carter_controls = run_shuffled_controls_part_d(carter_text, bigram_mat, n_trials=60)
    print(
        f"  [Part D] 60 shuffled-K4 controls on Carter Vol. I done in {time.perf_counter() - t_ctrl:.2f}s: "
        f"min_ed range=[{carter_controls['min_ed_min']}..{carter_controls['min_ed_max']}], "
        f"mean={carter_controls['min_ed_mean']} (best_fuzzy mean={carter_controls['best_fuzzy_matches_mean']}/24)"
    )

    total_elapsed = round(time.perf_counter() - t0, 2)
    results = {
        "elapsed_seconds": total_elapsed,
        "english_baseline_97char": baseline_english,
        "synthetic_positive_tests": syn_report,
        "part_c1_periodic_indel": c1_periodic,
        "part_c1_transposition_indel": c1_trans,
        "part_c2_autokey": c2_autokey,
        "part_d_fuzzy_rk": {
            "corpora": part_d_corpora,
            "carter_shuffled_controls": carter_controls,
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDone in {total_elapsed:.2f}s. Saved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
