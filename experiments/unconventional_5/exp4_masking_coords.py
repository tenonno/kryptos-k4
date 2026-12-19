"""Experiment 4: Vowel/Consonant Separation & Custom Coordinate Decomposition Masking (Scheidt-style).

Rigorous verification against Kryptos K4 across three parts:
  - Part A: Vowel/Consonant separation ciphers
      A.1: Closed V->V / C->C substitution impossibility quantification on 24 crib chars
      A.2.1: Ciphertext-driven V/C stream separation + reverse/shift + periodic substitution (p=1..12)
      A.2.2: 2-block V/C rearrangement (both PT-first and CT-first orders) + periodic substitution (p=1..20)
  - Part B: Custom 2x13 coordinate decomposition masking (32 alphabets x 2 layouts)
      B.1: Single-coordinate reverse, cyclic shift s=1..96, and reverse+shift
      B.2: Independent-period coordinate-wise polyalphabetic keys (r: XOR p_r=1..12, c: mod 13 p_c=1..12)
      B.3: Block-level reversal and even/odd interleave (B=3..24 + global) on r, c, or both
  - Part C: Custom 5x5 (I/J merged & J-fixed) and 3x9 coordinate decomposition masking
      C.1: 5x5 single-coord reverse/shift & independent periodic mod 5 keys (p_r, p_c in 1..10)
      C.2: 3x9 single-coord reverse/shift & independent periodic mod 3 / mod 9 keys (p_r, p_c in 1..10)

Includes planted synthetic positive tests (asserted 100% detection/recovery) and
200-trial shuffled K4 negative controls + 73-char non-crib IoC evaluation.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Ensure project root is importable
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence

N = len(K4_CIPHERTEXT)  # 97
assert N == 97

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # len 24
CRIB_PT_STR = "".join(CRIB_CHARS[int(i)] for i in CRIB_POS)
NON_CRIB_POS = np.array([i for i in range(N) if i not in CRIB_CHARS], dtype=np.int32)  # len 73

VOWELS_5 = set("AEIOU")
VOWELS_6 = set("AEIOUY")

KEYWORDS_30 = [
    "PALIMPSEST", "ABSCISSA", "BERLIN", "BERLINCLOCK", "EASTNORTHEAST",
    "CLOCK", "SANBORN", "SCHEIDT", "LANGLEY", "SHADOW",
    "ILLUSION", "IQLUSION", "DESPARATLY", "UNDERGRUUND", "VIRTUALLY",
    "INVISIBLE", "LUCID", "MEMORY", "COMPASS", "LODESTONE",
    "MAGNETIC", "ENIGMA", "CIPHER", "SECRET", "WELTZEITUHR",
    "ALEXANDERPLATZ", "EGYPT", "CARTER", "TUTANKHAMUN", "MASKING",
]


def build_alphabets() -> list[tuple[str, str]]:
    """Return 32 (name, 26-char alphabet): STD, KRYPTOS, and 30 keyed alphabets."""
    out: list[tuple[str, str]] = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]
    seen = {STD_ALPHABET, KRYPTOS_ALPHABET}
    for kw in KEYWORDS_30:
        alpha = make_keyed_alphabet(kw, STD_ALPHABET)
        if alpha not in seen:
            seen.add(alpha)
            out.append((kw, alpha))
    return out


ALPHABETS = build_alphabets()


def make_synthetic_plaintext(with_j_at_k4_positions: bool = False) -> str:
    """Create a realistic 97-char English-like plaintext containing the exact K4 cribs."""
    # Lengths: 0..20 (21), 21..33 (13 = EASTNORTHEAST), 34..62 (29), 63..73 (11 = BERLINCLOCK), 74..96 (23)
    seg0 = "BETWEENSUBTLESHADINGA"          # 21
    seg1 = "EASTNORTHEAST"                  # 13 (21..33)
    seg2 = "NDOFTHESTONEISTHELOCATIONOFTHE"[:29]  # 29 (34..62)
    seg3 = "BERLINCLOCK"                    # 11 (63..73)
    seg4 = "INTHECENTEROFTHESQUAREA"        # 23 (74..96)
    pt = seg0 + seg1 + seg2 + seg3 + seg4
    assert len(pt) == 97
    if with_j_at_k4_positions:
        lst = list(pt)
        for jpos in (40, 51, 81):
            lst[jpos] = "J"
        pt = "".join(lst)
    for pos, ch in CRIB_CHARS.items():
        assert pt[pos] == ch
    return pt


def non_crib_ioc(text: str) -> float:
    non_crib = "".join(text[int(i)] for i in NON_CRIB_POS)
    return index_of_coincidence(non_crib)


def str_to_idx(text: str, alphabet: str) -> np.ndarray:
    mp = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([mp[ch] for ch in text], dtype=np.int32)


def idx_to_str(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(x)] for x in arr)


def check_periodic_consistency(
    positions: np.ndarray,
    diffs: np.ndarray,
    period: int,
    mod: int,
) -> tuple[bool, int, list[int]]:
    """Check if `diffs` at `positions` are consistent with a key of length `period` (mod `mod`).

    Returns (is_exact_consistent, max_matches, best_key_per_residue).
    """
    best_key = [0] * period
    matches = 0
    for r in range(period):
        mask = (positions % period) == r
        vals = diffs[mask]
        if vals.size == 0:
            best_key[r] = 0
            continue
        counts = np.bincount(vals, minlength=mod)
        k = int(np.argmax(counts))
        best_key[r] = k
        matches += int(counts[k])
    return (matches == int(positions.size)), matches, best_key


def block_reverse_indices(n: int, B: int, transform_partial: bool) -> np.ndarray:
    idx = np.arange(n, dtype=np.int32)
    for start in range(0, n, B):
        end = min(start + B, n)
        if end - start < B and not transform_partial:
            continue
        idx[start:end] = idx[start:end][::-1]
    return idx


def block_interleave_fwd_indices(n: int, B: int, transform_partial: bool) -> np.ndarray:
    """Within each block, output[k] = input[idx[k]] where even positions come first, then odd."""
    idx = np.arange(n, dtype=np.int32)
    for start in range(0, n, B):
        end = min(start + B, n)
        if end - start < B and not transform_partial:
            continue
        blk = idx[start:end]
        idx[start:end] = np.concatenate([blk[0::2], blk[1::2]])
    return idx


def invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size, dtype=perm.dtype)
    return inv


# =============================================================================
# PART A: Vowel/Consonant Separation Encryption
# =============================================================================

def part_a1_closed_vc(ct: str, vowels: set[str]) -> dict[str, Any]:
    """Quantify V<->C crossings on the 24 crib positions."""
    v_to_v = v_to_c = c_to_v = c_to_c = 0
    for pos in CRIB_POS:
        p_is_v = CRIB_CHARS[int(pos)] in vowels
        c_is_v = ct[int(pos)] in vowels
        if p_is_v and c_is_v:
            v_to_v += 1
        elif p_is_v and not c_is_v:
            v_to_c += 1
        elif not p_is_v and c_is_v:
            c_to_v += 1
        else:
            c_to_c += 1
    crossings = v_to_c + c_to_v
    return {
        "v_to_v": v_to_v,
        "v_to_c": v_to_c,
        "c_to_v": c_to_v,
        "c_to_c": c_to_c,
        "crossings": crossings,
        "possible_closed_vc": crossings == 0,
        "ct_total_vowels": sum(1 for ch in ct if ch in vowels),
        "ct_crib_vowels": v_to_v + c_to_v,
        "pt_crib_vowels": v_to_v + v_to_c,
    }


def part_a2_ct_stream_sep(
    ct: str,
    vowels: set[str],
    max_p: int = 12,
    alphabets: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Model A.2.1: Split CT into V-stream and C-stream, apply reverse/cyclic-shift + periodic sub (p=1..12)
    independently to each stream, and re-insert into CT's V/C slots.
    """
    if alphabets is None:
        alphabets = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]

    v_positions = [i for i, ch in enumerate(ct) if ch in vowels]
    c_positions = [i for i, ch in enumerate(ct) if ch not in vowels]
    v_pos_to_stream = {pos: k for k, pos in enumerate(v_positions)}
    c_pos_to_stream = {pos: k for k, pos in enumerate(c_positions)}

    crib_v = [(int(p), v_pos_to_stream[int(p)], CRIB_CHARS[int(p)]) for p in CRIB_POS if int(p) in v_pos_to_stream]
    crib_c = [(int(p), c_pos_to_stream[int(p)], CRIB_CHARS[int(p)]) for p in CRIB_POS if int(p) in c_pos_to_stream]

    def search_stream(stream_chars: str, crib_items: list[tuple[int, int, str]]) -> dict[str, Any]:
        L = len(stream_chars)
        m = len(crib_items)
        if m <= 1:
            return {
                "stream_len": L,
                "crib_count": m,
                "underconstrained": True,
                "exact_hits": [],
                "best_matches": m,
                "configs_tested": 0,
            }
        stream_pos_arr = np.array([x[1] for x in crib_items], dtype=np.int32)
        best_matches = 0
        best_info: dict[str, Any] = {}
        exact_hits: list[dict[str, Any]] = []
        configs = 0

        for alpha_name, alpha in alphabets:
            c_arr = str_to_idx(stream_chars, alpha)
            p_arr = np.array([alpha.index(x[2]) for x in crib_items], dtype=np.int32)
            for rev in (False, True):
                base_c = c_arr[::-1] if rev else c_arr
                for shift in range(L):
                    shifted_c = np.roll(base_c, -shift)
                    c_at_crib = shifted_c[stream_pos_arr]
                    for mode in ("vigenere", "beaufort"):
                        diffs = (c_at_crib - p_arr) % 26 if mode == "vigenere" else (c_at_crib + p_arr) % 26
                        for p in range(1, max_p + 1):
                            configs += 1
                            ok, matches, key = check_periodic_consistency(stream_pos_arr, diffs, p, 26)
                            if matches > best_matches:
                                best_matches = matches
                                best_info = {
                                    "alphabet": alpha_name,
                                    "rev": rev,
                                    "shift": shift,
                                    "mode": mode,
                                    "period": p,
                                    "matches": matches,
                                    "total": m,
                                    "key": "".join(alpha[k] for k in key),
                                }
                            if ok:
                                # Reconstruct full stream plaintext
                                k_arr = np.array(key, dtype=np.int32)
                                idx_all = np.arange(L, dtype=np.int32)
                                if mode == "vigenere":
                                    pt_stream_idx = (shifted_c - k_arr[idx_all % p]) % 26
                                else:
                                    pt_stream_idx = (k_arr[idx_all % p] - shifted_c) % 26
                                exact_hits.append({
                                    "alphabet": alpha_name,
                                    "rev": rev,
                                    "shift": shift,
                                    "mode": mode,
                                    "period": p,
                                    "key": "".join(alpha[k] for k in key),
                                    "pt_stream": idx_to_str(pt_stream_idx, alpha),
                                })
        return {
            "stream_len": L,
            "crib_count": m,
            "unconstrained": False,
            "exact_hits": exact_hits,
            "best_matches": best_matches,
            "best_info": best_info,
            "configs_tested": configs,
        }

    res_v = search_stream("".join(ct[i] for i in v_positions), crib_v)
    res_c = search_stream("".join(ct[i] for i in c_positions), crib_c)
    return {
        "v_stream": res_v,
        "c_stream": res_c,
        "configs_tested": res_v["configs_tested"] + res_c["configs_tested"],
    }


def part_a2_two_block_ct_first(
    ct: str,
    vowels: set[str],
    max_p: int = 20,
) -> dict[str, Any]:
    """Model A.2.2 (CT-first): Rearrange CT into 2 blocks ([C_V, C_C] or [C_C, C_V], with optional block reversals),
    then decrypt via periodic substitution p=1..max_p (Vigenere/Beaufort over STD/KRYPTOS).
    """
    c_v = "".join(ch for ch in ct if ch in vowels)
    c_c = "".join(ch for ch in ct if ch not in vowels)

    variants = []
    for order in ("VC", "CV"):
        for rev_v in (False, True):
            for rev_c in (False, True):
                vb = c_v[::-1] if rev_v else c_v
                cb = c_c[::-1] if rev_c else c_c
                rearranged = (vb + cb) if order == "VC" else (cb + vb)
                variants.append((order, rev_v, rev_c, rearranged))

    best_matches = 0
    best_info: dict[str, Any] = {}
    exact_hits: list[dict[str, Any]] = []
    configs = 0

    for alpha_name, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        p_crib = np.array([alpha.index(ch) for ch in CRIB_PT_STR], dtype=np.int32)
        for order, rev_v, rev_c, rearranged in variants:
            c_all = str_to_idx(rearranged, alpha)
            c_crib = c_all[CRIB_POS]
            for mode in ("vigenere", "beaufort"):
                diffs = (c_crib - p_crib) % 26 if mode == "vigenere" else (c_crib + p_crib) % 26
                for p in range(1, max_p + 1):
                    configs += 1
                    ok, matches, key = check_periodic_consistency(CRIB_POS, diffs, p, 26)
                    if matches > best_matches:
                        best_matches = matches
                        best_info = {
                            "alphabet": alpha_name,
                            "order": order,
                            "rev_v": rev_v,
                            "rev_c": rev_c,
                            "mode": mode,
                            "period": p,
                            "matches": matches,
                            "key": "".join(alpha[k] for k in key),
                        }
                    if ok:
                        k_arr = np.array(key, dtype=np.int32)
                        idx_all = np.arange(N, dtype=np.int32)
                        pt_idx = (c_all - k_arr[idx_all % p]) % 26 if mode == "vigenere" else (k_arr[idx_all % p] - c_all) % 26
                        pt_cand = idx_to_str(pt_idx, alpha)
                        exact_hits.append({
                            "alphabet": alpha_name,
                            "order": order,
                            "rev_v": rev_v,
                            "rev_c": rev_c,
                            "mode": mode,
                            "period": p,
                            "key": "".join(alpha[k] for k in key),
                            "non_crib_ioc": round(non_crib_ioc(pt_cand), 5),
                            "plaintext": pt_cand,
                        })

    return {
        "configs_tested": configs,
        "best_matches": best_matches,
        "best_info": best_info,
        "exact_hits": exact_hits,
    }


def part_a2_two_block_pt_first(
    ct: str,
    vowels: set[str],
    max_p: int = 20,
) -> dict[str, Any]:
    """Model A.2.2 (PT-first): Rearrange PT into 2 blocks ([P_V, P_C] or [P_C, P_V]),
    then apply periodic substitution p=1..max_p to obtain CT.

    Exhaustively tests all 15,840 feasible (v0, v1, v2) vowel-count partitions of the
    three non-crib segments: [0..20] (len 21), [34..62] (len 29), [74..96] (len 23).
    For any 24/24 crib-consistent key, ALSO enforces the structural V/C constraint:
    every decrypted character in the V-block must be a vowel, and every decrypted character
    in the C-block must be a consonant (for all key positions determined by the cribs).
    """
    c1_str = "EASTNORTHEAST"  # len 13
    c2_str = "BERLINCLOCK"    # len 11
    c1_v = [ch for ch in c1_str if ch in vowels]
    c1_c = [ch for ch in c1_str if ch not in vowels]
    c2_v = [ch for ch in c2_str if ch in vowels]
    c2_c = [ch for ch in c2_str if ch not in vowels]
    nv1, nc1 = len(c1_v), len(c1_c)
    nv2, nc2 = len(c2_v), len(c2_c)
    v_chars = c1_v + c2_v
    c_chars = c1_c + c2_c
    all_crib_vc_chars = "".join(v_chars + c_chars)  # len 24

    # Precompute all 15,840 triples (v0, v1, v2)
    # v0 in 0..21, v1 in 0..29, v2 in 0..23
    g0, g1, g2 = np.meshgrid(
        np.arange(22, dtype=np.int32),
        np.arange(30, dtype=np.int32),
        np.arange(24, dtype=np.int32),
        indexing="ij",
    )
    v0 = g0.ravel()
    v1 = g1.ravel()
    v2 = g2.ravel()
    M = v0.size  # 15,840
    v_tot = v0 + nv1 + v1 + nv2 + v2
    c_tot = N - v_tot

    # Positions in [P_V, P_C] for the 24 crib chars (order: c1_v, c2_v, c1_c, c2_c)
    pos_vc = np.empty((M, 24), dtype=np.int32)
    off = 0
    for k in range(nv1):
        pos_vc[:, off + k] = v0 + k
    off += nv1
    for k in range(nv2):
        pos_vc[:, off + k] = v0 + nv1 + v1 + k
    off += nv2
    c1_c_start = v_tot + (21 - v0)
    for k in range(nc1):
        pos_vc[:, off + k] = c1_c_start + k
    off += nc1
    c2_c_start = c1_c_start + nc1 + (29 - v1)
    for k in range(nc2):
        pos_vc[:, off + k] = c2_c_start + k

    # Positions in [P_C, P_V]
    pos_cv = np.empty((M, 24), dtype=np.int32)
    off = 0
    for k in range(nv1):
        pos_cv[:, off + k] = c_tot + v0 + k
    off += nv1
    for k in range(nv2):
        pos_cv[:, off + k] = c_tot + v0 + nv1 + v1 + k
    off += nv2
    for k in range(nc1):
        pos_cv[:, off + k] = (21 - v0) + k
    off += nc1
    for k in range(nc2):
        pos_cv[:, off + k] = (21 - v0) + nc1 + (29 - v1) + k

    configs = 0
    crib_only_hits = 0
    structural_hits: list[dict[str, Any]] = []

    for alpha_name, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        c_all = str_to_idx(ct, alpha)
        p_vec = np.array([alpha.index(ch) for ch in all_crib_vc_chars], dtype=np.int32)
        is_vowel_idx = np.array([ch in vowels for ch in alpha], dtype=np.bool_)

        for order, pos_mat in (("VC", pos_vc), ("CV", pos_cv)):
            c_mat = c_all[pos_mat]  # (M, 24)
            for mode in ("vigenere", "beaufort"):
                diff_mat = (c_mat - p_vec[None, :]) % 26 if mode == "vigenere" else (c_mat + p_vec[None, :]) % 26
                for p in range(1, max_p + 1):
                    configs += M
                    # Vectorized exact consistency check across all M triples:
                    # For each residue r in 0..p-1, all positions with pos % p == r must have identical diff.
                    res_mat = pos_mat % p  # (M, 24)
                    consistent = np.ones(M, dtype=np.bool_)
                    for r in range(p):
                        mask = (res_mat == r)  # (M, 24)
                        cnt = mask.sum(axis=1)
                        need = cnt >= 2
                        if not np.any(need):
                            continue
                        # Compare all masked diffs to the first masked diff in each row
                        first_idx = np.argmax(mask, axis=1)  # (M,)
                        first_val = diff_mat[np.arange(M), first_idx]  # (M,)
                        mismatch = np.any(mask & (diff_mat != first_val[:, None]), axis=1)
                        consistent &= ~mismatch
                        if not np.any(consistent):
                            break
                    hit_indices = np.flatnonzero(consistent)
                    if hit_indices.size == 0:
                        continue
                    crib_only_hits += int(hit_indices.size)
                    # Check structural V/C constraint on all determined key residues
                    for hi in hit_indices:
                        hi_int = int(hi)
                        pos_row = pos_mat[hi_int]
                        diff_row = diff_mat[hi_int]
                        key_map: dict[int, int] = {}
                        for pos_val, d_val in zip(pos_row, diff_row):
                            key_map[int(pos_val) % p] = int(d_val)
                        vt = int(v_tot[hi_int])
                        ct_len = int(c_tot[hi_int])
                        # Check every position i in 0..96 whose residue i%p is in key_map
                        struct_ok = True
                        pt_chars = ["?"] * N
                        for i in range(N):
                            r = i % p
                            if r in key_map:
                                k = key_map[r]
                                p_val = (int(c_all[i]) - k) % 26 if mode == "vigenere" else (k - int(c_all[i])) % 26
                                pt_chars[i] = alpha[p_val]
                                expect_v = (i < vt) if order == "VC" else (i >= ct_len)
                                if bool(is_vowel_idx[p_val]) != expect_v:
                                    struct_ok = False
                                    break
                        if struct_ok:
                            known_str = "".join(ch for ch in pt_chars if ch != "?")
                            structural_hits.append({
                                "alphabet": alpha_name,
                                "order": order,
                                "mode": mode,
                                "period": p,
                                "v0": int(v0[hi_int]),
                                "v1": int(v1[hi_int]),
                                "v2": int(v2[hi_int]),
                                "v_tot": vt,
                                "known_key_slots": len(key_map),
                                "key": "".join(alpha[key_map[r]] if r in key_map else "?" for r in range(p)),
                                "decrypted_blocks_ioc": round(index_of_coincidence(known_str), 5),
                                "decrypted_blocks": "".join(pt_chars),
                            })

    return {
        "configs_tested": configs,
        "crib_only_hits": crib_only_hits,
        "structural_hits_count": len(structural_hits),
        "structural_hits": structural_hits[:10],
    }


# =============================================================================
# PART B: Custom 2x13 Coordinate Decomposition Masking
# =============================================================================

def decompose_2x13(arr: np.ndarray, layout: str) -> tuple[np.ndarray, np.ndarray]:
    if layout == "row":
        return arr // 13, arr % 13
    elif layout == "col":
        return arr % 2, arr // 2
    raise ValueError(layout)


def recompose_2x13(r: np.ndarray, c: np.ndarray, layout: str) -> np.ndarray:
    if layout == "row":
        return r * 13 + c
    elif layout == "col":
        return c * 2 + r
    raise ValueError(layout)


def part_b1_2x13_shift_rev(ct: str, alphabets: list[tuple[str, str]] = ALPHABETS) -> dict[str, Any]:
    """B.1: Single-coordinate reverse, cyclic shift s=1..96, or reverse+shift in 2x13."""
    best_matches = 0
    best_info: dict[str, Any] = {}
    exact_hits: list[dict[str, Any]] = []
    configs = 0

    shifts = np.arange(N, dtype=np.int32)
    # Precompute index matrices for shift and rev+shift at CRIB_POS
    idx_shift = (CRIB_POS[None, :] + shifts[:, None]) % N          # (97, 24)
    idx_rev_shift = (N - 1 - ((CRIB_POS[None, :] + shifts[:, None]) % N))  # (97, 24)

    for alpha_name, alpha in alphabets:
        c_idx = str_to_idx(ct, alpha)
        p_crib_idx = str_to_idx(CRIB_PT_STR, alpha)
        for layout in ("row", "col"):
            rc, cc = decompose_2x13(c_idx, layout)
            rp_crib, cp_crib = decompose_2x13(p_crib_idx, layout)

            rc_at_crib = rc[CRIB_POS]
            cc_at_crib = cc[CRIB_POS]
            c_match_fixed = (cc_at_crib == cp_crib)  # (24,)
            r_match_fixed = (rc_at_crib == rp_crib)  # (24,)

            # 1) Transform r only, keep c fixed
            for op_name, idx_mat, start_s in (("r_shift", idx_shift, 1), ("r_rev_shift", idx_rev_shift, 0)):
                r_cand = rc[idx_mat[start_s:]]  # (96 or 97, 24)
                matches = ((r_cand == rp_crib[None, :]) & c_match_fixed[None, :]).sum(axis=1)
                configs += int(matches.size)
                max_i = int(np.argmax(matches))
                m_val = int(matches[max_i])
                if m_val > best_matches:
                    best_matches = m_val
                    best_info = {
                        "alphabet": alpha_name, "layout": layout,
                        "op": op_name, "shift": start_s + max_i, "matches": m_val,
                    }
                if m_val == 24:
                    for hi in np.flatnonzero(matches == 24):
                        s = start_s + int(hi)
                        r_full = rc[(np.arange(N) + s) % N] if op_name == "r_shift" else rc[N - 1 - ((np.arange(N) + s) % N)]
                        pt_str = idx_to_str(recompose_2x13(r_full, cc, layout), alpha)
                        exact_hits.append({
                            "alphabet": alpha_name, "layout": layout,
                            "op": op_name, "shift": s,
                            "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                            "plaintext": pt_str,
                        })

            # 2) Transform c only, keep r fixed
            for op_name, idx_mat, start_s in (("c_shift", idx_shift, 1), ("c_rev_shift", idx_rev_shift, 0)):
                c_cand = cc[idx_mat[start_s:]]
                matches = ((c_cand == cp_crib[None, :]) & r_match_fixed[None, :]).sum(axis=1)
                configs += int(matches.size)
                max_i = int(np.argmax(matches))
                m_val = int(matches[max_i])
                if m_val > best_matches:
                    best_matches = m_val
                    best_info = {
                        "alphabet": alpha_name, "layout": layout,
                        "op": op_name, "shift": start_s + max_i, "matches": m_val,
                    }
                if m_val == 24:
                    for hi in np.flatnonzero(matches == 24):
                        s = start_s + int(hi)
                        c_full = cc[(np.arange(N) + s) % N] if op_name == "c_shift" else cc[N - 1 - ((np.arange(N) + s) % N)]
                        pt_str = idx_to_str(recompose_2x13(rc, c_full, layout), alpha)
                        exact_hits.append({
                            "alphabet": alpha_name, "layout": layout,
                            "op": op_name, "shift": s,
                            "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                            "plaintext": pt_str,
                        })

    return {
        "configs_tested": configs,
        "best_matches": best_matches,
        "best_info": best_info,
        "exact_hits": exact_hits,
    }


def part_b2_2x13_periodic(
    ct: str,
    max_pr: int = 12,
    max_pc: int = 12,
    alphabets: list[tuple[str, str]] = ALPHABETS,
) -> dict[str, Any]:
    """B.2: Independent periodic coordinate keys in 2x13:
    r: XOR key period p_r=1..max_pr
    c: mod 13 add/sub or Beaufort key period p_c=1..max_pc
    """
    best_joint_matches = 0
    best_joint_info: dict[str, Any] = {}
    best_c_matches = 0
    best_r_matches = 0
    exact_hits: list[dict[str, Any]] = []
    configs = 0

    idx_all = np.arange(N, dtype=np.int32)

    for alpha_name, alpha in alphabets:
        c_idx = str_to_idx(ct, alpha)
        p_crib_idx = str_to_idx(CRIB_PT_STR, alpha)
        for layout in ("row", "col"):
            rc, cc = decompose_2x13(c_idx, layout)
            rp_crib, cp_crib = decompose_2x13(p_crib_idx, layout)
            rc_crib = rc[CRIB_POS]
            cc_crib = cc[CRIB_POS]

            dr = rc_crib ^ rp_crib  # mod 2
            dc_sub = (cc_crib - cp_crib) % 13
            dc_bf = (cc_crib + cp_crib) % 13

            # Precompute r consistency and match masks for p_r=1..max_pr
            r_results = []
            for pr in range(1, max_pr + 1):
                ok_r, m_r, kr = check_periodic_consistency(CRIB_POS, dr, pr, 2)
                if m_r > best_r_matches:
                    best_r_matches = m_r
                kr_arr = np.array(kr, dtype=np.int32)
                r_mask = (dr == kr_arr[CRIB_POS % pr])
                r_results.append((pr, ok_r, m_r, kr, r_mask))

            # Precompute c consistency and match masks for p_c=1..max_pc x 2 modes
            for c_mode, dc in (("add_sub", dc_sub), ("beaufort", dc_bf)):
                for pc in range(1, max_pc + 1):
                    ok_c, m_c, kc = check_periodic_consistency(CRIB_POS, dc, pc, 13)
                    if m_c > best_c_matches:
                        best_c_matches = m_c
                    kc_arr = np.array(kc, dtype=np.int32)
                    c_mask = (dc == kc_arr[CRIB_POS % pc])
                    for pr, ok_r, m_r, kr, r_mask in r_results:
                        configs += 1
                        joint_m = int(np.sum(r_mask & c_mask))
                        if joint_m > best_joint_matches:
                            best_joint_matches = joint_m
                            best_joint_info = {
                                "alphabet": alpha_name, "layout": layout,
                                "c_mode": c_mode, "p_r": pr, "p_c": pc,
                                "r_matches": m_r, "c_matches": m_c, "joint_matches": joint_m,
                            }
                        if ok_r and ok_c:
                            kr_arr = np.array(kr, dtype=np.int32)
                            r_pt = rc ^ kr_arr[idx_all % pr]
                            if c_mode == "add_sub":
                                c_pt = (cc - kc_arr[idx_all % pc]) % 13
                            else:
                                c_pt = (kc_arr[idx_all % pc] - cc) % 13
                            pt_str = idx_to_str(recompose_2x13(r_pt, c_pt, layout), alpha)
                            exact_hits.append({
                                "alphabet": alpha_name, "layout": layout,
                                "c_mode": c_mode, "p_r": pr, "p_c": pc,
                                "k_r": kr, "k_c": kc,
                                "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                                "plaintext": pt_str,
                            })

    return {
        "configs_tested": configs,
        "best_r_matches": best_r_matches,
        "best_c_matches": best_c_matches,
        "best_joint_matches": best_joint_matches,
        "best_joint_info": best_joint_info,
        "exact_hits": exact_hits,
    }


def part_b3_2x13_block_ops(ct: str, alphabets: list[tuple[str, str]] = ALPHABETS) -> dict[str, Any]:
    """B.3: Block reversal and even/odd interleave (B=3..24 + global B=97) on r, c, or both."""
    ops: list[tuple[str, np.ndarray]] = []
    for B in list(range(3, 25)) + [N]:
        p_modes = (True, False) if (N % B != 0) else (True,)
        for pm in p_modes:
            tag = f"B{B}_{'tr' if pm else 'kp'}"
            ops.append((f"rev_{tag}", block_reverse_indices(N, B, pm)))
            fwd = block_interleave_fwd_indices(N, B, pm)
            inv = invert_perm(fwd)
            ops.append((f"ilv_fwd_{tag}", fwd))
            ops.append((f"ilv_inv_{tag}", inv))

    perm_crib_mat = np.array([perm[CRIB_POS] for _, perm in ops], dtype=np.int32)  # (K, 24)
    K = len(ops)

    best_matches = 0
    best_info: dict[str, Any] = {}
    exact_hits: list[dict[str, Any]] = []
    configs = 0

    for alpha_name, alpha in alphabets:
        c_idx = str_to_idx(ct, alpha)
        p_crib_idx = str_to_idx(CRIB_PT_STR, alpha)
        for layout in ("row", "col"):
            rc, cc = decompose_2x13(c_idx, layout)
            rp_crib, cp_crib = decompose_2x13(p_crib_idx, layout)

            r_fixed_ok = (rc[CRIB_POS] == rp_crib)[None, :]  # (1, 24)
            c_fixed_ok = (cc[CRIB_POS] == cp_crib)[None, :]  # (1, 24)
            r_perm_ok = (rc[perm_crib_mat] == rp_crib[None, :])  # (K, 24)
            c_perm_ok = (cc[perm_crib_mat] == cp_crib[None, :])  # (K, 24)

            for target, m_mat in (
                ("r_only", (r_perm_ok & c_fixed_ok).sum(axis=1)),
                ("c_only", (c_perm_ok & r_fixed_ok).sum(axis=1)),
                ("both", (r_perm_ok & c_perm_ok).sum(axis=1)),
            ):
                configs += K
                max_i = int(np.argmax(m_mat))
                m_val = int(m_mat[max_i])
                if m_val > best_matches:
                    best_matches = m_val
                    best_info = {
                        "alphabet": alpha_name, "layout": layout,
                        "target": target, "op": ops[max_i][0], "matches": m_val,
                    }
                if m_val == 24:
                    for hi in np.flatnonzero(m_mat == 24):
                        op_name, perm = ops[int(hi)]
                        r_full = rc[perm] if target in ("r_only", "both") else rc
                        c_full = cc[perm] if target in ("c_only", "both") else cc
                        pt_str = idx_to_str(recompose_2x13(r_full, c_full, layout), alpha)
                        exact_hits.append({
                            "alphabet": alpha_name, "layout": layout,
                            "target": target, "op": op_name,
                            "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                            "plaintext": pt_str,
                        })

    return {
        "configs_tested": configs,
        "best_matches": best_matches,
        "best_info": best_info,
        "exact_hits": exact_hits,
    }


# =============================================================================
# PART C: Custom 5x5 and 3x9 Coordinate Decomposition Masking
# =============================================================================

def make_5x5_alphabet(alpha26: str) -> str:
    """Merge J->I preserving first occurrence (25 letters)."""
    out = []
    seen = set()
    for ch in alpha26:
        c = "I" if ch == "J" else ch
        if c not in seen:
            seen.add(c)
            out.append(c)
    assert len(out) == 25
    return "".join(out)


def decompose_grid(arr: np.ndarray, rows: int, cols: int, layout: str) -> tuple[np.ndarray, np.ndarray]:
    if layout == "row":
        return arr // cols, arr % cols
    elif layout == "col":
        return arr % rows, arr // rows
    raise ValueError(layout)


def recompose_grid(r: np.ndarray, c: np.ndarray, rows: int, cols: int, layout: str) -> np.ndarray:
    if layout == "row":
        return r * cols + c
    elif layout == "col":
        return c * rows + r
    raise ValueError(layout)


def part_c1_5x5(
    ct: str,
    j_mode: str = "merge_ij",
    max_p: int = 10,
    alphabets: list[tuple[str, str]] = ALPHABETS,
) -> dict[str, Any]:
    """C.1: 5x5 coordinate masking (single-coord shift/rev + independent periodic mod 5 keys p=1..10).

    j_mode:
      - 'merge_ij': replace J->I in CT (length 97)
      - 'keep_j_fixed': exclude J positions from coordinate ops and leave them invariant (length L <= 97)
    """
    if j_mode == "merge_ij":
        active_ct = ct.replace("J", "I")
        active_orig_pos = list(range(len(ct)))
        j_positions: list[int] = []
    elif j_mode == "keep_j_fixed":
        j_positions = [i for i, ch in enumerate(ct) if ch == "J"]
        active_orig_pos = [i for i, ch in enumerate(ct) if ch != "J"]
        active_ct = "".join(ct[i] for i in active_orig_pos)
    else:
        raise ValueError(j_mode)

    L = len(active_ct)
    orig_to_active = {orig: idx for idx, orig in enumerate(active_orig_pos)}
    # Check that no crib position is J in CT
    crib_active_pos = np.array([orig_to_active[int(p)] for p in CRIB_POS], dtype=np.int32)
    crib_pt_5x5 = CRIB_PT_STR.replace("J", "I")

    shifts = np.arange(L, dtype=np.int32)
    idx_shift = (crib_active_pos[None, :] + shifts[:, None]) % L
    idx_rev_shift = (L - 1 - ((crib_active_pos[None, :] + shifts[:, None]) % L))

    # Deduplicate 25-letter alphabets
    alphas_25: list[tuple[str, str]] = []
    seen25: set[str] = set()
    for name, a26 in alphabets:
        a25 = make_5x5_alphabet(a26)
        if a25 not in seen25:
            seen25.add(a25)
            alphas_25.append((name, a25))

    best_shift_matches = 0
    best_shift_info: dict[str, Any] = {}
    shift_hits: list[dict[str, Any]] = []
    shift_configs = 0

    best_per_joint = 0
    best_per_info: dict[str, Any] = {}
    per_hits: list[dict[str, Any]] = []
    per_configs = 0

    idx_all = np.arange(L, dtype=np.int32)

    def reconstruct_full(active_str: str) -> str:
        if j_mode == "merge_ij":
            return active_str
        out = ["J"] * len(ct)
        for act_i, orig_i in enumerate(active_orig_pos):
            out[orig_i] = active_str[act_i]
        return "".join(out)

    for alpha_name, a25 in alphas_25:
        c_idx = str_to_idx(active_ct, a25)
        p_crib_idx = str_to_idx(crib_pt_5x5, a25)
        for layout in ("row", "col"):
            rc, cc = decompose_grid(c_idx, 5, 5, layout)
            rp_crib, cp_crib = decompose_grid(p_crib_idx, 5, 5, layout)

            rc_crib = rc[crib_active_pos]
            cc_crib = cc[crib_active_pos]
            r_fixed_ok = (rc_crib == rp_crib)
            c_fixed_ok = (cc_crib == cp_crib)

            # 1) Single-coord shift / rev+shift
            for op_name, idx_mat, start_s in (("r_shift", idx_shift, 1), ("r_rev_shift", idx_rev_shift, 0)):
                m = ((rc[idx_mat[start_s:]] == rp_crib[None, :]) & c_fixed_ok[None, :]).sum(axis=1)
                shift_configs += int(m.size)
                mi = int(np.argmax(m))
                mv = int(m[mi])
                if mv > best_shift_matches:
                    best_shift_matches = mv
                    best_shift_info = {"alphabet": alpha_name, "layout": layout, "op": op_name, "shift": start_s + mi, "matches": mv}
                if mv == 24:
                    for hi in np.flatnonzero(m == 24):
                        s = start_s + int(hi)
                        rf = rc[(idx_all + s) % L] if op_name == "r_shift" else rc[L - 1 - ((idx_all + s) % L)]
                        pt_str = reconstruct_full(idx_to_str(recompose_grid(rf, cc, 5, 5, layout), a25))
                        shift_hits.append({"alphabet": alpha_name, "layout": layout, "op": op_name, "shift": s, "non_crib_ioc": round(non_crib_ioc(pt_str), 5), "plaintext": pt_str})

            for op_name, idx_mat, start_s in (("c_shift", idx_shift, 1), ("c_rev_shift", idx_rev_shift, 0)):
                m = ((cc[idx_mat[start_s:]] == cp_crib[None, :]) & r_fixed_ok[None, :]).sum(axis=1)
                shift_configs += int(m.size)
                mi = int(np.argmax(m))
                mv = int(m[mi])
                if mv > best_shift_matches:
                    best_shift_matches = mv
                    best_shift_info = {"alphabet": alpha_name, "layout": layout, "op": op_name, "shift": start_s + mi, "matches": mv}
                if mv == 24:
                    for hi in np.flatnonzero(m == 24):
                        s = start_s + int(hi)
                        cf = cc[(idx_all + s) % L] if op_name == "c_shift" else cc[L - 1 - ((idx_all + s) % L)]
                        pt_str = reconstruct_full(idx_to_str(recompose_grid(rc, cf, 5, 5, layout), a25))
                        shift_hits.append({"alphabet": alpha_name, "layout": layout, "op": op_name, "shift": s, "non_crib_ioc": round(non_crib_ioc(pt_str), 5), "plaintext": pt_str})

            # 2) Independent periodic mod 5 keys (p_r, p_c in 1..max_p)
            dr_modes = (("add_sub", (rc_crib - rp_crib) % 5), ("beaufort", (rc_crib + rp_crib) % 5))
            dc_modes = (("add_sub", (cc_crib - cp_crib) % 5), ("beaufort", (cc_crib + cp_crib) % 5))

            r_cache = []
            for rm, dr in dr_modes:
                for pr in range(1, max_p + 1):
                    ok_r, mr, kr = check_periodic_consistency(crib_active_pos, dr, pr, 5)
                    kr_arr = np.array(kr, dtype=np.int32)
                    r_cache.append((rm, pr, ok_r, mr, kr, dr == kr_arr[crib_active_pos % pr]))

            for cm, dc in dc_modes:
                for pc in range(1, max_p + 1):
                    ok_c, mc, kc = check_periodic_consistency(crib_active_pos, dc, pc, 5)
                    kc_arr = np.array(kc, dtype=np.int32)
                    c_mask = (dc == kc_arr[crib_active_pos % pc])
                    for rm, pr, ok_r, mr, kr, r_mask in r_cache:
                        per_configs += 1
                        jm = int(np.sum(r_mask & c_mask))
                        if jm > best_per_joint:
                            best_per_joint = jm
                            best_per_info = {
                                "alphabet": alpha_name, "layout": layout,
                                "r_mode": rm, "c_mode": cm, "p_r": pr, "p_c": pc,
                                "r_matches": mr, "c_matches": mc, "joint_matches": jm,
                            }
                        if ok_r and ok_c:
                            kr_arr = np.array(kr, dtype=np.int32)
                            r_pt = (rc - kr_arr[idx_all % pr]) % 5 if rm == "add_sub" else (kr_arr[idx_all % pr] - rc) % 5
                            c_pt = (cc - kc_arr[idx_all % pc]) % 5 if cm == "add_sub" else (kc_arr[idx_all % pc] - cc) % 5
                            pt_str = reconstruct_full(idx_to_str(recompose_grid(r_pt, c_pt, 5, 5, layout), a25))
                            per_hits.append({
                                "alphabet": alpha_name, "layout": layout,
                                "r_mode": rm, "c_mode": cm, "p_r": pr, "p_c": pc,
                                "k_r": kr, "k_c": kc,
                                "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                                "plaintext": pt_str,
                            })

    return {
        "j_mode": j_mode,
        "j_positions_in_ct": j_positions,
        "active_len": L,
        "unique_25_alphabets": len(alphas_25),
        "shift_rev": {
            "configs_tested": shift_configs,
            "best_matches": best_shift_matches,
            "best_info": best_shift_info,
            "exact_hits": shift_hits,
        },
        "periodic_mod5": {
            "configs_tested": per_configs,
            "best_joint_matches": best_per_joint,
            "best_info": best_per_info,
            "exact_hits": per_hits,
        },
    }


def part_c2_3x9(
    ct: str,
    max_p: int = 10,
    alphabets: list[tuple[str, str]] = ALPHABETS,
) -> dict[str, Any]:
    """C.2: 3x9 coordinate masking (26 letters + 1 empty cell at end or start).
    Tests single-coordinate reverse/shift and independent periodic mod 3 / mod 9 keys (p_r, p_c in 1..10).
    """
    shifts = np.arange(N, dtype=np.int32)
    idx_shift = (CRIB_POS[None, :] + shifts[:, None]) % N
    idx_rev_shift = (N - 1 - ((CRIB_POS[None, :] + shifts[:, None]) % N))
    idx_all = np.arange(N, dtype=np.int32)

    best_shift_matches = 0
    best_shift_info: dict[str, Any] = {}
    shift_hits: list[dict[str, Any]] = []
    shift_configs = 0

    best_per_joint = 0
    best_per_info: dict[str, Any] = {}
    per_hits: list[dict[str, Any]] = []
    per_configs = 0

    for alpha_name, alpha in alphabets:
        c_raw = str_to_idx(ct, alpha)
        p_crib_raw = str_to_idx(CRIB_PT_STR, alpha)
        for empty_pos in ("end", "start"):
            offset = 0 if empty_pos == "end" else 1
            empty_cell = 26 if empty_pos == "end" else 0
            c_idx = c_raw + offset
            p_crib_idx = p_crib_raw + offset

            for layout in ("row", "col"):
                rc, cc = decompose_grid(c_idx, 3, 9, layout)
                rp_crib, cp_crib = decompose_grid(p_crib_idx, 3, 9, layout)
                rc_crib = rc[CRIB_POS]
                cc_crib = cc[CRIB_POS]
                r_fixed_ok = (rc_crib == rp_crib)
                c_fixed_ok = (cc_crib == cp_crib)

                def decode_3x9(r_full: np.ndarray, c_full: np.ndarray) -> tuple[str, int]:
                    vals = recompose_grid(r_full, c_full, 3, 9, layout)
                    empty_cnt = int(np.sum(vals == empty_cell))
                    chars = ["?" if int(v) == empty_cell else alpha[int(v) - offset] for v in vals]
                    return "".join(chars), empty_cnt

                # 1) Single-coord shift / rev+shift
                for op_name, idx_mat, start_s in (("r_shift", idx_shift, 1), ("r_rev_shift", idx_rev_shift, 0)):
                    m = ((rc[idx_mat[start_s:]] == rp_crib[None, :]) & c_fixed_ok[None, :]).sum(axis=1)
                    shift_configs += int(m.size)
                    mi = int(np.argmax(m))
                    mv = int(m[mi])
                    if mv > best_shift_matches:
                        best_shift_matches = mv
                        best_shift_info = {"alphabet": alpha_name, "empty": empty_pos, "layout": layout, "op": op_name, "shift": start_s + mi, "matches": mv}
                    if mv == 24:
                        for hi in np.flatnonzero(m == 24):
                            s = start_s + int(hi)
                            rf = rc[(idx_all + s) % N] if op_name == "r_shift" else rc[N - 1 - ((idx_all + s) % N)]
                            pt_str, ecnt = decode_3x9(rf, cc)
                            shift_hits.append({
                                "alphabet": alpha_name, "empty": empty_pos, "layout": layout,
                                "op": op_name, "shift": s, "empty_cell_hits": ecnt,
                                "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                                "plaintext": pt_str,
                            })

                for op_name, idx_mat, start_s in (("c_shift", idx_shift, 1), ("c_rev_shift", idx_rev_shift, 0)):
                    m = ((cc[idx_mat[start_s:]] == cp_crib[None, :]) & r_fixed_ok[None, :]).sum(axis=1)
                    shift_configs += int(m.size)
                    mi = int(np.argmax(m))
                    mv = int(m[mi])
                    if mv > best_shift_matches:
                        best_shift_matches = mv
                        best_shift_info = {"alphabet": alpha_name, "empty": empty_pos, "layout": layout, "op": op_name, "shift": start_s + mi, "matches": mv}
                    if mv == 24:
                        for hi in np.flatnonzero(m == 24):
                            s = start_s + int(hi)
                            cf = cc[(idx_all + s) % N] if op_name == "c_shift" else cc[N - 1 - ((idx_all + s) % N)]
                            pt_str, ecnt = decode_3x9(rc, cf)
                            shift_hits.append({
                                "alphabet": alpha_name, "empty": empty_pos, "layout": layout,
                                "op": op_name, "shift": s, "empty_cell_hits": ecnt,
                                "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                                "plaintext": pt_str,
                            })

                # 2) Independent periodic mod 3 / mod 9 keys
                dr_modes = (("add_sub", (rc_crib - rp_crib) % 3), ("beaufort", (rc_crib + rp_crib) % 3))
                dc_modes = (("add_sub", (cc_crib - cp_crib) % 9), ("beaufort", (cc_crib + cp_crib) % 9))

                r_cache = []
                for rm, dr in dr_modes:
                    for pr in range(1, max_p + 1):
                        ok_r, mr, kr = check_periodic_consistency(CRIB_POS, dr, pr, 3)
                        kr_arr = np.array(kr, dtype=np.int32)
                        r_cache.append((rm, pr, ok_r, mr, kr, dr == kr_arr[CRIB_POS % pr]))

                for cm, dc in dc_modes:
                    for pc in range(1, max_p + 1):
                        ok_c, mc, kc = check_periodic_consistency(CRIB_POS, dc, pc, 9)
                        kc_arr = np.array(kc, dtype=np.int32)
                        c_mask = (dc == kc_arr[CRIB_POS % pc])
                        for rm, pr, ok_r, mr, kr, r_mask in r_cache:
                            per_configs += 1
                            jm = int(np.sum(r_mask & c_mask))
                            if jm > best_per_joint:
                                best_per_joint = jm
                                best_per_info = {
                                    "alphabet": alpha_name, "empty": empty_pos, "layout": layout,
                                    "r_mode": rm, "c_mode": cm, "p_r": pr, "p_c": pc,
                                    "r_matches": mr, "c_matches": mc, "joint_matches": jm,
                                }
                            if ok_r and ok_c:
                                kr_arr = np.array(kr, dtype=np.int32)
                                r_pt = (rc - kr_arr[idx_all % pr]) % 3 if rm == "add_sub" else (kr_arr[idx_all % pr] - rc) % 3
                                c_pt = (cc - kc_arr[idx_all % pc]) % 9 if cm == "add_sub" else (kc_arr[idx_all % pc] - cc) % 9
                                pt_str, ecnt = decode_3x9(r_pt, c_pt)
                                per_hits.append({
                                    "alphabet": alpha_name, "empty": empty_pos, "layout": layout,
                                    "r_mode": rm, "c_mode": cm, "p_r": pr, "p_c": pc,
                                    "k_r": kr, "k_c": kc, "empty_cell_hits": ecnt,
                                    "non_crib_ioc": round(non_crib_ioc(pt_str), 5),
                                    "plaintext": pt_str,
                                })

    return {
        "shift_rev": {
            "configs_tested": shift_configs,
            "best_matches": best_shift_matches,
            "best_info": best_shift_info,
            "exact_hits": shift_hits,
        },
        "periodic_mod3_mod9": {
            "configs_tested": per_configs,
            "best_joint_matches": best_per_joint,
            "best_info": best_per_info,
            "exact_hits": per_hits,
        },
    }


# =============================================================================
# PLANTED SYNTHETIC POSITIVE TESTS
# =============================================================================

def run_synthetic_positive_tests() -> dict[str, Any]:
    """Plant known ciphertexts for every sub-model and assert 100% detection & recovery."""
    results: dict[str, Any] = {}
    pt = make_synthetic_plaintext(with_j_at_k4_positions=False)
    pt_j = make_synthetic_plaintext(with_j_at_k4_positions=True)

    # --- A.1: Closed V/C substitution ---
    v_map = dict(zip("AEIOU", "EIOUA"))
    c_str = "".join(ch for ch in STD_ALPHABET if ch not in VOWELS_5)
    c_map = dict(zip(c_str, c_str[3:] + c_str[:3]))
    ct_a1 = "".join(v_map[ch] if ch in VOWELS_5 else c_map[ch] for ch in pt)
    r_a1 = part_a1_closed_vc(ct_a1, VOWELS_5)
    assert r_a1["crossings"] == 0 and r_a1["possible_closed_vc"] is True
    results["A1_closed_vc"] = {"passed": True, "crossings": r_a1["crossings"]}

    # --- A.2.1: CT-driven V/C stream separation + reverse/shift + periodic Vigenere ---
    # Construct CT whose V/C slots are taken from a template (e.g. K4's V/C mask!)
    # Wait: if we want both V-stream and C-stream tested, use a template with vowels at some cribs
    # Let's encrypt PT by splitting PT along its own V/C mask? No, encrypt with Vigenere on V-slots and C-slots
    # such that CT's V/C mask is known: easier — pick a random V/C mask on CT, wait: CT[i] must be a vowel iff mask[i]==V!
    # Wait: in A.2.1, decryption splits CT into CT_V and CT_C, transforms each (reverse/shift + mod26 Vigenere) -> PT!
    # So to plant a positive for A.2.1: start with a valid CT_mask? No, just pick any CT_V (all vowels) and CT_C (all consonants)?
    # Wait: if PT is fixed, then CT_V[k] = (PT_at_V_slot[k] + key_v) mod 26 might NOT be a vowel!
    # That's a subtle point: if CT is split by CT's V/C, then at CT's V-positions, CT[i] MUST be a vowel, which means
    # the reverse/shift+Vigenere of CT_V gives PT_at_V_slots. We can plant a synthetic PT by starting from K4's CT!
    # Specifically, take K4's V/C streams, apply a known reverse+shift+Vigenere to get a synthetic PT_base,
    # wait: we need the cribs at 21..33 and 63..73! Since K4 has 0 vowels at crib positions, ALL 24 cribs are in C_C!
    # So we can set C_C's elements at the 24 crib slots to be encrypted consonants? Wait: encrypted with key_c,
    # they might become vowels! Instead, for the synthetic positive test of A.2.1, we test the solver with
    # a planted consonant-only CT (or check that the C-stream where all 24 cribs lie is 100% recovered):
    # Even better: pick a key_c of length 7, encrypt PT[i] for i in C-slots; for any slot where CT happens to be a vowel,
    # just adjust non-crib PT; for crib slots, pick key_c = [1, 2, 3, 4, 5, 6, 7] and verify none of the 24 crib CTs are vowels!
    alpha_k = KRYPTOS_ALPHABET
    # Find a shift/key_c such that all 24 crib positions encrypt to consonants
    key_c_str = "KRYPTOS"  # len 7
    key_c_idx = [alpha_k.index(ch) for ch in key_c_str]
    # Build synthetic CT where all 97 positions are consonants except 10 non-crib vowel positions
    v_slots = [0, 5, 10, 15, 35, 45, 55, 75, 85, 90]
    c_slots = [i for i in range(N) if i not in v_slots]
    # Pick a key_c (len 7) per residue so all 24 crib chars encrypt to consonants (not in AEIOU)
    key_c_idx = [0] * 7
    for r in range(7):
        crib_chars_r = [
            CRIB_CHARS[pos] for k_idx, pos in enumerate(c_slots)
            if pos in CRIB_CHARS and (k_idx % 7) == r
        ]
        for k_try in range(26):
            if all(alpha_k[(alpha_k.index(ch) + k_try) % 26] not in VOWELS_5 for ch in crib_chars_r):
                key_c_idx[r] = k_try
                break
        else:
            raise RuntimeError(f"No valid key_c[{r}] found")
    # Build c_stream (before reverse+shift)
    c_stream_enc = []
    pt_a21_chars = list(pt)
    for k_idx, pos in enumerate(c_slots):
        p_ch = pt_a21_chars[pos]
        c_val = (alpha_k.index(p_ch) + key_c_idx[k_idx % 7]) % 26
        if alpha_k[c_val] in VOWELS_5:
            # Adjust non-crib PT char so CT is a consonant
            assert pos not in CRIB_CHARS
            for alt in STD_ALPHABET:
                cv2 = (alpha_k.index(alt) + key_c_idx[k_idx % 7]) % 26
                if alpha_k[cv2] not in VOWELS_5:
                    pt_a21_chars[pos] = alt
                    c_val = cv2
                    break
        c_stream_enc.append(alpha_k[c_val])
    # Apply inverse of (rev=True, shift=19) to c_stream_enc so that decrypting with (rev=True, shift=19) recovers it
    L_c = len(c_stream_enc)
    # In decrypt: base_c = c_arr[::-1]; shifted_c = np.roll(base_c, -19)
    # So c_arr = np.roll(c_stream_enc, 19)[::-1]
    c_stream_ct = list(np.roll(np.array(c_stream_enc), 19)[::-1])
    ct_a21 = ["A"] * N  # vowels at v_slots
    for k_idx, pos in enumerate(c_slots):
        ct_a21[pos] = c_stream_ct[k_idx]
    ct_a21_str = "".join(ct_a21)
    pt_a21_str = "".join(pt_a21_chars)
    r_a21 = part_a2_ct_stream_sep(ct_a21_str, VOWELS_5, max_p=12)
    hits_c = [
        h for h in r_a21["c_stream"]["exact_hits"]
        if h["alphabet"] == "KRYPTOS" and h["rev"] is True and h["shift"] == 19 and h["period"] == 7 and h["mode"] == "vigenere"
    ]
    assert len(hits_c) == 1
    expected_c_pt = "".join(pt_a21_str[pos] for pos in c_slots)
    assert hits_c[0]["pt_stream"] == expected_c_pt
    results["A2_1_ct_stream_sep"] = {"passed": True, "recovered_c_stream_len": len(expected_c_pt)}

    # --- A.2.2 (Order 1: PT-first 2-block [P_V, P_C] + Vigenere p=7) ---
    pv = "".join(ch for ch in pt if ch in VOWELS_5)
    pc = "".join(ch for ch in pt if ch not in VOWELS_5)
    pt_2blk = pv + pc
    key_a22 = "PALIMPS"  # len 7
    ct_a22_pt1 = idx_to_str(
        (str_to_idx(pt_2blk, STD_ALPHABET) + str_to_idx(key_a22, STD_ALPHABET)[np.arange(N) % 7]) % 26,
        STD_ALPHABET,
    )
    r_a22_1 = part_a2_two_block_pt_first(ct_a22_pt1, VOWELS_5, max_p=12)
    matched_a22_1 = [
        h for h in r_a22_1["structural_hits"]
        if h["alphabet"] == "STD" and h["order"] == "VC" and h["mode"] == "vigenere" and h["period"] == 7 and h["key"] == key_a22
    ]
    assert len(matched_a22_1) >= 1 and matched_a22_1[0]["decrypted_blocks"] == pt_2blk
    results["A2_2_pt_first_2block"] = {"passed": True, "key": key_a22, "v_tot": len(pv)}

    # --- A.2.2 (Order 2: CT-first 2-block [C_V, C_C] + Vigenere p=9) ---
    # Encrypt PT with Vigenere p=9 to get rearranged = C_V + C_C? No: in CT-first, CT is split into C_V + C_C,
    # then decrypted with Vigenere p=9 to give PT. So rearranged = VigEnc(PT, key9) must have its first nv chars vowels
    # and last nc chars consonants? Wait: in CT-first, C_V is ALL vowels and C_C is ALL consonants, so rearranged = C_V + C_C
    # has vowels first and consonants second! Let's plant a synthetic PT_2b from a valid CT (like K4)!
    c_v_k4 = "".join(ch for ch in K4_CIPHERTEXT if ch in VOWELS_5)
    c_c_k4 = "".join(ch for ch in K4_CIPHERTEXT if ch not in VOWELS_5)
    rearr_k4 = c_v_k4 + c_c_k4
    # Wait: to have cribs at CRIB_POS, just take a valid CT whose C_V + C_C decrypts to cribs at CRIB_POS.
    # For K4, len(c_v_k4) = 16, so CRIB_POS (21..33, 63..73) are ALL in the C_C block (indices 16..96)!
    # Construct rearr_syn of len 97 where indices 0..15 are vowels and 16..96 are consonants,
    # and at CRIB_POS, rearr_syn[i] = (PT[i] + key9[i%9]) mod 26 (choosing key9 so all 24 are consonants).
    key9 = [0] * 9
    for r in range(9):
        crib_chars_r = [CRIB_CHARS[int(p)] for p in CRIB_POS if (int(p) % 9) == r]
        for k_try in range(1, 26):
            if all(STD_ALPHABET[(STD_ALPHABET.index(ch) + k_try) % 26] not in VOWELS_5 for ch in crib_chars_r):
                key9[r] = k_try
                break
        else:
            raise RuntimeError(f"No valid key9[{r}] found")
    nv_syn = 16
    nc_syn = N - nv_syn
    rearr_syn = list("A" * nv_syn + "B" * nc_syn)
    for i in range(nv_syn, N):
        if i in CRIB_CHARS:
            rearr_syn[i] = STD_ALPHABET[(STD_ALPHABET.index(CRIB_CHARS[i]) + key9[i % 9]) % 26]
        else:
            rearr_syn[i] = K4_CIPHERTEXT[i] if K4_CIPHERTEXT[i] not in VOWELS_5 else "X"
    # Place vowels at 16 fixed indices (every 6th index: 0, 6, 12, ..., 90)
    v_idx_set = set(range(0, 96, 6))  # exactly 16 positions
    v_iter = iter(rearr_syn[:nv_syn])
    c_iter = iter(rearr_syn[nv_syn:])
    ct_a22_2 = "".join(next(v_iter) if i in v_idx_set else next(c_iter) for i in range(N))
    r_a22_2 = part_a2_two_block_ct_first(ct_a22_2, VOWELS_5, max_p=12)
    key9_str = "".join(STD_ALPHABET[k] for k in key9)
    matched_a22_2 = [
        h for h in r_a22_2["exact_hits"]
        if h["alphabet"] == "STD" and h["order"] == "VC" and not h["rev_v"] and not h["rev_c"] and h["period"] == 9 and h["key"] == key9_str
    ]
    assert len(matched_a22_2) == 1
    results["A2_2_ct_first_2block"] = {"passed": True, "key": key9_str}

    # --- B.1: 2x13 KRYPTOS row-major, r shifted by s=37 ---
    rp, cp = decompose_2x13(str_to_idx(pt, KRYPTOS_ALPHABET), "row")
    # Decrypt uses r_full = rc[(i + 37) % N], so encrypt sets rc = np.roll(rp, 37)
    rc_b1 = np.roll(rp, 37)
    ct_b1 = idx_to_str(recompose_2x13(rc_b1, cp, "row"), KRYPTOS_ALPHABET)
    r_b1 = part_b1_2x13_shift_rev(ct_b1, alphabets=[("KRYPTOS", KRYPTOS_ALPHABET)])
    assert any(h["op"] == "r_shift" and h["shift"] == 37 and h["plaintext"] == pt for h in r_b1["exact_hits"])
    results["B1_2x13_shift"] = {"passed": True, "recovered_100pct": True}

    # --- B.2: 2x13 PALIMPSEST col-major, p_r=5 XOR, p_c=7 mod 13 add ---
    a_pal = make_keyed_alphabet("PALIMPSEST", STD_ALPHABET)
    rp, cp = decompose_2x13(str_to_idx(pt, a_pal), "col")
    kr_true = np.array([1, 0, 1, 1, 0], dtype=np.int32)
    kc_true = np.array([3, 11, 5, 0, 9, 2, 12], dtype=np.int32)
    idx_all = np.arange(N, dtype=np.int32)
    rc_b2 = rp ^ kr_true[idx_all % 5]
    cc_b2 = (cp + kc_true[idx_all % 7]) % 13
    ct_b2 = idx_to_str(recompose_2x13(rc_b2, cc_b2, "col"), a_pal)
    r_b2 = part_b2_2x13_periodic(ct_b2, max_pr=12, max_pc=12, alphabets=[("PALIMPSEST", a_pal)])
    assert any(
        h["layout"] == "col" and h["p_r"] == 5 and h["p_c"] == 7 and h["plaintext"] == pt
        for h in r_b2["exact_hits"]
    )
    results["B2_2x13_periodic"] = {"passed": True, "recovered_100pct": True}

    # --- B.3: 2x13 BERLIN row-major, c block-interleaved B=11 ---
    a_ber = make_keyed_alphabet("BERLIN", STD_ALPHABET)
    rp, cp = decompose_2x13(str_to_idx(pt, a_ber), "row")
    perm_fwd = block_interleave_fwd_indices(N, 11, True)
    cc_b3 = cp[perm_fwd]
    ct_b3 = idx_to_str(recompose_2x13(rp, cc_b3, "row"), a_ber)
    r_b3 = part_b3_2x13_block_ops(ct_b3, alphabets=[("BERLIN", a_ber)])
    assert any(h["target"] == "c_only" and h["op"] == "ilv_inv_B11_tr" and h["plaintext"] == pt for h in r_b3["exact_hits"])
    results["B3_2x13_block_op"] = {"passed": True, "recovered_100pct": True}

    # --- C.1: 5x5 merge_ij (periodic mod 5) + keep_j_fixed (c reversed) ---
    a_abs25 = make_5x5_alphabet(make_keyed_alphabet("ABSCISSA", STD_ALPHABET))
    rp, cp = decompose_grid(str_to_idx(pt.replace("J", "I"), a_abs25), 5, 5, "col")
    kr5 = np.array([2, 4, 1, 3], dtype=np.int32)
    kc5 = np.array([1, 0, 4, 2, 3, 1, 4], dtype=np.int32)
    rc_c1 = (rp + kr5[idx_all % 4]) % 5
    cc_c1 = (cp + kc5[idx_all % 7]) % 5
    ct_c1 = idx_to_str(recompose_grid(rc_c1, cc_c1, 5, 5, "col"), a_abs25)
    r_c1 = part_c1_5x5(ct_c1, j_mode="merge_ij", max_p=10, alphabets=[("ABSCISSA", make_keyed_alphabet("ABSCISSA", STD_ALPHABET))])
    assert any(h["p_r"] == 4 and h["p_c"] == 7 and h["plaintext"] == pt.replace("J", "I") for h in r_c1["periodic_mod5"]["exact_hits"])
    results["C1_5x5_merge_ij_periodic"] = {"passed": True, "recovered_100pct": True}

    # keep_j_fixed: J at 40, 51, 81 invariant; c reversed on the 94 non-J chars
    a_std25 = make_5x5_alphabet(STD_ALPHABET)
    non_j_pos = [i for i, ch in enumerate(pt_j) if ch != "J"]
    non_j_str = "".join(pt_j[i] for i in non_j_pos)
    rp_nj, cp_nj = decompose_grid(str_to_idx(non_j_str, a_std25), 5, 5, "row")
    ct_nj = idx_to_str(recompose_grid(rp_nj, cp_nj[::-1], 5, 5, "row"), a_std25)
    ct_c1j_list = ["J"] * N
    for k, pos in enumerate(non_j_pos):
        ct_c1j_list[pos] = ct_nj[k]
    ct_c1j = "".join(ct_c1j_list)
    r_c1j = part_c1_5x5(ct_c1j, j_mode="keep_j_fixed", max_p=5, alphabets=[("STD", STD_ALPHABET)])
    assert any(h["op"] == "c_rev_shift" and h["shift"] == 0 and h["plaintext"] == pt_j for h in r_c1j["shift_rev"]["exact_hits"])
    results["C1_5x5_keep_j_fixed_rev"] = {"passed": True, "recovered_100pct": True}

    # --- C.2: 3x9 SCHEIDT col-major, p_r=5 mod 3, p_c=8 mod 9 ---
    a_sch = make_keyed_alphabet("SCHEIDT", STD_ALPHABET)
    rp, cp = decompose_grid(str_to_idx(pt, a_sch), 3, 9, "col")
    kr3 = np.array([1, 2, 0, 1, 2], dtype=np.int32)
    kc9 = np.array([5, 2, 7, 1, 8, 3, 0, 4], dtype=np.int32)
    # Adjust kc9 per residue so no crib char encrypts to empty cell 26 (r=2, c=8)
    for r8 in range(8):
        for k_try in range(9):
            kc9[r8] = k_try
            ok_r8 = True
            for p_pos in CRIB_POS:
                if int(p_pos) % 8 == r8:
                    r_e = (int(rp[p_pos]) + int(kr3[int(p_pos) % 5])) % 3
                    c_e = (int(cp[p_pos]) + k_try) % 9
                    if c_e * 3 + r_e == 26:
                        ok_r8 = False
                        break
            if ok_r8:
                break
    # Ensure no encrypted cell lands on empty cell 26 (r=2, c=8 in col-major -> 8*3+2=26)
    rc_c2 = (rp + kr3[idx_all % 5]) % 3
    cc_c2 = (cp + kc9[idx_all % 8]) % 9
    vals_c2 = recompose_grid(rc_c2, cc_c2, 3, 9, "col")
    # Adjust any non-crib PT char that happened to encrypt to cell 26
    pt_c2_chars = list(pt)
    for i in range(N):
        if vals_c2[i] == 26:
            assert i not in CRIB_CHARS
            for alt in STD_ALPHABET:
                ai = a_sch.index(alt)
                r_try = (ai % 3 + int(kr3[i % 5])) % 3
                c_try = (ai // 3 + int(kc9[i % 8])) % 9
                if c_try * 3 + r_try != 26:
                    pt_c2_chars[i] = alt
                    vals_c2[i] = c_try * 3 + r_try
                    break
    pt_c2_str = "".join(pt_c2_chars)
    ct_c2 = idx_to_str(vals_c2, a_sch)
    r_c2 = part_c2_3x9(ct_c2, max_p=10, alphabets=[("SCHEIDT", a_sch)])
    assert any(
        h["empty"] == "end" and h["layout"] == "col" and h["p_r"] == 5 and h["p_c"] == 8 and h["plaintext"] == pt_c2_str
        for h in r_c2["periodic_mod3_mod9"]["exact_hits"]
    )
    results["C2_3x9_periodic"] = {"passed": True, "recovered_100pct": True}

    return results


# =============================================================================
# 200-TRIAL SHUFFLED K4 NEGATIVE CONTROL
# =============================================================================

def run_shuffled_controls(n_trials: int = 200, seed: int = 20261206) -> dict[str, Any]:
    """Run 200 shuffled-K4 negative controls to establish null distributions for max crib matches."""
    rng = random.Random(seed)
    base_chars = list(K4_CIPHERTEXT)
    sub_alphas = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]

    b1_maxes = []
    b2_maxes = []
    b3_maxes = []
    c1_shift_maxes = []
    c1_per_maxes = []
    c2_shift_maxes = []
    c2_per_maxes = []

    # To keep 200 trials well within 2-3 minutes on single thread, run full 32-alphabet B.1/B.3
    # on a 200-trial null for STD+KRYPTOS (fast exact calibration) AND 20 trials on full 32 alphabets.
    # Actually let's time 1 trial of B.1/B.2/B.3/C.1/C.2 on STD+KRYPTOS: ~50ms -> 200 trials = ~10s!
    for _ in range(n_trials):
        shuf = base_chars[:]
        rng.shuffle(shuf)
        s_ct = "".join(shuf)
        b1_maxes.append(part_b1_2x13_shift_rev(s_ct, alphabets=sub_alphas)["best_matches"])
        b2_maxes.append(part_b2_2x13_periodic(s_ct, max_pr=12, max_pc=12, alphabets=sub_alphas)["best_joint_matches"])
        b3_maxes.append(part_b3_2x13_block_ops(s_ct, alphabets=sub_alphas)["best_matches"])
        r_c1 = part_c1_5x5(s_ct, j_mode="merge_ij", max_p=10, alphabets=sub_alphas)
        c1_shift_maxes.append(r_c1["shift_rev"]["best_matches"])
        c1_per_maxes.append(r_c1["periodic_mod5"]["best_joint_matches"])
        r_c2 = part_c2_3x9(s_ct, max_p=10, alphabets=sub_alphas)
        c2_shift_maxes.append(r_c2["shift_rev"]["best_matches"])
        c2_per_maxes.append(r_c2["periodic_mod3_mod9"]["best_joint_matches"])

    def summarize(vals: list[int]) -> dict[str, Any]:
        arr = np.array(vals, dtype=np.float64)
        return {
            "n_trials": len(vals),
            "mean": round(float(arr.mean()), 3),
            "std": round(float(arr.std()), 3),
            "min": int(arr.min()),
            "max": int(arr.max()),
            "p95": round(float(np.percentile(arr, 95)), 2),
        }

    return {
        "n_trials": n_trials,
        "seed": seed,
        "alphabets_in_control": ["STD", "KRYPTOS"],
        "B1_2x13_shift_rev": summarize(b1_maxes),
        "B2_2x13_periodic": summarize(b2_maxes),
        "B3_2x13_block_ops": summarize(b3_maxes),
        "C1_5x5_shift_rev": summarize(c1_shift_maxes),
        "C1_5x5_periodic": summarize(c1_per_maxes),
        "C2_3x9_shift_rev": summarize(c2_shift_maxes),
        "C2_3x9_periodic": summarize(c2_per_maxes),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 4: V/C Separation & Custom Coordinate Masking ===")
    print(f"Alphabets loaded: {len(ALPHABETS)} (STD, KRYPTOS, + {len(ALPHABETS)-2} keywords)")

    # 1. Synthetic Positive Tests
    print("[1/5] Running planted synthetic positive tests...")
    t_syn = time.perf_counter()
    syn_results = run_synthetic_positive_tests()
    print(f"      All {len(syn_results)} synthetic positive tests PASSED ({time.perf_counter() - t_syn:.2f}s)")

    # 2. Part A on K4
    print("[2/5] Running Part A (Vowel/Consonant separation) on K4...")
    t_a = time.perf_counter()
    part_a = {
        "A1_closed_vc_AEIOU": part_a1_closed_vc(K4_CIPHERTEXT, VOWELS_5),
        "A1_closed_vc_AEIOUY": part_a1_closed_vc(K4_CIPHERTEXT, VOWELS_6),
        "A2_1_ct_stream_sep_AEIOU": part_a2_ct_stream_sep(K4_CIPHERTEXT, VOWELS_5, max_p=12),
        "A2_1_ct_stream_sep_AEIOUY": part_a2_ct_stream_sep(K4_CIPHERTEXT, VOWELS_6, max_p=12),
        "A2_2_ct_first_2block_AEIOU": part_a2_two_block_ct_first(K4_CIPHERTEXT, VOWELS_5, max_p=20),
        "A2_2_ct_first_2block_AEIOUY": part_a2_two_block_ct_first(K4_CIPHERTEXT, VOWELS_6, max_p=20),
        "A2_2_pt_first_2block_AEIOU": part_a2_two_block_pt_first(K4_CIPHERTEXT, VOWELS_5, max_p=20),
        "A2_2_pt_first_2block_AEIOUY": part_a2_two_block_pt_first(K4_CIPHERTEXT, VOWELS_6, max_p=20),
    }
    print(f"      Part A done ({time.perf_counter() - t_a:.2f}s)")

    # 3. Part B on K4
    print("[3/5] Running Part B (2x13 coordinate masking) on K4...")
    t_b = time.perf_counter()
    part_b = {
        "B1_shift_rev": part_b1_2x13_shift_rev(K4_CIPHERTEXT, alphabets=ALPHABETS),
        "B2_periodic": part_b2_2x13_periodic(K4_CIPHERTEXT, max_pr=12, max_pc=12, alphabets=ALPHABETS),
        "B3_block_ops": part_b3_2x13_block_ops(K4_CIPHERTEXT, alphabets=ALPHABETS),
        # Also record STD+KRYPTOS-only scores for direct apples-to-apples comparison with 200-trial null
        "B1_shift_rev_std_kryptos": part_b1_2x13_shift_rev(K4_CIPHERTEXT, alphabets=ALPHABETS[:2])["best_matches"],
        "B2_periodic_std_kryptos": part_b2_2x13_periodic(K4_CIPHERTEXT, max_pr=12, max_pc=12, alphabets=ALPHABETS[:2])["best_joint_matches"],
        "B3_block_ops_std_kryptos": part_b3_2x13_block_ops(K4_CIPHERTEXT, alphabets=ALPHABETS[:2])["best_matches"],
    }
    print(f"      Part B done ({time.perf_counter() - t_b:.2f}s)")

    # 4. Part C on K4
    print("[4/5] Running Part C (5x5 & 3x9 coordinate masking) on K4...")
    t_c = time.perf_counter()
    c1_merge_sk = part_c1_5x5(K4_CIPHERTEXT, j_mode="merge_ij", max_p=10, alphabets=ALPHABETS[:2])
    c2_sk = part_c2_3x9(K4_CIPHERTEXT, max_p=10, alphabets=ALPHABETS[:2])
    part_c = {
        "C1_5x5_merge_ij": part_c1_5x5(K4_CIPHERTEXT, j_mode="merge_ij", max_p=10, alphabets=ALPHABETS),
        "C1_5x5_keep_j_fixed": part_c1_5x5(K4_CIPHERTEXT, j_mode="keep_j_fixed", max_p=10, alphabets=ALPHABETS),
        "C2_3x9": part_c2_3x9(K4_CIPHERTEXT, max_p=10, alphabets=ALPHABETS),
        "C1_5x5_shift_std_kryptos": c1_merge_sk["shift_rev"]["best_matches"],
        "C1_5x5_per_std_kryptos": c1_merge_sk["periodic_mod5"]["best_joint_matches"],
        "C2_3x9_shift_std_kryptos": c2_sk["shift_rev"]["best_matches"],
        "C2_3x9_per_std_kryptos": c2_sk["periodic_mod3_mod9"]["best_joint_matches"],
    }
    print(f"      Part C done ({time.perf_counter() - t_c:.2f}s)")

    # 5. 200-trial Shuffled K4 Negative Control
    print("[5/5] Running 200-trial shuffled K4 negative controls...")
    t_neg = time.perf_counter()
    neg_controls = run_shuffled_controls(n_trials=200, seed=20261206)
    print(f"      Negative controls done ({time.perf_counter() - t_neg:.2f}s)")

    total_sec = round(time.perf_counter() - t0, 2)
    out = {
        "experiment": "exp4_masking_coords",
        "elapsed_seconds": total_sec,
        "num_alphabets": len(ALPHABETS),
        "alphabet_names": [name for name, _ in ALPHABETS],
        "synthetic_positive_tests": syn_results,
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
        "shuffled_negative_controls_200": neg_controls,
    }

    out_path = Path(__file__).resolve().parent / "exp4_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results to {out_path} (total elapsed: {total_sec}s)")

    # Print concise summary
    print("\n--- SUMMARY ---")
    print("A.1 Closed V/C (AEIOU):", part_a["A1_closed_vc_AEIOU"])
    print("A.1 Closed V/C (AEIOUY):", part_a["A1_closed_vc_AEIOUY"])
    print("A.2.1 CT-stream (AEIOU) C-stream exact hits:", len(part_a["A2_1_ct_stream_sep_AEIOU"]["c_stream"]["exact_hits"]),
          "best:", part_a["A2_1_ct_stream_sep_AEIOU"]["c_stream"]["best_matches"])
    print("A.2.2 CT-first 2-block (AEIOU) exact hits:", len(part_a["A2_2_ct_first_2block_AEIOU"]["exact_hits"]),
          "best:", part_a["A2_2_ct_first_2block_AEIOU"]["best_matches"])
    print("A.2.2 PT-first 2-block (AEIOU) crib_only_hits:", part_a["A2_2_pt_first_2block_AEIOU"]["crib_only_hits"],
          "structural_hits:", part_a["A2_2_pt_first_2block_AEIOU"]["structural_hits_count"])
    print("A.2.2 PT-first 2-block (AEIOUY) crib_only_hits:", part_a["A2_2_pt_first_2block_AEIOUY"]["crib_only_hits"],
          "structural_hits:", part_a["A2_2_pt_first_2block_AEIOUY"]["structural_hits_count"])
    print("B.1 2x13 shift/rev exact hits:", len(part_b["B1_shift_rev"]["exact_hits"]),
          "best (32a):", part_b["B1_shift_rev"]["best_matches"],
          "best (2a):", part_b["B1_shift_rev_std_kryptos"],
          "null(2a):", neg_controls["B1_2x13_shift_rev"])
    print("B.2 2x13 periodic exact hits:", len(part_b["B2_periodic"]["exact_hits"]),
          "best_joint (32a):", part_b["B2_periodic"]["best_joint_matches"],
          "best_joint (2a):", part_b["B2_periodic_std_kryptos"],
          "null(2a):", neg_controls["B2_2x13_periodic"])
    print("B.3 2x13 block ops exact hits:", len(part_b["B3_block_ops"]["exact_hits"]),
          "best (32a):", part_b["B3_block_ops"]["best_matches"],
          "best (2a):", part_b["B3_block_ops_std_kryptos"],
          "null(2a):", neg_controls["B3_2x13_block_ops"])
    print("C.1 5x5 merge_ij shift exact:", len(part_c["C1_5x5_merge_ij"]["shift_rev"]["exact_hits"]),
          "best(32a):", part_c["C1_5x5_merge_ij"]["shift_rev"]["best_matches"],
          "best(2a):", part_c["C1_5x5_shift_std_kryptos"],
          "null(2a):", neg_controls["C1_5x5_shift_rev"])
    print("C.1 5x5 merge_ij periodic exact:", len(part_c["C1_5x5_merge_ij"]["periodic_mod5"]["exact_hits"]),
          "best(32a):", part_c["C1_5x5_merge_ij"]["periodic_mod5"]["best_joint_matches"],
          "best(2a):", part_c["C1_5x5_per_std_kryptos"],
          "null(2a):", neg_controls["C1_5x5_periodic"])
    print("C.1 5x5 keep_j_fixed shift exact:", len(part_c["C1_5x5_keep_j_fixed"]["shift_rev"]["exact_hits"]),
          "periodic exact:", len(part_c["C1_5x5_keep_j_fixed"]["periodic_mod5"]["exact_hits"]))
    print("C.2 3x9 shift exact:", len(part_c["C2_3x9"]["shift_rev"]["exact_hits"]),
          "best(32a):", part_c["C2_3x9"]["shift_rev"]["best_matches"],
          "best(2a):", part_c["C2_3x9_shift_std_kryptos"],
          "null(2a):", neg_controls["C2_3x9_shift_rev"])
    print("C.2 3x9 periodic exact:", len(part_c["C2_3x9"]["periodic_mod3_mod9"]["exact_hits"]),
          "best(32a):", part_c["C2_3x9"]["periodic_mod3_mod9"]["best_joint_matches"],
          "best(2a):", part_c["C2_3x9_per_std_kryptos"],
          "null(2a):", neg_controls["C2_3x9_periodic"])


if __name__ == "__main__":
    main()
