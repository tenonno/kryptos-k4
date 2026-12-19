"""Experiment H80: Stencil / Typography-Topology Trigger Cipher for Kryptos K4.

Pure cryptanalysis experiment testing sculptor-inspired letter-shape sets
(cut-copper stencil enclosed loops, straight-only, curved, symmetric, KRYPTOS)
as key-stepping, running-state shift, mode-flip, and binary-mask triggers.

Tested on BOTH ciphertext-driven (CT) and plaintext-driven (PT) triggers,
across STD and KRYPTOS alphabets and Vigenere / Beaufort / Variant Beaufort modes.
"""

from __future__ import annotations

import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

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
from k4.stats import index_of_coincidence  # noqa: E402

N = len(K4_CIPHERTEXT)
assert N == 97

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vigenere", "beaufort", "variant")

# Sculptor-inspired letter-shape sets
SHAPE_SETS: dict[str, set[str]] = {
    "STENCIL_LOOPS": set("ABDOPQR"),           # 7 letters requiring bridges in cut copper
    "STRAIGHT_ONLY": set("AEFHIKLMNTVWXYZ"),   # 15 straight-line letters
    "CURVED_ANY": set("BCDGJOPQRSU"),          # 11 curved letters
    "VERT_SYMMETRIC": set("AHIMOTUVWXY"),      # 11 vertically symmetric letters
    "HORIZ_SYMMETRIC": set("BCDEHIKOX"),       # 9 horizontally symmetric letters
    "KRYPTOS_SET": set("KRYPTOS"),             # 7 letters
}

CRIB_POSITIONS = sorted(CRIB_CHARS.keys())     # 24 positions: 21..33, 63..73
CRIB_POS_ARR = np.array(CRIB_POSITIONS, dtype=np.int32)
BLOCK1_POS = list(range(21, 34))               # 13 positions: EASTNORTHEAST
BLOCK2_POS = list(range(63, 74))               # 11 positions: BERLINCLOCK
BLOCK1_PT = [CRIB_CHARS[i] for i in BLOCK1_POS]
BLOCK2_PT = [CRIB_CHARS[i] for i in BLOCK2_POS]
ALL_CRIB_PT = BLOCK1_PT + BLOCK2_PT

# Precomputed index maps
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}


def text_to_arr(text: str, alpha_name: str) -> np.ndarray:
    idx = ALPHA_IDX[alpha_name]
    return np.array([idx[ch] for ch in text], dtype=np.int32)


def arr_to_text(arr: np.ndarray | list[int], alpha_name: str) -> str:
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v) % 26] for v in arr)


def enc_char(p: int, k: int, mode: str) -> int:
    if mode == "vigenere":
        return (p + k) % 26
    if mode == "beaufort":
        return (k - p) % 26
    if mode == "variant":
        return (p - k) % 26
    raise ValueError(mode)


def dec_char(c: int, k: int, mode: str) -> int:
    if mode == "vigenere":
        return (c - k) % 26
    if mode == "beaufort":
        return (k - c) % 26
    if mode == "variant":
        return (c + k) % 26
    raise ValueError(mode)


def req_key_vec(c_arr: np.ndarray, p_arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vigenere":
        return (c_arr - p_arr) % 26
    if mode == "beaufort":
        return (c_arr + p_arr) % 26
    if mode == "variant":
        return (p_arr - c_arr) % 26
    raise ValueError(mode)


def dec_vec(c_arr: np.ndarray, k_arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vigenere":
        return (c_arr - k_arr) % 26
    if mode == "beaufort":
        return (k_arr - c_arr) % 26
    if mode == "variant":
        return (c_arr + k_arr) % 26
    raise ValueError(mode)


def optimal_periodic_key_from_slots(
    slots: np.ndarray,
    req_k: np.ndarray,
    period: int,
) -> tuple[int, list[int], int]:
    """Given slot[0..23] in 0..period-1 and req_k[0..23] in 0..25,
    return (max_matches, optimal_key[0..period-1], active_slots).
    """
    best_total = 0
    active_slots = 0
    key = [0] * period
    for r in range(period):
        mask = slots == r
        if not np.any(mask):
            continue
        active_slots += 1
        vals = req_k[mask]
        if vals.size == 1:
            key[r] = int(vals[0])
            best_total += 1
        else:
            counts = np.bincount(vals, minlength=26)
            best_v = int(np.argmax(counts))
            key[r] = best_v
            best_total += int(counts[best_v])
    return best_total, key, active_slots


def optimal_periodic_score_fast(
    slots_list: list[int],
    req_k_list: list[int],
    period: int,
) -> tuple[int, int]:
    """Fast pure-Python scorer returning (matches, active_slots) for 24 crib positions."""
    buckets: list[list[int]] = [[] for _ in range(period)]
    for s, k in zip(slots_list, req_k_list):
        buckets[s].append(k)
    total = 0
    active = 0
    for b in buckets:
        n = len(b)
        if n == 0:
            continue
        active += 1
        if n == 1:
            total += 1
        elif n == 2:
            total += 2 if b[0] == b[1] else 1
        else:
            # Small bucket (<= 24 items)
            freq: dict[int, int] = {}
            mx = 0
            for v in b:
                nv = freq.get(v, 0) + 1
                freq[v] = nv
                if nv > mx:
                    mx = nv
            total += mx
    return total, active


@dataclass
class Hit:
    part: str
    crib_score: int
    excess_score: int
    ioc: float
    full_crib_score: int
    desc: str
    plaintext_preview: str = ""


# ---------------------------------------------------------------------------
# Precompute K4 arrays and required key streams at crib positions
# ---------------------------------------------------------------------------

CT_ARR: dict[str, np.ndarray] = {
    name: text_to_arr(K4_CIPHERTEXT, name) for name in ALPHABETS
}
CRIB_PT_ARR: dict[str, np.ndarray] = {
    name: text_to_arr("".join(ALL_CRIB_PT), name) for name in ALPHABETS
}
CRIB_CT_ARR: dict[str, np.ndarray] = {
    name: CT_ARR[name][CRIB_POS_ARR] for name in ALPHABETS
}
REQ_K: dict[tuple[str, str], np.ndarray] = {
    (a, m): req_key_vec(CRIB_CT_ARR[a], CRIB_PT_ARR[a], m)
    for a in ALPHABETS
    for m in MODES
}
REQ_K_LIST: dict[tuple[str, str], list[int]] = {
    k: v.tolist() for k, v in REQ_K.items()
}


# ---------------------------------------------------------------------------
# Part A: Key-Advance / Key-Pause / Double-Step / Reverse-Step Trigger
# ---------------------------------------------------------------------------

STEP_RULES: list[tuple[str, int, int]] = [
    ("advance_on_hit", 1, 0),
    ("pause_on_hit", 0, 1),
    ("double_on_hit", 2, 1),
    ("double_on_miss", 1, 2),
    ("reverse_on_hit", -1, 1),
]


def part_a_encrypt(
    plaintext: str,
    key: list[int],
    shape_set: set[str],
    step_hit: int,
    step_miss: int,
    alpha_name: str,
    mode: str,
    driver: str,  # "CT" or "PT"
    timing: str = "post",  # "post" or "pre"
    s0: int = 0,
) -> str:
    p_len = len(key)
    p_arr = text_to_arr(plaintext, alpha_name)
    alpha = ALPHABETS[alpha_name]
    idx = s0 % p_len
    out: list[str] = []
    for i, p_val in enumerate(p_arr):
        p_ch = plaintext[i]
        if driver == "PT" and timing == "pre":
            idx = (idx + (step_hit if p_ch in shape_set else step_miss)) % p_len
        if driver == "CT" and timing == "pre":
            # For CT-pre encryption, find c such that using updated idx gives c.
            # Note: CT-pre is well-defined for decryption; for encryption, check c_ch in shape_set.
            c_hit = alpha[enc_char(int(p_val), key[(idx + step_hit) % p_len], mode)]
            c_miss = alpha[enc_char(int(p_val), key[(idx + step_miss) % p_len], mode)]
            if c_hit in shape_set:
                c_ch = c_hit
                idx = (idx + step_hit) % p_len
            else:
                c_ch = c_miss
                idx = (idx + step_miss) % p_len
            out.append(c_ch)
            continue
        c_val = enc_char(int(p_val), key[idx], mode)
        c_ch = alpha[c_val]
        out.append(c_ch)
        if timing == "post":
            trig = (c_ch in shape_set) if driver == "CT" else (p_ch in shape_set)
            idx = (idx + (step_hit if trig else step_miss)) % p_len
    return "".join(out)


def part_a_decrypt(
    ciphertext: str,
    key: list[int],
    shape_set: set[str],
    step_hit: int,
    step_miss: int,
    alpha_name: str,
    mode: str,
    driver: str,
    timing: str = "post",
    s0: int = 0,
) -> str:
    p_len = len(key)
    c_arr = text_to_arr(ciphertext, alpha_name)
    alpha = ALPHABETS[alpha_name]
    idx = s0 % p_len
    out: list[str] = []
    for i, c_val in enumerate(c_arr):
        c_ch = ciphertext[i]
        if driver == "CT" and timing == "pre":
            idx = (idx + (step_hit if c_ch in shape_set else step_miss)) % p_len
        p_val = dec_char(int(c_val), key[idx], mode)
        p_ch = alpha[p_val]
        out.append(p_ch)
        if timing == "post":
            trig = (c_ch in shape_set) if driver == "CT" else (p_ch in shape_set)
            idx = (idx + (step_hit if trig else step_miss)) % p_len
    return "".join(out)


def run_part_a(
    ct: str = K4_CIPHERTEXT,
    req_k_map: dict[tuple[str, str], np.ndarray] = REQ_K,
    req_k_list_map: dict[tuple[str, str], list[int]] = REQ_K_LIST,
) -> tuple[int, list[Hit]]:
    tested = 0
    top_hits: list[Hit] = []
    ct_arr_map = {a: text_to_arr(ct, a) for a in ALPHABETS}
    best_sc_seen = -1
    best_ex_seen = -1

    def record(hit: Hit) -> None:
        top_hits.append(hit)
        top_hits.sort(key=lambda h: (h.crib_score, h.excess_score, h.ioc), reverse=True)
        if len(top_hits) > 10:
            del top_hits[10:]

    for set_name, shape_set in SHAPE_SETS.items():
        ct_trig = [ch in shape_set for ch in ct]
        b1_trig = [ch in shape_set for ch in BLOCK1_PT]
        b2_trig = [ch in shape_set for ch in BLOCK2_PT]

        for rule_name, sh, sm in STEP_RULES:
            # --- CT-driven (post & pre) ---
            for timing in ("post", "pre"):
                # Precompute cumulative step sums for CT
                cum = [0] * len(ct)
                acc = 0
                for i in range(len(ct)):
                    step = sh if ct_trig[i] else sm
                    if timing == "pre":
                        acc += step
                        cum[i] = acc
                    else:
                        cum[i] = acc
                        acc += step
                cum_crib = [cum[pos] for pos in CRIB_POSITIONS]

                for p in range(1, 15):
                    slots_crib = [v % p for v in cum_crib]
                    slots_crib_arr = np.array(slots_crib, dtype=np.int32)
                    slots_full = np.array([v % p for v in cum], dtype=np.int32)
                    for a in ALPHABETS:
                        for m in MODES:
                            tested += 1
                            score, active = optimal_periodic_score_fast(
                                slots_crib, req_k_list_map[(a, m)], p
                            )
                            excess = score - active
                            if score >= best_sc_seen or excess > best_ex_seen:
                                if score > best_sc_seen:
                                    best_sc_seen = score
                                if excess > best_ex_seen:
                                    best_ex_seen = excess
                                score2, key, active2 = optimal_periodic_key_from_slots(
                                    slots_crib_arr, req_k_map[(a, m)], p
                                )
                                key_arr = np.array(key, dtype=np.int32)[slots_full]
                                pt = arr_to_text(dec_vec(ct_arr_map[a], key_arr, m), a)
                                ioc = index_of_coincidence(pt)
                                full_sc, _ = check_cribs(pt)
                                record(Hit(
                                    part="A",
                                    crib_score=score2,
                                    excess_score=score2 - active2,
                                    ioc=ioc,
                                    full_crib_score=full_sc,
                                    desc=f"CT/{timing} {set_name} {rule_name} p={p} {a}/{m}",
                                    plaintext_preview=pt[:45],
                                ))

            # --- PT-driven (post & pre) ---
            for timing in ("post", "pre"):
                cum1 = [0] * len(BLOCK1_PT)
                acc = 0
                for i, t in enumerate(b1_trig):
                    step = sh if t else sm
                    if timing == "pre":
                        acc += step
                        cum1[i] = acc
                    else:
                        cum1[i] = acc
                        acc += step

                cum2 = [0] * len(BLOCK2_PT)
                acc = 0
                for i, t in enumerate(b2_trig):
                    step = sh if t else sm
                    if timing == "pre":
                        acc += step
                        cum2[i] = acc
                    else:
                        cum2[i] = acc
                        acc += step

                for p in range(1, 15):
                    s1_slots = [v % p for v in cum1]
                    for s2 in range(p):
                        slots_crib = s1_slots + [(s2 + v) % p for v in cum2]
                        for a in ALPHABETS:
                            for m in MODES:
                                tested += 1
                                score, active = optimal_periodic_score_fast(
                                    slots_crib, req_k_list_map[(a, m)], p
                                )
                                excess = score - active
                                if score >= best_sc_seen or excess > best_ex_seen:
                                    if score > best_sc_seen:
                                        best_sc_seen = score
                                    if excess > best_ex_seen:
                                        best_ex_seen = excess
                                    slots_arr = np.array(slots_crib, dtype=np.int32)
                                    score2, key, active2 = optimal_periodic_key_from_slots(
                                        slots_arr, req_k_map[(a, m)], p
                                    )
                                    best_pt = ""
                                    best_ioc = 0.0
                                    best_full = 0
                                    if timing == "post":
                                        for init_s in range(p):
                                            cand = part_a_decrypt(
                                                ct, key, shape_set, sh, sm,
                                                a, m, "PT", "post", init_s,
                                            )
                                            fsc, _ = check_cribs(cand)
                                            cioc = index_of_coincidence(cand)
                                            if (fsc, cioc) > (best_full, best_ioc):
                                                best_full = fsc
                                                best_ioc = cioc
                                                best_pt = cand
                                    record(Hit(
                                        part="A",
                                        crib_score=score2,
                                        excess_score=score2 - active2,
                                        ioc=best_ioc,
                                        full_crib_score=best_full,
                                        desc=f"PT/{timing} {set_name} {rule_name} p={p} s2={s2} {a}/{m}",
                                        plaintext_preview=best_pt[:45],
                                    ))

    return tested, top_hits


# ---------------------------------------------------------------------------
# Part B: Running-State Shift Trigger (ALL a, b, S0 in 0..25)
# ---------------------------------------------------------------------------

AB_A = np.repeat(np.arange(26, dtype=np.int32), 26)  # shape (676,)
AB_B = np.tile(np.arange(26, dtype=np.int32), 26)    # shape (676,)
AB_GCD = np.array([math.gcd(abs(int(a) - int(b)), 26) if a != b else 26 for a, b in zip(AB_A, AB_B)], dtype=np.int32)


def part_b_encrypt(
    plaintext: str,
    shape_set: set[str],
    step_a: int,
    step_b: int,
    s0: int,
    alpha_name: str,
    mode: str,
    driver: str,
    timing: str = "post",
) -> str:
    p_arr = text_to_arr(plaintext, alpha_name)
    alpha = ALPHABETS[alpha_name]
    state = s0 % 26
    out: list[str] = []
    for i, p_val in enumerate(p_arr):
        p_ch = plaintext[i]
        if driver == "CT" and timing == "pre":
            c_hit = alpha[enc_char(int(p_val), (state + step_a) % 26, mode)]
            c_miss = alpha[enc_char(int(p_val), (state + step_b) % 26, mode)]
            if c_hit in shape_set:
                out.append(c_hit)
                state = (state + step_a) % 26
            else:
                out.append(c_miss)
                state = (state + step_b) % 26
            continue
        c_val = enc_char(int(p_val), state, mode)
        c_ch = alpha[c_val]
        out.append(c_ch)
        trig = (c_ch in shape_set) if driver == "CT" else (p_ch in shape_set)
        state = (state + (step_a if trig else step_b)) % 26
    return "".join(out)


def part_b_decrypt(
    ciphertext: str,
    shape_set: set[str],
    step_a: int,
    step_b: int,
    s0: int,
    alpha_name: str,
    mode: str,
    driver: str,
    timing: str = "post",
) -> str:
    c_arr = text_to_arr(ciphertext, alpha_name)
    alpha = ALPHABETS[alpha_name]
    state = s0 % 26
    out: list[str] = []
    for i, c_val in enumerate(c_arr):
        c_ch = ciphertext[i]
        if driver == "CT" and timing == "pre":
            state = (state + (step_a if c_ch in shape_set else step_b)) % 26
        p_val = dec_char(int(c_val), state, mode)
        p_ch = alpha[p_val]
        out.append(p_ch)
        if timing == "post":
            trig = (c_ch in shape_set) if driver == "CT" else (p_ch in shape_set)
            state = (state + (step_a if trig else step_b)) % 26
    return "".join(out)


def run_part_b(
    ct: str = K4_CIPHERTEXT,
    req_k_map: dict[tuple[str, str], np.ndarray] = REQ_K,
) -> tuple[int, list[Hit]]:
    tested = 0
    top_hits: list[Hit] = []
    ct_arr_map = {a: text_to_arr(ct, a) for a in ALPHABETS}
    val_grid = np.arange(26, dtype=np.int32)[None, None, :]  # (1, 1, 26)

    def record(hit: Hit) -> None:
        top_hits.append(hit)
        top_hits.sort(key=lambda h: (h.crib_score, h.full_crib_score, h.ioc), reverse=True)
        if len(top_hits) > 10:
            del top_hits[10:]

    for set_name, shape_set in SHAPE_SETS.items():
        ct_trig = np.array([1 if ch in shape_set else 0 for ch in ct], dtype=np.int32)
        b1_trig = np.array([1 if ch in shape_set else 0 for ch in BLOCK1_PT], dtype=np.int32)
        b2_trig = np.array([1 if ch in shape_set else 0 for ch in BLOCK2_PT], dtype=np.int32)

        # --- CT-driven (post & pre), ALL (a, b, S0) in 0..25 ---
        for timing in ("post", "pre"):
            if timing == "post":
                hits_all = np.concatenate(([0], np.cumsum(ct_trig[:-1])))
                miss_all = np.arange(len(ct), dtype=np.int32) - hits_all
            else:
                hits_all = np.cumsum(ct_trig)
                miss_all = np.arange(1, len(ct) + 1, dtype=np.int32) - hits_all

            h_crib = hits_all[CRIB_POS_ARR]  # (24,)
            m_crib = miss_all[CRIB_POS_ARR]  # (24,)
            # offset[ab, pos] = (a * h + b * m) % 26 -> shape (676, 24)
            offset = (AB_A[:, None] * h_crib[None, :] + AB_B[:, None] * m_crib[None, :]) % 26

            for a_name in ALPHABETS:
                for mode in MODES:
                    tested += 676 * 26  # exact count of (a, b, S0) triples
                    rk = req_k_map[(a_name, mode)]  # (24,)
                    # s0_needed[ab, pos] = (rk[pos] - offset[ab, pos]) % 26
                    s0_needed = (rk[None, :] - offset) % 26
                    # Count occurrences of each S0 in 0..25 per (a, b): shape (676, 26)
                    counts = (s0_needed[:, :, None] == val_grid).sum(axis=1)
                    best_s0_per_ab = np.argmax(counts, axis=1)
                    best_sc_per_ab = counts[np.arange(676), best_s0_per_ab]
                    best_ab = int(np.argmax(best_sc_per_ab))
                    best_sc = int(best_sc_per_ab[best_ab])
                    best_s0 = int(best_s0_per_ab[best_ab])
                    sa, sb = int(AB_A[best_ab]), int(AB_B[best_ab])

                    if best_sc >= 5 or len(top_hits) < 5:
                        k_full = (best_s0 + sa * hits_all + sb * miss_all) % 26
                        pt = arr_to_text(dec_vec(ct_arr_map[a_name], k_full, mode), a_name)
                        ioc = index_of_coincidence(pt)
                        fsc, _ = check_cribs(pt)
                        record(Hit(
                            part="B",
                            crib_score=best_sc,
                            excess_score=best_sc - 1,
                            ioc=ioc,
                            full_crib_score=fsc,
                            desc=f"CT/{timing} {set_name} a={sa} b={sb} S0={best_s0} {a_name}/{mode}",
                            plaintext_preview=pt[:45],
                        ))

        # --- PT-driven (post), ALL (a, b) with exact reachability over (S_21, S_63) ---
        h1 = np.concatenate(([0], np.cumsum(b1_trig[:-1])))
        m1 = np.arange(len(BLOCK1_PT), dtype=np.int32) - h1
        h2 = np.concatenate(([0], np.cumsum(b2_trig[:-1])))
        m2 = np.arange(len(BLOCK2_PT), dtype=np.int32) - h2

        h_b1_total = int(b1_trig.sum())  # triggers in 21..33
        # Between pos 21 and pos 63: 42 steps total, 13 in Block 1, 29 unknown in 34..62
        # S_63 - S_21 == a*h_b1_total + b*(42 - h_b1_total) + h_unk*(a - b) (mod 26)
        base_shift = (AB_A * h_b1_total + AB_B * (42 - h_b1_total)) % 26  # (676,)

        off1 = (AB_A[:, None] * h1[None, :] + AB_B[:, None] * m1[None, :]) % 26  # (676, 13)
        off2 = (AB_A[:, None] * h2[None, :] + AB_B[:, None] * m2[None, :]) % 26  # (676, 11)

        for a_name in ALPHABETS:
            for mode in MODES:
                rk = req_k_map[(a_name, mode)]
                rk1, rk2 = rk[:13], rk[13:]

                s1_need = (rk1[None, :] - off1) % 26  # (676, 13)
                s2_need = (rk2[None, :] - off2) % 26  # (676, 11)
                c1 = (s1_need[:, :, None] == val_grid).sum(axis=1)  # (676, 26)
                c2 = (s2_need[:, :, None] == val_grid).sum(axis=1)  # (676, 26)

                # Evaluate exact reachable (s1, s2) pairs for all 676 (a, b)
                # Count total reachable (a, b, s1, s2) tested
                best_overall_sc = -1
                best_tuple = (0, 0, 0, 0)
                for ab in range(676):
                    g = int(AB_GCD[ab])
                    tested += 26 * (26 // g)
                    bs = int(base_shift[ab])
                    row1 = c1[ab]
                    row2 = c2[ab]
                    if g == 1:
                        s1 = int(np.argmax(row1))
                        s2 = int(np.argmax(row2))
                        sc = int(row1[s1]) + int(row2[s2])
                    elif g == 26:
                        # s2 == (s1 + bs) % 26
                        idx2 = (np.arange(26) + bs) % 26
                        tot = row1 + row2[idx2]
                        s1 = int(np.argmax(tot))
                        s2 = int((s1 + bs) % 26)
                        sc = int(tot[s1])
                    else:
                        # Group by residue mod g: (s2 - s1 - bs) % g == 0
                        best_ab_sc = -1
                        s1, s2 = 0, 0
                        for r in range(g):
                            idx1 = np.arange(r, 26, g)
                            idx2 = np.arange((r + bs) % g, 26, g)
                            i1 = idx1[int(np.argmax(row1[idx1]))]
                            i2 = idx2[int(np.argmax(row2[idx2]))]
                            val = int(row1[i1]) + int(row2[i2])
                            if val > best_ab_sc:
                                best_ab_sc = val
                                s1, s2 = int(i1), int(i2)
                        sc = best_ab_sc

                    if sc > best_overall_sc:
                        best_overall_sc = sc
                        best_tuple = (ab, s1, s2, sc)

                ab, s1, s2, best_sc = best_tuple
                sa, sb = int(AB_A[ab]), int(AB_B[ab])
                if best_sc >= 7 or len(top_hits) < 5:
                    # Verify via full causal decryption across all S0 in 0..25
                    best_pt = ""
                    best_ioc = 0.0
                    best_full = 0
                    best_s0 = 0
                    for s0 in range(26):
                        cand = part_b_decrypt(ct, shape_set, sa, sb, s0, a_name, mode, "PT", "post")
                        fsc, _ = check_cribs(cand)
                        cioc = index_of_coincidence(cand)
                        if (fsc, cioc) > (best_full, best_ioc):
                            best_full = fsc
                            best_ioc = cioc
                            best_pt = cand
                            best_s0 = s0
                    record(Hit(
                        part="B",
                        crib_score=best_sc,
                        excess_score=best_sc - 2,
                        ioc=best_ioc,
                        full_crib_score=best_full,
                        desc=f"PT/post {set_name} a={sa} b={sb} (s1={s1},s2={s2},bestS0={best_s0}) {a_name}/{mode}",
                        plaintext_preview=best_pt[:45],
                    ))

    return tested, top_hits


# ---------------------------------------------------------------------------
# Part C: Mode-Flip Trigger (Vig<->Beau, +K<->-K, STD<->KRYPTOS; p = 1..14)
# ---------------------------------------------------------------------------

def part_c_encrypt(
    plaintext: str,
    key: list[int],
    shape_set: set[str],
    flip_type: str,  # "vig_beau", "plus_minus", "std_kryptos_idx", "std_kryptos_ltr"
    base_alpha: str,
    base_mode: str,
    driver: str,
    timing: str = "post",  # "post", "pre", "direct"
    m0: int = 0,
) -> str:
    p_len = len(key)
    state = m0 & 1
    out: list[str] = []
    for i, p_ch in enumerate(plaintext):
        if driver == "PT" and timing == "direct":
            cur_m = 1 if p_ch in shape_set else 0
        elif driver == "PT" and timing == "pre":
            state ^= (1 if p_ch in shape_set else 0)
            cur_m = state
        else:
            cur_m = state

        k_val = key[i % p_len]
        if flip_type == "vig_beau":
            mode = "vigenere" if cur_m == 0 else "beaufort"
            alpha = base_alpha
        elif flip_type == "plus_minus":
            mode = "vigenere" if cur_m == 0 else "variant"
            alpha = base_alpha
        elif flip_type == "std_kryptos_idx":
            mode = base_mode
            alpha = "STD" if cur_m == 0 else "KRYPTOS"
        elif flip_type == "std_kryptos_ltr":
            mode = base_mode
            alpha = "STD" if cur_m == 0 else "KRYPTOS"
            k_ch = STD_ALPHABET[k_val]
            k_val = ALPHA_IDX[alpha][k_ch]
        else:
            raise ValueError(flip_type)

        p_val = ALPHA_IDX[alpha][p_ch]
        c_val = enc_char(p_val, k_val, mode)
        c_ch = ALPHABETS[alpha][c_val]
        out.append(c_ch)

        if timing == "post":
            trig = 1 if ((c_ch if driver == "CT" else p_ch) in shape_set) else 0
            state ^= trig
    return "".join(out)


def part_c_decrypt(
    ciphertext: str,
    key: list[int],
    shape_set: set[str],
    flip_type: str,
    base_alpha: str,
    base_mode: str,
    driver: str,
    timing: str = "post",
    m0: int = 0,
) -> str:
    p_len = len(key)
    state = m0 & 1
    out: list[str] = []
    for i, c_ch in enumerate(ciphertext):
        if driver == "CT" and timing == "direct":
            cur_m = 1 if c_ch in shape_set else 0
        elif driver == "CT" and timing == "pre":
            state ^= (1 if c_ch in shape_set else 0)
            cur_m = state
        else:
            cur_m = state

        k_val = key[i % p_len]
        if flip_type == "vig_beau":
            mode = "vigenere" if cur_m == 0 else "beaufort"
            alpha = base_alpha
        elif flip_type == "plus_minus":
            mode = "vigenere" if cur_m == 0 else "variant"
            alpha = base_alpha
        elif flip_type == "std_kryptos_idx":
            mode = base_mode
            alpha = "STD" if cur_m == 0 else "KRYPTOS"
        elif flip_type == "std_kryptos_ltr":
            mode = base_mode
            alpha = "STD" if cur_m == 0 else "KRYPTOS"
            k_ch = STD_ALPHABET[k_val]
            k_val = ALPHA_IDX[alpha][k_ch]
        else:
            raise ValueError(flip_type)

        c_val = ALPHA_IDX[alpha][c_ch]
        p_val = dec_char(c_val, k_val, mode)
        p_ch = ALPHABETS[alpha][p_val]
        out.append(p_ch)

        if timing == "post":
            trig = 1 if ((c_ch if driver == "CT" else p_ch) in shape_set) else 0
            state ^= trig
    return "".join(out)


def run_part_c(
    ct: str = K4_CIPHERTEXT,
    req_k_map: dict[tuple[str, str], np.ndarray] = REQ_K,
) -> tuple[int, list[Hit]]:
    tested = 0
    top_hits: list[Hit] = []
    best_sc_seen = -1
    best_ex_seen = -1

    def record(hit: Hit) -> None:
        top_hits.append(hit)
        top_hits.sort(key=lambda h: (h.crib_score, h.excess_score, h.ioc), reverse=True)
        if len(top_hits) > 10:
            del top_hits[10:]

    # Build flip-pair (rk0, rk1) tables:
    # For each flip config, rk0[pos] is required key when state==0, rk1[pos] when state==1.
    # For std_kryptos_ltr, convert key index to STD_ALPHABET index (letter identity).
    kry_to_std = np.array([ALPHA_IDX["STD"][ch] for ch in KRYPTOS_ALPHABET], dtype=np.int32)

    flip_configs: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    for a in ALPHABETS:
        flip_configs.append(("vig_beau", a, "vig/beau", req_k_map[(a, "vigenere")], req_k_map[(a, "beaufort")]))
        flip_configs.append(("plus_minus", a, "vig/var", req_k_map[(a, "vigenere")], req_k_map[(a, "variant")]))
    for m in MODES:
        flip_configs.append(("std_kryptos_idx", "STD/KRY", m, req_k_map[("STD", m)], req_k_map[("KRYPTOS", m)]))
        flip_configs.append((
            "std_kryptos_ltr",
            "STD/KRY",
            m,
            req_k_map[("STD", m)],
            kry_to_std[req_k_map[("KRYPTOS", m)]],
        ))

    period_slots = {p: [pos % p for pos in CRIB_POSITIONS] for p in range(1, 15)}
    period_slots_arr = {p: np.array(period_slots[p], dtype=np.int32) for p in range(1, 15)}

    for set_name, shape_set in SHAPE_SETS.items():
        ct_trig = [1 if ch in shape_set else 0 for ch in ct]
        b1_trig = [1 if ch in shape_set else 0 for ch in BLOCK1_PT]
        b2_trig = [1 if ch in shape_set else 0 for ch in BLOCK2_PT]

        # Build state sequences at the 24 crib positions:
        # List of (driver, timing, label, m_crib_arr, m0_or_none)
        state_variants: list[tuple[str, str, str, np.ndarray, int]] = []

        # CT-driven: post (m0=0,1), pre (m0=0,1), direct
        for timing in ("post", "pre"):
            for m0 in (0, 1):
                st = m0
                seq = [0] * len(ct)
                for i, t in enumerate(ct_trig):
                    if timing == "pre":
                        st ^= t
                        seq[i] = st
                    else:
                        seq[i] = st
                        st ^= t
                m_crib = np.array([seq[pos] for pos in CRIB_POSITIONS], dtype=np.int32)
                state_variants.append(("CT", timing, f"CT/{timing} m0={m0}", m_crib, m0))

        m_ct_dir = np.array([ct_trig[pos] for pos in CRIB_POSITIONS], dtype=np.int32)
        state_variants.append(("CT", "direct", "CT/direct", m_ct_dir, 0))

        # PT-driven: post (m1 in {0,1}, m2 in {0,1}), direct
        for m1 in (0, 1):
            st = m1
            s1_seq = []
            for t in b1_trig:
                s1_seq.append(st)
                st ^= t
            for m2 in (0, 1):
                st2 = m2
                s2_seq = []
                for t in b2_trig:
                    s2_seq.append(st2)
                    st2 ^= t
                m_crib = np.array(s1_seq + s2_seq, dtype=np.int32)
                state_variants.append(("PT", "post", f"PT/post m1={m1},m2={m2}", m_crib, m1))

        m_pt_dir = np.array(b1_trig + b2_trig, dtype=np.int32)
        state_variants.append(("PT", "direct", "PT/direct", m_pt_dir, 0))

        for driver, timing, lbl, m_crib, m0 in state_variants:
            for flip_type, base_alpha, base_mode, rk0, rk1 in flip_configs:
                rk_comb = np.where(m_crib == 0, rk0, rk1)
                rk_list = rk_comb.tolist()
                for p in range(1, 15):
                    tested += 1
                    score, active = optimal_periodic_score_fast(period_slots[p], rk_list, p)
                    excess = score - active
                    if score >= best_sc_seen or excess > best_ex_seen:
                        if score > best_sc_seen:
                            best_sc_seen = score
                        if excess > best_ex_seen:
                            best_ex_seen = excess
                        score2, key, active2 = optimal_periodic_key_from_slots(
                            period_slots_arr[p], rk_comb, p
                        )
                        best_pt = ""
                        best_ioc = 0.0
                        best_full = 0
                        if driver == "CT":
                            cand = part_c_decrypt(
                                ct, key, shape_set, flip_type, base_alpha, base_mode,
                                "CT", timing, m0,
                            )
                            best_full, _ = check_cribs(cand)
                            best_ioc = index_of_coincidence(cand)
                            best_pt = cand
                        elif timing == "post":
                            for init_m in (0, 1):
                                cand = part_c_decrypt(
                                    ct, key, shape_set, flip_type, base_alpha, base_mode,
                                    "PT", "post", init_m,
                                )
                                fsc, _ = check_cribs(cand)
                                cioc = index_of_coincidence(cand)
                                if (fsc, cioc) > (best_full, best_ioc):
                                    best_full = fsc
                                    best_ioc = cioc
                                    best_pt = cand
                        record(Hit(
                            part="C",
                            crib_score=score2,
                            excess_score=score2 - active2,
                            ioc=best_ioc,
                            full_crib_score=best_full,
                            desc=f"{lbl} {set_name} {flip_type}({base_alpha}/{base_mode}) p={p}",
                            plaintext_preview=best_pt[:45],
                        ))

    return tested, top_hits


# ---------------------------------------------------------------------------
# Part D: Binary Mask Shift (+a on shape, +b on non-shape, periodic p = 1..12)
# ---------------------------------------------------------------------------

def part_d_encrypt(
    plaintext: str,
    key: list[int],
    shape_set: set[str],
    shift_a: int,
    shift_b: int,
    alpha_name: str,
    mode: str,
    driver: str,
    timing: str = "prev",  # "curr" or "prev"
    init_trig: int = 0,
) -> str:
    p_len = len(key)
    p_arr = text_to_arr(plaintext, alpha_name)
    alpha = ALPHABETS[alpha_name]
    prev_trig = init_trig
    out: list[str] = []
    for i, p_val in enumerate(p_arr):
        p_ch = plaintext[i]
        if timing == "prev":
            mask = shift_a if prev_trig else shift_b
            k_eff = (key[i % p_len] + mask) % 26
            c_val = enc_char(int(p_val), k_eff, mode)
            c_ch = alpha[c_val]
            out.append(c_ch)
            prev_trig = 1 if ((c_ch if driver == "CT" else p_ch) in shape_set) else 0
        else:  # curr
            if driver == "PT":
                mask = shift_a if (p_ch in shape_set) else shift_b
                k_eff = (key[i % p_len] + mask) % 26
                c_val = enc_char(int(p_val), k_eff, mode)
                out.append(alpha[c_val])
            else:
                # CT-curr: choose c matching self-consistent trigger
                c_hit = alpha[enc_char(int(p_val), (key[i % p_len] + shift_a) % 26, mode)]
                c_miss = alpha[enc_char(int(p_val), (key[i % p_len] + shift_b) % 26, mode)]
                out.append(c_hit if (c_hit in shape_set) else c_miss)
    return "".join(out)


def part_d_decrypt(
    ciphertext: str,
    key: list[int],
    shape_set: set[str],
    shift_a: int,
    shift_b: int,
    alpha_name: str,
    mode: str,
    driver: str,
    timing: str = "prev",
    init_trig: int = 0,
) -> str:
    p_len = len(key)
    c_arr = text_to_arr(ciphertext, alpha_name)
    alpha = ALPHABETS[alpha_name]
    prev_trig = init_trig
    out: list[str] = []
    for i, c_val in enumerate(c_arr):
        c_ch = ciphertext[i]
        if timing == "prev":
            mask = shift_a if prev_trig else shift_b
            k_eff = (key[i % p_len] + mask) % 26
            p_val = dec_char(int(c_val), k_eff, mode)
            p_ch = alpha[p_val]
            out.append(p_ch)
            prev_trig = 1 if ((c_ch if driver == "CT" else p_ch) in shape_set) else 0
        else:
            if driver == "CT":
                mask = shift_a if (c_ch in shape_set) else shift_b
                k_eff = (key[i % p_len] + mask) % 26
                p_val = dec_char(int(c_val), k_eff, mode)
                out.append(alpha[p_val])
            else:
                # PT-curr: pick self-consistent branch
                p_hit = alpha[dec_char(int(c_val), (key[i % p_len] + shift_a) % 26, mode)]
                p_miss = alpha[dec_char(int(c_val), (key[i % p_len] + shift_b) % 26, mode)]
                out.append(p_hit if (p_hit in shape_set) else p_miss)
    return "".join(out)


def run_part_d(
    ct: str = K4_CIPHERTEXT,
    req_k_map: dict[tuple[str, str], np.ndarray] = REQ_K,
) -> tuple[int, list[Hit]]:
    tested = 0
    top_hits: list[Hit] = []
    ct_arr_map = {a: text_to_arr(ct, a) for a in ALPHABETS}
    best_sc_seen = -1
    best_ex_seen = -1

    def record(hit: Hit) -> None:
        top_hits.append(hit)
        top_hits.sort(key=lambda h: (h.crib_score, h.excess_score, h.ioc), reverse=True)
        if len(top_hits) > 10:
            del top_hits[10:]

    period_slots = {p: [pos % p for pos in CRIB_POSITIONS] for p in range(1, 13)}
    period_slots_arr = {p: np.array(period_slots[p], dtype=np.int32) for p in range(1, 13)}

    for set_name, shape_set in SHAPE_SETS.items():
        ct_trig = [1 if ch in shape_set else 0 for ch in ct]
        b1_trig = [1 if ch in shape_set else 0 for ch in BLOCK1_PT]
        b2_trig = [1 if ch in shape_set else 0 for ch in BLOCK2_PT]

        # Build trigger vectors at the 24 crib positions:
        # (driver, timing, label, trig_crib_arr)
        trig_variants: list[tuple[str, str, str, np.ndarray]] = [
            ("CT", "curr", "CT/curr", np.array([ct_trig[pos] for pos in CRIB_POSITIONS], dtype=np.int32)),
            ("CT", "prev", "CT/prev", np.array([ct_trig[pos - 1] for pos in CRIB_POSITIONS], dtype=np.int32)),
            ("PT", "curr", "PT/curr", np.array(b1_trig + b2_trig, dtype=np.int32)),
        ]
        # PT/prev: pos 21 depends on unknown P[20] (t21 in 0,1), pos 63 on unknown P[62] (t63 in 0,1)
        for t21 in (0, 1):
            for t63 in (0, 1):
                t_vec = [t21] + b1_trig[:-1] + [t63] + b2_trig[:-1]
                trig_variants.append((
                    "PT", "prev", f"PT/prev t21={t21},t63={t63}",
                    np.array(t_vec, dtype=np.int32),
                ))

        for driver, timing, lbl, t_crib in trig_variants:
            for a_name in ALPHABETS:
                for mode in MODES:
                    rk_base = req_k_map[(a_name, mode)]
                    for d in range(26):
                        # d = (a - b) % 26; covers all 26 (a, b) pairs with this difference
                        rk_adj = (rk_base - d * t_crib) % 26
                        rk_list = rk_adj.tolist()
                        for p in range(1, 13):
                            tested += 26  # 26 (a, b) pairs with a - b == d (mod 26)
                            score, active = optimal_periodic_score_fast(period_slots[p], rk_list, p)
                            excess = score - active
                            if score >= best_sc_seen or excess > best_ex_seen:
                                if score > best_sc_seen:
                                    best_sc_seen = score
                                if excess > best_ex_seen:
                                    best_ex_seen = excess
                                score2, key, active2 = optimal_periodic_key_from_slots(
                                    period_slots_arr[p], rk_adj, p
                                )
                                best_pt = ""
                                best_ioc = 0.0
                                best_full = 0
                                if driver == "CT":
                                    if timing == "curr":
                                        t_full = np.array(ct_trig, dtype=np.int32)
                                    else:
                                        t_full = np.array([0] + ct_trig[:-1], dtype=np.int32)
                                    k_full = (np.array(key, dtype=np.int32)[np.arange(len(ct)) % p] + d * t_full) % 26
                                    cand = arr_to_text(dec_vec(ct_arr_map[a_name], k_full, mode), a_name)
                                    best_full, _ = check_cribs(cand)
                                    best_ioc = index_of_coincidence(cand)
                                    best_pt = cand
                                else:
                                    inits = (0, 1) if timing == "prev" else (0,)
                                    for init_t in inits:
                                        cand = part_d_decrypt(
                                            ct, key, shape_set, d, 0, a_name, mode,
                                            "PT", timing, init_t,
                                        )
                                        fsc, _ = check_cribs(cand)
                                        cioc = index_of_coincidence(cand)
                                        if (fsc, cioc) > (best_full, best_ioc):
                                            best_full = fsc
                                            best_ioc = cioc
                                            best_pt = cand
                                record(Hit(
                                    part="D",
                                    crib_score=score2,
                                    excess_score=score2 - active2,
                                    ioc=best_ioc,
                                    full_crib_score=best_full,
                                    desc=f"{lbl} {set_name} d={d} p={p} {a_name}/{mode}",
                                    plaintext_preview=best_pt[:45],
                                ))

    return tested, top_hits


# ---------------------------------------------------------------------------
# Synthetic Roundtrip & Solver Recovery Self-Tests
# ---------------------------------------------------------------------------

def _make_synthetic_plaintext(seed: int = 80) -> str:
    rng = random.Random(seed)
    chars = [rng.choice(STD_ALPHABET) for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        chars[pos] = ch
    pt = "".join(chars)
    assert check_cribs(pt) == (24, 24)
    return pt


def _build_req_k_for_ct(ct: str) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], list[int]]]:
    ct_map = {a: text_to_arr(ct, a)[CRIB_POS_ARR] for a in ALPHABETS}
    rk = {
        (a, m): req_key_vec(ct_map[a], CRIB_PT_ARR[a], m)
        for a in ALPHABETS
        for m in MODES
    }
    rk_list = {k: v.tolist() for k, v in rk.items()}
    return rk, rk_list


def run_self_tests() -> None:
    pt = _make_synthetic_plaintext(80)
    loops = SHAPE_SETS["STENCIL_LOOPS"]

    # 1. Part A roundtrip + solver recovery (CT-driven and PT-driven)
    key_a = [3, 14, 15, 9, 2, 6, 5]  # period 7
    for driver in ("CT", "PT"):
        ct_a = part_a_encrypt(pt, key_a, loops, 2, 1, "KRYPTOS", "vigenere", driver, "post", s0=2)
        rt_a = part_a_decrypt(ct_a, key_a, loops, 2, 1, "KRYPTOS", "vigenere", driver, "post", s0=2)
        assert rt_a == pt, f"Part A {driver} roundtrip failed!"
        rk, rkl = _build_req_k_for_ct(ct_a)
        _, hits_a = run_part_a(ct_a, rk, rkl)
        assert hits_a[0].crib_score == 24, f"Part A {driver} solver failed: {hits_a[0]}"

    # 2. Part B roundtrip + solver recovery (CT-driven and PT-driven)
    for driver in ("CT", "PT"):
        ct_b = part_b_encrypt(pt, loops, 7, 3, 11, "STD", "beaufort", driver, "post")
        rt_b = part_b_decrypt(ct_b, loops, 7, 3, 11, "STD", "beaufort", driver, "post")
        assert rt_b == pt, f"Part B {driver} roundtrip failed!"
        rk, _ = _build_req_k_for_ct(ct_b)
        _, hits_b = run_part_b(ct_b, rk)
        assert hits_b[0].crib_score == 24 and hits_b[0].full_crib_score == 24, (
            f"Part B {driver} solver failed: {hits_b[0]}"
        )

    # 3. Part C roundtrip + solver recovery (CT-driven and PT-driven)
    key_c = [10, 17, 24, 15, 19, 14]  # period 6
    for driver, ftype in (("CT", "vig_beau"), ("PT", "std_kryptos_ltr")):
        ct_c = part_c_encrypt(pt, key_c, loops, ftype, "STD", "vigenere", driver, "post", m0=1)
        rt_c = part_c_decrypt(ct_c, key_c, loops, ftype, "STD", "vigenere", driver, "post", m0=1)
        assert rt_c == pt, f"Part C {driver}/{ftype} roundtrip failed!"
        rk, _ = _build_req_k_for_ct(ct_c)
        _, hits_c = run_part_c(ct_c, rk)
        assert hits_c[0].crib_score == 24 and hits_c[0].full_crib_score == 24, (
            f"Part C {driver}/{ftype} solver failed: {hits_c[0]}"
        )

    # 4. Part D roundtrip + solver recovery (CT-driven and PT-driven)
    key_d = [4, 11, 20, 7, 13]  # period 5
    for driver in ("CT", "PT"):
        ct_d = part_d_encrypt(pt, key_d, loops, 9, 2, "KRYPTOS", "variant", driver, "prev", init_trig=1)
        rt_d = part_d_decrypt(ct_d, key_d, loops, 9, 2, "KRYPTOS", "variant", driver, "prev", init_trig=1)
        assert rt_d == pt, f"Part D {driver} roundtrip failed!"
        rk, _ = _build_req_k_for_ct(ct_d)
        _, hits_d = run_part_d(ct_d, rk)
        assert hits_d[0].crib_score == 24 and hits_d[0].full_crib_score == 24, (
            f"Part D {driver} solver failed: {hits_d[0]}"
        )


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H80: Stencil / Typography-Topology Trigger Cipher ===")
    print("Running synthetic roundtrip & analytical solver recovery self-tests...")
    run_self_tests()
    t_self = time.perf_counter() - t0
    print(f"All 8 synthetic roundtrip & 24/24 recovery self-tests PASSED ({t_self:.2f}s).\n")

    t1 = time.perf_counter()
    tested_a, hits_a = run_part_a()
    ta = time.perf_counter() - t1

    t2 = time.perf_counter()
    tested_b, hits_b = run_part_b()
    tb = time.perf_counter() - t2

    t3 = time.perf_counter()
    tested_c, hits_c = run_part_c()
    tc = time.perf_counter() - t3

    t4 = time.perf_counter()
    tested_d, hits_d = run_part_d()
    td = time.perf_counter() - t4

    total_tested = tested_a + tested_b + tested_c + tested_d
    all_hits = hits_a + hits_b + hits_c + hits_d
    best_overall = max(all_hits, key=lambda h: (h.crib_score, h.excess_score, h.ioc))
    best_full = max(all_hits, key=lambda h: (h.full_crib_score, h.ioc))
    best_ioc_hit = max(all_hits, key=lambda h: h.ioc)
    elapsed = time.perf_counter() - t0

    for label, tested, hits, dt in (
        ("Part A (Key-Advance / Pause / Double-Step / Reverse, p=1..14)", tested_a, hits_a, ta),
        ("Part B (Running-State Shift Trigger, all a,b,S0 in 0..25)", tested_b, hits_b, tb),
        ("Part C (Mode-Flip Trigger: Vig<->Beau, +K<->-K, STD<->KRY, p=1..14)", tested_c, hits_c, tc),
        ("Part D (Binary Mask Shift + Periodic Key, p=1..12)", tested_d, hits_d, td),
    ):
        print(f"--- {label} ---")
        print(f"  tested={tested:,}  time={dt:.2f}s")
        for h in hits[:3]:
            print(
                f"  crib={h.crib_score}/24 (excess=+{h.excess_score}, full={h.full_crib_score}/24) "
                f"ioc={h.ioc:.4f} | {h.desc} | {h.plaintext_preview}"
            )
        print()

    print("=== H80 Summary ===")
    print(f"Total tested:        {total_tested:,}")
    print(f"Best analytical crib:{best_overall.crib_score}/24 (excess=+{best_overall.excess_score}) [{best_overall.desc}]")
    print(f"Best full-text crib: {best_full.full_crib_score}/24 (ioc={best_full.ioc:.4f}) [{best_full.desc}]")
    print(f"Best IoC (top hits): {best_ioc_hit.ioc:.4f} (crib={best_ioc_hit.crib_score}/24) [{best_ioc_hit.desc}]")
    print(f"Total elapsed:       {elapsed:.2f}s")


if __name__ == "__main__":
    main()
