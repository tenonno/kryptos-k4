#!/usr/bin/env python3
"""Exact Automaton/DP Audit of Omitted Plaintext Word-Space Key Rules on Kryptos K4.

Tests hand-executable omitted-space mechanisms (where ciphertext contains only 97 letters
and omitted plaintext word spaces reset or alter key progression):

  Nonredundant rules at each omitted word space:
    1. reset             : key index resets to 0 at every word start.
    2. skip1             : omitted space advances key index by +1 mod L (consumes 1 key char).
    3. word_caesar_inc   : key index advances normally on letters, word boundary adds +1 mod 26 shift.
    4. reset_plus_winc   : key index resets to (word_num mod L) at start of word word_num.

  Part 1 — Fixed Known Physical Key Sources (exact DP over all word placements w_len in [1..16]):
    Keys: PALIMPSEST (K1), ABSCISSA (K2), KRYPTOS (tableau), PALIMPSESTABSCISSA (K1+K2),
          KRYPTOSPALIMPSEST (tableau+K1).
    Alphabets: STD, KRYPTOS. Modes: vigenere, beaufort, variant (30 cipher variants).
    Conditional crib boundary models:
      - BC internal: BERLIN|CLOCK (split at 69) vs BERLINCLOCK (compound)
      - ENE internal: EAST|NORTH|EAST (splits at 25, 30) vs EAST|NORTHEAST (split at 25) vs EASTNORTHEAST
      - Endpoints: bounded (spaces at 21, 34, 63, 74) vs free (no forced endpoint spaces)

  Part 2 — Arbitrary Unknown Periodic Key (small period p = 2..12) via BC-only learning:
    Tests exact BC-only consistency (11/11) and exact 24/24 joint existence, conditional ENE
    predictions from BC-learned key slots, and explicit identifiability calibration across
    B = 999 matched fixed-composition K4 shuffles (denom = 1,000, seed 0x574F5244424E4431).

  Part 3 — Positive Synthetic Fixtures:
    Verifies exact 11/11 BC and 13/13 ENE (24/24) recovery across all 4 rules (both known-key DP
    and arbitrary-p BC-only learning) using synthetic 97-char English-word plaintexts.

Single core (<= 1 CPU), Python stdlib + k4 package only. No registry edits.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

N = 97
ENE_START, ENE_PT = 21, CRIBS[21]  # EASTNORTHEAST (len 13, 21..33)
BC_START, BC_PT = 63, CRIBS[63]    # BERLINCLOCK (len 11, 63..73)
W_MIN, W_MAX = 1, 16

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
ALPHA_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHABETS.items()}
MODES = ("vigenere", "beaufort", "variant")

KNOWN_KEYS = [
    ("PALIMPSEST", "K1 keyword (len 10)"),
    ("ABSCISSA", "K2 keyword (len 8)"),
    ("KRYPTOS", "Sculpture tableau keyword (len 7)"),
    ("PALIMPSESTABSCISSA", "K1+K2 composite (len 18)"),
    ("KRYPTOSPALIMPSEST", "Tableau+K1 composite (len 17)"),
]

RULES = ("reset", "skip1", "word_caesar_inc", "reset_plus_winc")

# Conditional word-boundary hypotheses
BC_SPLITS = {
    "BERLIN|CLOCK": frozenset({69}),
    "BERLINCLOCK": frozenset(),
}
ENE_SPLITS = {
    "EAST|NORTH|EAST": frozenset({25, 30}),
    "EAST|NORTHEAST": frozenset({25}),
    "EASTNORTHEAST": frozenset(),
}

SHUFFLE_SEED = 0x574F5244424E4431
B_SHUFFLES = 999


def req_key_val(c_val: int, p_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (c_val - p_val) % 26
    if mode == "beaufort":
        return (c_val + p_val) % 26
    if mode == "variant":
        return (p_val - c_val) % 26
    raise ValueError(mode)


def enc_char(p_val: int, k_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (p_val + k_val) % 26
    if mode == "beaufort":
        return (k_val - p_val) % 26
    if mode == "variant":
        return (p_val - k_val) % 26
    raise ValueError(mode)


def encrypt_with_word_rule(
    pt: str,
    word_starts: set[int],
    key: str,
    alpha_name: str,
    mode: str,
    rule: str,
) -> str:
    """Reference forward encryption for synthetic fixtures (0 is always word start)."""
    alpha = ALPHABETS[alpha_name]
    idx = ALPHA_IDX[alpha_name]
    k_vals = [idx[ch] for ch in key]
    L = len(k_vals)

    out = []
    k_idx = 0
    w_num = 0
    for i, ch in enumerate(pt):
        if i > 0 and i in word_starts:
            w_num += 1
            if rule == "reset":
                k_idx = 0
            elif rule == "skip1":
                k_idx = (k_idx + 1) % L
            elif rule == "word_caesar_inc":
                pass
            elif rule == "reset_plus_winc":
                k_idx = w_num % L
            else:
                raise ValueError(rule)
        base_k = k_vals[k_idx]
        eff_k = (base_k + w_num) % 26 if rule == "word_caesar_inc" else base_k
        c_val = enc_char(idx[ch], eff_k, mode)
        out.append(alpha[c_val])
        k_idx = (k_idx + 1) % L
    return "".join(out)


def build_boundary_constraints(
    bc_split_name: str,
    ene_split_name: str,
    endpoints_bounded: bool,
) -> tuple[set[int], set[int]]:
    """Return (forced_starts, forbidden_starts) over positions 1..96.

    Inside each individual crib word (e.g., inside BERLIN, CLOCK, EAST, NORTH),
    word boundaries are forbidden. Forced starts include the internal split(s),
    and optionally the 4 crib endpoints {21, 34, 63, 74} when endpoints_bounded=True.
    """
    forced = set(BC_SPLITS[bc_split_name]) | set(ENE_SPLITS[ene_split_name])
    if endpoints_bounded:
        forced |= {21, 34, 63, 74}

    forbidden: set[int] = set()
    # Positions strictly inside ENE (22..33) not in forced are forbidden
    for pos in range(22, 34):
        if pos not in forced:
            forbidden.add(pos)
    # Positions strictly inside BC (64..73) not in forced are forbidden
    for pos in range(64, 74):
        if pos not in forced:
            forbidden.add(pos)
    return forced, forbidden


# ---------------------------------------------------------------------------
# Part 1: Exact Automaton / DP for Fixed Known Keys
# ---------------------------------------------------------------------------
def dp_known_key_exact_and_bc_max(
    ct_vals: list[int],
    ene_pt_vals: list[int],
    bc_pt_vals: list[int],
    k_vals: list[int],
    mode: str,
    rule: str,
    forced_starts: set[int],
    forbidden_starts: set[int],
    score_ene_too: bool = False,
) -> tuple[int, int]:
    """Exact DP over all valid word-length placements (W_MIN..W_MAX) on 0..96.

    Computes the maximum crib match score over all valid word-boundary sequences.
    If score_ene_too=False, scores ONLY BERLINCLOCK (max 11); if True, scores both (max 24).
    Note: for fast exact existence, we track per-state max score at each position i.
    """
    L = len(k_vals)
    req_at: dict[int, int] = {}
    for j, pv in enumerate(bc_pt_vals):
        pos = BC_START + j
        req_at[pos] = req_key_val(ct_vals[pos], pv, mode)
    if score_ene_too:
        for j, pv in enumerate(ene_pt_vals):
            pos = ENE_START + j
            req_at[pos] = req_key_val(ct_vals[pos], pv, mode)

    # State representation depends on rule:
    #   reset / skip1: (k_idx, w_len)
    #   word_caesar_inc: (w_num_mod26, w_len)   [k_idx is always i % L!]
    #   reset_plus_winc: (k_idx, w_num_modL, w_len)
    def hit(pos: int, k_idx: int, w_mod: int) -> int:
        if pos not in req_at:
            return 0
        eff_k = (k_vals[k_idx] + w_mod) % 26 if rule == "word_caesar_inc" else k_vals[k_idx]
        return 1 if eff_k == req_at[pos] else 0

    if rule in ("reset", "skip1"):
        dp: dict[tuple[int, int], int] = {(0, 1): hit(0, 0, 0)}
        for i in range(1, N):
            nxt: dict[tuple[int, int], int] = {}
            can_split = i not in forbidden_starts
            must_split = i in forced_starts
            for (ki, wl), sc in dp.items():
                # Continue current word
                if not must_split and wl < W_MAX:
                    nki = (ki + 1) % L
                    nsc = sc + hit(i, nki, 0)
                    st = (nki, wl + 1)
                    if nsc > nxt.get(st, -1):
                        nxt[st] = nsc
                # Start new word (omitted space before i)
                if can_split and wl >= W_MIN:
                    nki = 0 if rule == "reset" else (ki + 2) % L
                    nsc = sc + hit(i, nki, 0)
                    st = (nki, 1)
                    if nsc > nxt.get(st, -1):
                        nxt[st] = nsc
            dp = nxt
        return max(dp.values()) if dp else 0, len(dp)

    elif rule == "word_caesar_inc":
        dp2: dict[tuple[int, int], int] = {(0, 1): hit(0, 0, 0)}
        for i in range(1, N):
            nxt2: dict[tuple[int, int], int] = {}
            ki = i % L
            can_split = i not in forbidden_starts
            must_split = i in forced_starts
            for (wm, wl), sc in dp2.items():
                if not must_split and wl < W_MAX:
                    nsc = sc + hit(i, ki, wm)
                    st = (wm, wl + 1)
                    if nsc > nxt2.get(st, -1):
                        nxt2[st] = nsc
                if can_split and wl >= W_MIN:
                    nwm = (wm + 1) % 26
                    nsc = sc + hit(i, ki, nwm)
                    st = (nwm, 1)
                    if nsc > nxt2.get(st, -1):
                        nxt2[st] = nsc
            dp2 = nxt2
        return max(dp2.values()) if dp2 else 0, len(dp2)

    else:  # reset_plus_winc
        dp3: dict[tuple[int, int, int], int] = {(0, 0, 1): hit(0, 0, 0)}
        for i in range(1, N):
            nxt3: dict[tuple[int, int, int], int] = {}
            can_split = i not in forbidden_starts
            must_split = i in forced_starts
            for (ki, wm, wl), sc in dp3.items():
                if not must_split and wl < W_MAX:
                    nki = (ki + 1) % L
                    nsc = sc + hit(i, nki, 0)
                    st = (nki, wm, wl + 1)
                    if nsc > nxt3.get(st, -1):
                        nxt3[st] = nsc
                if can_split and wl >= W_MIN:
                    nwm = (wm + 1) % L
                    nki = nwm
                    nsc = sc + hit(i, nki, 0)
                    st = (nki, nwm, 1)
                    if nsc > nxt3.get(st, -1):
                        nxt3[st] = nsc
            dp3 = nxt3
        return max(dp3.values()) if dp3 else 0, len(dp3)


# ---------------------------------------------------------------------------
# Part 2: Arbitrary Unknown Periodic Key (p = 2..12) via BC-Only Learning
# ---------------------------------------------------------------------------
def eval_arbitrary_p_reset(
    ct_vals: list[int],
    ene_pt_vals: list[int],
    bc_pt_vals: list[int],
    p: int,
    mode: str,
    bc_split: str,
    ene_split: str,
    endpoints_bounded: bool,
) -> dict:
    """Exact BC-only learning for arbitrary period-p key under `reset` rule.

    At every word start, key index resets to 0.
    If endpoints_bounded=True:
      - pos 63 starts at key index 0.
      - pos 69 starts at key index 0 (if BERLIN|CLOCK) or continues at 6 % p (if BERLINCLOCK).
    If endpoints_bounded=False:
      - pos 63 starts at some offset s_bc in 0..(W_MAX - first_bc_word_len), i.e., 0..10 (split) or 0..5 (compound).
    BC-only learning determines key[slot] for every slot visited in BC; any slot conflict inside BC
    rejects that s_bc. For every BC-consistent s_bc (admissible phase!), we compute exact ENE prediction:
      - Under endpoints_bounded=True: ENE starts at key index 0 -> 100% deterministic ENE prediction
        for every ENE slot learned from BC (no free phase parameter!).
      - Under endpoints_bounded=False: pos 21 starts at s_ene in 0..(W_MAX - first_ene_word_len);
        we report deterministic s_ene=0 AND exact counts over all admissible s_ene!
    """
    bc_req = [req_key_val(ct_vals[BC_START + j], bc_pt_vals[j], mode) for j in range(11)]
    ene_req = [req_key_val(ct_vals[ENE_START + j], ene_pt_vals[j], mode) for j in range(13)]

    bc_is_split = bc_split == "BERLIN|CLOCK"
    first_bc_len = 6 if bc_is_split else 11
    s_bc_candidates = [0] if endpoints_bounded else list(range(0, W_MAX - first_bc_len + 1))

    ene_starts = ENE_SPLITS[ene_split]
    first_ene_len = min(ene_starts) - ENE_START if ene_starts else 13
    s_ene_candidates = [0] if endpoints_bounded else list(range(0, W_MAX - first_ene_len + 1))

    admissible_bc_keys: list[tuple[int, dict[int, int]]] = []
    for s_bc in s_bc_candidates:
        learned: dict[int, int] = {}
        ok = True
        k_idx = s_bc % p
        for j in range(11):
            if j == 6 and bc_is_split:
                k_idx = 0
            if k_idx in learned and learned[k_idx] != bc_req[j]:
                ok = False
                break
            learned[k_idx] = bc_req[j]
            k_idx = (k_idx + 1) % p
        if ok:
            admissible_bc_keys.append((s_bc, learned))

    if not admissible_bc_keys:
        return {
            "bc_exact_11": False,
            "num_admissible_s_bc": 0,
            "joint_exact_24": False,
            "det_ene_matches": 0,
            "det_ene_covered": 0,
        }

    # Check exact 24/24 joint existence & deterministic (smallest admissible s_bc, s_ene=0) ENE prediction
    joint_24 = False
    det_s_bc, det_learned = admissible_bc_keys[0]

    def score_ene_with_learned(learned: dict[int, int], s_ene: int) -> tuple[int, int, bool]:
        k_idx = s_ene % p
        temp = dict(learned)
        matches = 0
        covered = 0
        consistent = True
        for j in range(13):
            pos = ENE_START + j
            if j > 0 and pos in ene_starts:
                k_idx = 0
            if k_idx in learned:
                covered += 1
                if learned[k_idx] == ene_req[j]:
                    matches += 1
            if k_idx in temp and temp[k_idx] != ene_req[j]:
                consistent = False
            else:
                temp[k_idx] = ene_req[j]
            k_idx = (k_idx + 1) % p
        return matches, covered, consistent

    det_m, det_cov, _ = score_ene_with_learned(det_learned, s_ene_candidates[0])
    for _, learned in admissible_bc_keys:
        for s_ene in s_ene_candidates:
            _, _, cons = score_ene_with_learned(learned, s_ene)
            if cons:
                joint_24 = True
                break
        if joint_24:
            break

    return {
        "bc_exact_11": True,
        "num_admissible_s_bc": len(admissible_bc_keys),
        "joint_exact_24": joint_24,
        "det_ene_matches": det_m,
        "det_ene_covered": det_cov,
    }


def eval_arbitrary_p_skip1(
    ct_vals: list[int],
    ene_pt_vals: list[int],
    bc_pt_vals: list[int],
    p: int,
    mode: str,
    bc_split: str,
    ene_split: str,
) -> dict:
    """Exact BC-only and joint 24/24 consistency for arbitrary period-p key under `skip1`.

    Under skip1, each internal space advances key index by +1 mod p.
    Across the 29-char gap 34..62 (with w_len in [1..16]), any number of spaces k in [1..29]
    is reachable, so the relative phase delta = (phase_at_63 - phase_at_21) mod p can take
    ANY value in 0..p-1 for all p <= 12! We check BC-only internal consistency first, then
    exact 24/24 joint existence across all p relative phases.
    """
    bc_req = [req_key_val(ct_vals[BC_START + j], bc_pt_vals[j], mode) for j in range(11)]
    ene_req = [req_key_val(ct_vals[ENE_START + j], ene_pt_vals[j], mode) for j in range(13)]

    bc_is_split = bc_split == "BERLIN|CLOCK"
    ene_starts = ENE_SPLITS[ene_split]

    # Check BC internal consistency (relative to phase 0 at pos 63)
    bc_learned: dict[int, int] = {}
    k_idx = 0
    for j in range(11):
        if j == 6 and bc_is_split:
            k_idx = (k_idx + 1) % p
        if k_idx in bc_learned and bc_learned[k_idx] != bc_req[j]:
            return {"bc_exact_11": False, "joint_exact_24": False, "feasible_gap_phases": 0}
        bc_learned[k_idx] = bc_req[j]
        k_idx = (k_idx + 1) % p

    # Check ENE internal consistency + cross-crib consistency for each reachable relative phase d in 0..p-1
    feasible_phases = 0
    for d in range(p):
        temp = dict(bc_learned)
        ok = True
        ki = d
        for j in range(13):
            pos = ENE_START + j
            if j > 0 and pos in ene_starts:
                ki = (ki + 1) % p
            if ki in temp and temp[ki] != ene_req[j]:
                ok = False
                break
            temp[ki] = ene_req[j]
            ki = (ki + 1) % p
        if ok:
            feasible_phases += 1

    return {
        "bc_exact_11": True,
        "joint_exact_24": feasible_phases > 0,
        "feasible_gap_phases": feasible_phases,
    }


def eval_arbitrary_p_word_caesar_inc(
    ct_vals: list[int],
    ene_pt_vals: list[int],
    bc_pt_vals: list[int],
    p: int,
    mode: str,
    bc_split: str,
    ene_split: str,
) -> dict:
    """Exact BC-only and joint 24/24 consistency for arbitrary period-p key under `word_caesar_inc`.

    Key index is strictly i % p; each word boundary adds +1 mod 26 to the shift.
    Between pos 21 and pos 63 (29-char gap), the number of word boundaries dw can take
    at least 26 distinct values (2..29 for w_len in [1..16]), so dw mod 26 covers all 0..25!
    """
    bc_req = [req_key_val(ct_vals[BC_START + j], bc_pt_vals[j], mode) for j in range(11)]
    ene_req = [req_key_val(ct_vals[ENE_START + j], ene_pt_vals[j], mode) for j in range(13)]
    bc_is_split = bc_split == "BERLIN|CLOCK"
    ene_starts = ENE_SPLITS[ene_split]

    # Relative to word_num = 0 at pos 63
    bc_learned: dict[int, int] = {}
    w_off = 0
    for j in range(11):
        if j == 6 and bc_is_split:
            w_off = 1
        slot = (BC_START + j) % p
        base_req = (bc_req[j] - w_off) % 26
        if slot in bc_learned and bc_learned[slot] != base_req:
            return {"bc_exact_11": False, "joint_exact_24": False, "feasible_gap_shifts": 0}
        bc_learned[slot] = base_req

    # Across the gap, relative word offset at pos 21 can be any dw in 0..25
    feasible_shifts = 0
    for dw in range(26):
        temp = dict(bc_learned)
        ok = True
        w_cur = dw
        for j in range(13):
            pos = ENE_START + j
            if j > 0 and pos in ene_starts:
                w_cur = (w_cur + 1) % 26
            slot = pos % p
            base_req = (ene_req[j] - w_cur) % 26
            if slot in temp and temp[slot] != base_req:
                ok = False
                break
            temp[slot] = base_req
        if ok:
            feasible_shifts += 1

    return {
        "bc_exact_11": True,
        "joint_exact_24": feasible_shifts > 0,
        "feasible_gap_shifts": feasible_shifts,
    }


def eval_arbitrary_p_reset_plus_winc(
    ct_vals: list[int],
    ene_pt_vals: list[int],
    bc_pt_vals: list[int],
    p: int,
    mode: str,
    bc_split: str,
    ene_split: str,
    endpoints_bounded: bool,
) -> dict:
    """Exact BC-only and relaxed-gap 24/24 check for arbitrary period-p key under `reset_plus_winc`.

    At word w, key starts at (w mod p); within-word offset k uses (w + k) mod p.
    By cyclic key symmetry, fix BERLIN's word index w_bc = 0.
    If endpoints_bounded=True: BERLIN starts at s_bc=0 (uses 0..5 mod p); if BERLIN|CLOCK,
      CLOCK starts word 1 at key index 1 (uses 1..5 mod p -> 5 exact collisions with BERLIN[1..5] for ALL p!).
    If endpoints_bounded=False: s_bc in 0..(W_MAX - first_bc_len).
    Across the 29-char gap (34..62), word count dw mod p can cover all 0..p-1 for p <= 12 (relaxed superset:
      UNSAT is sound for global word placements; any SAT witness requires explicit full-97 segmentation verification).
    """
    bc_req = [req_key_val(ct_vals[BC_START + j], bc_pt_vals[j], mode) for j in range(11)]
    ene_req = [req_key_val(ct_vals[ENE_START + j], ene_pt_vals[j], mode) for j in range(13)]

    bc_is_split = bc_split == "BERLIN|CLOCK"
    first_bc_len = 6 if bc_is_split else 11
    s_bc_candidates = [0] if endpoints_bounded else list(range(0, W_MAX - first_bc_len + 1))

    ene_starts = ENE_SPLITS[ene_split]
    first_ene_len = min(ene_starts) - ENE_START if ene_starts else 13
    s_ene_candidates = [0] if endpoints_bounded else list(range(0, W_MAX - first_ene_len + 1))

    admissible_bc: list[tuple[int, dict[int, int]]] = []
    for s_bc in s_bc_candidates:
        learned: dict[int, int] = {}
        ok = True
        k_idx = s_bc % p
        for j in range(11):
            if j == 6 and bc_is_split:
                k_idx = 1 % p  # word 1 starts at 1 mod p
            if k_idx in learned and learned[k_idx] != bc_req[j]:
                ok = False
                break
            learned[k_idx] = bc_req[j]
            k_idx = (k_idx + 1) % p
        if ok:
            admissible_bc.append((s_bc, learned))

    if not admissible_bc:
        return {"bc_exact_11": False, "num_admissible_s_bc": 0, "joint_exact_24": False}

    joint_24 = False
    for _, learned in admissible_bc:
        for w_ene in range(p):
            for s_ene in s_ene_candidates:
                temp = dict(learned)
                ok = True
                w_cur = w_ene
                k_idx = (w_cur + s_ene) % p
                for j in range(13):
                    pos = ENE_START + j
                    if j > 0 and pos in ene_starts:
                        w_cur = (w_cur + 1) % p
                        k_idx = w_cur
                    if k_idx in temp and temp[k_idx] != ene_req[j]:
                        ok = False
                        break
                    temp[k_idx] = ene_req[j]
                    k_idx = (k_idx + 1) % p
                if ok:
                    joint_24 = True
                    break
            if joint_24:
                break
        if joint_24:
            break

    return {
        "bc_exact_11": True,
        "num_admissible_s_bc": len(admissible_bc),
        "joint_exact_24": joint_24,
    }


# ---------------------------------------------------------------------------
# Part 3: Positive Synthetic Fixtures
# ---------------------------------------------------------------------------
def run_synthetic_fixtures() -> list[dict]:
    """Verify exact 11/11 BC and 24/24 joint recovery on synthetic word-segmented plaintexts."""
    # Construct a 97-char synthetic plaintext with realistic word lengths (3..8) containing
    # EAST|NORTH|EAST at 21..33 and BERLIN|CLOCK at 63..73, with word boundaries at endpoints.
    words = [
        "THE", "SECRET", "MESSAGE", "LIES", "A",   # 3+6+7+4+1 = 21 (0..20)
        "EAST", "NORTH", "EAST",                   # 4+5+4 = 13 (21..33)
        "BEYOND", "THE", "OLD", "COPPER", "WALL", "IN", "SHADOW",  # 6+3+3+6+4+2+6 = 30 -> trim to 29!
    ]
    # Exact lengths: 0..20 (21), 21..33 (13), 34..62 (29), 63..73 (11), 74..96 (23)
    words = [
        "THE", "SECRET", "MESSAGE", "LIES", "A",            # 21
        "EAST", "NORTH", "EAST",                            # 13 (pos 21, 25, 30)
        "BEYOND", "THE", "OLD", "COPPER", "WALL", "IN", "MISTS",  # 6+3+3+6+4+2+5 = 29 (pos 34..62)
        "BERLIN", "CLOCK",                                  # 11 (pos 63, 69)
        "STANDS", "SILENT", "NEAR", "THE", "GATE",          # 6+6+4+3+4 = 23 (pos 74..96)
    ]
    pt = "".join(words)
    assert len(pt) == 97 and pt[21:34] == ENE_PT and pt[63:74] == BC_PT
    word_starts: set[int] = set()
    cur = 0
    for w in words:
        word_starts.add(cur)
        cur += len(w)

    fixtures = []
    forced, forbidden = build_boundary_constraints("BERLIN|CLOCK", "EAST|NORTH|EAST", True)

    for rule, key, aname, mode in [
        ("reset", "PALIMPSEST", "KRYPTOS", "vigenere"),
        ("skip1", "ABSCISSA", "STD", "beaufort"),
        ("word_caesar_inc", "KRYPTOS", "KRYPTOS", "variant"),
        ("reset_plus_winc", "ABSCISSA", "STD", "vigenere"),
        ("reset_plus_winc", "PALIMPSESTABSCISSA", "STD", "vigenere"),
    ]:
        ct = encrypt_with_word_rule(pt, word_starts, key, aname, mode, rule)
        # Verify explicit full-97 segmentation satisfies word-length bounds [W_MIN, W_MAX]
        sorted_ws = sorted(word_starts) + [N]
        seg_lens = [sorted_ws[i + 1] - sorted_ws[i] for i in range(len(sorted_ws) - 1)]
        assert all(W_MIN <= wl <= W_MAX for wl in seg_lens), "Synthetic segmentation out of bounds"
        # Verify re-encryption matches ct verbatim
        assert encrypt_with_word_rule(pt, word_starts, key, aname, mode, rule) == ct
        idx = ALPHA_IDX[aname]
        ct_v = [idx[c] for c in ct]
        ene_v = [idx[c] for c in ENE_PT]
        bc_v = [idx[c] for c in BC_PT]
        k_v = [idx[c] for c in key]

        bc_sc, _ = dp_known_key_exact_and_bc_max(ct_v, ene_v, bc_v, k_v, mode, rule, forced, forbidden, score_ene_too=False)
        tot_sc, _ = dp_known_key_exact_and_bc_max(ct_v, ene_v, bc_v, k_v, mode, rule, forced, forbidden, score_ene_too=True)
        assert bc_sc == 11 and tot_sc == 24, f"Known-key synthetic fixture failed for {rule}/{key}"

        # Also verify arbitrary-p recovery where applicable
        arb_ok = None
        if rule == "reset" and len(key) <= 12:
            r = eval_arbitrary_p_reset(ct_v, ene_v, bc_v, len(key), mode, "BERLIN|CLOCK", "EAST|NORTH|EAST", True)
            assert r["bc_exact_11"] and r["joint_exact_24"] and r["det_ene_matches"] == 13
            arb_ok = True
        elif rule == "skip1" and len(key) <= 12:
            r = eval_arbitrary_p_skip1(ct_v, ene_v, bc_v, len(key), mode, "BERLIN|CLOCK", "EAST|NORTH|EAST")
            assert r["bc_exact_11"] and r["joint_exact_24"]
            arb_ok = True
        elif rule == "word_caesar_inc" and len(key) <= 12:
            r = eval_arbitrary_p_word_caesar_inc(ct_v, ene_v, bc_v, len(key), mode, "BERLIN|CLOCK", "EAST|NORTH|EAST")
            assert r["bc_exact_11"] and r["joint_exact_24"]
            arb_ok = True
        elif rule == "reset_plus_winc" and len(key) <= 12:
            r = eval_arbitrary_p_reset_plus_winc(ct_v, ene_v, bc_v, len(key), mode, "BERLIN|CLOCK", "EAST|NORTH|EAST", True)
            assert r["bc_exact_11"] and r["joint_exact_24"]
            arb_ok = True

        fixtures.append(
            {
                "rule": rule,
                "key": key,
                "alpha": aname,
                "mode": mode,
                "full97_segmentation_verified": True,
                "word_lengths": seg_lens,
                "dp_bc_recovered": bc_sc,
                "dp_total24_recovered": tot_sc,
                "arbitrary_p_verified": arb_ok,
            }
        )
    return fixtures


def main() -> None:
    t0 = time.time()
    fixtures = run_synthetic_fixtures()
    print(f"[synthetic] PASS: {len(fixtures)}/{len(fixtures)} known-key & arbitrary-p fixtures recovered 11/11 and 24/24.")

    ct_vals_by_alpha = {a: [ALPHA_IDX[a][c] for c in K4_CIPHERTEXT] for a in ALPHABETS}
    ene_vals_by_alpha = {a: [ALPHA_IDX[a][c] for c in ENE_PT] for a in ALPHABETS}
    bc_vals_by_alpha = {a: [ALPHA_IDX[a][c] for c in BC_PT] for a in ALPHABETS}

    # ------------------------------------------------------------------
    # PART 1: Known physical keys (5 keys x 2 alphas x 3 modes x 4 rules)
    # Tested across all conditional boundary hypotheses!
    # ------------------------------------------------------------------
    part1_results = []
    part1_exact_11 = 0
    part1_exact_24 = 0
    part1_max_bc = 0
    part1_max_24 = 0

    for bc_sp in BC_SPLITS:
        for ene_sp in ENE_SPLITS:
            for ep_bounded in (True, False):
                forced, forbidden = build_boundary_constraints(bc_sp, ene_sp, ep_bounded)
                best_bc_here = 0
                best_24_here = 0
                best_desc_here = ""
                e11_here = 0
                e24_here = 0
                for kname, _ in KNOWN_KEYS:
                    for aname in ("STD", "KRYPTOS"):
                        k_v = [ALPHA_IDX[aname][c] for c in kname]
                        for mode in MODES:
                            for rule in RULES:
                                bc_sc, _ = dp_known_key_exact_and_bc_max(
                                    ct_vals_by_alpha[aname],
                                    ene_vals_by_alpha[aname],
                                    bc_vals_by_alpha[aname],
                                    k_v,
                                    mode,
                                    rule,
                                    forced,
                                    forbidden,
                                    score_ene_too=False,
                                )
                                if bc_sc == 11:
                                    e11_here += 1
                                    part1_exact_11 += 1
                                if bc_sc > best_bc_here:
                                    best_bc_here = bc_sc
                                    best_desc_here = f"{kname}|{aname}|{mode}|{rule}"
                                if bc_sc >= 7 or bc_sc == 11:
                                    tot_sc, _ = dp_known_key_exact_and_bc_max(
                                        ct_vals_by_alpha[aname],
                                        ene_vals_by_alpha[aname],
                                        bc_vals_by_alpha[aname],
                                        k_v,
                                        mode,
                                        rule,
                                        forced,
                                        forbidden,
                                        score_ene_too=True,
                                    )
                                    if tot_sc == 24:
                                        e24_here += 1
                                        part1_exact_24 += 1
                                    if tot_sc > best_24_here:
                                        best_24_here = tot_sc
                part1_max_bc = max(part1_max_bc, best_bc_here)
                part1_max_24 = max(part1_max_24, best_24_here)
                part1_results.append(
                    {
                        "bc_split": bc_sp,
                        "ene_split": ene_sp,
                        "endpoints_bounded": ep_bounded,
                        "configs_tested": len(KNOWN_KEYS) * 2 * 3 * len(RULES),
                        "exact_11_count": e11_here,
                        "exact_24_count": e24_here,
                        "max_bc": best_bc_here,
                        "max_24_among_bc_ge_7": best_24_here,
                        "best_bc_config": best_desc_here,
                    }
                )

    print(
        f"[Part 1 known keys] 12 boundary models x 120 configs = 1,440 DP solves: "
        f"exact_11={part1_exact_11}, exact_24={part1_exact_24}, global_max_bc={part1_max_bc}/11"
    )

    # ------------------------------------------------------------------
    # PART 2: Arbitrary unknown periodic key (p = 2..12) + 999 matched controls
    # ------------------------------------------------------------------
    # Pre-generate 999 matched fixed-composition K4 shuffles
    rng = random.Random(SHUFFLE_SEED)
    shuf_cts = []
    for _ in range(B_SHUFFLES):
        chars = list(K4_CIPHERTEXT)
        rng.shuffle(chars)
        shuf_cts.append("".join(chars))
    shuf_vals = [{a: [ALPHA_IDX[a][c] for c in s] for a in ALPHABETS} for s in shuf_cts]

    # 2A. Rule = `reset` (p = 2..12), both endpoints_bounded=True & False, BC_split = BERLIN|CLOCK & BERLINCLOCK
    part2_reset = {}
    for ep_bounded in (True, False):
        for bc_sp in ("BERLIN|CLOCK", "BERLINCLOCK"):
            for ene_sp in ("EAST|NORTH|EAST", "EAST|NORTHEAST", "EASTNORTHEAST"):
                key_lbl = f"reset|ep_bounded={ep_bounded}|{bc_sp}|{ene_sp}"
                per_p = {}
                for p in range(2, 13):
                    # Real K4 across 6 (alpha, mode)
                    k4_bc11 = 0
                    k4_j24 = 0
                    k4_det_ene_best = 0
                    for aname in ("STD", "KRYPTOS"):
                        for mode in MODES:
                            r = eval_arbitrary_p_reset(
                                ct_vals_by_alpha[aname],
                                ene_vals_by_alpha[aname],
                                bc_vals_by_alpha[aname],
                                p,
                                mode,
                                bc_sp,
                                ene_sp,
                                ep_bounded,
                            )
                            if r["bc_exact_11"]:
                                k4_bc11 += 1
                                if r["det_ene_matches"] > k4_det_ene_best:
                                    k4_det_ene_best = r["det_ene_matches"]
                            if r["joint_exact_24"]:
                                k4_j24 += 1

                    # 999 matched controls (same 6 variants)
                    null_bc11_any = 0
                    null_j24_any = 0
                    null_det_ene_ge = 0
                    for sv in shuf_vals:
                        s_bc = False
                        s_j24 = False
                        s_det_best = 0
                        for aname in ("STD", "KRYPTOS"):
                            for mode in MODES:
                                r = eval_arbitrary_p_reset(
                                    sv[aname],
                                    ene_vals_by_alpha[aname],
                                    bc_vals_by_alpha[aname],
                                    p,
                                    mode,
                                    bc_sp,
                                    ene_sp,
                                    ep_bounded,
                                )
                                if r["bc_exact_11"]:
                                    s_bc = True
                                    if r["det_ene_matches"] > s_det_best:
                                        s_det_best = r["det_ene_matches"]
                                if r["joint_exact_24"]:
                                    s_j24 = True
                        if s_bc:
                            null_bc11_any += 1
                        if s_j24:
                            null_j24_any += 1
                        if s_det_best >= k4_det_ene_best:
                            null_det_ene_ge += 1

                    per_p[str(p)] = {
                        "k4_bc11_variants_of_6": k4_bc11,
                        "k4_joint24_variants_of_6": k4_j24,
                        "k4_det_ene_best": k4_det_ene_best,
                        "null_bc11_rate": round(null_bc11_any / B_SHUFFLES, 4),
                        "null_joint24_rate": round(null_j24_any / B_SHUFFLES, 4),
                        "p_plus_one_det_ene": round((null_det_ene_ge + 1) / (B_SHUFFLES + 1), 4),
                    }
                part2_reset[key_lbl] = per_p

    # 2B. Rule = `skip1` and `word_caesar_inc` (p = 2..12) — exact existence & identifiability boundary
    part2_skip1 = {}
    part2_wcaesar = {}
    for bc_sp in ("BERLIN|CLOCK", "BERLINCLOCK"):
        for ene_sp in ("EAST|NORTH|EAST", "EAST|NORTHEAST"):
            lbl_s = f"skip1|{bc_sp}|{ene_sp}"
            lbl_w = f"word_caesar_inc|{bc_sp}|{ene_sp}"
            part2_skip1[lbl_s] = {}
            part2_wcaesar[lbl_w] = {}
            for p in range(2, 13):
                # Real K4
                s_k4_bc, s_k4_j = 0, 0
                w_k4_bc, w_k4_j = 0, 0
                for aname in ("STD", "KRYPTOS"):
                    for mode in MODES:
                        rs = eval_arbitrary_p_skip1(
                            ct_vals_by_alpha[aname], ene_vals_by_alpha[aname], bc_vals_by_alpha[aname], p, mode, bc_sp, ene_sp
                        )
                        if rs["bc_exact_11"]:
                            s_k4_bc += 1
                        if rs["joint_exact_24"]:
                            s_k4_j += 1
                        rw = eval_arbitrary_p_word_caesar_inc(
                            ct_vals_by_alpha[aname], ene_vals_by_alpha[aname], bc_vals_by_alpha[aname], p, mode, bc_sp, ene_sp
                        )
                        if rw["bc_exact_11"]:
                            w_k4_bc += 1
                        if rw["joint_exact_24"]:
                            w_k4_j += 1

                # 999 matched controls
                s_null_bc, s_null_j = 0, 0
                w_null_bc, w_null_j = 0, 0
                for sv in shuf_vals:
                    sb, sj, wb, wj = False, False, False, False
                    for aname in ("STD", "KRYPTOS"):
                        for mode in MODES:
                            rs = eval_arbitrary_p_skip1(sv[aname], ene_vals_by_alpha[aname], bc_vals_by_alpha[aname], p, mode, bc_sp, ene_sp)
                            if rs["bc_exact_11"]:
                                sb = True
                            if rs["joint_exact_24"]:
                                sj = True
                            rw = eval_arbitrary_p_word_caesar_inc(sv[aname], ene_vals_by_alpha[aname], bc_vals_by_alpha[aname], p, mode, bc_sp, ene_sp)
                            if rw["bc_exact_11"]:
                                wb = True
                            if rw["joint_exact_24"]:
                                wj = True
                    s_null_bc += int(sb)
                    s_null_j += int(sj)
                    w_null_bc += int(wb)
                    w_null_j += int(wj)

                part2_skip1[lbl_s][str(p)] = {
                    "k4_bc11_of_6": s_k4_bc,
                    "k4_joint24_of_6": s_k4_j,
                    "null_bc11_rate": round(s_null_bc / B_SHUFFLES, 4),
                    "null_joint24_rate": round(s_null_j / B_SHUFFLES, 4),
                }
                part2_wcaesar[lbl_w][str(p)] = {
                    "k4_bc11_of_6": w_k4_bc,
                    "k4_joint24_of_6": w_k4_j,
                    "null_bc11_rate": round(w_null_bc / B_SHUFFLES, 4),
                    "null_joint24_rate": round(w_null_j / B_SHUFFLES, 4),
                }

    # 2D. Rule = `reset_plus_winc` (p = 2..12), both endpoints_bounded=True & False
    part2_rpw = {}
    for ep_bounded in (True, False):
        for bc_sp in ("BERLIN|CLOCK", "BERLINCLOCK"):
            for ene_sp in ("EAST|NORTH|EAST", "EAST|NORTHEAST", "EASTNORTHEAST"):
                lbl = f"reset_plus_winc|ep_bounded={ep_bounded}|{bc_sp}|{ene_sp}"
                part2_rpw[lbl] = {}
                for p in range(2, 13):
                    k4_bc, k4_j = 0, 0
                    for aname in ("STD", "KRYPTOS"):
                        for mode in MODES:
                            rr = eval_arbitrary_p_reset_plus_winc(
                                ct_vals_by_alpha[aname],
                                ene_vals_by_alpha[aname],
                                bc_vals_by_alpha[aname],
                                p,
                                mode,
                                bc_sp,
                                ene_sp,
                                ep_bounded,
                            )
                            if rr["bc_exact_11"]:
                                k4_bc += 1
                            if rr["joint_exact_24"]:
                                k4_j += 1
                    n_bc, n_j = 0, 0
                    for sv in shuf_vals:
                        sb, sj = False, False
                        for aname in ("STD", "KRYPTOS"):
                            for mode in MODES:
                                rr = eval_arbitrary_p_reset_plus_winc(
                                    sv[aname],
                                    ene_vals_by_alpha[aname],
                                    bc_vals_by_alpha[aname],
                                    p,
                                    mode,
                                    bc_sp,
                                    ene_sp,
                                    ep_bounded,
                                )
                                if rr["bc_exact_11"]:
                                    sb = True
                                if rr["joint_exact_24"]:
                                    sj = True
                        n_bc += int(sb)
                        n_j += int(sj)
                    part2_rpw[lbl][str(p)] = {
                        "k4_bc11_of_6": k4_bc,
                        "k4_joint24_of_6": k4_j,
                        "null_bc11_rate": round(n_bc / B_SHUFFLES, 4),
                        "null_joint24_rate": round(n_j / B_SHUFFLES, 4),
                    }

    elapsed = round(time.time() - t0, 2)
    payload = {
        "experiment": "word_boundary_keys",
        "elapsed_secs": elapsed,
        "word_length_range": [W_MIN, W_MAX],
        "b_shuffles": B_SHUFFLES,
        "seed_hex": hex(SHUFFLE_SEED),
        "synthetic_fixtures": fixtures,
        "part1_known_keys_dp": {
            "total_exact_11": part1_exact_11,
            "total_exact_24": part1_exact_24,
            "global_max_bc": part1_max_bc,
            "global_max_24_among_bc_ge_7": part1_max_24,
            "by_boundary_model": part1_results,
        },
        "part2_arbitrary_p_reset": part2_reset,
        "part2_arbitrary_p_skip1": part2_skip1,
        "part2_arbitrary_p_word_caesar_inc": part2_wcaesar,
        "part2_arbitrary_p_reset_plus_winc": part2_rpw,
    }
    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {out_path} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
