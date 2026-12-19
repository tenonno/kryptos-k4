"""Experiment H32: 3-Stage Sandwich Cipher (PolySub1 -> Trans -> PolySub2)
& Sculpture Row 25-28 Boundary Key-Reset / Per-Row Offset.

Tests two major structural blind spots for Kryptos K4:

  Part A: Sculpture Row 25-28 Boundary Key-Reset & Per-Row Offsets
    On the physical copper sculpture, K4 is split across 4 rows at 0-based indices:
      - Row 25:  0..3   (len  4: "OBKR")
      - Row 26:  4..34  (len 31: contains "EASTNORTHEAST" at 21..33)
      - Row 27: 35..65  (len 31: ends with "NYP" -> "BER" at 63..65)
      - Row 28: 66..96  (len 31: starts with "VTTMZFPK" -> "LINCLOCK" at 66..73)
    Because "BERLINCLOCK" straddles the Row 27 -> Row 28 boundary (65 -> 66),
    any row-reset or row-offset hypothesis is strongly overdetermined.
    Sub-tests (all for p = 1..20):
      A1. Exact Row-Reset to key index 0 at every row boundary (0, 4, 35, 66):
          {STD, KRYPTOS} x {Vig, Beau, Var} + Arbitrary Quagmire III (all 26! alphabets).
      A2. Exhaustive Per-Row Key-Phase Offset (d25, d26, d27, d28):
          Fixing d26 = 0 WLOG, tests all p^2 pairs (d27, d28) for p = 1..20
          across {STD, KRYPTOS} x {Vig, Beau, Var} + Arbitrary Quagmire III.
      A3. Row-Break Skip / Advance (+delta at every row break, e.g. +1, -1, all 1..p-1):
          key_idx(i) = (i + delta * row_idx(i)) % p for p = 1..20.
      A4. Per-Row Alphabet/Caesar Shift Offset (s25, s26, s27, s28):
          K_eff(i) = (K[idx(i) % p] + s_row) mod 26, s26 = 0 WLOG, all 26^2 pairs (s27, s28)
          for p = 1..20 across all 6 modes x {continuous, row-reset}.

  Part B: 3-Stage Sandwich Cipher (PolySub1 -> Trans -> PolySub2)
    Decryption peeling order:
      1. Peel outer PolySub1 from K4_CIPHERTEXT:
         35 Kryptos/historical keywords x {STD, KRYPTOS} x {Vig, Beau, Var} = 210 outer layers.
      2. Peel middle Transposition:
         - Exhaustive Columnar w = 2..6 (all 872 perms x fwd/inv)
         - Kryptos Keywords w = 7..14 (STD + KRYPTOS x fwd/inv)
         - K3-style 98/99/100 matrix routes & double 90-degree rotations (pad end/start x fwd/inv)
      3. Analytical check for ANY inner periodic PolySub2 (p = 1..14, {STD, KRYPTOS} x
         {Vig, Beau, Var}) over all 26^p inner keys, computing exact crib_best and detecting
         all 24/24 crib-consistent hits with full plaintext IoC evaluation.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    chi_squared_english,
    index_of_coincidence,
)
from k4.stats import ENGLISH_FREQ

N_LEN = len(K4_CIPHERTEXT)
CHAR_TO_STD = {ch: i for i, ch in enumerate(STD_ALPHABET)}
K4_STD = np.array([CHAR_TO_STD[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)

CRIB_ITEMS = sorted((pos, CHAR_TO_STD[ch]) for pos, ch in CRIB_CHARS.items())
CRIB_POS = np.array([pos for pos, _ in CRIB_ITEMS], dtype=np.int32)
CRIB_PT_STD = np.array([pt for _, pt in CRIB_ITEMS], dtype=np.int16)
TOTAL_CRIBS = len(CRIB_ITEMS)  # 24

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
# Lookup tables mapping STD letter ID (0..25) -> alphabet index (0..25) and back
STD_TO_ALPHA: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][ch] for ch in STD_ALPHABET], dtype=np.int16)
    for name in ALPHABETS
}
ALPHA_TO_STD: dict[str, np.ndarray] = {
    name: np.array([CHAR_TO_STD[ch] for ch in alpha], dtype=np.int16)
    for name, alpha in ALPHABETS.items()
}
ENG_FREQ_ARR = np.array([ENGLISH_FREQ[ch] for ch in STD_ALPHABET], dtype=np.float64)

# Physical copper sculpture row boundaries for K4 (0-based K4 indices):
# Row 25: 0..3 (4 chars), Row 26: 4..34 (31 chars), Row 27: 35..65 (31 chars), Row 28: 66..96 (31 chars)
ROW_STARTS = (0, 4, 35, 66)
ROW_ID = np.zeros(N_LEN, dtype=np.int32)
LOCAL_IDX = np.zeros(N_LEN, dtype=np.int32)
for _i in range(N_LEN):
    if _i < 4:
        ROW_ID[_i] = 0
        LOCAL_IDX[_i] = _i
    elif _i < 35:
        ROW_ID[_i] = 1
        LOCAL_IDX[_i] = _i - 4
    elif _i < 66:
        ROW_ID[_i] = 2
        LOCAL_IDX[_i] = _i - 35
    else:
        ROW_ID[_i] = 3
        LOCAL_IDX[_i] = _i - 66

CRIB_ROW = ROW_ID[CRIB_POS]
CRIB_LOCAL = LOCAL_IDX[CRIB_POS]

# 35 Kryptos / historical keywords for Part B outer PolySub1
OUTER_KEYWORDS_35: list[str] = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SHADOW",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "CLOCK",
    "BERLIN",
    "COMPASS",
    "MAGNETIC",
    "INVISIBLE",
    "ILLUSION",
    "IQLUSION",
    "ANTIPODES",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "TUTANKHAMUN",
    "CARTER",
    "EGYPT",
    "CHAMBER",
    "TREASURE",
    "DESPARATLY",
    "UNDERGROUND",
    "LUCIDMEMORY",
    "INTERPRETATU",
    "VIRGINIA",
    "COORDINATES",
    "ENDYAHR",
    "DIGETAL",
    "NORTHEAST",
    "LABYRINTH",
    "SCULPTURE",
]
assert len(OUTER_KEYWORDS_35) == 35

# Kryptos keywords w = 7..14 for Columnar Transposition
KRYPTOS_KEYWORDS_7_14: list[str] = [
    # Length 7
    "KRYPTOS", "SANBORN", "SCHEIDT", "LANGLEY", "COMPASS", "SHADOWS",
    "BERLINS", "PHARAOH", "CHAMBER", "CIPHERS", "DELASTE", "TRIFIDS",
    "BIFIDSX", "QUAGMIR", "ENDYAHR", "DIGETAL", "SLOWLYX",
    # Length 8
    "ABSCISSA", "ILLUSION", "IQLUSION", "MAGNETIC", "VIRGINIA",
    "TREASURE", "POLYBIUS", "VIGENERE", "BEAUFORT", "QUESTION",
    "CHAMBERS", "LOCATION", "SHADOWED", "IDBYROWS",
    # Length 9
    "NORTHEAST", "INVISIBLE", "ANTIPODES", "SCULPTURE", "COMPASSES",
    "LABYRINTH", "CLOCKWORK", "LODESTONE", "WORLDTIME",
    # Length 10
    "PALIMPSEST", "DESPARATLY", "PASSAGEWAY", "CIPHERTEXT",
    "ALEXANDRIA", "LONGITUDES", "BERLINWALL", "KRYPTOSKRY",
    # Length 11
    "BERLINCLOCK", "LUCIDMEMORY", "UNDERGROUND", "WELTZEITUHR",
    "TUTANKHAMUN", "COORDINATES", "INFORMATION",
    # Length 12
    "INTERPRETATU", "SHADOWFORCES", "HOWARDCARTER", "HIEROGLYPHIC",
    # Length 13
    "EASTNORTHEAST", "VALLEYOFKINGS", "MAGNETICFIELD", "WHATSTHEPOINT",
    # Length 14
    "ALEXANDERPLATZ", "KRYPTOSKRYPTOS", "BETWEENSHADOWS", "MENGENLEHREUHR",
]


# =============================================================================
# Helper Functions: Polyalphabetic Decryption & Key Recovery
# =============================================================================
def poly_decrypt_arr(ct_std: np.ndarray, key: str, alpha_name: str, mode: str) -> np.ndarray:
    """Decrypt a 97-char STD-id array using key, alphabet, and mode -> STD-id array."""
    s2a = STD_TO_ALPHA[alpha_name]
    a2s = ALPHA_TO_STD[alpha_name]
    idx_map = ALPHA_IDX[alpha_name]
    c_a = s2a[ct_std]
    k_vals = np.array([idx_map[ch] for ch in key], dtype=np.int16)
    k_rep = k_vals[np.arange(len(ct_std)) % len(k_vals)]
    if mode == "vig":
        p_a = (c_a - k_rep) % 26
    elif mode == "beau":
        p_a = (k_rep - c_a) % 26
    elif mode == "var":
        p_a = (c_a + k_rep) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return a2s[p_a]


def recover_key_vals(c_a: np.ndarray, p_a: np.ndarray, mode: str) -> np.ndarray:
    """Recover per-position key values in 0..25 for (c_a, p_a) under mode."""
    if mode == "vig":
        return (c_a - p_a) % 26
    if mode == "beau":
        return (c_a + p_a) % 26
    if mode == "var":
        return (p_a - c_a) % 26
    raise ValueError(f"Unknown mode: {mode}")


def decrypt_from_key_schedule(
    ct_std: np.ndarray,
    key_schedule: np.ndarray,
    key_vals: list[int | None],
    alpha_name: str,
    mode: str,
    extra_shift: np.ndarray | None = None,
) -> str:
    """Decrypt ct_std using key_schedule[i] -> key_vals[slot].

    For any unconstrained slot (None), pick the shift 0..25 maximizing English
    monogram log-likelihood on that coset so IoC/chi2 is evaluated fairly.
    """
    s2a = STD_TO_ALPHA[alpha_name]
    a2s = ALPHA_TO_STD[alpha_name]
    c_a = s2a[ct_std]
    p_len = len(key_vals)
    resolved = list(key_vals)

    for slot in range(p_len):
        if resolved[slot] is None:
            positions = np.where(key_schedule == slot)[0]
            if len(positions) == 0:
                resolved[slot] = 0
                continue
            best_k = 0
            best_score = -1e18
            ex = extra_shift[positions] if extra_shift is not None else 0
            c_sub = c_a[positions]
            for k in range(26):
                keff = (k + ex) % 26
                if mode == "vig":
                    pa = (c_sub - keff) % 26
                elif mode == "beau":
                    pa = (keff - c_sub) % 26
                else:
                    pa = (c_sub + keff) % 26
                ps = a2s[pa]
                score = float(np.sum(np.log(ENG_FREQ_ARR[ps] / 100.0)))
                if score > best_score:
                    best_score = score
                    best_k = k
            resolved[slot] = best_k

    k_arr = np.array([resolved[s] for s in key_schedule], dtype=np.int16)
    if extra_shift is not None:
        k_arr = (k_arr + extra_shift) % 26
    if mode == "vig":
        p_a = (c_a - k_arr) % 26
    elif mode == "beau":
        p_a = (k_arr - c_a) % 26
    else:
        p_a = (c_a + k_arr) % 26
    p_std = a2s[p_a]
    return "".join(STD_ALPHABET[x] for x in p_std)


def score_cosets_1d(k_crib: np.ndarray, slot_crib: np.ndarray, period: int) -> tuple[int, list[int | None]]:
    """Compute exact max crib matches (out of 24) and optimal key per coset."""
    total = 0
    key_vals: list[int | None] = [None] * period
    for r in range(period):
        mask = slot_crib == r
        vals = k_crib[mask]
        if len(vals) == 0:
            continue
        if len(vals) == 1:
            total += 1
            key_vals[r] = int(vals[0])
        else:
            cnt = Counter(int(v) for v in vals)
            best_v, best_c = cnt.most_common(1)[0]
            total += best_c
            key_vals[r] = best_v
    return total, key_vals


# =============================================================================
# Arbitrary Quagmire III Exact Necessary-Condition Checker
# =============================================================================
def check_quagmire3_arbitrary(
    ct_crib: np.ndarray,
    pt_crib: np.ndarray,
    slot_crib: np.ndarray,
    period: int,
) -> tuple[bool, int]:
    """Check if (pt_crib -> ct_crib) under `slot_crib` can be realized by
    ANY Quagmire III cipher (arbitrary 26! keyed alphabet, arbitrary key).

    Returns (is_24_consistent, upper_bound_matches).
    Necessary conditions checked:
      1. Per-coset bijection (P -> C and C -> P both functional).
      2. Cross-coset merge: if two cosets share any (P, C) pair, their shift k
         must be identical, so their mappings must be identical (fixpoint merge).
      3. Fixed-point dichotomy: each merged shift either has ALL pairs P == C (k=0)
         or NO pairs P == C (k != 0).
      4. Cycle-length uniformity: any closed cycle in a shift's mapping must have
         length dividing 26 ({1, 2, 13, 26}), and all cycles in the same shift
         must have the same length.
    """
    # Group (p, c) pairs by coset
    coset_pairs: dict[int, list[tuple[int, int]]] = {}
    for p, c, s in zip(pt_crib.tolist(), ct_crib.tolist(), slot_crib.tolist()):
        coset_pairs.setdefault(s, []).append((p, c))

    # Upper bound on matches (bijection upper bound per coset)
    ub_matches = 0
    for pairs in coset_pairs.values():
        p_counts: dict[int, Counter[int]] = {}
        c_counts: dict[int, Counter[int]] = {}
        for p, c in pairs:
            p_counts.setdefault(p, Counter())[c] += 1
            c_counts.setdefault(c, Counter())[p] += 1
        # Upper bound is min(sum_p max_c count(p,c), sum_c max_p count(p,c))
        ub_p = sum(cnt.most_common(1)[0][1] for cnt in p_counts.values())
        ub_c = sum(cnt.most_common(1)[0][1] for cnt in c_counts.values())
        ub_matches += min(ub_p, ub_c)

    if ub_matches < TOTAL_CRIBS:
        return False, ub_matches

    # Full Quagmire III exact necessary checks for 24/24 candidates
    # Build per-coset p->c dicts; merge cosets that share any (p, c) pair
    groups: list[dict[int, int]] = []
    for pairs in coset_pairs.values():
        fwd: dict[int, int] = {}
        rev: dict[int, int] = {}
        for p, c in pairs:
            if p in fwd and fwd[p] != c:
                return False, ub_matches
            if c in rev and rev[c] != p:
                return False, ub_matches
            fwd[p] = c
            rev[c] = p
        groups.append(fwd)

    # Fixpoint merge: if two groups share any (p, c) edge, they have the same shift k
    merged = True
    while merged:
        merged = False
        new_groups: list[dict[int, int]] = []
        used = [False] * len(groups)
        for i in range(len(groups)):
            if used[i]:
                continue
            cur = dict(groups[i])
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(i + 1, len(groups)):
                    if used[j]:
                        continue
                    other = groups[j]
                    # Check if they share any (p, c) pair
                    if any(p in cur and cur[p] == c for p, c in other.items()):
                        # Merge other into cur
                        for p, c in other.items():
                            if p in cur and cur[p] != c:
                                return False, ub_matches - 1
                            cur[p] = c
                        used[j] = True
                        changed = True
                        merged = True
            new_groups.append(cur)
        groups = new_groups

    # Verify each merged group satisfies bijection, fixed-point rule, and cycle-length rule
    for fwd in groups:
        # Injectivity
        if len(set(fwd.values())) != len(fwd):
            return False, ub_matches - 1
        # Fixed-point dichotomy
        has_fp = any(p == c for p, c in fwd.items())
        has_non_fp = any(p != c for p, c in fwd.items())
        if has_fp and has_non_fp:
            return False, ub_matches - 1
        # Closed cycle lengths must divide 26 and be uniform within the group
        visited: set[int] = set()
        cycle_lens: set[int] = set()
        for start in fwd:
            if start in visited:
                continue
            cur = start
            path: dict[int, int] = {}
            step = 0
            while cur in fwd and cur not in visited:
                if cur in path:
                    clen = step - path[cur]
                    if clen not in (1, 2, 13, 26):
                        return False, ub_matches - 1
                    cycle_lens.add(clen)
                    break
                path[cur] = step
                step += 1
                cur = fwd[cur]
            visited.update(path.keys())
        if len(cycle_lens) > 1:
            return False, ub_matches - 1

    return True, TOTAL_CRIBS


# =============================================================================
# Part A: Sculpture Row 25-28 Boundary Key-Reset & Per-Row Offsets
# =============================================================================
def run_part_a() -> dict[str, object]:
    print("=" * 78)
    print("PART A: SCULPTURE ROW 25-28 BOUNDARY KEY-RESET & PER-ROW OFFSETS")
    print("=" * 78)
    print("Physical K4 rows: R25[0..3] (0 cribs), R26[4..34] (13 cribs: EASTNORTHEAST),")
    print("                  R27[35..65] (3 cribs: BER), R28[66..96] (8 cribs: LINCLOCK)")

    t0 = time.perf_counter()
    modes = ["vig", "beau", "var"]

    # Precompute K_crib[alpha_name][mode] for K4_CIPHERTEXT at CRIB_POS
    k4_crib_std = K4_STD[CRIB_POS]
    k_crib_table: dict[tuple[str, str], np.ndarray] = {}
    for aname in ALPHABETS:
        c_a = STD_TO_ALPHA[aname][k4_crib_std]
        p_a = STD_TO_ALPHA[aname][CRIB_PT_STD]
        for mode in modes:
            k_crib_table[(aname, mode)] = recover_key_vals(c_a, p_a, mode)

    tested = 0
    best_a1 = (0, "", 0.0)
    best_a1_q3 = (0, "")
    a1_hits_24: list[tuple[str, float, float, str]] = []
    a1_q3_hits_24: list[str] = []

    # -------------------------------------------------------------------------
    # A1: Exact Row-Reset to index 0 at (0, 4, 35, 66) for p = 1..20
    # -------------------------------------------------------------------------
    for p in range(1, 21):
        slot_all = LOCAL_IDX % p
        slot_crib = CRIB_LOCAL % p
        for aname in ALPHABETS:
            for mode in modes:
                tested += 1
                score, key_vals = score_cosets_1d(k_crib_table[(aname, mode)], slot_crib, p)
                if score > best_a1[0]:
                    pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                    best_a1 = (score, f"A1_reset p={p} {aname}/{mode}", index_of_coincidence(pt))
                if score == TOTAL_CRIBS:
                    pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                    a1_hits_24.append((f"A1_reset p={p} {aname}/{mode}", index_of_coincidence(pt), chi_squared_english(pt), pt))

        # Arbitrary Quagmire III (all 26! alphabets)
        tested += 1
        ok_q3, ub_q3 = check_quagmire3_arbitrary(k4_crib_std, CRIB_PT_STD, slot_crib, p)
        if ub_q3 > best_a1_q3[0]:
            best_a1_q3 = (ub_q3, f"A1_reset_Q3 p={p}")
        if ok_q3:
            a1_q3_hits_24.append(f"A1_reset_Q3 p={p}")

    print(f"\n[A1] Row-Reset at (0, 4, 35, 66), p=1..20:")
    print(f"     Additive (6 modes): best={best_a1[0]}/24 ({best_a1[1]}, IoC={best_a1[2]:.4f}), 24/24 hits={len(a1_hits_24)}")
    for desc, ioc, chi2, pt in a1_hits_24[:5]:
        print(f"       HIT: {desc} | IoC={ioc:.4f} chi2={chi2:.1f} | {pt[:50]}...")
    print(f"     Arbitrary Quagmire III (26! alphabets): best_ub={best_a1_q3[0]}/24 ({best_a1_q3[1]}), 24/24 hits={len(a1_q3_hits_24)}")
    if a1_q3_hits_24:
        print(f"       Q3 consistent periods: {a1_q3_hits_24}")

    # -------------------------------------------------------------------------
    # A2: Exhaustive Per-Row Key-Phase Offset (d26=0 WLOG, all p^2 (d27, d28))
    # -------------------------------------------------------------------------
    best_a2 = (0, "", 0.0)
    best_a2_p12 = (0, "", 0.0)
    a2_hits_24: list[tuple[int, str, float, float, str]] = []
    a2_q3_hits_24_by_p: dict[int, int] = {}
    a2_q3_max_ioc = (0.0, "")

    for p in range(1, 21):
        base_r26 = CRIB_LOCAL[CRIB_ROW == 1] % p  # 13 cribs
        base_r27 = CRIB_LOCAL[CRIB_ROW == 2]      # 3 cribs
        base_r28 = CRIB_LOCAL[CRIB_ROW == 3]      # 8 cribs
        # Note: CRIB_POS is sorted, so CRIB_ROW is [1]*13 + [2]*3 + [3]*8
        for d27 in range(p):
            s27 = (base_r27 + d27) % p
            for d28 in range(p):
                s28 = (base_r28 + d28) % p
                slot_crib = np.concatenate([base_r26, s27, s28])

                for aname in ALPHABETS:
                    for mode in modes:
                        tested += 1
                        score, key_vals = score_cosets_1d(k_crib_table[(aname, mode)], slot_crib, p)
                        if score > best_a2[0]:
                            offsets = np.array([0, 0, d27, d28], dtype=np.int32)
                            slot_all = (LOCAL_IDX + offsets[ROW_ID]) % p
                            pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                            best_a2 = (score, f"A2_phase p={p} d=({0},{d27},{d28}) {aname}/{mode}", index_of_coincidence(pt))
                        if p <= 12 and score > best_a2_p12[0]:
                            offsets = np.array([0, 0, d27, d28], dtype=np.int32)
                            slot_all = (LOCAL_IDX + offsets[ROW_ID]) % p
                            pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                            best_a2_p12 = (score, f"A2_phase p={p} d=({0},{d27},{d28}) {aname}/{mode}", index_of_coincidence(pt))
                        if score == TOTAL_CRIBS:
                            offsets = np.array([0, 0, d27, d28], dtype=np.int32)
                            slot_all = (LOCAL_IDX + offsets[ROW_ID]) % p
                            pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                            a2_hits_24.append((p, f"A2_phase p={p} d=(0,{d27},{d28}) {aname}/{mode}", index_of_coincidence(pt), chi_squared_english(pt), pt))

                tested += 1
                ok_q3, _ = check_quagmire3_arbitrary(k4_crib_std, CRIB_PT_STD, slot_crib, p)
                if ok_q3:
                    a2_q3_hits_24_by_p[p] = a2_q3_hits_24_by_p.get(p, 0) + 1
                    # Evaluate coset-average IoC on full 97-char K4 (monoalphabetic per coset)
                    offsets = np.array([0, 0, d27, d28], dtype=np.int32)
                    slot_all = (LOCAL_IDX + offsets[ROW_ID]) % p
                    coset_iocs = [
                        index_of_coincidence("".join(K4_CIPHERTEXT[i] for i in range(N_LEN) if slot_all[i] == r))
                        for r in range(p)
                    ]
                    valid_iocs = [v for v in coset_iocs if v >= 0.0]
                    avg_ioc = sum(valid_iocs) / len(valid_iocs) if valid_iocs else 0.0
                    if avg_ioc > a2_q3_max_ioc[0]:
                        a2_q3_max_ioc = (avg_ioc, f"A2_Q3 p={p} d=(0,{d27},{d28})")

    print(f"\n[A2] Per-Row Phase Offset (d26=0, all p^2 (d27,d28)), p=1..20:")
    print(f"     Additive p=1..12: best={best_a2_p12[0]}/24 ({best_a2_p12[1]}, IoC={best_a2_p12[2]:.4f})")
    print(f"     Additive p=1..20: best={best_a2[0]}/24 ({best_a2[1]}, IoC={best_a2[2]:.4f}), 24/24 hits={len(a2_hits_24)}")
    a2_hits_sorted = sorted(a2_hits_24, key=lambda x: -x[2])
    for p_val, desc, ioc, chi2, pt in a2_hits_sorted[:5]:
        print(f"       HIT: {desc} | IoC={ioc:.4f} chi2={chi2:.1f} | {pt[:50]}...")
    print(f"     Arbitrary Quagmire III 24/24 counts by period (p=1..11: 0): {a2_q3_hits_24_by_p}")
    print(f"     Arbitrary Quagmire III survivors max coset-avg IoC: {a2_q3_max_ioc[0]:.4f} ({a2_q3_max_ioc[1]})")

    # -------------------------------------------------------------------------
    # A3: Explicit Row-Break Skip / Advance (+delta at every row break)
    # -------------------------------------------------------------------------
    best_a3_plus1 = (0, "", 0.0)
    best_a3_all = (0, "", 0.0)
    a3_hits_24: list[tuple[int, str, float, float, str]] = []
    for p in range(1, 21):
        for delta in range(1, max(2, p)):
            slot_all = (np.arange(N_LEN, dtype=np.int32) + delta * ROW_ID) % p
            slot_crib = slot_all[CRIB_POS]
            for aname in ALPHABETS:
                for mode in modes:
                    tested += 1
                    score, key_vals = score_cosets_1d(k_crib_table[(aname, mode)], slot_crib, p)
                    if delta == 1 and score > best_a3_plus1[0]:
                        pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                        best_a3_plus1 = (score, f"A3_skip+1 p={p} {aname}/{mode}", index_of_coincidence(pt))
                    if score > best_a3_all[0]:
                        pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                        best_a3_all = (score, f"A3_skip+{delta} p={p} {aname}/{mode}", index_of_coincidence(pt))
                    if score == TOTAL_CRIBS:
                        pt = decrypt_from_key_schedule(K4_STD, slot_all, key_vals, aname, mode)
                        a3_hits_24.append((p, f"A3_skip+{delta} p={p} {aname}/{mode}", index_of_coincidence(pt), chi_squared_english(pt), pt))

    print(f"\n[A3] Row-Break Skip/Advance (+delta per row break), p=1..20:")
    print(f"     delta=+1: best={best_a3_plus1[0]}/24 ({best_a3_plus1[1]}, IoC={best_a3_plus1[2]:.4f})")
    print(f"     all delta: best={best_a3_all[0]}/24 ({best_a3_all[1]}, IoC={best_a3_all[2]:.4f}), 24/24 hits={len(a3_hits_24)}")

    # -------------------------------------------------------------------------
    # A4: Per-Row Alphabet/Caesar Shift Offset (s26=0 WLOG, all 26^2 (s27, s28))
    #     Vectorized in NumPy over 676 (s27, s28) pairs!
    # -------------------------------------------------------------------------
    s27_grid = np.repeat(np.arange(26, dtype=np.int16), 26)  # (676,)
    s28_grid = np.tile(np.arange(26, dtype=np.int16), 26)    # (676,)
    # Shift matrix of shape (676, 24)
    shift_mat = np.zeros((676, TOTAL_CRIBS), dtype=np.int16)
    shift_mat[:, CRIB_ROW == 2] = s27_grid[:, None]
    shift_mat[:, CRIB_ROW == 3] = s28_grid[:, None]

    best_a4_p12 = (0, "", 0.0)
    best_a4_all = (0, "", 0.0)
    a4_hits_24: list[tuple[int, str, float, float, str]] = []

    for sched_name, base_idx_all, base_idx_crib in [
        ("cont", np.arange(N_LEN, dtype=np.int32), CRIB_POS),
        ("reset", LOCAL_IDX, CRIB_LOCAL),
    ]:
        for p in range(1, 21):
            slot_all = base_idx_all % p
            slot_crib = base_idx_crib % p
            cosets = [np.where(slot_crib == r)[0] for r in range(p)]
            nonempty_cosets = [c for c in cosets if len(c) > 0]

            for aname in ALPHABETS:
                for mode in modes:
                    tested += 676
                    # Effective base key value at each crib position: (k_crib - s_row) % 26
                    k_eff = (k_crib_table[(aname, mode)][None, :] - shift_mat) % 26  # (676, 24)
                    scores = np.zeros(676, dtype=np.int16)
                    for c_idx in nonempty_cosets:
                        s_len = len(c_idx)
                        if s_len == 1:
                            scores += 1
                        elif s_len == 2:
                            scores += 1 + (k_eff[:, c_idx[0]] == k_eff[:, c_idx[1]]).astype(np.int16)
                        else:
                            sub = k_eff[:, c_idx]  # (676, s_len)
                            eq = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
                            scores += eq.max(axis=1).astype(np.int16)

                    max_idx = int(np.argmax(scores))
                    max_sc = int(scores[max_idx])
                    if max_sc > best_a4_all[0] or (p <= 12 and max_sc > best_a4_p12[0]) or max_sc == TOTAL_CRIBS:
                        # Reconstruct best (and any 24/24 hits)
                        hit_indices = np.where(scores == TOTAL_CRIBS)[0].tolist()
                        check_list = hit_indices if hit_indices else [max_idx]
                        for idx in check_list:
                            s27_v, s28_v = int(s27_grid[idx]), int(s28_grid[idx])
                            row_s = np.array([0, 0, s27_v, s28_v], dtype=np.int16)
                            extra_all = row_s[ROW_ID]
                            sc_chk, key_vals = score_cosets_1d(k_eff[idx], slot_crib, p)
                            pt = decrypt_from_key_schedule(
                                K4_STD, slot_all, key_vals, aname, mode, extra_shift=extra_all
                            )
                            ioc = index_of_coincidence(pt)
                            desc = f"A4_shift_{sched_name} p={p} s=(0,{s27_v},{s28_v}) {aname}/{mode}"
                            if sc_chk > best_a4_all[0]:
                                best_a4_all = (sc_chk, desc, ioc)
                            if p <= 12 and sc_chk > best_a4_p12[0]:
                                best_a4_p12 = (sc_chk, desc, ioc)
                            if sc_chk == TOTAL_CRIBS:
                                a4_hits_24.append((p, desc, ioc, chi_squared_english(pt), pt))

    a4_hits_sorted = sorted(a4_hits_24, key=lambda x: -x[2])
    a4_p12_hits = [h for h in a4_hits_24 if h[0] <= 12]
    print(f"\n[A4] Per-Row Alphabet Shift (s26=0, all 676 (s27,s28)), p=1..20 x {{cont, reset}}:")
    print(f"     p=1..12: best={best_a4_p12[0]}/24 ({best_a4_p12[1]}, IoC={best_a4_p12[2]:.4f}), 24/24 hits={len(a4_p12_hits)}")
    print(f"     p=1..20: best={best_a4_all[0]}/24 ({best_a4_all[1]}, IoC={best_a4_all[2]:.4f}), 24/24 hits={len(a4_hits_24)}")
    for p_val, desc, ioc, chi2, pt in a4_hits_sorted[:5]:
        print(f"       HIT: {desc} | IoC={ioc:.4f} chi2={chi2:.1f} | {pt[:50]}...")

    elapsed = time.perf_counter() - t0
    print(f"\nPart A completed in {elapsed:.2f}s (tested={tested:,} analytical configs)")

    return {
        "tested": tested,
        "elapsed": elapsed,
        "best_a1": best_a1,
        "best_a2_p12": best_a2_p12,
        "best_a2": best_a2,
        "best_a3_plus1": best_a3_plus1,
        "best_a3_all": best_a3_all,
        "best_a4_p12": best_a4_p12,
        "best_a4_all": best_a4_all,
        "a1_hits_24": a1_hits_24,
        "a2_hits_24": a2_hits_24,
        "a3_hits_24": a3_hits_24,
        "a4_hits_24": a4_hits_24,
        "a1_q3_hits_24": a1_q3_hits_24,
        "a2_q3_hits_24_by_p": a2_q3_hits_24_by_p,
    }


# =============================================================================
# Part B: Transposition Builders & 3-Stage Sandwich (PolySub1 -> Trans -> PolySub2)
# =============================================================================
def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def columnar_pi(width: int, col_order: tuple[int, ...], length: int = N_LEN) -> list[int]:
    q, r = divmod(length, width)
    pi: list[int] = []
    for col in col_order:
        col_len = q + (1 if col < r else 0)
        for row in range(col_len):
            pi.append(row * width + col)
    return pi


def keyword_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> tuple[int, ...]:
    idx = ALPHA_IDX["STD"] if alphabet == STD_ALPHABET else ALPHA_IDX["KRYPTOS"]
    return tuple(sorted(range(len(keyword)), key=lambda i: (idx[keyword[i]], i)))


def _spiral_coords(h: int, w: int, clockwise: bool = True) -> list[tuple[int, int]]:
    top, bottom, left, right = 0, h - 1, 0, w - 1
    coords: list[tuple[int, int]] = []
    if clockwise:
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                coords.append((top, c))
            top += 1
            for r in range(top, bottom + 1):
                coords.append((r, right))
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((bottom, c))
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, left))
                left += 1
    else:
        while top <= bottom and left <= right:
            for r in range(top, bottom + 1):
                coords.append((r, left))
            left += 1
            for c in range(left, right + 1):
                coords.append((bottom, c))
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, right))
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((top, c))
                top += 1
    return coords


def grid_routes(h: int, w: int) -> dict[str, list[tuple[int, int]]]:
    routes: dict[str, list[tuple[int, int]]] = {}
    routes["rot90_cw"] = [(r, c) for c in range(w) for r in range(h - 1, -1, -1)]
    routes["rot90_ccw"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h)]
    routes["rot180"] = [(r, c) for r in range(h - 1, -1, -1) for c in range(w - 1, -1, -1)]
    routes["col_tb_lr"] = [(r, c) for c in range(w) for r in range(h)]
    routes["col_bt_rl"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h - 1, -1, -1)]
    routes["snake_row_lr"] = [
        (r, c) for r in range(h) for c in (range(w) if r % 2 == 0 else range(w - 1, -1, -1))
    ]
    routes["snake_row_rl"] = [
        (r, c) for r in range(h) for c in (range(w - 1, -1, -1) if r % 2 == 0 else range(w))
    ]
    routes["snake_col_tb"] = [
        (r, c) for c in range(w) for r in (range(h) if c % 2 == 0 else range(h - 1, -1, -1))
    ]
    routes["snake_col_bt"] = [
        (r, c) for c in range(w) for r in (range(h - 1, -1, -1) if c % 2 == 0 else range(h))
    ]
    sp_cw = _spiral_coords(h, w, clockwise=True)
    sp_ccw = _spiral_coords(h, w, clockwise=False)
    routes["spiral_cw_in"] = sp_cw
    routes["spiral_ccw_in"] = sp_ccw
    routes["spiral_cw_out"] = list(reversed(sp_cw))
    routes["spiral_ccw_out"] = list(reversed(sp_ccw))
    diag1: list[tuple[int, int]] = []
    diag_zz: list[tuple[int, int]] = []
    for s in range(h + w - 1):
        d = [(r, s - r) for r in range(max(0, s - w + 1), min(h, s + 1))]
        diag1.extend(d)
        diag_zz.extend(d if s % 2 == 0 else reversed(d))
    routes["diag_tl_br"] = diag1
    routes["diag_zigzag"] = diag_zz
    diag2: list[tuple[int, int]] = []
    for diff in range(-(w - 1), h):
        for r in range(h):
            c = r - diff
            if 0 <= c < w:
                diag2.append((r, c))
    routes["diag_anti"] = diag2
    return routes


def route_pi(
    h: int,
    w: int,
    coords: list[tuple[int, int]],
    pad_pos: str = "end",
    length: int = N_LEN,
) -> list[int]:
    total = h * w
    pad = total - length
    cells = (
        list(range(length)) + [-1] * pad
        if pad_pos == "end"
        else [-1] * pad + list(range(length))
    )
    return [cells[r * w + c] for r, c in coords if cells[r * w + c] != -1]


def build_all_transpositions() -> tuple[list[tuple[str, list[int]]], dict[str, int]]:
    """Build deduplicated list of (desc, sigma) where X[j] = Y[sigma[j]]."""
    items: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()
    counts = {"col_w2_6": 0, "kw_w7_14": 0, "matrix_98_100": 0, "raw_total": 0}

    def add(cat: str, desc: str, sigma: list[int]) -> None:
        counts["raw_total"] += 1
        t = tuple(sigma)
        if t not in seen:
            seen.add(t)
            items.append((desc, sigma))
            counts[cat] += 1

    # 1. Exhaustive Columnar w = 2..6 (872 perms x fwd/inv)
    for w in range(2, 7):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm)
            add("col_w2_6", f"col_w{w}_fwd_{perm}", invert_perm(pi))
            add("col_w2_6", f"col_w{w}_inv_{perm}", pi)

    # 2. Kryptos Keywords w = 7..14 (STD + KRYPTOS x fwd/inv)
    for kw in KRYPTOS_KEYWORDS_7_14:
        for aname, alpha in ALPHABETS.items():
            order = keyword_col_order(kw, alpha)
            pi = columnar_pi(len(kw), order)
            add("kw_w7_14", f"kw_{kw}_{aname}_fwd", invert_perm(pi))
            add("kw_w7_14", f"kw_{kw}_{aname}_inv", pi)

    # 3. K3-style 98/99/100 Matrix Rotations + Double 90-degree Rotations
    shapes = [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]
    for h, w in shapes:
        routes = grid_routes(h, w)
        for pad_pos in ("end", "start"):
            for rname, coords in routes.items():
                pi = route_pi(h, w, coords, pad_pos=pad_pos)
                add("matrix_98_100", f"grid_{h}x{w}_{pad_pos}_{rname}_fwd", invert_perm(pi))
                add("matrix_98_100", f"grid_{h}x{w}_{pad_pos}_{rname}_inv", pi)

    paired = [
        ((7, 14), (14, 7)),
        ((9, 11), (11, 9)),
        ((10, 10), (10, 10)),
    ]
    for (h1, w1), (h2, w2) in paired:
        r1 = grid_routes(h1, w1)
        r2 = grid_routes(h2, w2)
        for pad_pos in ("end", "start"):
            for d1 in ("rot90_cw", "rot90_ccw"):
                pi1 = route_pi(h1, w1, r1[d1], pad_pos=pad_pos)
                for d2 in ("rot90_cw", "rot90_ccw"):
                    pi2 = route_pi(h2, w2, r2[d2], pad_pos=pad_pos)
                    comp = [pi1[idx] for idx in pi2]
                    add("matrix_98_100", f"k3dbl_{h1}x{w1}_{d1}_{h2}x{w2}_{d2}_{pad_pos}_fwd", invert_perm(comp))
                    add("matrix_98_100", f"k3dbl_{h1}x{w1}_{d1}_{h2}x{w2}_{d2}_{pad_pos}_inv", comp)

    return items, counts


def _batch_period_scores(K: np.ndarray, coset_groups: list[tuple[int, ...]]) -> np.ndarray:
    """Compute exact max crib matches (out of 24) for all M rows of K (shape (M, 24))."""
    m = K.shape[0]
    scores = np.zeros(m, dtype=np.int16)
    for grp in coset_groups:
        s = len(grp)
        if s == 1:
            scores += 1
        elif s == 2:
            scores += 1 + (K[:, grp[0]] == K[:, grp[1]]).astype(np.int16)
        elif s == 3:
            a, b, c = K[:, grp[0]], K[:, grp[1]], K[:, grp[2]]
            ab = a == b
            ac = a == c
            bc = b == c
            scores += 1 + (ab | ac | bc).astype(np.int16) + (ab & ac).astype(np.int16)
        else:
            sub = K[:, grp]  # (M, s)
            eq = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
            scores += eq.max(axis=1).astype(np.int16)
    return scores


def run_part_b() -> dict[str, object]:
    print("\n" + "=" * 78)
    print("PART B: 3-STAGE SANDWICH CIPHER (PolySub1 -> Trans -> PolySub2)")
    print("=" * 78)

    t0 = time.perf_counter()

    # 1. Build outer layers (35 keywords x 2 alphabets x 3 modes = 210)
    outer_layers: list[tuple[str, np.ndarray]] = []
    for kw in OUTER_KEYWORDS_35:
        for aname in ("STD", "KRYPTOS"):
            for mode in ("vig", "beau", "var"):
                y_std = poly_decrypt_arr(K4_STD, kw, aname, mode)
                outer_layers.append((f"{kw}/{aname}/{mode}", y_std))

    # 2. Build unique transpositions
    trans_list, trans_counts = build_all_transpositions()
    m_trans = len(trans_list)
    trans_names = [desc for desc, _ in trans_list]
    trans_arr = np.array([sigma for _, sigma in trans_list], dtype=np.int32)  # (M, 97)
    pi_crib = trans_arr[:, CRIB_POS]  # (M, 24)

    # Precompute coset groups for inner periods p = 1..14
    periods = list(range(1, 15))
    cosets_by_p: dict[int, list[tuple[int, ...]]] = {}
    for p in periods:
        grps = [tuple(int(i) for i in np.where(CRIB_POS % p == r)[0]) for r in range(p)]
        cosets_by_p[p] = [g for g in grps if len(g) > 0]

    # Precompute crib PT in STD and KRYPTOS indices
    pt_a_map = {aname: STD_TO_ALPHA[aname][CRIB_PT_STD].astype(np.int8) for aname in ("STD", "KRYPTOS")}
    s2a_i8 = {aname: STD_TO_ALPHA[aname].astype(np.int8) for aname in ("STD", "KRYPTOS")}

    print(f"Outer PolySub1 layers: {len(outer_layers)} (35 keywords x 2 alphas x 3 modes)")
    print(f"Middle Transpositions: {m_trans:,} unique (col_w2_6={trans_counts['col_w2_6']}, "
          f"kw_w7_14={trans_counts['kw_w7_14']}, matrix_98_100={trans_counts['matrix_98_100']})")
    print(f"Inner PolySub2 checks: p=1..14 x 2 alphas x 3 modes (Vig/Var share consistency + Beau)")
    total_configs = len(outer_layers) * m_trans * len(periods) * 2 * 3
    print(f"Total analytical 3-stage configs: {total_configs:,}")

    best_overall_score = 0
    best_overall_info = ""
    best_overall_ioc = 0.0
    best_by_p: dict[int, tuple[int, str]] = {p: (0, "") for p in periods}
    hits_24: list[tuple[int, str, float, float, str]] = []
    top_candidates: list[tuple[int, int, str, np.ndarray, str, str]] = []  # (score, p, desc, x_std, aname, mode)

    for outer_desc, y_std in outer_layers:
        x_crib_std = y_std[pi_crib]  # (M, 24) int16
        for aname in ("STD", "KRYPTOS"):
            x_a = s2a_i8[aname][x_crib_std]  # (M, 24) int8
            p_a = pt_a_map[aname][None, :]   # (1, 24) int8

            # Vig & Var have identical consistency scores (k_var = -k_vig mod 26)
            k_vig = (x_a - p_a) % 26
            k_beau = (x_a + p_a) % 26

            for mode_tag, K_mat, concrete_modes in (
                ("vig/var", k_vig, ("vig", "var")),
                ("beau", k_beau, ("beau",)),
            ):
                for p in periods:
                    sc = _batch_period_scores(K_mat, cosets_by_p[p])
                    m_max = int(sc.max())
                    if m_max > best_by_p[p][0]:
                        idx_m = int(np.argmax(sc))
                        best_by_p[p] = (m_max, f"{outer_desc} -> {trans_names[idx_m]} -> p={p}/{aname}/{mode_tag}")
                    if m_max > best_overall_score:
                        idx_m = int(np.argmax(sc))
                        best_overall_score = m_max
                        best_overall_info = f"{outer_desc} -> {trans_names[idx_m]} -> p={p}/{aname}/{mode_tag}"
                        x_full = y_std[trans_arr[idx_m]]
                        slot_all = np.arange(N_LEN, dtype=np.int32) % p
                        slot_crib = CRIB_POS % p
                        # Compute IoC for the first concrete mode
                        _, kv = score_cosets_1d(K_mat[idx_m], slot_crib, p)
                        pt = decrypt_from_key_schedule(x_full, slot_all, kv, aname, concrete_modes[0])
                        best_overall_ioc = index_of_coincidence(pt)

                    if m_max == TOTAL_CRIBS:
                        for idx_m in np.where(sc == TOTAL_CRIBS)[0].tolist():
                            x_full = y_std[trans_arr[idx_m]]
                            slot_all = np.arange(N_LEN, dtype=np.int32) % p
                            slot_crib = CRIB_POS % p
                            for cmode in concrete_modes:
                                k_vec = recover_key_vals(
                                    STD_TO_ALPHA[aname][x_full[CRIB_POS]],
                                    STD_TO_ALPHA[aname][CRIB_PT_STD],
                                    cmode,
                                )
                                _, kv = score_cosets_1d(k_vec, slot_crib, p)
                                pt = decrypt_from_key_schedule(x_full, slot_all, kv, aname, cmode)
                                ioc = index_of_coincidence(pt)
                                chi2 = chi_squared_english(pt)
                                desc = f"{outer_desc} -> {trans_names[idx_m]} -> p={p}/{aname}/{cmode}"
                                hits_24.append((p, desc, ioc, chi2, pt))

    elapsed = time.perf_counter() - t0
    print(f"\n[B] Results (completed in {elapsed:.2f}s):")
    print(f"    Overall best crib score: {best_overall_score}/24 ({best_overall_info}, IoC={best_overall_ioc:.4f})")
    print(f"    Exact 24/24 hits: {len(hits_24)}")
    for p in periods:
        sc_p, desc_p = best_by_p[p]
        print(f"      p={p:2d}: best={sc_p:2d}/24 | {desc_p}")

    if hits_24:
        hits_sorted = sorted(hits_24, key=lambda x: -x[2])
        print("    Top 24/24 hits by IoC:")
        for p_val, desc, ioc, chi2, pt in hits_sorted[:10]:
            print(f"      HIT p={p_val}: IoC={ioc:.4f} chi2={chi2:.1f} | {desc} | {pt[:50]}...")

    return {
        "tested": total_configs,
        "elapsed": elapsed,
        "outer_count": len(outer_layers),
        "trans_count": m_trans,
        "best_score": best_overall_score,
        "best_info": best_overall_info,
        "best_ioc": best_overall_ioc,
        "best_by_p": best_by_p,
        "hits_24": hits_24,
    }


def main() -> None:
    t_start = time.perf_counter()
    res_a = run_part_a()
    res_b = run_part_b()
    total_time = time.perf_counter() - t_start

    total_tested = int(res_a["tested"]) + int(res_b["tested"])
    print("\n" + "=" * 78)
    print("H32 SUMMARY")
    print("=" * 78)
    print(f"Total runtime: {total_time:.2f}s")
    print(f"Total analytical configs tested: {total_tested:,} "
          f"(Part A: {res_a['tested']:,}, Part B: {res_b['tested']:,})")

    # Gather best English-like IoC among any 24/24 hits
    all_24_a = res_a["a1_hits_24"] + [(x[1], x[2], x[3], x[4]) for x in res_a["a2_hits_24"]] \
        + [(x[1], x[2], x[3], x[4]) for x in res_a["a3_hits_24"]] \
        + [(x[1], x[2], x[3], x[4]) for x in res_a["a4_hits_24"]]
    all_24_b = res_b["hits_24"]
    print(f"Part A 24/24 additive hits: A1={len(res_a['a1_hits_24'])}, A2={len(res_a['a2_hits_24'])}, "
          f"A3={len(res_a['a3_hits_24'])}, A4={len(res_a['a4_hits_24'])}")
    print(f"Part B 24/24 hits: {len(all_24_b)} | Part B best={res_b['best_score']}/24 (IoC={res_b['best_ioc']:.4f})")
    if all_24_a:
        best_a_ioc = max(h[1] for h in all_24_a)
        print(f"Part A max IoC among 24/24 hits: {best_a_ioc:.4f}")


if __name__ == "__main__":
    main()
